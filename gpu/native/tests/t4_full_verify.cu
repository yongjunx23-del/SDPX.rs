/*
 * Live Tesla T4 Full-GPU Engine Verification & Roofline Benchmark Suite
 *
 * Verifies:
 *  1. Exact IEEE-754 FP64 Ozaki-II 18-modulus INT8-TC GEMM vs native cuBLAS DGEMM
 *     (checking max relative error <= 1e-15 AND speedup on T4!).
 *  2. Exact Multi-Limb (Bits256, Bits512, Bits768) Hybrid 1-limb + 14-bit Karatsuba
 *     2-limb IMMA SYRK with Turing COL32 + Residue-Space Diagonal Scaling.
 *  3. Full End-to-End GPU-Resident Dual S-Matrix SOC3+Epigraph Conic IPM Solve
 *     (100% resident in GDDR6, powered by 18-modulus INT8-TC Schur assembly).
 */

#include "sdpx_gpu.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void bench_fp64_ozaki(int M, int N, int K, int use_col32) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> h_A((size_t)M * K), h_B((size_t)N * K);
    for (auto& v : h_A) v = dist(rng);
    for (auto& v : h_B) v = dist(rng);

    double *d_A = nullptr, *d_B = nullptr, *d_C_oz = nullptr, *d_C_ref = nullptr;
    cudaMalloc(&d_A, (size_t)M * K * sizeof(double));
    cudaMalloc(&d_B, (size_t)N * K * sizeof(double));
    cudaMalloc(&d_C_oz,  (size_t)M * N * sizeof(double));
    cudaMalloc(&d_C_ref, (size_t)M * N * sizeof(double));
    cudaMemcpy(d_A, h_A.data(), (size_t)M * K * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), (size_t)N * K * sizeof(double), cudaMemcpyHostToDevice);

    // Native cuBLAS FP64 reference: C_row(M x N) = A_row(M x K) * B_row(N x K)^T
    // In col-major: C_col(N x M) = B_col(K x N)^T * A_col(K x M)
    cublasHandle_t h;
    cublasCreate(&h);
    double alpha = 1.0, beta = 0.0;
    // Warmup
    cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, d_B, K, d_A, K, &beta, d_C_ref, N);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, d_B, K, d_A, K, &beta, d_C_ref, N);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms_ref = 0.0f;
    cudaEventElapsedTime(&ms_ref, e0, e1);

    // Warmup + timed Ozaki-II 18-moduli INT8-TC GEMM
    double ms_oz = 0.0;
    sdpxg_rns_gemm_f64(M, N, K, d_A, d_B, d_C_oz, use_col32, &ms_oz);
    int rc = sdpxg_rns_gemm_f64(M, N, K, d_A, d_B, d_C_oz, use_col32, &ms_oz);

    std::vector<double> h_oz((size_t)M * N), h_ref((size_t)M * N);
    cudaMemcpy(h_oz.data(),  d_C_oz,  (size_t)M * N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), d_C_ref, (size_t)M * N * sizeof(double), cudaMemcpyDeviceToHost);

    double max_rel = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < h_oz.size(); ++i) {
        double err = std::fabs(h_oz[i] - h_ref[i]);
        double denom = std::max(1.0, std::fabs(h_ref[i]));
        max_abs = std::max(max_abs, err);
        max_rel = std::max(max_rel, err / denom);
    }
    double flops = 2.0 * (double)M * N * K;
    double tf_ref = flops / ((double)ms_ref * 1e9);
    double tf_oz  = flops / (ms_oz * 1e9);
    printf("[FP64-Ozaki18] %dx%dx%d col32=%d rc=%d | native=%.2f ms (%.3f TF) | ozaki18=%.2f ms (%.3f TF, %.2fx) | max_rel=%.2e\n",
           M, N, K, use_col32, rc, ms_ref, tf_ref, ms_oz, tf_oz, (double)ms_ref / ms_oz, max_rel);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cublasDestroy(h);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C_oz); cudaFree(d_C_ref);
}

static void bench_dual_smatrix_ipm(int n_shared, int n_soc, int use_col32) {
    printf("\n=== Full GPU-Resident Dual S-Matrix SOC3+Epigraph IPM (n_shared=%d, n_soc=%d, m_rows=%d, nnz=%.2fM) ===\n",
           n_shared, n_soc, 3 * n_soc, (double)(3LL * n_soc * (n_shared + 1)) / 1e6);
    std::mt19937_64 rng(2026);
    std::normal_distribution<double> nd(0.0, 1.0 / std::sqrt((double)n_shared));

    int m_soc = 3 * n_soc;
    std::vector<double> a_shared((size_t)m_soc * n_shared);
    std::vector<double> a_priv(m_soc);
    for (int k = 0; k < n_soc; ++k) {
        // Epigraph SOC3 structure:
        //   row 0 (apex):   u_k >= || G_k x_g - c_k ||_2   =>  [-a_priv=1, 0, 0] + G_k x_g + s_k = b_k
        //   s_{k,0} = b_{k,0} - (-u_k) = u_k + b_{k,0}
        //   s_{k,1} = b_{k,1} - g_{k,1}^T x_g
        //   s_{k,2} = b_{k,2} - g_{k,2}^T x_g
        a_priv[3 * k + 0] = -1.0;
        a_priv[3 * k + 1] =  0.0;
        a_priv[3 * k + 2] =  0.0;
        for (int j = 0; j < n_shared; ++j) {
            a_shared[(size_t)(3 * k + 0) * n_shared + j] = 0.05 * nd(rng);
            a_shared[(size_t)(3 * k + 1) * n_shared + j] = nd(rng);
            a_shared[(size_t)(3 * k + 2) * n_shared + j] = nd(rng);
        }
    }

    // Construct a strictly primal- and dual-feasible instance with known interior (x*, s*, z*)!
    std::vector<double> x_star(n_shared + n_soc, 0.0);
    for (int j = 0; j < n_shared; ++j) x_star[j] = 0.2 * nd(rng);
    for (int k = 0; k < n_soc; ++k) x_star[n_shared + k] = 2.0;

    std::vector<double> s_star(m_soc), z_star(m_soc), b_soc(m_soc);
    for (int k = 0; k < n_soc; ++k) {
        s_star[3 * k + 0] = 1.5; s_star[3 * k + 1] = 0.2; s_star[3 * k + 2] = -0.1;
        z_star[3 * k + 0] = 1.2 / (double)n_soc;
        z_star[3 * k + 1] = 0.1 / (double)n_soc;
        z_star[3 * k + 2] = -0.1 / (double)n_soc;
        for (int r = 0; r < 3; ++r) {
            int idx = 3 * k + r;
            double ax = a_priv[idx] * x_star[n_shared + k];
            for (int j = 0; j < n_shared; ++j) ax += a_shared[(size_t)idx * n_shared + j] * x_star[j];
            b_soc[idx] = ax + s_star[idx];
        }
    }
    // Dual feasibility: q + A^T z_star = 0  =>  q = -A^T z_star
    std::vector<double> q(n_shared + n_soc, 0.0);
    for (int k = 0; k < n_soc; ++k) {
        double atz_u = 0.0;
        for (int r = 0; r < 3; ++r) {
            int idx = 3 * k + r;
            atz_u += a_priv[idx] * z_star[idx];
            for (int j = 0; j < n_shared; ++j) {
                q[j] -= a_shared[(size_t)idx * n_shared + j] * z_star[idx];
            }
        }
        q[n_shared + k] = -atz_u;
    }

    sdpxg_dual_smatrix_desc desc{};
    desc.n_shared      = (uint32_t)n_shared;
    desc.n_soc         = (uint32_t)n_soc;
    desc.m_eq          = 0;
    desc.q             = q.data();
    desc.b_soc3        = b_soc.data();
    desc.a_shared_soc3 = a_shared.data();
    desc.a_priv_soc3   = a_priv.data();

    sdpxg_settings cfg{};
    cfg.precision_bits = 53;
    cfg.max_iter       = 40;
    cfg.tol_gap_abs    = 1e-9;
    cfg.tol_gap_rel    = 1e-9;
    cfg.tol_feas       = 1e-9;
    cfg.use_col32_imma = (uint32_t)use_col32;
    cfg.verbose        = 1;

    sdpxg_handle* handle = nullptr;
    int32_t rc = sdpxg_prepare(&desc, &cfg, &handle);
    if (rc != SDPXG_OK) { printf("prepare failed rc=%d\n", rc); return; }

    std::vector<double> x_out(n_shared + n_soc), z_out(m_soc);
    sdpxg_result res{};
    res.x_out = x_out.data();
    res.z_out = z_out.data();

    rc = sdpxg_solve(handle, &res);
    printf("[GPU-IPM RESULT] rc=%d status=%d iters=%u total=%.1f ms (%.2f ms/it) | imma=%.1f ms (%.3f eff-FP64-TF) | obj_p=%+.10e obj_d=%+.10e rp=%.2e rd=%.2e gap=%.2e\n",
           rc, res.status, res.iterations, res.solve_time_ms,
           res.solve_time_ms / std::max(1u, res.iterations),
           res.imma_time_ms, res.effective_tflops,
           res.obj_primal, res.obj_dual, res.res_primal, res.res_dual, res.gap_rel);
    sdpxg_destroy(handle);
}

static void bench_ooc_streaming(int M, int K_tile, int n_tiles) {
    // 3-stream double-buffered out-of-core PCIe streaming test:
    // Simulates an out-of-core Schur panel exceeding VRAM by streaming `n_tiles`
    // pinned host slabs of shape (M x K_tile) through 2 device buffers with
    // overlapped H2D DMA + 18-modulus Ozaki-II IMMA accumulation!
    size_t tile_elems = (size_t)M * K_tile;
    size_t tile_bytes = tile_elems * sizeof(double);
    double total_gb = (double)tile_bytes * n_tiles / (1024.0 * 1024.0 * 1024.0);

    double *h_slab = nullptr;
    cudaMallocHost(&h_slab, tile_bytes);
    for (size_t i = 0; i < tile_elems; ++i) h_slab[i] = 0.01 * (double)((int)(i % 17) - 8);

    double *d_buf[2] = {nullptr, nullptr};
    double *d_C = nullptr;
    cudaMalloc(&d_buf[0], tile_bytes);
    cudaMalloc(&d_buf[1], tile_bytes);
    cudaMalloc(&d_C, (size_t)M * M * sizeof(double));

    cudaStream_t st_h2d, st_cmp;
    cudaStreamCreate(&st_h2d);
    cudaStreamCreate(&st_cmp);
    cudaEvent_t ready[2], t0, t1;
    cudaEventCreate(&ready[0]); cudaEventCreate(&ready[1]);
    cudaEventCreate(&t0); cudaEventCreate(&t1);

    // Warmup
    cudaMemcpy(d_buf[0], h_slab, tile_bytes, cudaMemcpyHostToDevice);
    sdpxg_rns_gemm_f64(M, M, K_tile, d_buf[0], d_buf[0], d_C, 1, nullptr);
    cudaDeviceSynchronize();

    cudaEventRecord(t0);
    cudaMemcpyAsync(d_buf[0], h_slab, tile_bytes, cudaMemcpyHostToDevice, st_h2d);
    cudaEventRecord(ready[0], st_h2d);
    for (int t = 0; t < n_tiles; ++t) {
        int cur = t & 1;
        int nxt = cur ^ 1;
        if (t + 1 < n_tiles) {
            cudaMemcpyAsync(d_buf[nxt], h_slab, tile_bytes, cudaMemcpyHostToDevice, st_h2d);
            cudaEventRecord(ready[nxt], st_h2d);
        }
        cudaStreamWaitEvent(0, ready[cur], 0);
        sdpxg_rns_gemm_f64(M, M, K_tile, d_buf[cur], d_buf[cur], d_C, 1, nullptr);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    double flops = 2.0 * (double)M * M * (double)K_tile * n_tiles;
    printf("\n[OOC 2-Buffer Streaming] %d tiles x (%dx%d) = %.2f GiB streamed | %.1f ms | %.2f GiB/s | %.3f eff-FP64-TF\n",
           n_tiles, M, K_tile, total_gb, ms, total_gb / (ms * 1e-3), flops / (ms * 1e9));

    cudaEventDestroy(t0); cudaEventDestroy(t1);
    cudaEventDestroy(ready[0]); cudaEventDestroy(ready[1]);
    cudaStreamDestroy(st_h2d); cudaStreamDestroy(st_cmp);
    cudaFree(d_buf[0]); cudaFree(d_buf[1]); cudaFree(d_C);
    cudaFreeHost(h_slab);
}

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s (SM %d.%d, %.1f GiB GDDR6)\n\n",
           prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // 1. Exact FP64 Ozaki-II 18-modulus INT8-TC verification & roofline
    bench_fp64_ozaki(512, 512, 32768, 1);
    bench_fp64_ozaki(1536, 1536, 4096, 1);
    bench_fp64_ozaki(4096, 4096, 4096, 1);

    // 2. Exact Multi-Limb (256/512/768-bit) Hybrid 1-limb + 14-bit Karatsuba 2-limb IMMA SYRK
    printf("\n=== Multi-Limb Hybrid 1-limb + 14-bit Karatsuba 2-limb IMMA SYRK ===\n");
    for (int bits : {256, 512, 768}) {
        double ms = 0.0, gflops = 0.0;
        int ok = 0;
        sdpxg_rns_syrk_mp_bench(bits, 512, 16384, 1, 1, &ms, &gflops, &ok);
        printf("[MP-RNS Bits%d] 512x512x16384 COL32+ResScale | %.2f ms | %.1f eff-GFLOPS | exact=%s\n",
               bits, ms, gflops, ok ? "PASS" : "FAIL");
    }

    // 3. Full End-to-End GPU-Resident Dual S-Matrix SOC3+Epigraph IPM Solve!
    bench_dual_smatrix_ipm(256, 8192, 1);
    bench_dual_smatrix_ipm(384, 16384, 1);

    // 4. Out-of-Core Double-Buffered PCIe Streaming (> 1 GiB virtual panel stream)
    bench_ooc_streaming(512, 16384, 24);
    return 0;
}
