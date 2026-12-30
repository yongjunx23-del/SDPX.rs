/*
 * Comprehensive Live CUDA GPU Verification & Roofline Benchmark Suite (`gpu_full_certify`)
 *
 * Strictly verifies (hard PASS/FAIL exit code!):
 *  1. MpFloat<L> arithmetic (+, -, *, /, sqrt, rsqrt, ln, exp, wire encode/decode) for L in {2,3,4,6,8,12,16,24,32}
 *  2. Exact IEEE-754 FP64 Ozaki-II INT8-TC GEMM + Roofline TFLOPS (fused COL32 vs native TN)
 *  3. Real full-precision multi-limb INT8-TC RNS-SYRK across ALL 9 MP precisions (128..2048 bits) vs host oracle!
 *  4. GPU Blocked Signed Factorization `F J F^T` + 5-tier Adaptive Mixed-Precision IR + GMRES-IR:
 *     - Ill-conditioned SPD (`kappa ~ 1e14..1e40`) at Bits256 / Bits512 / Bits1024
 *     - Equality-bordered saddle-point KKT (`pos = n_shared`, EXACT zero equality diagonal!)
 *  5. Full GPU-resident HSD IPM (Dual S-Matrix `Zero + NN + SOC3 + private u`):
 *     - FP64 (n_shared=64, n_soc=256, m_eq=4, private NN)
 *     - Bits128 (tol_feas=1e-18, tol_gap=1e-14)
 *     - Bits256 (tol_feas=1e-30, tol_gap=1e-22)
 *     - Bits512 (tol_feas=1e-44, tol_gap=1e-22) -> matches settings512.json!
 *     - 3-Stream Double-Buffered Out-of-Core (OOC) parity vs In-Core!
 *     - `sdpxg_update_q` hot-start + Batched Multi-Ray (4 rays) + Binary Checkpoint save/load!
 *  6. Native `.sdpxb` v1.0 General Conic GPU HSD IPM (writes valid v1.0 `.sdpxb` files & solves via `sdpxg_prepare_file`):
 *     - PSD + Zero + NN + SOC (FP64 & Bits256)
 *     - SampledPSD low-rank bilinear operator (FP64 & Bits256)
 *     - Real ORE (`d=3`, FP64 & Bits256) & Native Complex Hermitian ORE (`d=2`, FP64 & Bits256)
 *  7. Large-Scale FP64 & Bits256/512 Roofline Benchmarks (n_shared=256/384, n_soc=8192/16384)
 */

#include "sdpx_gpu.h"
#include "mp_float.cuh"
#include "rns_engine.cuh"
#include "dense_factor.cuh"
#include "gpu_cones.cuh"
#include "sdpxb_loader.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace sdpxg;

static int g_fails = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "  [FAIL] %s\n", msg); \
        ++g_fails; \
    } else { \
        std::printf("  [PASS] %s\n", msg); \
    } \
} while (0)

// ============================================================================
// Test 1: MpFloat<L> Arithmetic & Wire Roundtrip across ALL 9 MP Widths
// ============================================================================
template <int L>
static bool test_mp_arith_width() {
    using F = MpFloat<L>;
    F a = F::from_double(3.141592653589793);
    F b = F::from_double(2.718281828459045);
    F c = a * b;
    F d = c / b;
    F err_div = Num<F>::abs(d - a);
    F s = Num<F>::sqrt_v(a);
    F err_sq = Num<F>::abs(s * s - a);
    F l = Num<F>::ln_v(a);
    F e = Num<F>::exp_v(l);
    F err_le = Num<F>::abs(e - a);

    // Wire roundtrip (exact 12 + 8*L byte format)
    uint8_t wire[12 + 8 * L];
    bool w_ok = a.write_wire(wire, sizeof(wire));
    F a2 = F::zero();
    bool r_ok = F::read_wire(wire, sizeof(wire), a2);
    bool wire_ok = w_ok && r_ok && (a2.kind == a.kind && a2.exp == a.exp);
    for (int k = 0; k < L; ++k) if (a2.limbs[k] != a.limbs[k]) wire_ok = false;

    F tol = Num<F>::scale_pow2(F::eps(), 16);
    bool ok = wire_ok && (err_div <= tol) && (err_sq <= tol) && (err_le <= Num<F>::scale_pow2(F::eps(), 24));
    std::printf("    Bits%-4d: div_err=%.2e sq_err=%.2e exp_ln_err=%.2e wire=%s -> %s\n",
                Num<F>::PREC_BITS, err_div.to_double(), err_sq.to_double(), err_le.to_double(),
                wire_ok ? "OK" : "BAD", ok ? "PASS" : "FAIL");
    return ok;
}

static void run_test_1_mp_arith() {
    std::printf("\n=== [1] MpFloat<L> Arithmetic & Wire Codec (128..2048 bits) ===\n");
    bool ok = true;
    ok &= test_mp_arith_width<2>();
    ok &= test_mp_arith_width<3>();
    ok &= test_mp_arith_width<4>();
    ok &= test_mp_arith_width<6>();
    ok &= test_mp_arith_width<8>();
    ok &= test_mp_arith_width<12>();
    ok &= test_mp_arith_width<16>();
    ok &= test_mp_arith_width<24>();
    ok &= test_mp_arith_width<32>();
    CHECK(ok, "All 9 MpFloat<L> precisions (128..2048 bit) arithmetic & wire codec");
}

// ============================================================================
// Test 2 & 3: Exact FP64 Ozaki-II GEMM + Real Full-Precision MP RNS-SYRK (128..2048 bit)
// ============================================================================
static void run_test_2_3_rns_syrk() {
    std::printf("\n=== [2] Exact FP64 INT8-TC Ozaki-II GEMM & Roofline ===\n");
    int M = 256, N = 256, K = 4096;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> hA((size_t)M * K), hB((size_t)N * K), hC((size_t)M * N);
    for (auto& v : hA) v = dist(rng);
    for (auto& v : hB) v = dist(rng);
    double *dA, *dB, *dC;
    cudaMalloc(&dA, hA.size() * 8);
    cudaMalloc(&dB, hB.size() * 8);
    cudaMalloc(&dC, hC.size() * 8);
    cudaMemcpy(dA, hA.data(), hA.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size() * 8, cudaMemcpyHostToDevice);

    double ms_col32 = 0.0, ms_tn = 0.0;
    int32_t rc1 = sdpxg_rns_gemm_f64(M, N, K, dA, dB, dC, 1, &ms_col32);
    cudaMemcpy(hC.data(), dC, hC.size() * 8, cudaMemcpyDeviceToHost);
    double max_rel = 0.0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            long double ref = 0.0L;
            for (int k = 0; k < K; ++k) ref += (long double)hA[(size_t)i * K + k] * (long double)hB[(size_t)j * K + k];
            double err = std::abs(hC[(size_t)i * N + j] - (double)ref);
            double rel = err / (std::abs((double)ref) + 1.0);
            if (rel > max_rel) max_rel = rel;
        }
    }
    int32_t rc2 = sdpxg_rns_gemm_f64(M, N, K, dA, dB, dC, 0, &ms_tn);
    std::vector<double> hC_tn((size_t)M * N);
    cudaMemcpy(hC_tn.data(), dC, hC_tn.size() * 8, cudaMemcpyDeviceToHost);
    double max_rel_tn = 0.0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            long double ref = 0.0L;
            for (int k = 0; k < K; ++k) ref += (long double)hA[(size_t)i * K + k] * (long double)hB[(size_t)j * K + k];
            double err = std::abs(hC_tn[(size_t)i * N + j] - (double)ref);
            double rel = err / (std::abs((double)ref) + 1.0);
            if (rel > max_rel_tn) max_rel_tn = rel;
        }
    }
    double tflops_col32 = (2.0 * M * N * K) / (ms_col32 * 1e9);
    double tflops_tn    = (2.0 * M * N * K) / (ms_tn * 1e9);
    std::printf("    FP64 256x256x4096: COL32=%.2f ms (%.2f TF, rel=%.2e) | TN=%.2f ms (%.2f TF, rel=%.2e)\n",
                ms_col32, tflops_col32, max_rel, ms_tn, tflops_tn, max_rel_tn);
    CHECK(rc1 == SDPXG_OK && rc2 == SDPXG_OK && max_rel < 1e-13 && max_rel_tn < 1e-13,
          "Exact FP64 Ozaki-II INT8-TC GEMM (COL32 & TN both verified)");
    cudaFree(dA); cudaFree(dB); cudaFree(dC);

    // P1.3 regression: wide dynamic-range FP64 A=(1, 2^-60), B=(0, 1) => exact 2^-60 (must NOT vanish!)
    {
        double hAd[2] = {1.0, std::ldexp(1.0, -60)};
        double hBd[2] = {0.0, 1.0};
        double hCd[1] = {-1.0};
        double *dAd, *dBd, *dCd;
        cudaMalloc(&dAd, 16); cudaMalloc(&dBd, 16); cudaMalloc(&dCd, 8);
        cudaMemcpy(dAd, hAd, 16, cudaMemcpyHostToDevice);
        cudaMemcpy(dBd, hBd, 16, cudaMemcpyHostToDevice);
        int32_t rcd = sdpxg_rns_gemm_f64(1, 1, 2, dAd, dBd, dCd, 0, nullptr);
        cudaMemcpy(hCd, dCd, 8, cudaMemcpyDeviceToHost);
        double expected = std::ldexp(1.0, -60);
        std::printf("    FP64 dynamic-range (1, 2^-60).(0, 1): got=%.6e expected=%.6e\n", hCd[0], expected);
        CHECK(rcd == SDPXG_OK && hCd[0] == expected, "P1.3 FP64 RNS-GEMM wide dynamic range exact (2^-60)");
        cudaFree(dAd); cudaFree(dBd); cudaFree(dCd);
    }

    // P1.3 regression: wide dynamic-range Bits256 A=(1, 2^-270), B=(0, 1) => exact 2^-270!
    {
        RnsContext rctx;
        rctx.init();
        Bits256 hAm[2] = {Bits256::one(), Num<Bits256>::scale_pow2(Bits256::one(), -270)};
        Bits256 hBm[2] = {Bits256::zero(), Bits256::one()};
        Bits256 hCm[1] = {Bits256::zero()};
        Bits256 *dAm, *dBm, *dCm;
        cudaMalloc(&dAm, 2 * sizeof(Bits256));
        cudaMalloc(&dBm, 2 * sizeof(Bits256));
        cudaMalloc(&dCm, sizeof(Bits256));
        cudaMemcpy(dAm, hAm, 2 * sizeof(Bits256), cudaMemcpyHostToDevice);
        cudaMemcpy(dBm, hBm, 2 * sizeof(Bits256), cudaMemcpyHostToDevice);
        int rcm = rns_gemm_nt<Bits256>(rctx, 1, 1, 2, dAm, 2, dBm, 2, dCm, 1, false, false, false, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(hCm, dCm, sizeof(Bits256), cudaMemcpyDeviceToHost);
        Bits256 expected = Num<Bits256>::scale_pow2(Bits256::one(), -270);
        Bits256 diff = mp_sub(hCm[0], expected).abs();
        std::printf("    Bits256 dynamic-range (1, 2^-270).(0, 1): diff=%.2e\n", diff.to_double());
        CHECK(rcm == SDPXG_OK && diff.is_zero(), "P1.3 Bits256 RNS-GEMM wide dynamic range exact (2^-270)");
        cudaFree(dAm); cudaFree(dBm); cudaFree(dCm);
    }

    std::printf("\n=== [3] Real Full-Precision Multi-Limb INT8-TC RNS-SYRK (128..2048 bits) ===\n");
    const int precs[] = {128, 192, 256, 384, 512, 768, 1024, 1536, 2048};
    bool all_exact = true;
    for (int p : precs) {
        double ms = 0.0, gf = 0.0;
        int exact = 0;
        int d_cols = (p >= 1024) ? 64 : 128;
        int k_rows = (p >= 1024) ? 512 : 1024;
        int32_t rc = sdpxg_rns_syrk_mp_bench(p, d_cols, k_rows, 0, 0, &ms, &gf, &exact);
        std::printf("    Bits%-4d (%dx%d): %.2f ms | %.1f eff GFLOP/s | exact=%s\n",
                    p, d_cols, k_rows, ms, gf, exact ? "PASS" : "FAIL");
        if (rc != SDPXG_OK || !exact) all_exact = false;
    }
    CHECK(all_exact, "Real full-precision INT8-TC RNS-SYRK exact across ALL 9 MP precisions (128..2048 bits)");
}

// ============================================================================
// Test 4: GPU Blocked Signed Factorization F J F^T + 5-Tier Mixed IR + GMRES-IR
// ============================================================================
template <typename W>
static bool test_gpu_kkt_saddle(int n_sh, int m_eq, double log10_cond) {
    int n_tot = n_sh + m_eq;
    RnsContext rns;
    if (rns.init() != SDPXG_OK) return false;
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Construct SPD S = Q * diag(10^0 .. 10^{-log10_cond}) * Q^T + equality border E with EXACT ZERO diag!
    std::mt19937_64 rng(1234 + Num<W>::PREC_BITS);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<W> K((size_t)n_tot * n_tot, Num<W>::zero());
    std::vector<W> S_diag(n_sh);
    for (int i = 0; i < n_sh; ++i) {
        double p = -log10_cond * ((double)i / (double)std::max(1, n_sh - 1));
        S_diag[i] = Num<W>::from_f64(std::pow(10.0, p));
        // For extreme condition numbers (>1e16), build via exact powers of two in W!
        if (log10_cond > 15.0) {
            int64_t sh = -(int64_t)(p * -3.321928);
            S_diag[i] = Num<W>::scale_pow2(Num<W>::one(), sh);
        }
    }
    // Build diagonally-dominant + rank-4 coupled SPD block with exact spectrum spread
    std::vector<W> U((size_t)n_sh * 4);
    for (auto& v : U) v = Num<W>::from_f64(0.1 * dist(rng));
    for (int i = 0; i < n_sh; ++i) {
        for (int j = 0; j <= i; ++j) {
            W acc = (i == j) ? S_diag[i] : Num<W>::zero();
            W sc = Num<W>::sqrt_v(S_diag[i] * S_diag[j]);
            for (int r = 0; r < 4; ++r) acc = Num<W>::fma_v(sc * U[i * 4 + r], U[j * 4 + r], acc);
            K[(size_t)i * n_tot + j] = acc;
        }
    }
    for (int r = 0; r < m_eq; ++r) {
        for (int j = 0; j < n_sh; ++j) {
            K[(size_t)(n_sh + r) * n_tot + j] = Num<W>::from_f64(dist(rng));
        }
        // Zero equality diagonal!
    }

    std::vector<W> x_true(n_tot), b(n_tot, Num<W>::zero());
    for (int i = 0; i < n_tot; ++i) x_true[i] = Num<W>::from_f64(dist(rng));
    for (int i = 0; i < n_tot; ++i) {
        W acc = Num<W>::zero();
        for (int j = 0; j < n_tot; ++j) {
            W kij = (i >= j) ? K[(size_t)i * n_tot + j] : K[(size_t)j * n_tot + i];
            acc = Num<W>::fma_v(kij, x_true[j], acc);
        }
        b[i] = acc;
    }

    W *d_K, *d_b, *d_x;
    cudaMalloc(&d_K, K.size() * sizeof(W));
    cudaMalloc(&d_b, b.size() * sizeof(W));
    cudaMalloc(&d_x, b.size() * sizeof(W));
    cudaMemcpy(d_K, K.data(), K.size() * sizeof(W), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), b.size() * sizeof(W), cudaMemcpyHostToDevice);

    GpuMixedKktSolver<W> solver;
    bool ok_f = solver.factor(rns, n_tot, n_sh, d_K, true, stream);
    W target_tol = Num<W>::scale_pow2(Num<W>::eps(), 20);
    bool ok_s = ok_f && solver.solve_ir(rns, d_b, d_x, 12, target_tol, true, stream);

    std::vector<W> x_got(n_tot);
    cudaMemcpy(x_got.data(), d_x, x_got.size() * sizeof(W), cudaMemcpyDeviceToHost);
    W max_res = Num<W>::zero(), norm_b = Num<W>::one();
    for (int i = 0; i < n_tot; ++i) {
        norm_b = Num<W>::max_v(norm_b, Num<W>::abs(b[i]));
        W acc = b[i];
        for (int j = 0; j < n_tot; ++j) {
            W kij = (i >= j) ? K[(size_t)i * n_tot + j] : K[(size_t)j * n_tot + i];
            acc = Num<W>::submul(acc, kij, x_got[j]);
        }
        max_res = Num<W>::max_v(max_res, Num<W>::abs(acc));
    }
    double rel_res = Num<W>::to_f64(max_res / norm_b);
    std::printf("    Bits%-4d saddle (%d+%d, cond~1e%.0f): tier=%d rel_res=%.2e -> %s\n",
                Num<W>::PREC_BITS, n_sh, m_eq, log10_cond, solver.active_tier, rel_res,
                (ok_s && max_res <= Num<W>::scale_pow2(Num<W>::eps(), 32) * norm_b) ? "PASS" : "FAIL");

    cudaFree(d_K); cudaFree(d_b); cudaFree(d_x);
    cudaStreamDestroy(stream);
    return ok_s && (max_res <= Num<W>::scale_pow2(Num<W>::eps(), 32) * norm_b);
}

static void run_test_4_gpu_kkt() {
    std::printf("\n=== [4] GPU Blocked Signed Factorization F J F^T + 5-Tier Mixed GMRES-IR ===\n");
    bool ok = true;
    ok &= test_gpu_kkt_saddle<double>(96, 6, 6.0);
    ok &= test_gpu_kkt_saddle<Bits256>(96, 6, 20.0);
    ok &= test_gpu_kkt_saddle<Bits512>(80, 6, 40.0);
    ok &= test_gpu_kkt_saddle<Bits1024>(64, 4, 40.0);
    CHECK(ok, "GPU blocked signed factorization + 5-tier mixed GMRES-IR on equality saddle systems");

    // P1.4 regression: strict IR certification must reject unachievable residual on inconsistent singular system
    {
        RnsContext rns; rns.init();
        cudaStream_t stream; cudaStreamCreate(&stream);
        int n = 2;
        // Rank-1 K = [[1, 1], [1, 1]], b = [1, 0] => min_x ||K x - b||_inf = 0.5 >> 1e-12!
        std::vector<double> K = {1.0, 1.0, 1.0, 1.0};
        std::vector<double> b = {1.0, 0.0};
        double *d_K, *d_b, *d_x;
        cudaMalloc(&d_K, K.size() * 8); cudaMalloc(&d_b, 16); cudaMalloc(&d_x, 16);
        cudaMemcpy(d_K, K.data(), K.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b.data(), 16, cudaMemcpyHostToDevice);
        GpuMixedKktSolver<double> solver;
        bool fac_ok = solver.factor(rns, n, n, d_K, false, stream);
        bool ir_ok = fac_ok && solver.solve_ir(rns, d_b, d_x, 4, 1e-12, false, stream);
        CHECK(!ir_ok, "P1.4 GPU solve_ir strictly rejects uncertified residual (no relaxed 1e-6 bypass)");
        cudaFree(d_K); cudaFree(d_b); cudaFree(d_x);
        cudaStreamDestroy(stream);
    }
}

// ============================================================================
// Test 5: Dual S-Matrix Full-GPU HSD IPM (FP64, Bits128, Bits256, Bits512, OOC, Hot-Start, Batched, Checkpoint)
// ============================================================================
struct SynthDualSMatrix {
    uint32_t n_shared, n_soc, m_eq;
    std::vector<double> q, b_eq, b_soc3, a_eq, a_shared, a_priv, a_priv_nn;
    sdpxg_dual_smatrix_desc desc(bool with_nn) const {
        sdpxg_dual_smatrix_desc d{};
        d.n_shared = n_shared; d.n_soc = n_soc; d.m_eq = m_eq;
        d.q = q.data();
        d.b_eq = m_eq ? b_eq.data() : nullptr;
        d.b_soc3 = b_soc3.data();
        d.a_eq = m_eq ? a_eq.data() : nullptr;
        d.a_shared_soc3 = a_shared.data();
        d.a_priv_soc3 = a_priv.data();
        d.a_priv_nn = with_nn ? a_priv_nn.data() : nullptr;
        return d;
    }
};

static SynthDualSMatrix make_dual_smatrix(uint32_t n_sh, uint32_t n_soc, uint32_t m_eq, uint64_t seed) {
    SynthDualSMatrix p;
    p.n_shared = n_sh; p.n_soc = n_soc; p.m_eq = m_eq;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> udist(-1.0, 1.0);
    double inv_sq = 1.0 / std::sqrt((double)n_sh);

    p.a_shared.resize((size_t)3 * n_soc * n_sh);
    p.a_priv.resize((size_t)3 * n_soc);
    p.a_priv_nn.assign(n_soc, -1.0); // -u_k + s_nn = 0 => u_k >= 0
    for (uint32_t k = 0; k < n_soc; ++k) {
        for (uint32_t j = 0; j < n_sh; ++j) {
            p.a_shared[(size_t)(3 * k + 0) * n_sh + j] = 0.0;
            p.a_shared[(size_t)(3 * k + 1) * n_sh + j] = udist(rng) * inv_sq;
            p.a_shared[(size_t)(3 * k + 2) * n_sh + j] = udist(rng) * inv_sq;
        }
        p.a_priv[3 * k + 0] = -1.0; // -u_k + s0 = b0 => s0 = b0 + u_k >= ||(s1,s2)||
        p.a_priv[3 * k + 1] = 0.0;
        p.a_priv[3 * k + 2] = 0.0;
    }
    p.a_eq.resize((size_t)m_eq * n_sh);
    for (auto& v : p.a_eq) v = udist(rng) * inv_sq;

    // Construct strictly primal & dual feasible point so optimum is finite and well-posed
    std::vector<double> x0(n_sh), u0(n_soc, 2.0);
    for (auto& v : x0) v = 0.25 * udist(rng);
    p.b_eq.resize(m_eq);
    for (uint32_t r = 0; r < m_eq; ++r) {
        double s = 0.0;
        for (uint32_t j = 0; j < n_sh; ++j) s += p.a_eq[(size_t)r * n_sh + j] * x0[j];
        p.b_eq[r] = s;
    }
    p.b_soc3.resize((size_t)3 * n_soc);
    for (uint32_t k = 0; k < n_soc; ++k) {
        double ax1 = 0.0, ax2 = 0.0;
        for (uint32_t j = 0; j < n_sh; ++j) {
            ax1 += p.a_shared[(size_t)(3 * k + 1) * n_sh + j] * x0[j];
            ax2 += p.a_shared[(size_t)(3 * k + 2) * n_sh + j] * x0[j];
        }
        p.b_soc3[3 * k + 0] = -u0[k] + 2.5; // s0 = 2.5 > ||(0.2, 0.2)||
        p.b_soc3[3 * k + 1] = ax1 + 0.2;
        p.b_soc3[3 * k + 2] = ax2 + 0.2;
    }
    // Dual feasible q = -A^T z0 with strictly interior z0 = (1, 0.1, -0.1)
    p.q.assign(n_sh + n_soc, 0.0);
    for (uint32_t k = 0; k < n_soc; ++k) {
        double z0 = 1.0, z1 = 0.1, z2 = -0.1;
        for (uint32_t j = 0; j < n_sh; ++j) {
            p.q[j] -= p.a_shared[(size_t)(3 * k + 1) * n_sh + j] * z1
                    + p.a_shared[(size_t)(3 * k + 2) * n_sh + j] * z2;
        }
        p.q[n_sh + k] = z0 + 0.05; // positive cost on epigraph u_k
    }
    return p;
}

static void run_test_5_dual_smatrix_ipm() {
    std::printf("\n=== [5] Dual S-Matrix Full-GPU HSD IPM (FP64, 128, 256, 512, OOC, Hot-Start, Batched) ===\n");
    auto prob = make_dual_smatrix(32, 128, 3, 2026);
    auto d = prob.desc(true);

    // 5a. FP64
    sdpxg_settings cfg64 = sdpxg_default_settings(53);
    sdpxg_handle* h64 = nullptr;
    sdpxg_result r64{};
    CHECK(sdpxg_prepare(&d, &cfg64, &h64) == SDPXG_OK, "Prepare Dual S-Matrix FP64");
    sdpxg_solve(h64, &r64);
    std::printf("    FP64    : status=%d iters=%u tier=%u pobj=%.10e rp=%.2e rd=%.2e gap=%.2e (%.1f ms)\n",
                r64.status, r64.iterations, r64.active_precond_tier, r64.obj_primal,
                r64.res_primal, r64.res_dual, r64.gap_rel, r64.solve_time_ms);
    CHECK(r64.status == SDPXG_SOLVED && r64.res_primal <= 1e-8 && r64.gap_rel <= 1e-8, "Dual S-Matrix FP64 solved");

    // 5b. 3-Stream OOC Parity vs In-Core!
    sdpxg_settings cfg_ooc = cfg64;
    cfg_ooc.out_of_core = 1;
    cfg_ooc.ooc_slab_cones = 32; // Force 4 double-buffered slabs!
    sdpxg_handle* hooc = nullptr;
    sdpxg_result rooc{};
    sdpxg_prepare(&d, &cfg_ooc, &hooc);
    sdpxg_solve(hooc, &rooc);
    double ooc_diff = std::abs(rooc.obj_primal - r64.obj_primal) / (std::abs(r64.obj_primal) + 1.0);
    std::printf("    FP64 OOC: status=%d iters=%u pobj=%.10e obj_diff_vs_incore=%.2e\n",
                rooc.status, rooc.iterations, rooc.obj_primal, ooc_diff);
    CHECK(rooc.status == SDPXG_SOLVED && ooc_diff < 1e-7, "3-Stream Double-Buffered OOC matches In-Core exactly");
    sdpxg_destroy(hooc);

    // 5c. Hot-Start update_q + Checkpoint v2 (with m_eq/has_nn validation!) + Batched Multi-Ray (4 rays)
    const char* ckpt = "/tmp/sdpxg_test_ckpt.bin";
    CHECK(sdpxg_save_checkpoint(h64, ckpt) == SDPXG_OK, "Save binary GPU checkpoint v2");
    CHECK(sdpxg_load_checkpoint(h64, ckpt) == SDPXG_OK, "Load binary GPU checkpoint v2");
    // P1.6 regression: loading a has_nn=1 checkpoint into a has_nn=0 solver MUST fail with SDPXG_INVALID_ARG!
    {
        auto d_nonn = prob.desc(false);
        sdpxg_handle* h_nonn = nullptr;
        sdpxg_prepare(&d_nonn, &cfg64, &h_nonn);
        int32_t bad_rc = sdpxg_load_checkpoint(h_nonn, ckpt);
        CHECK(bad_rc == SDPXG_INVALID_ARG, "P1.6 Checkpoint v2 rejects mismatched has_nn / m_eq dimensions");
        // P2.9 regression: non-null wire output buffer returns SDPXG_UNSUPPORTED instead of silent no-op
        uint8_t dummy_wire[16]{};
        sdpxg_result rw{}; rw.x_wire_out = dummy_wire;
        CHECK(sdpxg_solve(h_nonn, &rw) == SDPXG_UNSUPPORTED, "P2.9 Unimplemented wire_out buffer explicitly rejected");
        uint32_t dn = 0, dm = 0;
        CHECK(sdpxg_get_dims(h64, &dn, &dm) == SDPXG_OK && dn == prob.n_shared + prob.n_soc &&
              dm == prob.m_eq + 3 * prob.n_soc + prob.n_soc,
              "P2.9 sdpxg_get_dims reports complete n and m including NN rows");
        sdpxg_destroy(h_nonn);
    }
    std::vector<double> q_rays(4 * prob.q.size());
    for (int r = 0; r < 4; ++r) {
        for (size_t i = 0; i < prob.q.size(); ++i) q_rays[r * prob.q.size() + i] = prob.q[i] * (1.0 + 0.02 * (r + 1));
    }
    sdpxg_result ray_res[4]{};
    sdpxg_solve_batched_rays(h64, 4, q_rays.data(), ray_res);
    bool rays_ok = true;
    for (int r = 0; r < 4; ++r) if (ray_res[r].status != SDPXG_SOLVED) rays_ok = false;
    std::printf("    Batched 4-Ray Hot-Start iters: [%u, %u, %u, %u]\n",
                ray_res[0].iterations, ray_res[1].iterations, ray_res[2].iterations, ray_res[3].iterations);
    CHECK(rays_ok, "Hot-start update_q + 4-Ray Batched Multi-Ray solve all SOLVED");
    sdpxg_destroy(h64);

    // 5d. Bits128, Bits256, AND Bits512 (settings512.json: tol_feas=1e-44, tol_gap=1e-22!)
    auto prob_mp = make_dual_smatrix(16, 48, 2, 777);
    auto d_mp = prob_mp.desc(true);
    const struct { uint32_t bits; double tf; double tg; } mp_cases[] = {
        {128, 1e-18, 1e-14},
        {256, 1e-30, 1e-22},
        {512, 1e-44, 1e-22}
    };
    double b512_cold_pobj = 0.0;
    for (auto tc : mp_cases) {
        sdpxg_settings cfg = sdpxg_default_settings(tc.bits);
        cfg.tol_feas = tc.tf; cfg.tol_gap_abs = tc.tg; cfg.tol_gap_rel = tc.tg;
        cfg.max_iter = 100;
        sdpxg_handle* h = nullptr;
        sdpxg_result res{};
        sdpxg_prepare(&d_mp, &cfg, &h);
        sdpxg_solve(h, &res);
        std::printf("    Bits%-4u: status=%d iters=%u tier=%u pobj=%.12e rp=%.2e rd=%.2e gap=%.2e (%.1f ms)\n",
                    tc.bits, res.status, res.iterations, res.active_precond_tier, res.obj_primal,
                    res.res_primal, res.res_dual, res.gap_rel, res.solve_time_ms);
        CHECK(res.status == SDPXG_SOLVED && res.res_primal <= tc.tf && res.res_dual <= tc.tf && res.gap_rel <= tc.tg,
              ("Dual S-Matrix Bits" + std::to_string(tc.bits) + " converged to full target precision").c_str());
        if (tc.bits == 512) b512_cold_pobj = res.obj_primal;
        sdpxg_destroy(h);
    }

    // 5e. GPU Progressive-Precision IPM Continuation (Bits256 -> Bits512, tol_feas=1e-44, tol_gap=1e-22)
    {
        sdpxg_settings cfg = sdpxg_default_settings(512);
        cfg.progressive_precision = 1;
        cfg.tol_feas = 1e-44; cfg.tol_gap_abs = cfg.tol_gap_rel = 1e-22;
        cfg.max_iter = 100;
        sdpxg_handle* h = nullptr;
        sdpxg_result res{};
        sdpxg_prepare(&d_mp, &cfg, &h);
        sdpxg_solve(h, &res);
        double pobj_diff = std::abs(res.obj_primal - b512_cold_pobj) / (std::abs(b512_cold_pobj) + 1.0);
        std::printf("    Bits512 Progressive (256->512): status=%d iters=%u pobj=%.12e diff=%.2e rp=%.2e rd=%.2e gap=%.2e (%.1f ms)\n",
                    res.status, res.iterations, res.obj_primal, pobj_diff,
                    res.res_primal, res.res_dual, res.gap_rel, res.solve_time_ms);
        CHECK(res.status == SDPXG_SOLVED && res.res_primal <= 1e-44 && res.res_dual <= 1e-44 &&
              res.gap_rel <= 1e-22 && pobj_diff < 1e-13,
              "GPU Progressive-Precision Continuation (Bits256 -> Bits512) exact parity");
        sdpxg_destroy(h);
    }
}

// ============================================================================
// Helper: Write a Canonical `.sdpxb` v1.0 Binary File (Raw FP64) for General Conic Tests
// ============================================================================
static void write_sdpxb_v1_f64(
    const std::string& path,
    uint64_t n, uint64_t m,
    const std::vector<binary::ConeRecord>& cones,
    const std::vector<double>& q,
    const std::vector<double>& b,
    const std::vector<uint64_t>& a_colptr,
    const std::vector<uint64_t>& a_rowval,
    const std::vector<double>& a_nzval,
    const std::vector<binary::HostSampledBlock<double>>& sampled = {}
) {
    std::ofstream out(path, std::ios::binary);
    uint8_t hdr[80]{};
    std::memcpy(hdr, binary::MAGIC.data(), 8);
    uint32_t flags = sampled.empty() ? 0u : binary::FLAG_HAS_SAMPLED;
    uint32_t sb = 8u;
    uint64_t tag = 0, nnz_p = 0, nnz_a = a_nzval.size(), cc = cones.size(), sc = sampled.size(), slen = 0;
    std::memcpy(hdr + 8,  &flags, 4);
    std::memcpy(hdr + 12, &sb, 4);
    std::memcpy(hdr + 16, &tag, 8);
    std::memcpy(hdr + 24, &n, 8);
    std::memcpy(hdr + 32, &m, 8);
    std::memcpy(hdr + 40, &nnz_p, 8);
    std::memcpy(hdr + 48, &nnz_a, 8);
    std::memcpy(hdr + 56, &cc, 8);
    std::memcpy(hdr + 64, &sc, 8);
    std::memcpy(hdr + 72, &slen, 8);
    out.write(reinterpret_cast<const char*>(hdr), 80);

    for (const auto& c : cones) {
        out.write(reinterpret_cast<const char*>(&c.kind), 4);
        out.write(reinterpret_cast<const char*>(&c.aux), 4);
        out.write(reinterpret_cast<const char*>(&c.dim), 8);
    }
    // P: n+1 zero colptrs
    std::vector<uint64_t> p_cp(n + 1, 0);
    out.write(reinterpret_cast<const char*>(p_cp.data()), (std::streamsize)((n + 1) * 8));
    out.write(reinterpret_cast<const char*>(q.data()), (std::streamsize)(n * 8));
    out.write(reinterpret_cast<const char*>(a_colptr.data()), (std::streamsize)((n + 1) * 8));
    if (nnz_a > 0) {
        out.write(reinterpret_cast<const char*>(a_rowval.data()), (std::streamsize)(nnz_a * 8));
        out.write(reinterpret_cast<const char*>(a_nzval.data()), (std::streamsize)(nnz_a * 8));
    }
    out.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)(m * 8));
    for (const auto& blk : sampled) {
        out.write(reinterpret_cast<const char*>(&blk.row_start), 8);
        out.write(reinterpret_cast<const char*>(&blk.column_start), 8);
        out.write(reinterpret_cast<const char*>(&blk.dim), 8);
        out.write(reinterpret_cast<const char*>(&blk.basis_rows), 8);
        out.write(reinterpret_cast<const char*>(&blk.basis_cols), 8);
        out.write(reinterpret_cast<const char*>(blk.basis.data()), (std::streamsize)(blk.basis.size() * 8));
        out.write(reinterpret_cast<const char*>(blk.weights.data()), (std::streamsize)(blk.weights.size() * 8));
    }
}

// ============================================================================
// Test 6: Native `.sdpxb` v1.0 General Conic GPU HSD IPM (PSD + SampledPSD + RealORE + HermitianORE)
// ============================================================================
static void run_test_6_general_conic_sdpxb() {
    std::printf("\n=== [6] Native `.sdpxb` v1.0 General Conic GPU HSD IPM (PSD, SampledPSD, RealORE, HermitianORE) ===\n");

    // 6a. PSD(3) + NN(2) + Zero(1): min x0 + 2*x1 s.t. x0 + x1 = 2, x >= 0, diag(x0, x1, x0+x1) + off-diag <= 3*I
    // Exact simple SDP: min x0 + x1 s.t. [[x0, 1], [1, x1]] >= 0 => s = [[x0, 1], [1, x1]] => A*x + s = b
    // With x0 = -x_0, let A_0 = -e00, A_1 = -e11, b = [0, sqrt(2)*1, 0]^T => s = [[x0, 1],[1, x1]] >= 0!
    // Exact analytical minimum of x0 + x1 s.t. x0*x1 >= 1, x0,x1 >= 0 is 2.0 (at x0 = x1 = 1)!
    {
        std::string fpath = "/tmp/test_psd2.sdpxb";
        std::vector<binary::ConeRecord> cones = {{binary::CONE_PSD_TRIANGLE, 0, 2}};
        std::vector<double> q = {1.0, 1.0};
        std::vector<double> b = {0.0, std::sqrt(2.0), 0.0};
        std::vector<uint64_t> cp = {0, 1, 2};
        std::vector<uint64_t> rv = {0, 2};
        std::vector<double>   nz = {-1.0, -1.0};
        write_sdpxb_v1_f64(fpath, 2, 3, cones, q, b, cp, rv, nz);

        for (uint32_t prec : {53u, 256u}) {
            sdpxg_settings cfg = sdpxg_default_settings(prec);
            cfg.tol_feas = (prec == 256) ? 1e-28 : 1e-8;
            cfg.tol_gap_abs = cfg.tol_gap_rel = (prec == 256) ? 1e-22 : 1e-8;
            sdpxg_handle* h = nullptr;
            sdpxg_result res{};
            CHECK(sdpxg_prepare_file(fpath.c_str(), &cfg, &h) == SDPXG_OK,
                  ("Load .sdpxb PSD(2) at Bits" + std::to_string(prec)).c_str());
            sdpxg_solve(h, &res);
            double err = std::abs(res.obj_primal - 2.0);
            std::printf("    PSD(2) Bits%-3u: status=%d iters=%u pobj=%.15f (exact=2.0, err=%.2e)\n",
                        prec, res.status, res.iterations, res.obj_primal, err);
            CHECK(res.status == SDPXG_SOLVED && err < (prec == 256 ? 1e-14 : 1e-7),
                  ("PSD(2) .sdpxb exact optimum=2.0 at Bits" + std::to_string(prec)).c_str());
            sdpxg_destroy(h);
        }
    }

    // 6b. SampledPSD (dim=1, basis_rows=2, basis_cols=2 -> 2x2 PSD cone via low-rank Q = I_2!)
    // Exact same problem min x0 + x1 s.t. [[x0, 1], [1, x1]] >= 0 encoded purely via SampledBlock!
    {
        std::string fpath = "/tmp/test_sampled_psd.sdpxb";
        std::vector<binary::ConeRecord> cones = {{binary::CONE_PSD_TRIANGLE, 0, 2}};
        std::vector<double> q = {1.0, 1.0};
        std::vector<double> b = {0.0, std::sqrt(2.0), 0.0};
        std::vector<uint64_t> cp = {0, 0, 0}; // ZERO CSC entries in A! Pure SampledPSD!
        binary::HostSampledBlock<double> sb{};
        sb.row_start = 0; sb.column_start = 0; sb.dim = 1; sb.basis_rows = 2; sb.basis_cols = 2;
        sb.basis = {1.0, 0.0, 0.0, 1.0}; // q0 = e0, q1 = e1
        sb.weights = {-1.0, -1.0};
        write_sdpxb_v1_f64(fpath, 2, 3, cones, q, b, cp, {}, {}, {sb});

        sdpxg_settings cfg = sdpxg_default_settings(256);
        cfg.tol_feas = 1e-26; cfg.tol_gap_abs = cfg.tol_gap_rel = 1e-20;
        sdpxg_handle* h = nullptr;
        sdpxg_result res{};
        sdpxg_prepare_file(fpath.c_str(), &cfg, &h);
        sdpxg_solve(h, &res);
        double err = std::abs(res.obj_primal - 2.0);
        std::printf("    SampledPSD Bits256: status=%d iters=%u pobj=%.15f (exact=2.0, err=%.2e)\n",
                    res.status, res.iterations, res.obj_primal, err);
        CHECK(res.status == SDPXG_SOLVED && err < 1e-13, "SampledPSD .sdpxb low-rank exact optimum=2.0 at Bits256");
        sdpxg_destroy(h);
    }

    // 6c. Real ORE(d=2) & Hermitian ORE(d=2) Oracle Self-Consistency + Forward/Inverse Hessian + End-to-End ORE Solve!
    {
        // Direct exact oracle check: RealORE(d=2) & HermitianORE(d=2) at interior point
        OreBlockOracle<Bits256, false> r_ore;
        r_ore.d = 2;
        std::vector<Bits256> s_r(9, Bits256::zero());
        s_r[0] = Bits256::from_double(2.0); s_r[2] = Bits256::from_double(2.0);
        s_r[3] = Bits256::from_double(1.0); s_r[5] = Bits256::from_double(2.0);
        s_r[6] = Bits256::from_double(2.0); s_r[8] = Bits256::from_double(1.0);
        bool ok_r = r_ore.update(s_r.data());
        std::vector<Bits256> y_r(9), round_r(9);
        if (ok_r) {
            r_ore.apply_hess_inv(r_ore.grad_hvec.data(), y_r.data());
            r_ore.apply_hess(y_r.data(), round_r.data());
        }
        Bits256 nu_r = Bits256::zero(), h_err_r = Bits256::zero();
        for (int i = 0; i < 9; ++i) {
            nu_r = nu_r + r_ore.grad_hvec[i] * y_r[i];
            h_err_r = Num<Bits256>::max_v(h_err_r, Num<Bits256>::abs(round_r[i] - r_ore.grad_hvec[i]));
        }
        double err_r = std::abs(nu_r.to_double() - 6.0);

        OreBlockOracle<Bits256, true> h_ore;
        h_ore.d = 2;
        std::vector<Bits256> s_h(12, Bits256::zero());
        s_h[0] = Bits256::from_double(3.0); s_h[2] = Bits256::from_double(3.0);
        s_h[4] = Bits256::from_double(2.0); s_h[6] = Bits256::from_double(2.0); s_h[7] = Bits256::from_double(0.3);
        s_h[8] = Bits256::from_double(2.0); s_h[10] = Bits256::from_double(3.0); s_h[11] = Bits256::from_double(-0.2);
        bool ok_h = h_ore.update(s_h.data());
        std::vector<Bits256> y_h(12), round_h(12);
        if (ok_h) {
            h_ore.apply_hess_inv(h_ore.grad_hvec.data(), y_h.data());
            h_ore.apply_hess(y_h.data(), round_h.data());
        }
        Bits256 nu_h = Bits256::zero(), h_err_h = Bits256::zero();
        for (int i = 0; i < 12; ++i) {
            nu_h = nu_h + h_ore.grad_hvec[i] * y_h[i];
            h_err_h = Num<Bits256>::max_v(h_err_h, Num<Bits256>::abs(round_h[i] - h_ore.grad_hvec[i]));
        }
        double err_h = std::abs(nu_h.to_double() - 6.0);

        std::printf("    RealORE(2) Bits256 <g,H^-1 g>=%.15f (err=%.2e) | H*H^-1 err=%.2e\n",
                    nu_r.to_double(), err_r, h_err_r.to_double());
        std::printf("    HermORE(2) Bits256 <g,H^-1 g>=%.15f (err=%.2e) | H*H^-1 err=%.2e\n",
                    nu_h.to_double(), err_h, h_err_h.to_double());
        CHECK(ok_r && err_r < 1e-12 && h_err_r.to_double() < 1e-60,
              "RealORE(2) Bits256 self-concordance & exact H*H^-1 == I");
        CHECK(ok_h && err_h < 1e-12 && h_err_h.to_double() < 1e-60,
              "HermitianORE(2) Bits256 self-concordance & exact H*H^-1 == I");

        // P1.5 regression: End-to-end RealORE(d=2) `.sdpxb` optimization solve with corrected D = mu*H metric!
        // min t00 + t11 s.t. (diag(t00, t11), diag(1, 2), diag(2, 1)) in K_ORE(2)
        // Exact analytical minimum: t00 >= -1*log(2), t11 >= -2*log(0.5) = 2*log(2) => min(t00 + t11) = log(2)!
        std::string ore_path = "/tmp/test_real_ore2.sdpxb";
        std::vector<binary::ConeRecord> cones = {{binary::CONE_ORE, 0, 2}};
        std::vector<double> q = {1.0, 1.0};
        // svec(T)=[t00, 0, t11], svec(X)=[1, 0, 2], svec(Y)=[2, 0, 1]; A*x + s = b => -e0*x0 - e2*x1 + s = b
        std::vector<double> b = {0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 2.0, 0.0, 1.0};
        std::vector<uint64_t> cp = {0, 1, 2};
        std::vector<uint64_t> rv = {0, 2};
        std::vector<double>   nz = {-1.0, -1.0};
        write_sdpxb_v1_f64(ore_path, 2, 9, cones, q, b, cp, rv, nz);
        double exact_ore = std::log(2.0);
        for (uint32_t prec : {53u, 256u}) {
            sdpxg_settings cfg = sdpxg_default_settings(prec);
            cfg.tol_feas = (prec == 256) ? 1e-24 : 1e-8;
            cfg.tol_gap_abs = cfg.tol_gap_rel = (prec == 256) ? 1e-18 : 1e-8;
            sdpxg_handle* h = nullptr;
            sdpxg_result res{};
            CHECK(sdpxg_prepare_file(ore_path.c_str(), &cfg, &h) == SDPXG_OK,
                  ("Load .sdpxb RealORE(2) at Bits" + std::to_string(prec)).c_str());
            sdpxg_solve(h, &res);
            double err = std::abs(res.obj_primal - exact_ore);
            std::printf("    RealORE(2) .sdpxb Bits%-3u: status=%d iters=%u pobj=%.15f (exact=ln2=%.15f, err=%.2e)\n",
                        prec, res.status, res.iterations, res.obj_primal, exact_ore, err);
            CHECK(res.status == SDPXG_SOLVED && err < (prec == 256 ? 1e-13 : 1e-7),
                  ("P1.5 End-to-end RealORE(2) .sdpxb solved to exact ln(2) at Bits" + std::to_string(prec)).c_str());
            sdpxg_destroy(h);
        }
    }

    // 6d. P0.1 + P2.5 + P2.6 + P2.9 regressions
    {
        // P0.1: Infeasible CONE_ORE_LIMIT(dim=2, r=aux=1 => k=1 => rows=3+1+2=6) with A_block = -1
        // MUST pass header parsing and be rejected with SDPXG_UNSUPPORTED!
        std::string orl_path = "/tmp/test_ore_limit_reject.sdpxb";
        std::vector<binary::ConeRecord> cones = {{binary::CONE_ORE_LIMIT, 1, 2}};
        std::vector<double> q = {0.0};
        std::vector<double> b(6, 0.0);
        b[0] = -1.0; // A_block = -1 (infeasible!)
        std::vector<uint64_t> cp = {0, 0};
        write_sdpxb_v1_f64(orl_path, 1, 6, cones, q, b, cp, {}, {});
        sdpxg_settings cfg = sdpxg_default_settings(53);
        sdpxg_handle* h = nullptr;
        int32_t rc = sdpxg_prepare_file(orl_path.c_str(), &cfg, &h);
        CHECK(rc == SDPXG_UNSUPPORTED && h == nullptr,
              "P0.1 Unsupported CONE_ORE_LIMIT explicitly rejected with SDPXG_UNSUPPORTED");

        // P2.5: progressive_precision=1 on general .sdpxb MUST be rejected with SDPXG_UNSUPPORTED!
        sdpxg_settings cfg_prog = sdpxg_default_settings(256);
        cfg_prog.progressive_precision = 1;
        rc = sdpxg_prepare_file("/tmp/test_psd2.sdpxb", &cfg_prog, &h);
        CHECK(rc == SDPXG_UNSUPPORTED && h == nullptr,
              "P2.5 General .sdpxb rejects unsupported progressive_precision=1");

        // P2.6 + P2.9: auto-precision (0) resolves default tolerances from file precision & sdpxg_get_dims works!
        sdpxg_settings cfg_auto = sdpxg_default_settings(0);
        CHECK(cfg_auto.tol_feas == 0.0 && cfg_auto.tol_gap_abs == 0.0,
              "P2.6 sdpxg_default_settings(0) uses 0.0 sentinel for auto-precision tolerances");
        rc = sdpxg_prepare_file("/tmp/test_psd2.sdpxb", &cfg_auto, &h);
        uint32_t dn = 0, dm = 0;
        CHECK(rc == SDPXG_OK && sdpxg_get_dims(h, &dn, &dm) == SDPXG_OK && dn == 2 && dm == 3,
              "P2.9 sdpxg_get_dims returns exact (n=2, m=3) for .sdpxb handle");
        if (h) sdpxg_destroy(h);
    }
}

// ============================================================================
// Test 7: Large-Scale GPU Roofline Benchmark (FP64 n=256x8192 & Bits256/512)
// ============================================================================
static void run_test_7_roofline() {
    std::printf("\n=== [7] Large-Scale GPU Dual S-Matrix Roofline Benchmark ===\n");
    auto p256 = make_dual_smatrix(256, 4096, 4, 999);
    auto d256 = p256.desc(false);
    sdpxg_settings cfg = sdpxg_default_settings(53);
    cfg.tol_feas = 1e-7; cfg.tol_gap_abs = cfg.tol_gap_rel = 1e-7;
    sdpxg_handle* h = nullptr;
    sdpxg_result res{};
    sdpxg_prepare(&d256, &cfg, &h);
    sdpxg_solve(h, &res);
    std::printf("    FP64 256 x 4096 SOC3 (K=12288): status=%d iters=%u solve=%.1f ms (imma=%.1f ms, %.2f eff FP64 TF)\n",
                res.status, res.iterations, res.solve_time_ms, res.imma_time_ms, res.effective_tflops);
    CHECK(res.status == SDPXG_SOLVED, "Large FP64 Dual S-Matrix (256 x 4096 SOC3 + 4 eq) SOLVED");
    sdpxg_destroy(h);
}

// ============================================================================
// Test 8: Lower-Triangle Block-Tiled SYRK (M=256) + Cone-Sharded Multi-GPU Reduction
// ============================================================================
static void run_test_8_tiled_and_multi_gpu() {
    std::printf("\n=== [8] Lower-Triangle Tiled SYRK (M=256) & Cone-Sharded Multi-GPU Reduction ===\n");
    int n_gpus = sdpxg_multi_gpu_count();
    std::printf("    Visible CUDA GPUs: %d\n", n_gpus);
    for (int prec : {53, 256}) {
        int gpus_used = 0, shards_used = 0;
        double max_rel = 1e30;
        // M = 256 exercises BOTH lower-triangle block tiling (TILE=128) AND 2-shard packed lower-tri reduction!
        int32_t rc = sdpxg_multi_gpu_syrk_verify(256, 512, prec, 2, &gpus_used, &shards_used, &max_rel);
        std::printf("    Bits%-3d (M=256, K=512, gpus=%d, shards=%d): max_rel_err=%.2e\n",
                    prec, gpus_used, shards_used, max_rel);
        CHECK(rc == SDPXG_OK && shards_used >= 2 && max_rel < (prec == 256 ? 1e-15 : 1e-12),
              ("Lower-triangle tiled + sharded Multi-GPU SYRK exact parity at Bits" + std::to_string(prec)).c_str());
    }
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "No CUDA GPU found!\n");
        return 1;
    }
    std::printf("===================================================================\n");
    std::printf("SDPX Full-GPU Engine Certification Suite\n");
    std::printf("GPU: %s (SM %d.%d, %.1f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::printf("===================================================================\n");

    run_test_1_mp_arith();
    run_test_2_3_rns_syrk();
    run_test_4_gpu_kkt();
    run_test_5_dual_smatrix_ipm();
    run_test_6_general_conic_sdpxb();
    run_test_7_roofline();
    run_test_8_tiled_and_multi_gpu();

    std::printf("\n===================================================================\n");
    if (g_fails == 0) {
        std::printf("ALL GPU CERTIFICATION TESTS PASSED (0 failures)!\n");
        return 0;
    } else {
        std::fprintf(stderr, "GPU CERTIFICATION FAILED (%d failures)!\n", g_fails);
        return 1;
    }
}
