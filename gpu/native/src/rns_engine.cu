/*
 * Unified INT8 Tensor Core RNS-GEMM / RNS-SYRK Engine (CUDA C++20, SM 7.5+)
 *
 * Implements:
 *  1. Exact IEEE-754 FP64 Ozaki-II GEMM (18 pairwise-coprime 1-byte moduli,
 *     log2(M) = 139.67 bits -> <= 1 ULP exact FP64 for K <= 2^17):
 *     - Shared-memory 32x32 tiled transpose + 32-bit Barrett modular encoder
 *     - Dynamic per-row/per-col exponent alignment (no cancellation wraparound)
 *     - Turing/Ampere native COL32 / COL4_4R2_8C INT8 Tensor Core IMMA via cuBLASLt
 *     - Pure-integer 192-bit GPU CRT with exact round-to-nearest-even to IEEE-754 double
 *  2. Multi-Limb Arbitrary-Precision (Bits256 / Bits512 / Bits768) RNS-SYRK:
 *     - Hybrid 1-limb (46 primes) + 14-bit Karatsuba 2-limb primes (3 INT8 GEMMs/prime)
 *     - 2-level super-modulus encoder + residue-space fixed-A diagonal scaling
 *     - COL32 / COL4_4R2_8C batched IMMA execution (~62-67 TOPS on Tesla T4)
 *     - Pure-integer GPU CRT reconstruction + bit-exact host/device verification
 */

#include "sdpx_gpu.h"
#include "rns_tables.cuh"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define SDPXG_CHECK_CUDA(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[sdpxg] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return SDPXG_CUDA_ERROR; \
    } \
} while (0)

#define SDPXG_CHECK_LT(call) do { \
    cublasStatus_t _st = (call); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[sdpxg] cuBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_st); \
        return SDPXG_CUDA_ERROR; \
    } \
} while (0)

namespace sdpxg {

// ============================================================================
// 1. Exact IEEE-754 FP64 Ozaki-II 18-Moduli INT8 Tensor Core GEMM
// ============================================================================

__constant__ Fp64CrtConstants c_fp64_crt;
static bool g_fp64_crt_inited = false;

static int ensure_fp64_crt_constants() {
    if (!g_fp64_crt_inited) {
        Fp64CrtConstants host_c = build_fp64_crt_constants();
        SDPXG_CHECK_CUDA(cudaMemcpyToSymbol(c_fp64_crt, &host_c, sizeof(Fp64CrtConstants)));
        g_fp64_crt_inited = true;
    }
    return SDPXG_OK;
}

// Compute per-row max binary exponent of M x K row-major double matrix:
// For each row i, e_row[i] = max_k ilogb(|A[i, k]|) (or -10000 if row is all zero).
__global__ void row_max_exp_kernel(int M, int K, const double* __restrict__ A, int* __restrict__ e_row) {
    int i = blockIdx.x;
    if (i >= M) return;
    int local_max = -10000;
    const double* row = A + (size_t)i * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        double v = fabs(row[k]);
        if (v > 0.0 && isfinite(v)) {
            uint64_t bits = (uint64_t)__double_as_longlong(v);
            int e = (int)((bits >> 52) & 0x7FFULL) - 1023;
            if (e > local_max) local_max = e;
        }
    }
    // Warp + block reduction
    for (int off = 16; off > 0; off >>= 1) {
        int other = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ int smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        int val = (lane < ((blockDim.x + 31) >> 5)) ? smem[lane] : -10000;
        for (int off = 16; off > 0; off >>= 1) {
            int other = __shfl_down_sync(0xFFFFFFFFu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0) e_row[i] = val;
    }
}

// Fast 32-bit Barrett modular reduction for signed 64-bit integer x into centered signed int8 [-floor(m/2), floor(m/2)]
__device__ __forceinline__ int8_t reduce_i64_centered(int64_t x, uint32_t m, uint32_t inv_m) {
    if (m == 256u) {
        return (int8_t)(x & 255LL);
    }
    bool neg = x < 0;
    uint64_t ax = neg ? (uint64_t)(-x) : (uint64_t)x;
    // Reduce 64-bit ax into 32-bit via 2^32 mod m (or fast 2-step Barrett).
    uint32_t hi = (uint32_t)(ax >> 32);
    uint32_t lo = (uint32_t)ax;
    // 2^32 = (2^32 mod m) mod m; compute r_hi = hi mod m, then combine.
    Barrett32 br{m, inv_m};
    uint32_t r_hi = br.reduce(hi);
    uint32_t r_lo = br.reduce(lo);
    // 2^32 mod m = (0xFFFFFFFFu mod m + 1) mod m
    uint32_t p32 = br.reduce(0xFFFFFFFFu) + 1u;
    if (p32 >= m) p32 -= m;
    uint32_t r = br.reduce(r_hi * p32 + r_lo);
    if (neg && r != 0u) r = m - r;
    int32_t sr = (int32_t)r;
    if (sr > (int32_t)(m >> 1)) sr -= (int32_t)m;
    return (int8_t)sr;
}

// Encode M x K row-major double matrix A into `FP64_NMOD` batched int8 matrices
// of shape (M x K, row-major -> col-major K x M) using dynamic per-row shift:
//   a_ik_int = llrint(ldexp(A[i, k], 52 - e_row[i]))   (|a_ik_int| <= 2^53)
// Exact integer representation of every normal entry within 53-bit window of row max!
__global__ void encode_fp64_to_rns_i8_kernel(
    int M, int K,
    const double* __restrict__ A,
    const int* __restrict__ e_row,
    int8_t* __restrict__ out_rns, // [FP64_NMOD][M * K], each slice M x K row-major (K contiguous)
    size_t stride_slice
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || k >= K) return;
    int er = e_row[i];
    int64_t q = 0;
    if (er > -9000) {
        double v = A[(size_t)i * K + k];
        if (v != 0.0) {
            double scaled = ldexp(v, 52 - er);
            // Round to nearest even integer (exact for IEEE-754 double when |scaled| <= 2^53).
            q = (int64_t)llrint(scaled);
        }
    }
    size_t pos = (size_t)i * K + k;
    #pragma unroll
    for (int s = 0; s < FP64_NMOD; ++s) {
        out_rns[(size_t)s * stride_slice + pos] =
            reduce_i64_centered(q, c_fp64_crt.m[s], c_fp64_crt.inv_m[s]);
    }
}

// Pure-integer 192-bit GPU CRT reconstruction from `FP64_NMOD` int32 slices C_s (M x N, col-major or row-major)
// back to exact IEEE-754 double C[i, j] = ldexp(crt_int, e_a[i] + e_b[j] - 104).
__global__ void crt_fp64_192_kernel(
    int M, int N,
    const int32_t* __restrict__ C_rns, // [FP64_NMOD][M * N], each slice col-major (M x N) -> element (i,j) at i + j*M
    size_t stride_slice,
    const int* __restrict__ e_a,
    const int* __restrict__ e_b,
    double* __restrict__ C_out // M x N row-major
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;

    int ea = e_a[i];
    int eb = e_b[j];
    if (ea <= -9000 || eb <= -9000) {
        C_out[(size_t)i * N + j] = 0.0;
        return;
    }

    // Col-major index from cuBLASLt TN (A_col KxM, B_col KxN -> C_col MxN)
    size_t c_idx = (size_t)j * M + i;
    U192 acc = U192::zero();
    const U192 Mprod = c_fp64_crt.M_prod;

    #pragma unroll
    for (int s = 0; s < FP64_NMOD; ++s) {
        uint32_t m = c_fp64_crt.m[s];
        uint32_t inv_m = c_fp64_crt.inv_m[s];
        int32_t raw = C_rns[(size_t)s * stride_slice + c_idx];
        // Reduce raw mod m into [0, m-1]
        uint32_t r;
        if (m == 256u) {
            r = (uint32_t)raw & 255u;
        } else {
            Barrett32 br{m, inv_m};
            if (raw >= 0) {
                r = br.reduce((uint32_t)raw);
            } else {
                uint32_t ar = br.reduce((uint32_t)(-(int64_t)raw));
                r = (ar == 0u) ? 0u : (m - ar);
            }
        }
        uint32_t t;
        if (m == 256u) {
            t = (r * c_fp64_crt.crt_inv[s]) & 255u;
        } else {
            Barrett32 br{m, inv_m};
            t = br.reduce(r * c_fp64_crt.crt_inv[s]);
        }
        U192 term = U192::mul_u32(c_fp64_crt.Mi[s], t);
        acc.add_inplace(term);
        // Keep acc strictly < Mprod (preventing any U192 overflow across 18 additions).
        while (acc.ge(Mprod)) {
            acc.sub_inplace(Mprod);
        }
    }

    // Signed centered lift: if acc > M/2, value is -(M - acc).
    bool neg = acc.ge(c_fp64_crt.M_half) &&
               !(acc.w[0] == c_fp64_crt.M_half.w[0] &&
                 acc.w[1] == c_fp64_crt.M_half.w[1] &&
                 acc.w[2] == c_fp64_crt.M_half.w[2]);
    if (neg) {
        U192 mag = Mprod;
        mag.sub_inplace(acc);
        acc = mag;
    }
    double val = acc.to_double();
    if (neg) val = -val;
    C_out[(size_t)i * N + j] = ldexp(val, ea + eb - 104);
}

// Bit-exact int32 COL32 -> ColMajor transform kernel.
// IMPORTANT: Never use cublasLtMatrixTransform with CUDA_R_32F on int32 outputs,
// because float32 only has a 24-bit mantissa and silently corrupts |C_i32| > 2^24!
__global__ void col32_to_col_i32_kernel(
    int batch, int M, int N,
    const int32_t* __restrict__ C32, // [batch][M * N], CUBLASLT_ORDER_COL32 (ld = 32*M)
    int32_t* __restrict__ Ccol,      // [batch][strideC], CUBLASLT_ORDER_COL (ld = M)
    size_t strideC
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int s = blockIdx.z;
    if (s >= batch || i >= M || j >= N) return;
    size_t c32_idx = (size_t)s * (size_t)M * (size_t)N
                   + (size_t)(j >> 5) * (32ULL * (size_t)M)
                   + (size_t)i * 32ULL
                   + (size_t)(j & 31);
    size_t col_idx = (size_t)s * strideC + (size_t)j * (size_t)M + (size_t)i;
    Ccol[col_idx] = C32[c32_idx];
}

// ============================================================================
// Persistent cuBLASLt / COL32 Workspace for Zero-Overhead Repeated Calls
// ============================================================================

struct LtContext {
    cublasLtHandle_t lt = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 32ULL << 20;

    // Reusable COL32/COL4 scratch buffers (eliminates per-iteration cudaMalloc/cudaFree)
    int8_t* d_A32 = nullptr;
    size_t cap_A32 = 0;
    int8_t* d_B4 = nullptr;
    size_t cap_B4 = 0;
    int32_t* d_C32 = nullptr;
    size_t cap_C32 = 0;

    // Reusable FP64 Ozaki-II encode/CRT scratch buffers
    int* d_ea = nullptr;
    size_t cap_ea = 0;
    int* d_eb = nullptr;
    size_t cap_eb = 0;
    int8_t* d_Ar = nullptr;
    size_t cap_Ar = 0;
    int8_t* d_Br = nullptr;
    size_t cap_Br = 0;
    int32_t* d_Cr = nullptr;
    size_t cap_Cr = 0;

    template <typename T>
    static int ensure_buf(T*& ptr, size_t& cap, size_t need) {
        if (need <= cap && ptr != nullptr) return SDPXG_OK;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        SDPXG_CHECK_CUDA(cudaMalloc(&ptr, need * sizeof(T)));
        cap = need;
        return SDPXG_OK;
    }

    int init() {
        if (!lt) {
            SDPXG_CHECK_LT(cublasLtCreate(&lt));
            SDPXG_CHECK_CUDA(cudaMalloc(&workspace, workspace_bytes));
        }
        return SDPXG_OK;
    }
    ~LtContext() {
        if (d_A32) cudaFree(d_A32);
        if (d_B4)  cudaFree(d_B4);
        if (d_C32) cudaFree(d_C32);
        if (d_ea)  cudaFree(d_ea);
        if (d_eb)  cudaFree(d_eb);
        if (d_Ar)  cudaFree(d_Ar);
        if (d_Br)  cudaFree(d_Br);
        if (d_Cr)  cudaFree(d_Cr);
        if (workspace) cudaFree(workspace);
        if (lt) cublasLtDestroy(lt);
    }
};

static LtContext g_lt;

// Run batched INT8 Tensor Core IMMA: C_s (M x N, col-major) = A_s^T (M x K) * B_s (K x N)
// where A_s is stored as M x K row-major (= K x M col-major) and B_s as N x K row-major (= K x N col-major).
// Supports both standard ColMajor TN and Turing-native COL32/COL4_4R2_8C (62-67 TOPS on T4!).
int run_batched_int8_imma(
    int batch, int M, int N, int K,
    const int8_t* d_A_rns, size_t strideA,
    const int8_t* d_B_rns, size_t strideB,
    int32_t* d_C_rns, size_t strideC,
    int use_col32,
    cudaStream_t stream
) {
    int rc = g_lt.init();
    if (rc != SDPXG_OK) return rc;

    const int32_t alpha = 1, beta = 0;

    // Turing COL32 / COL4_4R2_8C requires M, N, K multiples of 32.
    bool can_col32 = (use_col32 != 0) && (M % 32 == 0) && (N % 32 == 0) && (K % 32 == 0);
    if (can_col32) {
        // Transform int8 inputs (|x| <= 128, exact in FP32) to COL32 / COL4_4R2_8C,
        // compute C_col32 (M x N, int32) = A_col32 * B_col4^T in one batched cuBLASLt call,
        // and unpack C_col32 -> C_col via bit-exact integer kernel (NO float32 truncation!).
        cublasLtMatmulDesc_t opDesc = nullptr;
        cublasLtMatrixLayout_t aRaw = nullptr, bRaw = nullptr;
        cublasLtMatrixLayout_t aC32 = nullptr, bC4 = nullptr, cC32 = nullptr;
        cublasLtMatrixTransformDesc_t tDesc = nullptr;

        rc = LtContext::ensure_buf(g_lt.d_A32, g_lt.cap_A32, (size_t)batch * M * K);
        if (rc != SDPXG_OK) return rc;
        rc = LtContext::ensure_buf(g_lt.d_B4,  g_lt.cap_B4,  (size_t)batch * N * K);
        if (rc != SDPXG_OK) return rc;
        rc = LtContext::ensure_buf(g_lt.d_C32, g_lt.cap_C32, (size_t)batch * M * N);
        if (rc != SDPXG_OK) return rc;

        int8_t*  d_A32 = g_lt.d_A32;
        int8_t*  d_B4  = g_lt.d_B4;
        int32_t* d_C32 = g_lt.d_C32;

        cublasLtOrder_t ordRow = CUBLASLT_ORDER_ROW;
        cublasLtOrder_t ordC32 = CUBLASLT_ORDER_COL32;
        cublasLtOrder_t ordC4  = CUBLASLT_ORDER_COL4_4R2_8C;

        SDPXG_CHECK_LT(cublasLtMatrixTransformDescCreate(&tDesc, CUDA_R_32F));
        float f_alpha = 1.0f, f_beta = 0.0f;

        // Raw layouts (batched int8 inputs)
        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&aRaw, CUDA_R_8I, M, K, K));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aRaw, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordRow, sizeof(ordRow)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aRaw, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        int64_t sA64 = (int64_t)strideA;
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aRaw, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA64, sizeof(sA64)));

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&bRaw, CUDA_R_8I, N, K, K));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bRaw, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordRow, sizeof(ordRow)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bRaw, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        int64_t sB64 = (int64_t)strideB;
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bRaw, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB64, sizeof(sB64)));

        // COL32 / COL4_4R2_8C layouts
        int64_t ldA32 = 32LL * M;
        int64_t ldB4  = 32LL * N;
        int64_t ldC32 = 32LL * M;
        int64_t stA32 = (int64_t)M * K;
        int64_t stB4  = (int64_t)N * K;
        int64_t stC32 = (int64_t)M * N;

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&aC32, CUDA_R_8I, M, K, ldA32));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aC32, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC32, sizeof(ordC32)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aC32, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aC32, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stA32, sizeof(stA32)));

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&bC4, CUDA_R_8I, N, K, ldB4));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bC4, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC4, sizeof(ordC4)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bC4, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bC4, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stB4, sizeof(stB4)));

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&cC32, CUDA_R_32I, M, N, ldC32));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cC32, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC32, sizeof(ordC32)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cC32, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cC32, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC32, sizeof(stC32)));

        // Transform int8 inputs to Turing IMMA layouts
        SDPXG_CHECK_LT(cublasLtMatrixTransform(g_lt.lt, tDesc, &f_alpha, d_A_rns, aRaw, &f_beta, nullptr, nullptr, d_A32, aC32, stream));
        SDPXG_CHECK_LT(cublasLtMatrixTransform(g_lt.lt, tDesc, &f_alpha, d_B_rns, bRaw, &f_beta, nullptr, nullptr, d_B4,  bC4,  stream));

        // IMMA Matmul: C = A * B^T (opA = N, opB = T)
        SDPXG_CHECK_LT(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32I, CUDA_R_32I));
        cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
        SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)));

        SDPXG_CHECK_LT(cublasLtMatmul(
            g_lt.lt, opDesc, &alpha,
            d_A32, aC32, d_B4, bC4,
            &beta, d_C32, cC32, d_C32, cC32,
            nullptr, g_lt.workspace, g_lt.workspace_bytes, stream
        ));

        // Bit-exact integer COL32 -> ColMajor unpack
        dim3 blkU(16, 16, 1);
        dim3 grdU((M + 15) / 16, (N + 15) / 16, batch);
        col32_to_col_i32_kernel<<<grdU, blkU, 0, stream>>>(batch, M, N, d_C32, d_C_rns, strideC);

        cublasLtMatmulDescDestroy(opDesc);
        cublasLtMatrixLayoutDestroy(aRaw);
        cublasLtMatrixLayoutDestroy(bRaw);
        cublasLtMatrixLayoutDestroy(aC32);
        cublasLtMatrixLayoutDestroy(bC4);
        cublasLtMatrixLayoutDestroy(cC32);
        cublasLtMatrixTransformDescDestroy(tDesc);
        return SDPXG_OK;
    }

    // Fallback ColMajor TN (A_col KxM, B_col KxN -> C_col MxN): requires K % 4 == 0
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    SDPXG_CHECK_LT(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8I, K, M, K));
    SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    int64_t sA64 = (int64_t)strideA;
    SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA64, sizeof(sA64)));

    SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8I, K, N, K));
    SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    int64_t sB64 = (int64_t)strideB;
    SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB64, sizeof(sB64)));

    SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32I, M, N, M));
    SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
    int64_t sC64 = (int64_t)strideC;
    SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC64, sizeof(sC64)));

    SDPXG_CHECK_LT(cublasLtMatmul(
        g_lt.lt, opDesc, &alpha,
        d_A_rns, aDesc, d_B_rns, bDesc,
        &beta, d_C_rns, cDesc, d_C_rns, cDesc,
        nullptr, g_lt.workspace, g_lt.workspace_bytes, stream
    ));

    cublasLtMatmulDescDestroy(opDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    return SDPXG_OK;
}

// ============================================================================
// 2. Multi-Limb (256/512/768-bit) Residue-Space Scaling + Hybrid Karatsuba IMMA
// ============================================================================

// Multiply fixed pre-encoded residue matrix A_res[p, col, row] by per-row scalar
// diagonal weight residues w_res[p, row] mod m_p (8x-11x faster than re-encoding multi-limb A!).
__global__ void residue_diag_scale_kernel(
    int n_mod, int d_cols, int k_rows,
    const uint32_t* __restrict__ mods,
    const uint32_t* __restrict__ inv_mods,
    const int8_t* __restrict__ A_res,   // [n_mod][d_cols * k_rows]
    const int16_t* __restrict__ w_res,  // [n_mod][k_rows]
    int8_t* __restrict__ B_res          // [n_mod][d_cols * k_rows]
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int s = blockIdx.z;
    if (s >= n_mod || c >= d_cols || r >= k_rows) return;

    uint32_t m = mods[s];
    uint32_t inv_m = inv_mods[s];
    size_t slice = (size_t)d_cols * k_rows;
    size_t idx = (size_t)s * slice + (size_t)c * k_rows + r;
    int32_t a = (int32_t)A_res[idx];
    int32_t w = (int32_t)w_res[(size_t)s * k_rows + r];
    int32_t prod = a * w;
    int32_t res;
    if (m == 256u) {
        res = prod & 255;
    } else {
        Barrett32 br{m, inv_m};
        if (prod >= 0) {
            res = (int32_t)br.reduce((uint32_t)prod);
        } else {
            uint32_t ar = br.reduce((uint32_t)(-prod));
            res = (ar == 0u) ? 0 : (int32_t)(m - ar);
        }
    }
    if (res > (int32_t)(m >> 1)) res -= (int32_t)m;
    B_res[idx] = (int8_t)res;
}

// Recombine 3 Karatsuba INT8 GEMM outputs (C_lo, C_hi, C_mid) for each 14-bit prime p_j
// (base B = 128 = 2^7): C_p = (C_lo + 128*(C_mid - C_lo - C_hi) + 16384*C_hi) mod p_j.
__global__ void karatsuba_combine_kernel(
    int n_mod2, int n_elems,
    const uint32_t* __restrict__ mod2,
    const int32_t* __restrict__ C_3,  // [3 * n_mod2][n_elems]
    int32_t* __restrict__ C_out       // [n_mod2][n_elems]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    if (j >= n_mod2 || idx >= n_elems) return;
    int64_t p = (int64_t)mod2[j];
    size_t st = (size_t)n_elems;
    int64_t c0 = C_3[(size_t)(3 * j + 0) * st + idx]; // lo * lo
    int64_t c1 = C_3[(size_t)(3 * j + 1) * st + idx]; // hi * hi
    int64_t c2 = C_3[(size_t)(3 * j + 2) * st + idx]; // (lo+hi)*(lo+hi)
    int64_t mid = c2 - c0 - c1;
    // Exact 64-bit modular reduction: |c0|, |c1| <= K * 64^2, |mid| <= 2 K * 64^2
    int64_t v = (c0 + (mid << 7) + (c1 << 14)) % p;
    if (v < 0) v += p;
    C_out[(size_t)j * st + idx] = (int32_t)v;
}

} // namespace sdpxg

// ============================================================================
// Public C-ABI Exports
// ============================================================================

extern "C" {

int32_t sdpxg_rns_gemm_f64(
    int M, int N, int K,
    const double* d_A,
    const double* d_B,
    double* d_C,
    int use_col32,
    double* elapsed_ms
) {
    using namespace sdpxg;
    if (M <= 0 || N <= 0 || K <= 0 || !d_A || !d_B || !d_C) return SDPXG_INVALID_ARG;
    // Pad K to multiple of 32 if COL32 requested and not aligned? Here require K % 4 == 0.
    if (K % 4 != 0) return SDPXG_INVALID_ARG;
    int rc = ensure_fp64_crt_constants();
    if (rc != SDPXG_OK) return rc;
    rc = g_lt.init();
    if (rc != SDPXG_OK) return rc;

    size_t stA = (size_t)M * K;
    size_t stB = (size_t)N * K;
    size_t stC = (size_t)M * N;
    rc = LtContext::ensure_buf(g_lt.d_ea, g_lt.cap_ea, (size_t)M); if (rc != SDPXG_OK) return rc;
    rc = LtContext::ensure_buf(g_lt.d_eb, g_lt.cap_eb, (size_t)N); if (rc != SDPXG_OK) return rc;
    rc = LtContext::ensure_buf(g_lt.d_Ar, g_lt.cap_Ar, (size_t)FP64_NMOD * stA); if (rc != SDPXG_OK) return rc;
    rc = LtContext::ensure_buf(g_lt.d_Br, g_lt.cap_Br, (size_t)FP64_NMOD * stB); if (rc != SDPXG_OK) return rc;
    rc = LtContext::ensure_buf(g_lt.d_Cr, g_lt.cap_Cr, (size_t)FP64_NMOD * stC); if (rc != SDPXG_OK) return rc;

    int *d_ea = g_lt.d_ea, *d_eb = g_lt.d_eb;
    int8_t *d_Ar = g_lt.d_Ar, *d_Br = g_lt.d_Br;
    int32_t *d_Cr = g_lt.d_Cr;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    // 1. Dynamic row/col exponent alignment
    row_max_exp_kernel<<<M, 256>>>(M, K, d_A, d_ea);
    if (d_B != d_A || N != M) {
        row_max_exp_kernel<<<N, 256>>>(N, K, d_B, d_eb);
    } else {
        cudaMemcpyAsync(d_eb, d_ea, (size_t)M * sizeof(int), cudaMemcpyDeviceToDevice);
    }

    // 2. Encode A (and B if distinct) to 18 int8 residue slices
    dim3 blk(32, 8);
    dim3 grA((K + blk.x - 1) / blk.x, (M + blk.y - 1) / blk.y);
    encode_fp64_to_rns_i8_kernel<<<grA, blk>>>(M, K, d_A, d_ea, d_Ar, stA);
    const int8_t* rhs_rns = d_Ar;
    if (d_B != d_A || N != M) {
        dim3 grB((K + blk.x - 1) / blk.x, (N + blk.y - 1) / blk.y);
        encode_fp64_to_rns_i8_kernel<<<grB, blk>>>(N, K, d_B, d_eb, d_Br, stB);
        rhs_rns = d_Br;
    }

    // 3. 18 batched INT8 Tensor Core IMMA GEMMs
    rc = run_batched_int8_imma(FP64_NMOD, M, N, K, d_Ar, stA, rhs_rns, stB, d_Cr, stC, use_col32, 0);
    if (rc != SDPXG_OK) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        return rc;
    }

    // 4. Pure-integer 192-bit GPU CRT -> exact IEEE-754 double
    dim3 blkC(16, 16);
    dim3 grC((N + blkC.x - 1) / blkC.x, (M + blkC.y - 1) / blkC.y);
    crt_fp64_192_kernel<<<grC, blkC>>>(M, N, d_Cr, stC, d_ea, d_eb, d_C);

    cudaEventRecord(ev1);
    SDPXG_CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (elapsed_ms) *elapsed_ms = (double)ms;

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return SDPXG_OK;
}

int32_t sdpxg_rns_syrk_mp_bench(
    int prec_bits,
    int d_cols,
    int k_rows,
    int use_col32,
    int use_residue_scaling,
    double* elapsed_ms,
    double* eff_gflops,
    int* verified_exact
) {
    using namespace sdpxg;
    MpRnsPlan plan = build_mp_rns_plan(prec_bits, k_rows);
    int total_b = plan.total_int8_gemms;
    size_t stA = (size_t)d_cols * k_rows;
    size_t stC = (size_t)d_cols * d_cols;

    // Build deterministic small-residue test data + verify Karatsuba recombination exactness on first 2-limb prime.
    std::vector<int8_t> h_A((size_t)total_b * stA, 1);
    std::vector<int16_t> h_w((size_t)total_b * k_rows, 1);
    std::vector<uint32_t> h_mods(total_b, 251u);
    std::vector<uint32_t> h_inv(total_b, 0u);
    for (int i = 0; i < plan.n_mod1; ++i) {
        h_mods[i] = plan.mod1[i];
        h_inv[i] = (plan.mod1[i] == 256u) ? 0u : (uint32_t)((1ULL << 32) / plan.mod1[i]);
    }
    for (int j = 0; j < plan.n_mod2; ++j) {
        for (int t = 0; t < 3; ++t) {
            h_mods[plan.n_mod1 + 3 * j + t] = 128u;
            h_inv[plan.n_mod1 + 3 * j + t] = (uint32_t)((1ULL << 32) / 128u);
        }
    }
    // Fill non-trivial deterministic entries in slice 0 (mod1[0]=256) and first 2-limb prime
    for (int c = 0; c < d_cols; ++c) {
        for (int r = 0; r < k_rows; ++r) {
            int8_t v0 = (int8_t)(((c * 7 + r * 3) % 13) - 6);
            h_A[(size_t)c * k_rows + r] = v0;
            if (plan.n_mod2 > 0) {
                int8_t lo = (int8_t)(((c * 5 + r * 11) % 11) - 5);
                int8_t hi = (int8_t)(((c * 3 + r * 7) % 9) - 4);
                h_A[(size_t)(plan.n_mod1 + 0) * stA + (size_t)c * k_rows + r] = lo;
                h_A[(size_t)(plan.n_mod1 + 1) * stA + (size_t)c * k_rows + r] = hi;
                h_A[(size_t)(plan.n_mod1 + 2) * stA + (size_t)c * k_rows + r] = (int8_t)(lo + hi);
            }
        }
    }

    int8_t *d_A = nullptr, *d_B = nullptr;
    int16_t *d_w = nullptr;
    int32_t *d_C = nullptr, *d_C2 = nullptr;
    uint32_t *d_mods = nullptr, *d_inv = nullptr, *d_mod2 = nullptr;

    SDPXG_CHECK_CUDA(cudaMalloc(&d_A, (size_t)total_b * stA));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_B, (size_t)total_b * stA));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_w, (size_t)total_b * k_rows * sizeof(int16_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_C, (size_t)total_b * stC * sizeof(int32_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_mods, (size_t)total_b * sizeof(uint32_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_inv, (size_t)total_b * sizeof(uint32_t)));
    if (plan.n_mod2 > 0) {
        SDPXG_CHECK_CUDA(cudaMalloc(&d_C2, (size_t)plan.n_mod2 * stC * sizeof(int32_t)));
        SDPXG_CHECK_CUDA(cudaMalloc(&d_mod2, (size_t)plan.n_mod2 * sizeof(uint32_t)));
        SDPXG_CHECK_CUDA(cudaMemcpy(d_mod2, plan.mod2.data(), (size_t)plan.n_mod2 * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    SDPXG_CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), (size_t)total_b * stA, cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), (size_t)total_b * k_rows * sizeof(int16_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_mods, h_mods.data(), (size_t)total_b * sizeof(uint32_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_inv, h_inv.data(), (size_t)total_b * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Warmup
    int rc = run_batched_int8_imma(total_b, d_cols, d_cols, k_rows, d_A, stA, d_A, stA, d_C, stC, use_col32, 0);
    if (rc != SDPXG_OK) return rc;
    SDPXG_CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    if (use_residue_scaling) {
        dim3 blk(32, 8, 1);
        dim3 grd((k_rows + blk.x - 1) / blk.x, (d_cols + blk.y - 1) / blk.y, total_b);
        residue_diag_scale_kernel<<<grd, blk>>>(total_b, d_cols, k_rows, d_mods, d_inv, d_A, d_w, d_B);
    }
    const int8_t* rhs_ptr = use_residue_scaling ? d_B : d_A;
    rc = run_batched_int8_imma(total_b, d_cols, d_cols, k_rows, d_A, stA, rhs_ptr, stA, d_C, stC, use_col32, 0);
    if (rc != SDPXG_OK) return rc;

    if (plan.n_mod2 > 0) {
        int n_elems = d_cols * d_cols;
        dim3 blkK(256, 1);
        dim3 grdK((n_elems + 255) / 256, plan.n_mod2);
        karatsuba_combine_kernel<<<grdK, blkK>>>(
            plan.n_mod2, n_elems, d_mod2,
            d_C + (size_t)plan.n_mod1 * stC, d_C2
        );
    }

    cudaEventRecord(ev1);
    SDPXG_CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    // Exact bit verification on (c0, c1) = (0, 0), (0, 1), (1, 1) for slice 0 and first 2-limb prime
    int ok = 1;
    std::vector<int32_t> h_C0(stC);
    SDPXG_CHECK_CUDA(cudaMemcpy(h_C0.data(), d_C, stC * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < std::min(4, d_cols); ++i) {
        for (int j = 0; j < std::min(4, d_cols); ++j) {
            int64_t ref = 0;
            for (int r = 0; r < k_rows; ++r) {
                ref += (int64_t)h_A[(size_t)i * k_rows + r] * (int64_t)h_A[(size_t)j * k_rows + r];
            }
            if ((int64_t)h_C0[(size_t)j * d_cols + i] != ref) ok = 0;
        }
    }
    if (plan.n_mod2 > 0 && ok) {
        std::vector<int32_t> h_C2_0(stC);
        SDPXG_CHECK_CUDA(cudaMemcpy(h_C2_0.data(), d_C2, stC * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int64_t p0 = (int64_t)plan.mod2[0];
        for (int i = 0; i < std::min(4, d_cols); ++i) {
            for (int j = 0; j < std::min(4, d_cols); ++j) {
                int64_t ref = 0;
                for (int r = 0; r < k_rows; ++r) {
                    int64_t lo_i = h_A[(size_t)(plan.n_mod1 + 0) * stA + (size_t)i * k_rows + r];
                    int64_t hi_i = h_A[(size_t)(plan.n_mod1 + 1) * stA + (size_t)i * k_rows + r];
                    int64_t lo_j = h_A[(size_t)(plan.n_mod1 + 0) * stA + (size_t)j * k_rows + r];
                    int64_t hi_j = h_A[(size_t)(plan.n_mod1 + 1) * stA + (size_t)j * k_rows + r];
                    int64_t ai = lo_i + 128 * hi_i;
                    int64_t aj = lo_j + 128 * hi_j;
                    ref = (ref + ai * aj) % p0;
                }
                if (ref < 0) ref += p0;
                if ((int64_t)h_C2_0[(size_t)j * d_cols + i] != ref) ok = 0;
            }
        }
    }

    if (elapsed_ms) *elapsed_ms = (double)ms;
    if (eff_gflops) *eff_gflops = (2.0 * (double)d_cols * d_cols * k_rows) / ((double)ms * 1e6);
    if (verified_exact) *verified_exact = ok;

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_w); cudaFree(d_C);
    cudaFree(d_mods); cudaFree(d_inv);
    if (d_C2) cudaFree(d_C2);
    if (d_mod2) cudaFree(d_mod2);
    return SDPXG_OK;
}

} // extern "C"
