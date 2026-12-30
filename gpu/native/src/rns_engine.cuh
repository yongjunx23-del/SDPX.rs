#pragma once
/*
 * Internal Stream-Aware Unified INT8 Tensor Core RNS-GEMM / RNS-SYRK Interface
 * Supporting: double (53-bit) and MpFloat<L> (128, 192, 256, 384, 512, 768, 1024, 1536, 2048 bits).
 *
 * Key architectural upgrades:
 *  - Per-solver RnsContext (no global mutable workspace; safe for multi-stream & multi-GPU).
 *  - Fused Encode -> COL32 / COL4_4R2_8C (eliminates cublasLtMatrixTransform & 2 DRAM passes!).
 *  - Panelled IMMA chunking at K_PANEL = 131,040 (prevents INT32 overflow for arbitrary K).
 *  - Pure-integer multi-word GPU CRT reconstruction for all precisions up to 2048 bits.
 *  - Lower-triangle SYRK tile scheduling (cuts SYRK FLOPs by ~2x on large square Schur matrices).
 */

#include "sdpx_gpu.h"
#include "mp_float.cuh"
#include "rns_tables.cuh"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <unordered_map>
#include <cstdint>

namespace sdpxg {

struct DeviceMpPlan {
    int prec_bits = 0;
    int k_cap = 0;
    int n_mod1 = 0;
    int n_mod2 = 0;
    int total_mods = 0;
    int total_int8_gemms = 0;
    int crt_words = 0;
    int n_groups = 0;

    uint32_t* d_all_mods = nullptr;    // [total_mods]
    uint64_t* d_child_rho = nullptr;   // [total_mods]
    uint32_t* d_crt_inv = nullptr;     // [total_mods]
    uint64_t* d_M_prod = nullptr;      // [crt_words]
    uint64_t* d_M_half = nullptr;      // [crt_words]
    uint64_t* d_Mi_table = nullptr;    // [total_mods * crt_words]
    SuperModGroup* d_groups = nullptr; // [n_groups]

    void free_all();
    int upload_from(const MpRnsPlan& host_plan);
};

struct RnsContext {
    cublasLtHandle_t lt = nullptr;
    void* lt_workspace = nullptr;
    size_t lt_workspace_bytes = 32ULL << 20;
    int sm_major = 7;
    int sm_minor = 5;

    // Reusable device scratch buffers (grown on demand, zero per-iteration cudaMalloc/cudaFree)
    int*      d_ea = nullptr;   size_t cap_ea = 0;
    int*      d_eb = nullptr;   size_t cap_eb = 0;
    int8_t*   d_A32 = nullptr;  size_t cap_A32 = 0;
    int8_t*   d_B4 = nullptr;   size_t cap_B4 = 0;
    int32_t*  d_C32 = nullptr;  size_t cap_C32 = 0;
    uint32_t* d_Cres = nullptr; size_t cap_Cres = 0; // canonical unsigned residues [total_mods][M*N]

    // Cached multi-precision device plans keyed by (prec_bits << 24) | k_bucket
    std::unordered_map<uint64_t, DeviceMpPlan> mp_plans;

    int init();
    void destroy();
    ~RnsContext() { destroy(); }

    template <typename T>
    static int ensure_buf(T*& ptr, size_t& cap, size_t need) {
        if (need <= cap && ptr != nullptr) return SDPXG_OK;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        cudaError_t err = cudaMalloc(&ptr, need * sizeof(T));
        if (err != cudaSuccess) return SDPXG_OOM;
        cap = need;
        return SDPXG_OK;
    }

    int get_mp_plan(int prec_bits, int k_rows, const DeviceMpPlan*& out_plan);
};

// Low-level batched INT8 Tensor Core IMMA:
//   Input:  d_A32 (batch x M_pad x K_pad, COL32), d_B4 (batch x N_pad x K_pad, COL4_4R2_8C)
//   Output: d_C32 (batch x M_pad x N_pad, COL32 int32)
// Falls back cleanly to ColMajor TN on architectures or shapes where COL32 is disabled.
int run_batched_imma_packed(
    RnsContext& ctx,
    int batch, int M_pad, int N_pad, int K_pad,
    const int8_t* d_A_packed,
    const int8_t* d_B_packed,
    int32_t* d_C_out,
    bool use_col32,
    cudaStream_t stream
);

// Templated unified RNS-GEMM: C (M x N row-major) = alpha_sign * A (M x K) * B^T (N x K) + beta_acc * C
// Works identically for `double` and `MpFloat<L>` (L = 2, 3, 4, 6, 8, 12, 16, 24, 32)!
template <typename T>
int rns_gemm_nt(
    RnsContext& ctx,
    int M, int N, int K,
    const T* d_A, int ldA,
    const T* d_B, int ldB,
    T* d_C, int ldC,
    bool accumulate_sub, // false: C = A*B^T, true: C = C - A*B^T (for blocked Cholesky!)
    bool lower_only,     // true: only write i >= j (for symmetric SYRK!)
    bool use_col32,
    cudaStream_t stream
);

// Templated unified RNS-SYRK: C (M x M row-major) = A (M x K) * A^T
// Defaults to `lower_only = true` to activate lower-triangle block tiling for M >= 256!
template <typename T>
int rns_syrk(
    RnsContext& ctx,
    int M, int K,
    const T* d_A, int ldA,
    T* d_C, int ldC,
    bool use_col32,
    cudaStream_t stream,
    bool lower_only = true
) {
    return rns_gemm_nt<T>(ctx, M, M, K, d_A, ldA, d_A, ldA, d_C, ldC, false, lower_only, use_col32, stream);
}

// Legacy helper retained for backward compatibility with existing tests
int run_batched_int8_imma(
    int batch, int M, int N, int K,
    const int8_t* d_A_rns, size_t strideA,
    const int8_t* d_B_rns, size_t strideB,
    int32_t* d_C_rns, size_t strideC,
    int use_col32,
    cudaStream_t stream
);

} // namespace sdpxg
