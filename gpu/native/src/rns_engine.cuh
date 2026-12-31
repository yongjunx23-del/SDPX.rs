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
    double*   d_inv_mods = nullptr;    // [total_mods] = 1.0 / all_mods[j]
    uint64_t* d_child_rho = nullptr;   // [total_mods]
    uint32_t* d_crt_inv = nullptr;     // [total_mods]
    uint64_t* d_M_prod = nullptr;      // [crt_words]
    uint64_t* d_M_half = nullptr;      // [crt_words]
    uint64_t* d_Mi_table = nullptr;    // [total_mods * crt_words]
    SuperModGroup* d_groups = nullptr; // [n_groups]

    DeviceMpPlan() = default;
    DeviceMpPlan(const DeviceMpPlan&) = delete;
    DeviceMpPlan& operator=(const DeviceMpPlan&) = delete;
    DeviceMpPlan(DeviceMpPlan&& o) noexcept { *this = std::move(o); }
    DeviceMpPlan& operator=(DeviceMpPlan&& o) noexcept {
        if (this != &o) {
            free_all();
            prec_bits = o.prec_bits; k_cap = o.k_cap;
            n_mod1 = o.n_mod1; n_mod2 = o.n_mod2;
            total_mods = o.total_mods; total_int8_gemms = o.total_int8_gemms;
            crt_words = o.crt_words; n_groups = o.n_groups;
            d_all_mods = o.d_all_mods; o.d_all_mods = nullptr;
            d_inv_mods = o.d_inv_mods; o.d_inv_mods = nullptr;
            d_child_rho = o.d_child_rho; o.d_child_rho = nullptr;
            d_crt_inv = o.d_crt_inv; o.d_crt_inv = nullptr;
            d_M_prod = o.d_M_prod; o.d_M_prod = nullptr;
            d_M_half = o.d_M_half; o.d_M_half = nullptr;
            d_Mi_table = o.d_Mi_table; o.d_Mi_table = nullptr;
            d_groups = o.d_groups; o.d_groups = nullptr;
        }
        return *this;
    }
    ~DeviceMpPlan() { free_all(); }

    void free_all();
    int upload_from(const MpRnsPlan& host_plan);
};

struct LtPlanKey {
    int batch, M_pad, N_pad, K_pad;
    bool use_col32;
    bool operator==(const LtPlanKey& o) const {
        return batch == o.batch && M_pad == o.M_pad && N_pad == o.N_pad &&
               K_pad == o.K_pad && use_col32 == o.use_col32;
    }
};

struct LtPlanKeyHash {
    size_t operator()(const LtPlanKey& k) const {
        size_t h = (size_t)k.batch * 2654435761ULL;
        h ^= (size_t)k.M_pad * 11400714819323198485ULL + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.N_pad * 14029467366897019727ULL + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (size_t)k.K_pad * 1609587929392839161ULL  + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h ^ (size_t)k.use_col32;
    }
};

struct LtPlanEntry {
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr;
    cublasLtMatrixLayout_t bDesc = nullptr;
    cublasLtMatrixLayout_t cDesc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;
    LtPlanEntry() = default;
    LtPlanEntry(const LtPlanEntry&) = delete;
    LtPlanEntry& operator=(const LtPlanEntry&) = delete;
    LtPlanEntry(LtPlanEntry&& o) noexcept { *this = std::move(o); }
    LtPlanEntry& operator=(LtPlanEntry&& o) noexcept {
        if (this != &o) {
            destroy();
            opDesc = o.opDesc; o.opDesc = nullptr;
            aDesc = o.aDesc; o.aDesc = nullptr;
            bDesc = o.bDesc; o.bDesc = nullptr;
            cDesc = o.cDesc; o.cDesc = nullptr;
            algo = o.algo;
            has_algo = o.has_algo; o.has_algo = false;
        }
        return *this;
    }
    ~LtPlanEntry() { destroy(); }
    void destroy() {
        if (opDesc) { cublasLtMatmulDescDestroy(opDesc); opDesc = nullptr; }
        if (aDesc)  { cublasLtMatrixLayoutDestroy(aDesc); aDesc = nullptr; }
        if (bDesc)  { cublasLtMatrixLayoutDestroy(bDesc); bDesc = nullptr; }
        if (cDesc)  { cublasLtMatrixLayoutDestroy(cDesc); cDesc = nullptr; }
        has_algo = false;
    }
};

struct RnsContext {
    cublasLtHandle_t lt = nullptr;
    void* lt_workspace = nullptr;
    size_t lt_workspace_bytes = 32ULL << 20;
    int device_id = -1;
    int sm_major = 7;
    int sm_minor = 5;
    /// Optional reduced search-direction precision bit budget (`0` = full precision `64*L`).
    int target_prec_bits = 0;

    // Reusable device scratch buffers (grown on demand, zero per-iteration cudaMalloc/cudaFree)
    int*      d_ea = nullptr;      size_t cap_ea = 0;
    int*      d_eb = nullptr;      size_t cap_eb = 0;
    uint32_t* d_lossy_a = nullptr; size_t cap_lossy_a = 0;
    uint32_t* d_lossy_b = nullptr; size_t cap_lossy_b = 0;
    uint8_t*  d_repair = nullptr;  size_t cap_repair = 0;
    int*      d_repair_cnt = nullptr;
    int8_t*   d_A32 = nullptr;     size_t cap_A32 = 0;
    int8_t*   d_B4 = nullptr;      size_t cap_B4 = 0;
    int32_t*  d_C32 = nullptr;     size_t cap_C32 = 0;
    uint32_t* d_Cres = nullptr;    size_t cap_Cres = 0; // canonical unsigned residues [total_mods][M*N]

    // Cached multi-precision device plans keyed by (prec_bits << 32) | k_bucket
    std::unordered_map<uint64_t, DeviceMpPlan> mp_plans;
    // Cached cuBLASLt matmul descriptors & heuristic algorithms (eliminates per-tile descriptor rebuild)
    std::unordered_map<LtPlanKey, LtPlanEntry, LtPlanKeyHash> lt_plans;

    RnsContext() = default;
    RnsContext(const RnsContext&) = delete;
    RnsContext& operator=(const RnsContext&) = delete;
    RnsContext(RnsContext&& o) noexcept { *this = std::move(o); }
    RnsContext& operator=(RnsContext&& o) noexcept {
        if (this != &o) {
            destroy();
            lt = o.lt; o.lt = nullptr;
            lt_workspace = o.lt_workspace; o.lt_workspace = nullptr;
            lt_workspace_bytes = o.lt_workspace_bytes;
            device_id = o.device_id; o.device_id = -1;
            sm_major = o.sm_major; sm_minor = o.sm_minor;
            target_prec_bits = o.target_prec_bits;
            d_ea = o.d_ea; o.d_ea = nullptr; cap_ea = o.cap_ea; o.cap_ea = 0;
            d_eb = o.d_eb; o.d_eb = nullptr; cap_eb = o.cap_eb; o.cap_eb = 0;
            d_lossy_a = o.d_lossy_a; o.d_lossy_a = nullptr; cap_lossy_a = o.cap_lossy_a; o.cap_lossy_a = 0;
            d_lossy_b = o.d_lossy_b; o.d_lossy_b = nullptr; cap_lossy_b = o.cap_lossy_b; o.cap_lossy_b = 0;
            d_repair = o.d_repair; o.d_repair = nullptr; cap_repair = o.cap_repair; o.cap_repair = 0;
            d_repair_cnt = o.d_repair_cnt; o.d_repair_cnt = nullptr;
            d_A32 = o.d_A32; o.d_A32 = nullptr; cap_A32 = o.cap_A32; o.cap_A32 = 0;
            d_B4 = o.d_B4; o.d_B4 = nullptr; cap_B4 = o.cap_B4; o.cap_B4 = 0;
            d_C32 = o.d_C32; o.d_C32 = nullptr; cap_C32 = o.cap_C32; o.cap_C32 = 0;
            d_Cres = o.d_Cres; o.d_Cres = nullptr; cap_Cres = o.cap_Cres; o.cap_Cres = 0;
            mp_plans = std::move(o.mp_plans);
            lt_plans = std::move(o.lt_plans);
        }
        return *this;
    }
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

} // namespace sdpxg
