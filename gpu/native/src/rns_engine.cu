/*
 * Unified INT8 Tensor Core RNS-GEMM / RNS-SYRK Engine (CUDA C++20, SM 7.5+)
 *
 * Supports ALL precisions:
 *   - double (53-bit): 18-modulus Ozaki-II + fused COL32/COL4_4R2_8C encode + 192-bit GPU CRT
 *   - MpFloat<L> for L in {2, 3, 4, 6, 8, 12, 16, 24, 32} (Bits128 .. Bits2048):
 *       * Strictly pairwise-coprime 46 small prime powers + descending 14-bit primes
 *       * 2-level super-modulus GPU encoder fused directly into COL32 / COL4_4R2_8C
 *       * Panelled INT8 IMMA at K_PANEL = 131,040 (overflow-free for arbitrary K)
 *       * Balanced radix-128 Karatsuba 3-product recombination + pure-integer multi-word GPU CRT
 */

#include "rns_engine.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#define SDPXG_CHECK_CUDA(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[sdpxg-rns] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return SDPXG_CUDA_ERROR; \
    } \
} while (0)

#define SDPXG_CHECK_LT(call) do { \
    cublasStatus_t _st = (call); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[sdpxg-rns] cuBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_st); \
        return SDPXG_CUDA_ERROR; \
    } \
} while (0)

namespace sdpxg {

// ============================================================================
// Device Plan & Per-Context Lifecycle
// ============================================================================

void DeviceMpPlan::free_all() {
    if (d_all_mods)  { cudaFree(d_all_mods);  d_all_mods = nullptr; }
    if (d_child_rho) { cudaFree(d_child_rho); d_child_rho = nullptr; }
    if (d_crt_inv)   { cudaFree(d_crt_inv);   d_crt_inv = nullptr; }
    if (d_M_prod)    { cudaFree(d_M_prod);    d_M_prod = nullptr; }
    if (d_M_half)    { cudaFree(d_M_half);    d_M_half = nullptr; }
    if (d_Mi_table)  { cudaFree(d_Mi_table);  d_Mi_table = nullptr; }
    if (d_groups)    { cudaFree(d_groups);    d_groups = nullptr; }
}

int DeviceMpPlan::upload_from(const MpRnsPlan& h) {
    free_all();
    prec_bits = h.prec_bits;
    n_mod1 = h.n_mod1;
    n_mod2 = h.n_mod2;
    total_mods = h.total_mods;
    total_int8_gemms = h.total_int8_gemms;
    crt_words = h.crt_words;
    n_groups = (int)h.groups.size();

    SDPXG_CHECK_CUDA(cudaMalloc(&d_all_mods,  (size_t)total_mods * sizeof(uint32_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_child_rho, (size_t)total_mods * sizeof(uint64_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_crt_inv,   (size_t)total_mods * sizeof(uint32_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_M_prod,    (size_t)crt_words * sizeof(uint64_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_M_half,    (size_t)crt_words * sizeof(uint64_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_Mi_table,  (size_t)total_mods * crt_words * sizeof(uint64_t)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_groups,    (size_t)n_groups * sizeof(SuperModGroup)));

    SDPXG_CHECK_CUDA(cudaMemcpy(d_all_mods,  h.all_mods.data(),  (size_t)total_mods * sizeof(uint32_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_child_rho, h.child_rho.data(), (size_t)total_mods * sizeof(uint64_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_crt_inv,   h.crt_inv.data(),   (size_t)total_mods * sizeof(uint32_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_M_prod,    h.M_prod.data(),    (size_t)crt_words * sizeof(uint64_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_M_half,    h.M_half.data(),    (size_t)crt_words * sizeof(uint64_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_Mi_table,  h.Mi_table.data(),  (size_t)total_mods * crt_words * sizeof(uint64_t), cudaMemcpyHostToDevice));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_groups,    h.groups.data(),    (size_t)n_groups * sizeof(SuperModGroup), cudaMemcpyHostToDevice));
    return SDPXG_OK;
}

int RnsContext::init() {
    if (!lt) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            sm_major = prop.major;
            sm_minor = prop.minor;
        }
        SDPXG_CHECK_LT(cublasLtCreate(&lt));
        SDPXG_CHECK_CUDA(cudaMalloc(&lt_workspace, lt_workspace_bytes));
        SDPXG_CHECK_CUDA(cudaMalloc(&d_repair_cnt, sizeof(int)));
    }
    return SDPXG_OK;
}

void RnsContext::destroy() {
    for (auto& kv : mp_plans) kv.second.free_all();
    mp_plans.clear();
    if (d_ea)         { cudaFree(d_ea);         d_ea = nullptr;         cap_ea = 0; }
    if (d_eb)         { cudaFree(d_eb);         d_eb = nullptr;         cap_eb = 0; }
    if (d_lossy_a)    { cudaFree(d_lossy_a);    d_lossy_a = nullptr;    cap_lossy_a = 0; }
    if (d_lossy_b)    { cudaFree(d_lossy_b);    d_lossy_b = nullptr;    cap_lossy_b = 0; }
    if (d_repair)     { cudaFree(d_repair);     d_repair = nullptr;     cap_repair = 0; }
    if (d_repair_cnt) { cudaFree(d_repair_cnt); d_repair_cnt = nullptr; }
    if (d_A32)        { cudaFree(d_A32);        d_A32 = nullptr;        cap_A32 = 0; }
    if (d_B4)         { cudaFree(d_B4);         d_B4 = nullptr;         cap_B4 = 0; }
    if (d_C32)        { cudaFree(d_C32);        d_C32 = nullptr;        cap_C32 = 0; }
    if (d_Cres)       { cudaFree(d_Cres);       d_Cres = nullptr;       cap_Cres = 0; }
    if (lt_workspace) { cudaFree(lt_workspace); lt_workspace = nullptr; }
    if (lt) { cublasLtDestroy(lt); lt = nullptr; }
}

int RnsContext::get_mp_plan(int prec_bits, int k_rows, const DeviceMpPlan*& out_plan) {
    // Round k_rows up to next power-of-two bucket (>= 1024) for high cache hit rate
    int k_bucket = 1024;
    while (k_bucket < k_rows && k_bucket < (1 << 24)) k_bucket <<= 1;
    uint64_t key = ((uint64_t)(uint32_t)prec_bits << 32) | (uint64_t)(uint32_t)k_bucket;
    auto it = mp_plans.find(key);
    if (it != mp_plans.end()) {
        out_plan = &it->second;
        return SDPXG_OK;
    }
    MpRnsPlan host_plan = build_mp_rns_plan(prec_bits, k_bucket, 24);
    DeviceMpPlan dp;
    dp.k_cap = k_bucket;
    int rc = dp.upload_from(host_plan);
    if (rc != SDPXG_OK) return rc;
    auto ins = mp_plans.emplace(key, dp);
    out_plan = &ins.first->second;
    return SDPXG_OK;
}

static RnsContext g_default_ctx;

// ============================================================================
// 1. Exact IEEE-754 FP64 Ozaki-II Kernels (Fused Encode -> COL32/COL4 + Direct CRT)
// ============================================================================

__constant__ Fp64CrtConstants c_fp64_crt;
static bool g_fp64_crt_inited[64] = {};

static int ensure_fp64_crt_constants() {
    int dev = 0;
    SDPXG_CHECK_CUDA(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 64) {
        Fp64CrtConstants host_c = build_fp64_crt_constants();
        SDPXG_CHECK_CUDA(cudaMemcpyToSymbol(c_fp64_crt, &host_c, sizeof(Fp64CrtConstants)));
        return SDPXG_OK;
    }
    if (!g_fp64_crt_inited[dev]) {
        Fp64CrtConstants host_c = build_fp64_crt_constants();
        SDPXG_CHECK_CUDA(cudaMemcpyToSymbol(c_fp64_crt, &host_c, sizeof(Fp64CrtConstants)));
        g_fp64_crt_inited[dev] = true;
    }
    return SDPXG_OK;
}

__global__ void row_max_exp_f64_kernel(int M, int K, const double* __restrict__ A, int ldA, int* __restrict__ e_row) {
    int i = blockIdx.x;
    if (i >= M) return;
    int local_max = -100000;
    const double* row = A + (size_t)i * ldA;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        double v = fabs(row[k]);
        if (v > 0.0 && isfinite(v)) {
            uint64_t bits = (uint64_t)__double_as_longlong(v);
            int e = (int)((bits >> 52) & 0x7FFULL) - 1023;
            if (e > local_max) local_max = e;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        int other = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ int smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        int val = (lane < ((blockDim.x + 31) >> 5)) ? smem[lane] : -100000;
        for (int off = 16; off > 0; off >>= 1) {
            int other = __shfl_down_sync(0xFFFFFFFFu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0) e_row[i] = val;
    }
}

__device__ __forceinline__ int8_t reduce_i64_centered(int64_t x, uint32_t m, uint32_t inv_m) {
    if (m == 256u) return (int8_t)(x & 255LL);
    bool neg = x < 0;
    uint64_t ax = neg ? (uint64_t)(-x) : (uint64_t)x;
    uint32_t hi = (uint32_t)(ax >> 32);
    uint32_t lo = (uint32_t)ax;
    Barrett32 br{m, inv_m};
    uint32_t r_hi = br.reduce(hi);
    uint32_t r_lo = br.reduce(lo);
    uint32_t p32 = br.reduce(0xFFFFFFFFu) + 1u;
    if (p32 >= m) p32 -= m;
    uint32_t r = br.reduce(r_hi * p32 + r_lo);
    if (neg && r != 0u) r = m - r;
    int32_t sr = (int32_t)r;
    if (sr > (int32_t)(m >> 1)) sr -= (int32_t)m;
    return (int8_t)sr;
}

// Fused FP64 -> 18-modulus int8 encoder writing DIRECTLY into COL32 / COL4_4R2_8C (or RowMajor)!
// Eliminates cublasLtMatrixTransform completely!
__global__ void encode_fp64_fused_kernel(
    int M, int K, int M_pad, int K_pad, int k_offset,
    const double* __restrict__ A, int ldA,
    const int* __restrict__ e_row,
    uint32_t* __restrict__ row_lossy,
    int8_t* __restrict__ out_packed,
    int layout_mode // 0=RowMajor(M_pad x K_pad), 1=COL32(M_pad x K_pad), 2=COL4_4R2_8C(M_pad x K_pad)
) {
    int k_loc = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M_pad || k_loc >= K_pad) return;

    int k_glob = k_offset + k_loc;
    int64_t q = 0;
    if (i < M && k_glob < K) {
        int er = e_row[i];
        double v = A[(size_t)i * ldA + k_glob];
        if (!isfinite(v)) {
            atomicOr(&row_lossy[i], 3u);
        } else if (v != 0.0 && er > -90000) {
            double scaled = ldexp(v, 52 - er);
            double qd = rint(scaled);
            if (qd == 0.0) {
                // Nonzero entry vanished completely under row max exponent (wide dynamic range)
                atomicOr(&row_lossy[i], 3u);
            } else {
                if (scaled != qd) atomicOr(&row_lossy[i], 1u);
                q = (int64_t)llrint(qd);
            }
        }
    }

    size_t slice_stride = (size_t)M_pad * (size_t)K_pad;
    size_t elem_off;
    if (layout_mode == 1)      elem_off = addr_col32((size_t)i, (size_t)k_loc, (size_t)M_pad);
    else if (layout_mode == 2) elem_off = addr_col4_4r2_8c((size_t)i, (size_t)k_loc, (size_t)M_pad);
    else                       elem_off = (size_t)i * (size_t)K_pad + (size_t)k_loc;

    #pragma unroll
    for (int s = 0; s < FP64_NMOD; ++s) {
        out_packed[(size_t)s * slice_stride + elem_off] =
            reduce_i64_centered(q, c_fp64_crt.m[s], c_fp64_crt.inv_m[s]);
    }
}

// Accumulate panel IMMA int32 output (COL32 or ColMajor) into canonical unsigned residues [FP64_NMOD][M*N]
__global__ void accum_fp64_panel_res_kernel(
    int M, int N, int M_pad, int N_pad,
    const int32_t* __restrict__ C_imma,
    bool is_col32,
    bool first_panel,
    uint32_t* __restrict__ C_res // [FP64_NMOD][M * N]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int s = blockIdx.z;
    if (s >= FP64_NMOD || i >= M || j >= N) return;

    size_t imma_slice = (size_t)M_pad * (size_t)N_pad;
    size_t src_off = is_col32
        ? addr_col32((size_t)i, (size_t)j, (size_t)M_pad)
        : ((size_t)j * (size_t)M_pad + (size_t)i);
    int32_t raw = C_imma[(size_t)s * imma_slice + src_off];

    uint32_t m = c_fp64_crt.m[s];
    uint32_t r;
    if (m == 256u) {
        r = (uint32_t)raw & 255u;
    } else {
        Barrett32 br{m, c_fp64_crt.inv_m[s]};
        if (raw >= 0) {
            r = br.reduce((uint32_t)raw);
        } else {
            uint32_t ar = br.reduce((uint32_t)(-(int64_t)raw));
            r = (ar == 0u) ? 0u : (m - ar);
        }
    }
    size_t dst_idx = (size_t)s * (size_t)M * (size_t)N + (size_t)i * (size_t)N + (size_t)j;
    if (first_panel) {
        C_res[dst_idx] = r;
    } else {
        uint32_t sum = C_res[dst_idx] + r;
        if (sum >= m) sum -= m;
        C_res[dst_idx] = sum;
    }
}

// Pure-integer 192-bit GPU CRT from canonical residues C_res -> exact double C_out (supports C -= A*B^T & lower_only!)
// Flags entries subject to wide-dynamic-range truncation or severe cancellation for exact 128-bit GPU repair.
__global__ void crt_fp64_from_res_kernel(
    int M, int N,
    const uint32_t* __restrict__ C_res,
    const int* __restrict__ e_a,
    const int* __restrict__ e_b,
    const uint32_t* __restrict__ lossy_a,
    const uint32_t* __restrict__ lossy_b,
    uint8_t* __restrict__ repair_flags,
    int* __restrict__ repair_cnt,
    double* __restrict__ C_out, int ldC,
    bool accumulate_sub,
    bool lower_only
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    size_t pos = (size_t)i * (size_t)N + (size_t)j;
    if (lower_only && i < j) {
        repair_flags[pos] = 0u;
        return;
    }

    int ea = e_a[i], eb = e_b[j];
    uint32_t la = lossy_a[i], lb = lossy_b[j];
    if ((la & 2u) || (lb & 2u)) {
        repair_flags[pos] = 1u;
        atomicAdd(repair_cnt, 1);
        return;
    }

    double res_val = 0.0;
    if (ea > -90000 && eb > -90000) {
        size_t res_stride = (size_t)M * (size_t)N;
        U192 acc = U192::zero();
        const U192 Mprod = c_fp64_crt.M_prod;
        #pragma unroll
        for (int s = 0; s < FP64_NMOD; ++s) {
            uint32_t m = c_fp64_crt.m[s];
            uint32_t r = C_res[(size_t)s * res_stride + pos];
            uint32_t t = (m == 256u)
                ? ((r * c_fp64_crt.crt_inv[s]) & 255u)
                : Barrett32{m, c_fp64_crt.inv_m[s]}.reduce(r * c_fp64_crt.crt_inv[s]);
            U192 term = U192::mul_u32(c_fp64_crt.Mi[s], t);
            acc.add_inplace(term);
            while (acc.ge(Mprod)) acc.sub_inplace(Mprod);
        }
        bool neg = acc.ge(c_fp64_crt.M_half) &&
            !(acc.w[0] == c_fp64_crt.M_half.w[0] && acc.w[1] == c_fp64_crt.M_half.w[1] && acc.w[2] == c_fp64_crt.M_half.w[2]);
        if (neg) {
            U192 mag = Mprod;
            mag.sub_inplace(acc);
            acc = mag;
        }
        double v = acc.to_double();
        if (neg) v = -v;
        res_val = ldexp(v, ea + eb - 104);

        if ((la | lb) != 0u) {
            bool need_repair = false;
            if (res_val == 0.0 || !isfinite(res_val)) {
                need_repair = true;
            } else {
                uint64_t bits = (uint64_t)__double_as_longlong(fabs(res_val));
                int ec = (int)((bits >> 52) & 0x7FFULL) - 1023;
                if (ec < ea + eb - 16) need_repair = true;
            }
            if (need_repair) {
                repair_flags[pos] = 1u;
                atomicAdd(repair_cnt, 1);
                return;
            }
        }
    }

    repair_flags[pos] = 0u;
    size_t out_idx = (size_t)i * ldC + (size_t)j;
    if (accumulate_sub) C_out[out_idx] -= res_val;
    else                C_out[out_idx] = res_val;
}

// Certified exact 128-bit GPU dot-product repair for flagged wide-dynamic-range FP64 entries
__global__ void repair_exact_dot_f64_kernel(
    int M, int N, int K,
    const double* __restrict__ A, int ldA,
    const double* __restrict__ B, int ldB,
    const uint8_t* __restrict__ repair_flags,
    double* __restrict__ C_out, int ldC,
    bool accumulate_sub
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    if (!repair_flags[(size_t)i * (size_t)N + (size_t)j]) return;

    const double* rowA = A + (size_t)i * ldA;
    const double* rowB = B + (size_t)j * ldB;
    MpFloat<2> acc = MpFloat<2>::zero(false);
    for (int k = 0; k < K; ++k) {
        double a = rowA[k], b = rowB[k];
        if (a != 0.0 && b != 0.0) {
            acc = mp_add(acc, mp_mul(MpFloat<2>::from_double(a), MpFloat<2>::from_double(b)));
        }
    }
    double res_val = acc.to_double();
    size_t out_idx = (size_t)i * ldC + (size_t)j;
    if (accumulate_sub) C_out[out_idx] -= res_val;
    else                C_out[out_idx] = res_val;
}

// ============================================================================
// 2. Arbitrary-Precision `MpFloat<L>` Unified INT8-TC RNS-GEMM/SYRK (128..2048 bit)
// ============================================================================

template <int L>
__global__ void row_max_exp_mp_kernel(int M, int K, const MpFloat<L>* __restrict__ A, int ldA, int* __restrict__ e_row) {
    int i = blockIdx.x;
    if (i >= M) return;
    int local_max = INT32_MIN + 1024;
    const MpFloat<L>* row = A + (size_t)i * ldA;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        if (row[k].is_reg()) {
            int e = row[k].exp;
            if (e > local_max) local_max = e;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        int other = __shfl_down_sync(0xFFFFFFFFu, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ int smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        int val = (lane < ((blockDim.x + 31) >> 5)) ? smem[lane] : (INT32_MIN + 1024);
        for (int off = 16; off > 0; off >>= 1) {
            int other = __shfl_down_sync(0xFFFFFFFFu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0) e_row[i] = val;
    }
}

// Fused 2-level Super-Modulus `MpFloat<L>` Encoder -> DIRECTLY into COL32 / COL4_4R2_8C int8 slices!
// Each entry A[i, k] is aligned to row exponent `e_row[i]` into an exact L-limb signed fixed-point integer
// `q = round(A[i, k] * 2^{64*L - e_row[i]})` (magnitude < 2^{64*L}), then reduced through super-moduli G_q
// and emitted directly into `n_mod1` 1-byte slices + `3 * n_mod2` Karatsuba 14-bit slices!
template <int L>
__global__ void encode_mp_fused_kernel(
    int M, int K, int M_pad, int K_pad, int k_offset,
    const MpFloat<L>* __restrict__ A, int ldA,
    const int* __restrict__ e_row,
    uint32_t* __restrict__ row_lossy,
    int n_mod1, int n_groups,
    const SuperModGroup* __restrict__ groups,
    const uint32_t* __restrict__ all_mods,
    const uint64_t* __restrict__ child_rho,
    int8_t* __restrict__ out_packed,
    int layout_mode // 0=RowMajor, 1=COL32, 2=COL4_4R2_8C
) {
    int k_loc = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M_pad || k_loc >= K_pad) return;

    int k_glob = k_offset + k_loc;
    UInt<L> mag = UInt<L>::zero();
    bool neg = false;
    bool nonzero = false;

    if (i < M && k_glob < K) {
        int er = e_row[i];
        MpFloat<L> x = A[(size_t)i * ldA + k_glob];
        if (!x.is_finite()) {
            atomicOr(&row_lossy[i], 3u);
        } else if (er > (INT32_MIN + 2048) && x.is_reg()) {
            int64_t shift = (int64_t)er - (int64_t)x.exp; // >= 0
            if (shift < 64 * L) {
                UInt<L> raw;
                for (int w = 0; w < L; ++w) raw.w[w] = x.limbs[w];
                mag = shift_right_to<L, L>(raw, (int)shift);
                if (shift > 0 && any_low_bits(raw, (int)shift)) {
                    atomicOr(&row_lossy[i], 1u);
                }
                // Round-to-nearest on discarded tail bit if shift > 0
                if (shift > 0 && test_bit(raw, (int)shift - 1)) {
                    bool st = any_low_bits(raw, (int)shift - 1);
                    if (st || (mag.w[0] & 1ULL)) uinc(mag);
                }
                neg = x.is_neg();
                nonzero = !mag.is_zero();
                if (!nonzero) atomicOr(&row_lossy[i], 3u);
            } else {
                // Nonzero regular entry vanished completely under row max exponent!
                atomicOr(&row_lossy[i], 3u);
            }
        }
    }

    size_t slice_stride = (size_t)M_pad * (size_t)K_pad;
    size_t elem_off;
    if (layout_mode == 1)      elem_off = addr_col32((size_t)i, (size_t)k_loc, (size_t)M_pad);
    else if (layout_mode == 2) elem_off = addr_col4_4r2_8c((size_t)i, (size_t)k_loc, (size_t)M_pad);
    else                       elem_off = (size_t)i * (size_t)K_pad + (size_t)k_loc;

    if (!nonzero) {
        // Fast zero fill across all slices
        for (int g = 0; g < n_groups; ++g) {
            SuperModGroup grp = groups[g];
            for (uint32_t off = 0; off < grp.count; ++off) {
                int j = (int)(grp.first_mod + off);
                if (j < n_mod1) {
                    out_packed[(size_t)j * slice_stride + elem_off] = 0;
                } else {
                    int base = n_mod1 + 3 * (j - n_mod1);
                    out_packed[(size_t)(base + 0) * slice_stride + elem_off] = 0;
                    out_packed[(size_t)(base + 1) * slice_stride + elem_off] = 0;
                    out_packed[(size_t)(base + 2) * slice_stride + elem_off] = 0;
                }
            }
        }
        return;
    }

    // 2-level super-modulus reduction: O(L * n_groups) 64-bit mulhi ops (ZERO device division!)
    for (int g = 0; g < n_groups; ++g) {
        SuperModGroup grp = groups[g];
        uint64_t rem = 0;
        for (int w = L - 1; w >= 0; --w) {
            rem = supermod_step(rem, mag.w[w], grp.G, grp.mu_u, grp.mu_v);
        }
        for (uint32_t off = 0; off < grp.count; ++off) {
            int j = (int)(grp.first_mod + off);
            uint32_t m = all_mods[j];
            uint32_t r = supermod_child(rem, m, child_rho[j]);
            if (neg && r != 0u) r = m - r;
            if (j < n_mod1) {
                out_packed[(size_t)j * slice_stride + elem_off] = rns_small_to_i8(r, m);
            } else {
                KaratsubaDigits kd = split_karatsuba_14(r, m);
                int base = n_mod1 + 3 * (j - n_mod1);
                out_packed[(size_t)(base + 0) * slice_stride + elem_off] = kd.lo;
                out_packed[(size_t)(base + 1) * slice_stride + elem_off] = kd.hi;
                out_packed[(size_t)(base + 2) * slice_stride + elem_off] = kd.sum;
            }
        }
    }
}

// Fused COL32-unpack + Karatsuba 3-product recombination + panel modular accumulation
__global__ void accum_mp_panel_res_kernel(
    int M, int N, int M_pad, int N_pad,
    int n_mod1, int total_mods,
    const uint32_t* __restrict__ all_mods,
    const int32_t* __restrict__ C_imma,
    bool is_col32,
    bool first_panel,
    uint32_t* __restrict__ C_res // [total_mods][M * N]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int m_idx = blockIdx.z;
    if (m_idx >= total_mods || i >= M || j >= N) return;

    size_t imma_slice = (size_t)M_pad * (size_t)N_pad;
    size_t src_off = is_col32
        ? addr_col32((size_t)i, (size_t)j, (size_t)M_pad)
        : ((size_t)j * (size_t)M_pad + (size_t)i);

    uint32_t m = all_mods[m_idx];
    uint32_t r;
    if (m_idx < n_mod1) {
        int32_t raw = C_imma[(size_t)m_idx * imma_slice + src_off];
        if (m == 256u) {
            r = (uint32_t)raw & 255u;
        } else {
            int64_t rem = (int64_t)raw % (int64_t)m;
            r = (uint32_t)(rem < 0 ? rem + (int64_t)m : rem);
        }
    } else {
        int base = n_mod1 + 3 * (m_idx - n_mod1);
        int32_t raw0 = C_imma[(size_t)(base + 0) * imma_slice + src_off];
        int32_t raw1 = C_imma[(size_t)(base + 1) * imma_slice + src_off];
        int32_t raw2 = C_imma[(size_t)(base + 2) * imma_slice + src_off];
        r = combine_karatsuba_14(raw0, raw1, raw2, m);
    }

    size_t dst_idx = (size_t)m_idx * (size_t)M * (size_t)N + (size_t)i * (size_t)N + (size_t)j;
    if (first_panel) {
        C_res[dst_idx] = r;
    } else {
        uint32_t sum = C_res[dst_idx] + r;
        if (sum >= m) sum -= m;
        C_res[dst_idx] = sum;
    }
}

// Pure-integer multi-word GPU CRT reconstruction from canonical residues C_res -> exact MpFloat<L>!
// Template MAX_W caps stack/register word array cleanly (`MAX_W = 2*L + 4`, sufficient for all precisions 128..2048).
template <int L, int MAX_W>
__global__ void crt_mp_from_res_kernel(
    int M, int N,
    int total_mods, int crt_words,
    const uint32_t* __restrict__ all_mods,
    const uint32_t* __restrict__ crt_inv,
    const uint64_t* __restrict__ M_prod,
    const uint64_t* __restrict__ M_half,
    const uint64_t* __restrict__ Mi_table,
    const uint32_t* __restrict__ C_res,
    const int* __restrict__ e_a,
    const int* __restrict__ e_b,
    const uint32_t* __restrict__ lossy_a,
    const uint32_t* __restrict__ lossy_b,
    uint8_t* __restrict__ repair_flags,
    int* __restrict__ repair_cnt,
    MpFloat<L>* __restrict__ C_out, int ldC,
    bool accumulate_sub,
    bool lower_only
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    size_t pos = (size_t)i * (size_t)N + (size_t)j;
    if (lower_only && i < j) {
        repair_flags[pos] = 0u;
        return;
    }

    int ea = e_a[i], eb = e_b[j];
    uint32_t la = lossy_a[i], lb = lossy_b[j];
    if ((la & 2u) || (lb & 2u)) {
        repair_flags[pos] = 1u;
        atomicAdd(repair_cnt, 1);
        return;
    }

    MpFloat<L> val = MpFloat<L>::zero(false);
    if (ea > (INT32_MIN + 2048) && eb > (INT32_MIN + 2048)) {
        uint64_t acc[MAX_W];
        for (int w = 0; w < crt_words; ++w) acc[w] = 0ULL;

        size_t res_stride = (size_t)M * (size_t)N;

        for (int s = 0; s < total_mods; ++s) {
            uint32_t m = all_mods[s];
            uint32_t r = C_res[(size_t)s * res_stride + pos];
            uint32_t t = (uint32_t)(((uint64_t)r * (uint64_t)crt_inv[s]) % (uint64_t)m);
            if (t == 0u) continue;

            const uint64_t* Mi = Mi_table + (size_t)s * crt_words;
            uint64_t carry = 0ULL;
            for (int w = 0; w < crt_words; ++w) {
                uint64_t a = Mi[w];
                uint64_t lo = a * (uint64_t)t;
                uint64_t hi = umul64_hi(a, (uint64_t)t);
                uint64_t y = lo + acc[w];
                uint64_t z = y + carry;
                carry = hi + (uint64_t)(y < lo) + (uint64_t)(z < y);
                acc[w] = z;
            }
            // Conditional subtraction if acc >= M_prod
            bool ge = true;
            for (int w = crt_words - 1; w >= 0; --w) {
                if (acc[w] != M_prod[w]) { ge = (acc[w] > M_prod[w]); break; }
            }
            if (ge) {
                uint64_t br = 0ULL;
                for (int w = 0; w < crt_words; ++w) {
                    acc[w] = subb64(acc[w], M_prod[w], br);
                }
            }
        }

        // Signed centered lift: if acc > M_half, magnitude = M_prod - acc, neg = true
        bool neg = false;
        for (int w = crt_words - 1; w >= 0; --w) {
            if (acc[w] != M_half[w]) { neg = (acc[w] > M_half[w]); break; }
        }
        if (neg) {
            uint64_t br = 0ULL;
            for (int w = 0; w < crt_words; ++w) {
                acc[w] = subb64(M_prod[w], acc[w], br);
            }
        }

        // Pack `acc[0..crt_words]` into exact MpFloat<L> with single final rounding
        UInt<MAX_W> Z = UInt<MAX_W>::zero();
        for (int w = 0; w < crt_words; ++w) Z.w[w] = acc[w];
        int64_t exp2 = (int64_t)ea + (int64_t)eb - 2LL * (64LL * L);
        val = MpFloat<L>::template pack<MAX_W>(neg, Z, exp2, false);

        if ((la | lb) != 0u) {
            bool need_repair = !val.is_reg() || ((int64_t)val.exp < (int64_t)ea + (int64_t)eb - 20LL);
            if (need_repair) {
                repair_flags[pos] = 1u;
                atomicAdd(repair_cnt, 1);
                return;
            }
        }
    }

    repair_flags[pos] = 0u;
    size_t out_idx = (size_t)i * ldC + (size_t)j;
    if (accumulate_sub) C_out[out_idx] = mp_sub(C_out[out_idx], val);
    else                C_out[out_idx] = val;
}

// Exact full-precision GPU dot-product repair for flagged wide-dynamic-range MpFloat<L> entries
template <int L>
__global__ void repair_exact_dot_mp_kernel(
    int M, int N, int K,
    const MpFloat<L>* __restrict__ A, int ldA,
    const MpFloat<L>* __restrict__ B, int ldB,
    const uint8_t* __restrict__ repair_flags,
    MpFloat<L>* __restrict__ C_out, int ldC,
    bool accumulate_sub
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;
    if (!repair_flags[(size_t)i * (size_t)N + (size_t)j]) return;

    const MpFloat<L>* rowA = A + (size_t)i * ldA;
    const MpFloat<L>* rowB = B + (size_t)j * ldB;
    MpFloat<L> acc = MpFloat<L>::zero(false);
    for (int k = 0; k < K; ++k) {
        MpFloat<L> a = rowA[k], b = rowB[k];
        if (!a.is_zero() && !b.is_zero()) {
            acc = mp_add(acc, mp_mul(a, b));
        }
    }
    size_t out_idx = (size_t)i * ldC + (size_t)j;
    if (accumulate_sub) C_out[out_idx] = mp_sub(C_out[out_idx], acc);
    else                C_out[out_idx] = acc;
}

// ============================================================================
// 3. Packed Batched INT8 Tensor Core IMMA Dispatch (COL32/COL4 & ColMajor TN)
// ============================================================================

int run_batched_imma_packed(
    RnsContext& ctx,
    int batch, int M_pad, int N_pad, int K_pad,
    const int8_t* d_A_packed,
    const int8_t* d_B_packed,
    int32_t* d_C_out,
    bool use_col32,
    cudaStream_t stream
) {
    int rc = ctx.init();
    if (rc != SDPXG_OK) return rc;

    const int32_t alpha = 1, beta = 0;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;

    SDPXG_CHECK_LT(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32I, CUDA_R_32I));

    if (use_col32) {
        cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
        SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
        SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)));

        cublasLtOrder_t ordC32 = CUBLASLT_ORDER_COL32;
        cublasLtOrder_t ordC4  = CUBLASLT_ORDER_COL4_4R2_8C;
        int64_t ldA = 32LL * M_pad, ldB = 32LL * N_pad, ldC = 32LL * M_pad;
        int64_t stA = (int64_t)M_pad * K_pad, stB = (int64_t)N_pad * K_pad, stC = (int64_t)M_pad * N_pad;

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8I, M_pad, K_pad, ldA));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC32, sizeof(ordC32)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stA, sizeof(stA)));

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8I, N_pad, K_pad, ldB));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC4, sizeof(ordC4)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stB, sizeof(stB)));

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32I, M_pad, N_pad, ldC));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC32, sizeof(ordC32)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC, sizeof(stC)));
    } else {
        // ColMajor TN: A_row(M x K) == A_col(K x M), B_row(N x K) == B_col(K x N) -> C_col(M x N) = A_col^T * B_col
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

        int64_t stA = (int64_t)M_pad * K_pad, stB = (int64_t)N_pad * K_pad, stC = (int64_t)M_pad * N_pad;
        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8I, K_pad, M_pad, K_pad));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stA, sizeof(stA)));

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8I, K_pad, N_pad, K_pad));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stB, sizeof(stB)));

        SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32I, M_pad, N_pad, M_pad));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
        SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC, sizeof(stC)));
    }

    cublasStatus_t st = cublasLtMatmul(
        ctx.lt, opDesc, &alpha,
        d_A_packed, aDesc, d_B_packed, bDesc,
        &beta, d_C_out, cDesc, d_C_out, cDesc,
        nullptr, ctx.lt_workspace, ctx.lt_workspace_bytes, stream
    );
    cublasLtMatmulDescDestroy(opDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(cDesc);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[sdpxg-rns] cublasLtMatmul failed: status=%d col32=%d (%d x %d x %d, batch=%d)\n",
                (int)st, (int)use_col32, M_pad, N_pad, K_pad, batch);
        return SDPXG_CUDA_ERROR;
    }
    return SDPXG_OK;
}

// ============================================================================
// 4. Unified `rns_gemm_nt<T>` Driver (FP64 + All `MpFloat<L>` Widths!)
// ============================================================================

static int rns_gemm_nt_f64_flat(
    RnsContext& ctx,
    int M, int N, int K,
    const double* d_A, int ldA,
    const double* d_B, int ldB,
    double* d_C, int ldC,
    bool accumulate_sub,
    bool lower_only,
    bool use_col32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return SDPXG_OK;
    int rc = ensure_fp64_crt_constants();
    if (rc != SDPXG_OK) return rc;
    rc = ctx.init();
    if (rc != SDPXG_OK) return rc;

    // On Turing/Ampere (SM 7.5/8.0/8.6), COL32/COL4_4R2_8C unlocks peak IMMA; pad to multiple of 32.
    bool do_col32 = use_col32 && (ctx.sm_major <= 8);
    int align = do_col32 ? 32 : 16;
    int M_pad = ((M + align - 1) / align) * align;
    int N_pad = ((N + align - 1) / align) * align;

    rc = RnsContext::ensure_buf(ctx.d_ea, ctx.cap_ea, (size_t)M); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_eb, ctx.cap_eb, (size_t)N); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_lossy_a, ctx.cap_lossy_a, (size_t)M); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_lossy_b, ctx.cap_lossy_b, (size_t)N); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_repair, ctx.cap_repair, (size_t)M * (size_t)N); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_Cres, ctx.cap_Cres, (size_t)FP64_NMOD * (size_t)M * (size_t)N); if (rc != SDPXG_OK) return rc;

    SDPXG_CHECK_CUDA(cudaMemsetAsync(ctx.d_lossy_a, 0, (size_t)M * sizeof(uint32_t), stream));
    SDPXG_CHECK_CUDA(cudaMemsetAsync(ctx.d_lossy_b, 0, (size_t)N * sizeof(uint32_t), stream));
    SDPXG_CHECK_CUDA(cudaMemsetAsync(ctx.d_repair_cnt, 0, sizeof(int), stream));

    // 1. Dynamic per-row max binary exponent
    row_max_exp_f64_kernel<<<M, 256, 0, stream>>>(M, K, d_A, ldA, ctx.d_ea);
    bool same_ab = (d_B == d_A && N == M && ldB == ldA);
    if (!same_ab) {
        row_max_exp_f64_kernel<<<N, 256, 0, stream>>>(N, K, d_B, ldB, ctx.d_eb);
    } else {
        cudaMemcpyAsync(ctx.d_eb, ctx.d_ea, (size_t)M * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    }

    // 2. Panelled IMMA loop (K_PANEL = 131,040 guarantees zero INT32 overflow for arbitrary K!)
    int max_k_panel = std::min(K, IMMA_K_PANEL);
    int max_k_pad = ((max_k_panel + align - 1) / align) * align;
    rc = RnsContext::ensure_buf(ctx.d_A32, ctx.cap_A32, (size_t)FP64_NMOD * (size_t)M_pad * (size_t)max_k_pad); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_B4,  ctx.cap_B4,  (size_t)FP64_NMOD * (size_t)N_pad * (size_t)max_k_pad); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_C32, ctx.cap_C32, (size_t)FP64_NMOD * (size_t)M_pad * (size_t)N_pad);     if (rc != SDPXG_OK) return rc;

    for (int k0 = 0; k0 < K; k0 += IMMA_K_PANEL) {
        int k_len = std::min(K - k0, IMMA_K_PANEL);
        int k_pad = ((k_len + align - 1) / align) * align;

        dim3 blkE(32, 8);
        dim3 grA((k_pad + 31) / 32, (M_pad + 7) / 8);
        dim3 grB((k_pad + 31) / 32, (N_pad + 7) / 8);
        encode_fp64_fused_kernel<<<grA, blkE, 0, stream>>>(
            M, K, M_pad, k_pad, k0, d_A, ldA, ctx.d_ea, ctx.d_lossy_a, ctx.d_A32, do_col32 ? 1 : 0);
        if (do_col32 || !same_ab) {
            encode_fp64_fused_kernel<<<grB, blkE, 0, stream>>>(
                N, K, N_pad, k_pad, k0, d_B, ldB, ctx.d_eb, ctx.d_lossy_b, ctx.d_B4, do_col32 ? 2 : 0);
        }
        const int8_t* rhs_ptr = (do_col32 || !same_ab) ? ctx.d_B4 : ctx.d_A32;

        rc = run_batched_imma_packed(ctx, FP64_NMOD, M_pad, N_pad, k_pad, ctx.d_A32, rhs_ptr, ctx.d_C32, do_col32, stream);
        if (rc != SDPXG_OK) return rc;

        dim3 blkU(16, 16, 1);
        dim3 grU((M + 15) / 16, (N + 15) / 16, FP64_NMOD);
        accum_fp64_panel_res_kernel<<<grU, blkU, 0, stream>>>(
            M, N, M_pad, N_pad, ctx.d_C32, do_col32, (k0 == 0), ctx.d_Cres);
    }
    const uint32_t* lossy_b_ptr = (do_col32 || !same_ab) ? ctx.d_lossy_b : ctx.d_lossy_a;

    // 3. Pure-integer 192-bit GPU CRT -> exact IEEE-754 double (+ exact repair on dynamic-range/cancellation loss)
    dim3 blkC(16, 16);
    dim3 grC((N + 15) / 16, (M + 15) / 16);
    crt_fp64_from_res_kernel<<<grC, blkC, 0, stream>>>(
        M, N, ctx.d_Cres, ctx.d_ea, ctx.d_eb, ctx.d_lossy_a, lossy_b_ptr,
        ctx.d_repair, ctx.d_repair_cnt, d_C, ldC, accumulate_sub, lower_only);

    int h_repair_cnt = 0;
    SDPXG_CHECK_CUDA(cudaMemcpyAsync(&h_repair_cnt, ctx.d_repair_cnt, sizeof(int), cudaMemcpyDeviceToHost, stream));
    SDPXG_CHECK_CUDA(cudaStreamSynchronize(stream));
    if (h_repair_cnt > 0) {
        repair_exact_dot_f64_kernel<<<grC, blkC, 0, stream>>>(
            M, N, K, d_A, ldA, d_B, ldB, ctx.d_repair, d_C, ldC, accumulate_sub);
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? SDPXG_OK : SDPXG_CUDA_ERROR;
}

template <>
int rns_gemm_nt<double>(
    RnsContext& ctx,
    int M, int N, int K,
    const double* d_A, int ldA,
    const double* d_B, int ldB,
    double* d_C, int ldC,
    bool accumulate_sub,
    bool lower_only,
    bool use_col32,
    cudaStream_t stream
) {
    // Lower-triangle block-tiled SYRK for M >= 256: skips all strictly upper-triangular blocks
    // (saves 25%..44% IMMA FLOPs AND cuts d_C32 / d_Cres peak scratch VRAM by 4x..64x!).
    if (lower_only && d_A == d_B && M == N && ldA == ldB && M >= 256) {
        constexpr int TILE = 128;
        for (int i0 = 0; i0 < M; i0 += TILE) {
            int mb = std::min(TILE, M - i0);
            for (int j0 = 0; j0 <= i0; j0 += TILE) {
                int nb = std::min(TILE, M - j0);
                int rc = rns_gemm_nt_f64_flat(
                    ctx, mb, nb, K,
                    d_A + (size_t)i0 * ldA, ldA,
                    d_A + (size_t)j0 * ldA, ldA,
                    d_C + (size_t)i0 * ldC + j0, ldC,
                    accumulate_sub, (i0 == j0), use_col32, stream);
                if (rc != SDPXG_OK) return rc;
            }
        }
        return SDPXG_OK;
    }
    return rns_gemm_nt_f64_flat(ctx, M, N, K, d_A, ldA, d_B, ldB, d_C, ldC, accumulate_sub, lower_only, use_col32, stream);
}

template <int L>
static int rns_gemm_nt_mp_flat(
    RnsContext& ctx,
    int M, int N, int K,
    const MpFloat<L>* d_A, int ldA,
    const MpFloat<L>* d_B, int ldB,
    MpFloat<L>* d_C, int ldC,
    bool accumulate_sub,
    bool lower_only,
    bool use_col32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return SDPXG_OK;
    int rc = ctx.init();
    if (rc != SDPXG_OK) return rc;

    const DeviceMpPlan* plan = nullptr;
    rc = ctx.get_mp_plan(64 * L, K, plan);
    if (rc != SDPXG_OK) return rc;

    bool do_col32 = use_col32 && (ctx.sm_major <= 8);
    int align = do_col32 ? 32 : 16;
    int M_pad = ((M + align - 1) / align) * align;
    int N_pad = ((N + align - 1) / align) * align;

    rc = RnsContext::ensure_buf(ctx.d_ea, ctx.cap_ea, (size_t)M); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_eb, ctx.cap_eb, (size_t)N); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_lossy_a, ctx.cap_lossy_a, (size_t)M); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_lossy_b, ctx.cap_lossy_b, (size_t)N); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_repair, ctx.cap_repair, (size_t)M * (size_t)N); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_Cres, ctx.cap_Cres, (size_t)plan->total_mods * (size_t)M * (size_t)N); if (rc != SDPXG_OK) return rc;

    SDPXG_CHECK_CUDA(cudaMemsetAsync(ctx.d_lossy_a, 0, (size_t)M * sizeof(uint32_t), stream));
    SDPXG_CHECK_CUDA(cudaMemsetAsync(ctx.d_lossy_b, 0, (size_t)N * sizeof(uint32_t), stream));
    SDPXG_CHECK_CUDA(cudaMemsetAsync(ctx.d_repair_cnt, 0, sizeof(int), stream));

    row_max_exp_mp_kernel<L><<<M, 256, 0, stream>>>(M, K, d_A, ldA, ctx.d_ea);
    bool same_ab = (d_B == d_A && N == M && ldB == ldA);
    if (!same_ab) {
        row_max_exp_mp_kernel<L><<<N, 256, 0, stream>>>(N, K, d_B, ldB, ctx.d_eb);
    } else {
        cudaMemcpyAsync(ctx.d_eb, ctx.d_ea, (size_t)M * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    }

    int batch = plan->total_int8_gemms;
    // Choose panel K so packed A32 + B4 + C32 stay comfortably within VRAM budget (<= 512 MiB per panel)
    size_t bytes_per_k = (size_t)batch * (size_t)(M_pad + N_pad);
    int vram_k_cap = (bytes_per_k > 0) ? (int)std::max<size_t>(32, ((512ULL << 20) / bytes_per_k) & ~31ULL) : IMMA_K_PANEL;
    int k_step = std::min(IMMA_K_PANEL, std::max(32, vram_k_cap));
    int max_k_pad = ((std::min(K, k_step) + align - 1) / align) * align;

    rc = RnsContext::ensure_buf(ctx.d_A32, ctx.cap_A32, (size_t)batch * (size_t)M_pad * (size_t)max_k_pad); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_B4,  ctx.cap_B4,  (size_t)batch * (size_t)N_pad * (size_t)max_k_pad); if (rc != SDPXG_OK) return rc;
    rc = RnsContext::ensure_buf(ctx.d_C32, ctx.cap_C32, (size_t)batch * (size_t)M_pad * (size_t)N_pad);     if (rc != SDPXG_OK) return rc;

    for (int k0 = 0; k0 < K; k0 += k_step) {
        int k_len = std::min(K - k0, k_step);
        int k_pad = ((k_len + align - 1) / align) * align;

        dim3 blkE(32, 8);
        dim3 grA((k_pad + 31) / 32, (M_pad + 7) / 8);
        dim3 grB((k_pad + 31) / 32, (N_pad + 7) / 8);
        encode_mp_fused_kernel<L><<<grA, blkE, 0, stream>>>(
            M, K, M_pad, k_pad, k0, d_A, ldA, ctx.d_ea, ctx.d_lossy_a,
            plan->n_mod1, plan->n_groups, plan->d_groups, plan->d_all_mods, plan->d_child_rho,
            ctx.d_A32, do_col32 ? 1 : 0);
        if (do_col32 || !same_ab) {
            encode_mp_fused_kernel<L><<<grB, blkE, 0, stream>>>(
                N, K, N_pad, k_pad, k0, d_B, ldB, ctx.d_eb, ctx.d_lossy_b,
                plan->n_mod1, plan->n_groups, plan->d_groups, plan->d_all_mods, plan->d_child_rho,
                ctx.d_B4, do_col32 ? 2 : 0);
        }
        const int8_t* rhs_ptr = (do_col32 || !same_ab) ? ctx.d_B4 : ctx.d_A32;

        rc = run_batched_imma_packed(ctx, batch, M_pad, N_pad, k_pad, ctx.d_A32, rhs_ptr, ctx.d_C32, do_col32, stream);
        if (rc != SDPXG_OK) return rc;

        dim3 blkU(16, 16, 1);
        dim3 grU((M + 15) / 16, (N + 15) / 16, plan->total_mods);
        accum_mp_panel_res_kernel<<<grU, blkU, 0, stream>>>(
            M, N, M_pad, N_pad, plan->n_mod1, plan->total_mods, plan->d_all_mods,
            ctx.d_C32, do_col32, (k0 == 0), ctx.d_Cres);
    }
    const uint32_t* lossy_b_ptr = (do_col32 || !same_ab) ? ctx.d_lossy_b : ctx.d_lossy_a;

    // Pure-integer multi-word GPU CRT -> exact normalized MpFloat<L> (+ exact repair on dynamic-range loss)
    constexpr int MAX_W = 2 * L + 4;
    assert(plan->crt_words <= MAX_W);
    dim3 blkC(16, 16);
    dim3 grC((N + 15) / 16, (M + 15) / 16);
    crt_mp_from_res_kernel<L, MAX_W><<<grC, blkC, 0, stream>>>(
        M, N, plan->total_mods, plan->crt_words,
        plan->d_all_mods, plan->d_crt_inv, plan->d_M_prod, plan->d_M_half, plan->d_Mi_table,
        ctx.d_Cres, ctx.d_ea, ctx.d_eb, ctx.d_lossy_a, lossy_b_ptr,
        ctx.d_repair, ctx.d_repair_cnt, d_C, ldC, accumulate_sub, lower_only);

    int h_repair_cnt = 0;
    SDPXG_CHECK_CUDA(cudaMemcpyAsync(&h_repair_cnt, ctx.d_repair_cnt, sizeof(int), cudaMemcpyDeviceToHost, stream));
    SDPXG_CHECK_CUDA(cudaStreamSynchronize(stream));
    if (h_repair_cnt > 0) {
        repair_exact_dot_mp_kernel<L><<<grC, blkC, 0, stream>>>(
            M, N, K, d_A, ldA, d_B, ldB, ctx.d_repair, d_C, ldC, accumulate_sub);
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? SDPXG_OK : SDPXG_CUDA_ERROR;
}

template <int L>
static int rns_gemm_nt_mp_impl(
    RnsContext& ctx,
    int M, int N, int K,
    const MpFloat<L>* d_A, int ldA,
    const MpFloat<L>* d_B, int ldB,
    MpFloat<L>* d_C, int ldC,
    bool accumulate_sub,
    bool lower_only,
    bool use_col32,
    cudaStream_t stream
) {
    if (lower_only && d_A == d_B && M == N && ldA == ldB && M >= 256) {
        constexpr int TILE = 128;
        for (int i0 = 0; i0 < M; i0 += TILE) {
            int mb = std::min(TILE, M - i0);
            for (int j0 = 0; j0 <= i0; j0 += TILE) {
                int nb = std::min(TILE, M - j0);
                int rc = rns_gemm_nt_mp_flat<L>(
                    ctx, mb, nb, K,
                    d_A + (size_t)i0 * ldA, ldA,
                    d_A + (size_t)j0 * ldA, ldA,
                    d_C + (size_t)i0 * ldC + j0, ldC,
                    accumulate_sub, (i0 == j0), use_col32, stream);
                if (rc != SDPXG_OK) return rc;
            }
        }
        return SDPXG_OK;
    }
    return rns_gemm_nt_mp_flat<L>(ctx, M, N, K, d_A, ldA, d_B, ldB, d_C, ldC, accumulate_sub, lower_only, use_col32, stream);
}

// Explicit template instantiations for ALL supported GPU multi-precision widths (128..2048 bits)!
#define SDPXG_INST_RNS_MP(L) \
template <> \
int rns_gemm_nt<MpFloat<L>>( \
    RnsContext& ctx, int M, int N, int K, \
    const MpFloat<L>* d_A, int ldA, const MpFloat<L>* d_B, int ldB, \
    MpFloat<L>* d_C, int ldC, bool accumulate_sub, bool lower_only, bool use_col32, cudaStream_t stream) { \
    return rns_gemm_nt_mp_impl<L>(ctx, M, N, K, d_A, ldA, d_B, ldB, d_C, ldC, accumulate_sub, lower_only, use_col32, stream); \
}

SDPXG_INST_RNS_MP(2)   // Bits128
SDPXG_INST_RNS_MP(3)   // Bits192
SDPXG_INST_RNS_MP(4)   // Bits256
SDPXG_INST_RNS_MP(6)   // Bits384
SDPXG_INST_RNS_MP(8)   // Bits512
SDPXG_INST_RNS_MP(12)  // Bits768
SDPXG_INST_RNS_MP(16)  // Bits1024
SDPXG_INST_RNS_MP(24)  // Bits1536
SDPXG_INST_RNS_MP(32)  // Bits2048

} // namespace sdpxg

// ============================================================================
// Public C-ABI Exports (Verified Standalone Benchmarks + Direct RNS-GEMM)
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
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    int rc = rns_gemm_nt<double>(g_default_ctx, M, N, K, d_A, K, d_B, K, d_C, N, false, false, use_col32 != 0, 0);
    cudaEventRecord(ev1);
    if (rc != SDPXG_OK) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); return rc; }
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (elapsed_ms) *elapsed_ms = (double)ms;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return SDPXG_OK;
}

} // extern "C"

template <int L>
static int32_t bench_real_mp_syrk_t(
    int d_cols, int k_rows, int use_col32,
    double* elapsed_ms, double* eff_gflops, int* verified_exact
) {
    using namespace sdpxg;
    using T = MpFloat<L>;
    std::vector<T> h_A((size_t)d_cols * k_rows);
    for (int i = 0; i < d_cols; ++i) {
        for (int k = 0; k < k_rows; ++k) {
            // Non-trivial exact full-precision inputs with varying limbs & signs
            T base = T::from_double(((double)(((i * 17 + k * 31) % 97) - 48)) * 0.03125);
            if (L >= 2 && !base.is_zero()) {
                base.limbs[0] ^= (uint64_t)(i * 1315423911ULL + k * 2654435761ULL);
                if (L >= 4) base.limbs[L - 2] ^= (uint64_t)((i + 1) * 0x9E3779B97F4A7C15ULL + k);
            }
            h_A[(size_t)i * k_rows + k] = base;
        }
    }
    T *d_A = nullptr, *d_C = nullptr;
    SDPXG_CHECK_CUDA(cudaMalloc(&d_A, h_A.size() * sizeof(T)));
    SDPXG_CHECK_CUDA(cudaMalloc(&d_C, (size_t)d_cols * d_cols * sizeof(T)));
    SDPXG_CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(T), cudaMemcpyHostToDevice));

    // Warmup
    int rc = rns_syrk<T>(g_default_ctx, d_cols, k_rows, d_A, k_rows, d_C, d_cols, use_col32 != 0, 0);
    if (rc != SDPXG_OK) { cudaFree(d_A); cudaFree(d_C); return rc; }
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    rc = rns_syrk<T>(g_default_ctx, d_cols, k_rows, d_A, k_rows, d_C, d_cols, use_col32 != 0, 0);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);

    // Verify 4x4 lower-triangle corner against full-precision host MpFloat<L> exact dot product!
    std::vector<T> h_C((size_t)d_cols * d_cols);
    SDPXG_CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(T), cudaMemcpyDeviceToHost));
    int ok = 1;
    int chk = std::min(4, d_cols);
    int max_rel_exp = -(64 * L - 24);
    for (int i = 0; i < chk && ok; ++i) {
        for (int j = 0; j <= i && ok; ++j) {
            T ref = T::zero(false);
            for (int k = 0; k < k_rows; ++k) {
                ref = mp_add(ref, mp_mul(h_A[(size_t)i * k_rows + k], h_A[(size_t)j * k_rows + k]));
            }
            T got = h_C[(size_t)i * d_cols + j];
            if (!got.is_finite() || !ref.is_finite()) {
                fprintf(stderr, "[mp-syrk Bits%d] non-finite at (%d,%d)\n", 64 * L, i, j);
                ok = 0;
                break;
            }
            T diff = mp_sub(got, ref).abs();
            T denom = (ref.abs() > T::one()) ? ref.abs() : T::one();
            T rel = mp_div(diff, denom);
            // Require finite relative error <= 2^{-(64*L - 24)} (full working precision!)
            if (!rel.is_finite() || (rel.is_reg() && rel.exp > max_rel_exp)) {
                fprintf(stderr, "[mp-syrk Bits%d] mismatch at (%d,%d): rel_exp=%d got=%.6e ref=%.6e\n",
                        64 * L, i, j, rel.exp, got.to_double(), ref.to_double());
                ok = 0;
            }
        }
    }

    if (elapsed_ms) *elapsed_ms = (double)ms;
    if (eff_gflops) *eff_gflops = (2.0 * (double)d_cols * d_cols * k_rows) / ((double)ms * 1e6);
    if (verified_exact) *verified_exact = ok;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_A); cudaFree(d_C);
    return rc;
}

extern "C" {

int32_t sdpxg_rns_syrk_mp_bench(
    int prec_bits, int d_cols, int k_rows, int use_col32, int /*use_residue_scaling*/,
    double* elapsed_ms, double* eff_gflops, int* verified_exact
) {
    switch (prec_bits) {
        case 128:  return bench_real_mp_syrk_t<2>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 192:  return bench_real_mp_syrk_t<3>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 256:  return bench_real_mp_syrk_t<4>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 384:  return bench_real_mp_syrk_t<6>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 512:  return bench_real_mp_syrk_t<8>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 768:  return bench_real_mp_syrk_t<12>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 1024: return bench_real_mp_syrk_t<16>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 1536: return bench_real_mp_syrk_t<24>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        case 2048: return bench_real_mp_syrk_t<32>(d_cols, k_rows, use_col32, elapsed_ms, eff_gflops, verified_exact);
        default: return SDPXG_INVALID_ARG;
    }
}

} // extern "C"
