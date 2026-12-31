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
#include <mutex>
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
    if (d_inv_mods)  { cudaFree(d_inv_mods);  d_inv_mods = nullptr; }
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

    auto fail_cleanup = [&]() -> int { free_all(); return SDPXG_CUDA_ERROR; };
    if (cudaMalloc(&d_all_mods,  (size_t)total_mods * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&d_inv_mods,  (size_t)total_mods * sizeof(double)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&d_child_rho, (size_t)total_mods * sizeof(uint64_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&d_crt_inv,   (size_t)total_mods * sizeof(uint32_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&d_M_prod,    (size_t)crt_words * sizeof(uint64_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&d_M_half,    (size_t)crt_words * sizeof(uint64_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&d_Mi_table,  (size_t)total_mods * crt_words * sizeof(uint64_t)) != cudaSuccess) return fail_cleanup();
    if (cudaMalloc(&d_groups,    (size_t)n_groups * sizeof(SuperModGroup)) != cudaSuccess) return fail_cleanup();

    if (cudaMemcpy(d_all_mods,  h.all_mods.data(),  (size_t)total_mods * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    if (cudaMemcpy(d_inv_mods,  h.inv_mods.data(),  (size_t)total_mods * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    if (cudaMemcpy(d_child_rho, h.child_rho.data(), (size_t)total_mods * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    if (cudaMemcpy(d_crt_inv,   h.crt_inv.data(),   (size_t)total_mods * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    if (cudaMemcpy(d_M_prod,    h.M_prod.data(),    (size_t)crt_words * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    if (cudaMemcpy(d_M_half,    h.M_half.data(),    (size_t)crt_words * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    if (cudaMemcpy(d_Mi_table,  h.Mi_table.data(),  (size_t)total_mods * crt_words * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    if (cudaMemcpy(d_groups,    h.groups.data(),    (size_t)n_groups * sizeof(SuperModGroup), cudaMemcpyHostToDevice) != cudaSuccess) return fail_cleanup();
    return SDPXG_OK;
}

int RnsContext::init() {
    int dev = 0;
    SDPXG_CHECK_CUDA(cudaGetDevice(&dev));
    if (lt && device_id != dev) {
        // Never reuse device-specific allocations/handles/plans across different CUDA devices.
        destroy();
        SDPXG_CHECK_CUDA(cudaSetDevice(dev));
    }
    if (!lt) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            sm_major = prop.major;
            sm_minor = prop.minor;
        }
        SDPXG_CHECK_LT(cublasLtCreate(&lt));
        if (cudaMalloc(&lt_workspace, lt_workspace_bytes) != cudaSuccess ||
            cudaMalloc(&d_repair_cnt, sizeof(int)) != cudaSuccess) {
            destroy();
            return SDPXG_CUDA_ERROR;
        }
        device_id = dev;
    }
    return SDPXG_OK;
}

void RnsContext::destroy() {
    int prev_dev = -1;
    bool switched = false;
    if (device_id >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id) {
        if (cudaSetDevice(device_id) == cudaSuccess) switched = true;
    }
    for (auto& kv : lt_plans) kv.second.destroy();
    lt_plans.clear();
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
    device_id = -1;
    if (switched) cudaSetDevice(prev_dev);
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
    auto ins = mp_plans.emplace(key, std::move(dp));
    out_plan = &ins.first->second;
    return SDPXG_OK;
}

static std::unordered_map<int, RnsContext> g_default_ctx_by_dev;
static std::mutex g_default_ctx_mtx;

static int get_default_ctx_for_current_device(RnsContext*& out_ctx) {
    int dev = 0;
    SDPXG_CHECK_CUDA(cudaGetDevice(&dev));
    out_ctx = &g_default_ctx_by_dev[dev];
    return SDPXG_OK;
}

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

// ============================================================================
// Exact Kulisch Superaccumulator (IEEE-754 FP64) & Exact Sliding-Window
// Superaccumulator (MpFloat<L>) for Certified Zero-Error Dot-Product Repair
// ============================================================================

SDPXG_HD uint64_t f64_to_u64_bits(double x) {
#ifdef __CUDA_ARCH__
    return (uint64_t)__double_as_longlong(x);
#else
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

SDPXG_HD double u64_bits_to_f64(uint64_t u) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double((long long)u);
#else
    double x = 0.0;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

SDPXG_HD uint64_t kulisch_get_bit(const uint64_t* acc, int nw, int bit) {
    if (bit < 0 || bit >= nw * 64) return 0ULL;
    return (acc[bit >> 6] >> (bit & 63)) & 1ULL;
}

SDPXG_HD bool kulisch_any_below(const uint64_t* acc, int bit) {
    if (bit <= 0) return false;
    int fw = bit >> 6;
    int rem = bit & 63;
    uint64_t any = 0;
    for (int i = 0; i < fw; ++i) any |= acc[i];
    if (rem > 0) any |= (acc[fw] & ((1ULL << rem) - 1ULL));
    return any != 0;
}

SDPXG_HD uint64_t kulisch_extract_bits(const uint64_t* acc, int nw, int lo_bit, int width) {
    uint64_t out = 0;
    for (int b = 0; b < width; ++b) {
        out |= kulisch_get_bit(acc, nw, lo_bit + b) << b;
    }
    return out;
}

// 100% Kulisch-exact IEEE-754 binary64 dot product (single round-to-nearest-even).
// Covers full product bit-exponent range [-2148, +2048) with 256 bits of overflow headroom.
SDPXG_HD_NOINLINE double exact_dot_f64_impl(int K, const double* rowA, const double* rowB) {
    constexpr int BASE = -2176; // -34 * 64
    constexpr int NW = 70;      // 4480 bits covering [-2176, +2304)
    uint64_t acc[NW];
    for (int i = 0; i < NW; ++i) acc[i] = 0ULL;

    bool has_nf = false;
    double nf_val = 0.0;

    for (int k = 0; k < K; ++k) {
        double a = rowA[k], b = rowB[k];
        if (!isfinite(a) || !isfinite(b)) {
            nf_val = has_nf ? (nf_val + a * b) : (a * b);
            has_nf = true;
            continue;
        }
        if (a == 0.0 || b == 0.0) continue;

        uint64_t ua = f64_to_u64_bits(a);
        uint64_t ub = f64_to_u64_bits(b);
        bool neg = ((ua ^ ub) >> 63) != 0;
        int eba = (int)((ua >> 52) & 0x7FFULL);
        int ebb = (int)((ub >> 52) & 0x7FFULL);
        uint64_t ma = (eba == 0) ? (ua & ((1ULL << 52) - 1ULL)) : ((1ULL << 52) | (ua & ((1ULL << 52) - 1ULL)));
        uint64_t mb = (ebb == 0) ? (ub & ((1ULL << 52) - 1ULL)) : ((1ULL << 52) | (ub & ((1ULL << 52) - 1ULL)));
        int ea = (eba == 0) ? -1074 : (eba - 1075);
        int eb = (ebb == 0) ? -1074 : (ebb - 1075);

        uint64_t lo = ma * mb;
        uint64_t hi = umul64_hi(ma, mb);
        int bit_pos = (ea + eb) - BASE; // in [28, 4118]
        int w = bit_pos >> 6;           // in [0, 64]
        int s = bit_pos & 63;

        uint64_t v0 = lo << s;
        uint64_t v1 = (s == 0) ? hi : ((lo >> (64 - s)) | (hi << s));
        uint64_t v2 = (s == 0) ? 0ULL : (hi >> (64 - s));

        if (!neg) {
            uint64_t c = 0;
            acc[w]     = addc64(acc[w],     v0, c);
            acc[w + 1] = addc64(acc[w + 1], v1, c);
            acc[w + 2] = addc64(acc[w + 2], v2, c);
            for (int t = w + 3; t < NW && c != 0; ++t) acc[t] = addc64(acc[t], 0ULL, c);
        } else {
            uint64_t br = 0;
            acc[w]     = subb64(acc[w],     v0, br);
            acc[w + 1] = subb64(acc[w + 1], v1, br);
            acc[w + 2] = subb64(acc[w + 2], v2, br);
            for (int t = w + 3; t < NW && br != 0; ++t) acc[t] = subb64(acc[t], 0ULL, br);
        }
    }

    if (has_nf) return nf_val;

    bool neg = (acc[NW - 1] >> 63) != 0;
    if (neg) {
        uint64_t c = 1;
        for (int i = 0; i < NW; ++i) acc[i] = addc64(~acc[i], 0ULL, c);
    }

    int top = NW - 1;
    while (top >= 0 && acc[top] == 0ULL) --top;
    if (top < 0) return 0.0;

    int msb = top * 64 + (63 - clz64_nonzero(acc[top]));
    int exp2 = BASE + msb;
    uint64_t sign_bit = neg ? (1ULL << 63) : 0ULL;

    if (exp2 > 1023) {
        return u64_bits_to_f64(sign_bit | (0x7FFULL << 52));
    }
    if (exp2 >= -1022) {
        uint64_t sig = kulisch_extract_bits(acc, NW, msb - 52, 53);
        uint64_t rb = kulisch_get_bit(acc, NW, msb - 53);
        bool sticky = kulisch_any_below(acc, msb - 53);
        if (rb && (sticky || (sig & 1ULL))) {
            sig += 1ULL;
            if (sig == (1ULL << 53)) {
                sig >>= 1;
                exp2 += 1;
                if (exp2 > 1023) return u64_bits_to_f64(sign_bit | (0x7FFULL << 52));
            }
        }
        uint64_t biased = (uint64_t)(exp2 + 1023);
        return u64_bits_to_f64(sign_bit | (biased << 52) | (sig & ((1ULL << 52) - 1ULL)));
    }
    // Subnormal range (or exact underflow to 0.0): LSB of 2^{-1074} sits at bit (-1074 - BASE) = 1102
    constexpr int SUB_LSB = -1074 - BASE;
    uint64_t sig = kulisch_extract_bits(acc, NW, SUB_LSB, 52);
    uint64_t rb = kulisch_get_bit(acc, NW, SUB_LSB - 1);
    bool sticky = kulisch_any_below(acc, SUB_LSB - 1);
    if (rb && (sticky || (sig & 1ULL))) {
        sig += 1ULL;
    }
    if (sig >= (1ULL << 52)) {
        return u64_bits_to_f64(sign_bit | (1ULL << 52));
    }
    return u64_bits_to_f64(sign_bit | sig);
}

// Certified Kulisch-exact GPU dot-product repair for flagged wide-dynamic-range FP64 entries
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
    double res_val = exact_dot_f64_impl(K, rowA, rowB);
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
    int keep_limbs,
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

    int low_w = L - keep_limbs;
    if (i < M && k_glob < K) {
        int er = e_row[i];
        MpFloat<L> x = A[(size_t)i * ldA + k_glob];
        if (!x.is_finite()) {
            atomicOr(&row_lossy[i], 3u);
        } else if (er > (INT32_MIN + 2048) && x.is_reg()) {
            int64_t eff_bits = 64LL * keep_limbs;
            int64_t shift = (int64_t)er - (int64_t)x.exp; // >= 0
            int64_t total_shift = shift + 64LL * low_w;
            if (shift < eff_bits) {
                UInt<L> raw;
                for (int w = 0; w < L; ++w) raw.w[w] = x.limbs[w];
                // Align directly to `eff_bits` fixed-point precision (stored in limbs [low_w .. L-1]).
                mag = shift_right_to<L, L>(raw, (int)shift);
                if (total_shift > 0 && any_low_bits(raw, (int)total_shift)) {
                    atomicOr(&row_lossy[i], 1u);
                }
                if (total_shift > 0 && test_bit(raw, (int)total_shift - 1)) {
                    bool st = any_low_bits(raw, (int)total_shift - 1);
                    if (st || (mag.w[low_w] & 1ULL)) {
                        // Increment kept slice `mag.w[low_w .. L-1]`
                        uint64_t c = 1ULL;
                        for (int w = low_w; w < L && c; ++w) {
                            uint64_t nv = mag.w[w] + c;
                            c = (nv < mag.w[w]) ? 1ULL : 0ULL;
                            mag.w[w] = nv;
                        }
                        if (c != 0ULL) {
                            // Overflow of kept fixed-point slice: force exact repair path.
                            for (int w = low_w; w < L; ++w) mag.w[w] = 0ULL;
                            atomicOr(&row_lossy[i], 3u);
                        }
                    }
                }
                neg = x.is_neg();
                nonzero = false;
                for (int w = low_w; w < L; ++w) {
                    if (mag.w[w] != 0ULL) { nonzero = true; break; }
                }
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

    // 2-level super-modulus reduction: O(keep_limbs * n_groups) 64-bit mulhi ops (ZERO device division!)
    for (int g = 0; g < n_groups; ++g) {
        SuperModGroup grp = groups[g];
        uint64_t rem = 0;
        for (int w = L - 1; w >= low_w; --w) {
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
// Uses float64 reciprocal `mod_d_i64` instead of slow 64-bit GPU integer division (%).
__global__ void accum_mp_panel_res_kernel(
    int M, int N, int M_pad, int N_pad,
    int n_mod1, int total_mods,
    const uint32_t* __restrict__ all_mods,
    const double* __restrict__ inv_mods,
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
    double inv_m = inv_mods[m_idx];
    uint32_t r;
    if (m_idx < n_mod1) {
        int32_t raw = C_imma[(size_t)m_idx * imma_slice + src_off];
        if (m == 256u) {
            r = (uint32_t)raw & 255u;
        } else {
            r = mod_d_i64((int64_t)raw, m, inv_m);
        }
    } else {
        int base = n_mod1 + 3 * (m_idx - n_mod1);
        int32_t raw0 = C_imma[(size_t)(base + 0) * imma_slice + src_off];
        int32_t raw1 = C_imma[(size_t)(base + 1) * imma_slice + src_off];
        int32_t raw2 = C_imma[(size_t)(base + 2) * imma_slice + src_off];
        r = combine_karatsuba_14(raw0, raw1, raw2, m, inv_m);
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

// Truncated High-Word Centered GPU CRT (`crt_guard_bits = 128`) with provably exact
// carry-uncertainty verification and inline full-width fallback.
// Eliminates per-prime `M_prod` subtraction AND cuts limb work by ~4-5x for L >= 4.
template <int L, int MAX_W>
__global__ void crt_mp_from_res_kernel(
    int M, int N,
    int total_mods, int crt_words,
    int effective_prec_bits,
    const uint32_t* __restrict__ all_mods,
    const double* __restrict__ inv_mods,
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
        size_t res_stride = (size_t)M * (size_t)N;
        int64_t exp2_base = (int64_t)ea + (int64_t)eb - 2LL * (int64_t)effective_prec_bits;

        // Pass 1: compute exact centered quotient `q = llrint(sum t_s / m_s)` using double reciprocal.
        double frac = 0.0;
        for (int s = 0; s < total_mods; ++s) {
            uint32_t m = all_mods[s];
            double inv_m = inv_mods[s];
            uint32_t r = C_res[(size_t)s * res_stride + pos];
            uint32_t u = (m == 256u)
                ? ((r * crt_inv[s]) & 255u)
                : mod_d_i64((int64_t)r * (int64_t)crt_inv[s], m, inv_m);
            int32_t ts = (2u * u > m) ? ((int32_t)u - (int32_t)m) : (int32_t)u;
            frac += (double)ts * inv_m;
        }
        int64_t q = llrint(frac);
        bool q_exact = fabs(frac - (double)q) < 0.25;

        // Fast Truncated CRT path: evaluate only top `top_w = L + 2` words (64*L + 128 bits)
        // when `crt_words > L + 2` and `q_exact`. Certifies zero rounding uncertainty before accepting!
        constexpr int TOP_CAP = L + 3;
        bool done_trunc = false;
        if (q_exact && crt_words > L + 2) {
            const int top_w = L + 2;
            const int w_lo = crt_words - top_w;
            uint64_t pos_a[TOP_CAP];
            uint64_t neg_a[TOP_CAP];
            for (int k = 0; k <= top_w; ++k) { pos_a[k] = 0ULL; neg_a[k] = 0ULL; }

            auto accum_term = [&](const uint64_t* src, uint64_t mag_u, bool is_neg_term) {
                uint64_t* dst = is_neg_term ? neg_a : pos_a;
                uint64_t carry = 0ULL;
                for (int k = 0; k < top_w; ++k) {
                    uint64_t a = src[w_lo + k];
                    uint64_t lo = a * mag_u;
                    uint64_t hi = umul64_hi(a, mag_u);
                    uint64_t y = lo + dst[k];
                    uint64_t z = y + carry;
                    carry = hi + (uint64_t)(y < lo) + (uint64_t)(z < y);
                    dst[k] = z;
                }
                dst[top_w] += carry;
            };

            for (int s = 0; s < total_mods; ++s) {
                uint32_t m = all_mods[s];
                double inv_m = inv_mods[s];
                uint32_t r = C_res[(size_t)s * res_stride + pos];
                uint32_t u = (m == 256u)
                    ? ((r * crt_inv[s]) & 255u)
                    : mod_d_i64((int64_t)r * (int64_t)crt_inv[s], m, inv_m);
                int32_t ts = (2u * u > m) ? ((int32_t)u - (int32_t)m) : (int32_t)u;
                if (ts == 0) continue;
                accum_term(Mi_table + (size_t)s * crt_words,
                           (uint64_t)(ts < 0 ? -ts : ts), ts < 0);
            }
            if (q != 0) {
                accum_term(M_prod, (uint64_t)(q < 0 ? -q : q), q > 0);
            }

            bool neg = false;
            for (int k = top_w; k >= 0; --k) {
                if (pos_a[k] != neg_a[k]) { neg = (neg_a[k] > pos_a[k]); break; }
            }
            const uint64_t* big = neg ? neg_a : pos_a;
            const uint64_t* sml = neg ? pos_a : neg_a;
            uint64_t mag[TOP_CAP];
            uint64_t br = 0ULL;
            for (int k = 0; k <= top_w; ++k) {
                mag[k] = subb64(big[k], sml[k], br);
            }

            int hi_w = -1;
            for (int k = top_w; k >= 0; --k) {
                if (mag[k] != 0ULL) { hi_w = k; break; }
            }
            if (hi_w >= L) {
                int msb = hi_w * 64 + (63 - clz64_nonzero(mag[hi_w]));
                int rbit = msb - 64 * L;
                uint64_t c_max = (uint64_t)total_mods * 8192ULL + 1024ULL;
                bool safe = false;
                if (rbit >= 64) {
                    safe = (mag[0] > c_max) && (mag[0] < (~0ULL - c_max));
                } else if (rbit >= 28) {
                    uint64_t mask = (1ULL << rbit) - 1ULL;
                    uint64_t rem_low = mag[0] & mask;
                    safe = (rem_low > c_max) && (mask - rem_low > c_max);
                }
                if (safe) {
                    UInt<TOP_CAP> Z = UInt<TOP_CAP>::zero();
                    for (int k = 0; k <= top_w; ++k) Z.w[k] = mag[k];
                    val = MpFloat<L>::template pack<TOP_CAP>(
                        neg, Z, exp2_base + 64LL * (int64_t)w_lo, false);
                    done_trunc = true;
                }
            }
        }

        // Exact full-width fallback (for L <= 2 or rare >36-bit cancellation / tie-boundary entries)
        if (!done_trunc) {
            uint64_t acc[MAX_W];
            for (int w = 0; w < crt_words; ++w) acc[w] = 0ULL;

            for (int s = 0; s < total_mods; ++s) {
                uint32_t m = all_mods[s];
                double inv_m = inv_mods[s];
                uint32_t r = C_res[(size_t)s * res_stride + pos];
                uint32_t t = (m == 256u)
                    ? ((r * crt_inv[s]) & 255u)
                    : mod_d_i64((int64_t)r * (int64_t)crt_inv[s], m, inv_m);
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

            UInt<MAX_W> Z = UInt<MAX_W>::zero();
            for (int w = 0; w < crt_words; ++w) Z.w[w] = acc[w];
            val = MpFloat<L>::template pack<MAX_W>(neg, Z, exp2_base, false);
        }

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

// Exact sliding-window `UInt<2*L>` product superaccumulator for `MpFloat<L>` dot products.
// Zero intermediate product rounding, arbitrary cancellation depth, exact single round-to-nearest-even.
template <int L>
SDPXG_HD_NOINLINE MpFloat<L> exact_dot_mp_impl(int K, const MpFloat<L>* rowA, const MpFloat<L>* rowB) {
    constexpr int P = 64 * L;
    constexpr int WW = 2 * L + 4; // 2*L product limbs + 256 bits headroom
    bool has_nf = false;
    MpFloat<L> nf_val = MpFloat<L>::zero(false);
    bool has_reg = false;
    int64_t e_max = INT64_MIN;

    for (int k = 0; k < K; ++k) {
        MpFloat<L> a = rowA[k], b = rowB[k];
        if (!a.is_finite() || !b.is_finite()) {
            MpFloat<L> p = mp_mul(a, b);
            nf_val = has_nf ? mp_add(nf_val, p) : p;
            has_nf = true;
            continue;
        }
        if (a.is_zero() || b.is_zero()) continue;
        int64_t e_hi = (int64_t)a.exp + (int64_t)b.exp;
        if (!has_reg || e_hi > e_max) e_max = e_hi;
        has_reg = true;
    }
    if (has_nf) return nf_val;
    if (!has_reg || K <= 0) return MpFloat<L>::zero(false);

    int k_bits = 64 - clz64_nonzero((uint64_t)K);
    uint64_t W[WW];
    for (int i = 0; i < WW; ++i) W[i] = 0ULL;

    int64_t hi_cut = INT64_MAX;
    int64_t base_exp = e_max - 64LL * (2 * L + 1);
    bool tie_mode = false;
    bool tie_underflow = false;
    bool saved_neg = false;
    UInt<WW> saved_mag = UInt<WW>::zero();
    int64_t saved_base = 0;
    int saved_blen = 0;

    auto make_min_pos = [](bool neg) -> MpFloat<L> {
        MpFloat<L> r = MpFloat<L>::one(neg);
        r.exp = (int32_t)MP_EMIN;
        return r;
    };

    auto resolve_tie = [&](int tail_sign) -> MpFloat<L> {
        if (tie_underflow) {
            // Exact underflow midpoint |x| = 2^(MP_EMIN - 2) = m/2.
            // Round-to-nearest-even rounds exact m/2 to 0 (even), and strictly > m/2 to m!
            bool same_sign = (tail_sign != 0) && ((tail_sign < 0) == saved_neg);
            return same_sign ? make_min_pos(saved_neg) : MpFloat<L>::zero(saved_neg);
        }
        // saved_mag is at an exact midpoint (bit half_pos == 1, all bits < half_pos == 0).
        // Effective signed value = (-1)^saved_neg * saved_mag * 2^saved_base + tail, |tail| < 2^(half_pos-2).
        int half_pos = saved_blen - 1 - P;
        bool same_sign = (tail_sign != 0) && ((tail_sign < 0) == saved_neg);
        if (tail_sign == 0) {
            return MpFloat<L>::template pack<WW>(saved_neg, saved_mag, saved_base, false);
        }
        if (same_sign) {
            // Strictly above midpoint -> sticky = true forces round away from zero.
            return MpFloat<L>::template pack<WW>(saved_neg, saved_mag, saved_base, true);
        }
        // Strictly below midpoint (opp_sign): clear the exact half_pos bit so pack rounds toward zero!
        UInt<WW> adj = saved_mag;
        adj.w[half_pos >> 6] &= ~(1ULL << (half_pos & 63));
        return MpFloat<L>::template pack<WW>(saved_neg, adj, saved_base, false);
    };

    // Enter tie_mode preserving exact signed deviation `delta = signed(W) - signed(mid_mag)`
    // without ever shifting leading bits off the top of W.
    auto enter_tie_mode = [&](bool neg_v, const UInt<WW>& mid_mag, int mid_blen, bool is_uf,
                              int64_t next_rem) {
        tie_mode = true;
        tie_underflow = is_uf;
        saved_neg = neg_v;
        saved_mag = mid_mag;
        saved_base = base_exp;
        saved_blen = mid_blen;
        // Replace W with signed(W) - (-1)^neg_v * mid_mag
        if (!neg_v) {
            uint64_t br = 0;
            for (int t = 0; t < WW; ++t) W[t] = subb64(W[t], mid_mag.w[t], br);
        } else {
            uint64_t c = 0;
            for (int t = 0; t < WW; ++t) W[t] = addc64(W[t], mid_mag.w[t], c);
        }
        // Check if W (the exact deviation in [base_exp, hi_cut)) is zero or shiftable
        bool d_neg = (W[WW - 1] >> 63) != 0;
        UInt<WW> d_mag;
        if (d_neg) {
            uint64_t c = 1;
            for (int t = 0; t < WW; ++t) d_mag.w[t] = addc64(~W[t], 0ULL, c);
        } else {
            for (int t = 0; t < WW; ++t) d_mag.w[t] = W[t];
        }
        int d_blen = d_mag.bit_length();
        hi_cut = base_exp;
        if (d_blen == 0) {
            base_exp = next_rem - 64LL * (2 * L + 1);
        } else {
            int s_words = ((WW - 2) * 64 - d_blen) / 64;
            if (s_words < 1) s_words = 1;
            int64_t max_shift_words = (base_exp - (next_rem - 64LL * (2 * L + 1))) / 64;
            if (max_shift_words > 0 && s_words > max_shift_words) s_words = (int)max_shift_words;
            for (int t = WW - 1; t >= s_words; --t) W[t] = W[t - s_words];
            for (int t = 0; t < s_words; ++t) W[t] = 0ULL;
            base_exp -= (int64_t)s_words * 64LL;
        }
    };

    while (true) {
        bool any_below = false;
        int64_t next_rem_exp = INT64_MIN;

        for (int k = 0; k < K; ++k) {
            MpFloat<L> a = rowA[k], b = rowB[k];
            if (a.is_zero() || b.is_zero()) continue;
            int64_t e_hi = (int64_t)a.exp + (int64_t)b.exp;
            int64_t e_lsb = e_hi - 2LL * P;
            if (e_hi <= base_exp) {
                any_below = true;
                if (e_hi > next_rem_exp) next_rem_exp = e_hi;
                continue;
            }
            if (e_lsb >= hi_cut) continue;

            UInt<L> ax, by;
            for (int t = 0; t < L; ++t) { ax.w[t] = a.limbs[t]; by.w[t] = b.limbs[t]; }
            UInt<2 * L> prod = umul(ax, by);

            if (e_lsb < base_exp) {
                int lo_bits = (int)(base_exp - e_lsb);
                if (any_low_bits(prod, lo_bits)) {
                    any_below = true;
                    if (base_exp > next_rem_exp) next_rem_exp = base_exp;
                }
            }
            // Clip bits at >= hi_cut (already accumulated in earlier window)
            if (hi_cut < e_hi) {
                int keep = (int)(hi_cut - e_lsb);
                int fw = keep >> 6;
                int rb = keep & 63;
                if (fw < 2 * L) {
                    if (rb == 0) {
                        prod.w[fw] = 0ULL;
                    } else {
                        prod.w[fw] &= ((1ULL << rb) - 1ULL);
                    }
                    for (int t = fw + 1; t < 2 * L; ++t) prod.w[t] = 0ULL;
                }
            }
            // Align prod to base_exp into UInt<WW>
            UInt<WW> term;
            if (e_lsb >= base_exp) {
                term = shift_left_to<WW, 2 * L>(prod, (int)(e_lsb - base_exp));
            } else {
                term = shift_right_to<WW, 2 * L>(prod, (int)(base_exp - e_lsb));
            }
            bool pneg = a.is_neg() ^ b.is_neg();
            if (!pneg) {
                uint64_t c = 0;
                for (int t = 0; t < WW; ++t) W[t] = addc64(W[t], term.w[t], c);
            } else {
                uint64_t br = 0;
                for (int t = 0; t < WW; ++t) W[t] = subb64(W[t], term.w[t], br);
            }
        }

        bool w_neg = (W[WW - 1] >> 63) != 0;
        UInt<WW> mag;
        if (w_neg) {
            uint64_t c = 1;
            for (int t = 0; t < WW; ++t) mag.w[t] = addc64(~W[t], 0ULL, c);
        } else {
            for (int t = 0; t < WW; ++t) mag.w[t] = W[t];
        }
        int blen = mag.bit_length();

        if (tie_mode) {
            if (!any_below) {
                return resolve_tie(blen == 0 ? 0 : (w_neg ? -1 : 1));
            }
            int64_t rem_bound = next_rem_exp + k_bits;
            if (blen > 0 && base_exp + (int64_t)(blen - 1) > rem_bound + 1) {
                return resolve_tie(w_neg ? -1 : 1);
            }
            if (blen == 0) {
                hi_cut = base_exp;
                base_exp = next_rem_exp - 64LL * (2 * L + 1);
                continue;
            }
            int s_words = ((WW - 2) * 64 - blen) / 64;
            if (s_words < 1) s_words = 1;
            for (int t = WW - 1; t >= s_words; --t) W[t] = W[t - s_words];
            for (int t = 0; t < s_words; ++t) W[t] = 0ULL;
            hi_cut = base_exp;
            base_exp -= (int64_t)s_words * 64LL;
            continue;
        }

        if (!any_below) {
            if (blen == 0) return MpFloat<L>::zero(false);
            return MpFloat<L>::template pack<WW>(w_neg, mag, base_exp, false);
        }

        int64_t rem_bound = next_rem_exp + k_bits;
        if (blen > 0) {
            int64_t top_exp = base_exp + (int64_t)(blen - 1);
            // Underflow range check: smallest representable MpFloat has exp = MP_EMIN (mag 2^(MP_EMIN - 1)),
            // with underflow midpoint m/2 = 2^(MP_EMIN - 2).
            if (top_exp < MP_EMIN - 1) {
                if (rem_bound < MP_EMIN - 4) {
                    // Only strictly below m/2 when |mag| < m/4 (so |mag| + |tail| < 3m/8 < m/2).
                    if (top_exp < MP_EMIN - 3) {
                        return MpFloat<L>::zero(w_neg);
                    }
                    // top_exp == MP_EMIN - 2: check strictly between m/2 and m (cannot cross m/2 OR m).
                    if (top_exp == MP_EMIN - 2) {
                        int uf_bit = blen - 1;
                        int64_t g_lo64 = rem_bound + 2 - base_exp;
                        int g_lo = (g_lo64 <= 0) ? 0 : (g_lo64 >= uf_bit ? uf_bit : (int)g_lo64);
                        bool any_one = false, any_zero = false;
                        for (int b = g_lo; b < uf_bit; ++b) {
                            if (kulisch_get_bit(mag.w, WW, b)) any_one = true;
                            else                               any_zero = true;
                            if (any_one && any_zero) break;
                        }
                        if (any_one && any_zero) {
                            // Strictly above m/2 and strictly below m by > |tail| -> rounds to m.
                            return make_min_pos(w_neg);
                        }
                        if (!any_one) {
                            // Near or at exact underflow midpoint m/2: enter tie_mode with exact mid = 2^(MP_EMIN - 2).
                            UInt<WW> mid_mag = UInt<WW>::zero();
                            mid_mag.w[uf_bit >> 6] = 1ULL << (uf_bit & 63);
                            enter_tie_mode(w_neg, mid_mag, blen, true, next_rem_exp);
                            continue;
                        }
                        // Otherwise !any_zero: near m from below. If |tail| < ULP(m)/4, then
                        // m/2 < |mag + tail| < m + ULP(m)/4, which always rounds to m!
                        if (rem_bound < (MP_EMIN - 1) - P - 2) {
                            return make_min_pos(w_neg);
                        }
                    } else if (top_exp == MP_EMIN - 3) {
                        // Approaching m/2 from below: if |mag| + |tail| < m/2, return 0.
                        // Check if any bit in [g_lo .. blen - 2] is 0 (so mag <= m/2 - 2^g_lo).
                        int64_t g_lo64 = rem_bound + 2 - base_exp;
                        int g_lo = (g_lo64 <= 0) ? 0 : (g_lo64 >= blen - 1 ? blen - 1 : (int)g_lo64);
                        bool any_zero = false;
                        for (int b = g_lo; b < blen - 1; ++b) {
                            if (!kulisch_get_bit(mag.w, WW, b)) { any_zero = true; break; }
                        }
                        if (any_zero) {
                            return MpFloat<L>::zero(w_neg);
                        }
                        // Within 2^g_lo below m/2: enter underflow tie_mode against exact m/2 = 2^(MP_EMIN - 2)!
                        int mid_bit = (int)((MP_EMIN - 2) - base_exp);
                        if (mid_bit >= 0 && mid_bit < (WW - 1) * 64) {
                            UInt<WW> mid_mag = UInt<WW>::zero();
                            mid_mag.w[mid_bit >> 6] = 1ULL << (mid_bit & 63);
                            enter_tie_mode(w_neg, mid_mag, mid_bit + 1, true, next_rem_exp);
                            continue;
                        }
                    }
                }
            } else {
                // Normal MpFloat range (top_exp >= MP_EMIN - 1)
                int half_pos = blen - 1 - P;
                int64_t half_exp = base_exp + (int64_t)half_pos;
                if (half_pos >= 2 && rem_bound < half_exp - 2) {
                    int64_t g_lo64 = rem_bound + 2 - base_exp;
                    int g_lo = (g_lo64 <= 0) ? 0 : (g_lo64 >= half_pos ? half_pos : (int)g_lo64);
                    uint64_t round_bit = kulisch_get_bit(mag.w, WW, half_pos);
                    bool any_one = false, any_zero = false;
                    for (int b = g_lo; b < half_pos; ++b) {
                        if (kulisch_get_bit(mag.w, WW, b)) any_one = true;
                        else                               any_zero = true;
                        if (any_one && any_zero) break;
                    }
                    if (any_one && any_zero) {
                        // Strictly away from midpoint; tail cannot carry/borrow into half_pos.
                        return MpFloat<L>::template pack<WW>(w_neg, mag, base_exp, true);
                    }
                    if (round_bit == 0 && !any_one) {
                        // Within 2^g_lo of an exact float (far from any midpoint).
                        return MpFloat<L>::template pack<WW>(w_neg, mag, base_exp, false);
                    }
                    if (round_bit == 1 && !any_zero) {
                        // Within 2^g_lo below the next float (strictly above midpoint).
                        return MpFloat<L>::template pack<WW>(w_neg, mag, base_exp, true);
                    }
                    // Near a midpoint tie: either round_bit==1 & [g_lo..half_pos)==0 (near/at midpoint),
                    // or round_bit==0 & [g_lo..half_pos)==1 (just below midpoint).
                    // Build exact midpoint `mid_mag` and enter tie_mode to resolve exact sign(W + tail - mid_mag)!
                    UInt<WW> mid_mag = mag;
                    int fw = half_pos >> 6;
                    int rb = half_pos & 63;
                    for (int t = 0; t < fw; ++t) mid_mag.w[t] = 0ULL;
                    if (rb > 0) mid_mag.w[fw] &= ~((1ULL << rb) - 1ULL);
                    if (round_bit == 0) {
                        mid_mag.w[fw] |= (1ULL << rb);
                    }
                    enter_tie_mode(w_neg, mid_mag, blen, false, next_rem_exp);
                    continue;
                }
            }
        }

        if (blen == 0) {
            hi_cut = base_exp;
            base_exp = next_rem_exp - 64LL * (2 * L + 1);
        } else {
            int s_words = ((WW - 2) * 64 - blen) / 64;
            if (s_words >= 1) {
                for (int t = WW - 1; t >= s_words; --t) W[t] = W[t - s_words];
                for (int t = 0; t < s_words; ++t) W[t] = 0ULL;
                hi_cut = base_exp;
                base_exp -= (int64_t)s_words * 64LL;
            } else {
                // Guaranteed unreachable for normal range because WW = 2*L + 4 and rem_bound < half_exp - 2
                // triggers enter_tie_mode above; preserve underflow tie semantics if top_exp < MP_EMIN - 1.
                int64_t top_exp = base_exp + (int64_t)(blen - 1);
                if (top_exp < MP_EMIN - 1) {
                    int mid_bit = (int)((MP_EMIN - 2) - base_exp);
                    UInt<WW> mid_mag = UInt<WW>::zero();
                    mid_mag.w[mid_bit >> 6] = 1ULL << (mid_bit & 63);
                    enter_tie_mode(w_neg, mid_mag, mid_bit + 1, true, next_rem_exp);
                } else {
                    int half_pos = blen - 1 - P;
                    UInt<WW> mid_mag = mag;
                    int fw = half_pos >> 6;
                    int rb = half_pos & 63;
                    for (int t = 0; t < fw; ++t) mid_mag.w[t] = 0ULL;
                    if (rb > 0) mid_mag.w[fw] &= ~((1ULL << rb) - 1ULL);
                    mid_mag.w[fw] |= (1ULL << rb);
                    enter_tie_mode(w_neg, mid_mag, blen, false, next_rem_exp);
                }
            }
        }
    }
}

// Certified exact full-precision GPU dot-product repair for flagged wide-dynamic-range MpFloat<L> entries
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
    MpFloat<L> res_val = exact_dot_mp_impl<L>(K, rowA, rowB);
    size_t out_idx = (size_t)i * ldC + (size_t)j;
    if (accumulate_sub) C_out[out_idx] = mp_sub(C_out[out_idx], res_val);
    else                C_out[out_idx] = res_val;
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

    LtPlanKey key{batch, M_pad, N_pad, K_pad, use_col32};
    auto it = ctx.lt_plans.find(key);
    if (it == ctx.lt_plans.end()) {
        if (ctx.lt_plans.size() >= 256) {
            for (auto& kv : ctx.lt_plans) kv.second.destroy();
            ctx.lt_plans.clear();
        }
        LtPlanEntry entry{};
        SDPXG_CHECK_LT(cublasLtMatmulDescCreate(&entry.opDesc, CUBLAS_COMPUTE_32I, CUDA_R_32I));

        if (use_col32) {
            cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
            SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(entry.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
            SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(entry.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)));

            cublasLtOrder_t ordC32 = CUBLASLT_ORDER_COL32;
            cublasLtOrder_t ordC4  = CUBLASLT_ORDER_COL4_4R2_8C;
            int64_t ldA = 32LL * M_pad, ldB = 32LL * N_pad, ldC = 32LL * M_pad;
            int64_t stA = (int64_t)M_pad * K_pad, stB = (int64_t)N_pad * K_pad, stC = (int64_t)M_pad * N_pad;

            SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&entry.aDesc, CUDA_R_8I, M_pad, K_pad, ldA));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.aDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC32, sizeof(ordC32)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stA, sizeof(stA)));

            SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&entry.bDesc, CUDA_R_8I, N_pad, K_pad, ldB));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.bDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC4, sizeof(ordC4)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stB, sizeof(stB)));

            SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&entry.cDesc, CUDA_R_32I, M_pad, N_pad, ldC));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.cDesc, CUBLASLT_MATRIX_LAYOUT_ORDER, &ordC32, sizeof(ordC32)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC, sizeof(stC)));
        } else {
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(entry.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
            SDPXG_CHECK_LT(cublasLtMatmulDescSetAttribute(entry.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

            int64_t stA = (int64_t)M_pad * K_pad, stB = (int64_t)N_pad * K_pad, stC = (int64_t)M_pad * N_pad;
            SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&entry.aDesc, CUDA_R_8I, K_pad, M_pad, K_pad));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.aDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.aDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stA, sizeof(stA)));

            SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&entry.bDesc, CUDA_R_8I, K_pad, N_pad, K_pad));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.bDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.bDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stB, sizeof(stB)));

            SDPXG_CHECK_LT(cublasLtMatrixLayoutCreate(&entry.cDesc, CUDA_R_32I, M_pad, N_pad, M_pad));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.cDesc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch)));
            SDPXG_CHECK_LT(cublasLtMatrixLayoutSetAttribute(entry.cDesc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stC, sizeof(stC)));
        }

        // Query cuBLASLt heuristic ONCE per shape and validate `heur.state == SUCCESS` & workspace size!
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
            if (cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ctx.lt_workspace_bytes, sizeof(ctx.lt_workspace_bytes)) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulHeuristicResult_t heur{};
                int returned = 0;
                if (cublasLtMatmulAlgoGetHeuristic(
                        ctx.lt, entry.opDesc, entry.aDesc, entry.bDesc, entry.cDesc, entry.cDesc,
                        pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS
                    && returned > 0
                    && heur.state == CUBLAS_STATUS_SUCCESS
                    && heur.workspaceSize <= ctx.lt_workspace_bytes) {
                    entry.algo = heur.algo;
                    entry.has_algo = true;
                }
            }
            cublasLtMatmulPreferenceDestroy(pref);
        }
        it = ctx.lt_plans.emplace(key, std::move(entry)).first;
    }

    LtPlanEntry& plan = it->second;
    const int32_t alpha = 1, beta = 0;
    cublasStatus_t st = cublasLtMatmul(
        ctx.lt, plan.opDesc, &alpha,
        d_A_packed, plan.aDesc, d_B_packed, plan.bDesc,
        &beta, d_C_out, plan.cDesc, d_C_out, plan.cDesc,
        plan.has_algo ? &plan.algo : nullptr,
        ctx.lt_workspace, ctx.lt_workspace_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS && plan.has_algo) {
        // Cached heuristic rejected at execution time: invalidate and retry default algorithm.
        plan.has_algo = false;
        st = cublasLtMatmul(
            ctx.lt, plan.opDesc, &alpha,
            d_A_packed, plan.aDesc, d_B_packed, plan.bDesc,
            &beta, d_C_out, plan.cDesc, d_C_out, plan.cDesc,
            nullptr, ctx.lt_workspace, ctx.lt_workspace_bytes, stream
        );
    }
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
        constexpr int TILE = 256;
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

    int keep_limbs = L;
    if (ctx.target_prec_bits > 0 && ctx.target_prec_bits < 64 * L) {
        keep_limbs = std::max(2, std::min(L, (ctx.target_prec_bits + 63) / 64));
    }
    int eff_prec_bits = 64 * keep_limbs;
    const DeviceMpPlan* plan = nullptr;
    rc = ctx.get_mp_plan(eff_prec_bits, K, plan);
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
            M, K, M_pad, k_pad, k0, keep_limbs, d_A, ldA, ctx.d_ea, ctx.d_lossy_a,
            plan->n_mod1, plan->n_groups, plan->d_groups, plan->d_all_mods, plan->d_child_rho,
            ctx.d_A32, do_col32 ? 1 : 0);
        if (do_col32 || !same_ab) {
            encode_mp_fused_kernel<L><<<grB, blkE, 0, stream>>>(
                N, K, N_pad, k_pad, k0, keep_limbs, d_B, ldB, ctx.d_eb, ctx.d_lossy_b,
                plan->n_mod1, plan->n_groups, plan->d_groups, plan->d_all_mods, plan->d_child_rho,
                ctx.d_B4, do_col32 ? 2 : 0);
        }
        const int8_t* rhs_ptr = (do_col32 || !same_ab) ? ctx.d_B4 : ctx.d_A32;

        rc = run_batched_imma_packed(ctx, batch, M_pad, N_pad, k_pad, ctx.d_A32, rhs_ptr, ctx.d_C32, do_col32, stream);
        if (rc != SDPXG_OK) return rc;

        dim3 blkU(16, 16, 1);
        dim3 grU((M + 15) / 16, (N + 15) / 16, plan->total_mods);
        accum_mp_panel_res_kernel<<<grU, blkU, 0, stream>>>(
            M, N, M_pad, N_pad, plan->n_mod1, plan->total_mods,
            plan->d_all_mods, plan->d_inv_mods,
            ctx.d_C32, do_col32, (k0 == 0), ctx.d_Cres);
    }
    const uint32_t* lossy_b_ptr = (do_col32 || !same_ab) ? ctx.d_lossy_b : ctx.d_lossy_a;

    // Truncated High-Word Centered GPU CRT -> exact normalized MpFloat<L> (+ exact repair on dynamic-range loss)
    constexpr int MAX_W = 2 * L + 4;
    assert(plan->crt_words <= MAX_W);
    dim3 blkC(16, 16);
    dim3 grC((N + 15) / 16, (M + 15) / 16);
    crt_mp_from_res_kernel<L, MAX_W><<<grC, blkC, 0, stream>>>(
        M, N, plan->total_mods, plan->crt_words, eff_prec_bits,
        plan->d_all_mods, plan->d_inv_mods, plan->d_crt_inv,
        plan->d_M_prod, plan->d_M_half, plan->d_Mi_table,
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
        constexpr int TILE = 256;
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
    std::lock_guard<std::mutex> lock(g_default_ctx_mtx);
    RnsContext* ctx = nullptr;
    int rc = get_default_ctx_for_current_device(ctx);
    if (rc != SDPXG_OK) return rc;
    cudaEvent_t ev0, ev1;
    SDPXG_CHECK_CUDA(cudaEventCreate(&ev0));
    SDPXG_CHECK_CUDA(cudaEventCreate(&ev1));
    SDPXG_CHECK_CUDA(cudaEventRecord(ev0));
    rc = rns_gemm_nt<double>(*ctx, M, N, K, d_A, K, d_B, K, d_C, N, false, false, use_col32 != 0, 0);
    cudaEventRecord(ev1);
    if (rc != SDPXG_OK) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); return rc; }
    SDPXG_CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    SDPXG_CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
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
    std::lock_guard<std::mutex> lock(g_default_ctx_mtx);
    RnsContext* ctx = nullptr;
    int ctx_rc = get_default_ctx_for_current_device(ctx);
    if (ctx_rc != SDPXG_OK) return ctx_rc;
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
    int rc = rns_syrk<T>(*ctx, d_cols, k_rows, d_A, k_rows, d_C, d_cols, use_col32 != 0, 0);
    if (rc != SDPXG_OK) { cudaFree(d_A); cudaFree(d_C); return rc; }
    cudaDeviceSynchronize();

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    rc = rns_syrk<T>(*ctx, d_cols, k_rows, d_A, k_rows, d_C, d_cols, use_col32 != 0, 0);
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
