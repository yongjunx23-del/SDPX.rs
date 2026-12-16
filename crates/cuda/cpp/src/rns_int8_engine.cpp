#include "../include/sdpx_cuda_api.h"
#include "cuda_dyn.hpp"
#include "rns_kernels.cuh"
#include "rns_tables.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

using namespace sdpx_cuda;

namespace {

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

inline int32_t align16(int32_t v) {
    return (v + 15) & ~15;
}

inline int32_t align32(int32_t v) {
    return (v + 31) & ~31;
}

inline uint64_t fnv1a_64(const char* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct ScratchBuffer {
    CUdeviceptr ptr = 0;
    size_t cap = 0;
};

struct ScratchArena {
    CUdeviceptr base = 0;
    size_t capacity = 0;
    size_t offset = 0;

    bool ensure(CudaApi& api, size_t needed, std::string& err) {
        if (needed <= capacity) return true;
        if (base) {
            api.cuMemFree(base);
            base = 0;
            capacity = 0;
        }
        size_t alloc_sz = align_up(needed, 1ULL << 20);
        CUresult r = api.cuMemAlloc(&base, alloc_sz);
        if (r != CUDA_SUCCESS) {
            err = "cuMemAlloc failed for ScratchArena (" + std::to_string(alloc_sz >> 20) + " MiB)";
            return false;
        }
        capacity = alloc_sz;
        offset = 0;
        return true;
    }

    void reset() { offset = 0; }

    CUdeviceptr alloc(size_t bytes) {
        size_t off = align_up(offset, 256);
        offset = off + bytes;
        return base + off;
    }

    void release(CudaApi& api) {
        if (base) {
            api.cuMemFree(base);
            base = 0;
            capacity = 0;
            offset = 0;
        }
    }
};

struct GpuPlanTables {
    RnsPlanHost host;
    CUdeviceptr d_mods = 0;
    CUdeviceptr d_barrett = 0;
    CUdeviceptr d_pow32_mod = 0;
    CUdeviceptr d_pow2_tab = 0;
    int32_t pow2_stride = 0;

    // 2-Level 64-bit Super-Modulus CRT device tables
    CUdeviceptr d_grp_start = 0;
    CUdeviceptr d_grp_P = 0;
    CUdeviceptr d_grp_P_inv = 0;
    CUdeviceptr d_grp_qmul = 0;
    CUdeviceptr d_grp_shift = 0;
    CUdeviceptr d_sub_inv = 0;
    CUdeviceptr d_sub_cq = 0;
    CUdeviceptr d_super_cq64 = 0;
    CUdeviceptr d_m_limbs64 = 0;

    void free_dev(CudaApi& api) {
        auto fr = [&](CUdeviceptr& p) { if (p) { api.cuMemFree(p); p = 0; } };
        fr(d_mods); fr(d_barrett); fr(d_pow32_mod); fr(d_pow2_tab);
        fr(d_grp_start); fr(d_grp_P); fr(d_grp_P_inv); fr(d_grp_qmul);
        fr(d_grp_shift); fr(d_sub_inv); fr(d_sub_cq); fr(d_super_cq64); fr(d_m_limbs64);
    }
};

// SDPviBe-inspired 100% Tensor-Core RNS14 Plan (cached per fixed-point word count L)
struct Rns14Plan {
    int32_t L = 0;
    int32_t NBITS = 0;
    int32_t NB = 0;
    int32_t NB_pad = 0;
    int32_t n_mod = 0;
    int32_t E_bytes = 0;

    CUdeviceptr d_mods = 0;     // int32[n_mod]
    CUdeviceptr d_barrett = 0;  // uint32[n_mod]
    CUdeviceptr d_T_both = 0;   // int8[NB_pad * 2 * n_mod] (col-major: [NB_pad x 2*n_mod])
    CUdeviceptr d_C1 = 0;       // int32[n_mod]
    CUdeviceptr d_C2 = 0;       // int32[n_mod]
    CUdeviceptr d_inv = 0;      // int32[n_mod]
    CUdeviceptr d_minv_d = 0;   // double[n_mod]
    CUdeviceptr d_Ct = 0;       // int8[E_bytes * n_mod] (col-major: [E_bytes x n_mod])
    CUdeviceptr d_Md = 0;       // uint8[E_bytes]

    void free_dev(CudaApi& api) {
        auto fr = [&](CUdeviceptr& p) { if (p) { api.cuMemFree(p); p = 0; } };
        fr(d_mods); fr(d_barrett); fr(d_T_both); fr(d_C1); fr(d_C2);
        fr(d_inv); fr(d_minv_d); fr(d_Ct); fr(d_Md);
    }
};

static bool is_prime_i32(int32_t n) {
    if (n < 2) return false;
    if ((n & 1) == 0) return n == 2;
    for (int32_t d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

static int32_t mod_inv_i32(int32_t a, int32_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = m, newr = ((a % m) + m) % m;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (t < 0) t += m;
    return static_cast<int32_t>(t);
}

static void big_mul_u32(std::vector<uint32_t>& a, uint32_t b) {
    uint64_t carry = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t v = static_cast<uint64_t>(a[i]) * b + carry;
        a[i] = static_cast<uint32_t>(v & 0xFFFFFFFFULL);
        carry = v >> 32;
    }
    if (carry) a.push_back(static_cast<uint32_t>(carry));
}

static uint32_t big_divmod_u32(const std::vector<uint32_t>& a, uint32_t d, std::vector<uint32_t>& q) {
    q.assign(a.size(), 0);
    uint64_t rem = 0;
    for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i) {
        uint64_t cur = (rem << 32) | a[i];
        q[i] = static_cast<uint32_t>(cur / d);
        rem = cur % d;
    }
    while (q.size() > 1 && q.back() == 0) q.pop_back();
    return static_cast<uint32_t>(rem);
}

static uint8_t big_get_byte(const std::vector<uint32_t>& a, int32_t j) {
    size_t w = static_cast<size_t>(j >> 2);
    if (w >= a.size()) return 0;
    return static_cast<uint8_t>((a[w] >> ((j & 3) * 8)) & 0xFFu);
}

static int32_t big_bit_length(const std::vector<uint32_t>& a) {
    for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i) {
        if (a[i] != 0) {
            int32_t b = 0;
            uint32_t v = a[i];
            while (v) { v >>= 1; ++b; }
            return i * 32 + b;
        }
    }
    return 0;
}

} // namespace

struct SdpxCudaResidueCache {
    CUdeviceptr d_planes = 0;
    CUdeviceptr d_lo = 0;
    size_t planes_bytes = 0;
    int32_t n_limbs = 0;
    int32_t outer = 0;
    int32_t k = 0;
    int32_t outer_pad = 0;
    int32_t k_pad = 0;
    int32_t cached_n1 = 0;
    int32_t cached_n2 = 0;
    int32_t max_spread = 0;
    int32_t k_contig = -1;
    uint64_t content_hash = 0;
    SdpxCudaCtx* owner = nullptr;
};

struct SdpxCudaDenseLdl {
    int32_t n = 0;
    int32_t panel_b = 128;
    CUdeviceptr d_L = 0;
    CUdeviceptr d_d = 0;
    CUdeviceptr d_dinv = 0;
    CUdeviceptr d_orig_diag = 0;
    CUdeviceptr d_W = 0;
    CUdeviceptr d_signs = 0;
    CUdeviceptr d_reg_cnt = 0;
    CUdeviceptr d_fail = 0;
    CUdeviceptr d_rhs = 0;
    size_t rhs_cap = 0;
    SdpxCudaCtx* owner = nullptr;
};

struct SdpxCudaDenseBlock {
    int32_t n = 0;
    int32_t m = 0;
    SdpxCudaDenseLdl* ldl_h = nullptr;
    SdpxCudaDenseLdl* ldl_s = nullptr;
    CUdeviceptr d_Y = 0;
    CUdeviceptr d_B_orig = 0;
    CUdeviceptr d_C_orig = 0;
    CUdeviceptr d_c_diag = 0;
    CUdeviceptr d_u = 0;
    CUdeviceptr d_v = 0;
    CUdeviceptr d_diag = 0;
    CUdeviceptr d_shift = 0;
    CUdeviceptr d_res_x = 0;
    CUdeviceptr d_res_y = 0;
    int32_t has_nonzero_c = 0;
    int32_t rhs_cap = 0;
    int32_t valid = 0;
    int32_t diag_set = 0;
    CUgraphExec solve_graph[2] = { nullptr, nullptr };
    SdpxCudaCtx* owner = nullptr;
};

struct SdpxCudaPsdSchur {
    int32_t n = 0;
    int32_t svec_n = 0;
    int32_t n_cols = 0;
    int32_t width = 0;
    int32_t batch_w = 0;
    int32_t use_gemm = 0;
    CUdeviceptr d_ap_ptr = 0;
    CUdeviceptr d_ap_q = 0;
    CUdeviceptr d_ap_p = 0;
    CUdeviceptr d_ap_val = 0;
    CUdeviceptr d_col_ptr = 0;
    CUdeviceptr d_col_pos = 0;
    CUdeviceptr d_col_val = 0;
    CUdeviceptr d_col_map = 0;
    CUdeviceptr d_global_col = 0;
    CUdeviceptr d_ginv = 0;
    SdpxCudaCtx* owner = nullptr;
};

struct SdpxCudaSocPanel {
    int32_t n_limbs = 0;
    int32_t acc_limbs = 0;
    int32_t k = 0;
    int32_t d = 0;
    int32_t n_blocks = 0;
    int32_t total_mat_elems = 0;
    CUdeviceptr d_row_off = 0;
    CUdeviceptr d_blk_dim = 0;
    CUdeviceptr d_mat_off = 0;
    CUdeviceptr d_M = 0;
    CUdeviceptr d_A = 0;
    CUdeviceptr d_B = 0;
    CUdeviceptr d_B_grp = 0;
    CUdeviceptr d_row_lo = 0;
    CUdeviceptr d_row_hi = 0;
    CUdeviceptr d_row_ids = 0;
    CUdeviceptr d_bad = 0;
    CUdeviceptr d_G_tmp = 0;
    CUdeviceptr d_G_acc = 0;
    CUdeviceptr d_G_out = 0;
    ScratchBuffer d_gx, d_gy, d_gpart;
    std::vector<int32_t> h_lo;
    std::vector<int32_t> h_hi;
    std::vector<int32_t> h_ids;
    SdpxCudaCtx* owner = nullptr;
};

struct SdpxCudaMpfrMat {
    int32_t n_limbs = 0;
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t pool_slot = -1;
    CUdeviceptr d_data = 0;
    ScratchBuffer tmp1, tmp2, tmp3, tmp4;
    SdpxCudaCtx* owner = nullptr;
};

struct MpfrMatPoolSlot {
    bool in_use = false;
    ScratchBuffer data, tmp1, tmp2, tmp3, tmp4;
};

struct SdpxCudaCtx {
    CudaApi api;
    CUdevice dev = 0;
    CUcontext cu_ctx = nullptr;
    CUstream stream_compute = nullptr;
    CUstream stream_xfer = nullptr;
    cublasHandle_t cublas = nullptr;
    CUmodule mod = nullptr;

    CUfunction fn_f64_init_exp = nullptr;
    CUfunction fn_f64_scan_colmajor = nullptr;
    CUfunction fn_f64_compute_k_shift = nullptr;
    CUfunction fn_f64_scan_equil_colmajor = nullptr;
    CUfunction fn_f64_encode_18 = nullptr;
    CUfunction fn_f64_crt_18 = nullptr;
    CUfunction fn_mpfr_scan_outer = nullptr;
    CUfunction fn_mpfr_scan_k_bounds = nullptr;
    CUfunction fn_mpfr_compute_k_shift = nullptr;
    CUfunction fn_mpfr_encode = nullptr;
    CUfunction fn_mpfr_encode_w1d = nullptr;
    CUfunction fn_mpfr_scale_by_w = nullptr;
    CUfunction fn_mpfr_reduce_u16 = nullptr;
    CUfunction fn_mpfr_super_crt = nullptr;
    CUfunction fn_ldl_diag_block = nullptr;
    CUfunction fn_ldl_panel_trsm = nullptr;
    CUfunction fn_ldl_intra_panel = nullptr;
    CUfunction fn_ldl_solve_batched = nullptr;
    CUfunction fn_trsm_lower_unit_block = nullptr;
    CUfunction fn_trsm_intra_update = nullptr;
    CUfunction fn_scale_rows_vec = nullptr;
    CUfunction fn_mirror_u2l = nullptr;
    CUfunction fn_ldl_to_uchol = nullptr;
    CUfunction fn_trsv_l_diag = nullptr;
    CUfunction fn_trsv_l_upd = nullptr;
    CUfunction fn_trsv_lt_diag = nullptr;
    CUfunction fn_trsv_lt_upd = nullptr;
    CUfunction fn_gemv_n = nullptr;
    CUfunction fn_gemv_t = nullptr;
    CUfunction fn_symv_upper_col = nullptr;
    CUfunction fn_symv_upper_row = nullptr;
    CUfunction fn_scatter_csc_upper = nullptr;
    CUfunction fn_unpack_packed_upper = nullptr;
    CUfunction fn_mirror_u2l_shifted = nullptr;
    CUfunction fn_extract_diag = nullptr;
    CUfunction fn_psd_ga_batch = nullptr;
    CUfunction fn_psd_t_ginv_tiled = nullptr;
    CUfunction fn_psd_pack_svec = nullptr;
    CUfunction fn_psd_dot_packed = nullptr;
    CUfunction fn_psd_dot_add_upper = nullptr;
    CUfunction fn_batched_svd_f64 = nullptr;
    CUfunction fn_mpfr_soc_scale_rows = nullptr;
    CUfunction fn_mpfr_gather_rows = nullptr;
    CUfunction fn_mpfr_accum_packed_add = nullptr;
    CUfunction fn_mpfr_round_limbs = nullptr;
    CUfunction fn_mpfr_mat_sub_neg = nullptr;
    CUfunction fn_mpfr_mat_set_identity = nullptr;
    CUfunction fn_rns14_scan_k_max = nullptr;
    CUfunction fn_rns14_compute_k_shift = nullptr;
    CUfunction fn_rns14_scan_max_exp = nullptr;
    CUfunction fn_rns14_align_chunk = nullptr;
    CUfunction fn_rns14_align_s12 = nullptr;
    CUfunction fn_rns14_finalize = nullptr;
    CUfunction fn_rns14_accum_i16 = nullptr;
    CUfunction fn_rns14_crt_pre = nullptr;
    CUfunction fn_rns14_crt_carry = nullptr;
    CUfunction fn_rns14_crt_s32 = nullptr;
    // Compile-time specialized MpVal<N> kernels indexed by {2->0, 4->1, 8->2, 16->3}
    CUfunction fn_mpfr_soc_scale_n[4] = {};
    CUfunction fn_mpfr_soc_gemv_n[4] = {};
    CUfunction fn_mpfr_soc_gemv_t_part[4] = {};
    CUfunction fn_mpfr_soc_gemv_t_reduce[4] = {};
    CUfunction fn_mpfr_gemm_small[4] = {};
    CUfunction fn_mpfr_chol_tile_32[4] = {};
    CUfunction fn_mpfr_trinv_tile_32[4] = {};
    CUfunction fn_mpfr_trsv_right_tile[4] = {};
    CUfunction fn_mpfr_trsv_left_tile[4] = {};
    CUfunction fn_mpfr_chol_to_ldl_diag = nullptr;
    CUfunction fn_mpfr_chol_to_ldl_scale = nullptr;
    CUfunction fn_mpfr_tri_fixup = nullptr;

    static int mpfr_limb_slot(int32_t nl) {
        if (nl == 2) return 0;
        if (nl == 4) return 1;
        if (nl == 8) return 2;
        if (nl == 16) return 3;
        return -1;
    }

    SdpxCudaDeviceInfo info{};
    double vram_fraction = 0.8;
    std::string last_err;

    // Zero per-call cuMemAlloc/cuMemFree: 3 persistent arenas!
    ScratchArena arena;       // operand planes
    ScratchArena tile_arena;  // C_i32 + rem_u16 + CRT scratch
    ScratchArena scan_arena;  // tiny exponent scan arrays
    ScratchBuffer dev_a_buf, dev_b_buf, dev_c_buf, svd_buf;
    MpfrMatPoolSlot mpfr_pool[2];
    std::vector<uint8_t> host_stage; // fallback host staging
    void* pinned_stage = nullptr;
    size_t pinned_cap = 0;
    CUevent xfer_ev[2] = { nullptr, nullptr };
    std::vector<int32_t> h_lo_a, h_hi_a, h_lo_b, h_hi_b;
    std::vector<int32_t> h_lo_a2, h_hi_a2, h_lo_b2, h_hi_b2;
    SdpxCudaDenseLdl* chol_ldl = nullptr;

    uint8_t* ensure_stage(size_t bytes) {
        if (bytes <= pinned_cap && pinned_stage) return static_cast<uint8_t*>(pinned_stage);
        if (api.cuMemAllocHost && bytes <= (256ULL << 20)) {
            if (pinned_stage && api.cuMemFreeHost) {
                api.cuMemFreeHost(pinned_stage);
                pinned_stage = nullptr;
                pinned_cap = 0;
            }
            size_t min_alloc = 32ULL << 20;
            size_t grown = std::max(align_up(bytes, 1ULL << 16), std::max(min_alloc, pinned_cap * 2));
            size_t alloc_sz = std::min<size_t>(256ULL << 20, grown);
            void* p = nullptr;
            if (api.cuMemAllocHost(&p, alloc_sz) == CUDA_SUCCESS && p) {
                pinned_stage = p;
                pinned_cap = alloc_sz;
                return static_cast<uint8_t*>(pinned_stage);
            }
        }
        if (host_stage.size() < bytes) host_stage.resize(bytes);
        return host_stage.data();
    }

    bool h2d_pinned_stream(CUdeviceptr dst, const void* src, size_t bytes, CUstream st, const char* tag) {
        if (bytes < (128ULL << 10) || !api.cuMemAllocHost) {
            return check_cu(api.cuMemcpyHtoDAsync(dst, src, bytes, st), tag);
        }
        constexpr size_t CHUNK = 32ULL << 20;
        size_t need = std::min(bytes, 2 * CHUNK);
        uint8_t* stage = ensure_stage(need);
        if (!pinned_stage || stage != static_cast<uint8_t*>(pinned_stage)) {
            return check_cu(api.cuMemcpyHtoDAsync(dst, src, bytes, st), tag);
        }
        if (bytes <= CHUNK) {
            std::memcpy(stage, src, bytes);
            if (!check_cu(api.cuMemcpyHtoDAsync(dst, stage, bytes, st), tag)) return false;
            return check_cu(api.cuStreamSynchronize(st), tag);
        }
        if (!xfer_ev[0]) api.cuEventCreate(&xfer_ev[0], 0);
        if (!xfer_ev[1]) api.cuEventCreate(&xfer_ev[1], 0);
        const uint8_t* sptr = static_cast<const uint8_t*>(src);
        int cur = 0;
        bool started[2] = { false, false };
        for (size_t off = 0; off < bytes; off += CHUNK) {
            size_t len = std::min(CHUNK, bytes - off);
            if (started[cur]) api.cuEventSynchronize(xfer_ev[cur]);
            uint8_t* buf = stage + static_cast<size_t>(cur) * CHUNK;
            std::memcpy(buf, sptr + off, len);
            if (!check_cu(api.cuMemcpyHtoDAsync(dst + off, buf, len, st), tag)) return false;
            api.cuEventRecord(xfer_ev[cur], st);
            started[cur] = true;
            cur ^= 1;
        }
        return check_cu(api.cuStreamSynchronize(st), tag);
    }

    bool d2h_pinned_sync(void* dst, CUdeviceptr src, size_t bytes, CUstream st, const char* tag) {
        if (bytes >= (128ULL << 10) && bytes <= (256ULL << 20) && api.cuMemAllocHost) {
            uint8_t* stage = ensure_stage(bytes);
            if (pinned_stage && stage == static_cast<uint8_t*>(pinned_stage)) {
                if (!check_cu(api.cuMemcpyDtoHAsync(stage, src, bytes, st), tag)) return false;
                if (!check_cu(api.cuStreamSynchronize(st), tag)) return false;
                std::memcpy(dst, stage, bytes);
                return true;
            }
        }
        if (bytes > (256ULL << 20) && api.cuMemAllocHost) {
            constexpr size_t CHUNK = 32ULL << 20;
            uint8_t* stage = ensure_stage(2 * CHUNK);
            if (pinned_stage && stage == static_cast<uint8_t*>(pinned_stage)) {
                if (!xfer_ev[0]) api.cuEventCreate(&xfer_ev[0], CU_EVENT_DISABLE_TIMING);
                if (!xfer_ev[1]) api.cuEventCreate(&xfer_ev[1], CU_EVENT_DISABLE_TIMING);
                uint8_t* dptr = static_cast<uint8_t*>(dst);
                int cur = 0;
                size_t prev_off = 0, prev_len = 0;
                bool has_prev = false;
                for (size_t off = 0; off < bytes; off += CHUNK) {
                    size_t len = std::min(CHUNK, bytes - off);
                    uint8_t* buf = stage + static_cast<size_t>(cur) * CHUNK;
                    if (!check_cu(api.cuMemcpyDtoHAsync(buf, src + off, len, st), tag)) return false;
                    api.cuEventRecord(xfer_ev[cur], st);
                    if (has_prev) {
                        int prev = cur ^ 1;
                        api.cuEventSynchronize(xfer_ev[prev]);
                        std::memcpy(dptr + prev_off, stage + static_cast<size_t>(prev) * CHUNK, prev_len);
                    }
                    prev_off = off;
                    prev_len = len;
                    has_prev = true;
                    cur ^= 1;
                }
                if (has_prev) {
                    int prev = cur ^ 1;
                    api.cuEventSynchronize(xfer_ev[prev]);
                    std::memcpy(dptr + prev_off, stage + static_cast<size_t>(prev) * CHUNK, prev_len);
                }
                return true;
            }
        }
        if (!check_cu(api.cuMemcpyDtoHAsync(dst, src, bytes, st), tag)) return false;
        return check_cu(api.cuStreamSynchronize(st), tag);
    }

    std::unordered_map<uint32_t, std::unique_ptr<GpuPlanTables>> plan_cache;
    std::unordered_map<int32_t, std::unique_ptr<Rns14Plan>> rns14_cache;

    bool check_cu(CUresult r, const char* what) {
        if (r == CUDA_SUCCESS) return true;
        const char* s = nullptr;
        if (api.cuGetErrorString) api.cuGetErrorString(r, &s);
        last_err = std::string(what) + " failed (CUresult=" + std::to_string(r) +
                   (s ? std::string(": ") + s : "") + ")";
        return false;
    }

    bool check_cb(cublasStatus_t r, const char* what) {
        if (r == CUBLAS_STATUS_SUCCESS) return true;
        last_err = std::string(what) + " failed (cublasStatus=" + std::to_string(r) + ")";
        return false;
    }

    bool ensure_buf(ScratchBuffer& buf, size_t bytes) {
        if (bytes <= buf.cap) return true;
        if (buf.ptr) { api.cuMemFree(buf.ptr); buf.ptr = 0; buf.cap = 0; }
        size_t alloc_sz = align_up(bytes, 1ULL << 16);
        if (!check_cu(api.cuMemAlloc(&buf.ptr, alloc_sz), "cuMemAlloc(io)")) return false;
        buf.cap = alloc_sz;
        return true;
    }

    bool compile_and_load_kernels() {
        std::string arch = "compute_" + std::to_string(info.cc_major) + std::to_string(info.cc_minor);
        if (info.cc_major > 9 || (info.cc_major == 9 && info.cc_minor > 0)) arch = "compute_90";
        std::string key_str = arch + "|v14-sdpvibe-zerospill-coalesced|" + std::string(kRnsKernelsCu);
        uint64_t h = fnv1a_64(key_str.data(), key_str.size());

        std::string ptx;
        std::string cache_path;
        const char* tmp = std::getenv("TEMP");
        if (!tmp) tmp = std::getenv("TMP");
        if (!tmp) tmp = "/tmp";
        if (tmp) {
            std::string dir = std::string(tmp) + "/sdpx-cuda-ptx";
#ifdef _WIN32
            _mkdir(dir.c_str());
#else
            mkdir(dir.c_str(), 0755);
#endif
            char hex[32];
            std::snprintf(hex, sizeof(hex), "/%016llx.ptx", static_cast<unsigned long long>(h));
            cache_path = dir + hex;
            std::ifstream ifs(cache_path, std::ios::binary);
            if (ifs.good()) {
                ptx.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            }
        }

        if (ptx.empty()) {
            nvrtcProgram prog = nullptr;
            if (api.nvrtcCreateProgram(&prog, kRnsKernelsCu, "rns_kernels.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
                last_err = "nvrtcCreateProgram failed";
                return false;
            }
            std::string arch_opt = "--gpu-architecture=" + arch;
            const char* opts[] = { arch_opt.c_str(), "--std=c++17" };
            nvrtcResult cr = api.nvrtcCompileProgram(prog, 2, opts);
            if (cr != NVRTC_SUCCESS) {
                size_t log_sz = 0;
                api.nvrtcGetProgramLogSize(prog, &log_sz);
                std::string log(log_sz, '\0');
                if (log_sz > 0) api.nvrtcGetProgramLog(prog, &log[0]);
                api.nvrtcDestroyProgram(&prog);
                last_err = "nvrtcCompileProgram failed:\n" + log;
                return false;
            }
            size_t ptx_sz = 0;
            api.nvrtcGetPTXSize(prog, &ptx_sz);
            ptx.resize(ptx_sz);
            api.nvrtcGetPTX(prog, &ptx[0]);
            api.nvrtcDestroyProgram(&prog);
            if (!cache_path.empty()) {
                std::ofstream ofs(cache_path, std::ios::binary);
                if (ofs.good()) ofs.write(ptx.data(), ptx.size());
            }
        }

        if (!check_cu(api.cuModuleLoadData(&mod, ptx.c_str()), "cuModuleLoadData")) return false;

        auto get_fn = [&](CUfunction& fn, const char* name) {
            return check_cu(api.cuModuleGetFunction(&fn, mod, name), name);
        };
        if (!get_fn(fn_f64_init_exp, "f64_init_exp")) return false;
        if (!get_fn(fn_f64_scan_colmajor, "f64_scan_colmajor")) return false;
        if (!get_fn(fn_f64_compute_k_shift, "f64_compute_k_shift")) return false;
        if (!get_fn(fn_f64_scan_equil_colmajor, "f64_scan_equil_colmajor")) return false;
        if (!get_fn(fn_f64_encode_18, "f64_encode_18_planes")) return false;
        if (!get_fn(fn_f64_crt_18, "f64_crt_18_to_double")) return false;
        if (!get_fn(fn_mpfr_scan_outer, "mpfr_scan_outer")) return false;
        if (!get_fn(fn_mpfr_scan_k_bounds, "mpfr_scan_k_bounds")) return false;
        if (!get_fn(fn_mpfr_compute_k_shift, "mpfr_compute_k_shift")) return false;
        if (!get_fn(fn_mpfr_encode, "mpfr_encode_planes")) return false;
        if (!get_fn(fn_mpfr_encode_w1d, "mpfr_encode_weights_1d")) return false;
        if (!get_fn(fn_mpfr_scale_by_w, "mpfr_scale_planes_by_w")) return false;
        if (!get_fn(fn_mpfr_reduce_u16, "mpfr_reduce_batch_to_u16")) return false;
        if (!get_fn(fn_mpfr_super_crt, "mpfr_super_crt_u64")) return false;
        if (!get_fn(fn_ldl_diag_block, "ldl_diag_block_f64")) return false;
        if (!get_fn(fn_ldl_panel_trsm, "ldl_panel_trsm_f64")) return false;
        if (!get_fn(fn_ldl_intra_panel, "ldl_intra_panel_update_f64")) return false;
        if (!get_fn(fn_ldl_solve_batched, "ldl_solve_f64_batched")) return false;
        if (!get_fn(fn_trsm_lower_unit_block, "trsm_lower_unit_block_f64")) return false;
        if (!get_fn(fn_trsm_intra_update, "trsm_intra_update_f64")) return false;
        if (!get_fn(fn_scale_rows_vec, "scale_rows_by_vec_f64")) return false;
        if (!get_fn(fn_mirror_u2l, "mirror_upper_to_lower_f64")) return false;
        if (!get_fn(fn_ldl_to_uchol, "ldl_to_upper_chol_f64")) return false;
        if (!get_fn(fn_trsv_l_diag, "trsv_lower_diag_block_f64")) return false;
        if (!get_fn(fn_trsv_l_upd, "trsv_lower_update_f64")) return false;
        if (!get_fn(fn_trsv_lt_diag, "trsv_lower_t_diag_block_f64")) return false;
        if (!get_fn(fn_trsv_lt_upd, "trsv_lower_t_update_f64")) return false;
        if (!get_fn(fn_gemv_n, "gemv_n_colmajor_f64")) return false;
        if (!get_fn(fn_gemv_t, "gemv_t_colmajor_f64")) return false;
        if (!get_fn(fn_symv_upper_col, "symv_upper_col_sub_f64")) return false;
        if (!get_fn(fn_symv_upper_row, "symv_upper_row_sub_f64")) return false;
        if (!get_fn(fn_scatter_csc_upper, "scatter_csc_upper_f64")) return false;
        if (!get_fn(fn_unpack_packed_upper, "unpack_packed_upper_f64")) return false;
        if (!get_fn(fn_mirror_u2l_shifted, "mirror_upper_to_lower_shifted_f64")) return false;
        if (!get_fn(fn_extract_diag, "extract_diag_f64")) return false;
        if (!get_fn(fn_psd_ga_batch, "psd_ga_batch_f64")) return false;
        if (!get_fn(fn_psd_t_ginv_tiled, "psd_t_ginv_svec_tiled_f64")) return false;
        if (!get_fn(fn_psd_pack_svec, "psd_pack_svec_f64")) return false;
        if (!get_fn(fn_psd_dot_packed, "psd_dot_packed_f64")) return false;
        if (!get_fn(fn_psd_dot_add_upper, "psd_dot_add_upper_f64")) return false;
        if (!get_fn(fn_batched_svd_f64, "batched_jacobi_svd_f64")) return false;
        if (!get_fn(fn_mpfr_soc_scale_rows, "mpfr_soc_scale_rows")) return false;
        if (!get_fn(fn_mpfr_gather_rows, "mpfr_gather_rows")) return false;
        if (!get_fn(fn_mpfr_accum_packed_add, "mpfr_accum_packed_add")) return false;
        if (!get_fn(fn_mpfr_round_limbs, "mpfr_round_limbs")) return false;
        if (!get_fn(fn_mpfr_mat_sub_neg, "mpfr_mat_sub_neg")) return false;
        if (!get_fn(fn_mpfr_mat_set_identity, "mpfr_mat_set_identity")) return false;
        if (!get_fn(fn_rns14_scan_k_max, "rns14_scan_k_max")) return false;
        if (!get_fn(fn_rns14_compute_k_shift, "rns14_compute_k_shift")) return false;
        if (!get_fn(fn_rns14_scan_max_exp, "rns14_scan_max_exp")) return false;
        if (!get_fn(fn_rns14_align_chunk, "rns14_align_chunk_to_sbytes")) return false;
        if (!get_fn(fn_rns14_align_s12, "rns14_align_chunk_s12")) return false;
        if (!get_fn(fn_rns14_finalize, "rns14_finalize_residues")) return false;
        if (!get_fn(fn_rns14_accum_i16, "rns14_accum_karatsuba_i16")) return false;
        if (!get_fn(fn_rns14_crt_pre, "rns14_crt_pre")) return false;
        if (!get_fn(fn_rns14_crt_carry, "rns14_crt_carry_to_mpfr")) return false;
        if (!get_fn(fn_rns14_crt_s32, "rns14_crt_carry_s32")) return false;
        const char* suf[4] = { "2", "4", "8", "16" };
        for (int s = 0; s < 4; ++s) {
            std::string sf = suf[s];
            if (!get_fn(fn_mpfr_soc_scale_n[s], ("mpfr_soc_scale_rows_n" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_soc_gemv_n[s], ("mpfr_soc_gemv_n_" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_soc_gemv_t_part[s], ("mpfr_soc_gemv_t_part_" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_soc_gemv_t_reduce[s], ("mpfr_soc_gemv_t_reduce_" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_gemm_small[s], ("mpfr_gemm_small_" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_chol_tile_32[s], ("mpfr_chol_tile_32_" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_trinv_tile_32[s], ("mpfr_trinv_tile_32_" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_trsv_right_tile[s], ("mpfr_trsv_right_tile_" + sf).c_str())) return false;
            if (!get_fn(fn_mpfr_trsv_left_tile[s], ("mpfr_trsv_left_tile_" + sf).c_str())) return false;
        }
        if (!get_fn(fn_mpfr_chol_to_ldl_diag, "mpfr_chol_to_ldl_diag")) return false;
        if (!get_fn(fn_mpfr_chol_to_ldl_scale, "mpfr_chol_to_ldl_scale")) return false;
        if (!get_fn(fn_mpfr_tri_fixup, "mpfr_tri_fixup")) return false;

        // Upload fixed 18-modulus f64 tables to __constant__ memory once!
        RnsPlanHost f64_plan = build_rns_plan(F64_MOD1, 0);
        auto upload_const = [&](const char* sym, const void* src, size_t bytes) -> bool {
            CUdeviceptr ptr = 0;
            size_t sz = 0;
            if (!check_cu(api.cuModuleGetGlobal(&ptr, &sz, mod, sym), sym)) return false;
            return check_cu(api.cuMemcpyHtoD(ptr, src, bytes), sym);
        };
        uint64_t m3[3] = {0, 0, 0};
        for (int i = 0; i < std::min(3, f64_plan.crt_limbs64); ++i) m3[i] = f64_plan.m_limbs64[i];
        uint64_t cq3[18 * 3] = {};
        for (int p = 0; p < 18; ++p) {
            for (int i = 0; i < std::min(3, f64_plan.crt_limbs64); ++i) {
                cq3[p * 3 + i] = f64_plan.cq_limbs64[p * f64_plan.crt_limbs64 + i];
            }
        }
        if (!upload_const("c_f64_mods", f64_plan.mods.data(), 18 * sizeof(uint32_t))) return false;
        if (!upload_const("c_f64_inv", f64_plan.inv_mod.data(), 18 * sizeof(uint32_t))) return false;
        if (!upload_const("c_f64_barrett", f64_plan.barrett64.data(), 18 * sizeof(uint64_t))) return false;
        if (!upload_const("c_f64_qmul", f64_plan.quot_mul.data(), 18 * sizeof(uint64_t))) return false;
        if (!upload_const("c_f64_M", m3, sizeof(m3))) return false;
        if (!upload_const("c_f64_cq", cq3, sizeof(cq3))) return false;

        return true;
    }

    GpuPlanTables* get_or_build_plan(int n1, int n2) {
        uint32_t key = (static_cast<uint32_t>(n1) << 16) | static_cast<uint32_t>(n2);
        auto it = plan_cache.find(key);
        if (it != plan_cache.end()) return it->second.get();

        auto tbl = std::make_unique<GpuPlanTables>();
        tbl->host = build_rns_plan(n1, n2);
        auto& h = tbl->host;
        constexpr int32_t POW2_STRIDE = 1024;
        tbl->pow2_stride = POW2_STRIDE;

        std::vector<uint16_t> pow2_tab(static_cast<size_t>(h.n_mod) * POW2_STRIDE);
        for (int q = 0; q < h.n_mod; ++q) {
            uint32_t m = h.mods[q];
            uint32_t cur = 1 % m;
            for (int s = 0; s < POW2_STRIDE; ++s) {
                pow2_tab[static_cast<size_t>(q) * POW2_STRIDE + s] = static_cast<uint16_t>(cur);
                cur = (cur * 2u) % m;
            }
        }

        auto up = [&](CUdeviceptr& dst, const void* src, size_t bytes) -> bool {
            if (!check_cu(api.cuMemAlloc(&dst, bytes), "cuMemAlloc(plan)")) return false;
            return check_cu(api.cuMemcpyHtoD(dst, src, bytes), "cuMemcpyHtoD(plan)");
        };
        if (!up(tbl->d_mods, h.mods.data(), h.mods.size() * sizeof(uint32_t)) ||
            !up(tbl->d_barrett, h.barrett64.data(), h.barrett64.size() * sizeof(uint64_t)) ||
            !up(tbl->d_pow32_mod, h.pow32_mod.data(), h.pow32_mod.size() * sizeof(uint32_t)) ||
            !up(tbl->d_pow2_tab, pow2_tab.data(), pow2_tab.size() * sizeof(uint16_t)) ||
            !up(tbl->d_grp_start, h.grp_start.data(), h.grp_start.size() * sizeof(int32_t)) ||
            !up(tbl->d_grp_P, h.grp_P.data(), h.grp_P.size() * sizeof(uint64_t)) ||
            !up(tbl->d_grp_P_inv, h.grp_P_inv.data(), h.grp_P_inv.size() * sizeof(uint64_t)) ||
            !up(tbl->d_grp_qmul, h.grp_qmul.data(), h.grp_qmul.size() * sizeof(uint64_t)) ||
            !up(tbl->d_grp_shift, h.grp_shift.data(), h.grp_shift.size() * sizeof(int32_t)) ||
            !up(tbl->d_sub_inv, h.sub_inv.data(), h.sub_inv.size() * sizeof(uint32_t)) ||
            !up(tbl->d_sub_cq, h.sub_cq.data(), h.sub_cq.size() * sizeof(uint64_t)) ||
            !up(tbl->d_super_cq64, h.super_cq64.data(), h.super_cq64.size() * sizeof(uint64_t)) ||
            !up(tbl->d_m_limbs64, h.m_limbs64.data(), h.m_limbs64.size() * sizeof(uint64_t))) {
            tbl->free_dev(api);
            return nullptr;
        }

        GpuPlanTables* raw = tbl.get();
        plan_cache.emplace(key, std::move(tbl));
        return raw;
    }

    Rns14Plan* get_or_build_rns14_plan(int32_t L) {
        auto it = rns14_cache.find(L);
        if (it != rns14_cache.end()) return it->second.get();

        auto p = std::make_unique<Rns14Plan>();
        p->L = L;
        p->NBITS = 32 * L - 2;
        p->NB = 4 * L;
        p->NB_pad = align16(p->NB);

        double need_bits = 2.0 * static_cast<double>(p->NBITS) + 20.0;
        std::vector<int32_t> mods;
        double sum_bits = 0.0;
        for (int32_t cand = 16253; cand >= 8209; cand -= 2) {
            if (is_prime_i32(cand)) {
                mods.push_back(cand);
                sum_bits += std::log2(static_cast<double>(cand));
                if ((mods.size() & 15) == 0 && sum_bits >= need_bits) break;
            }
        }
        while ((mods.size() & 15) != 0) {
            int32_t cand = mods.back() - 2;
            while (cand >= 8209 && !is_prime_i32(cand)) cand -= 2;
            if (cand < 8209) return nullptr;
            mods.push_back(cand);
            sum_bits += std::log2(static_cast<double>(cand));
        }
        if (sum_bits < need_bits) return nullptr;

        int32_t n_mod = static_cast<int32_t>(mods.size());
        p->n_mod = n_mod;

        std::vector<uint32_t> barrett(n_mod);
        std::vector<double> minv_d(n_mod);
        for (int32_t g = 0; g < n_mod; ++g) {
            barrett[g] = static_cast<uint32_t>((1ULL << 32) / static_cast<uint64_t>(mods[g]));
            minv_d[g] = 1.0 / static_cast<double>(mods[g]);
        }

        // Stage-1 Encode tables: T_both [NB_pad x (2*n_mod)] col-major, C1, C2
        std::vector<int8_t> T_both(static_cast<size_t>(p->NB_pad) * static_cast<size_t>(2 * n_mod), 0);
        std::vector<int32_t> C1(n_mod, 0);
        std::vector<int32_t> C2(n_mod, 0);
        for (int32_t g = 0; g < n_mod; ++g) {
            int32_t m = mods[g];
            int64_t pow256 = 1 % m;
            int64_t sum_T = 0;
            for (int32_t b = 0; b < p->NB; ++b) {
                int32_t t = static_cast<int32_t>(pow256);
                if (t > (m >> 1)) t -= m; // centered in [-(m-1)/2, (m-1)/2]
                int32_t lo = ((t + 64) & 127) - 64;
                int32_t hi = (t - lo) >> 7;
                T_both[static_cast<size_t>(g) * p->NB_pad + b] = static_cast<int8_t>(hi);
                T_both[static_cast<size_t>(n_mod + g) * p->NB_pad + b] = static_cast<int8_t>(lo);
                sum_T += t;
                pow256 = (pow256 * 256) % m;
            }
            int64_t c1 = (128 * sum_T) % m;
            if (c1 < 0) c1 += m;
            C1[g] = static_cast<int32_t>(c1);
            // pow256 is now 256^(4*L) mod m == 2^(32*L) mod m!
            C2[g] = static_cast<int32_t>(pow256);
        }

        // Stage-3 CRT BigInt tables: M = prod(mods), M_g = M / m_g, inv_g, Ct, Md
        std::vector<uint32_t> M(1, 1);
        for (int32_t g = 0; g < n_mod; ++g) big_mul_u32(M, static_cast<uint32_t>(mods[g]));
        int32_t M_bits = big_bit_length(M);
        p->E_bytes = align16((M_bits + 7) / 8 + 2);
        if (p->E_bytes > 320) return nullptr;

        std::vector<uint8_t> Md(p->E_bytes, 0);
        for (int32_t j = 0; j < p->E_bytes; ++j) Md[j] = big_get_byte(M, j);

        std::vector<int32_t> inv(n_mod, 0);
        std::vector<int8_t> Ct(static_cast<size_t>(p->E_bytes) * static_cast<size_t>(n_mod), 0);
        std::vector<uint32_t> Mg, dummy_q;
        for (int32_t g = 0; g < n_mod; ++g) {
            int32_t m = mods[g];
            big_divmod_u32(M, static_cast<uint32_t>(m), Mg);
            uint32_t mg_mod = big_divmod_u32(Mg, static_cast<uint32_t>(m), dummy_q);
            inv[g] = mod_inv_i32(static_cast<int32_t>(mg_mod), m);

            int32_t carry = 0;
            for (int32_t j = 0; j < p->E_bytes; ++j) {
                int32_t bv = static_cast<int32_t>(big_get_byte(Mg, j)) + carry;
                if (bv >= 128) {
                    Ct[static_cast<size_t>(g) * p->E_bytes + j] = static_cast<int8_t>(bv - 256);
                    carry = 1;
                } else {
                    Ct[static_cast<size_t>(g) * p->E_bytes + j] = static_cast<int8_t>(bv);
                    carry = 0;
                }
            }
        }

        auto up = [&](CUdeviceptr& dst, const void* src, size_t bytes) -> bool {
            if (!check_cu(api.cuMemAlloc(&dst, bytes), "cuMemAlloc(rns14)")) return false;
            return check_cu(api.cuMemcpyHtoD(dst, src, bytes), "cuMemcpyHtoD(rns14)");
        };
        if (!up(p->d_mods, mods.data(), mods.size() * sizeof(int32_t)) ||
            !up(p->d_barrett, barrett.data(), barrett.size() * sizeof(uint32_t)) ||
            !up(p->d_T_both, T_both.data(), T_both.size() * sizeof(int8_t)) ||
            !up(p->d_C1, C1.data(), C1.size() * sizeof(int32_t)) ||
            !up(p->d_C2, C2.data(), C2.size() * sizeof(int32_t)) ||
            !up(p->d_inv, inv.data(), inv.size() * sizeof(int32_t)) ||
            !up(p->d_minv_d, minv_d.data(), minv_d.size() * sizeof(double)) ||
            !up(p->d_Ct, Ct.data(), Ct.size() * sizeof(int8_t)) ||
            !up(p->d_Md, Md.data(), Md.size() * sizeof(uint8_t))) {
            p->free_dev(api);
            return nullptr;
        }

        Rns14Plan* raw = p.get();
        rns14_cache.emplace(L, std::move(p));
        return raw;
    }

    ~SdpxCudaCtx() {
        if (!api.loaded) return;
        if (cu_ctx) api.cuCtxSetCurrent(cu_ctx);
        for (auto& kv : plan_cache) kv.second->free_dev(api);
        plan_cache.clear();
        for (auto& kv : rns14_cache) kv.second->free_dev(api);
        rns14_cache.clear();
        arena.release(api);
        tile_arena.release(api);
        scan_arena.release(api);
        if (chol_ldl) { sdpx_cuda_ldl_f64_destroy(chol_ldl); chol_ldl = nullptr; }
        if (pinned_stage && api.cuMemFreeHost) { api.cuMemFreeHost(pinned_stage); pinned_stage = nullptr; pinned_cap = 0; }
        if (xfer_ev[0]) { api.cuEventDestroy(xfer_ev[0]); xfer_ev[0] = nullptr; }
        if (xfer_ev[1]) { api.cuEventDestroy(xfer_ev[1]); xfer_ev[1] = nullptr; }
        if (dev_a_buf.ptr) api.cuMemFree(dev_a_buf.ptr);
        if (dev_b_buf.ptr) api.cuMemFree(dev_b_buf.ptr);
        if (dev_c_buf.ptr) api.cuMemFree(dev_c_buf.ptr);
        if (svd_buf.ptr) api.cuMemFree(svd_buf.ptr);
        for (int s = 0; s < 2; ++s) {
            if (mpfr_pool[s].data.ptr) api.cuMemFree(mpfr_pool[s].data.ptr);
            if (mpfr_pool[s].tmp1.ptr) api.cuMemFree(mpfr_pool[s].tmp1.ptr);
            if (mpfr_pool[s].tmp2.ptr) api.cuMemFree(mpfr_pool[s].tmp2.ptr);
            if (mpfr_pool[s].tmp3.ptr) api.cuMemFree(mpfr_pool[s].tmp3.ptr);
            if (mpfr_pool[s].tmp4.ptr) api.cuMemFree(mpfr_pool[s].tmp4.ptr);
        }
        if (mod) api.cuModuleUnload(mod);
        if (cublas) api.cublasDestroy(cublas);
        if (stream_compute) api.cuStreamDestroy(stream_compute);
        if (stream_xfer) api.cuStreamDestroy(stream_xfer);
        if (cu_ctx) api.cuDevicePrimaryCtxRelease(dev);
    }
};

// ============================================================================
// C-ABI Lifecycle & Helpers
// ============================================================================

extern "C" {

SdpxCudaCtx* sdpx_cuda_create(double vram_fraction) {
    auto ctx = std::make_unique<SdpxCudaCtx>();
    ctx->vram_fraction = (vram_fraction > 0.1 && vram_fraction <= 0.95) ? vram_fraction : 0.8;
    if (!ctx->api.load(ctx->last_err)) return nullptr;
    if (!ctx->check_cu(ctx->api.cuInit(0), "cuInit")) return nullptr;
    int count = 0;
    if (!ctx->check_cu(ctx->api.cuDeviceGetCount(&count), "cuDeviceGetCount") || count <= 0) return nullptr;
    if (!ctx->check_cu(ctx->api.cuDeviceGet(&ctx->dev, 0), "cuDeviceGet")) return nullptr;
    if (!ctx->check_cu(ctx->api.cuDevicePrimaryCtxRetain(&ctx->cu_ctx, ctx->dev), "cuDevicePrimaryCtxRetain")) return nullptr;
    if (!ctx->check_cu(ctx->api.cuCtxSetCurrent(ctx->cu_ctx), "cuCtxSetCurrent")) return nullptr;

    ctx->info.available = 1;
    ctx->api.cuDeviceGetName(ctx->info.name, sizeof(ctx->info.name), ctx->dev);
    ctx->api.cuDeviceGetAttribute(&ctx->info.cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ctx->dev);
    ctx->api.cuDeviceGetAttribute(&ctx->info.cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ctx->dev);
    ctx->api.cuDeviceGetAttribute(&ctx->info.sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, ctx->dev);
    size_t free_b = 0, total_b = 0;
    ctx->api.cuMemGetInfo(&free_b, &total_b);
    ctx->info.free_vram_bytes = free_b;
    ctx->info.total_vram_bytes = total_b;

    if (ctx->info.cc_major < 7 || (ctx->info.cc_major == 7 && ctx->info.cc_minor < 5)) return nullptr;
    if (!ctx->check_cu(ctx->api.cuStreamCreate(&ctx->stream_compute, CU_STREAM_NON_BLOCKING), "cuStreamCreate")) return nullptr;
    if (!ctx->check_cu(ctx->api.cuStreamCreate(&ctx->stream_xfer, CU_STREAM_NON_BLOCKING), "cuStreamCreate")) return nullptr;
    if (!ctx->check_cb(ctx->api.cublasCreate(&ctx->cublas), "cublasCreate")) return nullptr;
    if (!ctx->check_cb(ctx->api.cublasSetStream(ctx->cublas, ctx->stream_compute), "cublasSetStream")) return nullptr;
    ctx->api.cublasGetVersion(ctx->cublas, &ctx->info.cublas_version);

    if (!ctx->compile_and_load_kernels()) {
        std::fprintf(stderr, "sdpx-cuda init error: %s\n", ctx->last_err.c_str());
        return nullptr;
    }
    return ctx.release();
}

void sdpx_cuda_destroy(SdpxCudaCtx* ctx) { delete ctx; }

int32_t sdpx_cuda_device_info(SdpxCudaCtx* ctx, SdpxCudaDeviceInfo* out_info) {
    if (!ctx || !out_info) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    size_t free_b = 0, total_b = 0;
    ctx->api.cuMemGetInfo(&free_b, &total_b);
    ctx->info.free_vram_bytes = free_b;
    ctx->info.total_vram_bytes = total_b;
    *out_info = ctx->info;
    return 1;
}

void sdpx_cuda_trim_scratch(SdpxCudaCtx* ctx) {
    if (!ctx) return;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    ctx->arena.release(ctx->api);
    ctx->tile_arena.release(ctx->api);
    ctx->scan_arena.release(ctx->api);
    if (ctx->chol_ldl) { sdpx_cuda_ldl_f64_destroy(ctx->chol_ldl); ctx->chol_ldl = nullptr; }
    if (ctx->dev_a_buf.ptr) { ctx->api.cuMemFree(ctx->dev_a_buf.ptr); ctx->dev_a_buf = {}; }
    if (ctx->dev_b_buf.ptr) { ctx->api.cuMemFree(ctx->dev_b_buf.ptr); ctx->dev_b_buf = {}; }
    if (ctx->dev_c_buf.ptr) { ctx->api.cuMemFree(ctx->dev_c_buf.ptr); ctx->dev_c_buf = {}; }
    if (ctx->svd_buf.ptr) { ctx->api.cuMemFree(ctx->svd_buf.ptr); ctx->svd_buf = {}; }
    for (int s = 0; s < 2; ++s) {
        if (!ctx->mpfr_pool[s].in_use) {
            auto frb = [&](ScratchBuffer& b) { if (b.ptr) { ctx->api.cuMemFree(b.ptr); b = {}; } };
            frb(ctx->mpfr_pool[s].data);
            frb(ctx->mpfr_pool[s].tmp1); frb(ctx->mpfr_pool[s].tmp2);
            frb(ctx->mpfr_pool[s].tmp3); frb(ctx->mpfr_pool[s].tmp4);
        }
    }
}

const char* sdpx_cuda_last_error(SdpxCudaCtx* ctx) { return ctx ? ctx->last_err.c_str() : "null context"; }

SdpxCudaResidueCache* sdpx_cuda_cache_create(void) { return new SdpxCudaResidueCache(); }

void sdpx_cuda_cache_clear(SdpxCudaResidueCache* cache) {
    if (!cache) return;
    if (cache->owner) {
        cache->owner->api.cuCtxSetCurrent(cache->owner->cu_ctx);
        if (cache->d_planes) cache->owner->api.cuMemFree(cache->d_planes);
        if (cache->d_lo) cache->owner->api.cuMemFree(cache->d_lo);
    }
    cache->d_planes = 0; cache->d_lo = 0; cache->planes_bytes = 0;
    cache->cached_n1 = 0; cache->cached_n2 = 0; cache->k_contig = -1; cache->content_hash = 0;
}

void sdpx_cuda_cache_destroy(SdpxCudaResidueCache* cache) { sdpx_cuda_cache_clear(cache); delete cache; }

uint64_t sdpx_cuda_dev_alloc(SdpxCudaCtx* ctx, size_t bytes) {
    if (!ctx) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUdeviceptr p = 0;
    return (ctx->api.cuMemAlloc(&p, bytes) == CUDA_SUCCESS) ? p : 0;
}

void sdpx_cuda_dev_free(SdpxCudaCtx* ctx, uint64_t ptr) {
    if (!ctx || !ptr) return;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    ctx->api.cuMemFree(ptr);
}

int32_t sdpx_cuda_memcpy_h2d(SdpxCudaCtx* ctx, uint64_t dst, const void* src, size_t bytes) {
    if (!ctx) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    return ctx->check_cu(ctx->api.cuMemcpyHtoD(dst, src, bytes), "cuMemcpyHtoD") ? 1 : 0;
}

int32_t sdpx_cuda_memcpy_d2h(SdpxCudaCtx* ctx, void* dst, uint64_t src, size_t bytes) {
    if (!ctx) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    return ctx->check_cu(ctx->api.cuMemcpyDtoH(dst, src, bytes), "cuMemcpyDtoH") ? 1 : 0;
}

void sdpx_cuda_sync(SdpxCudaCtx* ctx) {
    if (!ctx) return;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    ctx->api.cuStreamSynchronize(ctx->stream_compute);
}

// ============================================================================
// PART A: Unified INT8 Tensor Core RNS for f64 (Fixed 18 1-limb moduli = 139.01b)
// tri_mode: 0 = full, 1 = upper only (gi <= gj), -1 = lower only (gi >= gj)
// ============================================================================

static int32_t run_gemm_f64_dev_impl(
    SdpxCudaCtx* ctx,
    char ta,
    char tb,
    int32_t m,
    int32_t n,
    int32_t k,
    double alpha,
    CUdeviceptr d_a,
    int32_t lda,
    CUdeviceptr d_b,
    int32_t ldb,
    double beta,
    CUdeviceptr d_c,
    int32_t ldc,
    int32_t tri_mode,
    bool do_sync,
    SdpxCudaTiming* timing_out
) {
    if (m <= 0 || n <= 0 || k <= 0) return 1;
    if (k > 131071) {
        ctx->last_err = "k > 131071 exceeds single-pass int32 accumulation limit";
        return 0;
    }

    auto t_start = std::chrono::steady_clock::now();
    bool ta_t = (ta == 'T' || ta == 't');
    bool tb_t = (tb == 'T' || tb == 't');
    bool is_sym = (tri_mode != 0) && (m == n);
    bool same_ab = (d_a == d_b && lda == ldb && m == n && ta_t != tb_t);

    int32_t log2k = 0;
    while ((1 << log2k) < k) ++log2k;
    int32_t s_bits = std::min<int32_t>(61, (137 - log2k) / 2);

    int32_t m_pad = align32(m);
    int32_t n_pad = align32(n);
    int32_t k_pad = align32(k);

    int32_t block_m = m;
    int32_t block_n = n;
    constexpr size_t MAX_CI32_BYTES = 512ULL << 20;
    if (is_sym && m >= 512) {
        int32_t n_strips = (m >= 16384) ? 16 : ((m >= 4096) ? 8 : 4);
        int32_t strip = align32((m + n_strips - 1) / n_strips);
        while (static_cast<size_t>(18) * 4 * strip * strip > MAX_CI32_BYTES && strip > 256) {
            strip = align32((strip + 1) / 2);
        }
        block_m = strip;
        block_n = strip;
    } else {
        while (static_cast<size_t>(18) * 4 * align32(block_m) * align32(block_n) > MAX_CI32_BYTES) {
            if (block_n >= block_m && block_n > 256) block_n = align32((block_n + 1) / 2);
            else if (block_m > 256) block_m = align32((block_m + 1) / 2);
            else break;
        }
    }
    int32_t bm_pad = align32(block_m);
    int32_t bn_pad = align32(block_n);

    size_t sz_a_planes = static_cast<size_t>(18) * m_pad * k_pad;
    size_t sz_b_planes = same_ab ? 0 : (static_cast<size_t>(18) * n_pad * k_pad);
    size_t sz_c_i32 = static_cast<size_t>(18) * bm_pad * bn_pad * sizeof(int32_t);
    size_t sz_exps = static_cast<size_t>(m + n + 3 * k + 16) * sizeof(int32_t);
    size_t total_arena = sz_a_planes + sz_b_planes + sz_c_i32 + sz_exps + 8192;

    if (!ctx->arena.ensure(ctx->api, total_arena, ctx->last_err)) return 0;
    ctx->arena.reset();

    CUdeviceptr d_a_planes = ctx->arena.alloc(sz_a_planes);
    CUdeviceptr d_b_planes = same_ab ? d_a_planes : ctx->arena.alloc(sz_b_planes);
    CUdeviceptr d_c_i32 = ctx->arena.alloc(sz_c_i32);
    CUdeviceptr d_emax_a = ctx->arena.alloc(static_cast<size_t>(m) * sizeof(int32_t));
    CUdeviceptr d_emax_b = same_ab ? d_emax_a : ctx->arena.alloc(static_cast<size_t>(n) * sizeof(int32_t));
    CUdeviceptr d_kmax_a = ctx->arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
    CUdeviceptr d_kmax_b = ctx->arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
    CUdeviceptr d_k_shift = ctx->arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
    CUdeviceptr d_bad = ctx->arena.alloc(sizeof(int32_t));

    CUstream st = ctx->stream_compute;
    bool use_k_equil = (!is_sym) && (!same_ab) && (d_a != d_b);

    CUevent ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
    if (timing_out) {
        ctx->api.cuEventCreate(&ev0, 0); ctx->api.cuEventCreate(&ev1, 0);
        ctx->api.cuEventCreate(&ev2, 0); ctx->api.cuEventCreate(&ev3, 0);
        ctx->api.cuEventRecord(ev0, st);
    }

    auto init_arr = [&](CUdeviceptr ptr, int32_t len, int32_t val) {
        void* args[] = { &ptr, &len, &val };
        ctx->api.cuLaunchKernel(ctx->fn_f64_init_exp, (len + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr);
    };
    init_arr(d_emax_a, m, -2000);
    if (!same_ab) init_arr(d_emax_b, n, -2000);
    init_arr(d_bad, 1, 0);
    if (use_k_equil) {
        init_arr(d_kmax_a, k, -2000);
        init_arr(d_kmax_b, k, -2000);
    }

    {
        int32_t a_rows = ta_t ? k : m;
        int32_t a_cols = ta_t ? m : k;
        CUdeviceptr rm_a = ta_t ? (use_k_equil ? d_kmax_a : 0) : (use_k_equil ? 0 : d_emax_a);
        CUdeviceptr cm_a = ta_t ? (use_k_equil ? 0 : d_emax_a) : (use_k_equil ? d_kmax_a : 0);
        void* args_a[] = { &d_a, &a_rows, &a_cols, &lda, &rm_a, &cm_a, &d_bad };
        ctx->api.cuLaunchKernel(ctx->fn_f64_scan_colmajor, (a_rows + 31) / 32, (a_cols + 31) / 32, 1, 32, 8, 1, 0, st, args_a, nullptr);

        if (!same_ab) {
            int32_t b_rows = tb_t ? n : k;
            int32_t b_cols = tb_t ? k : n;
            CUdeviceptr rm_b = tb_t ? (use_k_equil ? 0 : d_emax_b) : (use_k_equil ? d_kmax_b : 0);
            CUdeviceptr cm_b = tb_t ? (use_k_equil ? d_kmax_b : 0) : (use_k_equil ? 0 : d_emax_b);
            void* args_b[] = { &d_b, &b_rows, &b_cols, &ldb, &rm_b, &cm_b, &d_bad };
            ctx->api.cuLaunchKernel(ctx->fn_f64_scan_colmajor, (b_rows + 31) / 32, (b_cols + 31) / 32, 1, 32, 8, 1, 0, st, args_b, nullptr);

            if (use_k_equil) {
                void* args_ks[] = { &d_kmax_a, &d_kmax_b, &k, &d_k_shift };
                ctx->api.cuLaunchKernel(ctx->fn_f64_compute_k_shift, (k + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_ks, nullptr);
                int32_t a_k_is_cols = ta_t ? 0 : 1, s_neg = -1;
                void* args_ea[] = { &d_a, &a_rows, &a_cols, &lda, &d_k_shift, &a_k_is_cols, &s_neg, &d_emax_a };
                ctx->api.cuLaunchKernel(ctx->fn_f64_scan_equil_colmajor, (a_rows + 31) / 32, (a_cols + 31) / 32, 1, 32, 8, 1, 0, st, args_ea, nullptr);
                int32_t b_k_is_cols = tb_t ? 1 : 0, s_pos = 1;
                void* args_eb[] = { &d_b, &b_rows, &b_cols, &ldb, &d_k_shift, &b_k_is_cols, &s_pos, &d_emax_b };
                ctx->api.cuLaunchKernel(ctx->fn_f64_scan_equil_colmajor, (b_rows + 31) / 32, (b_cols + 31) / 32, 1, 32, 8, 1, 0, st, args_eb, nullptr);
            }
        }
    }

    {
        CUdeviceptr ks_ptr = use_k_equil ? d_k_shift : 0;
        int32_t a_k_contig = ta_t ? 1 : 0, s_neg = -1;
        void* args_ea[] = { &d_a, &m, &k, &lda, &m_pad, &k_pad, &a_k_contig, &d_emax_a, &ks_ptr, &s_neg, &s_bits, &d_a_planes };
        ctx->api.cuLaunchKernel(
            ctx->fn_f64_encode_18,
            (k_pad + 31) / 32, a_k_contig ? ((m_pad + 7) / 8) : ((m_pad + 31) / 32), 1,
            32, 8, 1, 0, st, args_ea, nullptr
        );

        if (!same_ab) {
            int32_t b_k_contig = tb_t ? 0 : 1, s_pos = 1;
            void* args_eb[] = { &d_b, &n, &k, &ldb, &n_pad, &k_pad, &b_k_contig, &d_emax_b, &ks_ptr, &s_pos, &s_bits, &d_b_planes };
            ctx->api.cuLaunchKernel(
                ctx->fn_f64_encode_18,
                (k_pad + 31) / 32, b_k_contig ? ((n_pad + 7) / 8) : ((n_pad + 31) / 32), 1,
                32, 8, 1, 0, st, args_eb, nullptr
            );
        }
    }

    if (timing_out) ctx->api.cuEventRecord(ev1, st);

    int32_t ialpha = 1, ibeta = 0;
    long long stride_a = static_cast<long long>(m_pad) * k_pad;
    long long stride_b = static_cast<long long>(n_pad) * k_pad;
    float gemm_ms_acc = 0.0f, crt_ms_acc = 0.0f;

    for (int32_t c0 = 0; c0 < n; c0 += block_n) {
        int32_t cur_n = std::min(block_n, n - c0);
        int32_t cur_np = align32(cur_n);
        int32_t r_start = (is_sym && tri_mode < 0) ? c0 : 0;
        int32_t r_limit = (is_sym && tri_mode > 0) ? std::min(m, c0 + cur_n) : m;

        for (int32_t r0 = r_start; r0 < r_limit; r0 += block_m) {
            int32_t cur_m = std::min(block_m, r_limit - r0);
            int32_t cur_mp = align32(cur_m);
            long long stride_c = static_cast<long long>(cur_mp) * cur_np;

            const void* ptr_a = reinterpret_cast<const void*>(d_a_planes + static_cast<size_t>(r0) * k_pad);
            const void* ptr_b = reinterpret_cast<const void*>(d_b_planes + static_cast<size_t>(c0) * k_pad);

            if (timing_out) ctx->api.cuEventRecord(ev2, st);
            cublasStatus_t st_cb = ctx->api.cublasGemmStridedBatchedEx(
                ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                cur_mp, cur_np, k_pad, &ialpha,
                ptr_a, CUDA_R_8I, k_pad, stride_a,
                ptr_b, CUDA_R_8I, k_pad, stride_b,
                &ibeta,
                reinterpret_cast<void*>(d_c_i32), CUDA_R_32I, cur_mp, stride_c,
                18, SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT
            );
            if (!ctx->check_cb(st_cb, "cublasGemmStridedBatchedEx(f64)")) return 0;

            if (timing_out) {
                ctx->api.cuEventRecord(ev3, st); ctx->api.cuEventSynchronize(ev3);
                float dt = 0.0f; ctx->api.cuEventElapsedTime(&dt, ev2, ev3); gemm_ms_acc += dt;
                ctx->api.cuEventRecord(ev2, st);
            }

            size_t plane_stride_c = static_cast<size_t>(stride_c);
            void* args_crt[] = {
                &d_c_i32, &cur_m, &cur_n, &cur_mp, &plane_stride_c,
                &r0, &c0, &d_emax_a, &d_emax_b, &s_bits,
                &alpha, &beta, &tri_mode, &d_c, &ldc
            };
            ctx->api.cuLaunchKernel(
                ctx->fn_f64_crt_18,
                (cur_m + 15) / 16, (cur_n + 15) / 16, 1,
                16, 16, 1, 0, st, args_crt, nullptr
            );
            if (timing_out) {
                ctx->api.cuEventRecord(ev3, st); ctx->api.cuEventSynchronize(ev3);
                float dt = 0.0f; ctx->api.cuEventElapsedTime(&dt, ev2, ev3); crt_ms_acc += dt;
            }
        }
    }

    if (do_sync) {
        if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "cuStreamSynchronize(f64)")) return 0;
    }

    if (timing_out) {
        float enc_ms = 0.0f;
        ctx->api.cuEventElapsedTime(&enc_ms, ev0, ev1);
        timing_out->encode_ms = enc_ms;
        timing_out->gemm_ms = gemm_ms_acc;
        timing_out->crt_ms = crt_ms_acc;
        timing_out->n_mod1 = 18;
        timing_out->n_mod2 = 0;
        timing_out->total_planes = 18;
        timing_out->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        ctx->api.cuEventDestroy(ev0); ctx->api.cuEventDestroy(ev1);
        ctx->api.cuEventDestroy(ev2); ctx->api.cuEventDestroy(ev3);
    }
    return 1;
}

int32_t sdpx_cuda_gemm_f64_dev(
    SdpxCudaCtx* ctx, char ta, char tb, int32_t m, int32_t n, int32_t k,
    double alpha, uint64_t d_a, int32_t lda, uint64_t d_b, int32_t ldb,
    double beta, uint64_t d_c, int32_t ldc, int32_t upper_only, SdpxCudaTiming* timing_out
) {
    if (!ctx) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));
    return run_gemm_f64_dev_impl(ctx, ta, tb, m, n, k, alpha, d_a, lda, d_b, ldb, beta, d_c, ldc, upper_only ? 1 : 0, true, timing_out);
}

int32_t sdpx_cuda_gemm_f64(
    SdpxCudaCtx* ctx, char ta, char tb, int32_t m, int32_t n, int32_t k,
    double alpha, const double* a, int32_t lda, const double* b, int32_t ldb,
    double beta, double* c, int32_t ldc, int32_t upper_only, SdpxCudaTiming* timing_out
) {
    if (!ctx) return 0;
    if (m <= 0 || n <= 0 || k <= 0) return 1;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));
    auto t0 = std::chrono::steady_clock::now();

    auto span_elems = [](int32_t rows, int32_t cols, int32_t ld) -> size_t {
        return (rows <= 0 || cols <= 0) ? 0 : (static_cast<size_t>(cols - 1) * static_cast<size_t>(ld) + static_cast<size_t>(rows));
    };
    bool ta_t = (ta == 'T' || ta == 't');
    bool tb_t = (tb == 'T' || tb == 't');
    size_t a_bytes = span_elems(ta_t ? k : m, ta_t ? m : k, lda) * sizeof(double);
    size_t b_bytes = span_elems(tb_t ? n : k, tb_t ? k : n, ldb) * sizeof(double);
    size_t c_bytes = span_elems(m, n, ldc) * sizeof(double);

    bool same_ab = (a == b && lda == ldb && a_bytes == b_bytes);
    if (!ctx->ensure_buf(ctx->dev_a_buf, a_bytes)) return 0;
    if (!same_ab && !ctx->ensure_buf(ctx->dev_b_buf, b_bytes)) return 0;
    if (!ctx->ensure_buf(ctx->dev_c_buf, c_bytes)) return 0;

    CUstream st = ctx->stream_compute;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_a_buf.ptr, a, a_bytes, st), "h2d(a)")) return 0;
    if (!same_ab && !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_b_buf.ptr, b, b_bytes, st), "h2d(b)")) return 0;
    if (beta != 0.0 && !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_c_buf.ptr, c, c_bytes, st), "h2d(c)")) return 0;
    ctx->api.cuStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();

    CUdeviceptr db_ptr = same_ab ? ctx->dev_a_buf.ptr : ctx->dev_b_buf.ptr;
    int32_t ok = run_gemm_f64_dev_impl(ctx, ta, tb, m, n, k, alpha, ctx->dev_a_buf.ptr, lda, db_ptr, ldb, beta, ctx->dev_c_buf.ptr, ldc, upper_only ? 1 : 0, true, timing_out);
    if (!ok) return 0;

    auto t2 = std::chrono::steady_clock::now();
    if (upper_only && beta == 0.0) {
        if (ctx->host_stage.size() < c_bytes) ctx->host_stage.resize(c_bytes);
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoH(ctx->host_stage.data(), ctx->dev_c_buf.ptr, c_bytes), "d2h(c_up)")) return 0;
        const double* src = reinterpret_cast<const double*>(ctx->host_stage.data());
        for (int32_t j = 0; j < n; ++j) {
            int32_t rows = std::min(j + 1, m);
            std::memcpy(c + static_cast<size_t>(j) * ldc, src + static_cast<size_t>(j) * ldc, static_cast<size_t>(rows) * sizeof(double));
        }
    } else {
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoH(c, ctx->dev_c_buf.ptr, c_bytes), "d2h(c)")) return 0;
    }
    auto t3 = std::chrono::steady_clock::now();

    if (timing_out) {
        timing_out->h2d_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing_out->d2h_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        timing_out->total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
    }
    return 1;
}

// ============================================================================
// PART B: Exact MPFR INT8-RNS + 2-Level 64-bit Super-Modulus CRT (ZERO per-call malloc!)
// ============================================================================

static int32_t run_mpfr_rns_product(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t m,
    int32_t n,
    int32_t m_pad,
    int32_t n_pad,
    int32_t k_pad,
    CUdeviceptr d_a_planes,
    CUdeviceptr d_b_planes,
    CUdeviceptr d_lo_a,
    CUdeviceptr d_lo_b,
    int32_t extra_exp,
    GpuPlanTables* plan,
    int32_t upper_only,
    int32_t packed_upper,
    CUdeviceptr d_c_out,
    int32_t ldc,
    SdpxCudaTiming* timing_out
) {
    auto& h = plan->host;
    bool is_syrk = (upper_only != 0) && (m == n);

    constexpr int32_t BATCH_M1 = 24;
    constexpr int32_t BATCH_M2 = 8; // 8 * 3 = 24 planes
    constexpr int32_t MAX_BATCH_PLANES = 24;

    int32_t block_m = m;
    int32_t block_n = n;
    if (is_syrk && m >= 512) {
        int32_t n_strips = (m >= 2048) ? 6 : 4;
        int32_t strip = align32((m + n_strips - 1) / n_strips);
        block_m = strip;
        block_n = strip;
    }

    constexpr size_t MAX_TILE_BYTES = 768ULL << 20;
    auto tile_bytes = [&](int32_t bm, int32_t bn) -> size_t {
        size_t bmp = align32(bm), bnp = align32(bn);
        size_t ci = static_cast<size_t>(MAX_BATCH_PLANES) * bmp * bnp * sizeof(int32_t);
        size_t rem = static_cast<size_t>(h.n_mod) * bm * bn * sizeof(uint16_t);
        size_t diff = (h.crt_limbs64 > 16) ? (static_cast<size_t>(h.crt_limbs64) * bm * bn * sizeof(uint64_t)) : 256;
        return ci + rem + diff + 4096;
    };
    while (tile_bytes(block_m, block_n) > MAX_TILE_BYTES) {
        if (block_n >= block_m && block_n > 128) block_n = align32((block_n + 1) / 2);
        else if (block_m > 128) block_m = align32((block_m + 1) / 2);
        else break;
    }

    int32_t bm_pad = align32(block_m);
    int32_t bn_pad = align32(block_n);
    size_t sz_c_i32 = static_cast<size_t>(MAX_BATCH_PLANES) * bm_pad * bn_pad * sizeof(int32_t);
    size_t sz_rem = static_cast<size_t>(h.n_mod) * block_m * block_n * sizeof(uint16_t);
    size_t sz_diff = (h.crt_limbs64 > 16) ? (static_cast<size_t>(h.crt_limbs64) * block_m * block_n * sizeof(uint64_t)) : 256;

    if (!ctx->tile_arena.ensure(ctx->api, sz_c_i32 + sz_rem + sz_diff + 4096, ctx->last_err)) return 0;
    ctx->tile_arena.reset();
    CUdeviceptr d_c_i32 = ctx->tile_arena.alloc(sz_c_i32);
    CUdeviceptr d_rem_u16 = ctx->tile_arena.alloc(sz_rem);
    CUdeviceptr d_diff64 = ctx->tile_arena.alloc(sz_diff);

    CUstream st = ctx->stream_compute;
    int32_t ialpha = 1, ibeta = 0;
    long long stride_a = static_cast<long long>(m_pad) * k_pad;
    long long stride_b = static_cast<long long>(n_pad) * k_pad;

    CUevent ev_a = nullptr, ev_b = nullptr;
    if (timing_out) {
        ctx->api.cuEventCreate(&ev_a, 0);
        ctx->api.cuEventCreate(&ev_b, 0);
    }
    float gemm_ms = 0.0f, crt_ms = 0.0f;

    bool ok = true;
    for (int32_t c0 = 0; c0 < n && ok; c0 += block_n) {
        int32_t cur_n = std::min(block_n, n - c0);
        int32_t cur_np = align32(cur_n);
        int32_t r_start = (is_syrk && upper_only < 0) ? c0 : 0;
        int32_t r_limit = (is_syrk && upper_only > 0) ? std::min(m, c0 + cur_n) : m;

        for (int32_t r0 = r_start; r0 < r_limit && ok; r0 += block_m) {
            int32_t cur_m = std::min(block_m, r_limit - r0);
            int32_t cur_mp = align32(cur_m);
            long long stride_c = static_cast<long long>(cur_mp) * cur_np;
            size_t plane_stride_c = static_cast<size_t>(stride_c);

            // 1. Stream 1-limb batches -> compact uint16_t residues
            for (int32_t q0 = 0; q0 < h.n1 && ok; q0 += BATCH_M1) {
                int32_t bmods = std::min(BATCH_M1, h.n1 - q0);
                size_t a_off = static_cast<size_t>(q0) * stride_a + static_cast<size_t>(r0) * k_pad;
                size_t b_off = static_cast<size_t>(q0) * stride_b + static_cast<size_t>(c0) * k_pad;

                if (timing_out) ctx->api.cuEventRecord(ev_a, st);
                cublasStatus_t cb = ctx->api.cublasGemmStridedBatchedEx(
                    ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cur_mp, cur_np, k_pad, &ialpha,
                    reinterpret_cast<const void*>(d_a_planes + a_off), CUDA_R_8I, k_pad, stride_a,
                    reinterpret_cast<const void*>(d_b_planes + b_off), CUDA_R_8I, k_pad, stride_b,
                    &ibeta,
                    reinterpret_cast<void*>(d_c_i32), CUDA_R_32I, cur_mp, stride_c,
                    bmods, SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT
                );
                if (!ctx->check_cb(cb, "igemm(mpfr 1-limb)")) { ok = false; break; }
                if (timing_out) {
                    ctx->api.cuEventRecord(ev_b, st); ctx->api.cuEventSynchronize(ev_b);
                    float dt = 0; ctx->api.cuEventElapsedTime(&dt, ev_a, ev_b); gemm_ms += dt;
                    ctx->api.cuEventRecord(ev_a, st);
                }

                int32_t is_two = 0;
                void* args_red[] = {
                    &d_c_i32, &cur_m, &cur_n, &cur_mp, &plane_stride_c,
                    &r0, &c0, &upper_only, &q0, &bmods, &is_two,
                    &plan->d_mods, &plan->d_barrett, &d_rem_u16
                };
                ctx->api.cuLaunchKernel(
                    ctx->fn_mpfr_reduce_u16,
                    (cur_m + 15) / 16, (cur_n + 15) / 16, 1,
                    16, 16, 1, 0, st, args_red, nullptr
                );
                if (timing_out) {
                    ctx->api.cuEventRecord(ev_b, st); ctx->api.cuEventSynchronize(ev_b);
                    float dt = 0; ctx->api.cuEventElapsedTime(&dt, ev_a, ev_b); crt_ms += dt;
                }
            }

            // 2. Stream 2-limb Karatsuba batches -> compact uint16_t residues
            for (int32_t j0 = 0; j0 < h.n2 && ok; j0 += BATCH_M2) {
                int32_t bmods = std::min(BATCH_M2, h.n2 - j0);
                int32_t bplanes = bmods * 3;
                int32_t p_start = h.n1 + j0 * 3;
                int32_t q_start = h.n1 + j0;
                size_t a_off = static_cast<size_t>(p_start) * stride_a + static_cast<size_t>(r0) * k_pad;
                size_t b_off = static_cast<size_t>(p_start) * stride_b + static_cast<size_t>(c0) * k_pad;

                if (timing_out) ctx->api.cuEventRecord(ev_a, st);
                cublasStatus_t cb = ctx->api.cublasGemmStridedBatchedEx(
                    ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cur_mp, cur_np, k_pad, &ialpha,
                    reinterpret_cast<const void*>(d_a_planes + a_off), CUDA_R_8I, k_pad, stride_a,
                    reinterpret_cast<const void*>(d_b_planes + b_off), CUDA_R_8I, k_pad, stride_b,
                    &ibeta,
                    reinterpret_cast<void*>(d_c_i32), CUDA_R_32I, cur_mp, stride_c,
                    bplanes, SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT
                );
                if (!ctx->check_cb(cb, "igemm(mpfr 2-limb)")) { ok = false; break; }
                if (timing_out) {
                    ctx->api.cuEventRecord(ev_b, st); ctx->api.cuEventSynchronize(ev_b);
                    float dt = 0; ctx->api.cuEventElapsedTime(&dt, ev_a, ev_b); gemm_ms += dt;
                    ctx->api.cuEventRecord(ev_a, st);
                }

                int32_t is_two = 1;
                void* args_red[] = {
                    &d_c_i32, &cur_m, &cur_n, &cur_mp, &plane_stride_c,
                    &r0, &c0, &upper_only, &q_start, &bmods, &is_two,
                    &plan->d_mods, &plan->d_barrett, &d_rem_u16
                };
                ctx->api.cuLaunchKernel(
                    ctx->fn_mpfr_reduce_u16,
                    (cur_m + 15) / 16, (cur_n + 15) / 16, 1,
                    16, 16, 1, 0, st, args_red, nullptr
                );
                if (timing_out) {
                    ctx->api.cuEventRecord(ev_b, st); ctx->api.cuEventSynchronize(ev_b);
                    float dt = 0; ctx->api.cuEventElapsedTime(&dt, ev_a, ev_b); crt_ms += dt;
                }
            }

            if (!ok) break;

            // 3. Single-pass 2-Level 64-bit Super-Modulus CRT -> direct MpFloat<N> pack!
            if (timing_out) ctx->api.cuEventRecord(ev_a, st);
            int32_t n_groups = h.n_groups;
            int32_t L64 = h.crt_limbs64;
            void* args_crt[] = {
                &d_rem_u16, &cur_m, &cur_n, &r0, &c0, &upper_only, &packed_upper,
                &n_limbs, &n_groups, &L64,
                &plan->d_mods, &plan->d_barrett,
                &plan->d_grp_start, &plan->d_grp_P, &plan->d_grp_P_inv,
                &plan->d_grp_qmul, &plan->d_grp_shift,
                &plan->d_sub_inv, &plan->d_sub_cq,
                &plan->d_super_cq64, &plan->d_m_limbs64,
                &d_lo_a, &d_lo_b, &extra_exp, &d_diff64, &d_c_out, &ldc
            };
            ctx->api.cuLaunchKernel(
                ctx->fn_mpfr_super_crt,
                (cur_m + 15) / 16, (cur_n + 15) / 16, 1,
                16, 16, 1, 0, st, args_crt, nullptr
            );
            if (timing_out) {
                ctx->api.cuEventRecord(ev_b, st); ctx->api.cuEventSynchronize(ev_b);
                float dt = 0; ctx->api.cuEventElapsedTime(&dt, ev_a, ev_b); crt_ms += dt;
            }
        }
    }

    if (ok && timing_out) ok = ctx->check_cu(ctx->api.cuStreamSynchronize(st), "cuStreamSynchronize(mpfr)");
    if (timing_out) {
        timing_out->gemm_ms = gemm_ms;
        timing_out->crt_ms = crt_ms;
        timing_out->n_mod1 = h.n1;
        timing_out->n_mod2 = h.n2;
        timing_out->total_planes = h.n_planes;
        ctx->api.cuEventDestroy(ev_a);
        ctx->api.cuEventDestroy(ev_b);
    }
    return ok ? 1 : 0;
}

static void launch_mpfr_encode(
    SdpxCudaCtx* ctx,
    CUdeviceptr d_raw,
    int32_t n_limbs,
    int32_t outer,
    int32_t k,
    int32_t ld,
    int32_t outer_pad,
    int32_t k_pad,
    int32_t k_contig,
    CUdeviceptr d_lo,
    CUdeviceptr d_k_shift,
    int32_t k_sign,
    GpuPlanTables* plan,
    CUdeviceptr d_planes
) {
    int32_t q_start = 0;
    int32_t n1 = plan->host.n1;
    int32_t n_mod = plan->host.n_mod;
    void* args[] = {
        &d_raw, &n_limbs, &outer, &k, &ld, &outer_pad, &k_pad, &k_contig,
        &d_lo, &d_k_shift, &k_sign, &q_start, &n_mod, &n1, &n_mod,
        &plan->d_mods, &plan->d_barrett, &plan->d_pow32_mod,
        &plan->d_pow2_tab, &plan->pow2_stride, &d_planes
    };
    if (k_contig) {
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_encode,
            (k_pad + 31) / 32, (outer_pad + 7) / 8, 1,
            32, 8, 1, 0, ctx->stream_compute, args, nullptr
        );
    } else {
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_encode,
            (k_pad + 15) / 16, (outer_pad + 15) / 16, 1,
            16, 16, 1, 0, ctx->stream_compute, args, nullptr
        );
    }
}

static int32_t rns14_choose_L(int32_t in_limbs, int32_t extra_guard_words) {
    // Base guard words: +2 (62 guard bits) for N <= 4 and N == 16 (free in 32/48/160 primes!),
    // +1 (30 guard bits) for 5..15 (fits N=8 in 80 primes!).
    int32_t base = (in_limbs <= 4 || in_limbs == 16) ? (2 * in_limbs + 2) : (2 * in_limbs + 1);
    return std::min<int32_t>(36, base + extra_guard_words);
}

static bool rns14_encode_chunk_dev(
    SdpxCudaCtx* ctx,
    Rns14Plan* plan,
    CUdeviceptr d_mat,
    int32_t in_limbs,
    int32_t outer,
    int32_t outer_pad,
    int32_t k0,
    int32_t kc,
    int32_t kc_pad,
    int32_t ld,
    int32_t k_contig,
    CUdeviceptr d_emax,
    CUdeviceptr d_k_shift,
    int32_t k_sign,
    CUdeviceptr d_X_bytes,
    CUdeviceptr d_neg,
    CUdeviceptr d_C_enc,
    CUdeviceptr d_planes
) {
    CUstream st = ctx->stream_compute;
    int32_t L = plan->L;
    int32_t NB_pad = plan->NB_pad;
    int32_t n_mod = plan->n_mod;
    int32_t E_cnt = outer_pad * kc_pad;

    {
        void* args[] = {
            &d_mat, &in_limbs, &L, &NB_pad,
            &outer, &outer_pad, &k0, &kc, &kc_pad, &ld, &k_contig,
            &d_emax, &d_k_shift, &k_sign,
            &d_X_bytes, &d_neg
        };
        CUfunction fn_al = (in_limbs <= 4 && L <= 12) ? ctx->fn_rns14_align_s12 : ctx->fn_rns14_align_chunk;
        ctx->api.cuLaunchKernel(
            fn_al,
            (kc_pad + 15) / 16, (outer_pad + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }

    int32_t alpha_i = 1, beta_i = 0;
    cublasStatus_t cb = ctx->api.cublasGemmEx(
        ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        2 * n_mod, E_cnt, NB_pad,
        &alpha_i,
        reinterpret_cast<const void*>(plan->d_T_both), CUDA_R_8I, NB_pad,
        reinterpret_cast<const void*>(d_X_bytes), CUDA_R_8I, NB_pad,
        &beta_i,
        reinterpret_cast<void*>(d_C_enc), CUDA_R_32I, 2 * n_mod,
        SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (!ctx->check_cb(cb, "rns14_encode(cublasGemmEx)")) return false;

    {
        void* args[] = {
            &d_C_enc, &d_neg, &n_mod, &E_cnt,
            &plan->d_mods, &plan->d_barrett, &plan->d_C1, &plan->d_C2,
            &d_planes
        };
        ctx->api.cuLaunchKernel(
            ctx->fn_rns14_finalize,
            (n_mod + 15) / 16, (E_cnt + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return true;
}

static bool rns14_crt_tile_dev(
    SdpxCudaCtx* ctx,
    Rns14Plan* plan,
    CUdeviceptr d_acc,
    int32_t cur_m,
    int32_t cur_n,
    int32_t r0,
    int32_t c0,
    int32_t tri_mode,
    int32_t packed_upper,
    int32_t out_limbs,
    CUdeviceptr d_emax_a,
    CUdeviceptr d_emax_b,
    CUdeviceptr d_Y_both,
    CUdeviceptr d_k_quot,
    CUdeviceptr d_Z_both,
    CUdeviceptr d_c_out,
    int32_t ldc
) {
    CUstream st = ctx->stream_compute;
    int32_t B = cur_m * cur_n;
    int32_t B_pad = align16(B);
    int32_t n_mod = plan->n_mod;
    int32_t E_bytes = plan->E_bytes;
    int32_t NBITS = plan->NBITS;

    {
        void* args[] = {
            &d_acc, &B, &B_pad, &n_mod,
            &plan->d_mods, &plan->d_barrett, &plan->d_inv, &plan->d_minv_d,
            &d_Y_both, &d_k_quot
        };
        ctx->api.cuLaunchKernel(
            ctx->fn_rns14_crt_pre,
            (B_pad + 127) / 128, 1, 1,
            128, 1, 1, 0, st, args, nullptr
        );
    }

    int32_t alpha_i = 1, beta_i = 0;
    cublasStatus_t cb = ctx->api.cublasGemmEx(
        ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        E_bytes, 2 * B_pad, n_mod,
        &alpha_i,
        reinterpret_cast<const void*>(plan->d_Ct), CUDA_R_8I, E_bytes,
        reinterpret_cast<const void*>(d_Y_both), CUDA_R_8I, n_mod,
        &beta_i,
        reinterpret_cast<void*>(d_Z_both), CUDA_R_32I, E_bytes,
        SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (!ctx->check_cb(cb, "rns14_crt(cublasGemmEx)")) return false;

    {
        void* args[] = {
            &d_Z_both, &d_k_quot, &cur_m, &cur_n, &r0, &c0, &tri_mode, &packed_upper,
            &out_limbs, &E_bytes, &NBITS, &plan->d_Md,
            &d_emax_a, &d_emax_b, &d_c_out, &ldc
        };
        CUfunction fn_crt = (out_limbs <= 4 && E_bytes <= 128) ? ctx->fn_rns14_crt_s32 : ctx->fn_rns14_crt_carry;
        ctx->api.cuLaunchKernel(
            fn_crt,
            (cur_m + 15) / 16, (cur_n + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return true;
}

// Unified 100% Tensor-Core RNS14 MPFR GEMM / SYRK (zero host sync, arbitrary spread, chunked int16 GramAcc).
static int32_t rns14_gemm_dev_impl(
    SdpxCudaCtx* ctx,
    int32_t in_limbs,
    int32_t out_limbs,
    char ta,
    char tb,
    int32_t m,
    int32_t n,
    int32_t k,
    CUdeviceptr d_a,
    int32_t lda,
    CUdeviceptr d_b,
    int32_t ldb,
    CUdeviceptr d_c,
    int32_t ldc,
    int32_t tri_mode,
    int32_t packed_upper,
    bool allow_k_equil,
    int32_t extra_guard_words,
    CUdeviceptr* d_bad_out
) {
    if (!ctx || in_limbs <= 0 || in_limbs > 16 || out_limbs <= 0 || out_limbs > 16) return 0;
    if (m <= 0 || n <= 0 || k <= 0) return 1;
    if (k > 131071) return 0;

    int32_t L = rns14_choose_L(in_limbs, extra_guard_words);
    Rns14Plan* plan = ctx->get_or_build_rns14_plan(L);
    if (!plan) return 0;

    CUstream st = ctx->stream_compute;
    bool ta_t = (ta == 'T' || ta == 't');
    bool tb_t = (tb == 'T' || tb == 't');
    bool same_ab = (d_a == d_b && lda == ldb && m == n && ta_t != tb_t);
    int32_t a_k_contig = ta_t ? 1 : 0;
    int32_t b_k_contig = tb_t ? 0 : 1;
    bool use_k_equil = (allow_k_equil && !same_ab && k >= 64);

    size_t scan_bytes = static_cast<size_t>(m + n + 8) * sizeof(int32_t) + 1024;
    if (use_k_equil) scan_bytes += static_cast<size_t>(3 * k + 16) * sizeof(int32_t) + 1024;
    if (!ctx->scan_arena.ensure(ctx->api, scan_bytes, ctx->last_err)) return 0;
    ctx->scan_arena.reset();
    CUdeviceptr d_emax_a = ctx->scan_arena.alloc(static_cast<size_t>(m) * sizeof(int32_t));
    CUdeviceptr d_emax_b = same_ab ? d_emax_a : ctx->scan_arena.alloc(static_cast<size_t>(n) * sizeof(int32_t));
    CUdeviceptr d_bad = ctx->scan_arena.alloc(sizeof(int32_t));
    CUdeviceptr d_k_shift = 0;
    ctx->api.cuMemsetD8Async(d_bad, 0, sizeof(int32_t), st);
    if (d_bad_out) *d_bad_out = d_bad;

    if (use_k_equil) {
        CUdeviceptr d_kmax_a = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        CUdeviceptr d_kmax_b = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        d_k_shift = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        void* args_ka[] = { &d_a, &in_limbs, &m, &k, &lda, &a_k_contig, &d_kmax_a };
        ctx->api.cuLaunchKernel(ctx->fn_rns14_scan_k_max, k, 1, 1, 256, 1, 1, 0, st, args_ka, nullptr);
        void* args_kb[] = { &d_b, &in_limbs, &n, &k, &ldb, &b_k_contig, &d_kmax_b };
        ctx->api.cuLaunchKernel(ctx->fn_rns14_scan_k_max, k, 1, 1, 256, 1, 1, 0, st, args_kb, nullptr);
        void* args_ks[] = { &d_kmax_a, &d_kmax_b, &k, &d_k_shift };
        ctx->api.cuLaunchKernel(ctx->fn_rns14_compute_k_shift, (k + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_ks, nullptr);
    }

    {
        int32_t s_a = use_k_equil ? -1 : 0;
        void* args_ea[] = { &d_a, &in_limbs, &m, &k, &lda, &a_k_contig, &d_k_shift, &s_a, &d_emax_a, &d_bad };
        ctx->api.cuLaunchKernel(ctx->fn_rns14_scan_max_exp, m, 1, 1, 256, 1, 1, 0, st, args_ea, nullptr);
        if (!same_ab) {
            int32_t s_b = use_k_equil ? 1 : 0;
            void* args_eb[] = { &d_b, &in_limbs, &n, &k, &ldb, &b_k_contig, &d_k_shift, &s_b, &d_emax_b, &d_bad };
            ctx->api.cuLaunchKernel(ctx->fn_rns14_scan_max_exp, n, 1, 1, 256, 1, 1, 0, st, args_eb, nullptr);
        }
    }

    int32_t n_mod = plan->n_mod;
    int32_t n_planes = 3 * n_mod;
    int32_t NB_pad = plan->NB_pad;
    int32_t E_bytes = plan->E_bytes;
    int32_t max_tile_elems = (in_limbs <= 4) ? 65536 : 32768;
    int32_t tile_dim = (in_limbs <= 4) ? 256 : 160;
    size_t elem_bytes = static_cast<size_t>(in_limbs) * 8 + 8;

    int32_t bm = m, bn = n;
    if (static_cast<int64_t>(m) * n > max_tile_elems) {
        bm = std::min(m, tile_dim);
        bn = std::min(n, tile_dim);
    }
    int32_t bm_pad = align32(bm);
    int32_t bn_pad = align32(bn);

    int32_t m_pad = align32(m), n_pad = align32(n);
    int32_t max_o_full = std::max(m_pad, n_pad);
    int32_t max_e_enc = static_cast<int32_t>((96ULL << 20) / (static_cast<size_t>(2 * n_mod) * sizeof(int32_t)));
    int32_t kc_full = std::min<int32_t>(k, std::min<int32_t>(4096, std::max<int32_t>(32, (max_e_enc / std::max(1, max_o_full)) & ~31)));
    bool single_k_full = (kc_full >= k);
    bool single_tile = (bm == m && bn == n);

    if (single_k_full || single_tile) {
        int32_t kc_max = single_k_full ? k : kc_full;
        int32_t kc_pad_max = align32(kc_max);
        int32_t max_E = max_o_full * kc_pad_max;

        size_t sz_X = static_cast<size_t>(NB_pad) * max_E;
        size_t sz_neg = static_cast<size_t>(max_E);
        size_t sz_Cenc = static_cast<size_t>(2 * n_mod) * max_E * sizeof(int32_t);
        size_t sz_Ap = static_cast<size_t>(n_planes) * m_pad * kc_pad_max;
        size_t sz_Bp = same_ab ? 0 : (static_cast<size_t>(n_planes) * n_pad * kc_pad_max);
        if (!ctx->arena.ensure(ctx->api, sz_X + sz_neg + sz_Cenc + sz_Ap + sz_Bp + 4096, ctx->last_err)) return 0;
        ctx->arena.reset();
        CUdeviceptr d_Ap = ctx->arena.alloc(sz_Ap);
        CUdeviceptr d_Bp = same_ab ? d_Ap : ctx->arena.alloc(sz_Bp);
        CUdeviceptr d_X = ctx->arena.alloc(sz_X);
        CUdeviceptr d_neg = ctx->arena.alloc(sz_neg);
        CUdeviceptr d_Cenc = ctx->arena.alloc(sz_Cenc);

        int32_t B_max = bm * bn;
        int32_t B_pad_max = align16(B_max);
        size_t sz_Ci32 = static_cast<size_t>(n_planes) * bm_pad * bn_pad * sizeof(int32_t);
        size_t sz_acc = static_cast<size_t>(n_mod) * B_max * sizeof(int16_t);
        size_t sz_Yb = static_cast<size_t>(n_mod) * 2 * B_pad_max;
        size_t sz_kq = static_cast<size_t>(B_max) * sizeof(int32_t);
        size_t sz_Zb = static_cast<size_t>(E_bytes) * 2 * B_pad_max * sizeof(int32_t);
        size_t sz_stage23 = std::max(sz_Ci32, sz_Yb + sz_kq + sz_Zb + 1024);
        if (!ctx->tile_arena.ensure(ctx->api, sz_acc + sz_stage23 + 4096, ctx->last_err)) return 0;
        ctx->tile_arena.reset();
        CUdeviceptr d_acc = ctx->tile_arena.alloc(sz_acc);
        size_t mark = ctx->tile_arena.offset;
        CUdeviceptr d_Ci32 = ctx->tile_arena.alloc(sz_Ci32);
        ctx->tile_arena.offset = mark;
        CUdeviceptr d_Yb = ctx->tile_arena.alloc(sz_Yb);
        CUdeviceptr d_kq = ctx->tile_arena.alloc(sz_kq);
        CUdeviceptr d_Zb = ctx->tile_arena.alloc(sz_Zb);

        int32_t alpha_i = 1, beta_i = 0;

        if (single_tile) {
            int32_t chunk_idx = 0;
            for (int32_t k0 = 0; k0 < k; k0 += kc_max, ++chunk_idx) {
                int32_t kc = std::min(kc_max, k - k0);
                int32_t kc_pad = align32(kc);
                if (!rns14_encode_chunk_dev(
                        ctx, plan, d_a, in_limbs, m, m_pad, k0, kc, kc_pad, lda, a_k_contig,
                        d_emax_a, d_k_shift, use_k_equil ? -1 : 0, d_X, d_neg, d_Cenc, d_Ap)) return 0;
                if (!same_ab) {
                    if (!rns14_encode_chunk_dev(
                            ctx, plan, d_b, in_limbs, n, n_pad, k0, kc, kc_pad, ldb, b_k_contig,
                            d_emax_b, d_k_shift, use_k_equil ? 1 : 0, d_X, d_neg, d_Cenc, d_Bp)) return 0;
                }
                long long stride_a = static_cast<long long>(m_pad) * kc_pad;
                long long stride_b = static_cast<long long>(n_pad) * kc_pad;
                long long stride_c = static_cast<long long>(m_pad) * n_pad;
                cublasStatus_t cb = ctx->api.cublasGemmStridedBatchedEx(
                    ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    m_pad, n_pad, kc_pad,
                    &alpha_i,
                    reinterpret_cast<const void*>(d_Ap), CUDA_R_8I, kc_pad, stride_a,
                    reinterpret_cast<const void*>(d_Bp), CUDA_R_8I, kc_pad, stride_b,
                    &beta_i,
                    reinterpret_cast<void*>(d_Ci32), CUDA_R_32I, m_pad, stride_c,
                    n_planes, SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                if (!ctx->check_cb(cb, "rns14_gemm(single_tile)")) return 0;

                int32_t is_first = (chunk_idx == 0) ? 1 : 0;
                int64_t ps_c = stride_c;
                void* args_acc[] = {
                    &d_Ci32, &m, &n, &m_pad, &ps_c, &n_mod, &is_first,
                    &plan->d_mods, &plan->d_barrett, &d_acc
                };
                ctx->api.cuLaunchKernel(
                    ctx->fn_rns14_accum_i16,
                    (m + 15) / 16, (n + 15) / 16, n_mod,
                    16, 16, 1, 0, st, args_acc, nullptr
                );
            }
            if (!rns14_crt_tile_dev(
                    ctx, plan, d_acc, m, n, 0, 0, tri_mode, packed_upper, out_limbs,
                    d_emax_a, d_emax_b, d_Yb, d_kq, d_Zb, d_c, ldc)) return 0;
        } else {
            int32_t kc_pad = align32(k);
            if (!rns14_encode_chunk_dev(
                    ctx, plan, d_a, in_limbs, m, m_pad, 0, k, kc_pad, lda, a_k_contig,
                    d_emax_a, d_k_shift, use_k_equil ? -1 : 0, d_X, d_neg, d_Cenc, d_Ap)) return 0;
            if (!same_ab) {
                if (!rns14_encode_chunk_dev(
                        ctx, plan, d_b, in_limbs, n, n_pad, 0, k, kc_pad, ldb, b_k_contig,
                        d_emax_b, d_k_shift, use_k_equil ? 1 : 0, d_X, d_neg, d_Cenc, d_Bp)) return 0;
            }
            long long stride_a = static_cast<long long>(m_pad) * kc_pad;
            long long stride_b = static_cast<long long>(n_pad) * kc_pad;
            for (int32_t c0 = 0; c0 < n; c0 += bn) {
                int32_t cur_n = std::min(bn, n - c0);
                int32_t cur_np = align32(cur_n);
                for (int32_t r0 = 0; r0 < m; r0 += bm) {
                    int32_t cur_m = std::min(bm, m - r0);
                    if (tri_mode > 0 && r0 > c0 + cur_n - 1) continue;
                    if (tri_mode < 0 && r0 + cur_m - 1 < c0) continue;
                    int32_t cur_mp = align32(cur_m);
                    long long stride_c = static_cast<long long>(cur_mp) * cur_np;
                    CUdeviceptr a_sub = d_Ap + static_cast<size_t>(r0) * kc_pad;
                    CUdeviceptr b_sub = d_Bp + static_cast<size_t>(c0) * kc_pad;
                    cublasStatus_t cb = ctx->api.cublasGemmStridedBatchedEx(
                        ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        cur_mp, cur_np, kc_pad,
                        &alpha_i,
                        reinterpret_cast<const void*>(a_sub), CUDA_R_8I, kc_pad, stride_a,
                        reinterpret_cast<const void*>(b_sub), CUDA_R_8I, kc_pad, stride_b,
                        &beta_i,
                        reinterpret_cast<void*>(d_Ci32), CUDA_R_32I, cur_mp, stride_c,
                        n_planes, SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                    if (!ctx->check_cb(cb, "rns14_gemm(tiled)")) return 0;

                    int32_t is_first = 1;
                    int64_t ps_c = stride_c;
                    void* args_acc[] = {
                        &d_Ci32, &cur_m, &cur_n, &cur_mp, &ps_c, &n_mod, &is_first,
                        &plan->d_mods, &plan->d_barrett, &d_acc
                    };
                    ctx->api.cuLaunchKernel(
                        ctx->fn_rns14_accum_i16,
                        (cur_m + 15) / 16, (cur_n + 15) / 16, n_mod,
                        16, 16, 1, 0, st, args_acc, nullptr
                    );
                    if (!rns14_crt_tile_dev(
                            ctx, plan, d_acc, cur_m, cur_n, r0, c0, tri_mode, packed_upper, out_limbs,
                            d_emax_a, d_emax_b, d_Yb, d_kq, d_Zb, d_c, ldc)) return 0;
                }
            }
        }
        return 1;
    }

    int32_t max_o_tile = std::max(bm_pad, bn_pad);
    int32_t kc_tile = std::min<int32_t>(k, std::min<int32_t>(4096, std::max<int32_t>(32, (max_e_enc / std::max(1, max_o_tile)) & ~31)));
    int32_t kc_pad_max = align32(kc_tile);
    int32_t max_E = max_o_tile * kc_pad_max;

    size_t sz_X = static_cast<size_t>(NB_pad) * max_E;
    size_t sz_neg = static_cast<size_t>(max_E);
    size_t sz_Cenc = static_cast<size_t>(2 * n_mod) * max_E * sizeof(int32_t);
    size_t sz_Ap = static_cast<size_t>(n_planes) * bm_pad * kc_pad_max;
    size_t sz_Bp = static_cast<size_t>(n_planes) * bn_pad * kc_pad_max;
    if (!ctx->arena.ensure(ctx->api, sz_X + sz_neg + sz_Cenc + sz_Ap + sz_Bp + 4096, ctx->last_err)) return 0;
    ctx->arena.reset();
    CUdeviceptr d_Ap = ctx->arena.alloc(sz_Ap);
    CUdeviceptr d_Bp = ctx->arena.alloc(sz_Bp);
    CUdeviceptr d_X = ctx->arena.alloc(sz_X);
    CUdeviceptr d_neg = ctx->arena.alloc(sz_neg);
    CUdeviceptr d_Cenc = ctx->arena.alloc(sz_Cenc);

    int32_t B_max = bm * bn;
    int32_t B_pad_max = align16(B_max);
    size_t sz_Ci32 = static_cast<size_t>(n_planes) * bm_pad * bn_pad * sizeof(int32_t);
    size_t sz_acc = static_cast<size_t>(n_mod) * B_max * sizeof(int16_t);
    size_t sz_Yb = static_cast<size_t>(n_mod) * 2 * B_pad_max;
    size_t sz_kq = static_cast<size_t>(B_max) * sizeof(int32_t);
    size_t sz_Zb = static_cast<size_t>(E_bytes) * 2 * B_pad_max * sizeof(int32_t);
    size_t sz_stage23 = std::max(sz_Ci32, sz_Yb + sz_kq + sz_Zb + 1024);
    if (!ctx->tile_arena.ensure(ctx->api, sz_acc + sz_stage23 + 4096, ctx->last_err)) return 0;
    ctx->tile_arena.reset();
    CUdeviceptr d_acc = ctx->tile_arena.alloc(sz_acc);
    size_t mark = ctx->tile_arena.offset;
    CUdeviceptr d_Ci32 = ctx->tile_arena.alloc(sz_Ci32);
    ctx->tile_arena.offset = mark;
    CUdeviceptr d_Yb = ctx->tile_arena.alloc(sz_Yb);
    CUdeviceptr d_kq = ctx->tile_arena.alloc(sz_kq);
    CUdeviceptr d_Zb = ctx->tile_arena.alloc(sz_Zb);

    int32_t alpha_i = 1, beta_i = 0;
    for (int32_t c0 = 0; c0 < n; c0 += bn) {
        int32_t cur_n = std::min(bn, n - c0);
        int32_t cur_np = align32(cur_n);
        CUdeviceptr d_b_tile = d_b + (b_k_contig ? (static_cast<size_t>(c0) * ldb) : static_cast<size_t>(c0)) * elem_bytes;
        CUdeviceptr d_eb_tile = d_emax_b + static_cast<size_t>(c0) * sizeof(int32_t);
        for (int32_t r0 = 0; r0 < m; r0 += bm) {
            int32_t cur_m = std::min(bm, m - r0);
            if (tri_mode > 0 && r0 > c0 + cur_n - 1) continue;
            if (tri_mode < 0 && r0 + cur_m - 1 < c0) continue;
            int32_t cur_mp = align32(cur_m);
            CUdeviceptr d_a_tile = d_a + (a_k_contig ? (static_cast<size_t>(r0) * lda) : static_cast<size_t>(r0)) * elem_bytes;
            CUdeviceptr d_ea_tile = d_emax_a + static_cast<size_t>(r0) * sizeof(int32_t);
            bool diag_same = (same_ab && r0 == c0 && cur_m == cur_n);

            int32_t chunk_idx = 0;
            for (int32_t k0 = 0; k0 < k; k0 += kc_tile, ++chunk_idx) {
                int32_t kc = std::min(kc_tile, k - k0);
                int32_t kc_pad = align32(kc);
                if (!rns14_encode_chunk_dev(
                        ctx, plan, d_a_tile, in_limbs, cur_m, cur_mp, k0, kc, kc_pad, lda, a_k_contig,
                        d_ea_tile, d_k_shift, use_k_equil ? -1 : 0, d_X, d_neg, d_Cenc, d_Ap)) return 0;
                CUdeviceptr use_Bp = diag_same ? d_Ap : d_Bp;
                if (!diag_same) {
                    if (!rns14_encode_chunk_dev(
                            ctx, plan, d_b_tile, in_limbs, cur_n, cur_np, k0, kc, kc_pad, ldb, b_k_contig,
                            d_eb_tile, d_k_shift, use_k_equil ? 1 : 0, d_X, d_neg, d_Cenc, d_Bp)) return 0;
                }
                long long stride_a = static_cast<long long>(cur_mp) * kc_pad;
                long long stride_b = static_cast<long long>(cur_np) * kc_pad;
                long long stride_c = static_cast<long long>(cur_mp) * cur_np;
                cublasStatus_t cb = ctx->api.cublasGemmStridedBatchedEx(
                    ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cur_mp, cur_np, kc_pad,
                    &alpha_i,
                    reinterpret_cast<const void*>(d_Ap), CUDA_R_8I, kc_pad, stride_a,
                    reinterpret_cast<const void*>(use_Bp), CUDA_R_8I, kc_pad, stride_b,
                    &beta_i,
                    reinterpret_cast<void*>(d_Ci32), CUDA_R_32I, cur_mp, stride_c,
                    n_planes, SDPX_CUBLAS_COMPUTE_32I, SDPX_CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                if (!ctx->check_cb(cb, "rns14_gemm(large)")) return 0;

                int32_t is_first = (chunk_idx == 0) ? 1 : 0;
                int64_t ps_c = stride_c;
                void* args_acc[] = {
                    &d_Ci32, &cur_m, &cur_n, &cur_mp, &ps_c, &n_mod, &is_first,
                    &plan->d_mods, &plan->d_barrett, &d_acc
                };
                ctx->api.cuLaunchKernel(
                    ctx->fn_rns14_accum_i16,
                    (cur_m + 15) / 16, (cur_n + 15) / 16, n_mod,
                    16, 16, 1, 0, st, args_acc, nullptr
                );
            }
            if (!rns14_crt_tile_dev(
                    ctx, plan, d_acc, cur_m, cur_n, r0, c0, tri_mode, packed_upper, out_limbs,
                    d_emax_a, d_emax_b, d_Yb, d_kq, d_Zb, d_c, ldc)) return 0;
        }
    }
    return 1;
}

int32_t sdpx_cuda_gemm_mpfr(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    char ta,
    char tb,
    int32_t m,
    int32_t n,
    int32_t k,
    const void* a,
    int32_t lda,
    const void* b,
    int32_t ldb,
    void* c,
    int32_t ldc,
    int32_t upper_only,
    int32_t packed_upper,
    SdpxCudaResidueCache* cache_b,
    uint64_t cache_b_hash,
    SdpxCudaTiming* timing_out
) {
    if (!ctx || n_limbs <= 0 || n_limbs > 32) return 0;
    if (m <= 0 || n <= 0 || k <= 0) return 1;
    if (k > 131071) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));

    auto t0 = std::chrono::steady_clock::now();
    size_t elem_bytes = static_cast<size_t>(n_limbs) * 8 + 8;
    auto span_elems = [](int32_t rows, int32_t cols, int32_t ld) -> size_t {
        return (rows <= 0 || cols <= 0) ? 0 : (static_cast<size_t>(cols - 1) * static_cast<size_t>(ld) + static_cast<size_t>(rows));
    };
    bool ta_t = (ta == 'T' || ta == 't');
    bool tb_t = (tb == 'T' || tb == 't');
    bool same_ab = (a == b && lda == ldb && m == n && ta_t != tb_t);
    int32_t b_k_contig = tb_t ? 0 : 1;

    size_t a_bytes = span_elems(ta_t ? k : m, ta_t ? m : k, lda) * elem_bytes;
    size_t b_bytes = span_elems(tb_t ? n : k, tb_t ? k : n, ldb) * elem_bytes;
    bool unpack_sq_upper = (upper_only != 0 && packed_upper == 0 && m == n);
    bool unpack_rect_upper = (upper_only != 0 && packed_upper == 0 && m != n);
    int32_t gpu_packed = (packed_upper != 0 || unpack_sq_upper) ? 1 : 0;
    size_t c_elems = gpu_packed ? (static_cast<size_t>(n) * (n + 1) / 2) : span_elems(m, n, ldc);
    size_t c_bytes = c_elems * elem_bytes;

    // Fast path: 100% Tensor-Core RNS14 Engine for all n_limbs <= 16 (zero host sync, zero spread explosion!)
    if (n_limbs <= 16) {
        CUstream st = ctx->stream_compute;
        bool raw_cache_hit = (cache_b != nullptr && cache_b_hash != 0 && cache_b->d_planes != 0 &&
                              cache_b->cached_n1 == -14 && cache_b->content_hash == cache_b_hash &&
                              cache_b->n_limbs == n_limbs && cache_b->outer == n &&
                              cache_b->k == k && cache_b->k_contig == b_k_contig &&
                              cache_b->planes_bytes == b_bytes);
        if (!ctx->ensure_buf(ctx->dev_a_buf, a_bytes)) return 0;
        if (!ctx->ensure_buf(ctx->dev_c_buf, c_bytes)) return 0;

        CUdeviceptr d_b_use = ctx->dev_a_buf.ptr;
        if (!same_ab) {
            if (raw_cache_hit) {
                d_b_use = cache_b->d_planes;
            } else if (cache_b != nullptr && cache_b_hash != 0) {
                sdpx_cuda_cache_clear(cache_b);
                if (ctx->api.cuMemAlloc(&cache_b->d_planes, b_bytes) == CUDA_SUCCESS) {
                    if (!ctx->h2d_pinned_stream(cache_b->d_planes, b, b_bytes, st, "h2d(rns14_cache_b)")) {
                        sdpx_cuda_cache_clear(cache_b);
                        return 0;
                    }
                    cache_b->owner = ctx;
                    cache_b->planes_bytes = b_bytes;
                    cache_b->n_limbs = n_limbs;
                    cache_b->outer = n;
                    cache_b->k = k;
                    cache_b->k_contig = b_k_contig;
                    cache_b->cached_n1 = -14;
                    cache_b->content_hash = cache_b_hash;
                    d_b_use = cache_b->d_planes;
                } else {
                    if (!ctx->ensure_buf(ctx->dev_b_buf, b_bytes)) return 0;
                    if (!ctx->h2d_pinned_stream(ctx->dev_b_buf.ptr, b, b_bytes, st, "h2d(rns14_b)")) return 0;
                    d_b_use = ctx->dev_b_buf.ptr;
                }
            } else {
                if (!ctx->ensure_buf(ctx->dev_b_buf, b_bytes)) return 0;
                if (!ctx->h2d_pinned_stream(ctx->dev_b_buf.ptr, b, b_bytes, st, "h2d(rns14_b)")) return 0;
                d_b_use = ctx->dev_b_buf.ptr;
            }
        }
        if (!ctx->h2d_pinned_stream(ctx->dev_a_buf.ptr, a, a_bytes, st, "h2d(rns14_a)")) return 0;

        CUdeviceptr d_bad = 0;
        int32_t ok = rns14_gemm_dev_impl(
            ctx, n_limbs, n_limbs, ta, tb, m, n, k,
            ctx->dev_a_buf.ptr, lda, d_b_use, ldb,
            ctx->dev_c_buf.ptr, ldc,
            upper_only ? 1 : 0, gpu_packed, true, 0, &d_bad
        );
        if (!ok) return 0;

        int32_t h_bad = 0;
        if (d_bad) ctx->api.cuMemcpyDtoHAsync(&h_bad, d_bad, sizeof(int32_t), st);
        if (unpack_sq_upper) {
            uint8_t* stage = ctx->ensure_stage(c_bytes);
            if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, ctx->dev_c_buf.ptr, c_bytes, st), "d2h(rns14_up)")) return 0;
            if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "sync(rns14_up)")) return 0;
            if (h_bad != 0) return 0;
            uint8_t* dst = static_cast<uint8_t*>(c);
            size_t off = 0;
            for (int32_t j = 0; j < n; ++j) {
                size_t col_bytes = static_cast<size_t>(j + 1) * elem_bytes;
                std::memcpy(dst + static_cast<size_t>(j) * ldc * elem_bytes, stage + off, col_bytes);
                off += col_bytes;
            }
        } else if (unpack_rect_upper) {
            uint8_t* stage = ctx->ensure_stage(c_bytes);
            if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, ctx->dev_c_buf.ptr, c_bytes, st), "d2h(rns14_rup)")) return 0;
            if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "sync(rns14_rup)")) return 0;
            if (h_bad != 0) return 0;
            uint8_t* dst = static_cast<uint8_t*>(c);
            for (int32_t j = 0; j < n; ++j) {
                int32_t rows = std::min(j + 1, m);
                std::memcpy(dst + static_cast<size_t>(j) * ldc * elem_bytes,
                            stage + static_cast<size_t>(j) * ldc * elem_bytes,
                            static_cast<size_t>(rows) * elem_bytes);
            }
        } else {
            if (!ctx->d2h_pinned_sync(c, ctx->dev_c_buf.ptr, c_bytes, st, "d2h(rns14_c)")) return 0;
            if (h_bad != 0) return 0;
        }
        if (timing_out) {
            auto t4 = std::chrono::steady_clock::now();
            timing_out->total_ms = std::chrono::duration<double, std::milli>(t4 - t0).count();
        }
        return 1;
    }

    bool cache_hit_b = (cache_b != nullptr && cache_b_hash != 0 && cache_b->d_planes != 0 &&
                        cache_b->content_hash == cache_b_hash && cache_b->n_limbs == n_limbs &&
                        cache_b->outer == n && cache_b->k == k && cache_b->k_contig == b_k_contig);

    if (!ctx->ensure_buf(ctx->dev_a_buf, a_bytes)) return 0;
    if (!same_ab && !cache_hit_b && !ctx->ensure_buf(ctx->dev_b_buf, b_bytes)) return 0;
    if (!ctx->ensure_buf(ctx->dev_c_buf, c_bytes)) return 0;

    CUstream st = ctx->stream_compute;
    size_t b_need = (!same_ab && !cache_hit_b) ? b_bytes : 0;
    size_t ab_off = align_up(a_bytes, 64);
    size_t ab_total = ab_off + b_need;
    if (ab_total >= (128ULL << 10) && ab_total <= (256ULL << 20) && ctx->api.cuMemAllocHost) {
        uint8_t* stage = ctx->ensure_stage(ab_total);
        if (ctx->pinned_stage && stage == static_cast<uint8_t*>(ctx->pinned_stage)) {
            std::memcpy(stage, a, a_bytes);
            if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_a_buf.ptr, stage, a_bytes, st), "h2d(mpfr_a)")) return 0;
            if (b_need > 0) {
                std::memcpy(stage + ab_off, b, b_bytes);
                if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_b_buf.ptr, stage + ab_off, b_bytes, st), "h2d(mpfr_b)")) return 0;
            }
        } else {
            if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_a_buf.ptr, a, a_bytes, st), "h2d(mpfr_a)")) return 0;
            if (b_need > 0 && !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_b_buf.ptr, b, b_bytes, st), "h2d(mpfr_b)")) return 0;
        }
    } else {
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_a_buf.ptr, a, a_bytes, st), "h2d(mpfr_a)")) return 0;
        if (b_need > 0 && !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_b_buf.ptr, b, b_bytes, st), "h2d(mpfr_b)")) return 0;
    }
    if (timing_out) ctx->api.cuStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();

    bool can_k_equil = (!same_ab && cache_b == nullptr && k >= 16);
    size_t scan_bytes = static_cast<size_t>(2 * m + 2 * n + 16) * sizeof(int32_t) + 1024;
    if (can_k_equil) {
        scan_bytes += static_cast<size_t>(5 * k + 2 * m + 2 * n + 16) * sizeof(int32_t) + 2048;
    }
    if (!ctx->scan_arena.ensure(ctx->api, scan_bytes, ctx->last_err)) return 0;
    ctx->scan_arena.reset();
    CUdeviceptr d_lo_a = ctx->scan_arena.alloc(static_cast<size_t>(m) * sizeof(int32_t));
    CUdeviceptr d_hi_a = ctx->scan_arena.alloc(static_cast<size_t>(m) * sizeof(int32_t));
    CUdeviceptr d_lo_b = ctx->scan_arena.alloc(static_cast<size_t>(n) * sizeof(int32_t));
    CUdeviceptr d_hi_b = ctx->scan_arena.alloc(static_cast<size_t>(n) * sizeof(int32_t));
    CUdeviceptr d_bad = ctx->scan_arena.alloc(sizeof(int32_t));
    CUdeviceptr d_k_lo_a = 0, d_k_hi_a = 0, d_k_lo_b = 0, d_k_hi_b = 0, d_k_shift = 0;
    CUdeviceptr d_lo_a2 = 0, d_hi_a2 = 0, d_lo_b2 = 0, d_hi_b2 = 0;
    if (can_k_equil) {
        d_k_lo_a = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        d_k_hi_a = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        d_k_lo_b = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        d_k_hi_b = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        d_k_shift = ctx->scan_arena.alloc(static_cast<size_t>(k) * sizeof(int32_t));
        d_lo_a2 = ctx->scan_arena.alloc(static_cast<size_t>(m) * sizeof(int32_t));
        d_hi_a2 = ctx->scan_arena.alloc(static_cast<size_t>(m) * sizeof(int32_t));
        d_lo_b2 = ctx->scan_arena.alloc(static_cast<size_t>(n) * sizeof(int32_t));
        d_hi_b2 = ctx->scan_arena.alloc(static_cast<size_t>(n) * sizeof(int32_t));
    }
    int32_t zero_i = 0;
    CUdeviceptr null_ks = 0;
    ctx->api.cuMemcpyHtoDAsync(d_bad, &zero_i, sizeof(int32_t), st);

    int32_t a_k_contig = ta_t ? 1 : 0;
    void* args_sa[] = { &ctx->dev_a_buf.ptr, &n_limbs, &m, &k, &lda, &a_k_contig, &null_ks, &zero_i, &d_lo_a, &d_hi_a, &d_bad };
    ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, m, 1, 1, 256, 1, 1, 0, st, args_sa, nullptr);

    if (!same_ab && !cache_hit_b) {
        void* args_sb[] = { &ctx->dev_b_buf.ptr, &n_limbs, &n, &k, &ldb, &b_k_contig, &null_ks, &zero_i, &d_lo_b, &d_hi_b, &d_bad };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, n, 1, 1, 256, 1, 1, 0, st, args_sb, nullptr);
    }

    if ((int32_t)ctx->h_lo_a.size() < m) { ctx->h_lo_a.resize(m); ctx->h_hi_a.resize(m); }
    if ((int32_t)ctx->h_lo_b.size() < n) { ctx->h_lo_b.resize(n); ctx->h_hi_b.resize(n); }
    auto& h_lo_a = ctx->h_lo_a; auto& h_hi_a = ctx->h_hi_a;
    auto& h_lo_b = ctx->h_lo_b; auto& h_hi_b = ctx->h_hi_b;
    int32_t h_bad = 0;
    ctx->api.cuMemcpyDtoHAsync(h_lo_a.data(), d_lo_a, m * sizeof(int32_t), st);
    ctx->api.cuMemcpyDtoHAsync(h_hi_a.data(), d_hi_a, m * sizeof(int32_t), st);
    if (!same_ab && !cache_hit_b) {
        ctx->api.cuMemcpyDtoHAsync(h_lo_b.data(), d_lo_b, n * sizeof(int32_t), st);
        ctx->api.cuMemcpyDtoHAsync(h_hi_b.data(), d_hi_b, n * sizeof(int32_t), st);
    }
    ctx->api.cuMemcpyDtoHAsync(&h_bad, d_bad, sizeof(int32_t), st);
    ctx->api.cuStreamSynchronize(st);

    if (h_bad != 0) { ctx->last_err = "non-finite MpFloat input"; return 0; }

    int32_t spread_a = 0;
    for (int32_t i = 0; i < m; ++i) {
        if (h_lo_a[i] != 0x7FFFFFFF) spread_a = std::max(spread_a, h_hi_a[i] - h_lo_a[i]);
    }
    int32_t spread_b = 0;
    if (same_ab) spread_b = spread_a;
    else if (cache_hit_b) spread_b = cache_b->max_spread;
    else {
        for (int32_t j = 0; j < n; ++j) {
            if (h_lo_b[j] != 0x7FFFFFFF) spread_b = std::max(spread_b, h_hi_b[j] - h_lo_b[j]);
        }
    }

    // Phase 2A: Exact power-of-2 k-equilibration when opposing row/col scales inflate spread!
    CUdeviceptr active_ks = 0;
    CUdeviceptr active_lo_a = d_lo_a;
    CUdeviceptr active_lo_b = d_lo_b;
    if (can_k_equil && (spread_a + spread_b) > 96) {
        void* args_ka[] = { &ctx->dev_a_buf.ptr, &n_limbs, &m, &k, &lda, &a_k_contig, &d_k_lo_a, &d_k_hi_a };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_k_bounds, k, 1, 1, 256, 1, 1, 0, st, args_ka, nullptr);
        void* args_kb[] = { &ctx->dev_b_buf.ptr, &n_limbs, &n, &k, &ldb, &b_k_contig, &d_k_lo_b, &d_k_hi_b };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_k_bounds, k, 1, 1, 256, 1, 1, 0, st, args_kb, nullptr);
        void* args_ks[] = { &d_k_lo_a, &d_k_hi_a, &d_k_lo_b, &d_k_hi_b, &k, &d_k_shift };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_compute_k_shift, (k + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_ks, nullptr);

        int32_t s_neg = -1, s_pos = 1;
        void* args_sa2[] = { &ctx->dev_a_buf.ptr, &n_limbs, &m, &k, &lda, &a_k_contig, &d_k_shift, &s_neg, &d_lo_a2, &d_hi_a2, &d_bad };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, m, 1, 1, 256, 1, 1, 0, st, args_sa2, nullptr);
        void* args_sb2[] = { &ctx->dev_b_buf.ptr, &n_limbs, &n, &k, &ldb, &b_k_contig, &d_k_shift, &s_pos, &d_lo_b2, &d_hi_b2, &d_bad };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, n, 1, 1, 256, 1, 1, 0, st, args_sb2, nullptr);

        if ((int32_t)ctx->h_lo_a2.size() < m) { ctx->h_lo_a2.resize(m); ctx->h_hi_a2.resize(m); }
        if ((int32_t)ctx->h_lo_b2.size() < n) { ctx->h_lo_b2.resize(n); ctx->h_hi_b2.resize(n); }
        ctx->api.cuMemcpyDtoHAsync(ctx->h_lo_a2.data(), d_lo_a2, m * sizeof(int32_t), st);
        ctx->api.cuMemcpyDtoHAsync(ctx->h_hi_a2.data(), d_hi_a2, m * sizeof(int32_t), st);
        ctx->api.cuMemcpyDtoHAsync(ctx->h_lo_b2.data(), d_lo_b2, n * sizeof(int32_t), st);
        ctx->api.cuMemcpyDtoHAsync(ctx->h_hi_b2.data(), d_hi_b2, n * sizeof(int32_t), st);
        ctx->api.cuStreamSynchronize(st);

        int32_t sp_a2 = 0, sp_b2 = 0;
        for (int32_t i = 0; i < m; ++i) {
            if (ctx->h_lo_a2[i] != 0x7FFFFFFF) sp_a2 = std::max(sp_a2, ctx->h_hi_a2[i] - ctx->h_lo_a2[i]);
        }
        for (int32_t j = 0; j < n; ++j) {
            if (ctx->h_lo_b2[j] != 0x7FFFFFFF) sp_b2 = std::max(sp_b2, ctx->h_hi_b2[j] - ctx->h_lo_b2[j]);
        }
        if (sp_a2 <= 2048 && sp_b2 <= 2048 && (sp_a2 + sp_b2) < (spread_a + spread_b)) {
            spread_a = sp_a2;
            spread_b = sp_b2;
            active_ks = d_k_shift;
            active_lo_a = d_lo_a2;
            active_lo_b = d_lo_b2;
        }
    }
    if (spread_a > 2048 || spread_b > 2048) { ctx->last_err = "exponent spread > 2048"; return 0; }
    if (same_ab && spread_a > 512 && m < 256) { ctx->last_err = "high-spread narrow SYRK better on bucketed CPU"; return 0; }

    double needed_bits = 2.0 * (64 * n_limbs) + static_cast<double>(spread_a + spread_b) +
                         std::log2(static_cast<double>(std::max(1, k))) + 3.0;
    int n1 = 0, n2 = 0;
    select_moduli_for_bits(needed_bits, n1, n2);
    GpuPlanTables* plan = ctx->get_or_build_plan(n1, n2);
    if (!plan || plan->host.n_groups > 80) return 0;

    int32_t m_pad = align32(m), n_pad = align32(n), k_pad = align32(k);
    int32_t n_planes = plan->host.n_planes;

    bool use_cached_b = false;
    if (cache_b != nullptr && cache_b_hash != 0 && !same_ab) {
        if (cache_hit_b && cache_b->cached_n1 >= n1 && cache_b->cached_n2 >= n2 &&
            (n2 == 0 || cache_b->cached_n1 == n1)) {
            use_cached_b = true;
        } else {
            if (cache_hit_b) {
                if (!ctx->ensure_buf(ctx->dev_b_buf, b_bytes)) return 0;
                ctx->api.cuMemcpyHtoD(ctx->dev_b_buf.ptr, b, b_bytes);
                void* args_sb[] = { &ctx->dev_b_buf.ptr, &n_limbs, &n, &k, &ldb, &b_k_contig, &null_ks, &zero_i, &d_lo_b, &d_hi_b, &d_bad };
                ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, n, 1, 1, 256, 1, 1, 0, st, args_sb, nullptr);
                ctx->api.cuStreamSynchronize(st);
            }
            sdpx_cuda_cache_clear(cache_b);
            size_t b_plane_bytes = static_cast<size_t>(n_planes) * n_pad * k_pad;
            if (ctx->api.cuMemAlloc(&cache_b->d_planes, b_plane_bytes) == CUDA_SUCCESS &&
                ctx->api.cuMemAlloc(&cache_b->d_lo, n * sizeof(int32_t)) == CUDA_SUCCESS) {
                ctx->api.cuMemcpyDtoDAsync(cache_b->d_lo, d_lo_b, n * sizeof(int32_t), st);
                launch_mpfr_encode(ctx, ctx->dev_b_buf.ptr, n_limbs, n, k, ldb, n_pad, k_pad, b_k_contig, cache_b->d_lo, 0, 0, plan, cache_b->d_planes);
                cache_b->owner = ctx; cache_b->planes_bytes = b_plane_bytes;
                cache_b->n_limbs = n_limbs; cache_b->outer = n; cache_b->k = k;
                cache_b->outer_pad = n_pad; cache_b->k_pad = k_pad;
                cache_b->cached_n1 = n1; cache_b->cached_n2 = n2;
                cache_b->max_spread = spread_b; cache_b->k_contig = b_k_contig;
                cache_b->content_hash = cache_b_hash;
                use_cached_b = true;
            } else {
                sdpx_cuda_cache_clear(cache_b);
            }
        }
    }

    size_t sz_a_planes = static_cast<size_t>(n_planes) * m_pad * k_pad;
    size_t sz_b_planes = (same_ab || use_cached_b) ? 0 : (static_cast<size_t>(n_planes) * n_pad * k_pad);
    if (!ctx->arena.ensure(ctx->api, sz_a_planes + sz_b_planes + 1024, ctx->last_err)) return 0;
    ctx->arena.reset();
    CUdeviceptr d_a_planes = ctx->arena.alloc(sz_a_planes);
    CUdeviceptr d_b_planes = same_ab ? d_a_planes
                           : (use_cached_b ? cache_b->d_planes : ctx->arena.alloc(sz_b_planes));
    CUdeviceptr use_lo_b = same_ab ? active_lo_a : (use_cached_b ? cache_b->d_lo : active_lo_b);

    launch_mpfr_encode(ctx, ctx->dev_a_buf.ptr, n_limbs, m, k, lda, m_pad, k_pad, a_k_contig, active_lo_a, active_ks, active_ks ? -1 : 0, plan, d_a_planes);
    if (!same_ab && !use_cached_b) {
        launch_mpfr_encode(ctx, ctx->dev_b_buf.ptr, n_limbs, n, k, ldb, n_pad, k_pad, b_k_contig, active_lo_b, active_ks, active_ks ? 1 : 0, plan, d_b_planes);
    }
    if (timing_out) ctx->api.cuStreamSynchronize(st);
    auto t2 = std::chrono::steady_clock::now();

    int32_t ok = run_mpfr_rns_product(
        ctx, n_limbs, m, n, m_pad, n_pad, k_pad,
        d_a_planes, d_b_planes, active_lo_a, use_lo_b, 0,
        plan, upper_only, gpu_packed, ctx->dev_c_buf.ptr, ldc, timing_out
    );
    if (!ok) return 0;

    auto t3 = std::chrono::steady_clock::now();
    if (unpack_sq_upper) {
        uint8_t* stage = ctx->ensure_stage(c_bytes);
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, ctx->dev_c_buf.ptr, c_bytes, st), "d2h(mpfr_up)")) return 0;
        if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "sync(mpfr_up)")) return 0;
        uint8_t* dst = static_cast<uint8_t*>(c);
        size_t off = 0;
        for (int32_t j = 0; j < n; ++j) {
            size_t col_bytes = static_cast<size_t>(j + 1) * elem_bytes;
            std::memcpy(dst + static_cast<size_t>(j) * ldc * elem_bytes, stage + off, col_bytes);
            off += col_bytes;
        }
    } else if (unpack_rect_upper) {
        uint8_t* stage = ctx->ensure_stage(c_bytes);
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, ctx->dev_c_buf.ptr, c_bytes, st), "d2h(mpfr_rup)")) return 0;
        if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "sync(mpfr_rup)")) return 0;
        uint8_t* dst = static_cast<uint8_t*>(c);
        for (int32_t j = 0; j < n; ++j) {
            int32_t rows = std::min(j + 1, m);
            std::memcpy(dst + static_cast<size_t>(j) * ldc * elem_bytes,
                        stage + static_cast<size_t>(j) * ldc * elem_bytes,
                        static_cast<size_t>(rows) * elem_bytes);
        }
    } else {
        if (!ctx->d2h_pinned_sync(c, ctx->dev_c_buf.ptr, c_bytes, st, "d2h(mpfr_c)")) return 0;
    }
    auto t4 = std::chrono::steady_clock::now();

    if (timing_out) {
        timing_out->h2d_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing_out->encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing_out->d2h_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
        timing_out->total_ms = std::chrono::duration<double, std::milli>(t4 - t0).count();
    }
    return 1;
}

int32_t sdpx_cuda_diag_congruence_mpfr(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t d,
    int32_t k,
    const void* a_col_major,
    const void* w,
    void* gram_out,
    SdpxCudaResidueCache* cache_a,
    uint64_t cache_a_hash,
    SdpxCudaTiming* timing_out
) {
    if (!ctx || n_limbs <= 0 || n_limbs > 32) return 0;
    if (d <= 0 || k <= 0) return 1;
    if (k > 131071) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    if (timing_out) std::memset(timing_out, 0, sizeof(*timing_out));

    auto t0 = std::chrono::steady_clock::now();
    size_t elem_bytes = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t a_bytes = static_cast<size_t>(d) * k * elem_bytes;
    size_t w_bytes = static_cast<size_t>(k) * elem_bytes;
    size_t c_bytes = (static_cast<size_t>(d) * (d + 1) / 2) * elem_bytes;

    bool cache_hit = (cache_a != nullptr && cache_a_hash != 0 && cache_a->d_planes != 0 &&
                      cache_a->content_hash == cache_a_hash && cache_a->n_limbs == n_limbs &&
                      cache_a->outer == d && cache_a->k == k && cache_a->k_contig == 1);

    if (!cache_hit && !ctx->ensure_buf(ctx->dev_a_buf, a_bytes)) return 0;
    if (!ctx->ensure_buf(ctx->dev_b_buf, w_bytes)) return 0;
    if (!ctx->ensure_buf(ctx->dev_c_buf, c_bytes)) return 0;

    CUstream st = ctx->stream_compute;
    if (!cache_hit && !ctx->h2d_pinned_stream(ctx->dev_a_buf.ptr, a_col_major, a_bytes, st, "h2d(a)")) return 0;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_b_buf.ptr, w, w_bytes, st), "h2d(w)")) return 0;
    if (timing_out) ctx->api.cuStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();

    size_t scan_bytes = static_cast<size_t>(2 * d + 16) * sizeof(int32_t) + 1024;
    if (!ctx->scan_arena.ensure(ctx->api, scan_bytes, ctx->last_err)) return 0;
    ctx->scan_arena.reset();
    CUdeviceptr d_lo_a = ctx->scan_arena.alloc(static_cast<size_t>(d) * sizeof(int32_t));
    CUdeviceptr d_hi_a = ctx->scan_arena.alloc(static_cast<size_t>(d) * sizeof(int32_t));
    CUdeviceptr d_lo_w = ctx->scan_arena.alloc(sizeof(int32_t));
    CUdeviceptr d_hi_w = ctx->scan_arena.alloc(sizeof(int32_t));
    CUdeviceptr d_bad = ctx->scan_arena.alloc(sizeof(int32_t));
    int32_t zero_i = 0;
    CUdeviceptr null_ks = 0;
    ctx->api.cuMemcpyHtoDAsync(d_bad, &zero_i, sizeof(int32_t), st);

    int32_t k_contig = 1;
    if (!cache_hit) {
        void* args_sa[] = { &ctx->dev_a_buf.ptr, &n_limbs, &d, &k, &k, &k_contig, &null_ks, &zero_i, &d_lo_a, &d_hi_a, &d_bad };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, d, 1, 1, 256, 1, 1, 0, st, args_sa, nullptr);
    }
    int32_t one_row = 1;
    void* args_sw[] = { &ctx->dev_b_buf.ptr, &n_limbs, &one_row, &k, &k, &k_contig, &null_ks, &zero_i, &d_lo_w, &d_hi_w, &d_bad };
    ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, 1, 1, 1, 256, 1, 1, 0, st, args_sw, nullptr);

    std::vector<int32_t> h_lo_a(d), h_hi_a(d);
    int32_t h_lo_w = 0, h_hi_w = 0, h_bad = 0;
    if (!cache_hit) {
        ctx->api.cuMemcpyDtoHAsync(h_lo_a.data(), d_lo_a, d * sizeof(int32_t), st);
        ctx->api.cuMemcpyDtoHAsync(h_hi_a.data(), d_hi_a, d * sizeof(int32_t), st);
    }
    ctx->api.cuMemcpyDtoHAsync(&h_lo_w, d_lo_w, sizeof(int32_t), st);
    ctx->api.cuMemcpyDtoHAsync(&h_hi_w, d_hi_w, sizeof(int32_t), st);
    ctx->api.cuMemcpyDtoHAsync(&h_bad, d_bad, sizeof(int32_t), st);
    ctx->api.cuStreamSynchronize(st);
    if (h_bad != 0) return 0;

    int32_t spread_a = cache_hit ? cache_a->max_spread : 0;
    if (!cache_hit) {
        for (int32_t i = 0; i < d; ++i) {
            if (h_lo_a[i] != 0x7FFFFFFF) spread_a = std::max(spread_a, h_hi_a[i] - h_lo_a[i]);
        }
    }
    int32_t spread_w = (h_lo_w == 0x7FFFFFFF) ? 0 : (h_hi_w - h_lo_w);
    if (spread_a > 1024 || spread_w > 1024) return 0;

    double needed_bits = 3.0 * (64 * n_limbs) + static_cast<double>(2 * spread_a + spread_w) +
                         std::log2(static_cast<double>(std::max(1, k))) + 3.0;
    int n1 = 0, n2 = 0;
    select_moduli_for_bits(needed_bits, n1, n2);
    GpuPlanTables* plan = ctx->get_or_build_plan(n1, n2);
    if (!plan || plan->host.n_groups > 80) return 0;

    int32_t d_pad = align32(d), k_pad = align32(k);
    int32_t n_planes = plan->host.n_planes, n_mod = plan->host.n_mod;

    bool use_cached_a = false;
    if (cache_a != nullptr && cache_a_hash != 0) {
        if (cache_hit && cache_a->cached_n1 >= n1 && cache_a->cached_n2 >= n2 &&
            (n2 == 0 || cache_a->cached_n1 == n1)) {
            use_cached_a = true;
        } else {
            if (cache_hit) {
                if (!ctx->ensure_buf(ctx->dev_a_buf, a_bytes)) return 0;
                ctx->api.cuMemcpyHtoD(ctx->dev_a_buf.ptr, a_col_major, a_bytes);
                void* args_sa[] = { &ctx->dev_a_buf.ptr, &n_limbs, &d, &k, &k, &k_contig, &null_ks, &zero_i, &d_lo_a, &d_hi_a, &d_bad };
                ctx->api.cuLaunchKernel(ctx->fn_mpfr_scan_outer, d, 1, 1, 256, 1, 1, 0, st, args_sa, nullptr);
                ctx->api.cuStreamSynchronize(st);
            }
            sdpx_cuda_cache_clear(cache_a);
            size_t a_plane_bytes = static_cast<size_t>(n_planes) * d_pad * k_pad;
            if (ctx->api.cuMemAlloc(&cache_a->d_planes, a_plane_bytes) == CUDA_SUCCESS &&
                ctx->api.cuMemAlloc(&cache_a->d_lo, d * sizeof(int32_t)) == CUDA_SUCCESS) {
                ctx->api.cuMemcpyDtoDAsync(cache_a->d_lo, d_lo_a, d * sizeof(int32_t), st);
                launch_mpfr_encode(ctx, ctx->dev_a_buf.ptr, n_limbs, d, k, k, d_pad, k_pad, 1, cache_a->d_lo, 0, 0, plan, cache_a->d_planes);
                cache_a->owner = ctx; cache_a->planes_bytes = a_plane_bytes;
                cache_a->n_limbs = n_limbs; cache_a->outer = d; cache_a->k = k;
                cache_a->outer_pad = d_pad; cache_a->k_pad = k_pad;
                cache_a->cached_n1 = n1; cache_a->cached_n2 = n2;
                cache_a->max_spread = spread_a; cache_a->k_contig = 1;
                cache_a->content_hash = cache_a_hash;
                use_cached_a = true;
            } else {
                sdpx_cuda_cache_clear(cache_a);
            }
        }
    }

    size_t sz_planes = static_cast<size_t>(n_planes) * d_pad * k_pad;
    size_t sz_wmod = static_cast<size_t>(n_mod) * k * sizeof(uint16_t);
    size_t arena_need = (use_cached_a ? sz_planes : 2 * sz_planes) + sz_wmod + 2048;
    if (!ctx->arena.ensure(ctx->api, arena_need, ctx->last_err)) return 0;
    ctx->arena.reset();
    CUdeviceptr d_a_planes = use_cached_a ? cache_a->d_planes : ctx->arena.alloc(sz_planes);
    CUdeviceptr d_b_planes = ctx->arena.alloc(sz_planes);
    CUdeviceptr d_w_mod = ctx->arena.alloc(sz_wmod);
    CUdeviceptr use_lo_a = use_cached_a ? cache_a->d_lo : d_lo_a;

    if (!use_cached_a) {
        launch_mpfr_encode(ctx, ctx->dev_a_buf.ptr, n_limbs, d, k, k, d_pad, k_pad, 1, d_lo_a, 0, 0, plan, d_a_planes);
    }

    void* args_ew[] = {
        &ctx->dev_b_buf.ptr, &n_limbs, &k, &h_lo_w, &n_mod,
        &plan->d_mods, &plan->d_barrett, &plan->d_pow32_mod,
        &plan->d_pow2_tab, &plan->pow2_stride, &d_w_mod
    };
    ctx->api.cuLaunchKernel(ctx->fn_mpfr_encode_w1d, (k + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_ew, nullptr);

    void* args_swp[] = {
        &d_a_planes, &d_w_mod, &d, &k, &d_pad, &k_pad,
        &n1, &n_mod, &plan->d_mods, &plan->d_barrett, &d_b_planes
    };
    ctx->api.cuLaunchKernel(ctx->fn_mpfr_scale_by_w, (k_pad + 31) / 32, (d_pad + 7) / 8, 1, 32, 8, 1, 0, st, args_swp, nullptr);
    ctx->api.cuStreamSynchronize(st);
    auto t2 = std::chrono::steady_clock::now();

    int32_t ok = run_mpfr_rns_product(
        ctx, n_limbs, d, d, d_pad, d_pad, k_pad,
        d_a_planes, d_b_planes, use_lo_a, use_lo_a, h_lo_w,
        plan, 1, 1, ctx->dev_c_buf.ptr, d, timing_out
    );
    if (!ok) return 0;

    auto t3 = std::chrono::steady_clock::now();
    uint8_t* stage = ctx->ensure_stage(c_bytes);
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, ctx->dev_c_buf.ptr, c_bytes, st), "d2h(gram)")) return 0;
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "sync(gram)")) return 0;
    {
        uint8_t* dst = static_cast<uint8_t*>(gram_out);
        size_t off = 0;
        for (int32_t j = 0; j < d; ++j) {
            size_t col_bytes = static_cast<size_t>(j + 1) * elem_bytes;
            std::memcpy(dst + static_cast<size_t>(j) * d * elem_bytes, stage + off, col_bytes);
            off += col_bytes;
        }
    }
    auto t4 = std::chrono::steady_clock::now();

    if (timing_out) {
        timing_out->h2d_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing_out->encode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        timing_out->d2h_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
        timing_out->total_ms = std::chrono::duration<double, std::milli>(t4 - t0).count();
    }
    return 1;
}

// ============================================================================
// PART C: Quasi-Definite Two-Level Blocked LDL^T + Batched TRSV (f64 via INT8-RNS!)
// ============================================================================

SdpxCudaDenseLdl* sdpx_cuda_ldl_f64_create(SdpxCudaCtx* ctx, int32_t n) {
    if (!ctx || n <= 0) return nullptr;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    size_t sz_L = static_cast<size_t>(n) * n * sizeof(double);
    if (sz_L >= (256ULL << 20)) {
        // Release transient scratch buffers before allocating a large resident dense leaf so
        // WDDM never spills d_L into slow PCIe system RAM.
        auto rel = [&](ScratchBuffer& b) {
            if (b.ptr && b.cap > (128ULL << 20)) { ctx->api.cuMemFree(b.ptr); b = {}; }
        };
        rel(ctx->dev_a_buf); rel(ctx->dev_b_buf); rel(ctx->dev_c_buf);
    }
    auto ldl = std::make_unique<SdpxCudaDenseLdl>();
    ldl->n = n;
    ldl->panel_b = (n >= 8192) ? 512 : ((n >= 2048) ? 256 : 128);
    ldl->owner = ctx;

    size_t sz_v = static_cast<size_t>(n) * sizeof(double);
    size_t sz_W = static_cast<size_t>(n) * ldl->panel_b * sizeof(double);
    size_t free_b = 0, total_b = 0;
    if (ctx->api.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS &&
        sz_L + sz_W + (1536ULL << 20) > free_b) {
        ctx->last_err = "insufficient dedicated VRAM headroom for dense LDL leaf";
        return nullptr;
    }
    if (!ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_L, sz_L), "ldl_alloc(L)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_d, sz_v), "ldl_alloc(d)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_dinv, sz_v), "ldl_alloc(dinv)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_orig_diag, sz_v), "ldl_alloc(orig_diag)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_W, sz_W), "ldl_alloc(W)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_signs, static_cast<size_t>(n)), "ldl_alloc(signs)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_reg_cnt, sizeof(uint64_t)), "ldl_alloc(reg)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_fail, sizeof(int32_t)), "ldl_alloc(fail)")) {
        sdpx_cuda_ldl_f64_destroy(ldl.release());
        return nullptr;
    }
    return ldl.release();
}

void sdpx_cuda_ldl_f64_destroy(SdpxCudaDenseLdl* ldl) {
    if (!ldl) return;
    if (ldl->owner) {
        auto& api = ldl->owner->api;
        api.cuCtxSetCurrent(ldl->owner->cu_ctx);
        auto fr = [&](CUdeviceptr& p) { if (p) { api.cuMemFree(p); p = 0; } };
        fr(ldl->d_L); fr(ldl->d_d); fr(ldl->d_dinv); fr(ldl->d_orig_diag); fr(ldl->d_W);
        fr(ldl->d_signs); fr(ldl->d_reg_cnt); fr(ldl->d_fail); fr(ldl->d_rhs);
    }
    delete ldl;
}

int32_t sdpx_cuda_ldl_f64_factor(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    const double* a_lower_col_major,
    int32_t lda,
    const int8_t* signs,
    int32_t signs_len,
    int32_t has_reg,
    double reg_eps,
    double reg_delta,
    uint64_t* reg_count_out
) {
    if (!ctx || !ldl || !a_lower_col_major || !signs || signs_len <= 0) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = ldl->n;

    if (lda == n) {
        if (!ctx->h2d_pinned_stream(ldl->d_L, a_lower_col_major, static_cast<size_t>(n) * n * sizeof(double), st, "h2d(L)")) return 0;
    } else {
        for (int32_t j = 0; j < n; ++j) {
            ctx->api.cuMemcpyHtoDAsync(
                ldl->d_L + static_cast<size_t>(j) * n * sizeof(double),
                a_lower_col_major + static_cast<size_t>(j) * lda,
                static_cast<size_t>(n) * sizeof(double), st
            );
        }
    }
    ctx->api.cuMemcpyHtoDAsync(ldl->d_signs, signs, static_cast<size_t>(signs_len), st);
    uint64_t zero64 = 0;
    int32_t zero32 = 0;
    ctx->api.cuMemcpyHtoDAsync(ldl->d_reg_cnt, &zero64, sizeof(uint64_t), st);
    ctx->api.cuMemcpyHtoDAsync(ldl->d_fail, &zero32, sizeof(int32_t), st);

    int32_t panel_b = ldl->panel_b;
    constexpr int32_t SUB = 32;
    for (int32_t p = 0; p < n; p += panel_b) {
        int32_t b = std::min(panel_b, n - p);
        int32_t pe = p + b;
        int32_t rem_outer = n - pe;

        // Two-level panel factorization (matching arrow/dense_leaf.rs!):
        // Factor columns [p..pe) in SUB=32 shared-memory/register sub-panels!
        for (int32_t q0 = p; q0 < pe; q0 += SUB) {
            int32_t sb = std::min(SUB, pe - q0);
            int32_t q1 = q0 + sb;

            // 1. Shared-memory sb x sb diagonal LDL^T (sb <= 32, 128 threads)
            CUdeviceptr null_od = 0;
            void* args_diag[] = {
                &ldl->d_L, &ldl->d_d, &ldl->d_dinv, &null_od, &ldl->d_signs, &signs_len,
                &n, &q0, &sb, &has_reg, &reg_eps, &reg_delta, &ldl->d_reg_cnt, &ldl->d_fail
            };
            ctx->api.cuLaunchKernel(ctx->fn_ldl_diag_block, 1, 1, 1, 128, 1, 1, 0, st, args_diag, nullptr);

            if (q1 < n) {
                int32_t rem_sub = n - q1;
                CUdeviceptr w_ptr = (rem_outer > 0) ? ldl->d_W : 0;
                int32_t w_col_off = q0 - p;
                // 2. Register-resident all-SM TRSM for rows [q1..n), populating W for rows [pe..n)
                void* args_trsm[] = {
                    &ldl->d_L, &ldl->d_d, &ldl->d_dinv, &w_ptr, &rem_outer, &w_col_off, &pe,
                    &ldl->d_fail, &n, &q0, &sb
                };
                ctx->api.cuLaunchKernel(
                    ctx->fn_ldl_panel_trsm, (rem_sub + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_trsm, nullptr
                );

                // 3. Fast all-SM intra-panel update for columns [q1..pe)
                if (q1 < pe) {
                    int32_t srem = pe - q1;
                    void* args_intra[] = {
                        &ldl->d_L, &ldl->d_d, &ldl->d_fail, &n, &q0, &sb, &q1, &pe
                    };
                    ctx->api.cuLaunchKernel(
                        ctx->fn_ldl_intra_panel,
                        (rem_sub + 31) / 32, (srem + 7) / 8, 1,
                        32, 8, 1, 0, st, args_intra, nullptr
                    );
                }
            }
        }

        if (pe < n) {
            // 4. Trailing Schur update A22 -= L21 * W^T (lower triangle only!) on 11+ TF INT8-RNS!
            CUdeviceptr d_L21 = ldl->d_L + (static_cast<size_t>(p) * n + pe) * sizeof(double);
            CUdeviceptr d_A22 = ldl->d_L + (static_cast<size_t>(pe) * n + pe) * sizeof(double);
            int32_t ok = run_gemm_f64_dev_impl(
                ctx, 'N', 'T', rem_outer, rem_outer, b,
                -1.0, d_L21, n, ldl->d_W, rem_outer,
                1.0, d_A22, n,
                -1 /* lower_only! */, false, nullptr
            );
            if (!ok) return 0;
        }
    }

    int32_t fail = 0;
    uint64_t rcnt = 0;
    ctx->api.cuMemcpyDtoHAsync(&fail, ldl->d_fail, sizeof(int32_t), st);
    ctx->api.cuMemcpyDtoHAsync(&rcnt, ldl->d_reg_cnt, sizeof(uint64_t), st);
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "ldl_factor_sync")) return 0;
    if (reg_count_out) *reg_count_out = rcnt;
    return (fail == 0) ? 1 : 0;
}

int32_t sdpx_cuda_ldl_f64_solve(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t nrhs,
    double* b_col_major,
    int32_t ldb
) {
    if (!ctx || !ldl || nrhs <= 0 || !b_col_major) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = ldl->n;

    size_t need = static_cast<size_t>(n) * nrhs * sizeof(double);
    if (need > ldl->rhs_cap) {
        if (ldl->d_rhs) ctx->api.cuMemFree(ldl->d_rhs);
        if (!ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_rhs, need), "ldl_alloc(rhs)")) return 0;
        ldl->rhs_cap = need;
    }

    if (ldb == n) {
        ctx->api.cuMemcpyHtoDAsync(ldl->d_rhs, b_col_major, need, st);
    } else {
        for (int32_t c = 0; c < nrhs; ++c) {
            ctx->api.cuMemcpyHtoDAsync(
                ldl->d_rhs + static_cast<size_t>(c) * n * sizeof(double),
                b_col_major + static_cast<size_t>(c) * ldb,
                static_cast<size_t>(n) * sizeof(double), st
            );
        }
    }

    int32_t ld_dev = n;
    void* args[] = { &ldl->d_L, &ldl->d_dinv, &n, &nrhs, &ldl->d_rhs, &ld_dev };
    ctx->api.cuLaunchKernel(ctx->fn_ldl_solve_batched, nrhs, 1, 1, 256, 1, 1, 0, st, args, nullptr);

    if (ldb == n) {
        ctx->api.cuMemcpyDtoHAsync(b_col_major, ldl->d_rhs, need, st);
    } else {
        for (int32_t c = 0; c < nrhs; ++c) {
            ctx->api.cuMemcpyDtoHAsync(
                b_col_major + static_cast<size_t>(c) * ldb,
                ldl->d_rhs + static_cast<size_t>(c) * n * sizeof(double),
                static_cast<size_t>(n) * sizeof(double), st
            );
        }
    }
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "ldl_solve_sync") ? 1 : 0;
}

int32_t sdpx_cuda_ldl_f64_download(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    double* l_out,
    double* dinv_out
) {
    if (!ctx || !ldl || !l_out || !dinv_out) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t n = static_cast<size_t>(ldl->n);
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(dinv_out, ldl->d_dinv, n * sizeof(double), st), "d2h(dinv)")) return 0;
    return ctx->d2h_pinned_sync(l_out, ldl->d_L, n * n * sizeof(double), st, "d2h(L)") ? 1 : 0;
}

static int32_t run_ldl_f64_dev_impl(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t n,
    int32_t signs_len,
    int32_t has_reg,
    double reg_eps,
    double reg_delta,
    uint64_t* reg_count_out
) {
    CUstream st = ctx->stream_compute;
    uint64_t zero64 = 0;
    int32_t zero32 = 0;
    ctx->api.cuMemcpyHtoDAsync(ldl->d_reg_cnt, &zero64, sizeof(uint64_t), st);
    ctx->api.cuMemcpyHtoDAsync(ldl->d_fail, &zero32, sizeof(int32_t), st);

    int32_t panel_b = (n >= 8192) ? 512 : ((n >= 2048) ? 256 : 128);
    if (panel_b > ldl->panel_b) panel_b = ldl->panel_b;
    constexpr int32_t SUB = 32;
    for (int32_t p = 0; p < n; p += panel_b) {
        int32_t b = std::min(panel_b, n - p);
        int32_t pe = p + b;
        int32_t rem_outer = n - pe;

        for (int32_t q0 = p; q0 < pe; q0 += SUB) {
            int32_t sb = std::min(SUB, pe - q0);
            int32_t q1 = q0 + sb;

            void* args_diag[] = {
                &ldl->d_L, &ldl->d_d, &ldl->d_dinv, &ldl->d_orig_diag, &ldl->d_signs, &signs_len,
                &n, &q0, &sb, &has_reg, &reg_eps, &reg_delta, &ldl->d_reg_cnt, &ldl->d_fail
            };
            ctx->api.cuLaunchKernel(ctx->fn_ldl_diag_block, 1, 1, 1, 128, 1, 1, 0, st, args_diag, nullptr);

            if (q1 < n) {
                int32_t rem_sub = n - q1;
                CUdeviceptr w_ptr = (rem_outer > 0) ? ldl->d_W : 0;
                int32_t w_col_off = q0 - p;
                void* args_trsm[] = {
                    &ldl->d_L, &ldl->d_d, &ldl->d_dinv, &w_ptr, &rem_outer, &w_col_off, &pe,
                    &ldl->d_fail, &n, &q0, &sb
                };
                ctx->api.cuLaunchKernel(
                    ctx->fn_ldl_panel_trsm, (rem_sub + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_trsm, nullptr
                );

                if (q1 < pe) {
                    int32_t srem = pe - q1;
                    void* args_intra[] = {
                        &ldl->d_L, &ldl->d_d, &ldl->d_fail, &n, &q0, &sb, &q1, &pe
                    };
                    ctx->api.cuLaunchKernel(
                        ctx->fn_ldl_intra_panel,
                        (rem_sub + 31) / 32, (srem + 7) / 8, 1,
                        32, 8, 1, 0, st, args_intra, nullptr
                    );
                }
            }
        }

        if (pe < n) {
            CUdeviceptr d_L21 = ldl->d_L + (static_cast<size_t>(p) * n + pe) * sizeof(double);
            CUdeviceptr d_A22 = ldl->d_L + (static_cast<size_t>(pe) * n + pe) * sizeof(double);
            int32_t ok = run_gemm_f64_dev_impl(
                ctx, 'N', 'T', rem_outer, rem_outer, b,
                -1.0, d_L21, n, ldl->d_W, rem_outer,
                1.0, d_A22, n,
                -1 /* lower_only */, false, nullptr
            );
            if (!ok) return 0;
        }
    }

    int32_t fail = 0;
    uint64_t rcnt = 0;
    ctx->api.cuMemcpyDtoHAsync(&fail, ldl->d_fail, sizeof(int32_t), st);
    ctx->api.cuMemcpyDtoHAsync(&rcnt, ldl->d_reg_cnt, sizeof(uint64_t), st);
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "ldl_dev_sync")) return 0;
    if (reg_count_out) *reg_count_out = rcnt;
    return (fail == 0) ? 1 : 0;
}

static int32_t gpu_trsm_lower_unit_dev(
    SdpxCudaCtx* ctx,
    CUdeviceptr d_L0,
    int32_t ldL,
    CUdeviceptr d_Y,
    int32_t ldY,
    int32_t width,
    int32_t cols
) {
    CUstream st = ctx->stream_compute;
    constexpr int32_t B = 256;
    constexpr int32_t SUB = 32;
    for (int32_t p = 0; p < width; p += B) {
        int32_t b_out = std::min(B, width - p);
        int32_t pe = p + b_out;
        for (int32_t q0 = p; q0 < pe; q0 += SUB) {
            int32_t sb = std::min(SUB, pe - q0);
            int32_t q1 = q0 + sb;
            void* args_t[] = { &d_L0, &ldL, &d_Y, &ldY, &cols, &q0, &sb };
            ctx->api.cuLaunchKernel(
                ctx->fn_trsm_lower_unit_block, (cols + 127) / 128, 1, 1, 128, 1, 1, 0, st, args_t, nullptr
            );
            if (q1 < pe) {
                int32_t rem_r = pe - q1;
                void* args_u[] = { &d_L0, &ldL, &d_Y, &ldY, &cols, &q0, &sb, &q1, &pe };
                ctx->api.cuLaunchKernel(
                    ctx->fn_trsm_intra_update,
                    (rem_r + 15) / 16, (cols + 15) / 16, 1,
                    16, 16, 1, 0, st, args_u, nullptr
                );
            }
        }
        if (pe < width) {
            int32_t rem_m = width - pe;
            CUdeviceptr d_L21 = d_L0 + (static_cast<size_t>(p) * ldL + pe) * sizeof(double);
            CUdeviceptr d_Y1 = d_Y + static_cast<size_t>(p) * sizeof(double);
            CUdeviceptr d_Y2 = d_Y + static_cast<size_t>(pe) * sizeof(double);
            int32_t ok = run_gemm_f64_dev_impl(
                ctx, 'N', 'N', rem_m, cols, b_out,
                -1.0, d_L21, ldL, d_Y1, ldY,
                1.0, d_Y2, ldY,
                0, false, nullptr
            );
            if (!ok) return 0;
        }
    }
    return 1;
}

int32_t sdpx_cuda_ldl_f64_trsm(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t start,
    int32_t width,
    int32_t cols,
    double* y_col_major
) {
    if (!ctx || !ldl || !y_col_major || start < 0 || width <= 0 || cols <= 0 || start + width > ldl->n) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t y_bytes = static_cast<size_t>(width) * cols * sizeof(double);
    if (!ctx->ensure_buf(ctx->dev_b_buf, y_bytes)) return 0;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_b_buf.ptr, y_col_major, y_bytes, st), "h2d(trsm_Y)")) return 0;

    CUdeviceptr d_L0 = ldl->d_L + (static_cast<size_t>(start) * ldl->n + start) * sizeof(double);
    if (!gpu_trsm_lower_unit_dev(ctx, d_L0, ldl->n, ctx->dev_b_buf.ptr, width, width, cols)) return 0;

    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(y_col_major, ctx->dev_b_buf.ptr, y_bytes, st), "d2h(trsm_Y)")) return 0;
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "trsm_sync") ? 1 : 0;
}

int32_t sdpx_cuda_weighted_gram_f64(
    SdpxCudaCtx* ctx,
    int32_t g,
    int32_t q,
    const double* y_col_major,
    const double* dinv,
    double* prod_upper_col_major
) {
    if (!ctx || !y_col_major || !dinv || !prod_upper_col_major || g <= 0 || q <= 0) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t y_bytes = static_cast<size_t>(g) * q * sizeof(double);
    size_t d_bytes = static_cast<size_t>(g) * sizeof(double);
    size_t c_bytes = static_cast<size_t>(q) * q * sizeof(double);

    if (!ctx->ensure_buf(ctx->dev_a_buf, y_bytes)) return 0;
    if (!ctx->ensure_buf(ctx->dev_b_buf, y_bytes)) return 0;
    if (!ctx->ensure_buf(ctx->dev_c_buf, c_bytes)) return 0;
    if (!ctx->scan_arena.ensure(ctx->api, d_bytes + 256, ctx->last_err)) return 0;
    ctx->scan_arena.reset();
    CUdeviceptr d_dinv = ctx->scan_arena.alloc(d_bytes);

    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_a_buf.ptr, y_col_major, y_bytes, st), "h2d(wg_Y)")) return 0;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_dinv, dinv, d_bytes, st), "h2d(wg_dinv)")) return 0;

    int32_t mode = 0;
    void* args_sc[] = { &ctx->dev_a_buf.ptr, &d_dinv, &ctx->dev_b_buf.ptr, &g, &q, &g, &mode };
    ctx->api.cuLaunchKernel(
        ctx->fn_scale_rows_vec, (g + 15) / 16, (q + 15) / 16, 1, 16, 16, 1, 0, st, args_sc, nullptr
    );

    if (!run_gemm_f64_dev_impl(
            ctx, 'T', 'N', q, q, g,
            1.0, ctx->dev_a_buf.ptr, g, ctx->dev_b_buf.ptr, g,
            0.0, ctx->dev_c_buf.ptr, q,
            1 /* upper_only */, false, nullptr)) return 0;

    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(prod_upper_col_major, ctx->dev_c_buf.ptr, c_bytes, st), "d2h(wg_P)")) return 0;
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "wg_sync") ? 1 : 0;
}

int32_t sdpx_cuda_dense_block_factor_f64(
    SdpxCudaCtx* ctx,
    int32_t n,
    int32_t m,
    double* h_upper_col_major,
    double* y_col_major,
    double* s_upper_col_major,
    int32_t has_reg,
    double reg_eps,
    double reg_delta,
    int32_t* s_factored_out
) {
    if (!ctx || n <= 0 || !h_upper_col_major) return 0;
    if (s_factored_out) *s_factored_out = 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;

    int32_t need_n = std::max(n, m);
    if (!ctx->chol_ldl || ctx->chol_ldl->n < need_n) {
        if (ctx->chol_ldl) { sdpx_cuda_ldl_f64_destroy(ctx->chol_ldl); ctx->chol_ldl = nullptr; }
        ctx->chol_ldl = sdpx_cuda_ldl_f64_create(ctx, need_n);
        if (!ctx->chol_ldl) return 0;
    }
    SdpxCudaDenseLdl* ldl = ctx->chol_ldl;
    int8_t pos_sign = 1;
    ctx->api.cuMemcpyHtoDAsync(ldl->d_signs, &pos_sign, 1, st);

    // 1. Upload H (upper col-major n x n), mirror to lower, factor H = L D L^T (SPD)
    size_t h_bytes = static_cast<size_t>(n) * n * sizeof(double);
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ldl->d_L, h_upper_col_major, h_bytes, st), "h2d(H)")) return 0;
    {
        void* args_m[] = { &ldl->d_L, &ldl->d_orig_diag, &n };
        ctx->api.cuLaunchKernel(ctx->fn_mirror_u2l, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args_m, nullptr);
    }
    int32_t spd_reg = has_reg ? 2 : 0;
    if (!run_ldl_f64_dev_impl(ctx, ldl, n, 1, spd_reg, reg_eps, reg_delta, nullptr)) return 0;

    // 2. If m > 0: Y = U_h^{-T} Y = D^{-1/2} L^{-1} Y, S += Y^T Y (upper)
    if (m > 0 && y_col_major && s_upper_col_major) {
        size_t y_bytes = static_cast<size_t>(n) * m * sizeof(double);
        size_t s_bytes = static_cast<size_t>(m) * m * sizeof(double);
        if (!ctx->ensure_buf(ctx->dev_b_buf, y_bytes)) return 0;
        if (!ctx->ensure_buf(ctx->dev_c_buf, s_bytes)) return 0;
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_b_buf.ptr, y_col_major, y_bytes, st), "h2d(Y)")) return 0;
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ctx->dev_c_buf.ptr, s_upper_col_major, s_bytes, st), "h2d(S)")) return 0;

        if (!gpu_trsm_lower_unit_dev(ctx, ldl->d_L, n, ctx->dev_b_buf.ptr, n, n, m)) return 0;
        {
            int32_t mode = 1; // rsqrt(d)
            void* args_sc[] = { &ctx->dev_b_buf.ptr, &ldl->d_d, &ctx->dev_b_buf.ptr, &n, &m, &n, &mode };
            ctx->api.cuLaunchKernel(
                ctx->fn_scale_rows_vec, (n + 15) / 16, (m + 15) / 16, 1, 16, 16, 1, 0, st, args_sc, nullptr
            );
        }
        if (!run_gemm_f64_dev_impl(
                ctx, 'T', 'N', m, m, n,
                1.0, ctx->dev_b_buf.ptr, n, ctx->dev_b_buf.ptr, n,
                1.0, ctx->dev_c_buf.ptr, m,
                1 /* upper_only */, false, nullptr)) return 0;

        // Download Y
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(y_col_major, ctx->dev_b_buf.ptr, y_bytes, st), "d2h(Y)")) return 0;
    }

    // 3. Convert H's (L, d) -> U_h upper Cholesky in-place and download H
    {
        void* args_u[] = { &ldl->d_L, &ldl->d_d, &n };
        ctx->api.cuLaunchKernel(ctx->fn_ldl_to_uchol, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args_u, nullptr);
    }
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(h_upper_col_major, ldl->d_L, h_bytes, st), "d2h(U_h)")) return 0;

    // 4. If m > 0: factor S on GPU if m >= 512, else download updated S for CPU potrf
    if (m > 0 && y_col_major && s_upper_col_major) {
        size_t s_bytes = static_cast<size_t>(m) * m * sizeof(double);
        if (m >= 512) {
            if (!ctx->check_cu(ctx->api.cuMemcpyDtoDAsync(ldl->d_L, ctx->dev_c_buf.ptr, s_bytes, st), "d2d(S)")) return 0;
            {
                void* args_m[] = { &ldl->d_L, &ldl->d_orig_diag, &m };
                ctx->api.cuLaunchKernel(ctx->fn_mirror_u2l, (m + 15) / 16, (m + 15) / 16, 1, 16, 16, 1, 0, st, args_m, nullptr);
            }
            if (run_ldl_f64_dev_impl(ctx, ldl, m, 1, spd_reg, reg_eps, reg_delta, nullptr)) {
                void* args_u[] = { &ldl->d_L, &ldl->d_d, &m };
                ctx->api.cuLaunchKernel(ctx->fn_ldl_to_uchol, (m + 15) / 16, (m + 15) / 16, 1, 16, 16, 1, 0, st, args_u, nullptr);
                if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(s_upper_col_major, ldl->d_L, s_bytes, st), "d2h(U_s)")) return 0;
                if (s_factored_out) *s_factored_out = 1;
            } else {
                // S failed SPD on GPU: download unfactored updated S so CPU factor_block handles it cleanly
                if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(s_upper_col_major, ctx->dev_c_buf.ptr, s_bytes, st), "d2h(S_fb)")) return 0;
            }
        } else {
            if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(s_upper_col_major, ctx->dev_c_buf.ptr, s_bytes, st), "d2h(S)")) return 0;
        }
    }

    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "dense_block_sync") ? 1 : 0;
}

// ============================================================================
// PART D: Phase 1 All-SM Blocked TRSV + Device-Resident SdpxCudaDenseBlock
// ============================================================================

static void gpu_trsv_lower_unit_dev(
    SdpxCudaCtx* ctx,
    CUdeviceptr d_L,
    int32_t ldL,
    CUdeviceptr d_X,
    int32_t ldX,
    int32_t n,
    int32_t nrhs
) {
    CUstream st = ctx->stream_compute;
    constexpr int32_t B = 128;
    for (int32_t p = 0; p < n; p += B) {
        int32_t b = std::min(B, n - p);
        void* args_d[] = { &d_L, &ldL, &d_X, &ldX, &nrhs, &p, &b };
        ctx->api.cuLaunchKernel(ctx->fn_trsv_l_diag, nrhs, 1, 1, 128, 1, 1, 0, st, args_d, nullptr);
        if (p + b < n) {
            int32_t rem = n - (p + b);
            void* args_u[] = { &d_L, &ldL, &d_X, &ldX, &nrhs, &p, &b, &n };
            ctx->api.cuLaunchKernel(
                ctx->fn_trsv_l_upd, (rem + 127) / 128, nrhs, 1, 128, 1, 1, 0, st, args_u, nullptr
            );
        }
    }
}

static void gpu_trsv_lower_unit_t_dev(
    SdpxCudaCtx* ctx,
    CUdeviceptr d_L,
    int32_t ldL,
    CUdeviceptr d_X,
    int32_t ldX,
    int32_t n,
    int32_t nrhs
) {
    CUstream st = ctx->stream_compute;
    constexpr int32_t B = 128;
    for (int32_t pe = n; pe > 0; ) {
        int32_t b = std::min(B, pe);
        int32_t p = pe - b;
        void* args_d[] = { &d_L, &ldL, &d_X, &ldX, &nrhs, &p, &b };
        ctx->api.cuLaunchKernel(ctx->fn_trsv_lt_diag, nrhs, 1, 1, 128, 1, 1, 0, st, args_d, nullptr);
        if (p > 0) {
            void* args_u[] = { &d_L, &ldL, &d_X, &ldX, &nrhs, &p, &b };
            ctx->api.cuLaunchKernel(
                ctx->fn_trsv_lt_upd, (p + 7) / 8, nrhs, 1, 32, 8, 1, 0, st, args_u, nullptr
            );
        }
        pe = p;
    }
}

static int32_t ldl_ensure_rhs(SdpxCudaCtx* ctx, SdpxCudaDenseLdl* ldl, size_t need) {
    if (need <= ldl->rhs_cap) return 1;
    if (ldl->d_rhs) { ctx->api.cuMemFree(ldl->d_rhs); ldl->d_rhs = 0; ldl->rhs_cap = 0; }
    if (!ctx->check_cu(ctx->api.cuMemAlloc(&ldl->d_rhs, need), "ldl_alloc(rhs)")) return 0;
    ldl->rhs_cap = need;
    return 1;
}

int32_t sdpx_cuda_ldl_f64_forward(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t nrhs,
    double* x_col_major,
    int32_t ldx
) {
    if (!ctx || !ldl || nrhs <= 0 || !x_col_major) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = ldl->n;
    size_t need = static_cast<size_t>(n) * nrhs * sizeof(double);
    if (!ldl_ensure_rhs(ctx, ldl, need)) return 0;

    if (ldx == n) {
        ctx->api.cuMemcpyHtoDAsync(ldl->d_rhs, x_col_major, need, st);
    } else {
        for (int32_t c = 0; c < nrhs; ++c) {
            ctx->api.cuMemcpyHtoDAsync(
                ldl->d_rhs + static_cast<size_t>(c) * n * sizeof(double),
                x_col_major + static_cast<size_t>(c) * ldx,
                static_cast<size_t>(n) * sizeof(double), st
            );
        }
    }
    gpu_trsv_lower_unit_dev(ctx, ldl->d_L, n, ldl->d_rhs, n, n, nrhs);
    if (ldx == n) {
        ctx->api.cuMemcpyDtoHAsync(x_col_major, ldl->d_rhs, need, st);
    } else {
        for (int32_t c = 0; c < nrhs; ++c) {
            ctx->api.cuMemcpyDtoHAsync(
                x_col_major + static_cast<size_t>(c) * ldx,
                ldl->d_rhs + static_cast<size_t>(c) * n * sizeof(double),
                static_cast<size_t>(n) * sizeof(double), st
            );
        }
    }
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "ldl_fwd_sync") ? 1 : 0;
}

int32_t sdpx_cuda_ldl_f64_backward(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t nrhs,
    double* x_col_major,
    int32_t ldx
) {
    if (!ctx || !ldl || nrhs <= 0 || !x_col_major) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = ldl->n;
    size_t need = static_cast<size_t>(n) * nrhs * sizeof(double);
    if (!ldl_ensure_rhs(ctx, ldl, need)) return 0;

    if (ldx == n) {
        ctx->api.cuMemcpyHtoDAsync(ldl->d_rhs, x_col_major, need, st);
    } else {
        for (int32_t c = 0; c < nrhs; ++c) {
            ctx->api.cuMemcpyHtoDAsync(
                ldl->d_rhs + static_cast<size_t>(c) * n * sizeof(double),
                x_col_major + static_cast<size_t>(c) * ldx,
                static_cast<size_t>(n) * sizeof(double), st
            );
        }
    }
    gpu_trsv_lower_unit_t_dev(ctx, ldl->d_L, n, ldl->d_rhs, n, n, nrhs);
    if (ldx == n) {
        ctx->api.cuMemcpyDtoHAsync(x_col_major, ldl->d_rhs, need, st);
    } else {
        for (int32_t c = 0; c < nrhs; ++c) {
            ctx->api.cuMemcpyDtoHAsync(
                x_col_major + static_cast<size_t>(c) * ldx,
                ldl->d_rhs + static_cast<size_t>(c) * n * sizeof(double),
                static_cast<size_t>(n) * sizeof(double), st
            );
        }
    }
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "ldl_bwd_sync") ? 1 : 0;
}

SdpxCudaDenseBlock* sdpx_cuda_db_create(SdpxCudaCtx* ctx, int32_t n, int32_t m) {
    if (!ctx || n <= 0 || m < 0) return nullptr;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    auto db = std::make_unique<SdpxCudaDenseBlock>();
    db->n = n;
    db->m = m;
    db->owner = ctx;

    // Check free VRAM before allocating so huge problems cleanly fall back to CPU.
    size_t est = static_cast<size_t>(n) * n * 8 + static_cast<size_t>(n) * m * 8 +
                 static_cast<size_t>(m) * m * 8 + (256ULL << 20);
    size_t free_b = 0, total_b = 0;
    if (ctx->api.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS && est > free_b) {
        ctx->last_err = "insufficient VRAM for device-resident DenseBlock";
        return nullptr;
    }

    db->ldl_h = sdpx_cuda_ldl_f64_create(ctx, n);
    if (!db->ldl_h) return nullptr;
    if (m > 0) {
        db->ldl_s = sdpx_cuda_ldl_f64_create(ctx, m);
        if (!db->ldl_s ||
            !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_Y, static_cast<size_t>(n) * m * sizeof(double)), "db_alloc(Y)") ||
            !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_B_orig, static_cast<size_t>(n) * m * sizeof(double)), "db_alloc(B_orig)") ||
            !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_C_orig, static_cast<size_t>(m) * m * sizeof(double)), "db_alloc(C_orig)") ||
            !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_c_diag, static_cast<size_t>(m) * sizeof(double)), "db_alloc(c_diag)")) {
            sdpx_cuda_db_destroy(db.release());
            return nullptr;
        }
    }
    int32_t total = n + m;
    int32_t init_cap = 4;
    if (!ctx->check_cu(ctx->api.cuMemAlloc(&db->d_diag, static_cast<size_t>(n) * sizeof(double)), "db_alloc(diag)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_shift, static_cast<size_t>(n) * sizeof(double)), "db_alloc(shift)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_res_x, static_cast<size_t>(total) * sizeof(double)), "db_alloc(res_x)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_res_y, static_cast<size_t>(total) * sizeof(double)), "db_alloc(res_y)") ||
        !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_u, static_cast<size_t>(n) * init_cap * sizeof(double)), "db_alloc(u)") ||
        (m > 0 && !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_v, static_cast<size_t>(m) * init_cap * sizeof(double)), "db_alloc(v)"))) {
        sdpx_cuda_db_destroy(db.release());
        return nullptr;
    }
    db->rhs_cap = init_cap;
    return db.release();
}

static void db_clear_solve_graphs(SdpxCudaDenseBlock* db) {
    if (!db || !db->owner) return;
    auto& api = db->owner->api;
    if (!api.cuGraphExecDestroy) return;
    for (int i = 0; i < 2; ++i) {
        if (db->solve_graph[i]) {
            api.cuGraphExecDestroy(db->solve_graph[i]);
            db->solve_graph[i] = nullptr;
        }
    }
}

void sdpx_cuda_db_destroy(SdpxCudaDenseBlock* db) {
    if (!db) return;
    if (db->owner) {
        db->owner->api.cuCtxSetCurrent(db->owner->cu_ctx);
        db_clear_solve_graphs(db);
    }
    if (db->ldl_h) { sdpx_cuda_ldl_f64_destroy(db->ldl_h); db->ldl_h = nullptr; }
    if (db->ldl_s) { sdpx_cuda_ldl_f64_destroy(db->ldl_s); db->ldl_s = nullptr; }
    if (db->owner) {
        auto& api = db->owner->api;
        api.cuCtxSetCurrent(db->owner->cu_ctx);
        auto fr = [&](CUdeviceptr& p) { if (p) { api.cuMemFree(p); p = 0; } };
        fr(db->d_Y); fr(db->d_B_orig); fr(db->d_C_orig); fr(db->d_c_diag);
        fr(db->d_u); fr(db->d_v); fr(db->d_diag); fr(db->d_shift);
        fr(db->d_res_x); fr(db->d_res_y);
    }
    delete db;
}

static int32_t db_factor_ys_part(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* y_col_major,
    const double* s_upper_col_major,
    int32_t spd_reg,
    double reg_eps,
    double reg_delta
) {
    int32_t n = db->n, m = db->m;
    if (m <= 0) return 1;
    if (!y_col_major || !s_upper_col_major || !db->ldl_s) return 0;
    CUstream st = ctx->stream_compute;
    int8_t pos_sign = 1;
    size_t y_bytes = static_cast<size_t>(n) * m * sizeof(double);
    size_t s_bytes = static_cast<size_t>(m) * m * sizeof(double);
    ctx->api.cuMemcpyHtoDAsync(db->ldl_s->d_signs, &pos_sign, 1, st);
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_Y, y_col_major, y_bytes, st), "db_h2d(Y)")) return 0;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->ldl_s->d_L, s_upper_col_major, s_bytes, st), "db_h2d(S)")) return 0;
    // Save pristine B and upper C in VRAM for zero-atomic GPU full residual!
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoDAsync(db->d_B_orig, db->d_Y, y_bytes, st), "db_d2d(B_orig)")) return 0;
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoDAsync(db->d_C_orig, db->ldl_s->d_L, s_bytes, st), "db_d2d(C_orig)")) return 0;

    if (!gpu_trsm_lower_unit_dev(ctx, db->ldl_h->d_L, n, db->d_Y, n, n, m)) return 0;
    {
        int32_t mode = 1; // rsqrt(d_H)
        void* args_sc[] = { &db->d_Y, &db->ldl_h->d_d, &db->d_Y, &n, &m, &n, &mode };
        ctx->api.cuLaunchKernel(
            ctx->fn_scale_rows_vec, (n + 15) / 16, (m + 15) / 16, 1, 16, 16, 1, 0, st, args_sc, nullptr
        );
    }
    if (!run_gemm_f64_dev_impl(
            ctx, 'T', 'N', m, m, n,
            1.0, db->d_Y, n, db->d_Y, n,
            1.0, db->ldl_s->d_L, m,
            1 /* upper_only */, false, nullptr)) return 0;
    {
        void* args_m[] = { &db->ldl_s->d_L, &db->ldl_s->d_orig_diag, &m };
        ctx->api.cuLaunchKernel(ctx->fn_mirror_u2l, (m + 15) / 16, (m + 15) / 16, 1, 16, 16, 1, 0, st, args_m, nullptr);
    }
    return run_ldl_f64_dev_impl(ctx, db->ldl_s, m, 1, spd_reg, reg_eps, reg_delta, nullptr);
}

int32_t sdpx_cuda_db_factor(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* h_upper_col_major,
    const double* y_col_major,
    const double* s_upper_col_major,
    int32_t has_reg,
    double reg_eps,
    double reg_delta
) {
    if (!ctx || !db || !h_upper_col_major) return 0;
    db->valid = 0;
    db->diag_set = 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    int32_t spd_reg = has_reg ? 2 : 0;

    int8_t pos_sign = 1;
    ctx->api.cuMemcpyHtoDAsync(db->ldl_h->d_signs, &pos_sign, 1, st);

    // 1. Upload H upper -> d_L (strict upper stays pristine H_orig for GPU residual!)
    size_t h_bytes = static_cast<size_t>(n) * n * sizeof(double);
    if (!ctx->h2d_pinned_stream(db->ldl_h->d_L, h_upper_col_major, h_bytes, st, "db_h2d(H)")) return 0;
    {
        void* args_m[] = { &db->ldl_h->d_L, &db->ldl_h->d_orig_diag, &n };
        ctx->api.cuLaunchKernel(ctx->fn_mirror_u2l, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args_m, nullptr);
    }
    if (!run_ldl_f64_dev_impl(ctx, db->ldl_h, n, 1, spd_reg, reg_eps, reg_delta, nullptr) ||
        !db_factor_ys_part(ctx, db, y_col_major, s_upper_col_major, spd_reg, reg_eps, reg_delta)) {
        if (!has_reg) return 0;
        // Resilient near-singular SPD retry with scale-aware floor (has_reg = 4):
        // avoids a ~10s CPU AMD/QDLDL fallback while unshifted KKT IR verifies and refines the solve.
        void* args_m2[] = { &db->ldl_h->d_L, &db->ldl_h->d_orig_diag, &n };
        ctx->api.cuLaunchKernel(ctx->fn_mirror_u2l, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args_m2, nullptr);
        if (!run_ldl_f64_dev_impl(ctx, db->ldl_h, n, 1, 4, reg_eps, reg_delta, nullptr)) return 0;
        if (!db_factor_ys_part(ctx, db, y_col_major, s_upper_col_major, 4, reg_eps, reg_delta)) return 0;
    }

    db->valid = 1;
    return 1;
}

int32_t sdpx_cuda_db_zero_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db
) {
    if (!ctx || !db || !db->ldl_h) return 0;
    db->valid = 0;
    db->diag_set = 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    size_t h_bytes = static_cast<size_t>(db->n) * static_cast<size_t>(db->n) * sizeof(double);
    return ctx->check_cu(ctx->api.cuMemsetD8Async(db->ldl_h->d_L, 0, h_bytes, ctx->stream_compute), "db_zero_h") ? 1 : 0;
}

int32_t sdpx_cuda_db_upload_packed_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* h_packed_upper
) {
    if (!ctx || !db || !h_packed_upper) return 0;
    db->valid = 0;
    db->diag_set = 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    size_t packed_bytes = (static_cast<size_t>(n) * (static_cast<size_t>(n) + 1) / 2) * sizeof(double);
    if (!ctx->ensure_buf(ctx->dev_a_buf, packed_bytes)) return 0;
    if (!ctx->h2d_pinned_stream(ctx->dev_a_buf.ptr, h_packed_upper, packed_bytes, st, "db_h2d(packed_H)")) return 0;
    void* args[] = { &n, &ctx->dev_a_buf.ptr, &db->ldl_h->d_L };
    ctx->api.cuLaunchKernel(
        ctx->fn_unpack_packed_upper,
        (n + 15) / 16, (n + 15) / 16, 1,
        16, 16, 1, 0, st, args, nullptr
    );
    return 1;
}

int32_t sdpx_cuda_db_upload_csc_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const int32_t* col_ptr,
    const int32_t* row_val,
    const double* nz_val
) {
    if (!ctx || !db || !col_ptr) return 0;
    db->valid = 0;
    db->diag_set = 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    size_t h_bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(double);
    if (!ctx->check_cu(ctx->api.cuMemsetD8Async(db->ldl_h->d_L, 0, h_bytes, st), "db_zero_csc_h")) return 0;
    size_t nnz = static_cast<size_t>(col_ptr[n]);
    if (nnz == 0) return 1;
    if (!row_val || !nz_val) return 0;

    size_t cp_bytes = align_up(static_cast<size_t>(n + 1) * sizeof(int32_t), 256);
    size_t rv_bytes = align_up(nnz * sizeof(int32_t), 256);
    size_t nz_bytes = nnz * sizeof(double);
    if (!ctx->ensure_buf(ctx->dev_a_buf, cp_bytes + rv_bytes + nz_bytes)) return 0;
    CUdeviceptr d_cp = ctx->dev_a_buf.ptr;
    CUdeviceptr d_rv = d_cp + cp_bytes;
    CUdeviceptr d_nz = d_rv + rv_bytes;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_cp, col_ptr, static_cast<size_t>(n + 1) * sizeof(int32_t), st), "db_csc(cp)")) return 0;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_rv, row_val, nnz * sizeof(int32_t), st), "db_csc(rv)")) return 0;
    if (!ctx->h2d_pinned_stream(d_nz, nz_val, nz_bytes, st, "db_csc(nz)")) return 0;

    void* args[] = { &n, &d_cp, &d_rv, &d_nz, &db->ldl_h->d_L };
    ctx->api.cuLaunchKernel(ctx->fn_scatter_csc_upper, n, 1, 1, 128, 1, 1, 0, st, args, nullptr);
    return 1;
}

int32_t sdpx_cuda_db_get_diag(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    double* diag_out
) {
    if (!ctx || !db || !diag_out) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    void* args[] = { &n, &db->ldl_h->d_L, &db->d_diag };
    ctx->api.cuLaunchKernel(ctx->fn_extract_diag, (n + 255) / 256, 1, 1, 256, 1, 1, 0, st, args, nullptr);
    size_t n_bytes = static_cast<size_t>(n) * sizeof(double);
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(diag_out, db->d_diag, n_bytes, st), "db_d2h(diag)")) return 0;
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "db_diag_sync")) return 0;
    db->diag_set = 1;
    return 1;
}

int32_t sdpx_cuda_db_factor_preloaded(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* diag_shift,
    const double* y_col_major,
    const double* s_upper_col_major,
    int32_t has_reg,
    double reg_eps,
    double reg_delta
) {
    if (!ctx || !db || !diag_shift) return 0;
    db->valid = 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    int32_t spd_reg = has_reg ? 2 : 0;

    int8_t pos_sign = 1;
    ctx->api.cuMemcpyHtoDAsync(db->ldl_h->d_signs, &pos_sign, 1, st);
    size_t n_bytes = static_cast<size_t>(n) * sizeof(double);
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_shift, diag_shift, n_bytes, st), "db_h2d(shift)")) return 0;
    if (!db->diag_set) {
        void* args_ed[] = { &n, &db->ldl_h->d_L, &db->d_diag };
        ctx->api.cuLaunchKernel(ctx->fn_extract_diag, (n + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_ed, nullptr);
        db->diag_set = 1;
    }
    {
        void* args_ms[] = { &db->ldl_h->d_L, &db->d_shift, &db->d_diag, &db->ldl_h->d_orig_diag, &n };
        ctx->api.cuLaunchKernel(
            ctx->fn_mirror_u2l_shifted,
            (n + 15) / 16, (n + 15) / 16, 1,
            16, 16, 1, 0, st, args_ms, nullptr
        );
    }
    if (!run_ldl_f64_dev_impl(ctx, db->ldl_h, n, 1, spd_reg, reg_eps, reg_delta, nullptr) ||
        !db_factor_ys_part(ctx, db, y_col_major, s_upper_col_major, spd_reg, reg_eps, reg_delta)) {
        if (!has_reg) return 0;
        // Resilient near-singular SPD retry with scale-aware floor (has_reg = 4).
        void* args_ms2[] = { &db->ldl_h->d_L, &db->d_shift, &db->d_diag, &db->ldl_h->d_orig_diag, &n };
        ctx->api.cuLaunchKernel(
            ctx->fn_mirror_u2l_shifted,
            (n + 15) / 16, (n + 15) / 16, 1,
            16, 16, 1, 0, st, args_ms2, nullptr
        );
        if (!run_ldl_f64_dev_impl(ctx, db->ldl_h, n, 1, 4, reg_eps, reg_delta, nullptr)) return 0;
        if (!db_factor_ys_part(ctx, db, y_col_major, s_upper_col_major, 4, reg_eps, reg_delta)) return 0;
    }

    db->valid = 1;
    return 1;
}

int32_t sdpx_cuda_db_download_h_upper(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    double* h_upper_col_major
) {
    if (!ctx || !db || !h_upper_col_major) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    size_t h_bytes = static_cast<size_t>(n) * n * sizeof(double);
    if (!ctx->d2h_pinned_sync(h_upper_col_major, db->ldl_h->d_L, h_bytes, st, "db_d2h(H_upper)")) return 0;
    if (db->diag_set) {
        std::vector<double> diag(static_cast<size_t>(n));
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoH(diag.data(), db->d_diag, static_cast<size_t>(n) * sizeof(double)), "db_d2h(H_diag)")) return 0;
        for (int32_t j = 0; j < n; ++j) {
            h_upper_col_major[static_cast<size_t>(j) * n + j] = diag[j];
        }
    }
    return 1;
}

int32_t sdpx_cuda_db_set_c_diag(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* c_diag,
    int32_t has_nonzero_c
) {
    if (!ctx || !db) return 0;
    db->has_nonzero_c = has_nonzero_c ? 1 : 0;
    if (db->m <= 0 || !has_nonzero_c) return 1;
    if (!c_diag) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t m_bytes = static_cast<size_t>(db->m) * sizeof(double);
    return ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_c_diag, c_diag, m_bytes, st), "db_h2d(c_diag)") ? 1 : 0;
}

int32_t sdpx_cuda_db_set_diag(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* k_diag
) {
    if (!ctx || !db || !k_diag) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t n_bytes = static_cast<size_t>(db->n) * sizeof(double);
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_diag, k_diag, n_bytes, st), "db_h2d(k_diag)")) return 0;
    db->diag_set = 1;
    return 1;
}

static void launch_db_solve_kernels(SdpxCudaCtx* ctx, SdpxCudaDenseBlock* db, int32_t nrhs) {
    CUstream st = ctx->stream_compute;
    int32_t n = db->n, m = db->m;

    // 1. u = U_h^{-T} b_u = D_H^{-1/2} L_H^{-1} b_u
    gpu_trsv_lower_unit_dev(ctx, db->ldl_h->d_L, n, db->d_u, n, n, nrhs);
    {
        int32_t mode = 1;
        void* args_sc[] = { &db->d_u, &db->ldl_h->d_d, &db->d_u, &n, &nrhs, &n, &mode };
        ctx->api.cuLaunchKernel(ctx->fn_scale_rows_vec, (n + 255) / 256, nrhs, 1, 256, 1, 1, 0, st, args_sc, nullptr);
    }

    // 2. If m > 0: v = Y^T u - b_v; v = S^{-1} v; u -= Y v
    if (m > 0) {
        double one = 1.0, neg_one = -1.0;
        void* args_gt[] = { &n, &m, &one, &db->d_Y, &n, &db->d_u, &n, &neg_one, &db->d_v, &m, &nrhs };
        ctx->api.cuLaunchKernel(ctx->fn_gemv_t, (m + 7) / 8, nrhs, 1, 32, 8, 1, 0, st, args_gt, nullptr);

        gpu_trsv_lower_unit_dev(ctx, db->ldl_s->d_L, m, db->d_v, m, m, nrhs);
        {
            int32_t mode = 0; // dinv_S
            void* args_sc[] = { &db->d_v, &db->ldl_s->d_dinv, &db->d_v, &m, &nrhs, &m, &mode };
            ctx->api.cuLaunchKernel(ctx->fn_scale_rows_vec, (m + 255) / 256, nrhs, 1, 256, 1, 1, 0, st, args_sc, nullptr);
        }
        gpu_trsv_lower_unit_t_dev(ctx, db->ldl_s->d_L, m, db->d_v, m, m, nrhs);

        void* args_gn[] = { &n, &m, &neg_one, &db->d_Y, &n, &db->d_v, &m, &one, &db->d_u, &n, &nrhs };
        ctx->api.cuLaunchKernel(ctx->fn_gemv_n, (n + 255) / 256, nrhs, 1, 256, 1, 1, 0, st, args_gn, nullptr);
    }

    // 3. u = U_h^{-1} u = L_H^{-T} D_H^{-1/2} u
    {
        int32_t mode = 1;
        void* args_sc[] = { &db->d_u, &db->ldl_h->d_d, &db->d_u, &n, &nrhs, &n, &mode };
        ctx->api.cuLaunchKernel(ctx->fn_scale_rows_vec, (n + 255) / 256, nrhs, 1, 256, 1, 1, 0, st, args_sc, nullptr);
    }
    gpu_trsv_lower_unit_t_dev(ctx, db->ldl_h->d_L, n, db->d_u, n, n, nrhs);
}

int32_t sdpx_cuda_db_solve(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    int32_t nrhs,
    double* x_col_major,
    const double* b_col_major
) {
    if (!ctx || !db || !db->valid || nrhs <= 0 || !x_col_major || !b_col_major) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n, m = db->m;
    int32_t total = n + m;

    if (nrhs > db->rhs_cap) {
        db_clear_solve_graphs(db);
        if (db->d_u) { ctx->api.cuMemFree(db->d_u); db->d_u = 0; }
        if (db->d_v) { ctx->api.cuMemFree(db->d_v); db->d_v = 0; }
        db->rhs_cap = 0;
        int32_t cap = std::max(nrhs, 4);
        if (!ctx->check_cu(ctx->api.cuMemAlloc(&db->d_u, static_cast<size_t>(n) * cap * sizeof(double)), "db_alloc(u)")) return 0;
        if (m > 0 && !ctx->check_cu(ctx->api.cuMemAlloc(&db->d_v, static_cast<size_t>(m) * cap * sizeof(double)), "db_alloc(v)")) return 0;
        db->rhs_cap = cap;
    }

    size_t u_bytes = static_cast<size_t>(n) * nrhs * sizeof(double);
    size_t v_bytes = static_cast<size_t>(m) * nrhs * sizeof(double);
    if (nrhs == 1) {
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_u, b_col_major, u_bytes, st), "db_h2d(u1)")) return 0;
        if (m > 0 && !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_v, b_col_major + n, v_bytes, st), "db_h2d(v1)")) return 0;
    } else {
        uint8_t* stage = ctx->ensure_stage(u_bytes + v_bytes);
        double* su = reinterpret_cast<double*>(stage);
        double* sv = su + static_cast<size_t>(n) * nrhs;
        for (int32_t c = 0; c < nrhs; ++c) {
            std::memcpy(su + static_cast<size_t>(c) * n, b_col_major + static_cast<size_t>(c) * total, static_cast<size_t>(n) * sizeof(double));
            if (m > 0) std::memcpy(sv + static_cast<size_t>(c) * m, b_col_major + static_cast<size_t>(c) * total + n, static_cast<size_t>(m) * sizeof(double));
        }
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_u, su, u_bytes, st), "db_h2d(u)")) return 0;
        if (m > 0 && !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_v, sv, v_bytes, st), "db_h2d(v)")) return 0;
    }

    // Optimization B: Capture & replay ~285 TRSV/GEMV kernels as a single CUDA Graph launch!
    bool can_graph = (nrhs == 1 || nrhs == 2) &&
                     ctx->api.cuStreamBeginCapture && ctx->api.cuStreamEndCapture &&
                     ctx->api.cuGraphInstantiateWithFlags && ctx->api.cuGraphLaunch &&
                     ctx->api.cuGraphDestroy;
    if (can_graph) {
        int gidx = nrhs - 1;
        if (!db->solve_graph[gidx]) {
            CUgraph graph = nullptr;
            if (ctx->api.cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
                launch_db_solve_kernels(ctx, db, nrhs);
                if (ctx->api.cuStreamEndCapture(st, &graph) == CUDA_SUCCESS && graph) {
                    CUgraphExec exec = nullptr;
                    if (ctx->api.cuGraphInstantiateWithFlags(&exec, graph, 0) == CUDA_SUCCESS && exec) {
                        db->solve_graph[gidx] = exec;
                    }
                    ctx->api.cuGraphDestroy(graph);
                }
            }
        }
        if (db->solve_graph[gidx]) {
            if (!ctx->check_cu(ctx->api.cuGraphLaunch(db->solve_graph[gidx], st), "db_graph_launch")) return 0;
        } else {
            launch_db_solve_kernels(ctx, db, nrhs);
        }
    } else {
        launch_db_solve_kernels(ctx, db, nrhs);
    }

    if (nrhs == 1) {
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(x_col_major, db->d_u, u_bytes, st), "db_d2h(u1)")) return 0;
        if (m > 0 && !ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(x_col_major + n, db->d_v, v_bytes, st), "db_d2h(v1)")) return 0;
        return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "db_solve_sync") ? 1 : 0;
    } else {
        uint8_t* stage = ctx->ensure_stage(u_bytes + v_bytes);
        double* su = reinterpret_cast<double*>(stage);
        double* sv = su + static_cast<size_t>(n) * nrhs;
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(su, db->d_u, u_bytes, st), "db_d2h(u)")) return 0;
        if (m > 0 && !ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(sv, db->d_v, v_bytes, st), "db_d2h(v)")) return 0;
        if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "db_solve_sync")) return 0;
        for (int32_t c = 0; c < nrhs; ++c) {
            std::memcpy(x_col_major + static_cast<size_t>(c) * total, su + static_cast<size_t>(c) * n, static_cast<size_t>(n) * sizeof(double));
            if (m > 0) std::memcpy(x_col_major + static_cast<size_t>(c) * total + n, sv + static_cast<size_t>(c) * m, static_cast<size_t>(m) * sizeof(double));
        }
        return 1;
    }
}

int32_t sdpx_cuda_db_residual_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* k_diag,
    const double* point_u,
    double* out_u,
    int32_t has_rhs
) {
    if (!ctx || !db || !db->valid || !k_diag || !point_u || !out_u) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    size_t n_bytes = static_cast<size_t>(n) * sizeof(double);

    CUdeviceptr d_x = db->d_res_x;
    CUdeviceptr d_y = db->d_res_y;

    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(db->d_diag, k_diag, n_bytes, st), "db_res_h2d(diag)")) return 0;
    db->diag_set = 1;
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_x, point_u, n_bytes, st), "db_res_h2d(x)")) return 0;
    if (has_rhs) {
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_y, out_u, n_bytes, st), "db_res_h2d(rhs)")) return 0;
    } else {
        ctx->api.cuMemsetD8Async(d_y, 0, n_bytes, st);
    }

    double neg_one = -1.0;
    void* args_col[] = { &n, &neg_one, &db->ldl_h->d_L, &db->d_diag, &d_x, &d_y };
    ctx->api.cuLaunchKernel(ctx->fn_symv_upper_col, (n + 7) / 8, 1, 1, 32, 8, 1, 0, st, args_col, nullptr);
    void* args_row[] = { &n, &neg_one, &db->ldl_h->d_L, &d_x, &d_y };
    ctx->api.cuLaunchKernel(ctx->fn_symv_upper_row, (n + 31) / 32, 1, 1, 32, 8, 1, 0, st, args_row, nullptr);

    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(out_u, d_y, n_bytes, st), "db_res_d2h(y)")) return 0;
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "db_res_sync") ? 1 : 0;
}

int32_t sdpx_cuda_db_residual_full(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* point,
    double* out,
    int32_t has_rhs
) {
    if (!ctx || !db || !db->valid || !db->diag_set || !point || !out) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t n = db->n;
    int32_t m = db->m;
    int32_t total = n + m;
    size_t tot_bytes = static_cast<size_t>(total) * sizeof(double);

    CUdeviceptr d_x = db->d_res_x;
    CUdeviceptr d_y = db->d_res_y;

    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_x, point, tot_bytes, st), "db_resf_h2d(x)")) return 0;
    if (has_rhs) {
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_y, out, tot_bytes, st), "db_resf_h2d(rhs)")) return 0;
    } else {
        ctx->api.cuMemsetD8Async(d_y, 0, tot_bytes, st);
    }

    // 1. y_u -= H * x_u (zero-atomic!)
    double neg_one = -1.0, pos_one = 1.0;
    void* args_col[] = { &n, &neg_one, &db->ldl_h->d_L, &db->d_diag, &d_x, &d_y };
    ctx->api.cuLaunchKernel(ctx->fn_symv_upper_col, (n + 7) / 8, 1, 1, 32, 8, 1, 0, st, args_col, nullptr);
    void* args_row[] = { &n, &neg_one, &db->ldl_h->d_L, &d_x, &d_y };
    ctx->api.cuLaunchKernel(ctx->fn_symv_upper_row, (n + 31) / 32, 1, 1, 32, 8, 1, 0, st, args_row, nullptr);

    // 2. If m > 0: y_u -= B * x_v; y_v -= B^T * x_u; if C != 0: y_v += C * x_v (100% zero-atomic!)
    if (m > 0) {
        CUdeviceptr d_xv = d_x + static_cast<size_t>(n) * sizeof(double);
        CUdeviceptr d_yv = d_y + static_cast<size_t>(n) * sizeof(double);
        int32_t one_rhs = 1;
        void* args_gn[] = { &n, &m, &neg_one, &db->d_B_orig, &n, &d_xv, &m, &pos_one, &d_y, &n, &one_rhs };
        ctx->api.cuLaunchKernel(ctx->fn_gemv_n, (n + 255) / 256, 1, 1, 256, 1, 1, 0, st, args_gn, nullptr);
        void* args_gt[] = { &n, &m, &neg_one, &db->d_B_orig, &n, &d_x, &n, &pos_one, &d_yv, &m, &one_rhs };
        ctx->api.cuLaunchKernel(ctx->fn_gemv_t, (m + 7) / 8, 1, 1, 32, 8, 1, 0, st, args_gt, nullptr);
        if (db->has_nonzero_c) {
            void* args_cc[] = { &m, &pos_one, &db->d_C_orig, &db->d_c_diag, &d_xv, &d_yv };
            ctx->api.cuLaunchKernel(ctx->fn_symv_upper_col, (m + 7) / 8, 1, 1, 32, 8, 1, 0, st, args_cc, nullptr);
            void* args_cr[] = { &m, &pos_one, &db->d_C_orig, &d_xv, &d_yv };
            ctx->api.cuLaunchKernel(ctx->fn_symv_upper_row, (m + 31) / 32, 1, 1, 32, 8, 1, 0, st, args_cr, nullptr);
        }
    }

    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(out, d_y, tot_bytes, st), "db_resf_d2h(y)")) return 0;
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "db_resf_sync") ? 1 : 0;
}

// ============================================================================
// PART E: Phase 2B + Optimization A Persistent GPU PSD Schur Assembly (f64)
// ============================================================================

SdpxCudaPsdSchur* sdpx_cuda_psd_schur_create(
    SdpxCudaCtx* ctx,
    int32_t n,
    int32_t n_cols,
    int32_t width,
    const int32_t* ap_ptr,
    const uint16_t* ap_q,
    const uint16_t* ap_p,
    const double* ap_val,
    const int32_t* col_ptr,
    const int32_t* col_pos,
    const double* col_val,
    const int32_t* col_map,
    const int32_t* global_col
) {
    if (!ctx || n <= 0 || n > 1024 || n_cols <= 0 || n_cols > 65535 || width <= 0 ||
        !ap_ptr || !col_ptr || !col_map) {
        return nullptr;
    }
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);

    int32_t svec_n = n * (n + 1) / 2;
    size_t nnz_ap = static_cast<size_t>(ap_ptr[width]);
    size_t nnz_col = static_cast<size_t>(col_ptr[n_cols]);

    // Choose batch width so temporary d_T (+ d_M if GEMM path) stays <= 128 MiB.
    // Use exact 139-bit INT8-RNS GEMM for n >= 128 (0.00 ulp accuracy + high Tensor Core throughput),
    // and shared-memory 16x16 upper-triangle tiled FP64 for n < 128!
    size_t per_col_bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(double);
    int32_t use_gemm = (n >= 128 && static_cast<int64_t>(width) * n * n >= (1LL << 21)) ? 1 : 0;
    size_t mul = use_gemm ? 2 : 1;
    size_t max_temp = 128ULL << 20;
    int32_t batch_w = static_cast<int32_t>(std::max<size_t>(1, std::min<size_t>(32768, std::min<size_t>(width, max_temp / (mul * per_col_bytes)))));

    size_t sz_dvec = static_cast<size_t>(svec_n) * static_cast<size_t>(width) * sizeof(double);
    size_t sz_T = static_cast<size_t>(batch_w) * per_col_bytes;
    size_t sz_M = use_gemm ? sz_T : 0;
    size_t sz_static = (static_cast<size_t>(width) + 1) * sizeof(int32_t)
                     + nnz_ap * (2 * sizeof(uint16_t) + sizeof(double))
                     + (static_cast<size_t>(n_cols) + 1) * sizeof(int32_t)
                     + nnz_col * (sizeof(int32_t) + sizeof(double))
                     + static_cast<size_t>(n_cols) * 2 * sizeof(int32_t)
                     + per_col_bytes;
    // Only the tiny static sparse descriptor stays resident per cone; d_Dvec, d_T, d_M, d_packed
    // are transiently allocated from ctx->dev_{a,b,c}_buf during eval() and released if large!
    size_t free_b = 0, total_b = 0;
    if (ctx->api.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS &&
        (sz_static + (128ULL << 20) > free_b || sz_dvec + sz_T + sz_M > (total_b / 2))) {
        ctx->last_err = "insufficient VRAM for GPU PSD Schur block";
        return nullptr;
    }

    auto ps = std::make_unique<SdpxCudaPsdSchur>();
    ps->n = n;
    ps->svec_n = svec_n;
    ps->n_cols = n_cols;
    ps->width = width;
    ps->batch_w = batch_w;
    ps->use_gemm = use_gemm;
    ps->owner = ctx;

    auto alloc_up = [&](CUdeviceptr& dst, const void* src, size_t bytes, const char* tag) -> bool {
        size_t sz = std::max<size_t>(bytes, 16);
        if (!ctx->check_cu(ctx->api.cuMemAlloc(&dst, sz), tag)) return false;
        if (src && bytes > 0) {
            if (!ctx->check_cu(ctx->api.cuMemcpyHtoD(dst, src, bytes), tag)) return false;
        }
        return true;
    };

    if (!alloc_up(ps->d_ap_ptr, ap_ptr, static_cast<size_t>(width + 1) * sizeof(int32_t), "psd(ap_ptr)") ||
        !alloc_up(ps->d_ap_q, ap_q, nnz_ap * sizeof(uint16_t), "psd(ap_q)") ||
        !alloc_up(ps->d_ap_p, ap_p, nnz_ap * sizeof(uint16_t), "psd(ap_p)") ||
        !alloc_up(ps->d_ap_val, ap_val, nnz_ap * sizeof(double), "psd(ap_val)") ||
        !alloc_up(ps->d_col_ptr, col_ptr, static_cast<size_t>(n_cols + 1) * sizeof(int32_t), "psd(col_ptr)") ||
        !alloc_up(ps->d_col_pos, col_pos, nnz_col * sizeof(int32_t), "psd(col_pos)") ||
        !alloc_up(ps->d_col_val, col_val, nnz_col * sizeof(double), "psd(col_val)") ||
        !alloc_up(ps->d_col_map, col_map, static_cast<size_t>(n_cols) * sizeof(int32_t), "psd(col_map)") ||
        (global_col && !alloc_up(ps->d_global_col, global_col, static_cast<size_t>(n_cols) * sizeof(int32_t), "psd(global_col)")) ||
        !alloc_up(ps->d_ginv, nullptr, per_col_bytes, "psd(ginv)")) {
        sdpx_cuda_psd_schur_destroy(ps.release());
        return nullptr;
    }
    return ps.release();
}

void sdpx_cuda_psd_schur_destroy(SdpxCudaPsdSchur* ps) {
    if (!ps) return;
    if (ps->owner) {
        auto& api = ps->owner->api;
        api.cuCtxSetCurrent(ps->owner->cu_ctx);
        auto fr = [&](CUdeviceptr& p) { if (p) { api.cuMemFree(p); p = 0; } };
        fr(ps->d_ap_ptr); fr(ps->d_ap_q); fr(ps->d_ap_p); fr(ps->d_ap_val);
        fr(ps->d_col_ptr); fr(ps->d_col_pos); fr(ps->d_col_val); fr(ps->d_col_map); fr(ps->d_global_col);
        fr(ps->d_ginv);
    }
    delete ps;
}

static void release_large_psd_scratch(SdpxCudaCtx* ctx) {
    constexpr size_t KEEP_MAX = 256ULL << 20;
    auto rel = [&](ScratchBuffer& b) {
        if (b.ptr && b.cap > KEEP_MAX) { ctx->api.cuMemFree(b.ptr); b = {}; }
    };
    rel(ctx->dev_a_buf);
    rel(ctx->dev_b_buf);
    rel(ctx->dev_c_buf);
}

static int32_t eval_psd_dvec_dev(
    SdpxCudaCtx* ctx,
    SdpxCudaPsdSchur* ps,
    const double* ginv_col_major,
    CUdeviceptr& d_Dvec_out
) {
    CUstream st = ctx->stream_compute;
    int32_t n = ps->n;
    int32_t svec_n = ps->svec_n;
    int32_t width = ps->width;
    size_t ginv_bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(double);
    size_t sz_dvec = static_cast<size_t>(svec_n) * static_cast<size_t>(width) * sizeof(double);
    size_t sz_T = align_up(static_cast<size_t>(ps->batch_w) * ginv_bytes, 256);
    size_t sz_TM = ps->use_gemm ? (2 * sz_T) : sz_T;
    if (!ctx->ensure_buf(ctx->dev_a_buf, std::max<size_t>(sz_dvec, 16)) ||
        !ctx->ensure_buf(ctx->dev_b_buf, std::max<size_t>(sz_TM, 16))) {
        return 0;
    }
    CUdeviceptr d_Dvec = ctx->dev_a_buf.ptr;
    CUdeviceptr d_T = ctx->dev_b_buf.ptr;
    CUdeviceptr d_M = d_T + sz_T;
    d_Dvec_out = d_Dvec;

    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(ps->d_ginv, ginv_col_major, ginv_bytes, st), "psd_h2d(ginv)")) return 0;

    int32_t ga_threads = (n <= 64) ? 64 : ((n <= 128) ? 128 : 256);
    for (int32_t c0 = 0; c0 < width; c0 += ps->batch_w) {
        int32_t bw = std::min(ps->batch_w, width - c0);
        size_t t_bytes = static_cast<size_t>(bw) * ginv_bytes;
        ctx->api.cuMemsetD8Async(d_T, 0, t_bytes, st);

        void* args_ga[] = {
            &n, &c0, &bw, &ps->d_ginv,
            &ps->d_ap_ptr, &ps->d_ap_q, &ps->d_ap_p, &ps->d_ap_val,
            &d_T
        };
        ctx->api.cuLaunchKernel(ctx->fn_psd_ga_batch, bw, 1, 1, ga_threads, 1, 1, 0, st, args_ga, nullptr);

        if (ps->use_gemm && static_cast<int64_t>(bw) * n * n >= (1LL << 21)) {
            int32_t m_rows = bw * n;
            if (!run_gemm_f64_dev_impl(
                    ctx, 'N', 'N', m_rows, n, n,
                    1.0, d_T, m_rows, ps->d_ginv, n,
                    0.0, d_M, m_rows,
                    0, false, nullptr)) {
                return 0;
            }
            void* args_pk[] = { &n, &svec_n, &c0, &bw, &width, &d_M, &d_Dvec };
            ctx->api.cuLaunchKernel(
                ctx->fn_psd_pack_svec,
                (bw + 15) / 16, (svec_n + 15) / 16, 1,
                16, 16, 1, 0, st, args_pk, nullptr
            );
        } else {
            int32_t tiles = (n + 15) / 16;
            void* args_dir[] = { &n, &c0, &bw, &width, &d_T, &ps->d_ginv, &d_Dvec };
            ctx->api.cuLaunchKernel(
                ctx->fn_psd_t_ginv_tiled,
                tiles, tiles, bw,
                16, 16, 1, 0, st, args_dir, nullptr
            );
        }
    }
    return 1;
}

int32_t sdpx_cuda_psd_schur_eval(
    SdpxCudaCtx* ctx,
    SdpxCudaPsdSchur* ps,
    const double* ginv_col_major,
    double* packed_out
) {
    if (!ctx || !ps || !ginv_col_major || !packed_out) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;

    int32_t n_cols = ps->n_cols;
    int32_t width = ps->width;
    size_t packed_bytes = (static_cast<size_t>(n_cols) * (static_cast<size_t>(n_cols) + 1) / 2) * sizeof(double);
    if (!ctx->ensure_buf(ctx->dev_c_buf, std::max<size_t>(packed_bytes, 16))) {
        release_large_psd_scratch(ctx);
        return 0;
    }
    CUdeviceptr d_Dvec = 0;
    if (!eval_psd_dvec_dev(ctx, ps, ginv_col_major, d_Dvec)) {
        release_large_psd_scratch(ctx);
        return 0;
    }
    CUdeviceptr d_packed = ctx->dev_c_buf.ptr;

    int32_t dot_tiles = (n_cols + 31) / 32;
    void* args_dot[] = {
        &n_cols, &width,
        &ps->d_col_ptr, &ps->d_col_pos, &ps->d_col_val, &ps->d_col_map,
        &d_Dvec, &d_packed
    };
    ctx->api.cuLaunchKernel(
        ctx->fn_psd_dot_packed,
        dot_tiles, dot_tiles, 1,
        32, 8, 1, 0, st, args_dot, nullptr
    );

    bool ok = ctx->d2h_pinned_sync(packed_out, d_packed, packed_bytes, st, "psd_d2h(packed)");
    release_large_psd_scratch(ctx);
    return ok ? 1 : 0;
}

int32_t sdpx_cuda_psd_schur_eval_add_db(
    SdpxCudaCtx* ctx,
    SdpxCudaPsdSchur* ps,
    const double* ginv_col_major,
    SdpxCudaDenseBlock* db,
    double scale
) {
    if (!ctx || !ps || !ginv_col_major || !db || !db->ldl_h || !ps->d_global_col) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    CUdeviceptr d_Dvec = 0;
    if (!eval_psd_dvec_dev(ctx, ps, ginv_col_major, d_Dvec)) {
        release_large_psd_scratch(ctx);
        return 0;
    }

    int32_t n_cols = ps->n_cols;
    int32_t width = ps->width;
    int32_t n_global = db->n;
    int32_t dot_tiles = (n_cols + 31) / 32;
    void* args_add[] = {
        &n_cols, &width, &n_global, &scale,
        &ps->d_col_ptr, &ps->d_col_pos, &ps->d_col_val, &ps->d_col_map, &ps->d_global_col,
        &d_Dvec, &db->ldl_h->d_L
    };
    ctx->api.cuLaunchKernel(
        ctx->fn_psd_dot_add_upper,
        dot_tiles, dot_tiles, 1,
        32, 8, 1, 0, st, args_add, nullptr
    );
    if (ctx->dev_a_buf.cap > (256ULL << 20)) {
        ctx->api.cuStreamSynchronize(st);
        release_large_psd_scratch(ctx);
    }
    return 1;
}

// ============================================================================
// PART F: Phase 3 Batched Shared-Memory Jacobi SVD (f64 PSD cones, dim <= 48)
// ============================================================================

int32_t sdpx_cuda_batched_svd_f64(
    SdpxCudaCtx* ctx,
    int32_t n_cones,
    const int32_t* dims,
    const int32_t* mat_offsets,
    const int32_t* s_offsets,
    int32_t total_mat_elems,
    int32_t total_s_elems,
    const double* a_concat,
    double* vt_concat,
    double* s_concat,
    int32_t* ok_out
) {
    if (!ctx || n_cones <= 0 || !dims || !mat_offsets || !s_offsets ||
        !a_concat || !vt_concat || !s_concat || !ok_out) {
        return 0;
    }
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;

    size_t sz_i32 = align_up(static_cast<size_t>(n_cones) * sizeof(int32_t), 256);
    size_t sz_mat = align_up(static_cast<size_t>(total_mat_elems) * sizeof(double), 256);
    size_t sz_s = align_up(static_cast<size_t>(total_s_elems) * sizeof(double), 256);
    size_t total_bytes = 4 * sz_i32 + 2 * sz_mat + sz_s;
    if (!ctx->ensure_buf(ctx->svd_buf, total_bytes)) return 0;

    CUdeviceptr base = ctx->svd_buf.ptr;
    CUdeviceptr d_dims = base;
    CUdeviceptr d_moff = d_dims + sz_i32;
    CUdeviceptr d_soff = d_moff + sz_i32;
    CUdeviceptr d_ok = d_soff + sz_i32;
    CUdeviceptr d_a = d_ok + sz_i32;
    CUdeviceptr d_vt = d_a + sz_mat;
    CUdeviceptr d_s = d_vt + sz_mat;

    size_t n_i32_bytes = static_cast<size_t>(n_cones) * sizeof(int32_t);
    size_t mat_bytes = static_cast<size_t>(total_mat_elems) * sizeof(double);
    size_t s_bytes = static_cast<size_t>(total_s_elems) * sizeof(double);

    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_dims, dims, n_i32_bytes, st), "svd_h2d(dims)") ||
        !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_moff, mat_offsets, n_i32_bytes, st), "svd_h2d(moff)") ||
        !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_soff, s_offsets, n_i32_bytes, st), "svd_h2d(soff)") ||
        !ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_a, a_concat, mat_bytes, st), "svd_h2d(A)")) {
        return 0;
    }

    void* args[] = { &n_cones, &d_dims, &d_moff, &d_soff, &d_a, &d_vt, &d_s, &d_ok };
    ctx->api.cuLaunchKernel(ctx->fn_batched_svd_f64, n_cones, 1, 1, 64, 1, 1, 0, st, args, nullptr);

    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(vt_concat, d_vt, mat_bytes, st), "svd_d2h(Vt)") ||
        !ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(s_concat, d_s, s_bytes, st), "svd_d2h(S)") ||
        !ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(ok_out, d_ok, n_i32_bytes, st), "svd_d2h(ok)")) {
        return 0;
    }
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "svd_sync") ? 1 : 0;
}

// ============================================================================
// PART G: Device-Resident Exact MPFR GEMM + Optimization C (SocPanel) +
//         Optimizations D, E, F (SdpxCudaMpfrMat: QR, LDL^T, Cholesky, LowerInv)
// ============================================================================

static int32_t run_mpfr_gemm_dev_impl(
    SdpxCudaCtx* ctx,
    int32_t in_limbs,
    int32_t out_limbs,
    char ta,
    char tb,
    int32_t m,
    int32_t n,
    int32_t k,
    CUdeviceptr d_a,
    int32_t lda,
    CUdeviceptr d_b,
    int32_t ldb,
    CUdeviceptr d_c,
    int32_t ldc,
    int32_t tri_mode,
    int32_t packed_upper,
    bool allow_k_equil
) {
    if (!ctx || in_limbs <= 0 || in_limbs > 16 || out_limbs <= 0 || out_limbs > 16) return 0;
    if (m <= 0 || n <= 0 || k <= 0) return 1;
    if (k > 131071) return 0;

    return rns14_gemm_dev_impl(
        ctx, in_limbs, out_limbs, ta, tb, m, n, k,
        d_a, lda, d_b, ldb, d_c, ldc,
        tri_mode, packed_upper, allow_k_equil, 0, nullptr
    );
}

// --- Optimization C: Persistent Device-Resident SocPanel + RNS14 GramAcc & GEMV ---

SdpxCudaSocPanel* sdpx_cuda_soc_panel_create(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t k,
    int32_t d,
    int32_t n_blocks,
    const int32_t* row_off,
    const int32_t* blk_dim,
    const int32_t* mat_off,
    int32_t total_mat_elems,
    const void* a_rows_host
) {
    if (!ctx || n_limbs <= 0 || n_limbs > 16 || k <= 0 || d <= 0 || n_blocks <= 0 ||
        !row_off || !blk_dim || !mat_off || !a_rows_host) {
        return nullptr;
    }
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);

    int32_t acc_limbs = std::min<int32_t>(n_limbs + 2, 16);
    size_t elem_bytes = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t acc_bytes = static_cast<size_t>(acc_limbs) * 8 + 8;
    size_t kd_bytes = static_cast<size_t>(k) * static_cast<size_t>(d) * elem_bytes;
    size_t packed_len = static_cast<size_t>(d) * (static_cast<size_t>(d) + 1) / 2;

    size_t est = 3 * kd_bytes + static_cast<size_t>(total_mat_elems) * elem_bytes +
                 2 * packed_len * acc_bytes + packed_len * elem_bytes + (128ULL << 20);
    size_t free_b = 0, total_b = 0;
    if (ctx->api.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS && est > free_b) {
        ctx->last_err = "insufficient VRAM for GPU SocPanel";
        return nullptr;
    }

    auto sp = std::make_unique<SdpxCudaSocPanel>();
    sp->n_limbs = n_limbs;
    sp->acc_limbs = acc_limbs;
    sp->k = k;
    sp->d = d;
    sp->n_blocks = n_blocks;
    sp->total_mat_elems = total_mat_elems;
    sp->owner = ctx;
    sp->h_lo.resize(k);
    sp->h_hi.resize(k);
    sp->h_ids.reserve(k);

    auto alloc_up = [&](CUdeviceptr& dst, const void* src, size_t bytes, const char* tag) -> bool {
        size_t sz = std::max<size_t>(bytes, 16);
        if (!ctx->check_cu(ctx->api.cuMemAlloc(&dst, sz), tag)) return false;
        if (src && bytes > 0) {
            if (!ctx->check_cu(ctx->api.cuMemcpyHtoD(dst, src, bytes), tag)) return false;
        }
        return true;
    };

    if (!alloc_up(sp->d_row_off, row_off, static_cast<size_t>(n_blocks) * sizeof(int32_t), "soc(row_off)") ||
        !alloc_up(sp->d_blk_dim, blk_dim, static_cast<size_t>(n_blocks) * sizeof(int32_t), "soc(blk_dim)") ||
        !alloc_up(sp->d_mat_off, mat_off, static_cast<size_t>(n_blocks) * sizeof(int32_t), "soc(mat_off)") ||
        !alloc_up(sp->d_M, nullptr, static_cast<size_t>(total_mat_elems) * elem_bytes, "soc(M)") ||
        !alloc_up(sp->d_A, a_rows_host, kd_bytes, "soc(A)") ||
        !alloc_up(sp->d_B, nullptr, kd_bytes, "soc(B)") ||
        !alloc_up(sp->d_B_grp, nullptr, kd_bytes, "soc(B_grp)") ||
        !alloc_up(sp->d_row_lo, nullptr, static_cast<size_t>(k) * sizeof(int32_t), "soc(lo)") ||
        !alloc_up(sp->d_row_hi, nullptr, static_cast<size_t>(k) * sizeof(int32_t), "soc(hi)") ||
        !alloc_up(sp->d_row_ids, nullptr, static_cast<size_t>(k) * sizeof(int32_t), "soc(ids)") ||
        !alloc_up(sp->d_bad, nullptr, sizeof(int32_t), "soc(bad)") ||
        !alloc_up(sp->d_G_tmp, nullptr, packed_len * acc_bytes, "soc(G_tmp)") ||
        !alloc_up(sp->d_G_acc, nullptr, packed_len * acc_bytes, "soc(G_acc)") ||
        !alloc_up(sp->d_G_out, nullptr, packed_len * elem_bytes, "soc(G_out)")) {
        sdpx_cuda_soc_panel_destroy(sp.release());
        return nullptr;
    }
    return sp.release();
}

void sdpx_cuda_soc_panel_destroy(SdpxCudaSocPanel* sp) {
    if (!sp) return;
    if (sp->owner) {
        auto& api = sp->owner->api;
        api.cuCtxSetCurrent(sp->owner->cu_ctx);
        auto fr = [&](CUdeviceptr& p) { if (p) { api.cuMemFree(p); p = 0; } };
        fr(sp->d_row_off); fr(sp->d_blk_dim); fr(sp->d_mat_off);
        fr(sp->d_M); fr(sp->d_A); fr(sp->d_B); fr(sp->d_B_grp);
        fr(sp->d_row_lo); fr(sp->d_row_hi); fr(sp->d_row_ids); fr(sp->d_bad);
        fr(sp->d_G_tmp); fr(sp->d_G_acc); fr(sp->d_G_out);
        fr(sp->d_gx.ptr); fr(sp->d_gy.ptr); fr(sp->d_gpart.ptr);
    }
    delete sp;
}

int32_t sdpx_cuda_soc_panel_eval_gram(
    SdpxCudaCtx* ctx,
    SdpxCudaSocPanel* sp,
    const void* m_blocks_host,
    void* gram_upper_col_major
) {
    if (!ctx || !sp || !m_blocks_host || !gram_upper_col_major) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;

    int32_t n_limbs = sp->n_limbs;
    int32_t k = sp->k;
    int32_t d = sp->d;
    int32_t n_blocks = sp->n_blocks;
    size_t elem_bytes = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t m_bytes = static_cast<size_t>(sp->total_mat_elems) * elem_bytes;

    // 1. Upload tiny per-block scaling matrices M_b -> GPU
    if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(sp->d_M, m_blocks_host, m_bytes, st), "soc_h2d(M)")) return 0;

    // 2. Scale all k rows in VRAM: d_B = M * d_A (compile-time zero-spill specialization!)
    {
        int slot = SdpxCudaCtx::mpfr_limb_slot(n_limbs);
        if (slot >= 0) {
            void* args_sc[] = {
                &n_blocks, &d,
                &sp->d_row_off, &sp->d_blk_dim, &sp->d_mat_off,
                &sp->d_M, &sp->d_A, &sp->d_B
            };
            ctx->api.cuLaunchKernel(
                ctx->fn_mpfr_soc_scale_n[slot],
                (d + 127) / 128, n_blocks, 1,
                128, 1, 1, 0, st, args_sc, nullptr
            );
        } else {
            void* args_sc[] = {
                &n_limbs, &n_blocks, &d,
                &sp->d_row_off, &sp->d_blk_dim, &sp->d_mat_off,
                &sp->d_M, &sp->d_A, &sp->d_B
            };
            ctx->api.cuLaunchKernel(
                ctx->fn_mpfr_soc_scale_rows,
                (d + 127) / 128, n_blocks, 1,
                128, 1, 1, 0, st, args_sc, nullptr
            );
        }
    }

    // 3. Zero-sync SDPviBe-style 100% Tensor-Core RNS14 GramAcc (+62 guard bits, 48 primes for 256b!)
    CUdeviceptr d_bad = 0;
    if (!rns14_gemm_dev_impl(
            ctx, n_limbs, n_limbs, 'N', 'T', d, d, k,
            sp->d_B, d, sp->d_B, d,
            sp->d_G_out, d, 1 /*upper*/, 1 /*packed*/, false, 0, &d_bad)) {
        return 0;
    }

    int32_t h_bad = 0;
    if (d_bad) ctx->api.cuMemcpyDtoHAsync(&h_bad, d_bad, sizeof(int32_t), st);
    int32_t packed_len = d * (d + 1) / 2;
    size_t packed_bytes = static_cast<size_t>(packed_len) * elem_bytes;
    uint8_t* stage = ctx->ensure_stage(packed_bytes);
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, sp->d_G_out, packed_bytes, st), "soc_d2h(gram)")) return 0;
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "soc_gram_sync")) return 0;
    if (h_bad != 0) return 0;

    uint8_t* dst = static_cast<uint8_t*>(gram_upper_col_major);
    size_t off = 0;
    for (int32_t j = 0; j < d; ++j) {
        size_t col_bytes = static_cast<size_t>(j + 1) * elem_bytes;
        std::memcpy(dst + static_cast<size_t>(j) * d * elem_bytes, stage + off, col_bytes);
        off += col_bytes;
    }
    return 1;
}

int32_t sdpx_cuda_soc_panel_gemv(
    SdpxCudaCtx* ctx,
    SdpxCudaSocPanel* sp,
    int32_t trans,
    const void* x_host,
    void* y_host
) {
    if (!ctx || !sp || !x_host || !y_host) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;

    int32_t in_limbs = sp->n_limbs;
    int slot = SdpxCudaCtx::mpfr_limb_slot(in_limbs);
    if (slot < 0) return 0;
    int32_t acc_limbs = std::min<int32_t>(2 * in_limbs, 16);
    int32_t k = sp->k;
    int32_t d = sp->d;
    size_t in_eb = static_cast<size_t>(in_limbs) * 8 + 8;
    size_t acc_eb = static_cast<size_t>(acc_limbs) * 8 + 8;

    if (!trans) {
        size_t x_bytes = static_cast<size_t>(d) * in_eb;
        size_t y_bytes = static_cast<size_t>(k) * in_eb;
        if (!ctx->ensure_buf(sp->d_gx, x_bytes) || !ctx->ensure_buf(sp->d_gy, y_bytes)) return 0;
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(sp->d_gx.ptr, x_host, x_bytes, st), "soc_gemv_n_h2d")) return 0;
        void* args[] = { &k, &d, &sp->d_A, &sp->d_gx.ptr, &sp->d_gy.ptr };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_soc_gemv_n[slot],
            (k + 3) / 4, 1, 1,
            32, 4, 1, 0, st, args, nullptr
        );
        return ctx->d2h_pinned_sync(y_host, sp->d_gy.ptr, y_bytes, st, "soc_gemv_n_d2h") ? 1 : 0;
    } else {
        size_t x_bytes = static_cast<size_t>(k) * in_eb;
        size_t y_bytes = static_cast<size_t>(d) * in_eb;
        int32_t n_chunks = std::min<int32_t>(32, std::max<int32_t>(1, k / 256));
        size_t part_bytes = static_cast<size_t>(n_chunks) * static_cast<size_t>(d) * acc_eb;
        if (!ctx->ensure_buf(sp->d_gx, x_bytes) ||
            !ctx->ensure_buf(sp->d_gy, y_bytes) ||
            !ctx->ensure_buf(sp->d_gpart, part_bytes)) {
            return 0;
        }
        if (!ctx->h2d_pinned_stream(sp->d_gx.ptr, x_host, x_bytes, st, "soc_gemv_t_h2d")) return 0;
        void* args1[] = { &k, &d, &n_chunks, &sp->d_A, &sp->d_gx.ptr, &sp->d_gpart.ptr };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_soc_gemv_t_part[slot],
            (d + 31) / 32, n_chunks, 1,
            32, 8, 1, 0, st, args1, nullptr
        );
        void* args2[] = { &d, &n_chunks, &sp->d_gpart.ptr, &sp->d_gy.ptr };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_soc_gemv_t_reduce[slot],
            (d + 63) / 64, 1, 1,
            64, 1, 1, 0, st, args2, nullptr
        );
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(y_host, sp->d_gy.ptr, y_bytes, st), "soc_gemv_t_d2h")) return 0;
        return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "soc_gemv_t_sync") ? 1 : 0;
    }
}

// --- Optimizations D, E, F: Device-Resident MPFR Matrix (QR / LDL / Cholesky / LowerInv) ---

SdpxCudaMpfrMat* sdpx_cuda_mpfr_mat_create(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t rows,
    int32_t cols
) {
    if (!ctx || n_limbs <= 0 || n_limbs > 16 || rows <= 0 || cols <= 0) return nullptr;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    size_t elem_bytes = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols) * elem_bytes;

    auto mat = std::make_unique<SdpxCudaMpfrMat>();
    mat->n_limbs = n_limbs;
    mat->rows = rows;
    mat->cols = cols;
    mat->owner = ctx;

    // Borrow from persistent 2-slot VRAM pool to eliminate WDDM cuMemAlloc/cuMemFree stalls!
    int slot = -1;
    for (int s = 0; s < 2; ++s) {
        if (!ctx->mpfr_pool[s].in_use) { slot = s; break; }
    }
    if (slot >= 0) {
        auto& ps = ctx->mpfr_pool[slot];
        if (bytes > ps.data.cap) {
            size_t free_b = 0, total_b = 0;
            if (ctx->api.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS &&
                bytes + (256ULL << 20) > free_b + ps.data.cap) {
                ctx->last_err = "insufficient VRAM for SdpxCudaMpfrMat";
                return nullptr;
            }
            if (!ctx->ensure_buf(ps.data, bytes)) return nullptr;
        }
        ps.in_use = true;
        mat->pool_slot = slot;
        mat->d_data = ps.data.ptr;
        mat->tmp1 = ps.tmp1; ps.tmp1 = {};
        mat->tmp2 = ps.tmp2; ps.tmp2 = {};
        mat->tmp3 = ps.tmp3; ps.tmp3 = {};
        mat->tmp4 = ps.tmp4; ps.tmp4 = {};
    } else {
        size_t free_b = 0, total_b = 0;
        if (ctx->api.cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS && bytes + (256ULL << 20) > free_b) {
            ctx->last_err = "insufficient VRAM for SdpxCudaMpfrMat";
            return nullptr;
        }
        if (!ctx->check_cu(ctx->api.cuMemAlloc(&mat->d_data, bytes), "mpfr_mat_alloc")) return nullptr;
    }

    int32_t zero_only = 1;
    void* args[] = { &n_limbs, &rows, &cols, &zero_only, &mat->d_data };
    ctx->api.cuLaunchKernel(
        ctx->fn_mpfr_mat_set_identity,
        (rows + 15) / 16, (cols + 15) / 16, 1,
        16, 16, 1, 0, ctx->stream_compute, args, nullptr
    );
    return mat.release();
}

void sdpx_cuda_mpfr_mat_destroy(SdpxCudaMpfrMat* mat) {
    if (!mat) return;
    if (mat->owner) {
        if (mat->pool_slot >= 0 && mat->pool_slot < 2) {
            auto& ps = mat->owner->mpfr_pool[mat->pool_slot];
            ps.tmp1 = mat->tmp1;
            ps.tmp2 = mat->tmp2;
            ps.tmp3 = mat->tmp3;
            ps.tmp4 = mat->tmp4;
            ps.in_use = false;
        } else {
            auto& api = mat->owner->api;
            api.cuCtxSetCurrent(mat->owner->cu_ctx);
            auto fr = [&](CUdeviceptr& p) { if (p) { api.cuMemFree(p); p = 0; } };
            fr(mat->d_data);
            fr(mat->tmp1.ptr); fr(mat->tmp2.ptr); fr(mat->tmp3.ptr); fr(mat->tmp4.ptr);
        }
    }
    delete mat;
}

int32_t sdpx_cuda_mpfr_mat_upload_rect(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat,
    int32_t r0,
    int32_t c0,
    int32_t mr,
    int32_t nc,
    const void* host_src,
    int32_t ld_src
) {
    if (!ctx || !mat || !host_src || mr <= 0 || nc <= 0 || r0 < 0 || c0 < 0 ||
        r0 + mr > mat->rows || c0 + nc > mat->cols || ld_src < mr) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t eb = static_cast<size_t>(mat->n_limbs) * 8 + 8;
    if (r0 == 0 && mr == mat->rows && ld_src == mat->rows) {
        size_t bytes = static_cast<size_t>(mr) * nc * eb;
        CUdeviceptr dst = mat->d_data + static_cast<size_t>(c0) * mat->rows * eb;
        return ctx->h2d_pinned_stream(dst, host_src, bytes, st, "mpfr_mat_h2d") ? 1 : 0;
    }
    const uint8_t* src = static_cast<const uint8_t*>(host_src);
    size_t col_bytes = static_cast<size_t>(mr) * eb;
    for (int32_t j = 0; j < nc; ++j) {
        CUdeviceptr dst = mat->d_data + (static_cast<size_t>(c0 + j) * mat->rows + r0) * eb;
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(dst, src + static_cast<size_t>(j) * ld_src * eb, col_bytes, st), "mpfr_mat_h2d_col")) {
            return 0;
        }
    }
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "mpfr_mat_h2d_sync") ? 1 : 0;
}

int32_t sdpx_cuda_mpfr_mat_download_rect(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat,
    int32_t r0,
    int32_t c0,
    int32_t mr,
    int32_t nc,
    void* host_dst,
    int32_t ld_dst
) {
    if (!ctx || !mat || !host_dst || mr <= 0 || nc <= 0 || r0 < 0 || c0 < 0 ||
        r0 + mr > mat->rows || c0 + nc > mat->cols || ld_dst < mr) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t eb = static_cast<size_t>(mat->n_limbs) * 8 + 8;
    if (r0 == 0 && mr == mat->rows && ld_dst == mat->rows) {
        size_t bytes = static_cast<size_t>(mr) * nc * eb;
        CUdeviceptr src = mat->d_data + static_cast<size_t>(c0) * mat->rows * eb;
        return ctx->d2h_pinned_sync(host_dst, src, bytes, st, "mpfr_mat_d2h") ? 1 : 0;
    }
    uint8_t* dst = static_cast<uint8_t*>(host_dst);
    size_t col_bytes = static_cast<size_t>(mr) * eb;
    for (int32_t j = 0; j < nc; ++j) {
        CUdeviceptr src = mat->d_data + (static_cast<size_t>(c0 + j) * mat->rows + r0) * eb;
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(dst + static_cast<size_t>(j) * ld_dst * eb, src, col_bytes, st), "mpfr_mat_d2h_col")) {
            return 0;
        }
    }
    return ctx->check_cu(ctx->api.cuStreamSynchronize(st), "mpfr_mat_d2h_sync") ? 1 : 0;
}

int32_t sdpx_cuda_mpfr_mat_set_identity(SdpxCudaCtx* ctx, SdpxCudaMpfrMat* mat) {
    if (!ctx || !mat) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    int32_t zero_only = 0;
    void* args[] = { &mat->n_limbs, &mat->rows, &mat->cols, &zero_only, &mat->d_data };
    ctx->api.cuLaunchKernel(
        ctx->fn_mpfr_mat_set_identity,
        (mat->rows + 15) / 16, (mat->cols + 15) / 16, 1,
        16, 16, 1, 0, ctx->stream_compute, args, nullptr
    );
    return 1;
}

int32_t sdpx_cuda_mpfr_mat_qr_update(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat,
    int32_t r0,
    int32_t c0,
    int32_t rem_r,
    int32_t rem_c,
    int32_t nb,
    const void* v_host,
    const void* t_host,
    int32_t trans_t
) {
    if (!ctx || !mat || !v_host || !t_host || rem_r <= 0 || rem_c <= 0 || nb <= 0) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t nl = mat->n_limbs;
    size_t eb = static_cast<size_t>(nl) * 8 + 8;

    size_t v_bytes = static_cast<size_t>(rem_r) * nb * eb;
    size_t t_bytes = static_cast<size_t>(nb) * nb * eb;
    size_t w_bytes = static_cast<size_t>(nb) * rem_c * eb;
    size_t p_bytes = static_cast<size_t>(rem_r) * rem_c * eb;
    size_t vt_off = align_up(v_bytes, 256);

    if (!ctx->ensure_buf(mat->tmp1, vt_off + t_bytes) ||
        !ctx->ensure_buf(mat->tmp2, w_bytes) ||
        !ctx->ensure_buf(mat->tmp3, w_bytes) ||
        !ctx->ensure_buf(mat->tmp4, p_bytes)) {
        return 0;
    }
    CUdeviceptr d_v = mat->tmp1.ptr;
    CUdeviceptr d_t = mat->tmp1.ptr + vt_off;
    CUdeviceptr d_w1 = mat->tmp2.ptr;
    CUdeviceptr d_w2 = mat->tmp3.ptr;
    CUdeviceptr d_p = mat->tmp4.ptr;
    CUdeviceptr d_sub = mat->d_data + (static_cast<size_t>(c0) * mat->rows + r0) * eb;

    if (!ctx->check_cu(ctx->api.cuMemcpyHtoD(d_v, v_host, v_bytes), "qr_h2d(V)") ||
        !ctx->check_cu(ctx->api.cuMemcpyHtoD(d_t, t_host, t_bytes), "qr_h2d(T)")) {
        return 0;
    }

    // 1. W1 = V^T * mat[r0..r0+rem_r, c0..c0+rem_c]  (nb x rem_c)
    if (!run_mpfr_gemm_dev_impl(ctx, nl, nl, 'T', 'N', nb, rem_c, rem_r, d_v, rem_r, d_sub, mat->rows, d_w1, nb, 0, 0, true)) return 0;
    // 2. W2 = op(T) * W1  (nb x rem_c)
    if (!run_mpfr_gemm_dev_impl(ctx, nl, nl, trans_t ? 'T' : 'N', 'N', nb, rem_c, nb, d_t, nb, d_w1, nb, d_w2, nb, 0, 0, true)) return 0;
    // 3. P = V * W2  (rem_r x rem_c)
    if (!run_mpfr_gemm_dev_impl(ctx, nl, nl, 'N', 'N', rem_r, rem_c, nb, d_v, rem_r, d_w2, nb, d_p, rem_r, 0, 0, true)) return 0;
    // 4. mat[r0..r0+rem_r, c0..c0+rem_c] -= P
    {
        int32_t tri_mode = 0, mode = 0;
        void* args[] = { &nl, &rem_r, &rem_c, &r0, &c0, &mat->rows, &rem_r, &tri_mode, &mode, &d_p, &mat->d_data };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_mat_sub_neg,
            (rem_r + 15) / 16, (rem_c + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return 1;
}

int32_t sdpx_cuda_mpfr_mat_schur_sub_lower(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat,
    int32_t pe,
    int32_t rem,
    int32_t b,
    const void* w21_host,
    int32_t ldw,
    const void* l21_host,
    int32_t ldl
) {
    if (!ctx || !mat || !w21_host || !l21_host || rem <= 0 || b <= 0 || pe < 0 || pe + rem > mat->rows) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t nl = mat->n_limbs;
    size_t eb = static_cast<size_t>(nl) * 8 + 8;

    bool same = (w21_host == l21_host && ldw == ldl);
    size_t panel_bytes = static_cast<size_t>(rem) * b * eb;
    size_t p_bytes = static_cast<size_t>(rem) * rem * eb;
    if (!ctx->ensure_buf(mat->tmp1, panel_bytes) ||
        (!same && !ctx->ensure_buf(mat->tmp2, panel_bytes)) ||
        !ctx->ensure_buf(mat->tmp3, p_bytes)) {
        return 0;
    }

    auto upload_panel = [&](CUdeviceptr dst, const void* src, int32_t ld, const char* tag) -> bool {
        if (ld == rem) {
            return ctx->check_cu(ctx->api.cuMemcpyHtoD(dst, src, panel_bytes), tag);
        }
        uint8_t* stage = ctx->ensure_stage(panel_bytes);
        const uint8_t* sp = static_cast<const uint8_t*>(src);
        size_t col_b = static_cast<size_t>(rem) * eb;
        for (int32_t j = 0; j < b; ++j) {
            std::memcpy(stage + static_cast<size_t>(j) * col_b, sp + static_cast<size_t>(j) * ld * eb, col_b);
        }
        return ctx->check_cu(ctx->api.cuMemcpyHtoD(dst, stage, panel_bytes), tag);
    };

    CUdeviceptr d_w = mat->tmp1.ptr;
    CUdeviceptr d_l = same ? d_w : mat->tmp2.ptr;
    CUdeviceptr d_p = mat->tmp3.ptr;

    if (!upload_panel(d_w, w21_host, ldw, "schur_h2d(W21)")) return 0;
    if (!same && !upload_panel(d_l, l21_host, ldl, "schur_h2d(L21)")) return 0;

    // P = W21 * L21^T (lower triangle only!)
    if (!run_mpfr_gemm_dev_impl(ctx, nl, nl, 'N', 'T', rem, rem, b, d_w, rem, d_l, rem, d_p, rem, -1 /*lower*/, 0, true)) {
        return 0;
    }
    // mat[pe..pe+rem, pe..pe+rem] -= P (lower triangle only!)
    {
        int32_t tri_mode = -1, mode = 0;
        void* args[] = { &nl, &rem, &rem, &pe, &pe, &mat->rows, &rem, &tri_mode, &mode, &d_p, &mat->d_data };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_mat_sub_neg,
            (rem + 15) / 16, (rem + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return 1;
}

int32_t sdpx_cuda_mpfr_lower_inv_step(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat_l,
    SdpxCudaMpfrMat* mat_x,
    int32_t k0,
    int32_t n1,
    int32_t n2
) {
    if (!ctx || !mat_l || !mat_x || mat_l->n_limbs != mat_x->n_limbs || mat_l->rows != mat_x->rows ||
        n1 <= 0 || n2 <= 0 || k0 < 0 || k0 + n1 + n2 > mat_l->rows) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    int32_t nl = mat_l->n_limbs;
    int32_t n = mat_l->rows;
    int32_t k1 = k0 + n1;
    size_t eb = static_cast<size_t>(nl) * 8 + 8;
    size_t t_bytes = static_cast<size_t>(n2) * n1 * eb;

    if (!ctx->ensure_buf(mat_x->tmp1, t_bytes) ||
        !ctx->ensure_buf(mat_x->tmp2, t_bytes)) {
        return 0;
    }
    CUdeviceptr d_L21 = mat_l->d_data + (static_cast<size_t>(k0) * n + k1) * eb;
    CUdeviceptr d_X11 = mat_x->d_data + (static_cast<size_t>(k0) * n + k0) * eb;
    CUdeviceptr d_X22 = mat_x->d_data + (static_cast<size_t>(k1) * n + k1) * eb;
    CUdeviceptr d_T = mat_x->tmp1.ptr;
    CUdeviceptr d_P = mat_x->tmp2.ptr;

    // 1. T = L21 * X11 (n2 x n1)
    if (!run_mpfr_gemm_dev_impl(ctx, nl, nl, 'N', 'N', n2, n1, n1, d_L21, n, d_X11, n, d_T, n2, 0, 0, true)) return 0;
    // 2. P = X22 * T (n2 x n1)
    if (!run_mpfr_gemm_dev_impl(ctx, nl, nl, 'N', 'N', n2, n1, n2, d_X22, n, d_T, n2, d_P, n2, 0, 0, true)) return 0;
    // 3. X[k1..k1+n2, k0..k0+n1] = -P
    {
        int32_t tri_mode = 0, mode = 1;
        void* args[] = { &nl, &n2, &n1, &k1, &k0, &n, &n2, &tri_mode, &mode, &d_P, &mat_x->d_data };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_mat_sub_neg,
            (n2 + 15) / 16, (n1 + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return 1;
}

// ============================================================================
// PART J: SDPviBe-Inspired 100% VRAM-Resident Recursive MPFR Linear Algebra
//         (Cholesky, Lower Inverse, Fused SPD Inverse, Leaf SPD LDL^T, TRSM)
// ============================================================================

// Dispatch small recursion-leaf MPFR GEMMs to a single-launch register-resident CUDA kernel
// (avoiding 17-op RNS14 launch overhead on tiny 16x16..64x64 blocks!), and large GEMMs to RNS14 Tensor Cores!
static bool gpu_mpfr_gemm_fast(
    SdpxCudaCtx* ctx,
    int32_t nl,
    char ta,
    char tb,
    int32_t m,
    int32_t n,
    int32_t k,
    CUdeviceptr d_a,
    int32_t lda,
    CUdeviceptr d_b,
    int32_t ldb,
    CUdeviceptr d_c,
    int32_t ldc,
    int32_t tri_mode,
    bool allow_k_equil
) {
    int slot = SdpxCudaCtx::mpfr_limb_slot(nl);
    int64_t work = static_cast<int64_t>(m) * static_cast<int64_t>(n) * static_cast<int64_t>(k);
    int64_t thresh = (nl <= 4) ? 262144LL : ((nl <= 8) ? 65536LL : 32768LL);
    if (slot >= 0 && work <= thresh) {
        int32_t ta_t = (ta == 'T' || ta == 't') ? 1 : 0;
        int32_t tb_t = (tb == 'T' || tb == 't') ? 1 : 0;
        void* args[] = { &m, &n, &k, &ta_t, &tb_t, &tri_mode, &d_a, &lda, &d_b, &ldb, &d_c, &ldc };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_gemm_small[slot],
            (m + 15) / 16, (n + 15) / 16, 1,
            16, 16, 1, 0, ctx->stream_compute, args, nullptr
        );
        return true;
    }
    return rns14_gemm_dev_impl(ctx, nl, nl, ta, tb, m, n, k, d_a, lda, d_b, ldb, d_c, ldc, tri_mode, 0, allow_k_equil, 0, nullptr) != 0;
}

static bool gpu_mpfr_trsm_right_dev(
    SdpxCudaCtx* ctx,
    int32_t nl,
    int32_t m,
    int32_t n,
    CUdeviceptr d_L,
    int32_t ldL,
    CUdeviceptr d_B,
    int32_t ldB,
    int32_t unit_diag,
    CUdeviceptr d_tmp
) {
    if (m <= 0 || n <= 0) return true;
    int slot = SdpxCudaCtx::mpfr_limb_slot(nl);
    if (slot < 0) return false;
    CUstream st = ctx->stream_compute;
    int32_t base = (nl >= 8) ? 16 : 32;
    if (n <= base) {
        void* args[] = { &m, &n, &ldL, &d_L, &ldB, &d_B, &unit_diag };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_trsv_right_tile[slot],
            (m + 127) / 128, 1, 1,
            128, 1, 1, 0, st, args, nullptr
        );
        return true;
    }
    size_t eb = static_cast<size_t>(nl) * 8 + 8;
    int32_t n1 = n / 2;
    int32_t n2 = n - n1;
    CUdeviceptr d_L21 = d_L + static_cast<size_t>(n1) * eb;
    CUdeviceptr d_L22 = d_L + (static_cast<size_t>(n1) * ldL + n1) * eb;
    CUdeviceptr d_B2 = d_B + static_cast<size_t>(n1) * ldB * eb;

    if (!gpu_mpfr_trsm_right_dev(ctx, nl, m, n1, d_L, ldL, d_B, ldB, unit_diag, d_tmp)) return false;
    if (!gpu_mpfr_gemm_fast(ctx, nl, 'N', 'T', m, n2, n1, d_B, ldB, d_L21, ldL, d_tmp, m, 0, true)) return false;
    {
        int32_t zero_i = 0, tri_mode = 0, mode = 0;
        void* args[] = { &nl, &m, &n2, &zero_i, &zero_i, &ldB, &m, &tri_mode, &mode, &d_tmp, &d_B2 };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_mat_sub_neg,
            (m + 15) / 16, (n2 + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return gpu_mpfr_trsm_right_dev(ctx, nl, m, n2, d_L22, ldL, d_B2, ldB, unit_diag, d_tmp);
}

static bool gpu_mpfr_trsm_left_dev(
    SdpxCudaCtx* ctx,
    int32_t nl,
    int32_t n,
    int32_t nrhs,
    CUdeviceptr d_L,
    int32_t ldL,
    CUdeviceptr d_B,
    int32_t ldB,
    int32_t trans_l,
    int32_t unit_diag,
    CUdeviceptr d_tmp
) {
    if (n <= 0 || nrhs <= 0) return true;
    int slot = SdpxCudaCtx::mpfr_limb_slot(nl);
    if (slot < 0) return false;
    CUstream st = ctx->stream_compute;
    int32_t base = (nl >= 8) ? 16 : 32;
    if (n <= base) {
        void* args[] = { &n, &nrhs, &ldL, &d_L, &ldB, &d_B, &trans_l, &unit_diag };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_trsv_left_tile[slot],
            (nrhs + 127) / 128, 1, 1,
            128, 1, 1, 0, st, args, nullptr
        );
        return true;
    }
    size_t eb = static_cast<size_t>(nl) * 8 + 8;
    int32_t n1 = n / 2;
    int32_t n2 = n - n1;
    CUdeviceptr d_L21 = d_L + static_cast<size_t>(n1) * eb;
    CUdeviceptr d_L22 = d_L + (static_cast<size_t>(n1) * ldL + n1) * eb;
    CUdeviceptr d_B2 = d_B + static_cast<size_t>(n1) * eb;

    if (!trans_l) {
        if (!gpu_mpfr_trsm_left_dev(ctx, nl, n1, nrhs, d_L, ldL, d_B, ldB, 0, unit_diag, d_tmp)) return false;
        if (!gpu_mpfr_gemm_fast(ctx, nl, 'N', 'N', n2, nrhs, n1, d_L21, ldL, d_B, ldB, d_tmp, n2, 0, true)) return false;
        {
            int32_t zero_i = 0, tri_mode = 0, mode = 0;
            void* args[] = { &nl, &n2, &nrhs, &zero_i, &zero_i, &ldB, &n2, &tri_mode, &mode, &d_tmp, &d_B2 };
            ctx->api.cuLaunchKernel(
                ctx->fn_mpfr_mat_sub_neg,
                (n2 + 15) / 16, (nrhs + 15) / 16, 1,
                16, 16, 1, 0, st, args, nullptr
            );
        }
        return gpu_mpfr_trsm_left_dev(ctx, nl, n2, nrhs, d_L22, ldL, d_B2, ldB, 0, unit_diag, d_tmp);
    } else {
        if (!gpu_mpfr_trsm_left_dev(ctx, nl, n2, nrhs, d_L22, ldL, d_B2, ldB, 1, unit_diag, d_tmp)) return false;
        if (!gpu_mpfr_gemm_fast(ctx, nl, 'T', 'N', n1, nrhs, n2, d_L21, ldL, d_B2, ldB, d_tmp, n1, 0, true)) return false;
        {
            int32_t zero_i = 0, tri_mode = 0, mode = 0;
            void* args[] = { &nl, &n1, &nrhs, &zero_i, &zero_i, &ldB, &n1, &tri_mode, &mode, &d_tmp, &d_B };
            ctx->api.cuLaunchKernel(
                ctx->fn_mpfr_mat_sub_neg,
                (n1 + 15) / 16, (nrhs + 15) / 16, 1,
                16, 16, 1, 0, st, args, nullptr
            );
        }
        return gpu_mpfr_trsm_left_dev(ctx, nl, n1, nrhs, d_L, ldL, d_B, ldB, 1, unit_diag, d_tmp);
    }
}

static bool gpu_mpfr_chol_dev(
    SdpxCudaCtx* ctx,
    int32_t nl,
    int32_t n,
    CUdeviceptr d_A,
    int32_t ldA,
    CUdeviceptr d_tmp,
    CUdeviceptr d_fail
) {
    if (n <= 0) return true;
    int slot = SdpxCudaCtx::mpfr_limb_slot(nl);
    if (slot < 0) return false;
    CUstream st = ctx->stream_compute;
    int32_t base = (nl >= 8) ? 16 : 32;
    if (n <= base) {
        void* args[] = { &n, &ldA, &d_A, &d_fail };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_chol_tile_32[slot], 1, 1, 1, 256, 1, 1, 0, st, args, nullptr);
        return true;
    }
    size_t eb = static_cast<size_t>(nl) * 8 + 8;
    int32_t n1 = n / 2;
    int32_t n2 = n - n1;
    CUdeviceptr d_A21 = d_A + static_cast<size_t>(n1) * eb;
    CUdeviceptr d_A22 = d_A + (static_cast<size_t>(n1) * ldA + n1) * eb;

    if (!gpu_mpfr_chol_dev(ctx, nl, n1, d_A, ldA, d_tmp, d_fail)) return false;
    if (!gpu_mpfr_trsm_right_dev(ctx, nl, n2, n1, d_A, ldA, d_A21, ldA, 0, d_tmp)) return false;
    if (!gpu_mpfr_gemm_fast(ctx, nl, 'N', 'T', n2, n2, n1, d_A21, ldA, d_A21, ldA, d_tmp, n2, -1 /*lower*/, false)) return false;
    {
        int32_t zero_i = 0, tri_mode = -1, mode = 0;
        void* args[] = { &nl, &n2, &n2, &zero_i, &zero_i, &ldA, &n2, &tri_mode, &mode, &d_tmp, &d_A22 };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_mat_sub_neg,
            (n2 + 15) / 16, (n2 + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return gpu_mpfr_chol_dev(ctx, nl, n2, d_A22, ldA, d_tmp, d_fail);
}

static bool gpu_mpfr_lower_inv_dev(
    SdpxCudaCtx* ctx,
    int32_t nl,
    int32_t n,
    CUdeviceptr d_L,
    int32_t ldL,
    CUdeviceptr d_X,
    int32_t ldX,
    CUdeviceptr d_tmp1,
    CUdeviceptr d_tmp2
) {
    if (n <= 0) return true;
    int slot = SdpxCudaCtx::mpfr_limb_slot(nl);
    if (slot < 0) return false;
    CUstream st = ctx->stream_compute;
    int32_t base = (nl >= 8) ? 16 : 32;
    if (n <= base) {
        void* args[] = { &n, &ldL, &d_L, &ldX, &d_X };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_trinv_tile_32[slot], 1, 1, 1, 32, 1, 1, 0, st, args, nullptr);
        return true;
    }
    size_t eb = static_cast<size_t>(nl) * 8 + 8;
    int32_t n1 = n / 2;
    int32_t n2 = n - n1;
    CUdeviceptr d_L21 = d_L + static_cast<size_t>(n1) * eb;
    CUdeviceptr d_L22 = d_L + (static_cast<size_t>(n1) * ldL + n1) * eb;
    CUdeviceptr d_X21 = d_X + static_cast<size_t>(n1) * eb;
    CUdeviceptr d_X22 = d_X + (static_cast<size_t>(n1) * ldX + n1) * eb;

    if (!gpu_mpfr_lower_inv_dev(ctx, nl, n1, d_L, ldL, d_X, ldX, d_tmp1, d_tmp2)) return false;
    if (!gpu_mpfr_lower_inv_dev(ctx, nl, n2, d_L22, ldL, d_X22, ldX, d_tmp1, d_tmp2)) return false;
    if (!gpu_mpfr_gemm_fast(ctx, nl, 'N', 'N', n2, n1, n1, d_L21, ldL, d_X, ldX, d_tmp1, n2, 0, true)) return false;
    if (!gpu_mpfr_gemm_fast(ctx, nl, 'N', 'N', n2, n1, n2, d_X22, ldX, d_tmp1, n2, d_tmp2, n2, 0, true)) return false;
    {
        int32_t zero_i = 0, tri_mode = 0, mode = 1;
        void* args[] = { &nl, &n2, &n1, &zero_i, &zero_i, &ldX, &n2, &tri_mode, &mode, &d_tmp2, &d_X21 };
        ctx->api.cuLaunchKernel(
            ctx->fn_mpfr_mat_sub_neg,
            (n2 + 15) / 16, (n1 + 15) / 16, 1,
            16, 16, 1, 0, st, args, nullptr
        );
    }
    return true;
}

int32_t sdpx_cuda_mpfr_cholesky(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    void* a_inout
) {
    if (!ctx || !a_inout || n_limbs <= 0 || n_limbs > 16 || n <= 0) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t eb = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t mat_bytes = static_cast<size_t>(n) * n * eb;
    int32_t h = (n + 1) / 2;
    size_t tmp_bytes = align_up(static_cast<size_t>(h) * h * eb, 256);

    if (!ctx->ensure_buf(ctx->dev_a_buf, mat_bytes) ||
        !ctx->ensure_buf(ctx->dev_b_buf, tmp_bytes + 256)) {
        return 0;
    }
    CUdeviceptr d_A = ctx->dev_a_buf.ptr;
    CUdeviceptr d_tmp = ctx->dev_b_buf.ptr;
    CUdeviceptr d_fail = d_tmp + tmp_bytes;

    if (!ctx->h2d_pinned_stream(d_A, a_inout, mat_bytes, st, "mpfr_chol_h2d")) return 0;
    ctx->api.cuMemsetD8Async(d_fail, 0, sizeof(int32_t), st);

    if (!gpu_mpfr_chol_dev(ctx, n_limbs, n, d_A, n, d_tmp, d_fail)) return 0;
    {
        int32_t mode = 0; // zero strict upper
        void* args[] = { &n_limbs, &n, &n, &mode, &d_A };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_tri_fixup, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args, nullptr);
    }

    int32_t h_fail = 0;
    ctx->api.cuMemcpyDtoHAsync(&h_fail, d_fail, sizeof(int32_t), st);
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "mpfr_chol_fail_sync")) return 0;
    if (h_fail != 0) return -1;

    if (!ctx->d2h_pinned_sync(a_inout, d_A, mat_bytes, st, "mpfr_chol_d2h")) return 0;
    return 1;
}

int32_t sdpx_cuda_mpfr_lower_inv(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    const void* l_host,
    void* li_out
) {
    if (!ctx || !l_host || !li_out || n_limbs <= 0 || n_limbs > 16 || n <= 0) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t eb = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t mat_bytes = static_cast<size_t>(n) * n * eb;
    int32_t h1 = n / 2, h2 = n - h1;
    size_t half_bytes = align_up(static_cast<size_t>(h2) * std::max(1, h1) * eb, 256);

    if (!ctx->ensure_buf(ctx->dev_a_buf, mat_bytes) ||
        !ctx->ensure_buf(ctx->dev_c_buf, mat_bytes) ||
        !ctx->ensure_buf(ctx->dev_b_buf, 2 * half_bytes + 256)) {
        return 0;
    }
    CUdeviceptr d_L = ctx->dev_a_buf.ptr;
    CUdeviceptr d_X = ctx->dev_c_buf.ptr;
    CUdeviceptr d_tmp1 = ctx->dev_b_buf.ptr;
    CUdeviceptr d_tmp2 = d_tmp1 + half_bytes;

    if (!ctx->h2d_pinned_stream(d_L, l_host, mat_bytes, st, "mpfr_linv_h2d")) return 0;
    {
        int32_t zero_only = 1;
        void* args[] = { &n_limbs, &n, &n, &zero_only, &d_X };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_mat_set_identity, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args, nullptr);
    }

    if (!gpu_mpfr_lower_inv_dev(ctx, n_limbs, n, d_L, n, d_X, n, d_tmp1, d_tmp2)) return 0;
    return ctx->d2h_pinned_sync(li_out, d_X, mat_bytes, st, "mpfr_linv_d2h") ? 1 : 0;
}

int32_t sdpx_cuda_mpfr_spd_inverse(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    const void* l_host,
    void* inv_out
) {
    if (!ctx || !l_host || !inv_out || n_limbs <= 0 || n_limbs > 16 || n <= 0) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t eb = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t mat_bytes = static_cast<size_t>(n) * n * eb;
    int32_t h1 = n / 2, h2 = n - h1;
    size_t half_bytes = align_up(static_cast<size_t>(h2) * std::max(1, h1) * eb, 256);

    if (!ctx->ensure_buf(ctx->dev_a_buf, mat_bytes) ||
        !ctx->ensure_buf(ctx->dev_c_buf, mat_bytes) ||
        !ctx->ensure_buf(ctx->dev_b_buf, 2 * half_bytes + 256)) {
        return 0;
    }
    CUdeviceptr d_L = ctx->dev_a_buf.ptr;
    CUdeviceptr d_X = ctx->dev_c_buf.ptr;
    CUdeviceptr d_tmp1 = ctx->dev_b_buf.ptr;
    CUdeviceptr d_tmp2 = d_tmp1 + half_bytes;

    if (!ctx->h2d_pinned_stream(d_L, l_host, mat_bytes, st, "mpfr_spdinv_h2d")) return 0;
    {
        int32_t zero_only = 1;
        void* args[] = { &n_limbs, &n, &n, &zero_only, &d_X };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_mat_set_identity, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args, nullptr);
    }
    if (!gpu_mpfr_lower_inv_dev(ctx, n_limbs, n, d_L, n, d_X, n, d_tmp1, d_tmp2)) return 0;

    CUdeviceptr d_bad = 0;
    if (!rns14_gemm_dev_impl(ctx, n_limbs, n_limbs, 'T', 'N', n, n, n, d_X, n, d_X, n, d_L, n, 1 /*upper*/, 0, false, 0, &d_bad)) {
        return 0;
    }
    {
        int32_t mode = 1; // mirror upper -> lower
        void* args[] = { &n_limbs, &n, &n, &mode, &d_L };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_tri_fixup, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args, nullptr);
    }

    int32_t h_bad = 0;
    if (d_bad) ctx->api.cuMemcpyDtoHAsync(&h_bad, d_bad, sizeof(int32_t), st);
    if (!ctx->d2h_pinned_sync(inv_out, d_L, mat_bytes, st, "mpfr_spdinv_d2h")) return 0;
    return (h_bad == 0) ? 1 : 0;
}

int32_t sdpx_cuda_mpfr_leaf_ldl_spd(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    int32_t ld,
    void* l_inout,
    void* dinv_out
) {
    if (!ctx || !l_inout || !dinv_out || n_limbs <= 0 || n_limbs > 16 || n <= 0 || ld < n) return 0;
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t eb = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t mat_bytes = static_cast<size_t>(n) * n * eb;
    int32_t h = (n + 1) / 2;
    size_t tmp_bytes = align_up(static_cast<size_t>(h) * h * eb, 256);
    size_t vec_bytes = align_up(static_cast<size_t>(n) * eb, 256);

    if (!ctx->ensure_buf(ctx->dev_a_buf, mat_bytes) ||
        !ctx->ensure_buf(ctx->dev_b_buf, tmp_bytes + 256) ||
        !ctx->ensure_buf(ctx->dev_c_buf, 2 * vec_bytes)) {
        return 0;
    }
    CUdeviceptr d_A = ctx->dev_a_buf.ptr;
    CUdeviceptr d_tmp = ctx->dev_b_buf.ptr;
    CUdeviceptr d_fail = d_tmp + tmp_bytes;
    CUdeviceptr d_inv_l = ctx->dev_c_buf.ptr;
    CUdeviceptr d_dinv = d_inv_l + vec_bytes;

    if (ld == n) {
        if (!ctx->h2d_pinned_stream(d_A, l_inout, mat_bytes, st, "mpfr_ldl_h2d")) return 0;
    } else {
        uint8_t* stage = ctx->ensure_stage(mat_bytes);
        const uint8_t* src = static_cast<const uint8_t*>(l_inout);
        size_t col_b = static_cast<size_t>(n) * eb;
        for (int32_t j = 0; j < n; ++j) {
            std::memcpy(stage + static_cast<size_t>(j) * col_b, src + static_cast<size_t>(j) * ld * eb, col_b);
        }
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_A, stage, mat_bytes, st), "mpfr_ldl_h2d_ld")) return 0;
    }
    ctx->api.cuMemsetD8Async(d_fail, 0, sizeof(int32_t), st);

    if (!gpu_mpfr_chol_dev(ctx, n_limbs, n, d_A, n, d_tmp, d_fail)) return 0;

    int32_t h_fail = 0;
    ctx->api.cuMemcpyDtoHAsync(&h_fail, d_fail, sizeof(int32_t), st);
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "mpfr_ldl_fail_sync")) return 0;
    if (h_fail != 0) return 0;

    {
        void* args_d[] = { &n_limbs, &n, &n, &d_A, &d_inv_l, &d_dinv };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_chol_to_ldl_diag, (n + 127) / 128, 1, 1, 128, 1, 1, 0, st, args_d, nullptr);
        void* args_s[] = { &n_limbs, &n, &n, &d_A, &d_inv_l };
        ctx->api.cuLaunchKernel(ctx->fn_mpfr_chol_to_ldl_scale, (n + 15) / 16, (n + 15) / 16, 1, 16, 16, 1, 0, st, args_s, nullptr);
    }

    uint8_t* stage = ctx->ensure_stage(mat_bytes);
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(dinv_out, d_dinv, static_cast<size_t>(n) * eb, st), "mpfr_ldl_d2h_dinv")) return 0;
    if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, d_A, mat_bytes, st), "mpfr_ldl_d2h_L")) return 0;
    if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "mpfr_ldl_d2h_sync")) return 0;

    uint8_t* dst = static_cast<uint8_t*>(l_inout);
    for (int32_t j = 0; j < n; ++j) {
        size_t len_b = static_cast<size_t>(n - j) * eb;
        std::memcpy(
            dst + (static_cast<size_t>(j) * ld + j) * eb,
            stage + (static_cast<size_t>(j) * n + j) * eb,
            len_b
        );
    }
    return 1;
}

int32_t sdpx_cuda_mpfr_trsm_lower(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    int32_t nrhs,
    const void* l_host,
    int32_t ld_l,
    void* b_inout,
    int32_t ld_b,
    int32_t trans_l,
    int32_t unit_diag
) {
    if (!ctx || !l_host || !b_inout || n_limbs <= 0 || n_limbs > 16 ||
        n <= 0 || nrhs <= 0 || ld_l < n || ld_b < n) {
        return 0;
    }
    ctx->api.cuCtxSetCurrent(ctx->cu_ctx);
    CUstream st = ctx->stream_compute;
    size_t eb = static_cast<size_t>(n_limbs) * 8 + 8;
    size_t l_bytes = static_cast<size_t>(n) * n * eb;
    size_t b_bytes = static_cast<size_t>(n) * nrhs * eb;
    int32_t h = (n + 1) / 2;
    size_t tmp_bytes = static_cast<size_t>(h) * nrhs * eb;

    if (!ctx->ensure_buf(ctx->dev_a_buf, l_bytes) ||
        !ctx->ensure_buf(ctx->dev_c_buf, b_bytes) ||
        !ctx->ensure_buf(ctx->dev_b_buf, tmp_bytes + 256)) {
        return 0;
    }
    CUdeviceptr d_L = ctx->dev_a_buf.ptr;
    CUdeviceptr d_B = ctx->dev_c_buf.ptr;
    CUdeviceptr d_tmp = ctx->dev_b_buf.ptr;

    if (ld_l == n) {
        if (!ctx->h2d_pinned_stream(d_L, l_host, l_bytes, st, "mpfr_trsm_h2d_L")) return 0;
    } else {
        uint8_t* stage = ctx->ensure_stage(l_bytes);
        const uint8_t* src = static_cast<const uint8_t*>(l_host);
        size_t col_b = static_cast<size_t>(n) * eb;
        for (int32_t j = 0; j < n; ++j) {
            std::memcpy(stage + static_cast<size_t>(j) * col_b, src + static_cast<size_t>(j) * ld_l * eb, col_b);
        }
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_L, stage, l_bytes, st), "mpfr_trsm_h2d_L_ld")) return 0;
    }

    if (ld_b == n) {
        if (!ctx->h2d_pinned_stream(d_B, b_inout, b_bytes, st, "mpfr_trsm_h2d_B")) return 0;
    } else {
        uint8_t* stage = ctx->ensure_stage(b_bytes);
        const uint8_t* src = static_cast<const uint8_t*>(b_inout);
        size_t col_b = static_cast<size_t>(n) * eb;
        for (int32_t j = 0; j < nrhs; ++j) {
            std::memcpy(stage + static_cast<size_t>(j) * col_b, src + static_cast<size_t>(j) * ld_b * eb, col_b);
        }
        if (!ctx->check_cu(ctx->api.cuMemcpyHtoDAsync(d_B, stage, b_bytes, st), "mpfr_trsm_h2d_B_ld")) return 0;
    }

    if (!gpu_mpfr_trsm_left_dev(ctx, n_limbs, n, nrhs, d_L, n, d_B, n, trans_l, unit_diag, d_tmp)) return 0;

    if (ld_b == n) {
        return ctx->d2h_pinned_sync(b_inout, d_B, b_bytes, st, "mpfr_trsm_d2h_B") ? 1 : 0;
    } else {
        uint8_t* stage = ctx->ensure_stage(b_bytes);
        if (!ctx->check_cu(ctx->api.cuMemcpyDtoHAsync(stage, d_B, b_bytes, st), "mpfr_trsm_d2h_B_ld")) return 0;
        if (!ctx->check_cu(ctx->api.cuStreamSynchronize(st), "mpfr_trsm_d2h_sync")) return 0;
        uint8_t* dst = static_cast<uint8_t*>(b_inout);
        size_t col_b = static_cast<size_t>(n) * eb;
        for (int32_t j = 0; j < nrhs; ++j) {
            std::memcpy(dst + static_cast<size_t>(j) * ld_b * eb, stage + static_cast<size_t>(j) * col_b, col_b);
        }
        return 1;
    }
}

} // extern "C"
