#ifndef SDPX_CUDA_API_H
#define SDPX_CUDA_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handles crossing the C-ABI boundary.
typedef struct SdpxCudaCtx SdpxCudaCtx;
typedef struct SdpxCudaResidueCache SdpxCudaResidueCache;
typedef struct SdpxCudaDenseLdl SdpxCudaDenseLdl;
typedef struct SdpxCudaDenseBlock SdpxCudaDenseBlock;
typedef struct SdpxCudaPsdSchur SdpxCudaPsdSchur;
typedef struct SdpxCudaSocPanel SdpxCudaSocPanel;
typedef struct SdpxCudaMpfrMat SdpxCudaMpfrMat;

// Matches #[repr(C)] MpFloat<N> in crates/arithmetic/src/lib.rs:
//   limbs: [u64; N]  (offset 0, size 8*N)
//   kind:  i32       (offset 8*N, 3 = regular, -3 = -regular, 2 = +0, -2 = -0)
//   exponent: i32    (offset 8*N + 4)
// Total size = 8*N + 8 bytes, alignment = 8 bytes.

typedef struct SdpxCudaDeviceInfo {
    int32_t available;
    int32_t cc_major;
    int32_t cc_minor;
    int32_t sm_count;
    int32_t cublas_version;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    char name[128];
} SdpxCudaDeviceInfo;

typedef struct SdpxCudaTiming {
    double h2d_ms;
    double encode_ms;
    double gemm_ms;
    double crt_ms;
    double d2h_ms;
    double total_ms;
    int32_t n_mod1;
    int32_t n_mod2;
    int32_t total_planes;
} SdpxCudaTiming;

// Lifecycle & probing
SdpxCudaCtx* sdpx_cuda_create(double vram_fraction);
void sdpx_cuda_destroy(SdpxCudaCtx* ctx);
int32_t sdpx_cuda_device_info(SdpxCudaCtx* ctx, SdpxCudaDeviceInfo* out_info);
void sdpx_cuda_trim_scratch(SdpxCudaCtx* ctx);
const char* sdpx_cuda_last_error(SdpxCudaCtx* ctx);

// Persistent device-side INT8 residue cache (for constant A/B operands across IPM iterations)
SdpxCudaResidueCache* sdpx_cuda_cache_create(void);
void sdpx_cuda_cache_destroy(SdpxCudaResidueCache* cache);
void sdpx_cuda_cache_clear(SdpxCudaResidueCache* cache);

// Unified INT8 Tensor Core RNS: f64 GEMM & SYRK (fixed 18 1-limb moduli = 139.01 bits)
// Computes C = alpha * op(A) * op(B) + beta * C (column-major, ld >= rows).
// ta/tb: 'N' or 'T'. If upper_only != 0, only upper triangle (i <= j) is written.
// Returns 1 on success, 0 on fallback/error.
int32_t sdpx_cuda_gemm_f64(
    SdpxCudaCtx* ctx,
    char ta,
    char tb,
    int32_t m,
    int32_t n,
    int32_t k,
    double alpha,
    const double* a,
    int32_t lda,
    const double* b,
    int32_t ldb,
    double beta,
    double* c,
    int32_t ldc,
    int32_t upper_only,
    SdpxCudaTiming* timing_out
);

// Device-resident f64 GEMM/SYRK benchmark helper (operands already on GPU)
int32_t sdpx_cuda_gemm_f64_dev(
    SdpxCudaCtx* ctx,
    char ta,
    char tb,
    int32_t m,
    int32_t n,
    int32_t k,
    double alpha,
    uint64_t d_a,
    int32_t lda,
    uint64_t d_b,
    int32_t ldb,
    double beta,
    uint64_t d_c,
    int32_t ldc,
    int32_t upper_only,
    SdpxCudaTiming* timing_out
);

// Unified INT8 Tensor Core RNS: MPFR exact single-rounding GEMM / SYRK.
// n_limbs: 2 (128b), 4 (256b), 8 (512b), 16 (1024b), 32 (2048b).
// a, b, c point to arrays of #[repr(C)] MpFloat<n_limbs> (stride = 8*n_limbs + 8 bytes).
// Optional cache_b caches the INT8 residues of B (for constant operands like ub_cache / mpfr_a_cache).
// If upper_only != 0, computes upper triangle i <= j into column-major C (or packed upper if packed_upper != 0).
// Returns 1 on success, 0 on fallback/error.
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
);

// Exact single-rounding 3-way weighted Gram:
//   G[i + j*d] = sum_{r=0}^{k-1} A[r + i*k] * w[r] * A[r + j*k]  (i <= j)
// Preserves cancellation below working precision (e.g. -delta^2 = -2^(4-2p))
// by multiplying A and w inside the exact RNS residue ring before Tensor Core SYRK.
// A is column-major k x d (constant across IPM iterations, cached in cache_a).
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
);

// Unified quasi-definite two-level blocked LDL^T factorization & batched solve (f64 via INT8-RNS).
// Factors symmetric n x n matrix A (lower triangle column-major) with per-column signs (+1/-1)
// and SDPX dynamic regularization (reg_eps, reg_delta).
SdpxCudaDenseLdl* sdpx_cuda_ldl_f64_create(SdpxCudaCtx* ctx, int32_t n);
void sdpx_cuda_ldl_f64_destroy(SdpxCudaDenseLdl* ldl);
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
);
int32_t sdpx_cuda_ldl_f64_solve(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t nrhs,
    double* b_col_major,
    int32_t ldb
);
int32_t sdpx_cuda_ldl_f64_download(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    double* l_out,
    double* dinv_out
);

// Blocked unit-lower triangular solve L[start:start+width, start:start+width] * Y = Y
// using the factor L already resident on GPU inside `ldl`. Y is column-major width x cols.
int32_t sdpx_cuda_ldl_f64_trsm(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t start,
    int32_t width,
    int32_t cols,
    double* y_col_major
);

// Upper triangle of Y^T * diag(dinv) * Y (q x q column-major, Y is g x q col-major).
// Uploads Y once, scales on GPU, runs INT8-RNS upper-triangle GEMM.
int32_t sdpx_cuda_weighted_gram_f64(
    SdpxCudaCtx* ctx,
    int32_t g,
    int32_t q,
    const double* y_col_major,
    const double* dinv,
    double* prod_upper_col_major
);

// Device-resident DenseBlockSolver factorization for f64:
//   1. Upper Cholesky H = U_h^T U_h (n x n)
//   2. If m > 0: Y = U_h^{-T} Y (n x m), S += Y^T Y (m x m upper)
//   3. If m >= 512: Upper Cholesky S = U_s^T U_s (sets *s_factored_out = 1)
// Returns 1 on success, 0 on fallback (indefinite pivot or error; caller falls back to CPU).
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
);

// All-SM blocked forward (L * X = X) and backward (L^T * X = X) solves using
// the unit-lower factor L already resident on GPU inside `ldl`.
int32_t sdpx_cuda_ldl_f64_forward(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t nrhs,
    double* x_col_major,
    int32_t ldx
);
int32_t sdpx_cuda_ldl_f64_backward(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseLdl* ldl,
    int32_t nrhs,
    double* x_col_major,
    int32_t ldx
);

// Persistent device-resident DenseBlockSolver handle for f64:
// Keeps H (strict upper = original H, lower = L_H), d_H, Y = U_h^{-T} B,
// S (lower = L_S), and d_S entirely in VRAM across factor/solve/residual!
// Zero D2H of H, Y, or S on factor; solve & residual transfer only O(n+m) vectors.
SdpxCudaDenseBlock* sdpx_cuda_db_create(SdpxCudaCtx* ctx, int32_t n, int32_t m);
void sdpx_cuda_db_destroy(SdpxCudaDenseBlock* db);
int32_t sdpx_cuda_db_factor(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* h_upper_col_major,
    const double* y_col_major,
    const double* s_upper_col_major,
    int32_t has_reg,
    double reg_eps,
    double reg_delta
);
int32_t sdpx_cuda_db_solve(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    int32_t nrhs,
    double* x_col_major,
    const double* b_col_major
);
// Computes out_u[0..n] = (has_rhs ? out_u[0..n] : 0) - H_unshifted * point_u[0..n]
// using the strict upper triangle of H already resident in `db->d_H` plus `k_diag[0..n]`.
int32_t sdpx_cuda_db_residual_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* k_diag,
    const double* point_u,
    double* out_u,
    int32_t has_rhs
);
// Optimization A+B: Direct GPU Global Schur Accumulation + GPU Sparse Border Residual
int32_t sdpx_cuda_db_zero_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db
);
int32_t sdpx_cuda_db_upload_packed_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* h_packed_upper
);
int32_t sdpx_cuda_db_upload_csc_h(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const int32_t* col_ptr,
    const int32_t* row_val,
    const double* nz_val
);
int32_t sdpx_cuda_db_factor_preloaded(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* diag_shift,
    const double* y_col_major,
    const double* s_upper_col_major,
    int32_t has_reg,
    double reg_eps,
    double reg_delta
);
int32_t sdpx_cuda_db_download_h_upper(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    double* h_upper_col_major
);
int32_t sdpx_cuda_db_get_diag(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    double* diag_out
);
int32_t sdpx_cuda_db_set_c_diag(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* c_diag,
    int32_t has_nonzero_c
);
int32_t sdpx_cuda_db_set_diag(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* k_diag
);
int32_t sdpx_cuda_db_residual_full(
    SdpxCudaCtx* ctx,
    SdpxCudaDenseBlock* db,
    const double* point,
    double* out,
    int32_t has_rhs
);

// Phase 2B + Optimization A: Persistent GPU PSD Schur Assembly
// (`global_col` maps local column 0..n_cols to global Schur column index for direct VRAM accumulation).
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
);
void sdpx_cuda_psd_schur_destroy(SdpxCudaPsdSchur* ps);
int32_t sdpx_cuda_psd_schur_eval(
    SdpxCudaCtx* ctx,
    SdpxCudaPsdSchur* ps,
    const double* ginv_col_major,
    double* packed_out
);
int32_t sdpx_cuda_psd_schur_eval_add_db(
    SdpxCudaCtx* ctx,
    SdpxCudaPsdSchur* ps,
    const double* ginv_col_major,
    SdpxCudaDenseBlock* db,
    double scale
);

// Phase 3: Batched Shared-Memory One-Sided Jacobi SVD for f64 PSD cones (dim <= 48).
// Computes A_b = U_b * diag(S_b) * Vt_b for each cone b in 0..n_cones concurrently on GPU.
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
);

// Optimization C: Persistent Device-Resident GPU SocPanel + Exponent-Bucketed MPFR SYRK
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
);
void sdpx_cuda_soc_panel_destroy(SdpxCudaSocPanel* sp);
int32_t sdpx_cuda_soc_panel_eval_gram(
    SdpxCudaCtx* ctx,
    SdpxCudaSocPanel* sp,
    const void* m_blocks_host,
    void* gram_upper_col_major
);
// Resident GPU SocPanel exact-accumulated MPFR GEMV directly on sp->d_A [k x d]:
//   trans == 0: y_host[0..k] = A * x_host[0..d]
//   trans != 0: y_host[0..d] = A^T * x_host[0..k]
int32_t sdpx_cuda_soc_panel_gemv(
    SdpxCudaCtx* ctx,
    SdpxCudaSocPanel* sp,
    int32_t trans,
    const void* x_host,
    void* y_host
);

// SDPviBe-inspired 100% VRAM-resident recursive MPFR linear algebra (RNS14 Tensor Cores + 32x32 tiles)
// 1. In-place lower Cholesky A = L * L^T (n x n col-major, strict upper zeroed).
//    Returns: 1 = SPD success, -1 = non-SPD pivot detected, 0 = GPU error/fallback.
int32_t sdpx_cuda_mpfr_cholesky(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    void* a_inout
);
// 2. Lower-triangular inverse X = L^{-1} (n x n col-major, strict upper zeroed).
int32_t sdpx_cuda_mpfr_lower_inv(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    const void* l_host,
    void* li_out
);
// 3. Fused SPD inverse from lower Cholesky factor: inv_out = L^{-T} * L^{-1} (symmetric n x n, full).
int32_t sdpx_cuda_mpfr_spd_inverse(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    const void* l_host,
    void* inv_out
);
// 4. SPD Arrow DenseLeaf LDL^T in VRAM: Cholesky -> unit-lower L & dinv = 1/c^2 (writes lower only).
//    Returns: 1 = success, 0 = fallback to CPU (non-SPD pivot needing regularization or error).
int32_t sdpx_cuda_mpfr_leaf_ldl_spd(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t n,
    int32_t ld,
    void* l_inout,
    void* dinv_out
);
// 5. Left lower-triangular solve op(L) * X = B in-place in b_inout (n x nrhs col-major).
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
);

// Optimizations D, E, F: Device-Resident MPFR Matrix for Blocked QR, LDL^T, Cholesky & Lower Inverse
SdpxCudaMpfrMat* sdpx_cuda_mpfr_mat_create(
    SdpxCudaCtx* ctx,
    int32_t n_limbs,
    int32_t rows,
    int32_t cols
);
void sdpx_cuda_mpfr_mat_destroy(SdpxCudaMpfrMat* mat);
int32_t sdpx_cuda_mpfr_mat_upload_rect(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat,
    int32_t r0,
    int32_t c0,
    int32_t mr,
    int32_t nc,
    const void* host_src,
    int32_t ld_src
);
int32_t sdpx_cuda_mpfr_mat_download_rect(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat,
    int32_t r0,
    int32_t c0,
    int32_t mr,
    int32_t nc,
    void* host_dst,
    int32_t ld_dst
);
int32_t sdpx_cuda_mpfr_mat_set_identity(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat
);
// QR trailing update in VRAM: mat[r0..r0+rem_r, c0..c0+rem_c] -= V * (op(T) * (V^T * mat[...]))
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
);
// LDL^T / Cholesky Schur update in VRAM: mat[pe..pe+rem, pe..pe+rem] -= W21 * L21^T (lower triangle only!)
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
);
// Lower-triangular inverse step in VRAM:
//   T = d_L[k1..k2, k0..k1] * d_X[k0..k1, k0..k1]
//   d_X[k1..k2, k0..k1] = -d_X[k1..k2, k1..k2] * T
int32_t sdpx_cuda_mpfr_lower_inv_step(
    SdpxCudaCtx* ctx,
    SdpxCudaMpfrMat* mat_l,
    SdpxCudaMpfrMat* mat_x,
    int32_t k0,
    int32_t n1,
    int32_t n2
);

// Low-level device memory helpers for standalone benchmarks/tests
uint64_t sdpx_cuda_dev_alloc(SdpxCudaCtx* ctx, size_t bytes);
void sdpx_cuda_dev_free(SdpxCudaCtx* ctx, uint64_t ptr);
int32_t sdpx_cuda_memcpy_h2d(SdpxCudaCtx* ctx, uint64_t dst, const void* src, size_t bytes);
int32_t sdpx_cuda_memcpy_d2h(SdpxCudaCtx* ctx, void* dst, uint64_t src, size_t bytes);
void sdpx_cuda_sync(SdpxCudaCtx* ctx);

#ifdef __cplusplus
}
#endif

#endif // SDPX_CUDA_API_H
