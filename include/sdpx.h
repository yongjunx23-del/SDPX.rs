#ifndef SDPX_H
#define SDPX_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI 4. ABI 1/2/3 settings are rejected; settings/info sizes are 88/112 bytes
 * on 64-bit platforms. All pointers must reference valid aligned storage for their stated
 * lengths for the duration of the call. Output storage must not overlap input
 * storage or other outputs. Inputs are copied. Indices are zero
 * based, sorted and unique within each CSC column. P is upper triangular.
 * A handle is owned by its creator: destroy once, never use after destroy;
 * destroy must not race another call. Other handle operations reject overlap.
 * Return codes: 0 OK, 1 invalid input, 2 unsupported, 3 busy, 4 poisoned,
 * 5 panic, 6 insufficient output capacity, 7 no solved result.
 * Solver status is independent of ABI return codes (see sdpx_info.status).
 */
#define SDPX_ABI_VERSION 4u
#define SDPX_PREPROCESS_RUIZ 1u
#define SDPX_PREPROCESS_PRESOLVE 2u
#define SDPX_PREPROCESS_CHORDAL 4u
#define SDPX_PREPROCESS_ALL 7u

typedef struct sdpx_handle sdpx_handle;
typedef struct { uint32_t kind; uint32_t reserved; uint64_t count; const double *f64; const char *const *decimal; } sdpx_scalars; /* kind 0=f64, 1=decimal, 2=canonical LE wire bytes in decimal (reserved=0 or wire_size) */
typedef struct { uint64_t rows, cols, nnz; const uint64_t *colptr, *rowval; sdpx_scalars values; } sdpx_csc;
/* kind 0 zero,1 nonnegative,2 SOC,3 PSD triangle,4 exponential,5 power,
 * 6 generalized power, 7 operator relative entropy, 8 its limit cone. dim is
 * row count except PSD, operator relative entropy and limit matrix order n
 * and GENPOW right-hand Euclidean dimension. POW has one alpha, GENPOW has
 * alpha vector. reserved is zero except for kind 8: the rank m < n.
 * PSD entries use upper triangular column order, sqrt(2) off-diagonal scaling.
 * Operator relative entropy stacks (T, X, Y) in that form:
 * T >= -X^1/2 log(X^-1/2 Y X^-1/2) X^1/2 with X, Y > 0. The limit cone
 * stacks T (n), B (m x k column major, k = n - m), A (k), C (k):
 * T >= [0 B; B' A-C] + E N(A,C) E', E = [B; A-C],
 * N(A,C) = int_0^1 (1-s)((1-s)C + sA)^-1 ds, A, C > 0. */
typedef struct { uint32_t kind, reserved; uint64_t dim; sdpx_scalars alpha; } sdpx_cone;
/* Factor-authoritative PSD block: starts are zero based; basis is column major.
 * There are dim*(dim+1)/2*basis_cols consecutive variables, with primitive
 * order s=0..dim-1, r=0..s, k=0..basis_cols-1. Each column is weights[p]
 * times svec(sym(e_r e_s') tensor (basis[:,k] basis[:,k]')).
 * The block occupies one PSD cone of order dim*basis_rows. A_linear must
 * be zero on those rows. dim and basis_rows must be positive; basis_cols may
 * be zero with empty basis and weights. Dimensions and cone alignment are validated. */
typedef struct {
 uint64_t row_start, column_start, dim, basis_rows, basis_cols;
 sdpx_scalars basis, weights;
} sdpx_sampled_block;
typedef struct {
 /* precision_bits: 53 (binary64), or 128, 256, 512, 1024 (MPFR) by
  * default; builds with all-precisions accept every 128..2048 step 64. */
 uint32_t abi_version, struct_size, precision_bits, max_iter;
 /* max_threads budgets the cone worker pool and eligible KKT factorization.
  * It is not a total process thread limit. Native BLAS threads are separate.
  * kkt_form: 0 auto, 1 augmented, 2 condensed. */
 /* preprocessing_flags: bit 0 Ruiz equilibration, bit 1 presolve,
  * bit 2 retained as a no-op for ABI compatibility. Defaults to SDPX_PREPROCESS_ALL (7).
  * Clear individual bits to disable; unknown bits are rejected. */
 uint32_t verbose, preprocessing_flags, max_threads, kkt_form;
 uint32_t reserved_0; /* Reserved ABI slot; must be zero. */
 double time_limit;
 /* NULL tolerances select precision-aware defaults. All decimal strings. */
 const char *tol_gap_abs, *tol_gap_rel, *tol_feas, *tol_infeas_abs, *tol_infeas_rel;
} sdpx_settings;
typedef struct {
 uint32_t abi_version, struct_size, status, iterations;
 /* Actual factorization threads, cone pool workers, and KKT form (1 or 2).
  * High precision uses serial QDLDL with independently parallel cone work. */
 uint32_t working_bits, backend_threads, cone_threads, kkt_form;
 uint32_t reserved_0; /* Reserved ABI slot; always zero. */
 uint64_t n, m;
 double solve_time, objective, dual_objective, primal_residual, dual_residual, gap_abs, gap_rel;
} sdpx_info;
/* Status: 0 unsolved,1 solved,2 primal infeasible,3 dual infeasible,
 * 4 almost solved,5 almost primal infeasible,6 almost dual infeasible,
 * 7 max iterations,8 max time,9 numerical error,10 insufficient progress,
 * 11 callback terminated, 12 dual feasible (find_dual_feasible). Info floating scalars are approximate summaries.
 * Exact numeric results are obtained through decimal bulk output below. */
/* Versioned first handshake prevents old clients from allocating ABI-3 storage. */
int32_t sdpx_default_settings_v4(sdpx_settings *out);
#define sdpx_default_settings sdpx_default_settings_v4
/* Initialize optional MPI and return the active world size (1 in serial).
 * Every MPI rank must enter the same sequence of solver operations. */
int32_t sdpx_mpi_world_size(void);
/* Finalize MPI only when SDPX initialized it (no-op otherwise). */
int32_t sdpx_mpi_finalize(void);
int32_t sdpx_prepare(const sdpx_csc *P, const sdpx_scalars *q, const sdpx_csc *A, const sdpx_scalars *b, const sdpx_cone *cones, uint64_t cone_count, const sdpx_settings *settings, sdpx_handle **out);
/* Sampled input entrypoint, introduced in ABI 3; uses current settings layout.
 * Factor arrays and blocks are copied before return, as with CSC inputs. */
int32_t sdpx_prepare_sampled(const sdpx_csc *P, const sdpx_scalars *q, const sdpx_csc *A_linear, const sdpx_scalars *b, const sdpx_cone *cones, uint64_t cone_count, const sdpx_settings *settings, const sdpx_sampled_block *blocks, uint64_t block_count, sdpx_handle **out);
/* Load a compact binary (.sdpxb) conic problem file directly in Rust using the
 * supplied settings. Avoids host-side parsing and copying. */
int32_t sdpx_prepare_file(const char *path, const sdpx_settings *settings, sdpx_handle **out);
/* Query canonical binary wire tag and per-scalar byte width for precision_bits
 * (e.g., 53 -> 8 bytes, 128 -> 28 bytes, 256 -> 44 bytes). */
int32_t sdpx_wire_info(uint32_t precision_bits, uint64_t *wire_tag, uint32_t *wire_size);
/* RNS-BLAS-accelerated thin Blocked Householder QR (M = Q R) for column-major
 * m x n (m >= n) MPFR matrices encoded in canonical LE binary wire format.
 * Overwrites a_col_major_inout (m*n scalars) with orthonormal Q and writes
 * upper-triangular R (n*n scalars, R_{ii} > 0) to r_col_major_out.
 * Supports precision_bits in {128, 256, 512, 768, 1024}; max_threads=0 uses all CPUs. */
int32_t sdpx_qr_factor_wire(uint32_t precision_bits, uint32_t max_threads, uint64_t m, uint64_t n, uint8_t *a_col_major_inout, uint8_t *r_col_major_out);
/* Configure periodic (+ completion) checkpoint writing; path==NULL disables. */
int32_t sdpx_set_checkpoint(sdpx_handle *handle, const char *path, uint32_t every);
/* Configure and validate file-based restart (exact continuation, nearby hot
 * start, or append-cone warm start). path==NULL clears any configured restart. */
int32_t sdpx_set_restart(sdpx_handle *handle, const char *path);
/* Zero-disk in-memory warm start from src's last solved iterate into dst.
 * Supports dst==src (after sdpx_update for 2D angle scans) and dst!=src with
 * identical structure or newly appended cones (cutting-plane / active-set). */
int32_t sdpx_warm_start_from(sdpx_handle *dst, sdpx_handle *src);
/* LP / SOCP only. Copy an original-coordinate primal start, shift slacks to
 * the interior and initialize the dual in working precision. Replaces any
 * existing restart on success. Clear with sdpx_set_restart(handle, NULL). */
int32_t sdpx_set_initial_primal(sdpx_handle *handle, const sdpx_scalars *x);
/* Extra Gondzio corrections per step. 0 disables, UINT32_MAX restores automatic selection. */
int32_t sdpx_set_max_correctors(sdpx_handle *handle, uint32_t limit);
int32_t sdpx_solve(sdpx_handle *handle);
/* Both q and b required; dimensions fixed. Successful update invalidates result.
 * prepare may change the internal structure when preprocessing is enabled.
 * Updates retain upstream rejection if presolve actually changed it.
 * To guarantee reusable q/b updates, clear SDPX_PREPROCESS_PRESOLVE
 * before prepare; Ruiz may remain enabled. */
int32_t sdpx_update(sdpx_handle *handle, const sdpx_scalars *q, const sdpx_scalars *b);
int32_t sdpx_get_info(sdpx_handle *handle, sdpx_info *out);
/* Actual factorization name (e.g. qdldl, arrow, condensed_dense_block).
 * Available after prepare; locks the handle like other handle operations.
 * Query with NULL,0. required receives bytes including trailing NUL.
 * Insufficient capacity returns 6 without copying a partial name. */
int32_t sdpx_get_solver_name(sdpx_handle *handle, char *out, uint64_t capacity, uint64_t *required);
/* Result order: x[n], z[m], s[m], objective, dual_objective,
 * primal_residual, dual_residual, gap_abs, gap_rel. count = n+2m+6.
 * f64 bulk output converts explicitly; decimal is a NUL-separated UTF-8
 * stream in the same order (including a trailing NUL). Query with NULL,0.
 * required always receives number of doubles/bytes required. */
int32_t sdpx_result_f64(sdpx_handle *handle, double *out, uint64_t capacity, uint64_t *required);
int32_t sdpx_result_decimal(sdpx_handle *handle, char *out, uint64_t capacity, uint64_t *required);
/* Lossless canonical LE binary wire output in the same order (n+2m+6 scalars).
 * Query with NULL,0; required receives byte count. */
int32_t sdpx_result_wire(sdpx_handle *handle, uint8_t *out, uint64_t capacity, uint64_t *required);
/* Thread-local most recent error: copy NUL-terminated text; returns bytes
 * including NUL needed, truncates safely when capacity is smaller. */
uint64_t sdpx_last_error(char *out, uint64_t capacity);
int32_t sdpx_destroy(sdpx_handle *handle);
#ifdef __cplusplus
}
#endif
#endif
