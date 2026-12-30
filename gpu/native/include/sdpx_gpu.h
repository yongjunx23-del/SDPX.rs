#pragma once
/*
 * SDPX Ground-Up Full-GPU Engine — 3-Function Opaque C-ABI (v1)
 *
 * Strictly decoupled from CPU Rust crates (`crates/{arithmetic,solver,pmp,ffi}`).
 * All primal/dual iterates, scaling factors, RNS residues, and Schur factors stay
 * 100% resident in GPU GDDR6 across the entire HSD interior-point loop (with
 * double-buffered out-of-core streaming when problem matrices exceed VRAM).
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sdpxg_handle sdpxg_handle;

typedef enum sdpxg_precision {
    SDPXG_PREC_F64     = 53,
    SDPXG_PREC_BITS256 = 256,
    SDPXG_PREC_BITS512 = 512,
    SDPXG_PREC_BITS768 = 768
} sdpxg_precision;

typedef enum sdpxg_status {
    SDPXG_OK              = 0,
    SDPXG_SOLVED          = 1,
    SDPXG_MAX_ITER        = 2,
    SDPXG_NUMERICAL_ERROR = 3,
    SDPXG_INVALID_ARG     = 4,
    SDPXG_CUDA_ERROR      = 5,
    SDPXG_OOM             = 6
} sdpxg_status;

typedef struct sdpxg_settings {
    uint32_t precision_bits;   /* 53, 256, 512, or 768 */
    uint32_t max_iter;         /* e.g. 80 */
    double   tol_gap_abs;
    double   tol_gap_rel;
    double   tol_feas;
    uint32_t use_col32_imma;   /* 1 = Turing/Ampere COL32/COL4_4R2_8C INT8-TC */
    uint32_t out_of_core;      /* 1 = enable 3-stream double-buffered streaming */
    uint32_t verbose;
} sdpxg_settings;

/*
 * Canonical Dual S-Matrix / Epigraph SOC3 problem descriptor passed once at prepare():
 *   min  q^T x
 *   s.t. A_g x_g + A_u u + s = b,   s in {Zero(m_eq), NN(m_nn), SOC3 x n_soc}
 * where:
 *   x = [x_g (n_shared); u (n_soc)]  (one private epigraph variable per SOC3)
 *   A_shared_soc3 is dense row-major (3 * n_soc) x n_shared in FP64 or multi-limb SoA
 *   A_priv_soc3   is (3 * n_soc) coefficients for each private variable u_k
 *   A_eq          is m_eq x n_shared row-major equality border (optional, m_eq >= 0)
 */
typedef struct sdpxg_dual_smatrix_desc {
    uint32_t n_shared;
    uint32_t n_soc;
    uint32_t m_eq;
    const double* q;              /* length n_shared + n_soc */
    const double* b_eq;           /* length m_eq (or NULL) */
    const double* b_soc3;         /* length 3 * n_soc */
    const double* a_eq;           /* length m_eq * n_shared (or NULL) */
    const double* a_shared_soc3;  /* length (3 * n_soc) * n_shared, row-major */
    const double* a_priv_soc3;    /* length 3 * n_soc */
    const double* a_priv_nn;      /* optional length n_soc lower-bound coeff (or NULL) */
} sdpxg_dual_smatrix_desc;

typedef struct sdpxg_result {
    int32_t  status;
    uint32_t iterations;
    double   obj_primal;
    double   obj_dual;
    double   res_primal;
    double   res_dual;
    double   gap_rel;
    double   solve_time_ms;
    double   imma_time_ms;
    double   effective_tflops;
    double*  x_out;     /* caller-allocated length n_shared + n_soc (optional) */
    double*  z_out;     /* caller-allocated length m_eq + 3*n_soc (optional) */
} sdpxg_result;

/* === The 3-Function Opaque C-ABI === */
int32_t sdpxg_prepare(
    const sdpxg_dual_smatrix_desc* desc,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
);

int32_t sdpxg_solve(
    sdpxg_handle* handle,
    sdpxg_result* out_result
);

void sdpxg_destroy(sdpxg_handle* handle);

/* === Direct Exact INT8-TC RNS-BLAS Kernels (Verification & Standalone Bench) === */

/* Exact IEEE-754 FP64 GEMM C = A * B^T (M x N, inner K) using 18-modulus Ozaki-II INT8-TC + pure-integer GPU CRT */
int32_t sdpxg_rns_gemm_f64(
    int M, int N, int K,
    const double* d_A,  /* M x K row-major */
    const double* d_B,  /* N x K row-major */
    double* d_C,        /* M x N row-major */
    int use_col32,
    double* elapsed_ms
);

/* Exact Multi-Limb (256/512/768-bit) SYRK C = A^T * diag(w) * A using mixed 1-limb + 14-bit Karatsuba 2-limb IMMA */
int32_t sdpxg_rns_syrk_mp_bench(
    int prec_bits,
    int d_cols,
    int k_rows,
    int use_col32,
    int use_residue_scaling,
    double* elapsed_ms,
    double* eff_gflops,
    int* verified_exact
);

#ifdef __cplusplus
}
#endif
