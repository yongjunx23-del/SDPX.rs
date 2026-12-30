#pragma once
/*
 * SDPX Ground-Up Full-GPU Engine — Versioned Opaque C-ABI (v2)
 *
 * Strictly decoupled from CPU Rust crates (`crates/{arithmetic,solver,pmp,ffi}`).
 * Supports ALL 10 precisions natively on GPU via INT8 Tensor Core RNS + pure-integer GPU CRT:
 *   53 (FP64), 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 bits
 * Supports ALL SDPX cone classes:
 *   Zero, Nonnegative, SOC3 (+ epigraph private elimination), SOC, PSD, SampledPSD, RealORE, HermitianORE
 * Plus:
 *   - Native `.sdpxb` v1.0 binary file loading (`sdpxg_prepare_file`)
 *   - Full GPU-resident Homogeneous Self-Dual (HSD) IPM + Gondzio centrality correctors
 *   - 5-tier Carson-Higham adaptive mixed-precision GPU factorization + GMRES-IR
 *   - Progressive-precision IPM continuation (`Bits128/256 -> target`)
 *   - 3-stream double-buffered Out-of-Core (OOC) streaming with exact slab accumulation
 *   - Hot-start `sdpxg_update_q`, binary checkpoints, and Batched Multi-Ray solving
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SDPXG_ABI_VERSION 2u

typedef struct sdpxg_handle sdpxg_handle;

typedef enum sdpxg_precision {
    SDPXG_PREC_AUTO     = 0,
    SDPXG_PREC_F64      = 53,
    SDPXG_PREC_BITS128  = 128,
    SDPXG_PREC_BITS192  = 192,
    SDPXG_PREC_BITS256  = 256,
    SDPXG_PREC_BITS384  = 384,
    SDPXG_PREC_BITS512  = 512,
    SDPXG_PREC_BITS768  = 768,
    SDPXG_PREC_BITS1024 = 1024,
    SDPXG_PREC_BITS1536 = 1536,
    SDPXG_PREC_BITS2048 = 2048
} sdpxg_precision;

typedef enum sdpxg_status {
    SDPXG_OK                = 0,
    SDPXG_SOLVED            = 1,
    SDPXG_MAX_ITER          = 2,
    SDPXG_NUMERICAL_ERROR   = 3,
    SDPXG_INVALID_ARG       = 4,
    SDPXG_CUDA_ERROR        = 5,
    SDPXG_OOM               = 6,
    SDPXG_PRIMAL_INFEASIBLE = 7,
    SDPXG_DUAL_INFEASIBLE   = 8,
    SDPXG_UNSUPPORTED       = 9,
    SDPXG_IO_ERROR          = 10
} sdpxg_status;

typedef struct sdpxg_settings {
    uint32_t precision_bits;        /* 0=auto(from file), or 53/128/192/256/384/512/768/1024/1536/2048 */
    uint32_t max_iter;              /* e.g. 100 */
    double   tol_gap_abs;           /* e.g. 1e-8 (FP64) or 1e-22 (Bits512) */
    double   tol_gap_rel;
    double   tol_feas;              /* e.g. 1e-8 (FP64) or 1e-44 (Bits512) */
    uint32_t use_col32_imma;        /* 1 = fused COL32/COL4_4R2_8C INT8-TC (Turing/Ampere), 0 = native TN */
    uint32_t out_of_core;           /* 1 = 3-stream double-buffered OOC slab streaming */
    uint32_t verbose;
    uint32_t progressive_precision; /* 1 = warm-start at Bits128/256 then promote to target precision */
    uint32_t gondzio_max_corr;      /* 0..4 extra Gondzio centrality correctors per KKT factor (default 2) */
    uint32_t ooc_slab_cones;        /* 0 = auto VRAM budget, else cones per OOC slab */
    uint32_t device_id;             /* CUDA device ordinal (default 0) */
} sdpxg_settings;

static inline sdpxg_settings sdpxg_default_settings(uint32_t prec_bits) {
    sdpxg_settings s;
    s.precision_bits        = prec_bits;
    s.max_iter              = 100;
    /* When prec_bits == 0 (SDPXG_PREC_AUTO), leave tolerances at 0.0 so
     * sdpxg_prepare_file resolves them from the detected file precision. */
    if (prec_bits == 0) {
        s.tol_gap_abs       = 0.0;
        s.tol_gap_rel       = 0.0;
        s.tol_feas          = 0.0;
    } else {
        s.tol_gap_abs       = (prec_bits >= 512) ? 1e-22 : ((prec_bits >= 256) ? 1e-16 : 1e-8);
        s.tol_gap_rel       = s.tol_gap_abs;
        s.tol_feas          = (prec_bits >= 512) ? 1e-44 : ((prec_bits >= 256) ? 1e-24 : 1e-8);
    }
    s.use_col32_imma        = 0; /* Native ColMajor TN IMMA: 8x faster on T4 & supported on SM 7.5/8.0/8.9/9.0! */
    s.out_of_core           = 0;
    s.verbose               = 0;
    s.progressive_precision = 0;
    s.gondzio_max_corr      = 2;
    s.ooc_slab_cones        = 0;
    s.device_id             = 0;
    return s;
}

/*
 * Canonical Dual S-Matrix / Epigraph SOC3 problem descriptor (FP64 or exact-promoted to MP):
 *   min  q^T x
 *   s.t. A_g x_g + A_u u + s = b,   s in {Zero(m_eq), NN(m_nn), SOC3 x n_soc}
 * where:
 *   x = [x_g (n_shared); u (n_soc)]
 *   A_shared_soc3 is dense row-major (3 * n_soc) x n_shared
 *   A_priv_soc3   is (3 * n_soc)
 *   A_eq          is m_eq x n_shared row-major equality border (optional)
 *   a_priv_nn     is optional length n_soc private lower-bound coeff (u_k >= 0 / a_priv_nn[k]*u_k + s_nn = b_nn)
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
    uint32_t precision_bits;
    uint32_t active_precond_tier; /* 1=f64, 2=b128, 3=b256, 4=b512, 5=full */
    double   obj_primal;
    double   obj_dual;
    double   res_primal;
    double   res_dual;
    double   gap_rel;
    double   solve_time_ms;
    double   imma_time_ms;
    double   effective_tflops;
    double*  x_out;     /* caller-allocated length n (optional, FP64 projection) */
    double*  z_out;     /* caller-allocated length m (optional, FP64 projection) */
    void*    x_wire_out;/* optional caller buffer for full-precision wire scalars */
    void*    z_wire_out;/* optional caller buffer for full-precision wire scalars */
} sdpxg_result;

/* === Core Opaque C-ABI v2 === */

/* Prepare Dual S-Matrix fast-path problem (supports ALL 10 precisions, exact promotion from FP64) */
int32_t sdpxg_prepare(
    const sdpxg_dual_smatrix_desc* desc,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
);

/* Prepare ANY general conic problem directly from native `.sdpxb` v1.0 binary file */
int32_t sdpxg_prepare_file(
    const char* sdpxb_path,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
);

/* Query prepared problem dimensions `(n_vars, m_rows)` for output allocation */
int32_t sdpxg_get_dims(
    const sdpxg_handle* handle,
    uint32_t* out_n,
    uint32_t* out_m
);

/* Solve prepared problem on GPU (100% GPU-resident HSD IPM) */
int32_t sdpxg_solve(
    sdpxg_handle* handle,
    sdpxg_result* out_result
);

/* Hot-start objective update for S-Matrix angle scans / cutting planes (reuses GPU A!) */
int32_t sdpxg_update_q(
    sdpxg_handle* handle,
    const double* q_new,
    uint32_t len
);

/* Batched Multi-Ray solve: solve `n_rays` objectives sharing ONE resident GPU copy of A! */
int32_t sdpxg_solve_batched_rays(
    sdpxg_handle* handle,
    uint32_t n_rays,
    const double* q_rays,     /* row-major n_rays x n */
    sdpxg_result* out_results /* length n_rays */
);

/* Save / Load full-precision binary warm-start checkpoint */
int32_t sdpxg_save_checkpoint(
    const sdpxg_handle* handle,
    const char* ckpt_path
);

int32_t sdpxg_load_checkpoint(
    sdpxg_handle* handle,
    const char* ckpt_path
);

void sdpxg_destroy(sdpxg_handle* handle);

/* === Direct Exact INT8-TC RNS-BLAS Kernels (Verification & Standalone Roofline Bench) === */

/* Exact IEEE-754 FP64 GEMM C = A * B^T (M x N, inner K) using 18-modulus Ozaki-II INT8-TC + pure-integer GPU CRT */
int32_t sdpxg_rns_gemm_f64(
    int M, int N, int K,
    const double* d_A,
    const double* d_B,
    double* d_C,
    int use_col32,
    double* elapsed_ms
);

/* Exact Multi-Limb (128..2048-bit) SYRK C = A * A^T with FULL-PRECISION MpFloat<L> inputs/outputs & host oracle check */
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

/* === Multi-GPU Cone-Sharded Schur Assembly API === */

/* Query number of visible CUDA devices (>= 1 when GPU available, 0 otherwise) */
int32_t sdpxg_multi_gpu_count(void);

/* Verify cone-sharded Multi-GPU (or multi-shard on 1 GPU) lower-triangle SYRK + packed reduction */
int32_t sdpxg_multi_gpu_syrk_verify(
    int n_shared,
    int k_total,
    int prec_bits,
    int min_shards,
    int* out_gpus_used,
    int* out_shards_used,
    double* out_max_rel_err
);

#ifdef __cplusplus
}
#endif
