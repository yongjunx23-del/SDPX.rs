//! Dual-space low-rank Burer–Monteiro Augmented Lagrangian solver for large-scale SDPs.
//!
//! Solves the standard conic linear program:
//! ```text
//!   min  q^T x   s.t.  A x + s = b,  s in K
//! ```
//! by working directly in the **dual** variable `y in K^*`:
//! ```text
//!   min_{y in K^*}  b^T y   s.t.  A^T y + q = 0
//! ```
//! with exact low-rank factorization `Y_k = U_k U_k^T` (`U_k in R^{d_k x r_k}`) on every
//! PSD block, `y_i = v_i^2` on nonnegative cones, and free `y_i = v_i` on zero cones.
//!
//! Key architectural features:
//! 1. **Zero eigendecompositions in the inner loop**: `Y_k = U_k U_k^T` is PSD by construction.
//! 2. **Exact analytical quartic line search** along every L-BFGS / Newton-CG direction.
//! 3. **Single-copy compact `u32` CSR & Matrix-Free operator (`DualBmLinearOp`)**:
//!    eliminates duplicate CSC/CSR copies and `usize` index overhead, and supports
//!    ultra-compact structured operators (`Su2MatrixFreeOp`).
//! 4. **Panel-tiled block-streaming (zero `O(m)` scratch buffers + 128-core scaling)**:
//!    computes `U U^T`, `U D^T + D U^T`, `D D^T` in L2-cache-resident column panels
//!    (`B = 64`) via lock-free `concurrent_f64_gemm`, streaming directly into `A^T [y1, y2]`
//!    without ever allocating `y1_buf`, `y2_buf`, `gy_buf`, or `blk.mat`. Parallelizes
//!    both across blocks and **within** large blocks so a single dominant PSD block
//!    saturates 128+ CPU cores.
//! 5. **Hybrid Preconditioned Truncated Newton-CG** with exact Hessian-vector products,
//!    Steihaug–Toint negative-curvature safeguard, and optional Lanczos dynamic rank growth.

use crate::algebra::{concurrent_f64_gemm, CscMatrix};
use crate::solver::SupportedConeT;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;

use super::{l2_norm, PdhgSolution, PdhgStatus};

const SQRT2: f64 = std::f64::consts::SQRT_2;
const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const PANEL_WIDTH: usize = 64;

/// Configuration for [`DualBmSolver`].
#[derive(Debug, Clone)]
pub struct DualBmSettings {
    /// Maximum number of outer Augmented Lagrangian iterations.
    pub max_outer_iter: usize,
    /// Maximum number of inner L-BFGS iterations (or total CG HVP budget in Newton-CG) per outer step.
    pub max_lbfgs_iter: usize,
    /// L-BFGS history memory size `m_hist`.
    pub lbfgs_mem: usize,
    /// Target relative KKT tolerance.
    pub tol: f64,
    /// Number of cone-preserving Ruiz equilibration sweeps.
    pub ruiz_iters: usize,
    /// Initial ALM penalty parameter `rho`.
    pub rho_init: f64,
    /// Maximum ALM penalty parameter `rho`.
    pub rho_max: f64,
    /// Rank scaling factor `c` in `r_k = clamp(ceil(c * sqrt(d_k)), min_rank, d_k)`.
    pub rank_scale: f64,
    /// Minimum factor rank per PSD block.
    pub min_rank: usize,
    /// Enable hybrid Preconditioned Truncated Newton-CG in the high-accuracy tail.
    pub use_newton_cg: bool,
    /// Maximum Newton-CG steps per outer ALM iteration when Newton-CG is active.
    pub max_newton_steps: usize,
    /// Maximum CG iterations per Newton step.
    pub max_cg_iter: usize,
    /// Enable matrix-free Lanczos dynamic rank growth (starts at conservative rank and
    /// appends negative-curvature eigenvectors of `smat(g_y_k)` when needed).
    pub adaptive_rank: bool,
    /// Print progress logs to stderr.
    pub verbose: bool,
}

impl Default for DualBmSettings {
    fn default() -> Self {
        Self {
            max_outer_iter: 25,
            max_lbfgs_iter: 120,
            lbfgs_mem: 15,
            tol: 1e-4,
            ruiz_iters: 10,
            rho_init: 10.0,
            rho_max: 1e5,
            rank_scale: 1.5,
            min_rank: 6,
            use_newton_cg: true,
            max_newton_steps: 8,
            max_cg_iter: 30,
            adaptive_rank: false,
            verbose: false,
        }
    }
}

/// Abstract linear operator `A in R^{m x n}` for [`DualBmSolver`].
///
/// Implementations maintain cone-preserving Ruiz equilibration factors `(d_row, d_col)`
/// internally so that `A_scaled = diag(d_row) * A_orig * diag(d_col)` can be applied
/// without keeping a duplicate unscaled copy of `A`, and can be reused across multiple
/// solves (e.g. lower + upper objective bounds) without re-equilibrating.
pub trait DualBmLinearOp: Sync {
    /// Number of constraint rows `m`.
    fn nrows(&self) -> usize;
    /// Number of primal variables `n`.
    fn ncols(&self) -> usize;
    /// Number of structural nonzeros (for diagnostics).
    fn nnz(&self) -> usize;
    /// Row equilibration factors `d_row` (length `m`).
    fn d_row(&self) -> &[f64];
    /// Column equilibration factors `d_col` (length `n`).
    fn d_col(&self) -> &[f64];
    /// Idempotent in-place cone-preserving Ruiz equilibration.
    fn equilibrate_once(
        &mut self,
        ruiz_iters: usize,
        cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    );
    /// Squared L2 norm of scaled row `row`: `||A_scaled[row, :]||_2^2`.
    fn scaled_row_norm2(&self, row: usize) -> f64;
    /// Dot product of scaled row `row` with `x`: `(A_scaled * x)[row]`.
    fn scaled_row_dot(&self, row: usize, x: &[f64]) -> f64;
    /// Accumulates `r_out[col] += alpha * A_scaled[row, col]` for all nonzeros in `row`.
    fn add_scaled_row_axpy(&self, row: usize, alpha: f64, r_out: &mut [f64]);
    /// Single-pass fused dual-RHS accumulation for `row`:
    /// `r1_out[col] += alpha1 * A_scaled[row, col]`, `r2_out[col] += alpha2 * A_scaled[row, col]`.
    fn add_scaled_row_axpy2(
        &self,
        row: usize,
        alpha1: f64,
        alpha2: f64,
        r1_out: &mut [f64],
        r2_out: &mut [f64],
    );

    /// Computes `out = A_scaled * x` in parallel across rows.
    fn mul_scaled_vec(&self, x: &[f64], out: &mut [f64]) {
        let m = self.nrows();
        debug_assert_eq!(out.len(), m);
        out.par_iter_mut().enumerate().for_each(|(row, slot)| {
            *slot = self.scaled_row_dot(row, x);
        });
    }

    /// Computes unscaled `out = A_orig^T * y = D_c^{-1} * A_scaled^T * (D_r^{-1} * y)` in parallel.
    fn mul_t_unscaled_vec(&self, y: &[f64], out: &mut [f64]) {
        let m = self.nrows();
        let n = self.ncols();
        let d_row = self.d_row();
        let d_col = self.d_col();
        let chunk_sz = (m / (rayon::current_num_threads() * 4).max(1)).max(4096);
        let acc = (0..m)
            .into_par_iter()
            .step_by(chunk_sz)
            .fold(
                || vec![0.0f64; n],
                |mut local, r0| {
                    let r1 = (r0 + chunk_sz).min(m);
                    for row in r0..r1 {
                        let yi = y[row];
                        if yi != 0.0 {
                            self.add_scaled_row_axpy(row, yi / d_row[row], &mut local);
                        }
                    }
                    local
                },
            )
            .reduce(
                || vec![0.0f64; n],
                |mut a, b| {
                    for j in 0..n {
                        a[j] += b[j];
                    }
                    a
                },
            );
        for j in 0..n {
            out[j] = acc[j] / d_col[j];
        }
    }
}

/// Single-copy compact CSR operator with `u32` column indices (`12 bytes/nnz`).
///
/// Replaces the previous 3-copy (`a` + `a_scaled` + `a_csr` with `usize` indices,
/// `48 bytes/nnz`) layout with a single in-place equilibrated CSR structure.
pub struct CompactCsrOp {
    m: usize,
    n: usize,
    rowptr: Vec<usize>,
    colval: Vec<u32>,
    nzval: Vec<f64>,
    d_row: Vec<f64>,
    d_col: Vec<f64>,
    equilibrated: bool,
}

impl CompactCsrOp {
    /// Builds a [`CompactCsrOp`] directly from row-major CSR buffers (zero intermediate CSC).
    pub fn from_raw_parts(
        m: usize,
        n: usize,
        rowptr: Vec<usize>,
        colval: Vec<u32>,
        nzval: Vec<f64>,
    ) -> Self {
        assert_eq!(rowptr.len(), m + 1);
        assert_eq!(colval.len(), nzval.len());
        assert!(
            n <= u32::MAX as usize,
            "CompactCsrOp requires n <= u32::MAX"
        );
        Self {
            m,
            n,
            rowptr,
            colval,
            nzval,
            d_row: vec![1.0f64; m],
            d_col: vec![1.0f64; n],
            equilibrated: false,
        }
    }

    /// Converts a [`CscMatrix<f64>`] into a single-copy [`CompactCsrOp`].
    pub fn from_csc(a: &CscMatrix<f64>) -> Self {
        let m = a.m;
        let n = a.n;
        let nnz = a.nzval.len();
        assert!(
            n <= u32::MAX as usize,
            "CompactCsrOp requires n <= u32::MAX"
        );
        let mut rowptr = vec![0usize; m + 1];
        for &r in &a.rowval {
            rowptr[r + 1] += 1;
        }
        for i in 0..m {
            rowptr[i + 1] += rowptr[i];
        }
        let mut colval = vec![0u32; nnz];
        let mut nzval = vec![0.0f64; nnz];
        let mut cursor = rowptr[..m].to_vec();
        for col in 0..n {
            let c32 = col as u32;
            for idx in a.colptr[col]..a.colptr[col + 1] {
                let r = a.rowval[idx];
                let pos = cursor[r];
                colval[pos] = c32;
                nzval[pos] = a.nzval[idx];
                cursor[r] = pos + 1;
            }
        }
        Self::from_raw_parts(m, n, rowptr, colval, nzval)
    }
}

impl DualBmLinearOp for CompactCsrOp {
    #[inline]
    fn nrows(&self) -> usize {
        self.m
    }
    #[inline]
    fn ncols(&self) -> usize {
        self.n
    }
    #[inline]
    fn nnz(&self) -> usize {
        self.nzval.len()
    }
    #[inline]
    fn d_row(&self) -> &[f64] {
        &self.d_row
    }
    #[inline]
    fn d_col(&self) -> &[f64] {
        &self.d_col
    }

    fn equilibrate_once(
        &mut self,
        ruiz_iters: usize,
        cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    ) {
        if self.equilibrated {
            return;
        }
        self.equilibrated = true;
        let m = self.m;
        let n = self.n;
        let mut row_inf = vec![0.0f64; m];
        let mut r_step = vec![1.0f64; m];
        let mut c_step = vec![1.0f64; n];

        for _ in 0..ruiz_iters {
            // Parallel row inf-norms
            let rowptr = &self.rowptr;
            let nzval = &self.nzval;
            row_inf.par_iter_mut().enumerate().for_each(|(r, slot)| {
                let mut rmax = 0.0f64;
                for idx in rowptr[r]..rowptr[r + 1] {
                    let v = unsafe { *nzval.get_unchecked(idx) }.abs();
                    if v > rmax {
                        rmax = v;
                    }
                }
                *slot = rmax;
            });

            // Parallel column inf-norms via chunked thread-local reduction
            let colval = &self.colval;
            let chunk_sz = (m / (rayon::current_num_threads() * 4).max(1)).max(4096);
            let col_inf = (0..m)
                .into_par_iter()
                .step_by(chunk_sz)
                .fold(
                    || vec![0.0f64; n],
                    |mut local, r0| {
                        let r1 = (r0 + chunk_sz).min(m);
                        for idx in rowptr[r0]..rowptr[r1] {
                            let c = unsafe { *colval.get_unchecked(idx) } as usize;
                            let v = unsafe { *nzval.get_unchecked(idx) }.abs();
                            let slot = unsafe { local.get_unchecked_mut(c) };
                            if v > *slot {
                                *slot = v;
                            }
                        }
                        local
                    },
                )
                .reduce(
                    || vec![0.0f64; n],
                    |mut a, b| {
                        for j in 0..n {
                            if b[j] > a[j] {
                                a[j] = b[j];
                            }
                        }
                        a
                    },
                );

            // Cone-preserving uniform scaling on every PSD block
            for (c, off, dim) in cone_ranges {
                if matches!(c, SupportedConeT::PSDTriangleConeT(_)) {
                    let mut bmax = 0.0f64;
                    for &v in &row_inf[*off..*off + *dim] {
                        if v > bmax {
                            bmax = v;
                        }
                    }
                    for v in &mut row_inf[*off..*off + *dim] {
                        *v = bmax;
                    }
                }
            }

            for i in 0..m {
                let rs = if row_inf[i] > 1e-12 {
                    1.0 / row_inf[i].sqrt()
                } else {
                    1.0
                };
                r_step[i] = rs;
                self.d_row[i] *= rs;
            }
            for j in 0..n {
                let cs = if col_inf[j] > 1e-12 {
                    1.0 / col_inf[j].sqrt()
                } else {
                    1.0
                };
                c_step[j] = cs;
                self.d_col[j] *= cs;
            }

            // In-place parallel scaling of CSR entries
            let rowptr = &self.rowptr;
            let colval = &self.colval;
            let nz_ptr = self.nzval.as_mut_ptr() as usize;
            (0..m).into_par_iter().for_each(|r| {
                let rs = r_step[r];
                let start = rowptr[r];
                let end = rowptr[r + 1];
                let nz_raw = nz_ptr as *mut f64;
                for idx in start..end {
                    let c = unsafe { *colval.get_unchecked(idx) } as usize;
                    unsafe {
                        *nz_raw.add(idx) *= rs * *c_step.get_unchecked(c);
                    }
                }
            });
        }
    }

    #[inline(always)]
    fn scaled_row_norm2(&self, row: usize) -> f64 {
        let mut s = 0.0f64;
        for idx in self.rowptr[row]..self.rowptr[row + 1] {
            let v = unsafe { *self.nzval.get_unchecked(idx) };
            s += v * v;
        }
        s
    }

    #[inline(always)]
    fn scaled_row_dot(&self, row: usize, x: &[f64]) -> f64 {
        let mut s = 0.0f64;
        let start = unsafe { *self.rowptr.get_unchecked(row) };
        let end = unsafe { *self.rowptr.get_unchecked(row + 1) };
        for idx in start..end {
            let c = unsafe { *self.colval.get_unchecked(idx) } as usize;
            let v = unsafe { *self.nzval.get_unchecked(idx) };
            s += v * unsafe { *x.get_unchecked(c) };
        }
        s
    }

    #[inline(always)]
    fn add_scaled_row_axpy(&self, row: usize, alpha: f64, r_out: &mut [f64]) {
        let start = unsafe { *self.rowptr.get_unchecked(row) };
        let end = unsafe { *self.rowptr.get_unchecked(row + 1) };
        for idx in start..end {
            let c = unsafe { *self.colval.get_unchecked(idx) } as usize;
            let v = unsafe { *self.nzval.get_unchecked(idx) };
            unsafe {
                *r_out.get_unchecked_mut(c) += alpha * v;
            }
        }
    }

    #[inline(always)]
    fn add_scaled_row_axpy2(
        &self,
        row: usize,
        alpha1: f64,
        alpha2: f64,
        r1_out: &mut [f64],
        r2_out: &mut [f64],
    ) {
        let start = unsafe { *self.rowptr.get_unchecked(row) };
        let end = unsafe { *self.rowptr.get_unchecked(row + 1) };
        for idx in start..end {
            let c = unsafe { *self.colval.get_unchecked(idx) } as usize;
            let v = unsafe { *self.nzval.get_unchecked(idx) };
            unsafe {
                *r1_out.get_unchecked_mut(c) += alpha1 * v;
                *r2_out.get_unchecked_mut(c) += alpha2 * v;
            }
        }
    }
}

/// Per-block storage mode inside [`Su2MatrixFreeOp`].
pub enum Su2BlockOp {
    /// Ultra-compact single-loop block (`5 bytes/svec-entry`, zero `f64` values stored!).
    ///
    /// For each svec row `idx`, `col_id[idx] == u32::MAX` indicates a constant (identity)
    /// entry with no primal variable; otherwise `col = col_id[idx]` and unscaled value is
    /// encoded by `code[idx]`: `-1` -> `-1.0`, `-2` -> `-SQRT2`, `1` -> `+1.0`, `2` -> `+SQRT2`.
    SingleLoop {
        /// Starting global row index in `A`.
        row_offset: usize,
        /// Number of rows (`d*(d+1)/2`).
        len: usize,
        /// Variable column index (`u32::MAX` for constant / zero entry).
        col_id: Vec<u32>,
        /// Compact value code (`-2, -1, 0, 1, 2`).
        code: Vec<i8>,
    },
    /// General compact `u32` CSR block (for irrep-projected / facially-reduced blocks or equalities).
    CompactCsr {
        /// Starting global row index in `A`.
        row_offset: usize,
        /// Local CSR row pointers (length `len + 1`).
        rowptr: Vec<usize>,
        /// `u32` column indices.
        colval: Vec<u32>,
        /// `f64` nonzero values (scaled in-place during Ruiz equilibration).
        nzval: Vec<f64>,
    },
}

impl Su2BlockOp {
    #[inline]
    fn row_offset(&self) -> usize {
        match self {
            Su2BlockOp::SingleLoop { row_offset, .. } => *row_offset,
            Su2BlockOp::CompactCsr { row_offset, .. } => *row_offset,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Su2BlockOp::SingleLoop { len, .. } => *len,
            Su2BlockOp::CompactCsr { rowptr, .. } => rowptr.len().saturating_sub(1),
        }
    }

    #[inline]
    fn nnz(&self) -> usize {
        match self {
            Su2BlockOp::SingleLoop { col_id, .. } => {
                col_id.iter().filter(|&&c| c != u32::MAX).count()
            }
            Su2BlockOp::CompactCsr { nzval, .. } => nzval.len(),
        }
    }

    #[inline(always)]
    fn decode_code(code: i8) -> f64 {
        match code {
            -2 => -SQRT2,
            -1 => -1.0,
            1 => 1.0,
            2 => SQRT2,
            _ => 0.0,
        }
    }
}

/// Matrix-free / hybrid structured operator for SU(2) Lattice Yang–Mills bootstrap SDPs.
///
/// Stores each PSD / equality block in its most compact form (`5 B/entry` for single-loop
/// blocks, `12 B/nnz` for irrep-projected blocks) with zero `CscMatrix` assembly.
pub struct Su2MatrixFreeOp {
    m: usize,
    n: usize,
    blocks: Vec<Su2BlockOp>,
    block_starts: Vec<usize>,
    d_row: Vec<f64>,
    d_col: Vec<f64>,
    equilibrated: bool,
    total_nnz: usize,
}

impl Su2MatrixFreeOp {
    /// Creates a new [`Su2MatrixFreeOp`] from contiguous row-ordered [`Su2BlockOp`]s.
    pub fn new(m: usize, n: usize, blocks: Vec<Su2BlockOp>) -> Self {
        let mut cursor = 0usize;
        let mut block_starts = Vec::with_capacity(blocks.len());
        let mut total_nnz = 0usize;
        for blk in &blocks {
            assert_eq!(
                blk.row_offset(),
                cursor,
                "Su2BlockOp blocks must be contiguous"
            );
            block_starts.push(cursor);
            cursor += blk.len();
            total_nnz += blk.nnz();
        }
        assert_eq!(cursor, m, "Su2BlockOp lengths must sum to m");
        Self {
            m,
            n,
            blocks,
            block_starts,
            d_row: vec![1.0f64; m],
            d_col: vec![1.0f64; n],
            equilibrated: false,
            total_nnz,
        }
    }

    #[inline(always)]
    fn locate_block(&self, row: usize) -> (&Su2BlockOp, usize) {
        let idx = self.block_starts.partition_point(|&s| s <= row) - 1;
        let blk = unsafe { self.blocks.get_unchecked(idx) };
        (blk, row - unsafe { *self.block_starts.get_unchecked(idx) })
    }
}

impl DualBmLinearOp for Su2MatrixFreeOp {
    #[inline]
    fn nrows(&self) -> usize {
        self.m
    }
    #[inline]
    fn ncols(&self) -> usize {
        self.n
    }
    #[inline]
    fn nnz(&self) -> usize {
        self.total_nnz
    }
    #[inline]
    fn d_row(&self) -> &[f64] {
        &self.d_row
    }
    #[inline]
    fn d_col(&self) -> &[f64] {
        &self.d_col
    }

    fn equilibrate_once(
        &mut self,
        ruiz_iters: usize,
        cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    ) {
        if self.equilibrated {
            return;
        }
        self.equilibrated = true;
        let m = self.m;
        let n = self.n;
        let mut row_inf = vec![0.0f64; m];
        let mut r_step = vec![1.0f64; m];
        let mut c_step = vec![1.0f64; n];

        for _ in 0..ruiz_iters {
            row_inf.fill(0.0);
            let mut col_inf = vec![0.0f64; n];
            for blk in &self.blocks {
                match blk {
                    Su2BlockOp::SingleLoop {
                        row_offset,
                        len,
                        col_id,
                        code,
                    } => {
                        for local in 0..*len {
                            let c = col_id[local];
                            if c != u32::MAX {
                                let r = row_offset + local;
                                let v = (Su2BlockOp::decode_code(code[local])
                                    * self.d_row[r]
                                    * self.d_col[c as usize])
                                    .abs();
                                if v > row_inf[r] {
                                    row_inf[r] = v;
                                }
                                if v > col_inf[c as usize] {
                                    col_inf[c as usize] = v;
                                }
                            }
                        }
                    }
                    Su2BlockOp::CompactCsr {
                        row_offset,
                        rowptr,
                        colval,
                        nzval,
                    } => {
                        let len = rowptr.len() - 1;
                        for local in 0..len {
                            let r = row_offset + local;
                            let mut rmax = 0.0f64;
                            for idx in rowptr[local]..rowptr[local + 1] {
                                let c = colval[idx] as usize;
                                let v = nzval[idx].abs();
                                if v > rmax {
                                    rmax = v;
                                }
                                if v > col_inf[c] {
                                    col_inf[c] = v;
                                }
                            }
                            row_inf[r] = rmax;
                        }
                    }
                }
            }

            for (c, off, dim) in cone_ranges {
                if matches!(c, SupportedConeT::PSDTriangleConeT(_)) {
                    let mut bmax = 0.0f64;
                    for &v in &row_inf[*off..*off + *dim] {
                        if v > bmax {
                            bmax = v;
                        }
                    }
                    for v in &mut row_inf[*off..*off + *dim] {
                        *v = bmax;
                    }
                }
            }

            for i in 0..m {
                let rs = if row_inf[i] > 1e-12 {
                    1.0 / row_inf[i].sqrt()
                } else {
                    1.0
                };
                r_step[i] = rs;
                self.d_row[i] *= rs;
            }
            for j in 0..n {
                let cs = if col_inf[j] > 1e-12 {
                    1.0 / col_inf[j].sqrt()
                } else {
                    1.0
                };
                c_step[j] = cs;
                self.d_col[j] *= cs;
            }

            // Scale CompactCsr blocks in-place (SingleLoop uses d_row / d_col on the fly!)
            for blk in &mut self.blocks {
                if let Su2BlockOp::CompactCsr {
                    row_offset,
                    rowptr,
                    colval,
                    nzval,
                } = blk
                {
                    let len = rowptr.len() - 1;
                    let roff = *row_offset;
                    let nz_ptr = nzval.as_mut_ptr() as usize;
                    (0..len).into_par_iter().for_each(|local| {
                        let rs = r_step[roff + local];
                        let nz_raw = nz_ptr as *mut f64;
                        for idx in rowptr[local]..rowptr[local + 1] {
                            let c = unsafe { *colval.get_unchecked(idx) } as usize;
                            unsafe {
                                *nz_raw.add(idx) *= rs * *c_step.get_unchecked(c);
                            }
                        }
                    });
                }
            }
        }
    }

    #[inline(always)]
    fn scaled_row_norm2(&self, row: usize) -> f64 {
        let (blk, local) = self.locate_block(row);
        match blk {
            Su2BlockOp::SingleLoop { col_id, code, .. } => {
                let c = unsafe { *col_id.get_unchecked(local) };
                if c == u32::MAX {
                    0.0
                } else {
                    let v = Su2BlockOp::decode_code(unsafe { *code.get_unchecked(local) })
                        * unsafe { *self.d_row.get_unchecked(row) }
                        * unsafe { *self.d_col.get_unchecked(c as usize) };
                    v * v
                }
            }
            Su2BlockOp::CompactCsr { rowptr, nzval, .. } => {
                let mut s = 0.0f64;
                for idx in rowptr[local]..rowptr[local + 1] {
                    let v = unsafe { *nzval.get_unchecked(idx) };
                    s += v * v;
                }
                s
            }
        }
    }

    #[inline(always)]
    fn scaled_row_dot(&self, row: usize, x: &[f64]) -> f64 {
        let (blk, local) = self.locate_block(row);
        match blk {
            Su2BlockOp::SingleLoop { col_id, code, .. } => {
                let c = unsafe { *col_id.get_unchecked(local) };
                if c == u32::MAX {
                    0.0
                } else {
                    let c_idx = c as usize;
                    let v = Su2BlockOp::decode_code(unsafe { *code.get_unchecked(local) })
                        * unsafe { *self.d_row.get_unchecked(row) }
                        * unsafe { *self.d_col.get_unchecked(c_idx) };
                    v * unsafe { *x.get_unchecked(c_idx) }
                }
            }
            Su2BlockOp::CompactCsr {
                rowptr,
                colval,
                nzval,
                ..
            } => {
                let mut s = 0.0f64;
                let start = unsafe { *rowptr.get_unchecked(local) };
                let end = unsafe { *rowptr.get_unchecked(local + 1) };
                for idx in start..end {
                    let c = unsafe { *colval.get_unchecked(idx) } as usize;
                    let v = unsafe { *nzval.get_unchecked(idx) };
                    s += v * unsafe { *x.get_unchecked(c) };
                }
                s
            }
        }
    }

    #[inline(always)]
    fn add_scaled_row_axpy(&self, row: usize, alpha: f64, r_out: &mut [f64]) {
        let (blk, local) = self.locate_block(row);
        match blk {
            Su2BlockOp::SingleLoop { col_id, code, .. } => {
                let c = unsafe { *col_id.get_unchecked(local) };
                if c != u32::MAX {
                    let c_idx = c as usize;
                    let v = Su2BlockOp::decode_code(unsafe { *code.get_unchecked(local) })
                        * unsafe { *self.d_row.get_unchecked(row) }
                        * unsafe { *self.d_col.get_unchecked(c_idx) };
                    unsafe {
                        *r_out.get_unchecked_mut(c_idx) += alpha * v;
                    }
                }
            }
            Su2BlockOp::CompactCsr {
                rowptr,
                colval,
                nzval,
                ..
            } => {
                let start = unsafe { *rowptr.get_unchecked(local) };
                let end = unsafe { *rowptr.get_unchecked(local + 1) };
                for idx in start..end {
                    let c = unsafe { *colval.get_unchecked(idx) } as usize;
                    let v = unsafe { *nzval.get_unchecked(idx) };
                    unsafe {
                        *r_out.get_unchecked_mut(c) += alpha * v;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn add_scaled_row_axpy2(
        &self,
        row: usize,
        alpha1: f64,
        alpha2: f64,
        r1_out: &mut [f64],
        r2_out: &mut [f64],
    ) {
        let (blk, local) = self.locate_block(row);
        match blk {
            Su2BlockOp::SingleLoop { col_id, code, .. } => {
                let c = unsafe { *col_id.get_unchecked(local) };
                if c != u32::MAX {
                    let c_idx = c as usize;
                    let v = Su2BlockOp::decode_code(unsafe { *code.get_unchecked(local) })
                        * unsafe { *self.d_row.get_unchecked(row) }
                        * unsafe { *self.d_col.get_unchecked(c_idx) };
                    unsafe {
                        *r1_out.get_unchecked_mut(c_idx) += alpha1 * v;
                        *r2_out.get_unchecked_mut(c_idx) += alpha2 * v;
                    }
                }
            }
            Su2BlockOp::CompactCsr {
                rowptr,
                colval,
                nzval,
                ..
            } => {
                let start = unsafe { *rowptr.get_unchecked(local) };
                let end = unsafe { *rowptr.get_unchecked(local + 1) };
                for idx in start..end {
                    let c = unsafe { *colval.get_unchecked(idx) } as usize;
                    let v = unsafe { *nzval.get_unchecked(idx) };
                    unsafe {
                        *r1_out.get_unchecked_mut(c) += alpha1 * v;
                        *r2_out.get_unchecked_mut(c) += alpha2 * v;
                    }
                }
            }
        }
    }
}

/// Per-block workspace for low-rank dual `Y_k = U_k U_k^T`, cached gradient `smat(g_y_k)`,
/// and within-block parallel BLAS-3 operations (zero `blk.mat` allocation!).
struct DualBmPsdBlock {
    /// Row offset inside `A` / `b` (in svec coordinates).
    svec_offset: usize,
    /// Variable offset of `U_k` inside the flattened optimization vector `v`.
    var_offset: usize,
    /// Matrix dimension `d_k`.
    dim: usize,
    /// Active low-rank factor width `r_k <= max_rank <= d_k`.
    rank: usize,
    /// Maximum allocated rank capacity for dynamic growth.
    max_rank: usize,
    /// Average squared row norm of `A_scaled` on this block (for diagonal Hessian preconditioning).
    avg_a_norm2: f64,
    /// Cached `max |g_y_k|` for diagonal Hessian preconditioning without `gy_buf`.
    gy_max_abs: f64,
    /// Cached `smat(g_y_k)` at the current iterate `v` (`d_k x d_k` symmetric, column-major).
    gy_mat: Vec<f64>,
}

impl DualBmPsdBlock {
    fn new(
        svec_offset: usize,
        var_offset: usize,
        dim: usize,
        rank: usize,
        max_rank: usize,
        avg_a_norm2: f64,
    ) -> Self {
        Self {
            svec_offset,
            var_offset,
            dim,
            rank,
            max_rank,
            avg_a_norm2,
            gy_max_abs: 0.0,
            gy_mat: vec![0.0; dim * dim],
        }
    }

    /// Computes `g_u = 2 * gy_mat * u_mat` (`d x r`), parallelizing across row strips
    /// of `gy_mat` when `d >= 256` and multiple Rayon threads are available.
    fn multiply_gy_u(&self, u_mat: &[f64], g_u: &mut [f64], alpha: f64) {
        let d = self.dim;
        let r = self.rank;
        if d == 0 || r == 0 {
            return;
        }
        if d == 1 {
            let g0 = alpha * self.gy_mat[0];
            for k in 0..r {
                g_u[k] = g0 * u_mat[k];
            }
            return;
        }
        let nthreads = rayon::current_num_threads();
        if d >= 256 && nthreads > 1 {
            let strip = (d / (nthreads * 2)).clamp(32, 128);
            let gy_ptr = self.gy_mat.as_ptr() as usize;
            let gu_ptr = g_u.as_mut_ptr() as usize;
            (0..d).into_par_iter().step_by(strip).for_each(|r0| {
                let r1 = (r0 + strip).min(d);
                let mr = r1 - r0;
                // Column-major submatrix `gy_mat[r0..r1, 0..d]` has leading dim `d`.
                let gy_slice = unsafe {
                    std::slice::from_raw_parts((gy_ptr as *const f64).add(r0), d * d - r0)
                };
                let gu_slice = unsafe {
                    std::slice::from_raw_parts_mut((gu_ptr as *mut f64).add(r0), d * r - r0)
                };
                concurrent_f64_gemm(
                    b'N', b'N', mr, r, d, alpha, gy_slice, d, u_mat, d, 0.0, gu_slice, d,
                );
            });
        } else {
            unsafe {
                blas::dsymm(
                    b'L',
                    b'U',
                    d as i32,
                    r as i32,
                    alpha,
                    &self.gy_mat,
                    d as i32,
                    u_mat,
                    d as i32,
                    0.0,
                    g_u,
                    d as i32,
                );
            }
        }
    }

    /// Matrix-free Lanczos minimum eigenvalue/eigenvector of `self.gy_mat` (`d x d` symmetric).
    fn lanczos_min_eig(&self, steps: usize) -> (f64, Vec<f64>) {
        let d = self.dim;
        if d == 0 {
            return (0.0, Vec::new());
        }
        if d == 1 {
            return (self.gy_mat[0], vec![1.0]);
        }
        let k_max = steps.min(d);
        let mut q_basis = vec![0.0f64; d * k_max];
        let mut norm2 = 0.0f64;
        for i in 0..d {
            let val = ((i * 2654435761 + 17) % 997) as f64 / 997.0 - 0.5;
            q_basis[i] = val;
            norm2 += val * val;
        }
        let inv_n = 1.0 / norm2.sqrt().max(1e-30);
        for i in 0..d {
            q_basis[i] *= inv_n;
        }

        let mut alphas = Vec::with_capacity(k_max);
        let mut betas = Vec::with_capacity(k_max);
        let mut w = vec![0.0f64; d];
        let mut m_eff = 0usize;

        for j in 0..k_max {
            let qj = &q_basis[j * d..(j + 1) * d];
            unsafe {
                blas::dsymv(
                    b'U',
                    d as i32,
                    1.0,
                    &self.gy_mat,
                    d as i32,
                    qj,
                    1,
                    0.0,
                    &mut w,
                    1,
                );
            }
            if j > 0 {
                let prev_beta = betas[j - 1];
                let q_prev = &q_basis[(j - 1) * d..j * d];
                for i in 0..d {
                    w[i] -= prev_beta * q_prev[i];
                }
            }
            let mut a_j = 0.0f64;
            for i in 0..d {
                a_j += qj[i] * w[i];
            }
            alphas.push(a_j);
            for i in 0..d {
                w[i] -= a_j * qj[i];
            }
            for prev in 0..=j {
                let qp = &q_basis[prev * d..(prev + 1) * d];
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += qp[i] * w[i];
                }
                for i in 0..d {
                    w[i] -= dot * qp[i];
                }
            }
            let b_j = l2_norm(&w);
            m_eff = j + 1;
            if b_j < 1e-12 || j + 1 == k_max {
                break;
            }
            betas.push(b_j);
            let inv_b = 1.0 / b_j;
            let q_next = &mut q_basis[(j + 1) * d..(j + 2) * d];
            for i in 0..d {
                q_next[i] = w[i] * inv_b;
            }
        }

        let mut d_diag = alphas[..m_eff].to_vec();
        let mut z = vec![0.0f64; m_eff * m_eff];
        let mut e_sub = vec![0.0f64; m_eff.saturating_sub(1)];
        for i in 0..e_sub.len() {
            e_sub[i] = betas[i];
        }
        let lwork = (1 + 4 * m_eff + m_eff * m_eff).max(1) as i32;
        let liwork = (3 + 5 * m_eff).max(1) as i32;
        let mut work = vec![0.0f64; lwork as usize];
        let mut iwork = vec![0i32; liwork as usize];
        let mut info = 0i32;
        unsafe {
            lapack::dstedc(
                b'I',
                m_eff as i32,
                &mut d_diag,
                &mut e_sub,
                &mut z,
                m_eff as i32,
                &mut work,
                lwork,
                &mut iwork,
                liwork,
                &mut info,
            );
        }
        if info != 0 {
            return (0.0, vec![0.0; d]);
        }
        let min_eig = d_diag[0];
        let mut eigvec = vec![0.0f64; d];
        for j in 0..m_eff {
            let coeff = z[j];
            let qj = &q_basis[j * d..(j + 1) * d];
            for i in 0..d {
                eigvec[i] += coeff * qj[i];
            }
        }
        let nrm = l2_norm(&eigvec);
        if nrm > 1e-30 {
            for val in &mut eigvec {
                *val /= nrm;
            }
        }
        (min_eig, eigvec)
    }
}

/// Exact analytical global minimizer of the 1D quartic
/// `phi(a) = c0 + c1*a + c2*a^2 + c3*a^3 + c4*a^4` over `a > 0`
/// assuming `c1 < 0` and `c4 >= 0`.
fn solve_quartic_minimizer(c0: f64, c1: f64, c2: f64, c3: f64, c4: f64) -> f64 {
    let eval = |a: f64| -> f64 { c0 + a * (c1 + a * (c2 + a * (c3 + a * c4))) };
    if c4 <= 1e-30 {
        if c2 > 1e-30 {
            return (-c1 / (2.0 * c2)).clamp(1e-12, 1e6);
        }
        return 1.0;
    }

    let a3 = 4.0 * c4;
    let a2 = 3.0 * c3 / a3;
    let a1 = 2.0 * c2 / a3;
    let a0 = c1 / a3;

    let shift = a2 / 3.0;
    let p = a1 - a2 * a2 / 3.0;
    let q = (2.0 * a2 * a2 * a2) / 27.0 - (a2 * a1) / 3.0 + a0;

    let disc = (q * 0.5) * (q * 0.5) + (p / 3.0) * (p / 3.0) * (p / 3.0);
    let mut candidates = [0.0f64; 3];
    let n_cand;
    if disc >= 0.0 {
        let s = disc.sqrt();
        let u = (-q * 0.5 + s).cbrt();
        let v = (-q * 0.5 - s).cbrt();
        candidates[0] = u + v - shift;
        n_cand = 1;
    } else {
        let r = (-p / 3.0).max(0.0).sqrt();
        let cos_arg = (-q / (2.0 * r * r * r)).clamp(-1.0, 1.0);
        let phi = cos_arg.acos();
        let two_pi_3 = 2.0 * std::f64::consts::PI / 3.0;
        for k in 0..3 {
            candidates[k] = 2.0 * r * ((phi + (k as f64) * two_pi_3) / 3.0).cos() - shift;
        }
        n_cand = 3;
    }

    let mut best_a = 0.0f64;
    let mut best_val = c0;
    for &raw_root in &candidates[..n_cand] {
        if !raw_root.is_finite() || raw_root <= 0.0 {
            continue;
        }
        let mut a = raw_root;
        for _ in 0..3 {
            let f1 = c1 + a * (2.0 * c2 + a * (3.0 * c3 + a * 4.0 * c4));
            let f2 = 2.0 * c2 + a * (6.0 * c3 + a * 12.0 * c4);
            if f2.abs() > 1e-30 {
                let next = a - f1 / f2;
                if next > 0.0 && next.is_finite() {
                    a = next;
                }
            }
        }
        let v = eval(a);
        if v < best_val {
            best_val = v;
            best_a = a;
        }
    }

    if best_a <= 0.0 {
        (-c1 / (2.0 * c2.abs().max(1.0))).clamp(1e-12, 1.0)
    } else {
        best_a
    }
}

/// Dual-space low-rank Burer–Monteiro Augmented Lagrangian solver.
pub struct DualBmSolver {
    settings: DualBmSettings,
}

impl DualBmSolver {
    /// Creates a new [`DualBmSolver`] with the given settings.
    pub fn new(settings: DualBmSettings) -> Self {
        Self { settings }
    }

    /// Solves `min q^T x  s.t.  A x + s = b,  s in K` via its dual low-rank BM formulation.
    ///
    /// Converts `a` into a single-copy [`CompactCsrOp`] (`u32` column indices) internally.
    pub fn solve(
        &self,
        q: &[f64],
        a: &CscMatrix<f64>,
        b: &[f64],
        cones: &[SupportedConeT<f64>],
    ) -> PdhgSolution {
        let mut op = CompactCsrOp::from_csc(a);
        self.solve_with_op(q, &mut op, b, cones)
    }

    /// Solves `min q^T x  s.t.  A x + s = b,  s in K` using any [`DualBmLinearOp`]
    /// (such as [`CompactCsrOp`] or [`Su2MatrixFreeOp`]) with zero `CscMatrix` duplication
    /// and zero `O(m)` inner-loop scratch buffers.
    pub fn solve_with_op<Op: DualBmLinearOp>(
        &self,
        q: &[f64],
        op: &mut Op,
        b: &[f64],
        cones: &[SupportedConeT<f64>],
    ) -> PdhgSolution {
        let t0 = Instant::now();
        let m = op.nrows();
        let n = op.ncols();
        assert_eq!(b.len(), m);
        assert_eq!(q.len(), n);

        // Parse cones into layout ranges
        let mut cone_ranges: Vec<(SupportedConeT<f64>, usize, usize)> = Vec::new();
        let mut offset = 0usize;
        for c in cones {
            let dim = c.nvars();
            cone_ranges.push((c.clone(), offset, dim));
            offset += dim;
        }
        assert_eq!(offset, m, "Cone dimensions must sum to A.m");

        // 1. Cone-preserving Ruiz equilibration (idempotent; reused across lower/upper solves!)
        op.equilibrate_once(self.settings.ruiz_iters, &cone_ranges);
        let d_row = op.d_row();
        let d_col = op.d_col();

        let b_hat: Vec<f64> = (0..m).map(|i| d_row[i] * b[i]).collect();
        let q_hat: Vec<f64> = (0..n).map(|j| d_col[j] * q[j]).collect();
        let norm_b = l2_norm(b);
        let norm_q = l2_norm(q);
        let norm_q_hat = l2_norm(&q_hat);
        let norm_b_hat = l2_norm(&b_hat);

        // 2. Build dual-space factorization layout (NO `PsdBlockWork` allocated during solve!)
        let mut free_ranges: Vec<(usize, usize, usize)> = Vec::new();
        let mut nonneg_ranges: Vec<(usize, usize, usize)> = Vec::new();
        let mut psd_blocks: Vec<DualBmPsdBlock> = Vec::new();
        let mut n_vars = 0usize;

        // Store per-row norm2 ONLY for free/nonneg cones (tiny); PSD blocks use average norm2.
        let mut free_norm2: Vec<f64> = Vec::new();
        let mut nonneg_norm2: Vec<f64> = Vec::new();

        for (c, off, dim) in &cone_ranges {
            match c {
                SupportedConeT::ZeroConeT(_) => {
                    free_ranges.push((*off, n_vars, *dim));
                    for r in *off..*off + *dim {
                        free_norm2.push(op.scaled_row_norm2(r));
                    }
                    n_vars += *dim;
                }
                SupportedConeT::NonnegativeConeT(_) => {
                    nonneg_ranges.push((*off, n_vars, *dim));
                    for r in *off..*off + *dim {
                        nonneg_norm2.push(op.scaled_row_norm2(r));
                    }
                    n_vars += *dim;
                }
                SupportedConeT::PSDTriangleConeT(d) => {
                    let full_r = ((self.settings.rank_scale * (*d as f64).sqrt()).ceil() as usize)
                        .max(self.settings.min_rank)
                        .min(*d);
                    let init_r = if self.settings.adaptive_rank {
                        ((0.75 * (*d as f64).sqrt()).ceil() as usize)
                            .max(4)
                            .min(full_r)
                    } else {
                        full_r
                    };
                    let max_r = if self.settings.adaptive_rank {
                        (full_r + 6).min(*d)
                    } else {
                        full_r
                    };
                    let svec_len = *dim;
                    let sum_an2: f64 = (*off..*off + svec_len)
                        .into_par_iter()
                        .map(|r| op.scaled_row_norm2(r))
                        .sum();
                    let avg_an2 = if svec_len > 0 {
                        sum_an2 / (svec_len as f64)
                    } else {
                        1.0
                    };
                    psd_blocks.push(DualBmPsdBlock::new(
                        *off, n_vars, *d, init_r, max_r, avg_an2,
                    ));
                    n_vars += d * max_r;
                }
                _ => {
                    panic!(
                        "DualBmSolver currently supports Zero, Nonnegative, and PSDTriangle cones"
                    )
                }
            }
        }

        // Precompute flat list of `(block_idx, c0, c1)` column panels for 128-core scaling
        let mut panels: Vec<(usize, usize, usize)> = Vec::new();
        for (bi, blk) in psd_blocks.iter().enumerate() {
            let mut c0 = 0usize;
            while c0 < blk.dim {
                let c1 = (c0 + PANEL_WIDTH).min(blk.dim);
                panels.push((bi, c0, c1));
                c0 = c1;
            }
        }

        // 3. Deterministic symmetry-breaking initialization for active entries of `v`
        let mut v = vec![0.0f64; n_vars];
        for &(_, v0, len) in &nonneg_ranges {
            for i in 0..len {
                v[v0 + i] = 0.1;
            }
        }
        let mut rng_state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u = || -> f64 {
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (rng_state >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
            2.0 * bits - 1.0
        };
        for blk in &psd_blocks {
            let scale = 0.25 / ((blk.dim * blk.rank) as f64).sqrt().max(1.0);
            for col in 0..blk.rank {
                for row in 0..blk.dim {
                    let idx = blk.var_offset + col * blk.dim + row;
                    v[idx] = scale * next_u();
                }
            }
        }

        // Dual ALM state (all scratch buffers are O(n) or O(n_vars) — ZERO O(m) buffers!)
        let mut x = vec![0.0f64; n];
        let mut rho = self.settings.rho_init;

        let mut rd = vec![0.0f64; n];
        let mut r1 = vec![0.0f64; n];
        let mut r2 = vec![0.0f64; n];
        let mut p_buf = vec![0.0f64; n];
        let mut nonneg_gy = vec![0.0f64; nonneg_norm2.len()];
        let mut grad = vec![0.0f64; n_vars];
        let mut grad_new = vec![0.0f64; n_vars];
        let mut dir = vec![0.0f64; n_vars];
        let mut q_lbfgs = vec![0.0f64; n_vars];
        let mut inv_diag = vec![1.0f64; n_vars];

        // CG scratch buffers for Truncated Newton-CG
        let mut cg_r = vec![0.0f64; n_vars];
        let mut cg_z = vec![0.0f64; n_vars];
        let mut cg_p = vec![0.0f64; n_vars];
        let mut cg_hp = vec![0.0f64; n_vars];

        let lbfgs_mem = self.settings.lbfgs_mem;
        let mut lbfgs_pairs: VecDeque<(Vec<f64>, Vec<f64>, f64)> =
            VecDeque::with_capacity(lbfgs_mem);
        let mut alphas = vec![0.0f64; lbfgs_mem];

        let mut total_iters = 0usize;
        let mut prev_dres = f64::INFINITY;
        let mut best_dres = f64::INFINITY;
        let mut stall_iters = 0usize;
        let mut best_x = vec![0.0f64; n];
        let mut best_v = vec![0.0f64; n_vars];
        let mut best_ranks: Vec<usize> = psd_blocks.iter().map(|b| b.rank).collect();
        let mut best_score = f64::INFINITY;

        // 4. Outer Dual ALM loop
        for outer in 1..=self.settings.max_outer_iter {
            lbfgs_pairs.clear();

            // Fresh exact streaming evaluation of b0, rd, p_buf, grad (zero O(m) y_buf!)
            let (mut val, mut b0) = eval_dual_bm_alm_full(
                &v,
                &b_hat,
                &q_hat,
                op,
                &x,
                rho,
                &free_ranges,
                &nonneg_ranges,
                &mut psd_blocks,
                &panels,
                &mut rd,
                &mut p_buf,
                &mut nonneg_gy,
                &mut grad,
            );

            let inner_tol = (self.settings.tol * 0.15)
                .max(1e-3 * prev_dres.min(1.0))
                .min(1e-2)
                * (1.0 + norm_b_hat);

            let mut inner_gnorm = l2_norm(&grad);
            let use_newton_here = self.settings.use_newton_cg && outer >= 7 && prev_dres <= 2.5e-3;

            if use_newton_here {
                // --- Hybrid Phase: Preconditioned Truncated Newton-CG + Exact Quartic Line Search ---
                let mut cg_budget_rem = self.settings.max_lbfgs_iter;
                for _nt in 0..self.settings.max_newton_steps {
                    if cg_budget_rem == 0 {
                        break;
                    }
                    inner_gnorm = l2_norm(&grad);
                    if inner_gnorm <= inner_tol {
                        break;
                    }
                    total_iters += 1;

                    compute_inv_diag_precond(
                        &v,
                        &nonneg_gy,
                        &free_norm2,
                        &nonneg_norm2,
                        rho,
                        &free_ranges,
                        &nonneg_ranges,
                        &psd_blocks,
                        &mut inv_diag,
                    );

                    let cg_tol = (0.15 * inner_gnorm).max(inner_tol * 0.25);
                    let damp = (1e-4 * inner_gnorm).clamp(1e-8, 1e-2);
                    dir.fill(0.0);
                    let mut rz = 0.0f64;
                    for j in 0..n_vars {
                        let rj = -grad[j];
                        cg_r[j] = rj;
                        let zj = inv_diag[j] * rj;
                        cg_z[j] = zj;
                        cg_p[j] = zj;
                        rz += rj * zj;
                    }

                    let cg_cap = self.settings.max_cg_iter.min(cg_budget_rem);
                    let mut cg_used = 0usize;
                    for cg_it in 0..cg_cap {
                        cg_used = cg_it + 1;
                        eval_hvp(
                            &v,
                            &cg_p,
                            op,
                            rho,
                            damp,
                            &free_ranges,
                            &nonneg_ranges,
                            &psd_blocks,
                            &panels,
                            &nonneg_gy,
                            &mut r1,
                            &mut cg_hp,
                        );
                        let mut p_hp = 0.0f64;
                        for j in 0..n_vars {
                            p_hp += cg_p[j] * cg_hp[j];
                        }
                        if !p_hp.is_finite() || p_hp <= 1e-18 * rz.abs() {
                            if cg_it == 0 {
                                dir.copy_from_slice(&cg_p);
                            }
                            break;
                        }
                        let alpha_cg = rz / p_hp;
                        let mut r_norm2 = 0.0f64;
                        for j in 0..n_vars {
                            dir[j] += alpha_cg * cg_p[j];
                            cg_r[j] -= alpha_cg * cg_hp[j];
                            r_norm2 += cg_r[j] * cg_r[j];
                        }
                        if r_norm2.sqrt() <= cg_tol {
                            break;
                        }
                        let mut rz_new = 0.0f64;
                        for j in 0..n_vars {
                            let zj = inv_diag[j] * cg_r[j];
                            cg_z[j] = zj;
                            rz_new += cg_r[j] * zj;
                        }
                        if rz_new <= 1e-30 {
                            break;
                        }
                        let beta_cg = rz_new / rz;
                        for j in 0..n_vars {
                            cg_p[j] = cg_z[j] + beta_cg * cg_p[j];
                        }
                        rz = rz_new;
                    }
                    cg_budget_rem = cg_budget_rem.saturating_sub(cg_used);

                    let mut g_dot_d = 0.0f64;
                    for j in 0..n_vars {
                        g_dot_d += grad[j] * dir[j];
                    }
                    if !g_dot_d.is_finite() || g_dot_d >= 0.0 {
                        for j in 0..n_vars {
                            dir[j] = -inv_diag[j] * grad[j];
                        }
                    }

                    let took_step = take_exact_quartic_step(
                        &mut v,
                        &dir,
                        &b_hat,
                        op,
                        &x,
                        rho,
                        &free_ranges,
                        &nonneg_ranges,
                        &mut psd_blocks,
                        &panels,
                        &mut r1,
                        &mut r2,
                        &mut rd,
                        &mut p_buf,
                        &mut nonneg_gy,
                        &mut grad_new,
                        &mut val,
                        &mut b0,
                    );
                    if !took_step {
                        break;
                    }
                    std::mem::swap(&mut grad, &mut grad_new);
                }
            } else {
                // --- Fast Phase: L-BFGS + Exact Analytical Quartic Line Search ---
                for _inner in 0..self.settings.max_lbfgs_iter {
                    inner_gnorm = l2_norm(&grad);
                    if inner_gnorm <= inner_tol {
                        break;
                    }
                    total_iters += 1;

                    q_lbfgs.copy_from_slice(&grad);
                    let k_hist = lbfgs_pairs.len();
                    for i in (0..k_hist).rev() {
                        let (ref si, ref yi, rho_i) = lbfgs_pairs[i];
                        let mut dot = 0.0f64;
                        for j in 0..n_vars {
                            dot += si[j] * q_lbfgs[j];
                        }
                        let a_i = rho_i * dot;
                        alphas[i] = a_i;
                        for j in 0..n_vars {
                            q_lbfgs[j] -= a_i * yi[j];
                        }
                    }

                    let gamma = if let Some((ref s_last, ref y_last, _)) = lbfgs_pairs.back() {
                        let mut sy = 0.0f64;
                        let mut yy = 0.0f64;
                        for j in 0..n_vars {
                            sy += s_last[j] * y_last[j];
                            yy += y_last[j] * y_last[j];
                        }
                        if yy > 1e-30 && sy > 0.0 {
                            (sy / yy).clamp(1e-8, 1e6)
                        } else {
                            1.0
                        }
                    } else {
                        (1.0 / inner_gnorm.max(1.0)).min(1.0)
                    };

                    for j in 0..n_vars {
                        dir[j] = gamma * q_lbfgs[j];
                    }

                    for i in 0..k_hist {
                        let (ref si, ref yi, rho_i) = lbfgs_pairs[i];
                        let mut dot = 0.0f64;
                        for j in 0..n_vars {
                            dot += yi[j] * dir[j];
                        }
                        let beta = rho_i * dot;
                        let coeff = alphas[i] - beta;
                        for j in 0..n_vars {
                            dir[j] += coeff * si[j];
                        }
                    }
                    for j in 0..n_vars {
                        dir[j] = -dir[j];
                    }

                    let mut g_dot_d = 0.0f64;
                    for j in 0..n_vars {
                        g_dot_d += grad[j] * dir[j];
                    }
                    if !g_dot_d.is_finite() || g_dot_d >= 0.0 {
                        lbfgs_pairs.clear();
                        for j in 0..n_vars {
                            dir[j] = -grad[j];
                        }
                    }

                    let mut step_len = 0.0f64;
                    let took_step = take_exact_quartic_step_with_len(
                        &mut v,
                        &dir,
                        &b_hat,
                        op,
                        &x,
                        rho,
                        &free_ranges,
                        &nonneg_ranges,
                        &mut psd_blocks,
                        &panels,
                        &mut r1,
                        &mut r2,
                        &mut rd,
                        &mut p_buf,
                        &mut nonneg_gy,
                        &mut grad_new,
                        &mut val,
                        &mut b0,
                        &mut step_len,
                    );
                    if !took_step {
                        if !lbfgs_pairs.is_empty() {
                            lbfgs_pairs.clear();
                            continue;
                        }
                        break;
                    }

                    let mut sy = 0.0f64;
                    let mut ss = 0.0f64;
                    for j in 0..n_vars {
                        let sj = step_len * dir[j];
                        let yj = grad_new[j] - grad[j];
                        sy += sj * yj;
                        ss += sj * sj;
                    }
                    if sy > 1e-14 * ss.sqrt() * l2_norm(&grad_new).max(1e-12) && sy.is_finite() {
                        let mut s_vec = vec![0.0f64; n_vars];
                        let mut y_vec = vec![0.0f64; n_vars];
                        for j in 0..n_vars {
                            s_vec[j] = step_len * dir[j];
                            y_vec[j] = grad_new[j] - grad[j];
                        }
                        if lbfgs_pairs.len() == lbfgs_mem {
                            lbfgs_pairs.pop_front();
                        }
                        lbfgs_pairs.push_back((s_vec, y_vec, 1.0 / sy));
                    }
                    std::mem::swap(&mut grad, &mut grad_new);
                }
            }

            // 5. Outer primal multiplier update: `x <- x - rho * rd`
            for j in 0..n {
                x[j] -= rho * rd[j];
            }

            // Optional Lanczos dynamic rank growth
            if self.settings.adaptive_rank && outer >= 3 && outer % 2 == 1 {
                let mut grew = 0usize;
                for blk in &mut psd_blocks {
                    if blk.rank < blk.max_rank && blk.dim >= 6 {
                        let (lam_min, eigvec) = blk.lanczos_min_eig(20);
                        if lam_min < -1e-3 {
                            let new_col_off = blk.var_offset + blk.rank * blk.dim;
                            let eps_col = ((-lam_min).sqrt() * 1e-2).clamp(1e-4, 1e-2);
                            for i in 0..blk.dim {
                                v[new_col_off + i] = eps_col * eigvec[i];
                            }
                            blk.rank += 1;
                            grew += 1;
                        }
                    }
                }
                if grew > 0 && self.settings.verbose {
                    eprintln!("[DualBM outer={outer:2}] Lanczos dynamic rank grew {grew} block(s)");
                }
            }

            let dres_hat = l2_norm(&rd) / (1.0 + norm_q_hat);
            let dobj_hat = -b0;
            let pobj_hat: f64 = q_hat.iter().zip(x.iter()).map(|(qi, xi)| qi * xi).sum();
            let gap_hat = (pobj_hat - dobj_hat).abs() / (1.0 + pobj_hat.abs() + dobj_hat.abs());
            let score = dres_hat + 0.05 * gap_hat;
            if score < best_score {
                best_score = score;
                best_x.copy_from_slice(&x);
                best_v.copy_from_slice(&v);
                for (bi, blk) in psd_blocks.iter().enumerate() {
                    best_ranks[bi] = blk.rank;
                }
            }

            if self.settings.verbose {
                let tag = if use_newton_here { "NT-CG" } else { "LBFGS" };
                eprintln!(
                    "[DualBM {tag} outer={outer:2} it={total_iters:4}] pobj={pobj_hat:.6e} dobj={dobj_hat:.6e} dres_hat={dres_hat:.2e} gnorm={inner_gnorm:.2e} rho={rho:.2e}"
                );
            }

            if dres_hat < 0.92 * best_dres {
                best_dres = dres_hat;
                stall_iters = 0;
            } else {
                stall_iters += 1;
            }
            if dres_hat <= self.settings.tol * 0.25 && gap_hat <= self.settings.tol && outer >= 4 {
                break;
            }
            if dres_hat <= self.settings.tol * 1.2
                && stall_iters >= 3
                && rho >= self.settings.rho_max * 0.5
            {
                break;
            }
            if dres_hat > 0.7 * prev_dres {
                rho = (rho * 1.5).min(self.settings.rho_max);
            }
            prev_dres = dres_hat;
        }

        // Restore best iterate & drop per-block `gy_mat` before allocating final `y_orig` / `s_orig`
        let (x_use, v_use) = if best_score.is_finite() {
            for (bi, blk) in psd_blocks.iter_mut().enumerate() {
                blk.rank = best_ranks[bi];
            }
            (&best_x, &best_v)
        } else {
            (&x, &v)
        };
        for blk in &mut psd_blocks {
            blk.gy_mat = Vec::new();
        }

        // Assemble final unscaled `(x_orig, y_orig, s_orig)` directly via `op`
        let x_orig: Vec<f64> = (0..n).map(|j| x_use[j] * d_col[j]).collect();
        let mut y_orig = vec![0.0f64; m];
        assemble_y_unscaled(
            v_use,
            d_row,
            &free_ranges,
            &nonneg_ranges,
            &psd_blocks,
            &panels,
            &mut y_orig,
        );

        let mut s_orig = vec![0.0f64; m];
        op.mul_scaled_vec(x_use, &mut s_orig);
        s_orig.par_iter_mut().enumerate().for_each(|(i, slot)| {
            *slot = b[i] - *slot / d_row[i];
        });

        // Compute exact unscaled KKT residuals using `op` (zero duplicate `CscMatrix` or `PsdBlockWork`!)
        let pobj: f64 = q.iter().zip(x_orig.iter()).map(|(qi, xi)| qi * xi).sum();
        let dobj: f64 = -b
            .iter()
            .zip(y_orig.iter())
            .map(|(bi, yi)| bi * yi)
            .sum::<f64>();
        let gap = (pobj - dobj).abs() / (1.0 + pobj.abs() + dobj.abs());

        let mut rd_unscaled = vec![0.0f64; n];
        op.mul_t_unscaled_vec(&y_orig, &mut rd_unscaled);
        for j in 0..n {
            rd_unscaled[j] += q[j];
        }
        let dres = l2_norm(&rd_unscaled) / (1.0 + norm_q);

        // Primal residual: cone violation of `s_orig` (since `A x_orig + s_orig = b` holds by construction)
        let mut pres_sq = 0.0f64;
        for (c, off, dim) in &cone_ranges {
            match c {
                SupportedConeT::ZeroConeT(_) => {
                    for i in *off..*off + *dim {
                        pres_sq += s_orig[i] * s_orig[i];
                    }
                }
                SupportedConeT::NonnegativeConeT(_) => {
                    for i in *off..*off + *dim {
                        let neg = (-s_orig[i]).max(0.0);
                        pres_sq += neg * neg;
                    }
                }
                SupportedConeT::PSDTriangleConeT(d) => {
                    // Exact negative-eigenvalue Frobenius norm via `dsyevd` one block at a time
                    pres_sq += psd_negative_eig_norm2(*d, &s_orig[*off..*off + *dim]);
                }
                _ => {}
            }
        }
        let pres = pres_sq.sqrt() / (1.0 + norm_b);

        let status = if pres.max(dres).max(gap) <= self.settings.tol {
            PdhgStatus::Solved
        } else {
            PdhgStatus::MaxIterations
        };

        PdhgSolution {
            status,
            x: x_orig,
            y: y_orig,
            s: s_orig,
            primal_obj: pobj,
            dual_obj: dobj,
            primal_res: pres,
            dual_res: dres,
            rel_gap: gap,
            min_dual_psd_eig: 0.0,
            iterations: total_iters,
            solve_time_secs: t0.elapsed().as_secs_f64(),
        }
    }
}

/// Computes `sum_{lambda_i < 0} lambda_i^2` for a single svec-packed symmetric `d x d` matrix.
fn psd_negative_eig_norm2(d: usize, svec: &[f64]) -> f64 {
    if d == 0 {
        return 0.0;
    }
    if d == 1 {
        let neg = (-svec[0]).max(0.0);
        return neg * neg;
    }
    let mut mat = vec![0.0f64; d * d];
    let mut idx = 0usize;
    for col in 0..d {
        let col_off = col * d;
        for row in 0..col {
            let v = svec[idx] * INV_SQRT2;
            mat[col_off + row] = v;
            mat[row * d + col] = v;
            idx += 1;
        }
        mat[col_off + col] = svec[idx];
        idx += 1;
    }
    let mut w = vec![0.0f64; d];
    let mut work_q = [0.0f64; 1];
    let mut iwork_q = [0i32; 1];
    let mut info = 0i32;
    unsafe {
        lapack::dsyevd(
            b'N',
            b'U',
            d as i32,
            &mut mat,
            d as i32,
            &mut w,
            &mut work_q,
            -1,
            &mut iwork_q,
            -1,
            &mut info,
        );
    }
    let lwork = (work_q[0] as usize).max(2 * d + 1);
    let liwork = (iwork_q[0] as usize).max(1);
    let mut work = vec![0.0f64; lwork];
    let mut iwork = vec![0i32; liwork];
    unsafe {
        lapack::dsyevd(
            b'N',
            b'U',
            d as i32,
            &mut mat,
            d as i32,
            &mut w,
            &mut work,
            lwork as i32,
            &mut iwork,
            liwork as i32,
            &mut info,
        );
    }
    if info != 0 {
        return 0.0;
    }
    w.iter()
        .map(|&lam| {
            let neg = (-lam).max(0.0);
            neg * neg
        })
        .sum()
}

/// Computes inverse diagonal Hessian preconditioner `inv_diag` without `gy_buf`.
#[allow(clippy::too_many_arguments)]
fn compute_inv_diag_precond(
    v: &[f64],
    nonneg_gy: &[f64],
    free_norm2: &[f64],
    nonneg_norm2: &[f64],
    rho: f64,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &[DualBmPsdBlock],
    inv_diag: &mut [f64],
) {
    inv_diag.fill(0.0);
    let mut f_off = 0usize;
    for &(_, v0, len) in free_ranges {
        for i in 0..len {
            let h = (rho * free_norm2[f_off + i]).max(1e-4);
            inv_diag[v0 + i] = 1.0 / h;
        }
        f_off += len;
    }
    let mut nn_off = 0usize;
    for &(_, v0, len) in nonneg_ranges {
        for i in 0..len {
            let vi = v[v0 + i];
            let h = (2.0 * nonneg_gy[nn_off + i].abs()
                + 4.0 * rho * vi * vi * nonneg_norm2[nn_off + i])
                .max(1e-4);
            inv_diag[v0 + i] = 1.0 / h;
        }
        nn_off += len;
    }
    for blk in psd_blocks {
        let u_len = blk.dim * blk.rank;
        let u_slice = &v[blk.var_offset..blk.var_offset + u_len];
        let mut u_norm2 = 0.0f64;
        for &val in u_slice {
            u_norm2 += val * val;
        }
        let scale_u2 = (u_norm2 / (blk.rank.max(1) as f64)).max(1e-2);
        let h_blk = (2.0 * blk.gy_max_abs + 2.0 * rho * blk.avg_a_norm2 * scale_u2).max(1e-4);
        let inv_h = 1.0 / h_blk;
        for j in 0..u_len {
            inv_diag[blk.var_offset + j] = inv_h;
        }
    }
}

/// Assembles unscaled `y_orig = D_r * y(v)` once at the end of the solve using panel-tiled GEMM.
fn assemble_y_unscaled(
    v: &[f64],
    d_row: &[f64],
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &[DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    y_orig: &mut [f64],
) {
    for &(y0, v0, len) in free_ranges {
        for i in 0..len {
            y_orig[y0 + i] = v[v0 + i] * d_row[y0 + i];
        }
    }
    for &(y0, v0, len) in nonneg_ranges {
        for i in 0..len {
            let vi = v[v0 + i];
            y_orig[y0 + i] = vi * vi * d_row[y0 + i];
        }
    }
    let y_ptr = y_orig.as_mut_ptr() as usize;
    panels.par_iter().for_each_init(
        || Vec::<f64>::new(),
        |panel_buf, &(bi, c0, c1)| {
            let blk = &psd_blocks[bi];
            let d = blk.dim;
            let r = blk.rank;
            let w = c1 - c0;
            let u_mat = &v[blk.var_offset..blk.var_offset + d * r];
            panel_buf.resize(c1 * w, 0.0);
            concurrent_f64_gemm(
                b'N',
                b'T',
                c1,
                w,
                r,
                1.0,
                u_mat,
                d,
                &u_mat[c0..],
                d,
                0.0,
                panel_buf,
                c1,
            );
            let y_raw = y_ptr as *mut f64;
            for lc in 0..w {
                let col = c0 + lc;
                let base_row = blk.svec_offset + col * (col + 1) / 2;
                let p_col = lc * c1;
                for row in 0..col {
                    let gr = base_row + row;
                    unsafe {
                        *y_raw.add(gr) = *panel_buf.get_unchecked(p_col + row)
                            * SQRT2
                            * *d_row.get_unchecked(gr);
                    }
                }
                let gr = base_row + col;
                unsafe {
                    *y_raw.add(gr) =
                        *panel_buf.get_unchecked(p_col + col) * *d_row.get_unchecked(gr);
                }
            }
        },
    );
}

/// Panel-tiled streaming computation of `rd = A_scaled^T y(v)` and `b0 = b_hat^T y(v)`
/// with zero `O(m)` scratch buffers and full 128-core panel parallelism.
#[allow(clippy::too_many_arguments)]
fn stream_forward_at_y<Op: DualBmLinearOp>(
    v: &[f64],
    b_hat: &[f64],
    op: &Op,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &[DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    rd: &mut [f64],
) -> f64 {
    let n = op.ncols();
    rd.fill(0.0);
    let mut b0 = 0.0f64;

    for &(y0, v0, len) in free_ranges {
        for i in 0..len {
            let yi = v[v0 + i];
            if yi != 0.0 {
                let row = y0 + i;
                b0 += b_hat[row] * yi;
                op.add_scaled_row_axpy(row, yi, rd);
            }
        }
    }
    for &(y0, v0, len) in nonneg_ranges {
        for i in 0..len {
            let vi = v[v0 + i];
            let yi = vi * vi;
            if yi != 0.0 {
                let row = y0 + i;
                b0 += b_hat[row] * yi;
                op.add_scaled_row_axpy(row, yi, rd);
            }
        }
    }

    if panels.is_empty() {
        return b0;
    }

    if rayon::current_num_threads() <= 1 {
        let mut panel_buf = Vec::<f64>::new();
        for &(bi, c0, c1) in panels {
            let blk = &psd_blocks[bi];
            let d = blk.dim;
            let r = blk.rank;
            let w = c1 - c0;
            let u_mat = &v[blk.var_offset..blk.var_offset + d * r];
            panel_buf.resize(c1 * w, 0.0);
            concurrent_f64_gemm(
                b'N',
                b'T',
                c1,
                w,
                r,
                1.0,
                u_mat,
                d,
                &u_mat[c0..],
                d,
                0.0,
                &mut panel_buf,
                c1,
            );
            for lc in 0..w {
                let col = c0 + lc;
                let base_row = blk.svec_offset + col * (col + 1) / 2;
                let p_col = lc * c1;
                for row in 0..col {
                    let yv = unsafe { *panel_buf.get_unchecked(p_col + row) } * SQRT2;
                    let gr = base_row + row;
                    let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                    if bi_val != 0.0 {
                        b0 += bi_val * yv;
                    }
                    op.add_scaled_row_axpy(gr, yv, rd);
                }
                let yv = unsafe { *panel_buf.get_unchecked(p_col + col) };
                let gr = base_row + col;
                let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                if bi_val != 0.0 {
                    b0 += bi_val * yv;
                }
                op.add_scaled_row_axpy(gr, yv, rd);
            }
        }
        return b0;
    }

    let (r_psd, b_psd) = panels
        .par_iter()
        .fold(
            || (vec![0.0f64; n], 0.0f64, Vec::<f64>::new()),
            |(mut r_loc, mut b_loc, mut panel_buf), &(bi, c0, c1)| {
                let blk = &psd_blocks[bi];
                let d = blk.dim;
                let r = blk.rank;
                let w = c1 - c0;
                let u_mat = &v[blk.var_offset..blk.var_offset + d * r];
                panel_buf.resize(c1 * w, 0.0);
                concurrent_f64_gemm(
                    b'N',
                    b'T',
                    c1,
                    w,
                    r,
                    1.0,
                    u_mat,
                    d,
                    &u_mat[c0..],
                    d,
                    0.0,
                    &mut panel_buf,
                    c1,
                );
                for lc in 0..w {
                    let col = c0 + lc;
                    let base_row = blk.svec_offset + col * (col + 1) / 2;
                    let p_col = lc * c1;
                    for row in 0..col {
                        let yv = unsafe { *panel_buf.get_unchecked(p_col + row) } * SQRT2;
                        let gr = base_row + row;
                        let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                        if bi_val != 0.0 {
                            b_loc += bi_val * yv;
                        }
                        op.add_scaled_row_axpy(gr, yv, &mut r_loc);
                    }
                    let yv = unsafe { *panel_buf.get_unchecked(p_col + col) };
                    let gr = base_row + col;
                    let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                    if bi_val != 0.0 {
                        b_loc += bi_val * yv;
                    }
                    op.add_scaled_row_axpy(gr, yv, &mut r_loc);
                }
                (r_loc, b_loc, panel_buf)
            },
        )
        .map(|(r_loc, b_loc, _)| (r_loc, b_loc))
        .reduce(
            || (vec![0.0f64; n], 0.0f64),
            |(mut ra, ba), (rb, bb)| {
                for j in 0..n {
                    ra[j] += rb[j];
                }
                (ra, ba + bb)
            },
        );

    for j in 0..n {
        rd[j] += r_psd[j];
    }
    b0 + b_psd
}

/// Single-pass panel-tiled streaming of BOTH `y1 = y'[dir]` and `y2 = 0.5 y''[dir, dir]`
/// directly into `(r1, r2, b1, b2)` with zero `O(m)` buffers and 128-core panel parallelism!
#[allow(clippy::too_many_arguments)]
fn stream_ray_at_2y<Op: DualBmLinearOp>(
    v: &[f64],
    dir: &[f64],
    b_hat: &[f64],
    op: &Op,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &[DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    r1: &mut [f64],
    r2: &mut [f64],
) -> (f64, f64) {
    let n = op.ncols();
    r1.fill(0.0);
    r2.fill(0.0);
    let mut b1 = 0.0f64;
    let mut b2 = 0.0f64;

    for &(y0, v0, len) in free_ranges {
        for i in 0..len {
            let y1i = dir[v0 + i];
            if y1i != 0.0 {
                let row = y0 + i;
                b1 += b_hat[row] * y1i;
                op.add_scaled_row_axpy(row, y1i, r1);
            }
        }
    }
    for &(y0, v0, len) in nonneg_ranges {
        for i in 0..len {
            let vi = v[v0 + i];
            let di = dir[v0 + i];
            let y1i = 2.0 * vi * di;
            let y2i = di * di;
            let row = y0 + i;
            let bi_val = b_hat[row];
            if bi_val != 0.0 {
                b1 += bi_val * y1i;
                b2 += bi_val * y2i;
            }
            op.add_scaled_row_axpy2(row, y1i, y2i, r1, r2);
        }
    }

    if panels.is_empty() {
        return (b1, b2);
    }

    if rayon::current_num_threads() <= 1 {
        let mut p1 = Vec::<f64>::new();
        let mut p2 = Vec::<f64>::new();
        for &(bi, c0, c1) in panels {
            let blk = &psd_blocks[bi];
            let d = blk.dim;
            let r = blk.rank;
            let w = c1 - c0;
            let u_mat = &v[blk.var_offset..blk.var_offset + d * r];
            let d_mat = &dir[blk.var_offset..blk.var_offset + d * r];
            p1.resize(c1 * w, 0.0);
            p2.resize(c1 * w, 0.0);
            concurrent_f64_gemm(
                b'N',
                b'T',
                c1,
                w,
                r,
                1.0,
                u_mat,
                d,
                &d_mat[c0..],
                d,
                0.0,
                &mut p1,
                c1,
            );
            concurrent_f64_gemm(
                b'N',
                b'T',
                c1,
                w,
                r,
                1.0,
                d_mat,
                d,
                &u_mat[c0..],
                d,
                1.0,
                &mut p1,
                c1,
            );
            concurrent_f64_gemm(
                b'N',
                b'T',
                c1,
                w,
                r,
                1.0,
                d_mat,
                d,
                &d_mat[c0..],
                d,
                0.0,
                &mut p2,
                c1,
            );
            for lc in 0..w {
                let col = c0 + lc;
                let base_row = blk.svec_offset + col * (col + 1) / 2;
                let p_col = lc * c1;
                for row in 0..col {
                    let y1v = unsafe { *p1.get_unchecked(p_col + row) } * SQRT2;
                    let y2v = unsafe { *p2.get_unchecked(p_col + row) } * SQRT2;
                    let gr = base_row + row;
                    let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                    if bi_val != 0.0 {
                        b1 += bi_val * y1v;
                        b2 += bi_val * y2v;
                    }
                    op.add_scaled_row_axpy2(gr, y1v, y2v, r1, r2);
                }
                let y1v = unsafe { *p1.get_unchecked(p_col + col) };
                let y2v = unsafe { *p2.get_unchecked(p_col + col) };
                let gr = base_row + col;
                let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                if bi_val != 0.0 {
                    b1 += bi_val * y1v;
                    b2 += bi_val * y2v;
                }
                op.add_scaled_row_axpy2(gr, y1v, y2v, r1, r2);
            }
        }
        return (b1, b2);
    }

    let (r1_psd, r2_psd, b1_psd, b2_psd) = panels
        .par_iter()
        .fold(
            || {
                (
                    vec![0.0f64; n],
                    vec![0.0f64; n],
                    0.0f64,
                    0.0f64,
                    Vec::<f64>::new(),
                    Vec::<f64>::new(),
                )
            },
            |(mut r1_loc, mut r2_loc, mut b1_loc, mut b2_loc, mut p1, mut p2), &(bi, c0, c1)| {
                let blk = &psd_blocks[bi];
                let d = blk.dim;
                let r = blk.rank;
                let w = c1 - c0;
                let u_mat = &v[blk.var_offset..blk.var_offset + d * r];
                let d_mat = &dir[blk.var_offset..blk.var_offset + d * r];
                p1.resize(c1 * w, 0.0);
                p2.resize(c1 * w, 0.0);
                concurrent_f64_gemm(
                    b'N',
                    b'T',
                    c1,
                    w,
                    r,
                    1.0,
                    u_mat,
                    d,
                    &d_mat[c0..],
                    d,
                    0.0,
                    &mut p1,
                    c1,
                );
                concurrent_f64_gemm(
                    b'N',
                    b'T',
                    c1,
                    w,
                    r,
                    1.0,
                    d_mat,
                    d,
                    &u_mat[c0..],
                    d,
                    1.0,
                    &mut p1,
                    c1,
                );
                concurrent_f64_gemm(
                    b'N',
                    b'T',
                    c1,
                    w,
                    r,
                    1.0,
                    d_mat,
                    d,
                    &d_mat[c0..],
                    d,
                    0.0,
                    &mut p2,
                    c1,
                );
                for lc in 0..w {
                    let col = c0 + lc;
                    let base_row = blk.svec_offset + col * (col + 1) / 2;
                    let p_col = lc * c1;
                    for row in 0..col {
                        let y1v = unsafe { *p1.get_unchecked(p_col + row) } * SQRT2;
                        let y2v = unsafe { *p2.get_unchecked(p_col + row) } * SQRT2;
                        let gr = base_row + row;
                        let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                        if bi_val != 0.0 {
                            b1_loc += bi_val * y1v;
                            b2_loc += bi_val * y2v;
                        }
                        op.add_scaled_row_axpy2(gr, y1v, y2v, &mut r1_loc, &mut r2_loc);
                    }
                    let y1v = unsafe { *p1.get_unchecked(p_col + col) };
                    let y2v = unsafe { *p2.get_unchecked(p_col + col) };
                    let gr = base_row + col;
                    let bi_val = unsafe { *b_hat.get_unchecked(gr) };
                    if bi_val != 0.0 {
                        b1_loc += bi_val * y1v;
                        b2_loc += bi_val * y2v;
                    }
                    op.add_scaled_row_axpy2(gr, y1v, y2v, &mut r1_loc, &mut r2_loc);
                }
                (r1_loc, r2_loc, b1_loc, b2_loc, p1, p2)
            },
        )
        .map(|(r1_loc, r2_loc, b1_loc, b2_loc, _, _)| (r1_loc, r2_loc, b1_loc, b2_loc))
        .reduce(
            || (vec![0.0f64; n], vec![0.0f64; n], 0.0f64, 0.0f64),
            |(mut r1a, mut r2a, b1a, b2a), (r1b, r2b, b1b, b2b)| {
                for j in 0..n {
                    r1a[j] += r1b[j];
                    r2a[j] += r2b[j];
                }
                (r1a, r2a, b1a + b1b, b2a + b2b)
            },
        );

    for j in 0..n {
        r1[j] += r1_psd[j];
        r2[j] += r2_psd[j];
    }
    (b1 + b1_psd, b2 + b2_psd)
}

/// Panel-tiled streaming computation of `rp = rho * A_scaled^T y'[w]` (for Newton-CG HVP).
#[allow(clippy::too_many_arguments)]
fn stream_tangent_at_y<Op: DualBmLinearOp>(
    v: &[f64],
    w: &[f64],
    op: &Op,
    rho: f64,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &[DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    rp: &mut [f64],
) {
    let n = op.ncols();
    rp.fill(0.0);

    for &(y0, v0, len) in free_ranges {
        for i in 0..len {
            let wi = w[v0 + i];
            if wi != 0.0 {
                op.add_scaled_row_axpy(y0 + i, wi, rp);
            }
        }
    }
    for &(y0, v0, len) in nonneg_ranges {
        for i in 0..len {
            let ypi = 2.0 * v[v0 + i] * w[v0 + i];
            if ypi != 0.0 {
                op.add_scaled_row_axpy(y0 + i, ypi, rp);
            }
        }
    }

    if !panels.is_empty() {
        if rayon::current_num_threads() <= 1 {
            let mut p1 = Vec::<f64>::new();
            for &(bi, c0, c1) in panels {
                let blk = &psd_blocks[bi];
                let d = blk.dim;
                let r = blk.rank;
                let pw = c1 - c0;
                let u_mat = &v[blk.var_offset..blk.var_offset + d * r];
                let w_mat = &w[blk.var_offset..blk.var_offset + d * r];
                p1.resize(c1 * pw, 0.0);
                concurrent_f64_gemm(
                    b'N',
                    b'T',
                    c1,
                    pw,
                    r,
                    1.0,
                    u_mat,
                    d,
                    &w_mat[c0..],
                    d,
                    0.0,
                    &mut p1,
                    c1,
                );
                concurrent_f64_gemm(
                    b'N',
                    b'T',
                    c1,
                    pw,
                    r,
                    1.0,
                    w_mat,
                    d,
                    &u_mat[c0..],
                    d,
                    1.0,
                    &mut p1,
                    c1,
                );
                for lc in 0..pw {
                    let col = c0 + lc;
                    let base_row = blk.svec_offset + col * (col + 1) / 2;
                    let p_col = lc * c1;
                    for row in 0..col {
                        let yv = unsafe { *p1.get_unchecked(p_col + row) } * SQRT2;
                        op.add_scaled_row_axpy(base_row + row, yv, rp);
                    }
                    let yv = unsafe { *p1.get_unchecked(p_col + col) };
                    op.add_scaled_row_axpy(base_row + col, yv, rp);
                }
            }
        } else {
            let rp_psd = panels
                .par_iter()
                .fold(
                    || (vec![0.0f64; n], Vec::<f64>::new()),
                    |(mut r_loc, mut p1), &(bi, c0, c1)| {
                        let blk = &psd_blocks[bi];
                        let d = blk.dim;
                        let r = blk.rank;
                        let pw = c1 - c0;
                        let u_mat = &v[blk.var_offset..blk.var_offset + d * r];
                        let w_mat = &w[blk.var_offset..blk.var_offset + d * r];
                        p1.resize(c1 * pw, 0.0);
                        concurrent_f64_gemm(
                            b'N',
                            b'T',
                            c1,
                            pw,
                            r,
                            1.0,
                            u_mat,
                            d,
                            &w_mat[c0..],
                            d,
                            0.0,
                            &mut p1,
                            c1,
                        );
                        concurrent_f64_gemm(
                            b'N',
                            b'T',
                            c1,
                            pw,
                            r,
                            1.0,
                            w_mat,
                            d,
                            &u_mat[c0..],
                            d,
                            1.0,
                            &mut p1,
                            c1,
                        );
                        for lc in 0..pw {
                            let col = c0 + lc;
                            let base_row = blk.svec_offset + col * (col + 1) / 2;
                            let p_col = lc * c1;
                            for row in 0..col {
                                let yv = unsafe { *p1.get_unchecked(p_col + row) } * SQRT2;
                                op.add_scaled_row_axpy(base_row + row, yv, &mut r_loc);
                            }
                            let yv = unsafe { *p1.get_unchecked(p_col + col) };
                            op.add_scaled_row_axpy(base_row + col, yv, &mut r_loc);
                        }
                        (r_loc, p1)
                    },
                )
                .map(|(r_loc, _)| r_loc)
                .reduce(
                    || vec![0.0f64; n],
                    |mut a, b| {
                        for j in 0..n {
                            a[j] += b[j];
                        }
                        a
                    },
                );
            for j in 0..n {
                rp[j] += rp_psd[j];
            }
        }
    }

    for val in rp.iter_mut() {
        *val *= rho;
    }
}

/// Exact analytical quartic line search + in-place streaming update.
#[allow(clippy::too_many_arguments)]
fn take_exact_quartic_step<Op: DualBmLinearOp>(
    v: &mut [f64],
    dir: &[f64],
    b_hat: &[f64],
    op: &Op,
    x: &[f64],
    rho: f64,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &mut [DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    r1: &mut [f64],
    r2: &mut [f64],
    rd: &mut [f64],
    p_buf: &mut [f64],
    nonneg_gy: &mut [f64],
    grad_new: &mut [f64],
    val: &mut f64,
    b0: &mut f64,
) -> bool {
    let mut step_out = 0.0;
    take_exact_quartic_step_with_len(
        v,
        dir,
        b_hat,
        op,
        x,
        rho,
        free_ranges,
        nonneg_ranges,
        psd_blocks,
        panels,
        r1,
        r2,
        rd,
        p_buf,
        nonneg_gy,
        grad_new,
        val,
        b0,
        &mut step_out,
    )
}

#[allow(clippy::too_many_arguments)]
fn take_exact_quartic_step_with_len<Op: DualBmLinearOp>(
    v: &mut [f64],
    dir: &[f64],
    b_hat: &[f64],
    op: &Op,
    x: &[f64],
    rho: f64,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &mut [DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    r1: &mut [f64],
    r2: &mut [f64],
    rd: &mut [f64],
    p_buf: &mut [f64],
    nonneg_gy: &mut [f64],
    grad_new: &mut [f64],
    val: &mut f64,
    b0: &mut f64,
    step_out: &mut f64,
) -> bool {
    let n = x.len();
    let (b1, b2) = stream_ray_at_2y(
        v,
        dir,
        b_hat,
        op,
        free_ranges,
        nonneg_ranges,
        psd_blocks,
        panels,
        r1,
        r2,
    );

    let mut pr1 = 0.0f64;
    let mut pr2 = 0.0f64;
    let mut r1r1 = 0.0f64;
    let mut r1r2 = 0.0f64;
    let mut r2r2 = 0.0f64;
    for j in 0..n {
        let m_pj = -p_buf[j];
        let r1j = r1[j];
        let r2j = r2[j];
        pr1 += m_pj * r1j;
        pr2 += m_pj * r2j;
        r1r1 += r1j * r1j;
        r1r2 += r1j * r2j;
        r2r2 += r2j * r2j;
    }
    let c0 = *val;
    let c1 = b1 + pr1;
    let c2 = b2 + pr2 + 0.5 * rho * r1r1;
    let c3 = rho * r1r2;
    let c4 = 0.5 * rho * r2r2;

    if c1 >= 0.0 || !c1.is_finite() {
        return false;
    }
    let step = solve_quartic_minimizer(c0, c1, c2, c3, c4);
    let step2 = step * step;
    let val_new = c0 + step * (c1 + step * (c2 + step * (c3 + step * c4)));
    if !val_new.is_finite() || val_new > c0 + 1e-12 * c0.abs().max(1.0) {
        return false;
    }

    for j in 0..v.len() {
        v[j] += step * dir[j];
    }
    *b0 += step * b1 + step2 * b2;
    for j in 0..n {
        rd[j] += step * r1[j] + step2 * r2[j];
        p_buf[j] = x[j] - rho * rd[j];
    }

    eval_grad_from_p(
        v,
        b_hat,
        op,
        p_buf,
        free_ranges,
        nonneg_ranges,
        psd_blocks,
        nonneg_gy,
        grad_new,
    );
    *val = val_new;
    *step_out = step;
    true
}

/// Evaluates exact Hessian-vector product `hw = (H(v) + damp * I) w` with zero `O(m)` buffers.
#[allow(clippy::too_many_arguments)]
fn eval_hvp<Op: DualBmLinearOp>(
    v: &[f64],
    w: &[f64],
    op: &Op,
    rho: f64,
    damp: f64,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &[DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    nonneg_gy: &[f64],
    rp_buf: &mut [f64],
    hw: &mut [f64],
) {
    // 1. Streaming `rp = rho * A^T y'[w]`
    stream_tangent_at_y(
        v,
        w,
        op,
        rho,
        free_ranges,
        nonneg_ranges,
        psd_blocks,
        panels,
        rp_buf,
    );

    // 2. Assemble `hw = H(v) w + damp * w` directly from `op` (zero `gp_buf`!)
    hw.fill(0.0);
    for &(y0, v0, len) in free_ranges {
        for i in 0..len {
            let gp = op.scaled_row_dot(y0 + i, rp_buf);
            hw[v0 + i] = gp + damp * w[v0 + i];
        }
    }
    let mut nn_off = 0usize;
    for &(y0, v0, len) in nonneg_ranges {
        for i in 0..len {
            let gp = op.scaled_row_dot(y0 + i, rp_buf);
            hw[v0 + i] = 2.0 * gp * v[v0 + i] + (2.0 * nonneg_gy[nn_off + i] + damp) * w[v0 + i];
        }
        nn_off += len;
    }

    let hw_ptr = hw.as_mut_ptr() as usize;
    for blk in psd_blocks {
        let d = blk.dim;
        let r = blk.rank;
        let u_len = d * r;
        let u_mat = &v[blk.var_offset..blk.var_offset + u_len];
        let w_mat = &w[blk.var_offset..blk.var_offset + u_len];
        let hw_u = unsafe {
            std::slice::from_raw_parts_mut((hw_ptr as *mut f64).add(blk.var_offset), u_len)
        };
        // Term 1: `hw_u = 2 * gy_mat * w_mat` (parallelized within large blocks!)
        blk.multiply_gy_u(w_mat, hw_u, 2.0);
        for j in 0..u_len {
            hw_u[j] += damp * w_mat[j];
        }
        // Term 2: `hw_u += 2 * smat(A_blk * rp) * u_mat` streamed column-by-column (zero `gp_mat`!)
        let add_gp_u = |col_range: std::ops::Range<usize>, acc: &mut [f64]| {
            for col in col_range {
                let base_row = blk.svec_offset + col * (col + 1) / 2;
                for row in 0..col {
                    let g = op.scaled_row_dot(base_row + row, rp_buf) * (2.0 * INV_SQRT2);
                    if g != 0.0 {
                        for k in 0..r {
                            let off = k * d;
                            unsafe {
                                *acc.get_unchecked_mut(off + row) +=
                                    g * *u_mat.get_unchecked(off + col);
                                *acc.get_unchecked_mut(off + col) +=
                                    g * *u_mat.get_unchecked(off + row);
                            }
                        }
                    }
                }
                let g_diag = op.scaled_row_dot(base_row + col, rp_buf) * 2.0;
                if g_diag != 0.0 {
                    for k in 0..r {
                        let off = k * d + col;
                        unsafe {
                            *acc.get_unchecked_mut(off) += g_diag * *u_mat.get_unchecked(off);
                        }
                    }
                }
            }
        };
        if d >= 128 && rayon::current_num_threads() > 1 {
            let chunk = (d / (rayon::current_num_threads() * 2)).clamp(16, 64);
            let delta = (0..d)
                .into_par_iter()
                .step_by(chunk)
                .fold(
                    || vec![0.0f64; u_len],
                    |mut acc, c0| {
                        add_gp_u(c0..(c0 + chunk).min(d), &mut acc);
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; u_len],
                    |mut a, b| {
                        for j in 0..u_len {
                            a[j] += b[j];
                        }
                        a
                    },
                );
            for j in 0..u_len {
                hw_u[j] += delta[j];
            }
        } else {
            add_gp_u(0..d, hw_u);
        }
    }
}

/// Evaluates `grad_v L_rho` directly from `op` and `p_buf = x - rho * (A^T y + q)`
/// with zero `gy_buf` and full within-block parallelism.
#[allow(clippy::too_many_arguments)]
fn eval_grad_from_p<Op: DualBmLinearOp>(
    v: &[f64],
    b_hat: &[f64],
    op: &Op,
    p_buf: &[f64],
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &mut [DualBmPsdBlock],
    nonneg_gy: &mut [f64],
    grad: &mut [f64],
) {
    grad.fill(0.0);
    for &(y0, v0, len) in free_ranges {
        for i in 0..len {
            let r = y0 + i;
            grad[v0 + i] = b_hat[r] - op.scaled_row_dot(r, p_buf);
        }
    }
    let mut nn_off = 0usize;
    for &(y0, v0, len) in nonneg_ranges {
        for i in 0..len {
            let r = y0 + i;
            let gy = b_hat[r] - op.scaled_row_dot(r, p_buf);
            nonneg_gy[nn_off + i] = gy;
            grad[v0 + i] = 2.0 * gy * v[v0 + i];
        }
        nn_off += len;
    }

    let g_ptr = grad.as_mut_ptr() as usize;
    let nthreads = rayon::current_num_threads();

    // Fill `blk.gy_mat` directly from `op` and multiply `g_u = 2 * gy_mat * U`.
    // For large blocks (`d >= 128`), parallelize WITHIN each block so even 1 dominant block uses all cores.
    for blk in psd_blocks.iter_mut() {
        let d = blk.dim;
        let r = blk.rank;
        let u_len = d * r;
        let svec_off = blk.svec_offset;
        let gy_ptr = blk.gy_mat.as_mut_ptr() as usize;

        let max_abs = if d >= 128 && nthreads > 1 {
            (0..d)
                .into_par_iter()
                .map(|col| {
                    let base_row = svec_off + col * (col + 1) / 2;
                    let col_off = col * d;
                    let gy_raw = gy_ptr as *mut f64;
                    let mut loc_max = 0.0f64;
                    for row in 0..col {
                        let gr = base_row + row;
                        let g_raw =
                            unsafe { *b_hat.get_unchecked(gr) } - op.scaled_row_dot(gr, p_buf);
                        let av = g_raw.abs();
                        if av > loc_max {
                            loc_max = av;
                        }
                        let v_sym = g_raw * INV_SQRT2;
                        unsafe {
                            *gy_raw.add(col_off + row) = v_sym;
                            *gy_raw.add(row * d + col) = v_sym;
                        }
                    }
                    let gr = base_row + col;
                    let g_diag = unsafe { *b_hat.get_unchecked(gr) } - op.scaled_row_dot(gr, p_buf);
                    let av = g_diag.abs();
                    if av > loc_max {
                        loc_max = av;
                    }
                    unsafe {
                        *gy_raw.add(col_off + col) = g_diag;
                    }
                    loc_max
                })
                .reduce(|| 0.0f64, f64::max)
        } else {
            let mut loc_max = 0.0f64;
            for col in 0..d {
                let base_row = svec_off + col * (col + 1) / 2;
                let col_off = col * d;
                for row in 0..col {
                    let gr = base_row + row;
                    let g_raw = unsafe { *b_hat.get_unchecked(gr) } - op.scaled_row_dot(gr, p_buf);
                    let av = g_raw.abs();
                    if av > loc_max {
                        loc_max = av;
                    }
                    let v_sym = g_raw * INV_SQRT2;
                    blk.gy_mat[col_off + row] = v_sym;
                    blk.gy_mat[row * d + col] = v_sym;
                }
                let gr = base_row + col;
                let g_diag = unsafe { *b_hat.get_unchecked(gr) } - op.scaled_row_dot(gr, p_buf);
                let av = g_diag.abs();
                if av > loc_max {
                    loc_max = av;
                }
                blk.gy_mat[col_off + col] = g_diag;
            }
            loc_max
        };
        blk.gy_max_abs = max_abs;

        let u_mat = &v[blk.var_offset..blk.var_offset + u_len];
        let g_u = unsafe {
            std::slice::from_raw_parts_mut((g_ptr as *mut f64).add(blk.var_offset), u_len)
        };
        blk.multiply_gy_u(u_mat, g_u, 2.0);
    }
}

/// Full streaming evaluation of `b0 = b^T y`, `rd = A^T y + q`, `p_buf = x - rho * rd`, `L_rho`, and `grad_v`.
#[allow(clippy::too_many_arguments)]
fn eval_dual_bm_alm_full<Op: DualBmLinearOp>(
    v: &[f64],
    b_hat: &[f64],
    q_hat: &[f64],
    op: &Op,
    x: &[f64],
    rho: f64,
    free_ranges: &[(usize, usize, usize)],
    nonneg_ranges: &[(usize, usize, usize)],
    psd_blocks: &mut [DualBmPsdBlock],
    panels: &[(usize, usize, usize)],
    rd: &mut [f64],
    p_buf: &mut [f64],
    nonneg_gy: &mut [f64],
    grad: &mut [f64],
) -> (f64, f64) {
    let b0 = stream_forward_at_y(
        v,
        b_hat,
        op,
        free_ranges,
        nonneg_ranges,
        psd_blocks,
        panels,
        rd,
    );

    let mut val = b0;
    for j in 0..q_hat.len() {
        let rj = rd[j] + q_hat[j];
        rd[j] = rj;
        p_buf[j] = x[j] - rho * rj;
        val += -x[j] * rj + 0.5 * rho * rj * rj;
    }

    eval_grad_from_p(
        v,
        b_hat,
        op,
        p_buf,
        free_ranges,
        nonneg_ranges,
        psd_blocks,
        nonneg_gy,
        grad,
    );

    (val, b0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_bm_solves_and_certifies_small_psd() {
        let q = vec![1.0, 1.0];
        let b = vec![0.0, SQRT2, 0.0];
        let a = CscMatrix::new(3, 2, vec![0, 1, 2], vec![0, 2], vec![-1.0, -1.0]);
        let cones = vec![SupportedConeT::PSDTriangleConeT(2)];

        let solver = DualBmSolver::new(DualBmSettings {
            tol: 1e-6,
            ..Default::default()
        });
        let sol = solver.solve(&q, &a, &b, &cones);
        assert!(
            (sol.dual_obj - 2.0).abs() < 1e-4,
            "dual_obj={} dres={}",
            sol.dual_obj,
            sol.dual_res
        );
        let cert = sol.certify_lower_bound(&q, &a, &b, &cones, &[10.0, 10.0], &[10.0]);
        assert!(cert <= 2.0 + 1e-10 && cert >= 2.0 - 1e-4, "cert={cert}");

        // Also verify Su2MatrixFreeOp SingleLoop path matches identically
        let mut mf_op = Su2MatrixFreeOp::new(
            3,
            2,
            vec![Su2BlockOp::SingleLoop {
                row_offset: 0,
                len: 3,
                col_id: vec![0, u32::MAX, 1],
                code: vec![-1, 0, -1],
            }],
        );
        let sol_mf = solver.solve_with_op(&q, &mut mf_op, &b, &cones);
        assert!(
            (sol_mf.dual_obj - 2.0).abs() < 1e-4,
            "mf dual_obj={} dres={}",
            sol_mf.dual_obj,
            sol_mf.dual_res
        );
        let cert_mf =
            sol_mf.certify_lower_bound_with_op(&q, &mf_op, &b, &cones, &[10.0, 10.0], &[10.0]);
        assert!(
            cert_mf <= 2.0 + 1e-10 && cert_mf >= 2.0 - 1e-4,
            "cert_mf={cert_mf}"
        );
    }
}
