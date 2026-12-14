//! Matrix-free first-order PDHG solver for large-scale sparse-constraint SDPs.
//!
//! Designed for problems with huge sparse linear constraint counts and moderate
//! block-diagonal PSD cones (such as lattice Yang-Mills bootstrap SDPs), where
//! forming the dense Schur complement in an interior-point method hits an
//! $O(m^2)$ memory wall.
//!
//! Uses cone-preserving Ruiz equilibration, Restarted Halpern PDHG with
//! adaptive cuPDLP step-size control, Rayon block-parallel PSD projection
//! accelerated by fast Cholesky (`dpotrf`) early-exit + partial `dsyevr`
//! (`range='V'`) + low-rank/co-rank `dsyrk`, warm-start support, and rigorous
//! dual-bound certification.

use crate::algebra::CscMatrix;
use crate::solver::cones::SupportedConeT;
use rayon::prelude::*;
use std::time::Instant;

pub mod dual_bm;
pub mod ssnal;
pub use dual_bm::{
    CompactCsrOp, DualBmLinearOp, DualBmSettings, DualBmSolver, Su2BlockOp, Su2MatrixFreeOp,
};
pub use ssnal::{SsnalSettings, SsnalSolver};

pub(super) const SQRT2: f64 = std::f64::consts::SQRT_2;
pub(super) const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Configuration settings for [`PdhgSolver`].
#[derive(Debug, Clone)]
pub struct PdhgSettings {
    /// Maximum number of PDHG iterations.
    pub max_iter: usize,
    /// Relative KKT convergence tolerance (primal, dual, and duality gap).
    pub tol: f64,
    /// Frequency (in iterations) of KKT residual evaluation and restart checks.
    pub check_interval: usize,
    /// Maximum iterations in one restart epoch before forcing a restart.
    pub max_restart_epoch: usize,
    /// Number of Ruiz equilibration passes (0 disables equilibration).
    pub ruiz_iters: usize,
    /// Sufficient KKT decay factor to trigger an immediate restart.
    pub restart_decay: f64,
    /// Print iteration progress when `true`.
    pub verbose: bool,
}

impl Default for PdhgSettings {
    fn default() -> Self {
        Self {
            max_iter: 50_000,
            tol: 1e-5,
            check_interval: 40,
            max_restart_epoch: 1000,
            ruiz_iters: 10,
            restart_decay: 0.2,
            verbose: false,
        }
    }
}

/// Termination status of [`PdhgSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdhgStatus {
    /// Converged to requested primal, dual, and gap tolerances.
    Solved,
    /// Reached `max_iter` before meeting `tol`.
    MaxIterations,
}

/// Result returned by [`PdhgSolver::solve`].
#[derive(Debug, Clone)]
pub struct PdhgSolution {
    /// Termination status.
    pub status: PdhgStatus,
    /// Unscaled primal iterate `x`.
    pub x: Vec<f64>,
    /// Unscaled dual iterate `y` (projected into `K*`).
    pub y: Vec<f64>,
    /// Unscaled primal slack `s = b - A x`.
    pub s: Vec<f64>,
    /// Primal objective `q^T x`.
    pub primal_obj: f64,
    /// Dual objective `-b^T y`.
    pub dual_obj: f64,
    /// Relative primal feasibility residual.
    pub primal_res: f64,
    /// Relative dual feasibility residual.
    pub dual_res: f64,
    /// Relative duality gap.
    pub rel_gap: f64,
    /// Worst (most negative) eigenvalue across all dual PSD blocks.
    pub min_dual_psd_eig: f64,
    /// Number of PDHG iterations executed.
    pub iterations: usize,
    /// Wall-clock solve time in seconds.
    pub solve_time_secs: f64,
}

impl PdhgSolution {
    /// Computes a mathematically rigorous lower bound on the optimal primal
    /// objective `min q^T x` using the exact unscaled dual residual `r_d = A^T y + q`
    /// and worst PSD dual eigenvalue violation, given upper bounds `|x_j| <= x_abs_bound[j]`
    /// and `tr(S_k) <= psd_trace_bound[k]` for each PSD cone block.
    ///
    /// For any feasible `(x, s)` satisfying `A x + s = b`, `s in K`, `|x_j| <= B_j`,
    /// and `tr(s_k) <= T_k`:
    ///
    /// `q^T x = -b^T y + (A^T y + q)^T x + y^T s`
    /// `      >= -b^T y - sum_j |r_d[j]| * B_j + sum_k min(0, lambda_min(y_k)) * T_k`.
    pub fn certify_lower_bound(
        &self,
        q: &[f64],
        a: &CscMatrix<f64>,
        b: &[f64],
        cones: &[SupportedConeT<f64>],
        x_abs_bound: &[f64],
        psd_trace_bound: &[f64],
    ) -> f64 {
        let n = q.len();
        assert_eq!(x_abs_bound.len(), n);
        let dual_obj: f64 = -b
            .iter()
            .zip(self.y.iter())
            .map(|(bi, yi)| bi * yi)
            .sum::<f64>();

        let mut dual_pen = 0.0f64;
        for col in 0..n {
            let mut dot = q[col];
            let start = a.colptr[col];
            let end = a.colptr[col + 1];
            for idx in start..end {
                dot += a.nzval[idx] * self.y[a.rowval[idx]];
            }
            dual_pen += dot.abs() * x_abs_bound[col];
        }

        let mut cone_pen = 0.0f64;
        let mut offset = 0usize;
        let mut psd_idx = 0usize;
        for cone in cones {
            match *cone {
                SupportedConeT::ZeroConeT(d) => {
                    offset += d;
                }
                SupportedConeT::NonnegativeConeT(d) => {
                    for i in 0..d {
                        if self.y[offset + i] < 0.0 {
                            return f64::NEG_INFINITY;
                        }
                    }
                    offset += d;
                }
                SupportedConeT::PSDTriangleConeT(d) => {
                    let svec_len = d * (d + 1) / 2;
                    let lam_min = min_eigenvalue_svec(d, &self.y[offset..offset + svec_len]);
                    if lam_min < 0.0 {
                        let tr_bound = psd_trace_bound
                            .get(psd_idx)
                            .copied()
                            .unwrap_or(f64::INFINITY);
                        cone_pen += (-lam_min) * tr_bound;
                    }
                    offset += svec_len;
                    psd_idx += 1;
                }
                _ => return f64::NEG_INFINITY,
            }
        }

        dual_obj - dual_pen - cone_pen
    }

    /// Rigorous dual lower bound certification using any [`DualBmLinearOp`]
    /// (avoids constructing a `CscMatrix` for matrix-free / streaming operators).
    pub fn certify_lower_bound_with_op<Op: DualBmLinearOp>(
        &self,
        q: &[f64],
        op: &Op,
        b: &[f64],
        cones: &[SupportedConeT<f64>],
        x_abs_bound: &[f64],
        psd_trace_bound: &[f64],
    ) -> f64 {
        let n = q.len();
        assert_eq!(x_abs_bound.len(), n);
        let dual_obj: f64 = -b
            .iter()
            .zip(self.y.iter())
            .map(|(bi, yi)| bi * yi)
            .sum::<f64>();

        let mut aty = vec![0.0f64; n];
        op.mul_t_unscaled_vec(&self.y, &mut aty);
        let mut dual_pen = 0.0f64;
        for col in 0..n {
            dual_pen += (aty[col] + q[col]).abs() * x_abs_bound[col];
        }

        let mut cone_pen = 0.0f64;
        let mut offset = 0usize;
        let mut psd_idx = 0usize;
        for cone in cones {
            match *cone {
                SupportedConeT::ZeroConeT(d) => {
                    offset += d;
                }
                SupportedConeT::NonnegativeConeT(d) => {
                    for i in 0..d {
                        if self.y[offset + i] < 0.0 {
                            return f64::NEG_INFINITY;
                        }
                    }
                    offset += d;
                }
                SupportedConeT::PSDTriangleConeT(d) => {
                    let svec_len = d * (d + 1) / 2;
                    let lam_min = min_eigenvalue_svec(d, &self.y[offset..offset + svec_len]);
                    if lam_min < 0.0 {
                        let tr_bound = psd_trace_bound
                            .get(psd_idx)
                            .copied()
                            .unwrap_or(f64::INFINITY);
                        cone_pen += (-lam_min) * tr_bound;
                    }
                    offset += svec_len;
                    psd_idx += 1;
                }
                _ => return f64::NEG_INFINITY,
            }
        }

        dual_obj - dual_pen - cone_pen
    }
}

/// Compact CSR representation of a sparse matrix for fast row-wise `A * x`.
pub(super) struct CsrMatrix {
    nrows: usize,
    rowptr: Vec<usize>,
    colval: Vec<usize>,
    nzval: Vec<f64>,
}

impl CsrMatrix {
    pub(super) fn from_csc(a: &CscMatrix<f64>) -> Self {
        let m = a.m;
        let n = a.n;
        let nnz = a.nzval.len();
        let mut rowptr = vec![0usize; m + 1];
        for &r in &a.rowval {
            rowptr[r + 1] += 1;
        }
        for i in 0..m {
            rowptr[i + 1] += rowptr[i];
        }
        let mut cursor = rowptr.clone();
        let mut colval = vec![0usize; nnz];
        let mut nzval = vec![0.0f64; nnz];
        for col in 0..n {
            for idx in a.colptr[col]..a.colptr[col + 1] {
                let row = a.rowval[idx];
                let pos = cursor[row];
                colval[pos] = col;
                nzval[pos] = a.nzval[idx];
                cursor[row] += 1;
            }
        }
        Self {
            nrows: m,
            rowptr,
            colval,
            nzval,
        }
    }

    /// Computes `out = A * x` (overwriting `out`).
    #[inline]
    pub(super) fn mul_vec(&self, x: &[f64], out: &mut [f64]) {
        if self.nrows >= 8192 {
            out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                let start = self.rowptr[r];
                let end = self.rowptr[r + 1];
                let mut acc = 0.0f64;
                for idx in start..end {
                    unsafe {
                        acc += *self.nzval.get_unchecked(idx)
                            * *x.get_unchecked(*self.colval.get_unchecked(idx));
                    }
                }
                *slot = acc;
            });
        } else {
            for (r, slot) in out.iter_mut().enumerate() {
                let start = self.rowptr[r];
                let end = self.rowptr[r + 1];
                let mut acc = 0.0f64;
                for idx in start..end {
                    unsafe {
                        acc += *self.nzval.get_unchecked(idx)
                            * *x.get_unchecked(*self.colval.get_unchecked(idx));
                    }
                }
                *slot = acc;
            }
        }
    }
}

/// Computes `out = A^T * y` using CSC columns of `A`.
#[inline]
pub(super) fn csc_mul_t_vec(a: &CscMatrix<f64>, y: &[f64], out: &mut [f64]) {
    if a.n >= 8192 {
        out.par_iter_mut().enumerate().for_each(|(c, slot)| {
            let start = a.colptr[c];
            let end = a.colptr[c + 1];
            let mut acc = 0.0f64;
            for idx in start..end {
                unsafe {
                    acc += *a.nzval.get_unchecked(idx)
                        * *y.get_unchecked(*a.rowval.get_unchecked(idx));
                }
            }
            *slot = acc;
        });
    } else {
        for (c, slot) in out.iter_mut().enumerate() {
            let start = a.colptr[c];
            let end = a.colptr[c + 1];
            let mut acc = 0.0f64;
            for idx in start..end {
                unsafe {
                    acc += *a.nzval.get_unchecked(idx)
                        * *y.get_unchecked(*a.rowval.get_unchecked(idx));
                }
            }
            *slot = acc;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpectralHint {
    Full,
    MostlyPos,
    MostlyNeg,
    AllPos,
}

/// Reusable workspace for projecting one PSD block via Cholesky early-exit,
/// partial `dsyevr` (`range='V'`), or full `dsyevd` + low-rank/co-rank `dsyrk`.
pub(super) struct PsdBlockWork {
    offset: usize,
    dim: usize,
    mat: Vec<f64>,
    orig: Vec<f64>,
    w: Vec<f64>,
    z: Vec<f64>,
    isuppz: Vec<i32>,
    work_d: Vec<f64>,
    iwork_d: Vec<i32>,
    work_r: Vec<f64>,
    iwork_r: Vec<i32>,
    hint: SpectralHint,
}

impl PsdBlockWork {
    pub(super) fn new(offset: usize, dim: usize) -> Self {
        let mut work_d = vec![0.0f64; 1];
        let mut iwork_d = vec![0i32; 1];
        let mut work_r = vec![0.0f64; 1];
        let mut iwork_r = vec![0i32; 1];
        if dim >= 2 {
            let n = dim as i32;
            let mut info = 0i32;
            let mut dummy_a = [0.0f64; 1];
            let mut dummy_w = [0.0f64; 1];
            let mut dummy_z = [0.0f64; 1];
            let mut dummy_isuppz = [0i32; 2];
            let mut m_found = 0i32;
            unsafe {
                lapack::dsyevd(
                    b'V',
                    b'U',
                    n,
                    &mut dummy_a,
                    n,
                    &mut dummy_w,
                    &mut work_d,
                    -1,
                    &mut iwork_d,
                    -1,
                    &mut info,
                );
                lapack::dsyevr(
                    b'V',
                    b'V',
                    b'U',
                    n,
                    &mut dummy_a,
                    n,
                    -1.0,
                    0.0,
                    0,
                    0,
                    0.0,
                    &mut m_found,
                    &mut dummy_w,
                    &mut dummy_z,
                    n,
                    &mut dummy_isuppz,
                    &mut work_r,
                    -1,
                    &mut iwork_r,
                    -1,
                    &mut info,
                );
            }
            let lwork_d = (work_d[0] as usize).max(1 + 6 * dim + 2 * dim * dim);
            let liwork_d = (iwork_d[0] as usize).max(3 + 5 * dim);
            work_d.resize(lwork_d, 0.0);
            iwork_d.resize(liwork_d, 0);

            let lwork_r = (work_r[0] as usize).max(26 * dim);
            let liwork_r = (iwork_r[0] as usize).max(10 * dim);
            work_r.resize(lwork_r, 0.0);
            iwork_r.resize(liwork_r, 0);
        }
        Self {
            offset,
            dim,
            mat: vec![0.0; dim * dim],
            orig: vec![0.0; dim * dim],
            w: vec![0.0; dim],
            z: vec![0.0; dim * dim],
            isuppz: vec![0; (2 * dim).max(2)],
            work_d,
            iwork_d,
            work_r,
            iwork_r,
            hint: SpectralHint::Full,
        }
    }

    #[inline]
    fn unpack_upper(&mut self, svec: &[f64]) {
        let d = self.dim;
        let mut idx = 0usize;
        for j in 0..d {
            let col = j * d;
            for i in 0..j {
                let val = svec[idx] * INV_SQRT2;
                self.mat[col + i] = val;
                self.orig[col + i] = val;
                idx += 1;
            }
            let diag = svec[idx];
            self.mat[col + j] = diag;
            self.orig[col + j] = diag;
            idx += 1;
        }
    }

    #[inline]
    fn repack_upper_from_orig(&self, svec: &mut [f64]) {
        let d = self.dim;
        let mut idx = 0usize;
        for j in 0..d {
            let col = j * d;
            for i in 0..j {
                svec[idx] = self.orig[col + i] * SQRT2;
                idx += 1;
            }
            svec[idx] = self.orig[col + j];
            idx += 1;
        }
    }

    /// Projects `svec` in-place onto the PSD cone `S_+^dim` and returns an
    /// upper bound on the minimum eigenvalue (exact when negative, `>= 0` when PSD).
    fn project_svec(&mut self, svec: &mut [f64]) -> f64 {
        let d = self.dim;
        if d == 0 {
            return 0.0;
        }
        if d == 1 {
            let v = svec[0];
            if v < 0.0 {
                svec[0] = 0.0;
            }
            return v;
        }
        if d == 2 {
            let a = svec[0];
            let b = svec[1] * INV_SQRT2;
            let c = svec[2];
            let tr = a + c;
            let diff = a - c;
            let disc = (diff * diff + 4.0 * b * b).sqrt();
            let l1 = 0.5 * (tr - disc);
            let l2 = 0.5 * (tr + disc);
            if l1 >= 0.0 {
                return l1;
            }
            if l2 <= 0.0 {
                svec[0] = 0.0;
                svec[1] = 0.0;
                svec[2] = 0.0;
                return l1;
            }
            let scale = l2 / disc;
            svec[0] = scale * (l2 - c);
            svec[1] = scale * b * SQRT2;
            svec[2] = scale * (l2 - a);
            return l1;
        }

        self.unpack_upper(svec);
        let n = d as i32;

        // Fast Cholesky early-exit when previous iterate was strictly PSD (O(d^3/3) vs O(d^3) eig).
        if d >= 24 && self.hint == SpectralHint::AllPos {
            let mut info = 0i32;
            unsafe {
                lapack::dpotrf(b'U', n, &mut self.mat, n, &mut info);
            }
            if info == 0 {
                return 0.0;
            }
            // Restore upper triangle from `self.orig` for eigendecomposition
            for j in 0..d {
                let col = j * d;
                self.mat[col..col + j + 1].copy_from_slice(&self.orig[col..col + j + 1]);
            }
        }

        // For larger blocks with skewed spectrum, use partial MRRR `dsyevr` (`range='V'`)
        // to compute ONLY the smaller half of eigenpairs (negative or positive).
        if d >= 64 && (self.hint == SpectralHint::MostlyPos || self.hint == SpectralHint::MostlyNeg)
        {
            let frob = svec.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
            let bound = 2.0 * frob + 1.0;
            let (vl, vu, find_neg) = if self.hint == SpectralHint::MostlyPos {
                (-bound, 0.0, true)
            } else {
                (0.0, bound, false)
            };
            let mut m_found = 0i32;
            let mut info = 0i32;
            let lwork = self.work_r.len() as i32;
            let liwork = self.iwork_r.len() as i32;
            unsafe {
                lapack::dsyevr(
                    b'V',
                    b'V',
                    b'U',
                    n,
                    &mut self.mat,
                    n,
                    vl,
                    vu,
                    0,
                    0,
                    0.0,
                    &mut m_found,
                    &mut self.w,
                    &mut self.z,
                    n,
                    &mut self.isuppz,
                    &mut self.work_r,
                    lwork,
                    &mut self.iwork_r,
                    liwork,
                    &mut info,
                );
            }
            if info == 0 {
                let m = m_found as usize;
                if find_neg {
                    if m == 0 {
                        self.hint = SpectralHint::AllPos;
                        return 0.0;
                    }
                    if m == d {
                        svec.fill(0.0);
                        self.hint = SpectralHint::MostlyNeg;
                        return self.w[0];
                    }
                    // Update hint for next iteration
                    self.hint = if m * 3 <= d {
                        SpectralHint::MostlyPos
                    } else if (d - m) * 3 <= d {
                        SpectralHint::MostlyNeg
                    } else {
                        SpectralHint::Full
                    };
                    // Co-rank update: P = A_orig + V_- diag(|w_-|) V_-^T
                    for k in 0..m {
                        let s = (-self.w[k]).max(0.0).sqrt();
                        let col = &mut self.z[k * d..(k + 1) * d];
                        for v in col {
                            *v *= s;
                        }
                    }
                    unsafe {
                        blas::dsyrk(
                            b'U',
                            b'N',
                            n,
                            m as i32,
                            1.0,
                            &self.z[..m * d],
                            n,
                            1.0,
                            &mut self.orig,
                            n,
                        );
                    }
                    self.repack_upper_from_orig(svec);
                    return self.w[0];
                } else {
                    if m == 0 {
                        svec.fill(0.0);
                        self.hint = SpectralHint::MostlyNeg;
                        return -1.0;
                    }
                    if m == d {
                        self.hint = SpectralHint::AllPos;
                        return 0.0;
                    }
                    self.hint = if m * 3 <= d {
                        SpectralHint::MostlyNeg
                    } else if (d - m) * 3 <= d {
                        SpectralHint::MostlyPos
                    } else {
                        SpectralHint::Full
                    };
                    // Low-rank reconstruction: P = V_+ diag(w_+) V_+^T
                    for k in 0..m {
                        let s = self.w[k].max(0.0).sqrt();
                        let col = &mut self.z[k * d..(k + 1) * d];
                        for v in col {
                            *v *= s;
                        }
                    }
                    unsafe {
                        blas::dsyrk(
                            b'U',
                            b'N',
                            n,
                            m as i32,
                            1.0,
                            &self.z[..m * d],
                            n,
                            0.0,
                            &mut self.orig,
                            n,
                        );
                    }
                    self.repack_upper_from_orig(svec);
                    return -1.0;
                }
            }
            // Fall back to dsyevd if dsyevr reported non-zero info
            for j in 0..d {
                let col = j * d;
                self.mat[col..col + j + 1].copy_from_slice(&self.orig[col..col + j + 1]);
            }
        }

        // Standard full `dsyevd` path
        let lwork = self.work_d.len() as i32;
        let liwork = self.iwork_d.len() as i32;
        let mut info = 0i32;
        unsafe {
            lapack::dsyevd(
                b'V',
                b'U',
                n,
                &mut self.mat,
                n,
                &mut self.w,
                &mut self.work_d,
                lwork,
                &mut self.iwork_d,
                liwork,
                &mut info,
            );
        }
        debug_assert_eq!(info, 0, "dsyevd failed with info={info}");

        let min_eig = self.w[0];
        if min_eig >= 0.0 {
            self.hint = SpectralHint::AllPos;
            return min_eig;
        }
        let max_eig = self.w[d - 1];
        if max_eig <= 0.0 {
            svec.fill(0.0);
            self.hint = SpectralHint::MostlyNeg;
            return min_eig;
        }

        let n_neg = self.w.partition_point(|&lam| lam < 0.0);
        let n_pos = d - n_neg;
        self.hint = if n_neg * 3 <= d {
            SpectralHint::MostlyPos
        } else if n_pos * 3 <= d {
            SpectralHint::MostlyNeg
        } else {
            SpectralHint::Full
        };

        if n_pos <= n_neg {
            for k in 0..n_pos {
                let s = self.w[n_neg + k].sqrt();
                let src = &self.mat[(n_neg + k) * d..(n_neg + k + 1) * d];
                let dst = &mut self.z[k * d..(k + 1) * d];
                for i in 0..d {
                    dst[i] = src[i] * s;
                }
            }
            unsafe {
                blas::dsyrk(
                    b'U',
                    b'N',
                    n,
                    n_pos as i32,
                    1.0,
                    &self.z[..n_pos * d],
                    n,
                    0.0,
                    &mut self.orig,
                    n,
                );
            }
        } else {
            for k in 0..n_neg {
                let s = (-self.w[k]).sqrt();
                let src = &self.mat[k * d..(k + 1) * d];
                let dst = &mut self.z[k * d..(k + 1) * d];
                for i in 0..d {
                    dst[i] = src[i] * s;
                }
            }
            unsafe {
                blas::dsyrk(
                    b'U',
                    b'N',
                    n,
                    n_neg as i32,
                    1.0,
                    &self.z[..n_neg * d],
                    n,
                    1.0,
                    &mut self.orig,
                    n,
                );
            }
        }

        self.repack_upper_from_orig(svec);
        min_eig
    }
}

/// Computes the exact minimum eigenvalue of a symmetric matrix stored in svec format.
fn min_eigenvalue_svec(d: usize, svec: &[f64]) -> f64 {
    if d == 0 {
        return 0.0;
    }
    if d == 1 {
        return svec[0];
    }
    let mut blk = PsdBlockWork::new(0, d);
    blk.unpack_upper(svec);
    let n = d as i32;
    let lwork = blk.work_d.len() as i32;
    let liwork = blk.iwork_d.len() as i32;
    let mut info = 0i32;
    unsafe {
        lapack::dsyevd(
            b'N',
            b'U',
            n,
            &mut blk.mat,
            n,
            &mut blk.w,
            &mut blk.work_d,
            lwork,
            &mut blk.iwork_d,
            liwork,
            &mut info,
        );
    }
    blk.w[0]
}

/// Matrix-free adaptive restarted Halpern PDHG solver for linear/conic SDPs.
pub struct PdhgSolver {
    settings: PdhgSettings,
}

impl PdhgSolver {
    /// Creates a new [`PdhgSolver`] with the given settings.
    pub fn new(settings: PdhgSettings) -> Self {
        Self { settings }
    }

    /// Solves `min q^T x  s.t.  A x + s = b,  s in K` with optional warm-start `(x0, y0)`.
    pub fn solve(
        &self,
        q: &[f64],
        a: &CscMatrix<f64>,
        b: &[f64],
        cones: &[SupportedConeT<f64>],
        warm_start: Option<(&[f64], &[f64])>,
    ) -> PdhgSolution {
        let t0 = Instant::now();
        let n = q.len();
        let m = b.len();
        assert_eq!(a.m, m, "A.m must equal b.len()");
        assert_eq!(a.n, n, "A.n must equal q.len()");

        // Parse cone layout
        let mut cone_ranges: Vec<(SupportedConeT<f64>, usize, usize)> =
            Vec::with_capacity(cones.len());
        let mut psd_blocks: Vec<PsdBlockWork> = Vec::new();
        let mut offset = 0usize;
        for cone in cones {
            let len = match cone {
                SupportedConeT::ZeroConeT(d) => *d,
                SupportedConeT::NonnegativeConeT(d) => *d,
                SupportedConeT::PSDTriangleConeT(d) => {
                    let d = *d;
                    psd_blocks.push(PsdBlockWork::new(offset, d));
                    d * (d + 1) / 2
                }
                other => panic!(
                    "PdhgSolver only supports Zero, Nonnegative, and PSDTriangle cones; got {other:?}"
                ),
            };
            cone_ranges.push((cone.clone(), offset, offset + len));
            offset += len;
        }
        assert_eq!(offset, m, "Sum of cone dimensions must equal b.len()");

        // 1. Cone-preserving Ruiz equilibration: A_hat = D_r * A * D_c
        let mut d_row = vec![1.0f64; m];
        let mut d_col = vec![1.0f64; n];
        let mut a_scaled = a.clone();

        for _ in 0..self.settings.ruiz_iters {
            let mut r_norm = vec![0.0f64; m];
            for col in 0..n {
                for idx in a_scaled.colptr[col]..a_scaled.colptr[col + 1] {
                    let r = a_scaled.rowval[idx];
                    let v = a_scaled.nzval[idx].abs();
                    if v > r_norm[r] {
                        r_norm[r] = v;
                    }
                }
            }
            for &(ref cone, start, end) in &cone_ranges {
                if matches!(cone, SupportedConeT::PSDTriangleConeT(_)) {
                    let mut bmax = 0.0f64;
                    for &v in &r_norm[start..end] {
                        if v > bmax {
                            bmax = v;
                        }
                    }
                    r_norm[start..end].fill(bmax);
                }
            }
            let mut c_norm = vec![0.0f64; n];
            for col in 0..n {
                let mut cmax = 0.0f64;
                for idx in a_scaled.colptr[col]..a_scaled.colptr[col + 1] {
                    let v = a_scaled.nzval[idx].abs();
                    if v > cmax {
                        cmax = v;
                    }
                }
                c_norm[col] = cmax;
            }
            for i in 0..m {
                let s = if r_norm[i] > 1e-12 {
                    1.0 / r_norm[i].sqrt()
                } else {
                    1.0
                };
                r_norm[i] = s;
                d_row[i] *= s;
            }
            for j in 0..n {
                let s = if c_norm[j] > 1e-12 {
                    1.0 / c_norm[j].sqrt()
                } else {
                    1.0
                };
                c_norm[j] = s;
                d_col[j] *= s;
            }
            for col in 0..n {
                let cs = c_norm[col];
                for idx in a_scaled.colptr[col]..a_scaled.colptr[col + 1] {
                    let r = a_scaled.rowval[idx];
                    a_scaled.nzval[idx] *= r_norm[r] * cs;
                }
            }
        }

        let a_csr = CsrMatrix::from_csc(&a_scaled);
        let q_hat: Vec<f64> = q.iter().zip(d_col.iter()).map(|(qi, di)| qi * di).collect();
        let b_hat: Vec<f64> = b.iter().zip(d_row.iter()).map(|(bi, di)| bi * di).collect();

        // 2. Estimate ||A_hat||_2 via power iteration
        let norm_a = estimate_spectral_norm(&a_scaled, &a_csr, 25);
        let eta_base = if norm_a > 1e-12 { 0.99 / norm_a } else { 1.0 };
        let mut eta = eta_base;

        let norm_q_hat = l2_norm(&q_hat);
        let norm_b_hat = l2_norm(&b_hat);
        let mut omega = if norm_q_hat > 1e-10 && norm_b_hat > 1e-10 {
            (norm_q_hat / norm_b_hat).clamp(1e-3, 1e3)
        } else {
            1.0
        };

        // 3. Initialize iterates (with optional warm-start)
        let mut x = vec![0.0f64; n];
        let mut y = vec![0.0f64; m];
        if let Some((x0, y0)) = warm_start {
            for j in 0..n {
                x[j] = x0[j] / d_col[j];
            }
            for i in 0..m {
                y[i] = y0[i] / d_row[i];
            }
        }

        let mut x_prev = x.clone();
        let mut y_prev = y.clone();
        let mut aty_prev = vec![0.0f64; n];
        let mut x_bar = vec![0.0f64; n];
        let mut y_bar = vec![0.0f64; m];
        let mut x_avg = vec![0.0f64; n];
        let mut y_avg = vec![0.0f64; m];
        let mut x_restart = x.clone();
        let mut y_restart = y.clone();
        let mut aty = vec![0.0f64; n];
        let mut ax = vec![0.0f64; m];
        let mut x_extrap = vec![0.0f64; n];
        let mut weight_sum = 0.0f64;

        let norm_b = l2_norm(b);
        let norm_q = l2_norm(q);
        let a_orig_csr = CsrMatrix::from_csc(a);
        let mut tmp_x = vec![0.0f64; n];
        let mut tmp_y = vec![0.0f64; m];
        let mut tmp_s = vec![0.0f64; m];
        let mut tmp_rd = vec![0.0f64; n];

        let mut epoch_len = 0usize;
        let mut last_restart_kkt = f64::INFINITY;
        let mut prev_check_kkt = f64::INFINITY;
        let mut status = PdhgStatus::MaxIterations;
        let mut final_iters = self.settings.max_iter;

        csc_mul_t_vec(&a_scaled, &y, &mut aty);

        for iter in 1..=self.settings.max_iter {
            x_prev.copy_from_slice(&x);
            y_prev.copy_from_slice(&y);
            aty_prev.copy_from_slice(&aty);

            // Adaptive cuPDLP step-size line search (typically accepts on 1st try)
            let mut accepted_eta = eta;
            for _ls in 0..12 {
                let tau = eta / omega;
                let sigma = eta * omega;

                for j in 0..n {
                    let x_new = x_prev[j] - tau * (q_hat[j] + aty_prev[j]);
                    x_extrap[j] = 2.0 * x_new - x_prev[j];
                    x[j] = x_new;
                }

                a_csr.mul_vec(&x_extrap, &mut ax);
                for i in 0..m {
                    y[i] = y_prev[i] + sigma * (ax[i] - b_hat[i]);
                }
                project_dual_cones(&mut y, &cone_ranges, &mut psd_blocks);

                csc_mul_t_vec(&a_scaled, &y, &mut aty);

                let mut dx_sq = 0.0f64;
                let mut inter = 0.0f64;
                for j in 0..n {
                    let dx = x[j] - x_prev[j];
                    dx_sq += dx * dx;
                    inter += (aty[j] - aty_prev[j]) * dx;
                }
                let mut dy_sq = 0.0f64;
                for i in 0..m {
                    let dy = y[i] - y_prev[i];
                    dy_sq += dy * dy;
                }
                let denom = 2.0 * inter.abs();
                let movement = omega * dx_sq + dy_sq / omega;
                let eta_lim = if denom > 1e-30 {
                    movement / denom
                } else {
                    f64::INFINITY
                };

                accepted_eta = eta;
                if eta <= eta_lim || eta <= eta_base {
                    let k_pow = ((iter as f64) + 1.0).powf(-0.3);
                    let eta_grow = eta * (1.0 + k_pow);
                    let eta_cap = (0.9 * eta_lim).min(12.0 * eta_base);
                    eta = eta_grow.min(eta_cap).max(eta_base);
                    break;
                } else {
                    eta = (0.8 * eta_lim).min(0.5 * eta).max(eta_base);
                }
            }

            epoch_len += 1;
            weight_sum += accepted_eta;
            for j in 0..n {
                x_bar[j] += accepted_eta * x[j];
            }
            for i in 0..m {
                y_bar[i] += accepted_eta * y[i];
            }

            if iter % self.settings.check_interval == 0 || iter == self.settings.max_iter {
                let inv_k = 1.0 / weight_sum;
                for j in 0..n {
                    x_avg[j] = x_bar[j] * inv_k;
                }
                for i in 0..m {
                    y_avg[i] = y_bar[i] * inv_k;
                }

                let cur_kkt = eval_kkt_unscaled(
                    &x,
                    &y,
                    &d_col,
                    &d_row,
                    q,
                    a,
                    &a_orig_csr,
                    b,
                    norm_b,
                    norm_q,
                    &cone_ranges,
                    &mut psd_blocks,
                    &mut tmp_x,
                    &mut tmp_y,
                    &mut tmp_s,
                    &mut tmp_rd,
                );
                let avg_kkt = eval_kkt_unscaled(
                    &x_avg,
                    &y_avg,
                    &d_col,
                    &d_row,
                    q,
                    a,
                    &a_orig_csr,
                    b,
                    norm_b,
                    norm_q,
                    &cone_ranges,
                    &mut psd_blocks,
                    &mut tmp_x,
                    &mut tmp_y,
                    &mut tmp_s,
                    &mut tmp_rd,
                );

                let use_avg = avg_kkt.max_err() < cur_kkt.max_err();
                let best = if use_avg { avg_kkt } else { cur_kkt };

                if self.settings.verbose
                    && (iter % (self.settings.check_interval * 5) == 0
                        || best.max_err() <= self.settings.tol)
                {
                    eprintln!(
                        "[PDHG iter={iter:6}] pobj={:.8e} dobj={:.8e} pres={:.2e} dres={:.2e} gap={:.2e} omega={:.2e} eta={:.2e}",
                        best.pobj, best.dobj, best.pres, best.dres, best.gap, omega, eta
                    );
                }

                if best.max_err() <= self.settings.tol {
                    if use_avg {
                        x.copy_from_slice(&x_avg);
                        y.copy_from_slice(&y_avg);
                    }
                    status = PdhgStatus::Solved;
                    final_iters = iter;
                    break;
                }

                let cur_err = best.max_err();
                let sufficient_decay = cur_err <= self.settings.restart_decay * last_restart_kkt;
                let necessary_decay = cur_err <= 0.8 * last_restart_kkt && cur_err > prev_check_kkt;
                let epoch_cap = epoch_len >= self.settings.max_restart_epoch;

                if sufficient_decay || necessary_decay || epoch_cap {
                    if use_avg {
                        x.copy_from_slice(&x_avg);
                        y.copy_from_slice(&y_avg);
                        csc_mul_t_vec(&a_scaled, &y, &mut aty);
                    }
                    let dx_norm = diff_l2_norm(&x, &x_restart);
                    let dy_norm = diff_l2_norm(&y, &y_restart);
                    if dx_norm > 1e-12 && dy_norm > 1e-12 {
                        let ratio = (dy_norm / dx_norm).clamp(1e-5, 1e5);
                        omega = (0.5 * omega.ln() + 0.5 * ratio.ln()).exp().clamp(1e-5, 1e5);
                    }
                    x_restart.copy_from_slice(&x);
                    y_restart.copy_from_slice(&y);
                    x_bar.fill(0.0);
                    y_bar.fill(0.0);
                    weight_sum = 0.0;
                    epoch_len = 0;
                    last_restart_kkt = cur_err;
                }
                prev_check_kkt = cur_err;
            }
        }

        // Unscale final iterates and enforce exact dual cone projection
        for j in 0..n {
            tmp_x[j] = x[j] * d_col[j];
        }
        for i in 0..m {
            tmp_y[i] = y[i] * d_row[i];
        }
        for blk in &mut psd_blocks {
            blk.hint = SpectralHint::Full;
        }
        let min_dual_psd_eig = project_dual_cones(&mut tmp_y, &cone_ranges, &mut psd_blocks);

        a_orig_csr.mul_vec(&tmp_x, &mut tmp_s);
        for i in 0..m {
            tmp_s[i] = b[i] - tmp_s[i];
        }
        let final_kkt = eval_kkt_from_unscaled(
            &tmp_x,
            &tmp_y,
            &tmp_s,
            q,
            a,
            b,
            norm_b,
            norm_q,
            &cone_ranges,
            &mut psd_blocks,
            &mut tmp_rd,
        );

        PdhgSolution {
            status,
            x: tmp_x,
            y: tmp_y,
            s: tmp_s,
            primal_obj: final_kkt.pobj,
            dual_obj: final_kkt.dobj,
            primal_res: final_kkt.pres,
            dual_res: final_kkt.dres,
            rel_gap: final_kkt.gap,
            min_dual_psd_eig,
            iterations: final_iters,
            solve_time_secs: t0.elapsed().as_secs_f64(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct KktMetrics {
    pub(super) pobj: f64,
    pub(super) dobj: f64,
    pub(super) pres: f64,
    pub(super) dres: f64,
    pub(super) gap: f64,
}

impl KktMetrics {
    #[inline]
    pub(super) fn max_err(self) -> f64 {
        self.pres.max(self.dres).max(self.gap)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_kkt_unscaled(
    x_hat: &[f64],
    y_hat: &[f64],
    d_col: &[f64],
    d_row: &[f64],
    q: &[f64],
    a: &CscMatrix<f64>,
    a_csr: &CsrMatrix,
    b: &[f64],
    norm_b: f64,
    norm_q: f64,
    cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    psd_blocks: &mut [PsdBlockWork],
    tmp_x: &mut [f64],
    tmp_y: &mut [f64],
    tmp_s: &mut [f64],
    tmp_rd: &mut [f64],
) -> KktMetrics {
    for j in 0..x_hat.len() {
        tmp_x[j] = x_hat[j] * d_col[j];
    }
    for i in 0..y_hat.len() {
        tmp_y[i] = y_hat[i] * d_row[i];
    }
    a_csr.mul_vec(tmp_x, tmp_s);
    for i in 0..b.len() {
        tmp_s[i] = b[i] - tmp_s[i];
    }
    eval_kkt_from_unscaled(
        tmp_x,
        tmp_y,
        tmp_s,
        q,
        a,
        b,
        norm_b,
        norm_q,
        cone_ranges,
        psd_blocks,
        tmp_rd,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_kkt_from_unscaled(
    x: &[f64],
    y: &[f64],
    s: &[f64],
    q: &[f64],
    a: &CscMatrix<f64>,
    b: &[f64],
    norm_b: f64,
    norm_q: f64,
    cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    psd_blocks: &mut [PsdBlockWork],
    tmp_rd: &mut [f64],
) -> KktMetrics {
    let pobj: f64 = q.iter().zip(x.iter()).map(|(qi, xi)| qi * xi).sum();
    let dobj: f64 = -b.iter().zip(y.iter()).map(|(bi, yi)| bi * yi).sum::<f64>();

    csc_mul_t_vec(a, y, tmp_rd);
    let mut dres_sq = 0.0f64;
    for j in 0..q.len() {
        let r = tmp_rd[j] + q[j];
        dres_sq += r * r;
    }
    let dres = dres_sq.sqrt() / (1.0 + norm_q);

    let mut pres_sq = 0.0f64;
    for &(ref cone, start, end) in cone_ranges {
        match *cone {
            SupportedConeT::ZeroConeT(_) => {
                for &v in &s[start..end] {
                    pres_sq += v * v;
                }
            }
            SupportedConeT::NonnegativeConeT(_) => {
                for &v in &s[start..end] {
                    if v < 0.0 {
                        pres_sq += v * v;
                    }
                }
            }
            SupportedConeT::PSDTriangleConeT(_) => {}
            _ => {}
        }
    }
    let psd_pres_sq: f64 = psd_blocks
        .par_iter_mut()
        .map(|blk| {
            let d = blk.dim;
            if d == 0 {
                return 0.0;
            }
            let slice = &s[blk.offset..blk.offset + d * (d + 1) / 2];
            if d == 1 {
                return if slice[0] < 0.0 {
                    slice[0] * slice[0]
                } else {
                    0.0
                };
            }
            let mut idx = 0usize;
            for j in 0..d {
                let col = j * d;
                for i in 0..j {
                    blk.mat[col + i] = slice[idx] * INV_SQRT2;
                    idx += 1;
                }
                blk.mat[col + j] = slice[idx];
                idx += 1;
            }
            let n = d as i32;
            let lwork = blk.work_d.len() as i32;
            let liwork = blk.iwork_d.len() as i32;
            let mut info = 0i32;
            unsafe {
                lapack::dsyevd(
                    b'N',
                    b'U',
                    n,
                    &mut blk.mat,
                    n,
                    &mut blk.w,
                    &mut blk.work_d,
                    lwork,
                    &mut blk.iwork_d,
                    liwork,
                    &mut info,
                );
            }
            blk.w
                .iter()
                .filter(|&&lam| lam < 0.0)
                .map(|&lam| lam * lam)
                .sum::<f64>()
        })
        .sum();
    pres_sq += psd_pres_sq;
    let pres = pres_sq.sqrt() / (1.0 + norm_b);

    let gap = (pobj - dobj).abs() / (1.0 + pobj.abs() + dobj.abs());
    KktMetrics {
        pobj,
        dobj,
        pres,
        dres,
        gap,
    }
}

/// Projects `y` in-place onto `K*` using Rayon parallelism across PSD blocks.
fn project_dual_cones(
    y: &mut [f64],
    cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    psd_blocks: &mut [PsdBlockWork],
) -> f64 {
    for &(ref cone, start, end) in cone_ranges {
        if matches!(cone, SupportedConeT::NonnegativeConeT(_)) {
            for v in &mut y[start..end] {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }

    if psd_blocks.is_empty() {
        return 0.0;
    }

    let y_ptr = y.as_mut_ptr() as usize;
    psd_blocks
        .par_iter_mut()
        .map(|blk| {
            let len = blk.dim * (blk.dim + 1) / 2;
            let slice =
                unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut f64).add(blk.offset), len) };
            blk.project_svec(slice)
        })
        .reduce(|| 0.0f64, f64::min)
}

fn estimate_spectral_norm(a_csc: &CscMatrix<f64>, a_csr: &CsrMatrix, iters: usize) -> f64 {
    let n = a_csc.n;
    let m = a_csc.m;
    if n == 0 || m == 0 {
        return 0.0;
    }
    let mut v = vec![0.0f64; n];
    for (j, slot) in v.iter_mut().enumerate() {
        *slot = ((j as f64 + 1.0) * 0.618_033_988_75).sin();
    }
    let mut norm = l2_norm(&v);
    if norm == 0.0 {
        v[0] = 1.0;
        norm = 1.0;
    }
    for x in &mut v {
        *x /= norm;
    }
    let mut u = vec![0.0f64; m];
    let mut sigma = 0.0f64;
    for _ in 0..iters {
        a_csr.mul_vec(&v, &mut u);
        let unorm = l2_norm(&u);
        if unorm == 0.0 {
            return 0.0;
        }
        sigma = unorm;
        for x in &mut u {
            *x /= unorm;
        }
        csc_mul_t_vec(a_csc, &u, &mut v);
        let vnorm = l2_norm(&v);
        if vnorm == 0.0 {
            return 0.0;
        }
        for x in &mut v {
            *x /= vnorm;
        }
    }
    sigma
}

#[inline]
pub(super) fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[inline]
fn diff_l2_norm(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{DefaultSettings, DefaultSolver, IPSolver};

    #[test]
    fn pdhg_matches_ipm_on_small_psd() {
        let q = vec![1.0, 1.0];
        let b = vec![0.0, SQRT2, 0.0];
        let a = CscMatrix::new(3, 2, vec![0, 1, 2], vec![0, 2], vec![-1.0, -1.0]);
        let cones = vec![SupportedConeT::PSDTriangleConeT(2)];

        let p_zero = CscMatrix::zeros((2, 2));
        let mut ipm =
            DefaultSolver::new(&p_zero, &q, &a, &b, &cones, DefaultSettings::default()).unwrap();
        ipm.solve();

        let pdhg = PdhgSolver::new(PdhgSettings {
            tol: 1e-7,
            max_iter: 20_000,
            ..Default::default()
        });
        let sol = pdhg.solve(&q, &a, &b, &cones, None);
        assert_eq!(sol.status, PdhgStatus::Solved);
        assert!((sol.primal_obj - ipm.solution.obj_val).abs() < 1e-5);
        assert!((sol.primal_obj - 2.0).abs() < 1e-5);

        let cert = sol.certify_lower_bound(&q, &a, &b, &cones, &[10.0, 10.0], &[10.0]);
        assert!(cert <= 2.0 + 1e-10 && cert >= 2.0 - 1e-4, "cert={cert}");
    }
}
