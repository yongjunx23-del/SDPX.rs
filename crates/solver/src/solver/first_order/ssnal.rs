//! Matrix-free Augmented Lagrangian + Semismooth Newton-CG (SSNAL) solver.
//!
//! Solves standard-form linear/conic SDPs
//!   `min q^T x  s.t.  A x + s = b,  s in K`
//! using cone-preserving Ruiz equilibration and minimizing the reduced primal
//! augmented Lagrangian
//!   `Phi_sigma(x) = q^T x + (1 / (2 sigma)) (||Pi_{K*}(y + sigma (A x - b))||^2 - ||y||^2)`
//! via Semismooth Newton with matrix-free diagonally-preconditioned Conjugate
//! Gradient (CG) and exact Loewner divided-difference Clarke Jacobians on each
//! PSD block.
//!
//! Because `dsyevd` is only called once per Newton step (skipped entirely via
//! `dpotrf` when a block is strictly PSD) and neither the `n x n` nor `m x m`
//! Schur complement is ever formed, SSNAL bridges first-order memory footprint
//! with second-order convergence speed.

use super::{
    csc_mul_t_vec, eval_kkt_from_unscaled, l2_norm, CsrMatrix, PdhgSolution, PdhgStatus, INV_SQRT2,
    SQRT2,
};
use crate::algebra::CscMatrix;
use crate::solver::cones::SupportedConeT;
use rayon::prelude::*;
use std::time::Instant;

/// Configuration settings for [`SsnalSolver`].
#[derive(Debug, Clone)]
pub struct SsnalSettings {
    /// Maximum outer ALM iterations.
    pub max_outer_iter: usize,
    /// Maximum Semismooth Newton steps per ALM subproblem.
    pub max_newton_iter: usize,
    /// Maximum CG iterations per Newton linear system.
    pub max_cg_iter: usize,
    /// Target relative KKT tolerance (primal, dual, and duality gap).
    pub tol: f64,
    /// Number of cone-preserving Ruiz equilibration passes (0 disables equilibration).
    pub ruiz_iters: usize,
    /// Initial ALM penalty parameter `sigma` (in equilibrated coordinates).
    pub sigma_init: f64,
    /// Minimum clamp for `sigma`.
    pub sigma_min: f64,
    /// Maximum clamp for `sigma`.
    pub sigma_max: f64,
    /// Print iteration diagnostics when `true`.
    pub verbose: bool,
}

impl Default for SsnalSettings {
    fn default() -> Self {
        Self {
            max_outer_iter: 60,
            max_newton_iter: 20,
            max_cg_iter: 150,
            tol: 1e-6,
            ruiz_iters: 10,
            sigma_init: 1.0,
            sigma_min: 1e-4,
            sigma_max: 1e7,
            verbose: false,
        }
    }
}

/// Cached spectral decomposition of one PSD block for fast Clarke Jacobian
/// directional derivatives `J_{Pi_{S_+}}(W)[V] = Q (Omega .* (Q^T V Q)) Q^T`.
struct SsnPsdBlock {
    offset: usize,
    dim: usize,
    /// Eigenvectors `Q` (column-major `d x d`) of `W = y + sigma (A x - b)`.
    q_mat: Vec<f64>,
    /// Eigenvalues `lambda` in ascending order (`w[0..n_neg] <= 0`, `w[n_neg..d] > 0`).
    w: Vec<f64>,
    /// Number of non-positive eigenvalues (`beta` index count).
    n_neg: usize,
    /// Precomputed Loewner divided-difference block `omega_ab[i * n_neg + j] = lam_pos[i] / (lam_pos[i] - lam_neg[j])`.
    omega_ab: Vec<f64>,
    /// Scratch matrices for `Q^T V Q` and `Q (Omega .* (Q^T V Q)) Q^T`.
    v_mat: Vec<f64>,
    tmp1: Vec<f64>,
    tmp2: Vec<f64>,
    work_d: Vec<f64>,
    iwork_d: Vec<i32>,
    /// Whether the previous factorization was strictly positive definite (`n_neg == 0`).
    was_strictly_pos: bool,
}

impl SsnPsdBlock {
    fn new(offset: usize, dim: usize) -> Self {
        let mut work_d = vec![0.0f64; 1];
        let mut iwork_d = vec![0i32; 1];
        if dim >= 2 {
            let n = dim as i32;
            let mut info = 0i32;
            let mut dummy_a = [0.0f64; 1];
            let mut dummy_w = [0.0f64; 1];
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
            }
            let lwork = (work_d[0] as usize).max(1 + 6 * dim + 2 * dim * dim);
            let liwork = (iwork_d[0] as usize).max(3 + 5 * dim);
            work_d.resize(lwork, 0.0);
            iwork_d.resize(liwork, 0);
        }
        Self {
            offset,
            dim,
            q_mat: vec![0.0; dim * dim],
            w: vec![0.0; dim],
            n_neg: 0,
            omega_ab: Vec::new(),
            v_mat: vec![0.0; dim * dim],
            tmp1: vec![0.0; dim * dim],
            tmp2: vec![0.0; dim * dim],
            work_d,
            iwork_d,
            was_strictly_pos: false,
        }
    }

    /// Fraction of positive eigenvalues (used as block weight in active diagonal preconditioner).
    #[inline]
    fn active_fraction(&self) -> f64 {
        if self.dim == 0 {
            0.0
        } else {
            ((self.dim - self.n_neg) as f64) / (self.dim as f64)
        }
    }

    /// Eigendecompose `w_svec`, write `z_svec = Pi_{S_+}(w_svec)`, and cache
    /// `(Q, w, omega_ab)` for subsequent CG directional derivatives.
    /// Returns `(||z_svec||^2, min_eig_upper_bound)`.
    fn factor_and_project(&mut self, w_svec: &[f64], z_svec: &mut [f64]) -> (f64, f64) {
        let d = self.dim;
        if d == 0 {
            return (0.0, 0.0);
        }
        if d == 1 {
            let v = w_svec[0];
            self.w[0] = v;
            self.q_mat[0] = 1.0;
            if v > 0.0 {
                self.n_neg = 0;
                self.was_strictly_pos = true;
                z_svec[0] = v;
                return (v * v, v);
            } else {
                self.n_neg = 1;
                self.was_strictly_pos = false;
                z_svec[0] = 0.0;
                return (0.0, v);
            }
        }

        // Unpack upper triangle into `self.q_mat`
        let mut idx = 0usize;
        for j in 0..d {
            let col = j * d;
            for i in 0..j {
                self.q_mat[col + i] = w_svec[idx] * INV_SQRT2;
                idx += 1;
            }
            self.q_mat[col + j] = w_svec[idx];
            idx += 1;
        }

        let n = d as i32;

        // Fast Cholesky early-exit when previous step was strictly PSD:
        // if dpotrf succeeds, W is strictly PD => z = W, J = Identity, skip dsyevd!
        if d >= 24 && self.was_strictly_pos {
            let mut info = 0i32;
            unsafe {
                lapack::dpotrf(b'U', n, &mut self.q_mat, n, &mut info);
            }
            if info == 0 {
                self.n_neg = 0;
                z_svec.copy_from_slice(w_svec);
                let sq: f64 = z_svec.iter().map(|v| v * v).sum();
                return (sq, 0.0);
            }
            // Restore upper triangle before falling through to dsyevd
            let mut idx_r = 0usize;
            for j in 0..d {
                let col = j * d;
                for i in 0..j {
                    self.q_mat[col + i] = w_svec[idx_r] * INV_SQRT2;
                    idx_r += 1;
                }
                self.q_mat[col + j] = w_svec[idx_r];
                idx_r += 1;
            }
        }

        let lwork = self.work_d.len() as i32;
        let liwork = self.iwork_d.len() as i32;
        let mut info = 0i32;
        unsafe {
            lapack::dsyevd(
                b'V',
                b'U',
                n,
                &mut self.q_mat,
                n,
                &mut self.w,
                &mut self.work_d,
                lwork,
                &mut self.iwork_d,
                liwork,
                &mut info,
            );
        }
        debug_assert_eq!(info, 0, "SSNAL dsyevd failed with info={info}");

        let n_neg = self.w.partition_point(|&lam| lam <= 0.0);
        let n_pos = d - n_neg;
        self.n_neg = n_neg;
        self.was_strictly_pos = n_neg == 0;

        self.omega_ab.resize(n_pos * n_neg, 0.0);
        for ia in 0..n_pos {
            let la = self.w[n_neg + ia];
            let row = ia * n_neg;
            for ib in 0..n_neg {
                let lb = self.w[ib];
                self.omega_ab[row + ib] = la / (la - lb);
            }
        }

        if n_pos == 0 {
            z_svec.fill(0.0);
            return (0.0, self.w[0]);
        }
        if n_neg == 0 {
            z_svec.copy_from_slice(w_svec);
            let sq: f64 = z_svec.iter().map(|v| v * v).sum();
            return (sq, self.w[0]);
        }

        if n_pos <= n_neg {
            for k in 0..n_pos {
                let s = self.w[n_neg + k].sqrt();
                let src = &self.q_mat[(n_neg + k) * d..(n_neg + k + 1) * d];
                let dst = &mut self.tmp1[k * d..(k + 1) * d];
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
                    &self.tmp1[..n_pos * d],
                    n,
                    0.0,
                    &mut self.v_mat,
                    n,
                );
            }
        } else {
            let mut idx2 = 0usize;
            for j in 0..d {
                let col = j * d;
                for i in 0..j {
                    self.v_mat[col + i] = w_svec[idx2] * INV_SQRT2;
                    idx2 += 1;
                }
                self.v_mat[col + j] = w_svec[idx2];
                idx2 += 1;
            }
            for k in 0..n_neg {
                let s = (-self.w[k]).sqrt();
                let src = &self.q_mat[k * d..(k + 1) * d];
                let dst = &mut self.tmp1[k * d..(k + 1) * d];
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
                    &self.tmp1[..n_neg * d],
                    n,
                    1.0,
                    &mut self.v_mat,
                    n,
                );
            }
        }

        let mut idx3 = 0usize;
        let mut sq = 0.0f64;
        for j in 0..d {
            let col = j * d;
            for i in 0..j {
                let val = self.v_mat[col + i] * SQRT2;
                z_svec[idx3] = val;
                sq += val * val;
                idx3 += 1;
            }
            let diag = self.v_mat[col + j];
            z_svec[idx3] = diag;
            sq += diag * diag;
            idx3 += 1;
        }
        (sq, self.w[0])
    }

    /// Applies the exact Clarke Jacobian `out_svec = J_{Pi_{S_+}}(W)[in_svec]`
    /// using the cached eigendecomposition `(Q, w, omega_ab)` in `O(min(r, d-r) * d^2)` FLOPs.
    fn apply_jacobian(&mut self, in_svec: &[f64], out_svec: &mut [f64]) {
        let d = self.dim;
        if d == 0 {
            return;
        }
        let n_neg = self.n_neg;
        let n_pos = d - n_neg;
        if n_pos == 0 {
            out_svec.fill(0.0);
            return;
        }
        if n_neg == 0 {
            out_svec.copy_from_slice(in_svec);
            return;
        }
        if d == 1 {
            out_svec[0] = if n_pos == 1 { in_svec[0] } else { 0.0 };
            return;
        }
        // Skip zero input blocks cleanly
        if in_svec.iter().all(|&v| v == 0.0) {
            out_svec.fill(0.0);
            return;
        }

        let mut idx = 0usize;
        for j in 0..d {
            let col = j * d;
            for i in 0..j {
                let val = in_svec[idx] * INV_SQRT2;
                self.v_mat[col + i] = val;
                self.v_mat[i * d + j] = val;
                idx += 1;
            }
            self.v_mat[col + j] = in_svec[idx];
            idx += 1;
        }

        let n = d as i32;
        if n_pos <= n_neg {
            let q_pos = &self.q_mat[n_neg * d..];
            let q_neg = &self.q_mat[..n_neg * d];
            unsafe {
                blas::dgemm(
                    b'N',
                    b'N',
                    n,
                    n_pos as i32,
                    n,
                    1.0,
                    &self.v_mat,
                    n,
                    q_pos,
                    n,
                    0.0,
                    &mut self.tmp1[..d * n_pos],
                    n,
                );
                blas::dgemm(
                    b'T',
                    b'N',
                    n_pos as i32,
                    n_pos as i32,
                    n,
                    1.0,
                    q_pos,
                    n,
                    &self.tmp1[..d * n_pos],
                    n,
                    0.0,
                    &mut self.tmp2[..n_pos * n_pos],
                    n_pos as i32,
                );
                let h_np_off = n_pos * n_pos;
                blas::dgemm(
                    b'T',
                    b'N',
                    n_neg as i32,
                    n_pos as i32,
                    n,
                    1.0,
                    q_neg,
                    n,
                    &self.tmp1[..d * n_pos],
                    n,
                    0.0,
                    &mut self.tmp2[h_np_off..h_np_off + n_neg * n_pos],
                    n_neg as i32,
                );
                for ia in 0..n_pos {
                    let col_off = h_np_off + ia * n_neg;
                    let om_row = ia * n_neg;
                    for ib in 0..n_neg {
                        self.tmp2[col_off + ib] *= self.omega_ab[om_row + ib];
                    }
                }
                blas::dgemm(
                    b'N',
                    b'N',
                    n,
                    n_pos as i32,
                    n_pos as i32,
                    0.5,
                    q_pos,
                    n,
                    &self.tmp2[..n_pos * n_pos],
                    n_pos as i32,
                    0.0,
                    &mut self.tmp1[..d * n_pos],
                    n,
                );
                blas::dgemm(
                    b'N',
                    b'N',
                    n,
                    n_pos as i32,
                    n_neg as i32,
                    1.0,
                    q_neg,
                    n,
                    &self.tmp2[h_np_off..h_np_off + n_neg * n_pos],
                    n_neg as i32,
                    1.0,
                    &mut self.tmp1[..d * n_pos],
                    n,
                );
                blas::dsyr2k(
                    b'U',
                    b'N',
                    n,
                    n_pos as i32,
                    1.0,
                    &self.tmp1[..d * n_pos],
                    n,
                    q_pos,
                    n,
                    0.0,
                    &mut self.v_mat,
                    n,
                );
            }
        } else {
            let q_pos = &self.q_mat[n_neg * d..];
            let q_neg = &self.q_mat[..n_neg * d];
            unsafe {
                blas::dgemm(
                    b'N',
                    b'N',
                    n,
                    n_neg as i32,
                    n,
                    1.0,
                    &self.v_mat,
                    n,
                    q_neg,
                    n,
                    0.0,
                    &mut self.tmp1[..d * n_neg],
                    n,
                );
                blas::dgemm(
                    b'T',
                    b'N',
                    n_neg as i32,
                    n_neg as i32,
                    n,
                    1.0,
                    q_neg,
                    n,
                    &self.tmp1[..d * n_neg],
                    n,
                    0.0,
                    &mut self.tmp2[..n_neg * n_neg],
                    n_neg as i32,
                );
                let h_pn_off = n_neg * n_neg;
                blas::dgemm(
                    b'T',
                    b'N',
                    n_pos as i32,
                    n_neg as i32,
                    n,
                    1.0,
                    q_pos,
                    n,
                    &self.tmp1[..d * n_neg],
                    n,
                    0.0,
                    &mut self.tmp2[h_pn_off..h_pn_off + n_pos * n_neg],
                    n_pos as i32,
                );
                for ib in 0..n_neg {
                    let col_off = h_pn_off + ib * n_pos;
                    for ia in 0..n_pos {
                        self.tmp2[col_off + ia] *= 1.0 - self.omega_ab[ia * n_neg + ib];
                    }
                }
                blas::dgemm(
                    b'N',
                    b'N',
                    n,
                    n_neg as i32,
                    n_neg as i32,
                    0.5,
                    q_neg,
                    n,
                    &self.tmp2[..n_neg * n_neg],
                    n_neg as i32,
                    0.0,
                    &mut self.tmp1[..d * n_neg],
                    n,
                );
                blas::dgemm(
                    b'N',
                    b'N',
                    n,
                    n_neg as i32,
                    n_pos as i32,
                    1.0,
                    q_pos,
                    n,
                    &self.tmp2[h_pn_off..h_pn_off + n_pos * n_neg],
                    n_pos as i32,
                    1.0,
                    &mut self.tmp1[..d * n_neg],
                    n,
                );
                blas::dsyr2k(
                    b'U',
                    b'N',
                    n,
                    n_neg as i32,
                    -1.0,
                    &self.tmp1[..d * n_neg],
                    n,
                    q_neg,
                    n,
                    1.0,
                    &mut self.v_mat,
                    n,
                );
            }
        }

        let mut idx2 = 0usize;
        for j in 0..d {
            let col = j * d;
            for i in 0..j {
                out_svec[idx2] = self.v_mat[col + i] * SQRT2;
                idx2 += 1;
            }
            out_svec[idx2] = self.v_mat[col + j];
            idx2 += 1;
        }
    }
}

/// Matrix-free ALM + Semismooth Newton-CG (SSNAL) solver for sparse-constraint SDPs.
pub struct SsnalSolver {
    settings: SsnalSettings,
}

impl SsnalSolver {
    /// Creates a new [`SsnalSolver`] with the given settings.
    pub fn new(settings: SsnalSettings) -> Self {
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
        assert_eq!(a.m, m);
        assert_eq!(a.n, n);

        // Parse cone layout
        let mut cone_ranges: Vec<(SupportedConeT<f64>, usize, usize)> =
            Vec::with_capacity(cones.len());
        let mut ssn_blocks: Vec<SsnPsdBlock> = Vec::new();
        let mut kkt_blocks: Vec<super::PsdBlockWork> = Vec::new();
        let mut offset = 0usize;
        for cone in cones {
            let len = match cone {
                SupportedConeT::ZeroConeT(d) => *d,
                SupportedConeT::NonnegativeConeT(d) => *d,
                SupportedConeT::PSDTriangleConeT(d) => {
                    let d = *d;
                    ssn_blocks.push(SsnPsdBlock::new(offset, d));
                    kkt_blocks.push(super::PsdBlockWork::new(offset, d));
                    d * (d + 1) / 2
                }
                other => panic!(
                    "SsnalSolver only supports Zero, Nonnegative, and PSDTriangle cones; got {other:?}"
                ),
            };
            cone_ranges.push((cone.clone(), offset, offset + len));
            offset += len;
        }
        assert_eq!(offset, m);

        // Cone-preserving Ruiz equilibration: A_hat = D_r * A * D_c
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
        let a_orig_csr = CsrMatrix::from_csc(a);
        let q_hat: Vec<f64> = q.iter().zip(d_col.iter()).map(|(qi, di)| qi * di).collect();
        let b_hat: Vec<f64> = b.iter().zip(d_row.iter()).map(|(bi, di)| bi * di).collect();

        let norm_b = l2_norm(b);
        let norm_q = l2_norm(q);
        let norm_q_hat = l2_norm(&q_hat);

        // Per-row active weight buffer for refreshing the diagonal CG preconditioner
        let mut row_weights = vec![1.0f64; m];
        let mut diag_h = vec![1.0f64; n];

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

        let mut ax = vec![0.0f64; m];
        let mut w_buf = vec![0.0f64; m];
        let mut z_buf = vec![0.0f64; m];
        let mut grad = vec![0.0f64; n];
        let mut x_orig = vec![0.0f64; n];
        let mut y_orig = vec![0.0f64; m];
        let mut s_orig = vec![0.0f64; m];
        let mut tmp_rd = vec![0.0f64; n];

        // CG scratch buffers
        let mut cg_d = vec![0.0f64; n];
        let mut cg_r = vec![0.0f64; n];
        let mut cg_z = vec![0.0f64; n];
        let mut cg_p = vec![0.0f64; n];
        let mut cg_ap = vec![0.0f64; n];
        let mut cg_ad = vec![0.0f64; m];
        let mut cg_jad = vec![0.0f64; m];
        let mut x_trial = vec![0.0f64; n];

        let mut sigma = self.settings.sigma_init;
        let mut status = PdhgStatus::MaxIterations;
        let mut total_newton_iters = 0usize;
        let mut min_dual_psd_eig = 0.0f64;

        for outer in 1..=self.settings.max_outer_iter {
            let y_norm_sq: f64 = y.iter().map(|v| v * v).sum();
            let sub_tol = (self.settings.tol * 0.2).max(5e-3 / (outer as f64).powi(2));

            a_csr.mul_vec(&x, &mut ax);
            let mut phi = eval_phi_and_grad(
                &x,
                &ax,
                &y,
                y_norm_sq,
                sigma,
                &q_hat,
                &a_scaled,
                &b_hat,
                &cone_ranges,
                &mut ssn_blocks,
                &mut w_buf,
                &mut z_buf,
                &mut grad,
            )
            .0;

            for _nt in 0..self.settings.max_newton_iter {
                let gnorm = l2_norm(&grad);
                if gnorm / (1.0 + norm_q_hat) <= sub_tol {
                    break;
                }
                total_newton_iters += 1;

                // Refresh active-weighted diagonal preconditioner: diag(sigma * A_hat^T W_act A_hat)
                let mut psd_idx = 0usize;
                for &(ref cone, start, end) in &cone_ranges {
                    match *cone {
                        SupportedConeT::ZeroConeT(_) => {
                            row_weights[start..end].fill(1.0);
                        }
                        SupportedConeT::NonnegativeConeT(_) => {
                            for i in start..end {
                                row_weights[i] = if w_buf[i] > 0.0 { 1.0 } else { 0.0 };
                            }
                        }
                        SupportedConeT::PSDTriangleConeT(_) => {
                            let frac = ssn_blocks[psd_idx].active_fraction().max(0.05);
                            row_weights[start..end].fill(frac);
                            psd_idx += 1;
                        }
                        _ => {}
                    }
                }
                for col in 0..n {
                    let mut sum_sq = 0.0f64;
                    for idx in a_scaled.colptr[col]..a_scaled.colptr[col + 1] {
                        let v = a_scaled.nzval[idx];
                        sum_sq += v * v * row_weights[a_scaled.rowval[idx]];
                    }
                    diag_h[col] = sum_sq.max(1e-8);
                }

                let reg = (1e-4 * gnorm).clamp(1e-10, 1e-2);
                let cg_tol = (0.1 * gnorm).min(0.1 * gnorm.powf(1.2)).max(1e-12 * gnorm);

                cg_d.fill(0.0);
                for j in 0..n {
                    cg_r[j] = -grad[j];
                    let inv_m = 1.0 / (sigma * diag_h[j] + reg);
                    cg_z[j] = cg_r[j] * inv_m;
                    cg_p[j] = cg_z[j];
                }
                let mut rz_old: f64 = cg_r.iter().zip(cg_z.iter()).map(|(a, b)| a * b).sum();

                for _cg in 0..self.settings.max_cg_iter {
                    a_csr.mul_vec(&cg_p, &mut cg_ad);
                    apply_cone_jacobians(
                        &w_buf,
                        &cg_ad,
                        &mut cg_jad,
                        &cone_ranges,
                        &mut ssn_blocks,
                    );
                    csc_mul_t_vec(&a_scaled, &cg_jad, &mut cg_ap);
                    let mut p_ap = 0.0f64;
                    for j in 0..n {
                        let v = sigma * cg_ap[j] + reg * cg_p[j];
                        cg_ap[j] = v;
                        p_ap += cg_p[j] * v;
                    }
                    if p_ap <= 1e-30 {
                        break;
                    }
                    let alpha = rz_old / p_ap;
                    let mut r_sq = 0.0f64;
                    let mut rz_new = 0.0f64;
                    for j in 0..n {
                        cg_d[j] += alpha * cg_p[j];
                        cg_r[j] -= alpha * cg_ap[j];
                        r_sq += cg_r[j] * cg_r[j];
                        let inv_m = 1.0 / (sigma * diag_h[j] + reg);
                        cg_z[j] = cg_r[j] * inv_m;
                        rz_new += cg_r[j] * cg_z[j];
                    }
                    if r_sq.sqrt() <= cg_tol {
                        break;
                    }
                    let beta = rz_new / rz_old.max(1e-30);
                    for j in 0..n {
                        cg_p[j] = cg_z[j] + beta * cg_p[j];
                    }
                    rz_old = rz_new;
                }

                let gd: f64 = grad.iter().zip(cg_d.iter()).map(|(g, d)| g * d).sum();
                if gd >= 0.0 {
                    for j in 0..n {
                        cg_d[j] = -grad[j] / (sigma * diag_h[j] + reg);
                    }
                }
                let slope: f64 = grad.iter().zip(cg_d.iter()).map(|(g, d)| g * d).sum();
                let mut step = 1.0f64;
                let mut accepted = false;
                for _ls in 0..12 {
                    for j in 0..n {
                        x_trial[j] = x[j] + step * cg_d[j];
                    }
                    a_csr.mul_vec(&x_trial, &mut ax);
                    let (phi_new, eig_min) = eval_phi_and_grad(
                        &x_trial,
                        &ax,
                        &y,
                        y_norm_sq,
                        sigma,
                        &q_hat,
                        &a_scaled,
                        &b_hat,
                        &cone_ranges,
                        &mut ssn_blocks,
                        &mut w_buf,
                        &mut z_buf,
                        &mut grad,
                    );
                    if phi_new <= phi + 1e-4 * step * slope || step < 1e-6 {
                        x.copy_from_slice(&x_trial);
                        phi = phi_new;
                        min_dual_psd_eig = eig_min;
                        accepted = true;
                        break;
                    }
                    step *= 0.5;
                }
                if !accepted {
                    break;
                }
            }

            // Outer ALM dual update
            y.copy_from_slice(&z_buf);

            // Unscale and check exact original KKT residuals
            for j in 0..n {
                x_orig[j] = x[j] * d_col[j];
            }
            for i in 0..m {
                y_orig[i] = y[i] * d_row[i];
            }
            a_orig_csr.mul_vec(&x_orig, &mut s_orig);
            for i in 0..m {
                s_orig[i] = b[i] - s_orig[i];
            }
            let kkt = eval_kkt_from_unscaled(
                &x_orig,
                &y_orig,
                &s_orig,
                q,
                a,
                b,
                norm_b,
                norm_q,
                &cone_ranges,
                &mut kkt_blocks,
                &mut tmp_rd,
            );

            if self.settings.verbose {
                eprintln!(
                    "[SSNAL outer={outer:3} nt={total_newton_iters:4}] pobj={:.8e} dobj={:.8e} pres={:.2e} dres={:.2e} gap={:.2e} sigma={:.2e}",
                    kkt.pobj, kkt.dobj, kkt.pres, kkt.dres, kkt.gap, sigma
                );
            }

            if kkt.max_err() <= self.settings.tol {
                status = PdhgStatus::Solved;
                break;
            }

            if kkt.pres > 5.0 * kkt.dres.max(self.settings.tol * 0.1) {
                sigma = (sigma * 2.0).min(self.settings.sigma_max);
            } else if kkt.dres > 5.0 * kkt.pres.max(self.settings.tol * 0.1) {
                sigma = (sigma * 0.5).max(self.settings.sigma_min);
            }
        }

        // Final unscaled output
        for j in 0..n {
            x_orig[j] = x[j] * d_col[j];
        }
        for i in 0..m {
            y_orig[i] = y[i] * d_row[i];
        }
        a_orig_csr.mul_vec(&x_orig, &mut s_orig);
        for i in 0..m {
            s_orig[i] = b[i] - s_orig[i];
        }
        let final_kkt = eval_kkt_from_unscaled(
            &x_orig,
            &y_orig,
            &s_orig,
            q,
            a,
            b,
            norm_b,
            norm_q,
            &cone_ranges,
            &mut kkt_blocks,
            &mut tmp_rd,
        );

        PdhgSolution {
            status,
            x: x_orig,
            y: y_orig,
            s: s_orig,
            primal_obj: final_kkt.pobj,
            dual_obj: final_kkt.dobj,
            primal_res: final_kkt.pres,
            dual_res: final_kkt.dres,
            rel_gap: final_kkt.gap,
            min_dual_psd_eig,
            iterations: total_newton_iters,
            solve_time_secs: t0.elapsed().as_secs_f64(),
        }
    }
}

/// Evaluates `Phi_sigma(x)` and `grad = q + A^T Pi_{K*}(y + sigma (A x - b))`,
/// caching spectral factors in `ssn_blocks` for subsequent Clarke Jacobian calls.
#[allow(clippy::too_many_arguments)]
fn eval_phi_and_grad(
    x: &[f64],
    ax: &[f64],
    y: &[f64],
    y_norm_sq: f64,
    sigma: f64,
    q: &[f64],
    a: &CscMatrix<f64>,
    b: &[f64],
    cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    ssn_blocks: &mut [SsnPsdBlock],
    w_buf: &mut [f64],
    z_buf: &mut [f64],
    grad: &mut [f64],
) -> (f64, f64) {
    for i in 0..b.len() {
        w_buf[i] = y[i] + sigma * (ax[i] - b[i]);
    }

    let mut z_norm_sq = 0.0f64;
    for &(ref cone, start, end) in cone_ranges {
        match *cone {
            SupportedConeT::ZeroConeT(_) => {
                for i in start..end {
                    let v = w_buf[i];
                    z_buf[i] = v;
                    z_norm_sq += v * v;
                }
            }
            SupportedConeT::NonnegativeConeT(_) => {
                for i in start..end {
                    let v = w_buf[i].max(0.0);
                    z_buf[i] = v;
                    z_norm_sq += v * v;
                }
            }
            SupportedConeT::PSDTriangleConeT(_) => {}
            _ => {}
        }
    }

    let w_ptr = w_buf.as_ptr() as usize;
    let z_ptr = z_buf.as_mut_ptr() as usize;
    let (psd_sq, min_eig) = ssn_blocks
        .par_iter_mut()
        .map(|blk| {
            let len = blk.dim * (blk.dim + 1) / 2;
            let ws =
                unsafe { std::slice::from_raw_parts((w_ptr as *const f64).add(blk.offset), len) };
            let zs =
                unsafe { std::slice::from_raw_parts_mut((z_ptr as *mut f64).add(blk.offset), len) };
            blk.factor_and_project(ws, zs)
        })
        .reduce(
            || (0.0f64, 0.0f64),
            |(s1, e1), (s2, e2)| (s1 + s2, e1.min(e2)),
        );
    z_norm_sq += psd_sq;

    csc_mul_t_vec(a, z_buf, grad);
    let mut qx = 0.0f64;
    for j in 0..q.len() {
        grad[j] += q[j];
        qx += q[j] * x[j];
    }

    let phi = qx + 0.5 * (z_norm_sq - y_norm_sq) / sigma;
    (phi, min_eig)
}

/// Applies `out = J_{Pi_{K*}}(w)[v]` across all cones in parallel.
fn apply_cone_jacobians(
    w_buf: &[f64],
    v_buf: &[f64],
    out_buf: &mut [f64],
    cone_ranges: &[(SupportedConeT<f64>, usize, usize)],
    ssn_blocks: &mut [SsnPsdBlock],
) {
    for &(ref cone, start, end) in cone_ranges {
        match *cone {
            SupportedConeT::ZeroConeT(_) => {
                out_buf[start..end].copy_from_slice(&v_buf[start..end]);
            }
            SupportedConeT::NonnegativeConeT(_) => {
                for i in start..end {
                    out_buf[i] = if w_buf[i] > 0.0 { v_buf[i] } else { 0.0 };
                }
            }
            SupportedConeT::PSDTriangleConeT(_) => {}
            _ => {}
        }
    }

    if ssn_blocks.is_empty() {
        return;
    }

    let v_ptr = v_buf.as_ptr() as usize;
    let out_ptr = out_buf.as_mut_ptr() as usize;
    ssn_blocks.par_iter_mut().for_each(|blk| {
        let len = blk.dim * (blk.dim + 1) / 2;
        let vs = unsafe { std::slice::from_raw_parts((v_ptr as *const f64).add(blk.offset), len) };
        let os =
            unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f64).add(blk.offset), len) };
        blk.apply_jacobian(vs, os);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{DefaultSettings, DefaultSolver, IPSolver};

    #[test]
    fn ssnal_matches_ipm_on_small_psd() {
        let q = vec![1.0, 1.0];
        let b = vec![0.0, SQRT2, 0.0];
        let a = CscMatrix::new(3, 2, vec![0, 1, 2], vec![0, 2], vec![-1.0, -1.0]);
        let cones = vec![SupportedConeT::PSDTriangleConeT(2)];

        let p_zero = CscMatrix::zeros((2, 2));
        let mut ipm =
            DefaultSolver::new(&p_zero, &q, &a, &b, &cones, DefaultSettings::default()).unwrap();
        ipm.solve();

        let ssnal = SsnalSolver::new(SsnalSettings {
            tol: 1e-8,
            ..Default::default()
        });
        let sol = ssnal.solve(&q, &a, &b, &cones, None);
        assert_eq!(sol.status, PdhgStatus::Solved);
        assert!(
            (sol.primal_obj - ipm.solution.obj_val).abs() < 1e-6,
            "ssnal={} ipm={}",
            sol.primal_obj,
            ipm.solution.obj_val
        );

        let cert = sol.certify_lower_bound(&q, &a, &b, &cones, &[10.0, 10.0], &[10.0]);
        assert!(cert <= 2.0 + 1e-10 && cert >= 2.0 - 1e-5, "cert={cert}");
    }
}
