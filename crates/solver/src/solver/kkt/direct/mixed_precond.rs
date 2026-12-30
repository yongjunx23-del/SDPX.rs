//! Certified mixed-precision `f64` preconditioner for high-precision KKT systems.
//!
//! For `T::precision_bits() >= 128` on dense or sparse/arrow quasidefinite KKT
//! systems (`n >= 128`), a diagonally equilibrated `f64` factorization costs
//! less than a full-precision factorization when refinement converges:
//! - **Dense block backend** (within rank budget, upper-triangle density `>= 25%`,
//!   `n_pos > 0`): tiled or LAPACK Cholesky and a Schur complement on the
//!   positive/negative sign partition (supporting both contiguous and interleaved
//!   `dsigns` via zero-overhead permutation).
//! - **Sparse QDLDL backend** (`128 <= n <= 65536`, sparse / arrow / multi-leaf
//!   systems): cached AMD symbolic ordering + `QDLDLFactorisation<f64>` with
//!   zero-allocation `update_prefix` + `refactor` and fused 2-RHS `solve_many`.
//!
//! Every solve is verified against the exact working-precision residual
//! `‖b - K x‖∞`: if certified to working-precision tolerance, the full-precision
//! factorization is skipped; otherwise the caller transparently promotes to
//! full-precision `DirectLDLSolver::refactor` with zero precision loss.

use crate::algebra::{CscMatrix, FloatT};
use crate::qdldl::{QDLDLFactorisation, QDLDLSettings};
use crate::solver::kkt::ldl::dense_block::{cholesky_tiles, solve_tiles, tile_size, UpperTiles};
use rayon::{prelude::*, ThreadPool};
use std::sync::Arc;

/// Minimum dense SPD (`n_neg == 0`) KKT dimension where `f64` LAPACK Cholesky
/// preconditioning beats full-precision factorization.
const MIN_DENSE_SPD_MIXED_DIM: usize = 64;
/// Minimum general KKT dimension where `f64` preconditioning beats
/// full-precision factorization after accounting for exact-residual IR steps.
const MIN_MIXED_DIM: usize = 128;

/// Bound H, Y, S and linear scratch by this rank's existing workspace
/// allowance. The other seven eighths remain available to the original
/// KKT, its full-precision fallback, and the rest of the solver.
fn dense_fits(
    pos: usize,
    neg: usize,
    tiled: bool,
    mpi: bool,
    scalar_bytes: usize,
    budget: usize,
) -> bool {
    // dlacn2 takes the dimension of the *whole* system as a LAPACK integer.
    if pos == 0 || pos.saturating_add(neg) > i32::MAX as usize {
        return false;
    }
    let (p, m) = (pos as u128, neg as u128);
    let (h, mpi_exchange) = if tiled {
        let t = tile_size(pos) as u128;
        let panels = p.div_ceil(t);
        let h_bytes = 8 * (p * (p + t) / 2 + p * panels)
            + (panels * (panels + 5) / 2) * size_of::<Vec<f64>>() as u128;
        // Under MPI, `cholesky_tiles` additionally allocates the panel
        // allgather buffer (peak at k = 0: `(p - t) * t <= p * t` f64s) plus
        // per-column `previous` headers.
        let exchange_bytes = if mpi {
            p * t * size_of::<f64>() as u128 + panels * size_of::<Vec<f64>>() as u128
        } else {
            0
        };
        (h_bytes, exchange_bytes)
    } else {
        (8 * p * p, 0)
    };
    let factor = h + mpi_exchange + (p * m + m * m) * size_of::<f64>() as u128;
    let scratch = (p + m) * (12 * size_of::<u64>() + 2 * scalar_bytes) as u128;
    factor + scratch <= budget as u128
}

fn clear_dense(a: &mut Vec<f64>, len: usize) -> bool {
    if a.try_reserve_exact(len.saturating_sub(a.len())).is_err() {
        return false;
    }
    a.truncate(len);
    a.fill(0.0);
    a.resize(len, 0.0);
    true
}

/// Cap sparse `f64` QDLDL preconditioner dimension.
const MAX_SPARSE_DIM: usize = 65536;
/// Reject `f64` Cholesky factors whose equilibrated pivot ratio implies
/// `κ(K_eq) ≳ 10¹²`, where `f64` preconditioning would stall.
const MIN_PIVOT_RATIO: f64 = 1e-6;
/// Equivalent threshold for `D` pivots in `L D Lᵀ` (`D_i ~ U_ii²`).
const MIN_LDL_PIVOT_RATIO: f64 = MIN_PIVOT_RATIO * MIN_PIVOT_RATIO;
/// Reject equilibrated off-diagonal entries exceeding `1e12` before factoring.
const MAX_EQ_OFFDIAG: f64 = 1e12;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    None,
    DenseBlock,
    SparseQdldl,
}

#[inline(always)]
fn pow2_f64(shift: i64) -> f64 {
    if shift < -1022 {
        0.0
    } else if shift > 1023 {
        f64::INFINITY
    } else {
        f64::from_bits(((1023 + shift) as u64) << 52)
    }
}

/// Non-generic `f64` preconditioner core compiled once across all MPFR widths.
pub(super) struct MixedF64Precond {
    backend: Backend,
    dim: usize,
    n_pos: usize,
    n_neg: usize,
    /// Equilibration factors `|K_ii|^{-1/2} ≈ diag_m[i] * 2^{diag_e[i]}` in
    /// split `(f64 mantissa, i64 power-of-2 exponent)` form so equilibration
    /// and unscaling use zero MPFR multiplications and output 1-limb updates.
    diag_m: Vec<f64>,
    diag_e: Vec<i64>,
    /// Equilibrated diagonal magnitude `|K_ii| * d_i^2` (1.0 under standard
    /// diagonal scaling; `< 1.0` down to `0.0` for saddle-point / `ZeroCone`
    /// negative rows scaled by their off-diagonal coupling norm).
    diag_scaled: Vec<f64>,
    /// Sign-partition permutation for `Backend::DenseBlock`.
    is_identity_perm: bool,
    pos_idx: Vec<usize>,
    neg_idx: Vec<usize>,
    slot: Vec<usize>,
    /// Upper Cholesky factor `U_H` of equilibrated `H` (`n_pos × n_pos`, col-major).
    h: Vec<f64>,
    /// Compact upper tiles replace h for a large leading positive block.
    tiled: Option<(Arc<ThreadPool>, UpperTiles)>,
    /// Optional MPI world for distributed tiled Cholesky and triangular solves.
    world: Option<crate::mpi::World>,
    /// `Y = U_H^{-T} B_eq` (`n_pos × n_neg`, col-major).
    y: Vec<f64>,
    /// Upper Cholesky factor `U_S` of `C_eq + Yᵀ Y` (`n_neg × n_neg`, col-major).
    s: Vec<f64>,
    /// Sparse `f64` QDLDL preconditioner & cached symbolic pattern.
    qdldl: Option<QDLDLFactorisation<f64>>,
    qdldl_vals: Vec<f64>,
    cached_colptr: Vec<usize>,
    cached_rowval: Vec<usize>,
    cached_dsigns: Vec<i8>,
    /// Reusable `f64` buffers for `solve_many`.
    rhs_u: Vec<f64>,
    rhs_v: Vec<f64>,
    b_exps: Vec<i64>,
    b_zero: Vec<bool>,
}

// ---------------------------------------------------------------------------
// Non-generic f64 factorization, conditioning screen, and triangular solves.
// ---------------------------------------------------------------------------
impl MixedF64Precond {
    pub(super) fn new() -> Self {
        Self {
            backend: Backend::None,
            dim: 0,
            n_pos: 0,
            n_neg: 0,
            diag_m: Vec::new(),
            diag_e: Vec::new(),
            diag_scaled: Vec::new(),
            is_identity_perm: true,
            pos_idx: Vec::new(),
            neg_idx: Vec::new(),
            slot: Vec::new(),
            h: Vec::new(),
            tiled: None,
            world: None,
            y: Vec::new(),
            s: Vec::new(),
            qdldl: None,
            qdldl_vals: Vec::new(),
            cached_colptr: Vec::new(),
            cached_rowval: Vec::new(),
            cached_dsigns: Vec::new(),
            rhs_u: Vec::new(),
            rhs_v: Vec::new(),
            b_exps: Vec::new(),
            b_zero: Vec::new(),
        }
    }

    #[inline(always)]
    fn equilibrate_parts(
        diag_m: &[f64],
        diag_e: &[i64],
        vm: f64,
        ve: i64,
        i: usize,
        j: usize,
        sums: &mut [f64],
    ) -> Option<f64> {
        if vm == 0.0 {
            return Some(0.0);
        }
        let shift = ve + diag_e[i] + diag_e[j];
        if shift > 42 {
            return None;
        }
        let f = vm * diag_m[i] * diag_m[j] * pow2_f64(shift);
        if !f.is_finite() || f.abs() > MAX_EQ_OFFDIAG {
            return None;
        }
        sums[i] += f.abs();
        sums[j] += f.abs();
        Some(f)
    }

    fn prepare_dense_layout(&mut self, dsigns: &[i8]) -> bool {
        let (dim, n_pos, n_neg) = (self.dim, self.n_pos, self.n_neg);
        if (self.tiled.is_none() && !clear_dense(&mut self.h, n_pos * n_pos))
            || !clear_dense(&mut self.y, n_pos * n_neg)
            || !clear_dense(&mut self.s, n_neg * n_neg)
        {
            (self.h, self.y, self.s) = (Vec::new(), Vec::new(), Vec::new());
            return false;
        }
        // Stable within each sign, so both diagonal blocks remain upper
        // triangular regardless of where the negative columns occur.
        self.is_identity_perm = dsigns[..n_pos].iter().all(|&s| s == 1);
        self.pos_idx.clear();
        self.neg_idx.clear();
        self.slot.resize(dim, 0);
        for (idx, &s) in dsigns.iter().enumerate() {
            let ids = if s == 1 {
                &mut self.pos_idx
            } else {
                &mut self.neg_idx
            };
            self.slot[idx] = ids.len();
            ids.push(idx);
        }
        true
    }

    fn finish_tiled_h(&mut self) -> bool {
        let (pool, tiles) = self.tiled.as_mut().unwrap();
        let n = self.n_pos;
        let tile = tile_size(n);
        if !cholesky_tiles(n, tile, pool, tiles, None, self.world) {
            return false;
        }
        Self::pivots_well_conditioned((0..n).map(|i| {
            let j = i / tile;
            let w = (n - j * tile).min(tile);
            tiles[j][j][(i % tile) * (w + 1)]
        }))
    }

    fn finish_dense_factor(&mut self) -> bool {
        let (n_pos, n_neg) = (self.n_pos, self.n_neg);
        let mut info = 0i32;
        if self.tiled.is_none() {
            unsafe {
                lapack::dpotrf(b'U', n_pos as i32, &mut self.h, n_pos as i32, &mut info);
            }
            if info != 0
                || !Self::pivots_well_conditioned(self.h.iter().step_by(n_pos + 1).copied())
            {
                return false;
            }
        }
        if n_neg == 0 {
            return true;
        }
        // Y = U_H^{-T} B_eq, S = C_eq + Yᵀ Y, S = U_Sᵀ U_S
        self.solve_h::<true>(n_neg, true);
        unsafe {
            blas::dsyrk(
                b'U',
                b'T',
                n_neg as i32,
                n_pos as i32,
                1.0,
                &self.y,
                n_pos as i32,
                1.0,
                &mut self.s,
                n_neg as i32,
            );
            lapack::dpotrf(b'U', n_neg as i32, &mut self.s, n_neg as i32, &mut info);
        }
        if info != 0 || !Self::pivots_well_conditioned(self.s.iter().step_by(n_neg + 1).copied()) {
            return false;
        }
        self.y.iter().all(|v| v.is_finite())
    }

    fn finish_sparse_factor(
        &mut self,
        colptr: &[usize],
        rowval: &[usize],
        dsigns: &[i8],
    ) -> bool {
        let dim = self.dim;
        let same_pattern = self.qdldl.is_some()
            && self.cached_colptr == colptr
            && self.cached_rowval == rowval
            && self.cached_dsigns == dsigns;

        if same_pattern {
            let qdldl = self.qdldl.as_mut().unwrap();
            qdldl.update_prefix(&self.qdldl_vals);
            if qdldl.refactor().is_err() {
                return false;
            }
        } else {
            let a_f64 = CscMatrix::new(
                dim,
                dim,
                colptr.to_vec(),
                rowval.to_vec(),
                self.qdldl_vals.clone(),
            );
            let settings = QDLDLSettings::<f64> {
                amd_dense_scale: 1.0,
                perm: None,
                logical: false,
                Dsigns: Some(dsigns.to_vec()),
                regularize_enable: true,
                regularize_eps: 1e-12,
                regularize_delta: 1e-12,
            };
            let Ok(qdldl) = QDLDLFactorisation::new(&a_f64, Some(settings)) else {
                self.qdldl = None;
                return false;
            };
            self.cached_colptr.clear();
            self.cached_colptr.extend_from_slice(colptr);
            self.cached_rowval.clear();
            self.cached_rowval.extend_from_slice(rowval);
            self.cached_dsigns.clear();
            self.cached_dsigns.extend_from_slice(dsigns);
            self.qdldl = Some(qdldl);
        }

        let qdldl = self.qdldl.as_ref().unwrap();
        if qdldl.regularize_count() > 0 {
            return false;
        }
        Self::ldl_pivots_well_conditioned(&qdldl.D)
    }

    /// Estimate κ₁(D K D) with the already computed factor.
    fn well_conditioned(&mut self, norm: f64, x: &mut [f64]) -> bool {
        let n = self.dim;
        crate::algebra::scratch::with_scratch(|(v, sign): &mut (Vec<f64>, Vec<i32>)| {
            v.resize(n, 0.0);
            sign.resize(n, 0);
            let (mut est, mut kase, mut state) = ([0.0], 0, [0; 3]);
            loop {
                unsafe {
                    lapack::dlacn2(n as i32, v, x, sign, &mut est, &mut kase, &mut state);
                }
                if kase == 0 {
                    return est[0].is_finite() && est[0] > 0.0 && norm * est[0] < 1e13;
                }
                match self.backend {
                    Backend::SparseQdldl => self.qdldl.as_mut().unwrap().solve(x),
                    Backend::DenseBlock => {
                        self.rhs_u.clear();
                        self.rhs_u.extend_from_slice(&x[..self.n_pos]);
                        self.rhs_v.clear();
                        self.rhs_v.extend_from_slice(&x[self.n_pos..]);
                        if !self.apply_dense(1) {
                            return false;
                        }
                        x[..self.n_pos].copy_from_slice(&self.rhs_u);
                        x[self.n_pos..].copy_from_slice(&self.rhs_v);
                    }
                    Backend::None => unreachable!(),
                }
                if x.iter().any(|t| !t.is_finite()) {
                    return false;
                }
            }
        })
    }

    fn solve_h<const TRANS: bool>(&mut self, cols: usize, border: bool) {
        let n = self.n_pos;
        let rhs = if border { &mut self.y } else { &mut self.rhs_u };
        if let Some((pool, tiles)) = &self.tiled {
            // `cholesky_tiles` already replicated `U` onto every rank, so run
            // the O(n^2) triangular solve locally (zero MPI collectives inside
            // `dlacn2` or `solve_many` early-return paths).
            solve_tiles::<TRANS>(tiles, n, rhs, pool, None);
        } else {
            unsafe {
                blas::dtrsm(
                    b'L',
                    b'U',
                    if TRANS { b'T' } else { b'N' },
                    b'N',
                    n as i32,
                    cols as i32,
                    1.,
                    &self.h,
                    n as i32,
                    rhs,
                    n as i32,
                );
            }
        }
    }

    fn apply_dense(&mut self, cols: usize) -> bool {
        let (n_pos, n_neg) = (self.n_pos, self.n_neg);
        let mut info = 0i32;
        self.solve_h::<true>(cols, false);
        if n_neg != 0 {
            unsafe {
                blas::dgemm(
                    b'T',
                    b'N',
                    n_neg as i32,
                    cols as i32,
                    n_pos as i32,
                    1.0,
                    &self.y,
                    n_pos as i32,
                    &self.rhs_u,
                    n_pos as i32,
                    -1.0,
                    &mut self.rhs_v,
                    n_neg as i32,
                );
                lapack::dpotrs(
                    b'U',
                    n_neg as i32,
                    cols as i32,
                    &self.s,
                    n_neg as i32,
                    &mut self.rhs_v,
                    n_neg as i32,
                    &mut info,
                );
                if info != 0 {
                    return false;
                }
                blas::dgemm(
                    b'N',
                    b'N',
                    n_pos as i32,
                    cols as i32,
                    n_neg as i32,
                    -1.0,
                    &self.y,
                    n_pos as i32,
                    &self.rhs_v,
                    n_neg as i32,
                    1.0,
                    &mut self.rhs_u,
                    n_pos as i32,
                );
            }
        }
        self.solve_h::<false>(cols, false);
        true
    }

    fn pivots_well_conditioned(diag: impl Iterator<Item = f64>) -> bool {
        let mut min_d = f64::INFINITY;
        let mut max_d = 0.0f64;
        for d in diag {
            if !d.is_finite() || d <= 0.0 {
                return false;
            }
            min_d = min_d.min(d);
            max_d = max_d.max(d);
        }
        min_d >= max_d * MIN_PIVOT_RATIO
    }

    fn ldl_pivots_well_conditioned(d_vec: &[f64]) -> bool {
        let mut min_d = f64::INFINITY;
        let mut max_d = 0.0f64;
        for &d in d_vec {
            let ad = d.abs();
            if !ad.is_finite() || ad == 0.0 {
                return false;
            }
            min_d = min_d.min(ad);
            max_d = max_d.max(ad);
        }
        min_d >= max_d * MIN_LDL_PIVOT_RATIO
    }

    // -----------------------------------------------------------------------
    // Thin generic T <-> f64 boundary methods.
    // -----------------------------------------------------------------------

    #[inline(always)]
    fn equilibrate_entry<T: FloatT>(
        diag_m: &[f64],
        diag_e: &[i64],
        val: T,
        i: usize,
        j: usize,
        sums: &mut [f64],
    ) -> Option<f64> {
        let (vm, ve) = val.frexp_f64()?;
        Self::equilibrate_parts(diag_m, diag_e, vm, ve, i, j, sums)
    }

    /// Extract diagonal and compute equilibration factors `d_i = diag_m[i] * 2^{diag_e[i]}`.
    ///
    /// Positive-sign rows (`dsigns[i] == 1`) use standard diagonal scaling `|K_ii|^{-1/2}`.
    /// Negative-sign rows (`dsigns[j] == -1`) normally use `|K_jj|^{-1/2}`, except when
    /// `K_jj` is a tiny static regularizer (e.g. `ZeroCone` equality rows with `-δ ≈ -1e-150`)
    /// relative to its positive-block off-diagonal coupling `d_i K_ij`: in that saddle-point
    /// regime, scaling by the off-diagonal coupling norm `2^{-max_off_exp}` keeps the
    /// equilibrated off-diagonal entries `O(1)` and sets `diag_scaled[j] = |K_jj| * d_j^2`
    /// instead of blowing up `B_eq` to `1e+75`.
    fn extract_equilibration<T: FloatT>(&mut self, kkt: &CscMatrix<T>, dsigns: &[i8]) -> bool {
        let dim = kkt.n;
        self.diag_m.resize(dim, 0.0);
        self.diag_e.resize(dim, 0);
        self.diag_scaled.resize(dim, 1.0);
        let mut neg_dm = vec![0.0f64; dim];
        let mut neg_de = vec![0i64; dim];
        let mut neg_zero = vec![false; dim];
        let mut has_neg = false;
        for j in 0..dim {
            let start = kkt.colptr[j];
            let end = kkt.colptr[j + 1];
            if start >= end {
                return false;
            }
            let diag = if kkt.rowval[end - 1] == j {
                kkt.nzval[end - 1]
            } else {
                let Some(p) = (start..end).find(|&p| kkt.rowval[p] == j) else {
                    return false;
                };
                kkt.nzval[p]
            };
            let Some((dm, de)) = diag.frexp_f64() else {
                return false;
            };
            let expected_pos = dsigns[j] == 1;
            if expected_pos {
                if dm <= 0.0 {
                    return false;
                }
            } else {
                if dm > 0.0 {
                    return false;
                }
                if dm == 0.0 {
                    // Exact zero equality diagonal (unregularized MPFR saddle-point row):
                    // equilibrate by off-diagonal block norm in the pass below.
                    self.diag_m[j] = 1.0;
                    self.diag_e[j] = 0;
                    self.diag_scaled[j] = 0.0;
                    has_neg = true;
                    neg_zero[j] = true;
                    continue;
                }
            }
            let am = dm.abs();
            let (m, e) = if de & 1 == 0 {
                (1.0 / am.sqrt(), -(de / 2))
            } else {
                (1.0 / (2.0 * am).sqrt(), -((de - 1) / 2))
            };
            if !m.is_finite() || m == 0.0 {
                return false;
            }
            self.diag_m[j] = m;
            self.diag_e[j] = e;
            self.diag_scaled[j] = 1.0;
            if !expected_pos {
                has_neg = true;
                neg_dm[j] = am;
                neg_de[j] = de;
            }
        }
        if !has_neg {
            return true;
        }
        // Scan positive-negative off-diagonal couplings to detect saddle-point
        // rows whose diagonal is zero or much smaller than their coupling block.
        let mut max_off_exp = vec![i64::MIN; dim];
        for j in 0..dim {
            let sj = dsigns[j];
            for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                let i = kkt.rowval[p];
                if i == j {
                    continue;
                }
                let si = dsigns[i];
                if si == sj {
                    continue;
                }
                let Some((vm, ve)) = kkt.nzval[p].frexp_f64() else {
                    return false;
                };
                if vm == 0.0 {
                    continue;
                }
                let (pos_row, neg_row) = if si == 1 { (i, j) } else { (j, i) };
                let off_e = ve + self.diag_e[pos_row];
                if off_e > max_off_exp[neg_row] {
                    max_off_exp[neg_row] = off_e;
                }
            }
        }
        for j in 0..dim {
            if dsigns[j] != -1 {
                continue;
            }
            let off_e = max_off_exp[j];
            if neg_zero[j] {
                if off_e == i64::MIN {
                    // Zero diagonal with no positive coupling is structurally singular.
                    return false;
                }
                self.diag_m[j] = 1.0;
                self.diag_e[j] = -off_e;
                self.diag_scaled[j] = 0.0;
                continue;
            }
            if off_e == i64::MIN {
                continue;
            }
            // If standard diagonal scaling would amplify off-diagonals beyond 2^20 (~1e6),
            // switch this negative row to off-diagonal block-norm equilibration.
            if off_e.saturating_add(self.diag_e[j]) > 20 {
                let new_e = -off_e;
                let diag_shift = neg_de[j].saturating_add(new_e.saturating_mul(2));
                let scaled = (neg_dm[j] * pow2_f64(diag_shift)).clamp(0.0, 1.0);
                self.diag_m[j] = 1.0;
                self.diag_e[j] = new_e;
                self.diag_scaled[j] = scaled;
            }
        }
        true
    }

    /// Try to build an equilibrated `f64` preconditioner from upper-triangular
    /// CSC matrix `kkt`.
    pub(super) fn try_factor<T: FloatT>(
        &mut self,
        kkt: &CscMatrix<T>,
        dsigns: &[i8],
        pool: Option<&Arc<ThreadPool>>,
        world: Option<crate::mpi::World>,
    ) -> bool {
        self.backend = Backend::None;
        self.world = world;
        let agree = |ok: bool| match world {
            Some(w) => w.all_true(ok),
            None => ok,
        };
        if T::precision_bits() < 128 {
            return false;
        }
        let dim = kkt.n;
        if dim < MIN_DENSE_SPD_MIXED_DIM || dsigns.len() != dim {
            return false;
        }
        let mut n_pos = 0usize;
        for &s in dsigns {
            if s == 1 {
                n_pos += 1;
            } else if s != -1 {
                return false;
            }
        }
        let n_neg = dim - n_pos;
        if n_neg > 0 && dim < MIN_MIXED_DIM {
            return false;
        }
        let triangle = dim as u128 * (dim as u128 + 1) / 2;
        let dense = (kkt.nzval.len() as u128) * 4 >= triangle && n_pos > 0;
        let local_tiled = pool.filter(|p| {
            dense
                && n_pos >= 1024
                && p.current_num_threads() > 1
                && dsigns[..n_pos].iter().all(|&s| s == 1)
        });
        // Agree collectively on tiled vs non-tiled factorization BEFORE
        // checking memory admissibility or entering `cholesky_tiles`.
        let use_tiled = agree(local_tiled.is_some());
        let tiled_pool = if use_tiled { local_tiled } else { None };
        let fits = if dense {
            let bytes = crate::solver::kkt::condensed::parallel_assembly_budget_bytes();
            let has_mpi = crate::mpi::World::get().is_some();
            dense_fits(n_pos, n_neg, use_tiled, has_mpi, size_of::<T>(), bytes)
        } else {
            (MIN_MIXED_DIM..=MAX_SPARSE_DIM).contains(&dim)
        };
        if !agree(fits) {
            return false;
        }
        if let Some(pool) = tiled_pool {
            self.h = Vec::new();
            let entry = self.tiled.get_or_insert_with(|| (pool.clone(), Vec::new()));
            Arc::clone_from(&mut entry.0, pool);
        } else {
            self.tiled = None;
        }
        if !agree(self.extract_equilibration(kkt, dsigns)) {
            return false;
        }
        self.dim = dim;
        self.n_pos = n_pos;
        self.n_neg = n_neg;

        let mut sums = self.diag_scaled.clone();
        if dense {
            if !agree(self.prepare_dense_layout(dsigns)) {
                return false;
            }
            if !agree(self.try_factor_dense_prepared(kkt, dsigns, &mut sums)) {
                return false;
            }
            self.backend = Backend::DenseBlock;
        } else {
            // QDLDL requires nonzero negative pivots; decline sparse f64 when
            // any unregularized zero-diagonal equality row is present.
            let sparse_ok = !self.diag_scaled.iter().any(|&d| d == 0.0)
                && self.try_factor_sparse(kkt, dsigns, &mut sums);
            if !agree(sparse_ok) {
                return false;
            }
            self.backend = Backend::SparseQdldl;
        }
        let norm = sums.iter().copied().fold(0.0, f64::max);
        if !agree(self.well_conditioned(norm, &mut sums)) {
            self.backend = Backend::None;
            return false;
        }
        true
    }

    fn fill_tiled_h<T: FloatT>(&mut self, k: &CscMatrix<T>, sums: &mut [f64]) -> bool {
        let (pool, tiles) = self.tiled.as_mut().unwrap();
        let n = self.n_pos;
        let tile = tile_size(n);
        let panels = n.div_ceil(tile);
        tiles.resize_with(panels, Vec::new);
        let mut partial = vec![Vec::new(); panels];
        let (dm, de) = (&self.diag_m, &self.diag_e);
        let ok = pool.install(|| {
            tiles
                .par_iter_mut()
                .zip(&mut partial)
                .enumerate()
                .all(|(j, (panel, rows))| {
                    let left = j * tile;
                    let w = (n - left).min(tile);
                    panel.resize_with(j + 1, Vec::new);
                    if !clear_dense(rows, left + w) {
                        return false;
                    }
                    for (i, block) in panel.iter_mut().enumerate() {
                        if !clear_dense(block, (n - i * tile).min(tile) * w) {
                            return false;
                        }
                    }
                    for col in left..left + w {
                        for t in k.colptr[col]..k.colptr[col + 1] {
                            let row = k.rowval[t];
                            if row > col {
                                return false;
                            }
                            let v = if row == col {
                                1.
                            } else if let Some(f) =
                                Self::equilibrate_entry(dm, de, k.nzval[t], row, col, rows)
                            {
                                f
                            } else {
                                return false;
                            };
                            let i = row / tile;
                            let height = if i == j { w } else { tile };
                            panel[i][(col - left) * height + row % tile] = v;
                        }
                    }
                    true
                })
        });
        if !self.world.map_or(ok, |w| w.all_true(ok)) {
            return false;
        }
        for row in partial {
            for (s, v) in sums.iter_mut().zip(row) {
                *s += v;
            }
        }
        self.finish_tiled_h()
    }

    fn try_factor_dense_prepared<T: FloatT>(
        &mut self,
        kkt: &CscMatrix<T>,
        dsigns: &[i8],
        sums: &mut [f64],
    ) -> bool {
        let (dim, n_pos, n_neg) = (self.dim, self.n_pos, self.n_neg);
        let start = if self.tiled.is_some() {
            if !self.fill_tiled_h(kkt, sums) {
                return false;
            }
            n_pos
        } else {
            0
        };
        for j in start..dim {
            let sj = dsigns[j];
            let rj = self.slot[j];
            for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                let i = kkt.rowval[p];
                if i > j {
                    return false;
                }
                let ri = self.slot[i];
                if i == j {
                    if sj == 1 {
                        self.h[ri + rj * n_pos] = 1.0;
                    } else {
                        self.s[ri + rj * n_neg] = self.diag_scaled[j];
                    }
                    continue;
                }
                let Some(f) =
                    Self::equilibrate_entry(&self.diag_m, &self.diag_e, kkt.nzval[p], i, j, sums)
                else {
                    return false;
                };
                match (dsigns[i], sj) {
                    (1, 1) => self.h[ri + rj * n_pos] = f,
                    (1, -1) => self.y[ri + rj * n_pos] = f,
                    (-1, 1) => self.y[rj + ri * n_pos] = f,
                    _ => self.s[ri + rj * n_neg] = -f,
                }
            }
        }
        self.finish_dense_factor()
    }

    fn try_factor_sparse<T: FloatT>(
        &mut self,
        kkt: &CscMatrix<T>,
        dsigns: &[i8],
        sums: &mut [f64],
    ) -> bool {
        let dim = self.dim;
        self.qdldl_vals.resize(kkt.nzval.len(), 0.0);
        for j in 0..dim {
            let dval_j = if dsigns[j] == 1 {
                1.0
            } else {
                -self.diag_scaled[j]
            };
            for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                let i = kkt.rowval[p];
                if i > j {
                    return false;
                }
                self.qdldl_vals[p] = if i == j {
                    dval_j
                } else {
                    let Some(f) = Self::equilibrate_entry(
                        &self.diag_m,
                        &self.diag_e,
                        kkt.nzval[p],
                        i,
                        j,
                        sums,
                    ) else {
                        return false;
                    };
                    f
                };
            }
        }
        self.finish_sparse_factor(&kkt.colptr, &kkt.rowval, dsigns)
    }

    #[inline(always)]
    fn scale_rhs_entry<T: FloatT>(
        bc: &[T],
        idx: usize,
        diag_m: &[f64],
        diag_e: &[i64],
        max_exp: i64,
    ) -> f64 {
        let (bm, be) = bc[idx].frexp_f64().unwrap();
        if bm == 0.0 {
            0.0
        } else {
            bm * diag_m[idx] * pow2_f64(be + diag_e[idx] - max_exp)
        }
    }

    #[inline(always)]
    fn unscale_sol_entry<T: FloatT>(
        u: f64,
        idx: usize,
        diag_m: &[f64],
        diag_e: &[i64],
        max_exp: i64,
    ) -> Option<T> {
        let v = u * diag_m[idx];
        if !v.is_finite() {
            return None;
        }
        let val = if v == 0.0 {
            T::zero()
        } else {
            T::from_f64(v)?.scale_pow2(max_exp + diag_e[idx])
        };
        val.is_finite().then_some(val)
    }

    fn find_col_max_exp<T: FloatT>(bc: &[T], diag_e: &[i64]) -> Option<i64> {
        let mut max_exp = i64::MIN;
        for (i, &val) in bc.iter().enumerate() {
            let (bm, be) = val.frexp_f64()?;
            if bm != 0.0 {
                let e = be + diag_e[i];
                if e > max_exp {
                    max_exp = e;
                }
            }
        }
        Some(max_exp)
    }

    /// Apply `M⁻¹` to `cols` column-major right-hand sides `b` (length `dim * cols`),
    /// writing the result into `x`.
    pub(super) fn solve_many<T: FloatT>(&mut self, x: &mut [T], b: &[T], cols: usize) -> bool {
        match self.backend {
            Backend::DenseBlock => self.solve_many_dense(x, b, cols),
            Backend::SparseQdldl => self.solve_many_sparse(x, b, cols),
            Backend::None => false,
        }
    }

    fn solve_many_dense<T: FloatT>(&mut self, x: &mut [T], b: &[T], cols: usize) -> bool {
        let (n_pos, n_neg, dim) = (self.n_pos, self.n_neg, self.dim);
        debug_assert_eq!(x.len(), dim * cols);
        debug_assert_eq!(b.len(), dim * cols);
        if cols == 0 || dim == 0 {
            return true;
        }
        self.rhs_u.resize(n_pos * cols, 0.0);
        self.rhs_v.resize(n_neg * cols, 0.0);
        self.b_exps.resize(cols, 0);
        self.b_zero.resize(cols, false);

        let mut all_zero = true;
        for c in 0..cols {
            let bc = &b[c * dim..(c + 1) * dim];
            let Some(max_exp) = Self::find_col_max_exp(bc, &self.diag_e) else {
                return false;
            };
            let u_col = &mut self.rhs_u[c * n_pos..(c + 1) * n_pos];
            if max_exp == i64::MIN {
                self.b_zero[c] = true;
                self.b_exps[c] = 0;
                u_col.fill(0.0);
                if n_neg > 0 {
                    self.rhs_v[c * n_neg..(c + 1) * n_neg].fill(0.0);
                }
                continue;
            }
            all_zero = false;
            self.b_zero[c] = false;
            self.b_exps[c] = max_exp;
            if self.is_identity_perm {
                for (i, dst) in u_col.iter_mut().enumerate() {
                    *dst = Self::scale_rhs_entry(bc, i, &self.diag_m, &self.diag_e, max_exp);
                }
                if n_neg > 0 {
                    let v_col = &mut self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for (i, dst) in v_col.iter_mut().enumerate() {
                        *dst = Self::scale_rhs_entry(
                            bc,
                            n_pos + i,
                            &self.diag_m,
                            &self.diag_e,
                            max_exp,
                        );
                    }
                }
            } else {
                for (k, &idx) in self.pos_idx.iter().enumerate() {
                    u_col[k] = Self::scale_rhs_entry(bc, idx, &self.diag_m, &self.diag_e, max_exp);
                }
                if n_neg > 0 {
                    let v_col = &mut self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for (k, &idx) in self.neg_idx.iter().enumerate() {
                        v_col[k] =
                            Self::scale_rhs_entry(bc, idx, &self.diag_m, &self.diag_e, max_exp);
                    }
                }
            }
        }

        if all_zero {
            x.fill(T::zero());
            return true;
        }
        if !self.apply_dense(cols) {
            return false;
        }
        for c in 0..cols {
            let xc = &mut x[c * dim..(c + 1) * dim];
            if self.b_zero[c] {
                xc.fill(T::zero());
                continue;
            }
            let max_exp = self.b_exps[c];
            let u_col = &self.rhs_u[c * n_pos..(c + 1) * n_pos];
            if self.is_identity_perm {
                for (i, &u) in u_col.iter().enumerate() {
                    let Some(val) =
                        Self::unscale_sol_entry(u, i, &self.diag_m, &self.diag_e, max_exp)
                    else {
                        return false;
                    };
                    xc[i] = val;
                }
                if n_neg > 0 {
                    let v_col = &self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for (i, &v) in v_col.iter().enumerate() {
                        let idx = n_pos + i;
                        let Some(val) =
                            Self::unscale_sol_entry(v, idx, &self.diag_m, &self.diag_e, max_exp)
                        else {
                            return false;
                        };
                        xc[idx] = val;
                    }
                }
            } else {
                for (k, &idx) in self.pos_idx.iter().enumerate() {
                    let Some(val) =
                        Self::unscale_sol_entry(u_col[k], idx, &self.diag_m, &self.diag_e, max_exp)
                    else {
                        return false;
                    };
                    xc[idx] = val;
                }
                if n_neg > 0 {
                    let v_col = &self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for (k, &idx) in self.neg_idx.iter().enumerate() {
                        let Some(val) = Self::unscale_sol_entry(
                            v_col[k],
                            idx,
                            &self.diag_m,
                            &self.diag_e,
                            max_exp,
                        ) else {
                            return false;
                        };
                        xc[idx] = val;
                    }
                }
            }
        }
        true
    }

    fn solve_many_sparse<T: FloatT>(&mut self, x: &mut [T], b: &[T], cols: usize) -> bool {
        let dim = self.dim;
        debug_assert_eq!(x.len(), dim * cols);
        debug_assert_eq!(b.len(), dim * cols);
        if cols == 0 || dim == 0 {
            return true;
        }
        self.rhs_v.resize(dim * cols, 0.0);
        self.rhs_u.resize(dim * cols, 0.0);
        self.b_exps.resize(cols, 0);
        self.b_zero.resize(cols, false);

        let mut all_zero = true;
        for c in 0..cols {
            let bc = &b[c * dim..(c + 1) * dim];
            let Some(max_exp) = Self::find_col_max_exp(bc, &self.diag_e) else {
                return false;
            };
            let rhs_col = &mut self.rhs_v[c * dim..(c + 1) * dim];
            if max_exp == i64::MIN {
                self.b_zero[c] = true;
                self.b_exps[c] = 0;
                rhs_col.fill(0.0);
                continue;
            }
            all_zero = false;
            self.b_zero[c] = false;
            self.b_exps[c] = max_exp;
            for (i, dst) in rhs_col.iter_mut().enumerate() {
                *dst = Self::scale_rhs_entry(bc, i, &self.diag_m, &self.diag_e, max_exp);
            }
        }

        if all_zero {
            x.fill(T::zero());
            return true;
        }

        let Some(qdldl) = self.qdldl.as_mut() else {
            return false;
        };
        qdldl.solve_many(&mut self.rhs_u, &self.rhs_v, cols);

        for c in 0..cols {
            let xc = &mut x[c * dim..(c + 1) * dim];
            if self.b_zero[c] {
                xc.fill(T::zero());
                continue;
            }
            let max_exp = self.b_exps[c];
            let u_col = &self.rhs_u[c * dim..(c + 1) * dim];
            for (i, &u) in u_col.iter().enumerate() {
                let Some(val) = Self::unscale_sol_entry(u, i, &self.diag_m, &self.diag_e, max_exp)
                else {
                    return false;
                };
                xc[i] = val;
            }
        }
        true
    }
}

/// Adaptive intermediate-precision (`Bits256`) dense block-Cholesky preconditioner
/// for `>= 512`-bit KKT systems whose condition number exceeds the `f64` ceiling
/// (`κ ≳ 10¹²`) yet stays well below the `Bits256` ceiling (`κ ≲ 10⁶⁰`).
///
/// Uses exact power-of-2 equilibration, pool-parallel Level-3 `Bits256`
/// Cholesky/TRSM/SYRK, and certifies every solve against the exact full-precision
/// residual.
pub(super) struct MixedMpPrecond<const N: usize> {
    dim: usize,
    n_pos: usize,
    n_neg: usize,
    diag_e: Vec<i64>,
    pos_idx: Vec<usize>,
    neg_idx: Vec<usize>,
    slot: Vec<usize>,
    /// Lower Cholesky factor `L_H` (`n_pos × n_pos`, col-major).
    l_h: Vec<sdpx_arithmetic::MpFloat<N>>,
    /// `Y = L_H^{-1} B_eq` (`n_pos × n_neg`, col-major).
    y: Vec<sdpx_arithmetic::MpFloat<N>>,
    /// Lower Cholesky factor `L_S` of `C_eq + Yᵀ Y` (`n_neg × n_neg`, col-major).
    l_s: Vec<sdpx_arithmetic::MpFloat<N>>,
}

pub(super) type MixedBits256Precond = MixedMpPrecond<4>;

impl<const N: usize> MixedMpPrecond<N>
where
    sdpx_arithmetic::MpFloat<N>: FloatT + crate::algebra::XpotrfScalar + crate::algebra::XsyrkScalar,
{
    pub(super) fn new() -> Self {
        Self {
            dim: 0,
            n_pos: 0,
            n_neg: 0,
            diag_e: Vec::new(),
            pos_idx: Vec::new(),
            neg_idx: Vec::new(),
            slot: Vec::new(),
            l_h: Vec::new(),
            y: Vec::new(),
            l_s: Vec::new(),
        }
    }

    #[inline]
    fn to_mp_shifted<T: FloatT>(val: T, shift: i64) -> Option<sdpx_arithmetic::MpFloat<N>> {
        use sdpx_arithmetic::{MpFloat, Scalar};
        let (neg, limbs, exp2) = val.into_dyadic()?;
        if limbs.is_empty() {
            return Some(num_traits::Zero::zero());
        }
        MpFloat::<N>::from_dyadic(neg, &limbs, exp2.checked_add(shift)?)
    }

    #[inline]
    fn from_mp_shifted<T: FloatT>(val: sdpx_arithmetic::MpFloat<N>, shift: i64) -> Option<T> {
        use sdpx_arithmetic::Scalar;
        let (neg, limbs, exp2) = val.into_dyadic()?;
        if limbs.is_empty() {
            return Some(T::zero());
        }
        T::from_dyadic(neg, &limbs, exp2.checked_add(shift)?)
    }

    fn pivots_ok(n: usize, l_mat: &[sdpx_arithmetic::MpFloat<N>]) -> bool {
        use sdpx_arithmetic::Scalar;
        let mut min_e = i64::MAX;
        let mut max_e = i64::MIN;
        for i in 0..n {
            let v = l_mat[i + i * n];
            let Some((m, e)) = v.frexp_f64() else {
                return false;
            };
            if !(m > 0.0 && m.is_finite()) {
                return false;
            }
            min_e = min_e.min(e);
            max_e = max_e.max(e);
        }
        // Require pivot ratio >= 2^{-(5/12)*prec_bits}, preserving ~1/6*prec_bits
        // of conditioning headroom for stationary/GMRES IR contraction.
        let max_spread = ((64 * N) as i64 * 5) / 12;
        min_e != i64::MAX && max_e.saturating_sub(min_e) <= max_spread
    }

    pub(super) fn try_factor<T: FloatT>(
        &mut self,
        kkt: &CscMatrix<T>,
        dsigns: &[i8],
        pool: Option<&Arc<ThreadPool>>,
        world: Option<crate::mpi::World>,
    ) -> bool {
        use crate::algebra::{XpotrfScalar, XsyrkScalar};
        use num_traits::{One, Zero};
        use sdpx_arithmetic::MpFloat;

        let agree = |ok: bool| match world {
            Some(w) => w.all_true(ok),
            None => ok,
        };
        if T::precision_bits() <= 64 * N {
            return false;
        }
        let dim = kkt.n;
        // Cap dense intermediate factor dimension so memory stays bounded (<= 512 MiB).
        if !(MIN_DENSE_SPD_MIXED_DIM..=4096).contains(&dim) || dsigns.len() != dim {
            return false;
        }
        let mut n_pos = 0usize;
        for &s in dsigns {
            if s == 1 {
                n_pos += 1;
            } else if s != -1 {
                return false;
            }
        }
        let n_neg = dim - n_pos;
        if n_pos == 0 || (n_neg > 0 && dim < MIN_MIXED_DIM) {
            return false;
        }
        let triangle = dim as u128 * (dim as u128 + 1) / 2;
        if (kkt.nzval.len() as u128) * 4 < triangle {
            return false;
        }
        // Account for L_H, Y, L_S, and peak recursive TRSM / Cholesky (l11 + packed Schur) scratch.
        let trsm_scratch = (n_pos - n_pos / 2) * n_neg;
        let max_n = n_pos.max(n_neg);
        let half = max_n / 2;
        let rem = max_n - half;
        let chol_scratch = half * half + rem * (rem + 1) / 2;
        let peak_scratch = trsm_scratch.max(chol_scratch);
        let factor_bytes = (n_pos * n_pos + n_pos * n_neg + n_neg * n_neg + peak_scratch) as u128
            * std::mem::size_of::<MpFloat<N>>() as u128;
        let budget = crate::solver::kkt::condensed::parallel_assembly_budget_bytes() as u128;
        if !agree(factor_bytes <= budget.min(512u128 << 20)) {
            return false;
        }

        // Exact power-of-2 equilibration (zero mantissa rounding).
        self.diag_e.resize(dim, 0);
        let mut neg_zero = vec![false; dim];
        let mut has_neg = false;
        let mut ok_eq = true;
        for j in 0..dim {
            let start = kkt.colptr[j];
            let end = kkt.colptr[j + 1];
            if start >= end {
                ok_eq = false;
                break;
            }
            let diag = if kkt.rowval[end - 1] == j {
                kkt.nzval[end - 1]
            } else if let Some(p) = (start..end).find(|&p| kkt.rowval[p] == j) {
                kkt.nzval[p]
            } else {
                ok_eq = false;
                break;
            };
            let Some((dm, de)) = diag.frexp_f64() else {
                ok_eq = false;
                break;
            };
            if dsigns[j] == 1 {
                if dm <= 0.0 {
                    ok_eq = false;
                    break;
                }
                self.diag_e[j] = -(de / 2);
            } else {
                if dm > 0.0 {
                    ok_eq = false;
                    break;
                }
                has_neg = true;
                if dm == 0.0 {
                    self.diag_e[j] = 0;
                    neg_zero[j] = true;
                } else {
                    self.diag_e[j] = -(de / 2);
                }
            }
        }
        if ok_eq && has_neg {
            let mut max_off_exp = vec![i64::MIN; dim];
            for j in 0..dim {
                let sj = dsigns[j];
                for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                    let i = kkt.rowval[p];
                    if i == j || dsigns[i] == sj {
                        continue;
                    }
                    let Some((vm, ve)) = kkt.nzval[p].frexp_f64() else {
                        ok_eq = false;
                        break;
                    };
                    if vm == 0.0 {
                        continue;
                    }
                    let (pos_row, neg_row) = if dsigns[i] == 1 { (i, j) } else { (j, i) };
                    let off_e = ve + self.diag_e[pos_row];
                    if off_e > max_off_exp[neg_row] {
                        max_off_exp[neg_row] = off_e;
                    }
                }
                if !ok_eq {
                    break;
                }
            }
            if ok_eq {
                for j in 0..dim {
                    if dsigns[j] != -1 {
                        continue;
                    }
                    let off_e = max_off_exp[j];
                    if neg_zero[j] {
                        if off_e == i64::MIN {
                            ok_eq = false;
                            break;
                        }
                        self.diag_e[j] = -off_e;
                    } else if off_e != i64::MIN && off_e.saturating_add(self.diag_e[j]) > 20 {
                        self.diag_e[j] = -off_e;
                    }
                }
            }
        }
        if !agree(ok_eq) {
            return false;
        }

        self.dim = dim;
        self.n_pos = n_pos;
        self.n_neg = n_neg;
        self.pos_idx.clear();
        self.neg_idx.clear();
        self.slot.resize(dim, 0);
        for (idx, &s) in dsigns.iter().enumerate() {
            let ids = if s == 1 {
                &mut self.pos_idx
            } else {
                &mut self.neg_idx
            };
            self.slot[idx] = ids.len();
            ids.push(idx);
        }

        self.l_h.clear();
        self.l_h.resize(n_pos * n_pos, MpFloat::<N>::zero());
        self.y.clear();
        self.y.resize(n_pos * n_neg, MpFloat::<N>::zero());
        self.l_s.clear();
        self.l_s.resize(n_neg * n_neg, MpFloat::<N>::zero());

        // Populate lower triangles of H (`l_h`) and C_eq (`l_s`), plus B_eq (`y`).
        let mut fill_ok = true;
        for j in 0..dim {
            let sj = dsigns[j];
            let rj = self.slot[j];
            let ej = self.diag_e[j];
            for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                let i = kkt.rowval[p];
                if i > j {
                    fill_ok = false;
                    break;
                }
                let ri = self.slot[i];
                let shift = self.diag_e[i].saturating_add(ej);
                let Some(v) = Self::to_mp_shifted(kkt.nzval[p], shift) else {
                    fill_ok = false;
                    break;
                };
                match (dsigns[i], sj) {
                    (1, 1) => {
                        self.l_h[rj + ri * n_pos] = v;
                    }
                    (1, -1) => {
                        self.y[ri + rj * n_pos] = v;
                    }
                    (-1, 1) => {
                        self.y[rj + ri * n_pos] = v;
                    }
                    _ => {
                        self.l_s[rj + ri * n_neg] = -v;
                    }
                }
            }
            if !fill_ok {
                break;
            }
        }
        if !agree(fill_ok) {
            return false;
        }

        let pool_ref = pool.map(|p| p.as_ref()).filter(|p| p.current_num_threads() > 1);
        let mut run_factor = || {
            let mut info = 0i32;
            MpFloat::<N>::xpotrf_pool_fast(
                b'L',
                n_pos as i32,
                &mut self.l_h,
                n_pos as i32,
                &mut info,
                pool_ref,
            );
            if info != 0 || !Self::pivots_ok(n_pos, &self.l_h) {
                return false;
            }
            if n_neg == 0 {
                return true;
            }
            MpFloat::<N>::xtrsm_lower_pool(n_pos, &self.l_h, &mut self.y, false, pool_ref);
            // Accumulate YᵀY directly into the lower triangle of `self.l_s` (which already
            // holds lower(C_eq)) with beta = 1, avoiding a duplicate n_neg × n_neg allocation.
            match pool_ref {
                Some(p) => MpFloat::<N>::xsyrk_pool(
                    b'L',
                    b'T',
                    n_neg as i32,
                    n_pos as i32,
                    MpFloat::<N>::one(),
                    &self.y,
                    n_pos as i32,
                    MpFloat::<N>::one(),
                    &mut self.l_s,
                    n_neg as i32,
                    p,
                    32,
                ),
                None => MpFloat::<N>::xsyrk(
                    b'L',
                    b'T',
                    n_neg as i32,
                    n_pos as i32,
                    MpFloat::<N>::one(),
                    &self.y,
                    n_pos as i32,
                    MpFloat::<N>::one(),
                    &mut self.l_s,
                    n_neg as i32,
                ),
            }
            MpFloat::<N>::xpotrf_pool_fast(
                b'L',
                n_neg as i32,
                &mut self.l_s,
                n_neg as i32,
                &mut info,
                pool_ref,
            );
            info == 0 && Self::pivots_ok(n_neg, &self.l_s)
        };
        // Enable inner_parallel + split_hint inside `pool.install(...)` so RNS-BLAS
        // prime-group GEMMs and Cholesky/TRSM base cases run across all pool workers
        // instead of falling back to Split::Serial when already on a Rayon worker.
        let factored = match pool_ref {
            Some(p) => p.install(|| {
                let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                crate::algebra::with_split_hint(p.current_num_threads(), run_factor)
            }),
            None => run_factor(),
        };
        agree(factored)
    }

    pub(super) fn solve_many<T: FloatT>(&mut self, x: &mut [T], b: &[T], cols: usize) -> bool {
        use crate::algebra::XpotrfScalar;
        use num_traits::Zero;
        use sdpx_arithmetic::{MpFloat, Scalar};

        let (dim, n_pos, n_neg) = (self.dim, self.n_pos, self.n_neg);
        if cols == 0 || x.len() < cols * dim || b.len() < cols * dim {
            return false;
        }
        let mut rhs_pos = vec![MpFloat::<N>::zero(); n_pos * cols];
        let mut rhs_neg = vec![MpFloat::<N>::zero(); n_neg * cols];
        for c in 0..cols {
            let bc = &b[c * dim..(c + 1) * dim];
            for (r, &idx) in self.pos_idx.iter().enumerate() {
                let Some(v) = Self::to_mp_shifted(bc[idx], self.diag_e[idx]) else {
                    return false;
                };
                rhs_pos[r + c * n_pos] = v;
            }
            for (r, &idx) in self.neg_idx.iter().enumerate() {
                let Some(v) = Self::to_mp_shifted(bc[idx], self.diag_e[idx]) else {
                    return false;
                };
                rhs_neg[r + c * n_neg] = v;
            }
        }
        MpFloat::<N>::xtrsm_lower(n_pos, &self.l_h, &mut rhs_pos, false);
        if n_neg > 0 {
            for c in 0..cols {
                let u_col = &rhs_pos[c * n_pos..(c + 1) * n_pos];
                let v_col = &mut rhs_neg[c * n_neg..(c + 1) * n_neg];
                for j in 0..n_neg {
                    let yj = &self.y[j * n_pos..(j + 1) * n_pos];
                    let dot = MpFloat::<N>::dot_slices(yj, u_col);
                    v_col[j] = dot - v_col[j];
                }
            }
            MpFloat::<N>::xtrsm_lower(n_neg, &self.l_s, &mut rhs_neg, false);
            MpFloat::<N>::xtrsm_lower(n_neg, &self.l_s, &mut rhs_neg, true);
            for c in 0..cols {
                let u_col = &mut rhs_pos[c * n_pos..(c + 1) * n_pos];
                let xn = &rhs_neg[c * n_neg..(c + 1) * n_neg];
                for j in 0..n_neg {
                    let xnj = xn[j];
                    if !xnj.is_zero() {
                        let yj = &self.y[j * n_pos..(j + 1) * n_pos];
                        for i in 0..n_pos {
                            u_col[i] -= yj[i] * xnj;
                        }
                    }
                }
            }
        }
        MpFloat::<N>::xtrsm_lower(n_pos, &self.l_h, &mut rhs_pos, true);
        for c in 0..cols {
            let xc = &mut x[c * dim..(c + 1) * dim];
            for (r, &idx) in self.pos_idx.iter().enumerate() {
                let Some(v) = Self::from_mp_shifted(rhs_pos[r + c * n_pos], self.diag_e[idx])
                else {
                    return false;
                };
                xc[idx] = v;
            }
            for (r, &idx) in self.neg_idx.iter().enumerate() {
                let Some(v) = Self::from_mp_shifted(rhs_neg[r + c * n_neg], self.diag_e[idx])
                else {
                    return false;
                };
                xc[idx] = v;
            }
        }
        true
    }
}

#[test]
fn exact_zero_equality_diagonal_and_bits256_precond_solve_bits512() {
    use crate::algebra::XpotrfScalar;
    use num_traits::{FromPrimitive, One, Zero};
    use sdpx_arithmetic::{Bits256, Bits512, Scalar};
    // n_pos = 140 > potrf_rec_base(128) and n_neg = 24 >= 16 so recursive
    // xpotrf_pool_fast, xtrsm_lower_pool, and in-place beta=1 xsyrk_pool are all exercised.
    let n_pos = 140usize;
    let n_neg = 24usize;
    let dim = n_pos + n_neg;
    let mut colptr = Vec::with_capacity(dim + 1);
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    colptr.push(0);
    for j in 0..n_pos {
        for i in 0..=j {
            rowval.push(i);
            let v = if i == j {
                Bits512::from_f64(8.0 + (j as f64) * 0.1).unwrap()
            } else {
                Bits512::from_f64(0.015 / (1.0 + ((j - i) as f64))).unwrap()
            };
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    for c in 0..n_neg {
        let j = n_pos + c;
        for i in 0..n_pos {
            rowval.push(i);
            let v = if i == c * 5 {
                Bits512::from_f64(2.5).unwrap()
            } else {
                Bits512::from_f64(0.008 * (((i + c) % 5) as f64 - 2.0)).unwrap()
            };
            nzval.push(v);
        }
        // Mix exact zero equality diagonals (most rows) with a nonzero negative diagonal
        // on c == 0 so both zero-diagonal acceptance and in-place beta=1 xsyrk_pool are exercised.
        rowval.push(j);
        nzval.push(if c == 0 {
            Bits512::from_f64(-0.25).unwrap()
        } else {
            Bits512::zero()
        });
        colptr.push(rowval.len());
    }
    let kkt = CscMatrix::new(dim, dim, colptr, rowval, nzval);
    let mut dsigns = vec![1i8; n_pos];
    dsigns.resize(dim, -1i8);
    let pool = std::sync::Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    );

    // 1. MixedF64Precond must accept exact zero equality diagonals.
    let mut pre_f64 = MixedF64Precond::new();
    assert!(
        pre_f64.try_factor(&kkt, &dsigns, Some(&pool), None),
        "exact zero equality diagonal should be accepted by MixedF64Precond"
    );

    // 2. MixedBits256Precond must factor (pooled recursive path) and solve Bits512 to ~256-bit accuracy.
    let mut pre_256 = MixedBits256Precond::new();
    assert!(
        pre_256.try_factor(&kkt, &dsigns, Some(&pool), None),
        "MixedBits256Precond should factor Bits512 saddle-point KKT"
    );
    let x_true: Vec<Bits512> = (0..dim)
        .map(|i| Bits512::from_f64(1.0 + 0.125 * ((i % 7) as f64)).unwrap())
        .collect();
    let mut rhs = vec![Bits512::zero(); dim];
    for j in 0..dim {
        for p in kkt.colptr[j]..kkt.colptr[j + 1] {
            let i = kkt.rowval[p];
            let v = kkt.nzval[p];
            rhs[i] += v * x_true[j];
            if i != j {
                rhs[j] += v * x_true[i];
            }
        }
    }
    let mut x_est = vec![Bits512::zero(); dim];
    assert!(pre_256.solve_many(&mut x_est, &rhs, 1));
    let tol: Bits512 = "1e-65".parse().unwrap();
    let max_err = x_est
        .iter()
        .zip(&x_true)
        .fold(Bits512::zero(), |acc, (a, b)| {
            let d = (*a - *b).abs();
            if d > acc { d } else { acc }
        });
    assert!(
        max_err < tol,
        "Bits256 preconditioner error too large on Bits512: {max_err:?}"
    );

    // 3. Exact 129x129 Bits256 SPD rounding counterexample: general `xpotrf_pool`
    //    preserves Level-2 recovery (`info == 0`), while `xpotrf_pool_fast` declines (`info == 129`).
    let n129 = 129usize;
    let half = Bits256::from_f64(0.5).unwrap();
    let half_ulp = Bits256::one().scale_pow2(-257);
    let c = half - half_ulp;
    let mut a_orig = vec![Bits256::zero(); n129 * n129];
    for i in 0..n129 {
        a_orig[i + i * n129] = Bits256::one();
    }
    // Lower-triangle entries in row 128: v_1 = v_65 = c, v_66 = v_67 = 1/2 (1-based => 0, 64, 65, 66).
    a_orig[128 + 0 * n129] = c;
    a_orig[128 + 64 * n129] = c;
    a_orig[128 + 65 * n129] = half;
    a_orig[128 + 66 * n129] = half;
    let mut a_general = a_orig.clone();
    let mut info_general = -1;
    Bits256::xpotrf_pool(b'L', n129 as i32, &mut a_general, n129 as i32, &mut info_general, Some(&pool));
    assert_eq!(info_general, 0, "general xpotrf_pool must recover borderline 129x129 SPD matrix");
    let mut a_fast = a_orig;
    let mut info_fast = -1;
    Bits256::xpotrf_pool_fast(b'L', n129 as i32, &mut a_fast, n129 as i32, &mut info_fast, Some(&pool));
    assert_eq!(info_fast, 129, "fail-fast xpotrf_pool_fast must skip Level-2 retry on recursive pivot failure");
}
