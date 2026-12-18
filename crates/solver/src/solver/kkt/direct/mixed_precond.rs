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
fn dense_fits<T>(pos: usize, neg: usize, tiled: bool, budget: usize) -> bool {
    // dlacn2 takes the dimension of the *whole* system as a LAPACK integer.
    if pos == 0 || pos.saturating_add(neg) > i32::MAX as usize {
        return false;
    }
    let (p, m) = (pos as u128, neg as u128);
    // Diagonal scales, permutation, condition probe, two RHS, and IR scratch.
    let h = if tiled {
        // Upper triangle, padded diagonal blocks, one local sum vector
        // per panel, and the Vec headers for tiles and their columns.
        let t = tile_size(pos) as u128;
        let panels = p.div_ceil(t);
        8 * (p * (p + t) / 2 + p * panels)
            + (panels * (panels + 5) / 2) * size_of::<Vec<f64>>() as u128
    } else {
        8 * p * p
    };
    let factor = h + (p * m + m * m) * size_of::<f64>() as u128;
    let scratch = (p + m) * (12 * size_of::<u64>() + 2 * size_of::<T>()) as u128;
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

pub(super) struct MixedF64Precond<T> {
    backend: Backend,
    dim: usize,
    n_pos: usize,
    n_neg: usize,
    /// Equilibration factors `|K_ii|^{-1/2} ≈ diag_m[i] * 2^{diag_e[i]}` in
    /// split `(f64 mantissa, i64 power-of-2 exponent)` form so equilibration
    /// and unscaling use zero MPFR multiplications and output 1-limb updates.
    diag_m: Vec<f64>,
    diag_e: Vec<i64>,
    /// Sign-partition permutation for `Backend::DenseBlock`.
    is_identity_perm: bool,
    pos_idx: Vec<usize>,
    neg_idx: Vec<usize>,
    slot: Vec<usize>,
    /// Upper Cholesky factor `U_H` of equilibrated `H` (`n_pos × n_pos`, col-major).
    h: Vec<f64>,
    /// Compact upper tiles replace h for a large leading positive block.
    tiled: Option<(Arc<ThreadPool>, UpperTiles)>,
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
    _marker: std::marker::PhantomData<T>,
}

impl<T: FloatT> MixedF64Precond<T> {
    pub(super) fn new() -> Self {
        Self {
            backend: Backend::None,
            dim: 0,
            n_pos: 0,
            n_neg: 0,
            diag_m: Vec::new(),
            diag_e: Vec::new(),
            is_identity_perm: true,
            pos_idx: Vec::new(),
            neg_idx: Vec::new(),
            slot: Vec::new(),
            h: Vec::new(),
            tiled: None,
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
            _marker: std::marker::PhantomData,
        }
    }

    #[inline(always)]
    fn equilibrate_entry(
        diag_m: &[f64],
        diag_e: &[i64],
        val: T,
        i: usize,
        j: usize,
        sums: &mut [f64],
    ) -> Option<f64> {
        let (vm, ve) = val.frexp_f64()?;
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

    /// Extract diagonal and compute `|K_ii|^{-1/2} = diag_m[i] * 2^{diag_e[i]}`.
    fn extract_equilibration(&mut self, kkt: &CscMatrix<T>, dsigns: &[i8]) -> bool {
        let dim = kkt.n;
        self.diag_m.resize(dim, 0.0);
        self.diag_e.resize(dim, 0);
        for j in 0..dim {
            let start = kkt.colptr[j];
            let end = kkt.colptr[j + 1];
            if start >= end {
                return false;
            }
            let diag = if kkt.rowval[end - 1] == j {
                kkt.nzval[end - 1]
            } else {
                let mut found = None;
                for p in start..end {
                    if kkt.rowval[p] == j {
                        found = Some(kkt.nzval[p]);
                        break;
                    }
                }
                let Some(d) = found else {
                    return false;
                };
                d
            };
            let Some((dm, de)) = diag.frexp_f64() else {
                return false;
            };
            let expected_pos = dsigns[j] == 1;
            if (expected_pos && dm <= 0.0) || (!expected_pos && dm >= 0.0) {
                return false;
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
        }
        true
    }

    /// Try to build an equilibrated `f64` preconditioner from upper-triangular
    /// CSC matrix `kkt`. Returns `false` if structurally ineligible, badly
    /// scaled, indefinite, or ill-conditioned.
    pub(super) fn try_factor(
        &mut self,
        kkt: &CscMatrix<T>,
        dsigns: &[i8],
        pool: Option<&Arc<ThreadPool>>,
    ) -> bool {
        self.backend = Backend::None;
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
        let tiled_pool = pool.filter(|p| {
            dense
                && n_pos >= 1024
                && p.current_num_threads() > 1
                && dsigns[..n_pos].iter().all(|&s| s == 1)
        });
        if dense {
            let bytes = crate::solver::kkt::condensed::parallel_assembly_budget_bytes();
            // A dense matrix over budget is not a candidate for sparse
            // symbolic fill. Leave this step to the original factorization.
            if !dense_fits::<T>(n_pos, n_neg, tiled_pool.is_some(), bytes) {
                return false;
            }
        } else if !(MIN_MIXED_DIM..=MAX_SPARSE_DIM).contains(&dim) {
            return false;
        }
        if let Some(pool) = tiled_pool {
            self.h = Vec::new();
            let entry = self.tiled.get_or_insert_with(|| (pool.clone(), Vec::new()));
            Arc::clone_from(&mut entry.0, pool);
        } else {
            self.tiled = None;
        }
        if !self.extract_equilibration(kkt, dsigns) {
            return false;
        }
        self.dim = dim;
        self.n_pos = n_pos;
        self.n_neg = n_neg;

        // The diagonal of D K D is ±1. Accumulate absolute column sums
        // during conversion, before the factor overwrites the triangle.
        let mut sums = vec![1.0; dim];
        if dense {
            if !self.try_factor_dense(kkt, dsigns, &mut sums) {
                return false;
            }
            self.backend = Backend::DenseBlock;
        } else {
            if !self.try_factor_sparse(kkt, dsigns, &mut sums) {
                return false;
            }
            self.backend = Backend::SparseQdldl;
        }
        let norm = sums.iter().copied().fold(0.0, f64::max);
        if !self.well_conditioned(norm, &mut sums) {
            self.backend = Backend::None;
            return false;
        }
        true
    }

    /// Estimate κ₁(D K D) with the already computed factor. A small final
    /// pivot is sufficient for rejection but not necessary: a near-null
    /// direction can be spread across *all* columns. This estimate is
    /// only a cost/conditioning screen, never a residual certificate.
    fn well_conditioned(&mut self, norm: f64, x: &mut [f64]) -> bool {
        let n = self.dim;
        crate::algebra::scratch::with_scratch(|(v, sign): &mut (Vec<f64>, Vec<i32>)| {
            v.resize(n, 0.0);
            sign.resize(n, 0);
            let (mut est, mut kase, mut state) = ([0.0], 0, [0; 3]);
            loop {
                // SAFETY: LAPACK requires n elements in v, x and sign, a
                // scalar estimate and three saved integers across requests.
                unsafe {
                    lapack::dlacn2(n as i32, v, x, sign, &mut est, &mut kase, &mut state);
                }
                if kase == 0 {
                    return est[0].is_finite() && est[0] > 0.0 && norm * est[0] < 1e13;
                }
                // Both requests use the same inverse because K is symmetric.
                match self.backend {
                    Backend::SparseQdldl => self.qdldl.as_mut().unwrap().solve(x),
                    Backend::DenseBlock => {
                        // Work in the block permutation; the 1-norm is invariant.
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

    /// Fill disjoint columns of the existing Float64 factor directly from
    /// the p-bit CSC. Each task accumulates its own absolute row sums for
    /// the condition screen. Reduce in column order, independent of workers.
    fn factor_tiled_h(&mut self, k: &CscMatrix<T>, sums: &mut [f64]) -> bool {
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
        if !ok {
            return false;
        }
        for row in partial {
            for (s, v) in sums.iter_mut().zip(row) {
                *s += v;
            }
        }
        if !cholesky_tiles(n, tile, pool, tiles, None, None) {
            return false;
        }
        Self::pivots_well_conditioned((0..n).map(|i| {
            let j = i / tile;
            let w = (n - j * tile).min(tile);
            tiles[j][j][(i % tile) * (w + 1)]
        }))
    }

    fn solve_h<const TRANS: bool>(&mut self, cols: usize, border: bool) {
        let n = self.n_pos;
        let rhs = if border { &mut self.y } else { &mut self.rhs_u };
        if let Some((pool, tiles)) = &self.tiled {
            solve_tiles::<TRANS>(tiles, n, rhs, pool, None);
        } else {
            // SAFETY: H is an n-by-n upper factor; rhs has n*cols values.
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

    fn try_factor_dense(&mut self, kkt: &CscMatrix<T>, dsigns: &[i8], sums: &mut [f64]) -> bool {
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
        let start = if self.tiled.is_some() {
            if !self.factor_tiled_h(kkt, sums) {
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
                        self.s[ri + rj * n_neg] = 1.0;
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

        // Factor `H = U_Hᵀ U_H`.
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

    fn try_factor_sparse(&mut self, kkt: &CscMatrix<T>, dsigns: &[i8], sums: &mut [f64]) -> bool {
        let dim = self.dim;
        self.qdldl_vals.resize(kkt.nzval.len(), 0.0);
        for j in 0..dim {
            let dsign_j = if dsigns[j] == 1 { 1.0 } else { -1.0 };
            for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                let i = kkt.rowval[p];
                if i > j {
                    return false;
                }
                self.qdldl_vals[p] = if i == j {
                    dsign_j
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

        let same_pattern = self.qdldl.is_some()
            && self.cached_colptr == kkt.colptr
            && self.cached_rowval == kkt.rowval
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
                kkt.colptr.clone(),
                kkt.rowval.clone(),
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
            self.cached_colptr.extend_from_slice(&kkt.colptr);
            self.cached_rowval.clear();
            self.cached_rowval.extend_from_slice(&kkt.rowval);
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

    fn pivots_well_conditioned(diag: impl Iterator<Item = f64>) -> bool {
        let mut min_d = f64::INFINITY;
        let mut max_d = 0.0f64;
        for d in diag {
            if !d.is_finite() || d <= 0.0 {
                return false;
            }
            if d < min_d {
                min_d = d;
            }
            if d > max_d {
                max_d = d;
            }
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
            if ad < min_d {
                min_d = ad;
            }
            if ad > max_d {
                max_d = ad;
            }
        }
        min_d >= max_d * MIN_LDL_PIVOT_RATIO
    }

    /// Apply `M⁻¹` to `cols` column-major right-hand sides `b` (length `dim * cols`),
    /// writing the result into `x`. Each column is normalized by its own `max_exp`
    /// in working precision before `f64` conversion so residuals down to `10^{-500}`
    /// never underflow `f64`.
    pub(super) fn solve_many(&mut self, x: &mut [T], b: &[T], cols: usize) -> bool {
        match self.backend {
            Backend::DenseBlock => self.solve_many_dense(x, b, cols),
            Backend::SparseQdldl => self.solve_many_sparse(x, b, cols),
            Backend::None => false,
        }
    }

    fn apply_dense(&mut self, cols: usize) -> bool {
        let (n_pos, n_neg) = (self.n_pos, self.n_neg);
        let mut info = 0i32;
        self.solve_h::<true>(cols, false);
        if n_neg != 0 {
            unsafe {
                // w = Yᵀ ũ - g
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
                // S v = w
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
                // U_H u = ũ - Y v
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

    fn solve_many_dense(&mut self, x: &mut [T], b: &[T], cols: usize) -> bool {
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
            let mut max_exp = i64::MIN;
            for i in 0..dim {
                let Some((bm, be)) = bc[i].frexp_f64() else {
                    return false;
                };
                if bm != 0.0 {
                    let e = be + self.diag_e[i];
                    if e > max_exp {
                        max_exp = e;
                    }
                }
            }
            if max_exp == i64::MIN {
                self.b_zero[c] = true;
                self.b_exps[c] = 0;
                self.rhs_u[c * n_pos..(c + 1) * n_pos].fill(0.0);
                if n_neg > 0 {
                    self.rhs_v[c * n_neg..(c + 1) * n_neg].fill(0.0);
                }
                continue;
            }
            all_zero = false;
            self.b_zero[c] = false;
            self.b_exps[c] = max_exp;
            let u_col = &mut self.rhs_u[c * n_pos..(c + 1) * n_pos];
            if self.is_identity_perm {
                for i in 0..n_pos {
                    let (bm, be) = bc[i].frexp_f64().unwrap();
                    u_col[i] = if bm == 0.0 {
                        0.0
                    } else {
                        bm * self.diag_m[i] * pow2_f64(be + self.diag_e[i] - max_exp)
                    };
                }
                if n_neg > 0 {
                    let v_col = &mut self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for i in 0..n_neg {
                        let idx = n_pos + i;
                        let (bm, be) = bc[idx].frexp_f64().unwrap();
                        v_col[i] = if bm == 0.0 {
                            0.0
                        } else {
                            bm * self.diag_m[idx] * pow2_f64(be + self.diag_e[idx] - max_exp)
                        };
                    }
                }
            } else {
                for (k, &idx) in self.pos_idx.iter().enumerate() {
                    let (bm, be) = bc[idx].frexp_f64().unwrap();
                    u_col[k] = if bm == 0.0 {
                        0.0
                    } else {
                        bm * self.diag_m[idx] * pow2_f64(be + self.diag_e[idx] - max_exp)
                    };
                }
                if n_neg > 0 {
                    let v_col = &mut self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for (k, &idx) in self.neg_idx.iter().enumerate() {
                        let (bm, be) = bc[idx].frexp_f64().unwrap();
                        v_col[k] = if bm == 0.0 {
                            0.0
                        } else {
                            bm * self.diag_m[idx] * pow2_f64(be + self.diag_e[idx] - max_exp)
                        };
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
                for i in 0..n_pos {
                    let v = u_col[i] * self.diag_m[i];
                    if !v.is_finite() {
                        return false;
                    }
                    let val = if v == 0.0 {
                        T::zero()
                    } else {
                        T::from_f64(v).unwrap().scale_pow2(max_exp + self.diag_e[i])
                    };
                    if !val.is_finite() {
                        return false;
                    }
                    xc[i] = val;
                }
                if n_neg > 0 {
                    let v_col = &self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for i in 0..n_neg {
                        let idx = n_pos + i;
                        let v = v_col[i] * self.diag_m[idx];
                        if !v.is_finite() {
                            return false;
                        }
                        let val = if v == 0.0 {
                            T::zero()
                        } else {
                            T::from_f64(v)
                                .unwrap()
                                .scale_pow2(max_exp + self.diag_e[idx])
                        };
                        if !val.is_finite() {
                            return false;
                        }
                        xc[idx] = val;
                    }
                }
            } else {
                for (k, &idx) in self.pos_idx.iter().enumerate() {
                    let v = u_col[k] * self.diag_m[idx];
                    if !v.is_finite() {
                        return false;
                    }
                    let val = if v == 0.0 {
                        T::zero()
                    } else {
                        T::from_f64(v)
                            .unwrap()
                            .scale_pow2(max_exp + self.diag_e[idx])
                    };
                    if !val.is_finite() {
                        return false;
                    }
                    xc[idx] = val;
                }
                if n_neg > 0 {
                    let v_col = &self.rhs_v[c * n_neg..(c + 1) * n_neg];
                    for (k, &idx) in self.neg_idx.iter().enumerate() {
                        let v = v_col[k] * self.diag_m[idx];
                        if !v.is_finite() {
                            return false;
                        }
                        let val = if v == 0.0 {
                            T::zero()
                        } else {
                            T::from_f64(v)
                                .unwrap()
                                .scale_pow2(max_exp + self.diag_e[idx])
                        };
                        if !val.is_finite() {
                            return false;
                        }
                        xc[idx] = val;
                    }
                }
            }
        }
        true
    }

    fn solve_many_sparse(&mut self, x: &mut [T], b: &[T], cols: usize) -> bool {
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
            let mut max_exp = i64::MIN;
            for i in 0..dim {
                let Some((bm, be)) = bc[i].frexp_f64() else {
                    return false;
                };
                if bm != 0.0 {
                    let e = be + self.diag_e[i];
                    if e > max_exp {
                        max_exp = e;
                    }
                }
            }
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
            for i in 0..dim {
                let (bm, be) = bc[i].frexp_f64().unwrap();
                rhs_col[i] = if bm == 0.0 {
                    0.0
                } else {
                    bm * self.diag_m[i] * pow2_f64(be + self.diag_e[i] - max_exp)
                };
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
            for i in 0..dim {
                let v = u_col[i] * self.diag_m[i];
                if !v.is_finite() {
                    return false;
                }
                let val = if v == 0.0 {
                    T::zero()
                } else {
                    T::from_f64(v).unwrap().scale_pow2(max_exp + self.diag_e[i])
                };
                if !val.is_finite() {
                    return false;
                }
                xc[i] = val;
            }
        }
        true
    }
}

#[test]
fn dense_budget_counts_the_sign_partition_instead_of_capping_dimension() {
    use sdpx_arithmetic::Bits512;
    let mib = 1usize << 20;
    assert!(dense_fits::<Bits512>(5566, 0, false, 256 * mib));
    assert!(!dense_fits::<Bits512>(5566, 0, false, 192 * mib));
    assert!(dense_fits::<Bits512>(5566, 0, true, 128 * mib));
    assert!(!dense_fits::<Bits512>(5566, 0, true, 112 * mib));
    assert!(dense_fits::<Bits512>(2783, 2783, false, 192 * mib));
    assert!(!dense_fits::<Bits512>(4096, 0, false, 128 * mib));
    assert!(!dense_fits::<Bits512>(
        usize::MAX,
        usize::MAX,
        false,
        usize::MAX
    ));
    assert!(!dense_fits::<Bits512>(0, 10, false, usize::MAX));
    assert!(!dense_fits::<Bits512>(1 << 30, 1 << 30, true, usize::MAX));
}
