//! Factor-authoritative sampled PSD coefficients. Materialization is a rounded
//! view of these factors, not the definition of their operator.
use crate::algebra::sparse_parallel::SparseParallel;
use crate::algebra::*;
#[cfg(feature = "serde")]
use crate::solver::default::*;
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// A sampled PSD row block with canonical columns `(s, r, k)`, r <= s.
/// Each column is weight * svec(sym(e_r e_s') ⊗ q_k q_k').
/// `sym` averages its two arguments, so off-diagonal blocks carry one half.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SampledBlock<T> {
    /// Zero-based start of this block in the conic row vector.
    pub row_start: usize,
    /// Zero-based start of canonical primitive columns in the variable vector.
    pub column_start: usize,
    /// Number of polynomial matrix block rows and columns.
    pub dim: usize,
    /// Number of rows in each basis vector.
    pub basis_rows: usize,
    /// Number of sample basis vectors; zero is permitted.
    pub basis_cols: usize,
    /// Column-major basis matrix Q.
    pub basis: Vec<T>,
    /// Weights in nested `(s, r, k)` order, with `r <= s` and `k` varying fastest.
    pub weights: Vec<T>,
}

fn checked_triangle(n: usize) -> Option<usize> {
    let next = n.checked_add(1)?;
    if n % 2 == 0 {
        (n / 2).checked_mul(next)
    } else {
        n.checked_mul(next / 2)
    }
}
/// `(s, r)` of the `pair`-th level pair in `s`-major, `r <= s` order.
fn level_pair(pair: usize) -> (usize, usize) {
    let mut s = 0;
    while triangular_number(s + 1) <= pair {
        s += 1;
    }
    (s, pair - triangular_number(s))
}
fn tri_work(n: usize) -> u128 {
    (n as u128) * (n as u128 + 1) / 2
}

impl<T: FloatT> SampledBlock<T> {
    /// Structural scalar work in the limb-squared units already used by the
    /// cone and sampled schedulers. It depends only on dimensions and on the
    /// arithmetic precision, never on problem identity or runtime timing.
    pub(crate) fn scheduled_work(&self) -> u128 {
        if self.dim == 0 || self.basis_cols == 0 {
            return 0;
        }
        let words = T::precision_bits().div_ceil(64) as u128;
        tri_work(self.dim)
            .saturating_mul((self.basis_rows as u128).pow(2))
            .saturating_mul(self.basis_cols as u128)
            .saturating_mul(words * words)
    }
}

impl<T> SampledBlock<T> {
    /// Validate sampled dimensions and return expected `(basis_len, weights_len)`.
    pub fn expected_lengths(
        dim: usize,
        basis_rows: usize,
        basis_cols: usize,
    ) -> Result<(usize, usize), &'static str> {
        if dim == 0 || basis_rows == 0 {
            return Err("sampled dim and basis_rows must be positive");
        }
        let basis_len = basis_rows
            .checked_mul(basis_cols)
            .ok_or("sampled basis length overflow")?;
        let weights_len = checked_triangle(dim)
            .and_then(|d| d.checked_mul(basis_cols))
            .ok_or("sampled weights length overflow")?;
        Ok((basis_len, weights_len))
    }

    /// PSD matrix side length: `dim * basis_rows`.
    pub fn side(&self) -> usize {
        self.dim * self.basis_rows
    }
    /// Number of packed upper-triangle conic rows.
    pub fn row_count(&self) -> usize {
        triangular_number(self.side())
    }
    /// Number of weighted canonical primitive columns.
    pub fn column_count(&self) -> usize {
        self.weights.len()
    }
}

/// Block-concatenated term offsets, len `blocks.len() + 1` with a trailing
/// total. Deterministic on every rank since it depends only on structure.
pub(crate) fn term_offsets<T>(
    blocks: &[SampledBlock<T>],
    count: impl Fn(&SampledBlock<T>) -> usize,
) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(blocks.len() + 1);
    offsets.push(0);
    for b in blocks {
        offsets.push(offsets.last().unwrap() + count(b));
    }
    offsets
}

/// The rows of `x` that belong to block `b`, as the adjoint helpers take them.
fn block_rows<'a, T>(b: &SampledBlock<T>, x: &'a [T]) -> &'a [T] {
    &x[b.row_start..b.row_start + b.row_count()]
}

/// `(min row_start, max row_end)` over a block slice; `(0, 0)` when empty.
/// PSD row ranges are disjoint by operator construction.
pub(crate) fn block_row_span<T>(blocks: &[SampledBlock<T>]) -> (usize, usize) {
    let mut span = (usize::MAX, 0usize);
    for b in blocks {
        span.0 = span.0.min(b.row_start);
        span.1 = span.1.max(b.row_start + b.row_count());
    }
    if span.0 > span.1 {
        (0, 0)
    } else {
        span
    }
}

/// Immutable per-block coefficients derived from the authoritative basis.
///
/// The operator owns one shared shell per block.  `wdiag` is initialized by
/// the first workspace in the old construction order.  Once initialized, it is
/// read-only and can be borrowed by every workspace using this operator.
#[derive(Debug)]
struct SampledBlockConstants<T> {
    wdiag: OnceLock<Vec<T>>,
    /// Per-basis-column marker indicating whether any entry in column `k` risks
    /// unweighted `q_i * q_j` overflow or underflow (so adjoint evaluation must
    /// multiply by `b.weights` entrywise via `mul_scaled_4` instead of forming
    /// unweighted `q_i * q_j` first). Empty on normal blocks (zero overhead).
    extreme_cols: OnceLock<Vec<bool>>,
    basis_residues: [ResidueCache; 2],
}

impl<T> SampledBlockConstants<T> {
    fn new(b: &SampledBlock<T>) -> Self {
        // The forward product reads Q as its B operand with the same view,
        // alignment and entries as the adjoint quadratic form. When both
        // inner dimensions use one prime width, they share one encoding.
        let forward = ResidueCache::default();
        let adjoint = if ResidueCache::same_prime_width(b.basis_cols, b.basis_rows) {
            forward.clone()
        } else {
            ResidueCache::default()
        };
        Self {
            wdiag: OnceLock::new(),
            extreme_cols: OnceLock::new(),
            basis_residues: [forward, adjoint],
        }
    }

    fn extreme_cols(&self, b: &SampledBlock<T>) -> &[bool]
    where
        T: FloatT,
    {
        self.extreme_cols
            .get_or_init(|| compute_extreme_basis_cols(b))
    }

    fn wdiag_and_extreme(&self, b: &SampledBlock<T>) -> (&[T], &[bool])
    where
        T: FloatT,
    {
        let extreme = self.extreme_cols(b);
        let wdiag = self.wdiag.get_or_init(|| build_wdiag(b));
        (wdiag, extreme)
    }
}

#[derive(Clone, Default)]
struct LinearGraphCache(Arc<OnceLock<Arc<crate::algebra::sparse_parallel::SparseGraph>>>);

impl std::fmt::Debug for LinearGraphCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinearGraphCache")
            .field("initialized", &self.0.get().is_some())
            .finish()
    }
}

/// Conic coefficient operator combining ordinary CSC entries and sampled factors.
#[derive(Clone, Debug)]
pub struct SampledOperator<T> {
    linear: CscMatrix<T>,
    blocks: Vec<SampledBlock<T>>,
    constants: Vec<Arc<SampledBlockConstants<T>>>,
    ordered_rows: bool,
    linear_graph: LinearGraphCache,
}

impl<T: FloatT> SampledOperator<T> {
    fn mpi_world(&self) -> Option<crate::mpi::World> {
        crate::mpi::World::get()
    }

    /// Construct the operator from disjoint PSD row ranges and ordinary linear rows.
    pub fn new(mut linear: CscMatrix<T>, blocks: Vec<SampledBlock<T>>) -> Result<Self, String> {
        linear
            .check_format()
            .map_err(|e| format!("sampled linear CSC: {e:?}"))?;
        if !linear.nzval.iter().all(|v| v.is_finite()) {
            return Err("sampled linear CSC contains nonfinite values".into());
        }
        let mut ranges = Vec::with_capacity(blocks.len());
        for block in &blocks {
            if !block
                .basis
                .iter()
                .chain(&block.weights)
                .all(|v| v.is_finite())
            {
                return Err("sampled basis or weights contain nonfinite values".into());
            }
            let bad = || "invalid sampled block dimensions or range".to_string();
            if block.dim == 0 || block.basis_rows == 0 {
                return Err(bad());
            }
            let side = block.dim.checked_mul(block.basis_rows).ok_or_else(bad)?;
            let rows = checked_triangle(side).ok_or_else(bad)?;
            let cols = checked_triangle(block.dim)
                .and_then(|v| v.checked_mul(block.basis_cols))
                .ok_or_else(bad)?;
            let basis_len = block
                .basis_rows
                .checked_mul(block.basis_cols)
                .ok_or_else(bad)?;
            let end = block.row_start.checked_add(rows).ok_or_else(bad)?;
            let col_end = block.column_start.checked_add(cols).ok_or_else(bad)?;
            if end > linear.m
                || col_end > linear.n
                || block.basis.len() != basis_len
                || block.weights.len() != cols
            {
                return Err(bad());
            }
            // Dense provider dimensions use BLAS integers; also validate the
            // sizes of persistent NT and pairing arrays before allocation.
            let rank = block.dim.checked_mul(block.basis_cols).ok_or_else(bad)?;
            for size in [side, rank, block.basis_rows, block.basis_cols] {
                if size > i32::MAX as usize {
                    return Err(bad());
                }
            }
            side.checked_mul(rank).ok_or_else(bad)?;
            rank.checked_mul(rank).ok_or_else(bad)?;
            block
                .basis_rows
                .checked_mul(block.basis_rows)
                .ok_or_else(bad)?;
            ranges.push(block.row_start..end);
        }
        ranges.sort_by_key(|r| r.start);
        if ranges.windows(2).any(|w| w[0].end > w[1].start) {
            return Err("overlapping sampled PSD rows".into());
        }
        // Publish sampled-row membership once. Probing the block ranges per
        // stored entry instead is O(nnz * blocks), which is quadratic on the
        // many-block factorizations this route exists for.
        let mut sampled_row = vec![false; linear.m];
        for range in &ranges {
            sampled_row[range.clone()].fill(true);
        }
        if linear
            .rowval
            .iter()
            .zip(&linear.nzval)
            .any(|(&r, &v)| v != T::zero() && sampled_row[r])
        {
            return Err("linear CSC must be zero on sampled PSD rows".into());
        }
        // The sampled factors exclusively define these rows. Strip even
        // explicit zeros, which otherwise invent active columns outside a
        // block's canonical primitive range during condensed setup. Ordinary
        // row storage, including structural zeros, remains unchanged.
        let mut write = 0;
        let mut start = 0;
        for col in 0..linear.n {
            let end = linear.colptr[col + 1];
            linear.colptr[col] = write;
            for idx in start..end {
                let row = linear.rowval[idx];
                if !sampled_row[row] {
                    linear.rowval[write] = row;
                    linear.nzval[write] = linear.nzval[idx];
                    write += 1;
                }
            }
            start = end;
        }
        linear.colptr[linear.n] = write;
        linear.rowval.truncate(write);
        linear.nzval.truncate(write);
        let ordered_rows = blocks.windows(2).all(|w| w[0].row_start < w[1].row_start);
        let constants = blocks
            .iter()
            .map(|b| Arc::new(SampledBlockConstants::new(b)))
            .collect();
        Ok(Self {
            linear,
            blocks,
            constants,
            ordered_rows,
            linear_graph: LinearGraphCache::default(),
        })
    }
    /// Lazily build (in parallel when `pool` is provided, outside the lock)
    /// and share the CSR row graph of `self.linear` across KKT and residual
    /// workspaces.
    pub(crate) fn linear_graph(
        &self,
        pool: Option<&rayon::ThreadPool>,
    ) -> Option<Arc<crate::algebra::sparse_parallel::SparseGraph>> {
        use crate::algebra::sparse_parallel::SparseGraph;
        if !SparseGraph::fits_u32(&self.linear) {
            return None;
        }
        if let Some(g) = self.linear_graph.0.get() {
            return Some(Arc::clone(g));
        }
        let built = Arc::new(SparseGraph::new_with_pool(&self.linear, pool));
        Some(Arc::clone(self.linear_graph.0.get_or_init(|| built)))
    }
    /// Ordinary CSC coefficients outside sampled PSD row blocks.
    pub fn linear(&self) -> &CscMatrix<T> {
        &self.linear
    }
    /// Sampled block descriptors in construction order.
    pub fn blocks(&self) -> &[SampledBlock<T>] {
        &self.blocks
    }
    /// Operator dimensions `(conic rows, variables)`.
    pub fn dims(&self) -> (usize, usize) {
        (self.linear.m, self.linear.n)
    }

    /// Apply E*A*D. The caller must provide uniform E on each sampled PSD block.
    pub fn scale(&mut self, d: &[T], e: &[T]) {
        self.scale_with(d, e, |linear| {
            let _ = crate::solver::default::lrscale_pooled(linear, e, Some(d), None);
        });
    }

    /// [`Self::scale`] with the caller's `lrscale(e, d)` of the linear part
    /// (e.g. pooled; it must apply the same per-entry expression).
    pub(crate) fn scale_with(&mut self, d: &[T], e: &[T], lrscale: impl FnOnce(&mut CscMatrix<T>)) {
        assert_eq!(d.len(), self.linear.n);
        assert_eq!(e.len(), self.linear.m);
        lrscale(&mut self.linear);
        for block in &mut self.blocks {
            let row_scale = e[block.row_start];
            for (p, w) in block.weights.iter_mut().enumerate() {
                *w = crate::solver::default::mul_scaled_3(
                    *w,
                    row_scale,
                    d[block.column_start + p],
                );
            }
        }
    }

    /// Apply E*A*D via `lrscale`, rejecting nonzero linear or sampled-weight
    /// underflow to zero or nonfinite entries, and validate every generated svec
    /// coefficient. `lrscale` returns `true` if any nonzero linear entry became
    /// zero or nonfinite.
    pub(crate) fn scale_checked_with(
        &mut self,
        d: &[T],
        e: &[T],
        lrscale: impl FnOnce(&mut CscMatrix<T>) -> bool,
    ) -> Result<T, &'static str> {
        assert_eq!(d.len(), self.linear.n);
        assert_eq!(e.len(), self.linear.m);
        if lrscale(&mut self.linear) {
            return Err("sampled linear entry overflow or underflow under equilibration");
        }
        let min_normal = T::min_positive_value().scale_pow2(4);
        let one = T::one();
        for block in &mut self.blocks {
            let row_scale = e[block.row_start];
            for (p, w) in block.weights.iter_mut().enumerate() {
                let orig = *w;
                let col_scale = d[block.column_start + p];
                let next = crate::solver::default::mul_scaled_3(orig, row_scale, col_scale);
                let scaled_non_identity = row_scale != one || col_scale != one;
                if !orig.is_zero()
                    && (next.is_zero()
                        || !next.is_finite()
                        || (scaled_non_identity && next.abs() < min_normal))
                {
                    return Err("sampled weight overflow or underflow under equilibration");
                }
                *w = next;
            }
        }
        self.validated_max_entry()
    }

    /// Read-only check returning `true` if applying `(d, e)` (optionally after
    /// presolve row/column index maps) would overflow or zero out any nonzero
    /// linear entry, sampled weight, or generated `svec` coefficient.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn would_lose_under_scaling(
        &self,
        d: &[T],
        e: &[T],
        keep_rows: Option<&[bool]>,
        row_prefix: Option<&[usize]>,
        keep_cols: Option<&[bool]>,
        col_prefix: Option<&[usize]>,
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        let zero = T::zero();
        let one = T::one();
        let identity_scale =
            d.iter().all(|&v| v == one) && e.iter().all(|&v| v == one);
        if !identity_scale && self.linear.nnz() > 0 {
            let safe_lo = T::min_positive_value()
                .frexp_f64()
                .map_or(i128::MAX, |(_, ex)| i128::from(ex) + 8);
            let safe_hi = T::max_value()
                .frexp_f64()
                .map_or(i128::MIN, |(_, ex)| i128::from(ex) - 8);
            let d_exp: Vec<Option<i128>> = d
                .iter()
                .map(|&v| v.frexp_f64().map(|(_, ex)| i128::from(ex)))
                .collect();
            let e_exp: Vec<Option<i128>> = e
                .iter()
                .map(|&v| v.frexp_f64().map(|(_, ex)| i128::from(ex)))
                .collect();
            let check_col = |c: usize| -> bool {
                if let Some(kc) = keep_cols {
                    if !kc[c] {
                        return false;
                    }
                }
                let ci = col_prefix.map_or(c, |p| p[c]);
                let dc = d[ci];
                let dce = d_exp[ci];
                for idx in self.linear.colptr[c]..self.linear.colptr[c + 1] {
                    let r = self.linear.rowval[idx];
                    if let Some(kr) = keep_rows {
                        if !kr[r] {
                            continue;
                        }
                    }
                    let v = self.linear.nzval[idx];
                    if v != zero && v.is_finite() {
                        let ri = row_prefix.map_or(r, |p| p[r]);
                        let safe = match (v.frexp_f64(), e_exp[ri], dce) {
                            (Some((_, ve)), Some(ee), Some(de)) => {
                                let s = i128::from(ve) + ee + de;
                                s >= safe_lo && s <= safe_hi
                            }
                            _ => false,
                        };
                        if !safe {
                            let er = e[ri];
                            let next = crate::solver::default::mul_scaled_3(v, er, dc);
                            if next.is_zero() || !next.is_finite() {
                                return true;
                            }
                        }
                    }
                }
                false
            };
            let linear_lossy = match pool {
                Some(p) if self.linear.nnz() >= 32_768 && p.current_num_threads() > 1 => {
                    use rayon::prelude::*;
                    p.install(|| (0..self.linear.n).into_par_iter().any(check_col))
                }
                _ => (0..self.linear.n).any(check_col),
            };
            if linear_lossy {
                return true;
            }
        }
        let min_normal = T::min_positive_value().scale_pow2(4);
        let check_block = |b: &SampledBlock<T>| -> bool {
            let row_start = row_prefix.map_or(b.row_start, |p| p[b.row_start]);
            let col_start = col_prefix.map_or(b.column_start, |p| p[b.column_start]);
            let row_scale = e[row_start];
            let h = b.basis_rows;
            for k in 0..b.basis_cols {
                let qcol = &b.basis[k * h..(k + 1) * h];
                let mut hi = zero;
                let mut min_nz: Option<T> = None;
                for &x in qcol {
                    if !x.is_finite() {
                        return true;
                    }
                    let v = x.abs();
                    if !v.is_zero() {
                        min_nz = Some(match min_nz {
                            Some(cur) if cur < v => cur,
                            _ => v,
                        });
                    }
                    if v > hi {
                        hi = v;
                    }
                }
                for (j, &w_orig) in b.weights[k..].iter().step_by(b.basis_cols).enumerate() {
                    if !w_orig.is_finite() {
                        return true;
                    }
                    if w_orig.is_zero() {
                        continue;
                    }
                    let p = j * b.basis_cols + k;
                    let col_scale = d[col_start + p];
                    let w_raw = crate::solver::default::mul_scaled_3(w_orig, row_scale, col_scale);
                    let scaled_non_identity = row_scale != one || col_scale != one;
                    if w_raw.is_zero()
                        || !w_raw.is_finite()
                        || (scaled_non_identity && w_raw.abs() < min_normal)
                    {
                        return true;
                    }
                    let Some(mn) = min_nz else {
                        continue;
                    };
                    let (s, r) = level_pair(j);
                    let w = w_raw.abs();
                    let mut prefix_max_wq = zero;
                    let mut min_wq: Option<T> = None;
                    let mut diag_ub = zero;
                    let mut offdiag_ub = zero;
                    for (col_j, &x) in qcol.iter().enumerate() {
                        let qj = x.abs();
                        if qj.is_zero() {
                            continue;
                        }
                        let wqj = w * qj;
                        min_wq = Some(match min_wq {
                            Some(cur) if cur < wqj => cur,
                            _ => wqj,
                        });
                        if r == s {
                            diag_ub = diag_ub.max(wqj * qj);
                            if col_j > 0 && !prefix_max_wq.is_zero() {
                                offdiag_ub = offdiag_ub.max((prefix_max_wq * qj) * T::SQRT_2());
                            }
                        }
                        if wqj > prefix_max_wq {
                            prefix_max_wq = wqj;
                        }
                    }
                    let v_max = if r == s {
                        diag_ub.max(offdiag_ub)
                    } else {
                        (prefix_max_wq * hi) * T::FRAC_1_SQRT_2()
                    };
                    let scale_min = if r == s { T::one() } else { T::FRAC_1_SQRT_2() };
                    let v_min = (min_wq.unwrap() * mn) * scale_min;
                    let max_margin = T::max_value().scale_pow2(-2);
                    let min_margin = T::min_positive_value().scale_pow2(4);
                    if !(v_max.is_finite() && v_max <= max_margin && v_min >= min_margin) {
                        for col_j in 0..h {
                            let qj = qcol[col_j];
                            if qj.is_zero() {
                                continue;
                            }
                            let i_end = if r == s { col_j + 1 } else { h };
                            for row_i in 0..i_end {
                                let qi = qcol[row_i];
                                if qi.is_zero() {
                                    continue;
                                }
                                let scale = if r != s {
                                    T::FRAC_1_SQRT_2()
                                } else if row_i != col_j {
                                    T::SQRT_2()
                                } else {
                                    T::one()
                                };
                                let value = w_raw * qi * qj * scale;
                                let exact =
                                    crate::solver::default::mul_scaled_4(w_raw, qi, qj, scale);
                                if !value.is_finite()
                                    || value.is_zero()
                                    || !exact.is_finite()
                                    || exact.is_zero()
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            false
        };
        match pool {
            Some(p) if self.blocks.len() > 1 && p.current_num_threads() > 1 => {
                use rayon::prelude::*;
                p.install(|| self.blocks.par_iter().any(check_block))
            }
            _ => self.blocks.iter().any(check_block),
        }
    }

    /// Validate every generated svec coefficient against overflow and
    /// nonzero-factor underflow-to-zero (matching cold checked materialization
    /// in `fill_column::<true, true>`) and return the operator's peak entry.
    ///
    /// Uses an O(h) mathematically sufficient min/max bound per `(block, k, j)`
    /// and falls back to exact O(h²) pair verification only when the fast bound
    /// indicates potential overflow or underflow.
    pub(crate) fn validated_max_entry(&self) -> Result<T, &'static str> {
        let mut peak = T::zero();
        for &v in &self.linear.nzval {
            if !v.is_finite() {
                return Err("sampled linear entry nonfinite");
            }
            peak = peak.max(v.abs());
        }
        for b in &self.blocks {
            let h = b.basis_rows;
            for k in 0..b.basis_cols {
                let qcol = &b.basis[k * h..(k + 1) * h];
                let mut hi = T::zero();
                let mut min_nz: Option<T> = None;
                for &x in qcol {
                    if !x.is_finite() {
                        return Err("sampled basis entry nonfinite");
                    }
                    let v = x.abs();
                    if !v.is_zero() {
                        min_nz = Some(match min_nz {
                            Some(cur) if cur < v => cur,
                            _ => v,
                        });
                    }
                    if v > hi {
                        hi = v;
                    }
                }
                for (j, &w_raw) in b.weights[k..].iter().step_by(b.basis_cols).enumerate() {
                    if !w_raw.is_finite() {
                        return Err("sampled weight nonfinite");
                    }
                    if w_raw.is_zero() {
                        continue;
                    }
                    let Some(mn) = min_nz else {
                        continue;
                    };
                    let (s, r) = level_pair(j);
                    let w = w_raw.abs();
                    // Preserve `fill_column::<true, true>` operand order
                    // `((w * qi) * qj) * scale` via O(h) prefix/global bounds
                    // (monotonic under IEEE-754 and MPFR RNDN multiplication).
                    let mut prefix_max_wq = T::zero();
                    let mut min_wq: Option<T> = None;
                    let mut diag_ub = T::zero();
                    let mut offdiag_ub = T::zero();
                    for (col_j, &x) in qcol.iter().enumerate() {
                        let qj = x.abs();
                        if qj.is_zero() {
                            continue;
                        }
                        let wqj = w * qj;
                        min_wq = Some(match min_wq {
                            Some(cur) if cur < wqj => cur,
                            _ => wqj,
                        });
                        if r == s {
                            diag_ub = diag_ub.max(wqj * qj);
                            if col_j > 0 && !prefix_max_wq.is_zero() {
                                offdiag_ub = offdiag_ub.max((prefix_max_wq * qj) * T::SQRT_2());
                            }
                        }
                        if wqj > prefix_max_wq {
                            prefix_max_wq = wqj;
                        }
                    }
                    let v_max = if r == s {
                        diag_ub.max(offdiag_ub)
                    } else {
                        (prefix_max_wq * hi) * T::FRAC_1_SQRT_2()
                    };
                    let scale_min = if r == s { T::one() } else { T::FRAC_1_SQRT_2() };
                    let v_min = (min_wq.unwrap() * mn) * scale_min;
                    let max_margin = T::max_value().scale_pow2(-2);
                    let min_margin = T::min_positive_value().scale_pow2(4);
                    if v_max.is_finite() && v_max <= max_margin && v_min >= min_margin {
                        peak = peak.max(v_max);
                    } else {
                        // Fast range bound cannot prove both finiteness and
                        // non-underflow for both sequential and exact
                        // single-rounded `mul_scaled_4` evaluation: verify
                        // every pair under both semantics.
                        for col_j in 0..h {
                            let qj = qcol[col_j];
                            if qj.is_zero() {
                                continue;
                            }
                            let i_end = if r == s { col_j + 1 } else { h };
                            for row_i in 0..i_end {
                                let qi = qcol[row_i];
                                if qi.is_zero() {
                                    continue;
                                }
                                let scale = if r != s {
                                    T::FRAC_1_SQRT_2()
                                } else if row_i != col_j {
                                    T::SQRT_2()
                                } else {
                                    T::one()
                                };
                                let value = w_raw * qi * qj * scale;
                                let exact =
                                    crate::solver::default::mul_scaled_4(w_raw, qi, qj, scale);
                                if !value.is_finite()
                                    || value.is_zero()
                                    || !exact.is_finite()
                                    || exact.is_zero()
                                {
                                    return Err("sampled coefficient overflow or underflow");
                                }
                                peak = peak.max(value.abs()).max(exact.abs());
                            }
                        }
                    }
                }
            }
        }
        Ok(peak)
    }

    /// Materialize at T's working precision without changing factor semantics.
    pub fn materialize(&self) -> CscMatrix<T> {
        self.materialize_pooled(None)
    }

    /// Setup validates that disjoint blocks each occupy a whole PSD cone.
    /// Presolve retains all sampled rows. Counting the cones is then enough
    /// even when their row offsets shift or the blocks are out of order.
    pub(crate) fn covers_all_psd(&self, cones: &[crate::solver::SupportedConeT]) -> bool {
        use crate::solver::SupportedConeT::*;
        let mut count = 0;
        for cone in cones {
            match cone {
                ZeroConeT(_) | NonnegativeConeT(_) => (),
                PSDTriangleConeT(_) => count += 1,
                _ => return false,
            }
        }
        count == self.blocks.len()
    }

    /// [`Self::materialize`] with columns assembled on `pool`.
    pub(crate) fn materialize_pooled(&self, pool: Option<&rayon::ThreadPool>) -> CscMatrix<T> {
        self.materialize_impl::<false, false>(pool)
            .expect("unchecked materialization")
            .0
    }

    /// Materialize external input while rejecting coefficient range loss.
    pub fn materialize_checked(&self) -> Result<CscMatrix<T>, String> {
        self.materialize_impl::<true, false>(None).map(|v| v.0)
    }

    /// PSD Ruiz scaling uses one row multiplier per cone. One maximum per
    /// (block, column) therefore gives the same norms after every pass and
    /// the same column cliques for symbolic condensation. Never use these
    /// representatives for products. Count omitted entries for nnz reporting.
    pub(crate) fn setup_matrix(
        &self,
        pool: Option<&rayon::ThreadPool>,
        maxima: bool,
    ) -> Result<(CscMatrix<T>, usize), String> {
        if maxima {
            self.materialize_impl::<true, true>(pool)
        } else {
            self.materialize_impl::<true, false>(pool)
        }
    }

    /// Build every block's constant `wdiag` table on `pool` ahead of the
    /// workspaces that would otherwise initialize them one block at a time.
    pub(crate) fn prepare_constants(&self, pool: Option<&rayon::ThreadPool>) {
        let init = |(b, c): (&SampledBlock<T>, &Arc<SampledBlockConstants<T>>)| {
            if !exact_adjoint_applies(b) {
                let _ = c.wdiag_and_extreme(b);
            }
        };
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| {
                self.blocks
                    .par_iter()
                    .zip(self.constants.par_iter())
                    .for_each(init)
            }),
            None => self.blocks.iter().zip(&self.constants).for_each(init),
        }
    }

    /// Assemble the CSC matrix column by column. A column holds the linear
    /// entries, then each owning block's sample entries in block order; a
    /// stable row sort and in-order duplicate summation reproduce exactly the
    /// triplet assembly (`CscMatrix::new_from_triplets`) while the peak stays
    /// near the final matrix size instead of several triplet copies.
    fn materialize_impl<const CHECK: bool, const MAXIMA: bool>(
        &self,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(CscMatrix<T>, usize), String> {
        let (m, n) = (self.linear.m, self.linear.n);
        // owners[c] = (block, sample index p) contributing to column c.
        let mut owners: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        let mut bound = vec![0usize; n + 1];
        for c in 0..n {
            bound[c + 1] = self.linear.colptr[c + 1] - self.linear.colptr[c];
        }
        for (bi, b) in self.blocks.iter().enumerate() {
            let h = b.basis_rows;
            for p in 0..triangular_number(b.dim) * b.basis_cols {
                let (s, r) = level_pair(p / b.basis_cols.max(1));
                owners[b.column_start + p].push((bi, p));
                bound[b.column_start + p + 1] += if MAXIMA {
                    1
                } else if r == s {
                    triangular_number(h)
                } else {
                    h * h
                };
            }
        }
        for c in 0..n {
            bound[c + 1] += bound[c];
        }
        let total = bound[n];
        let mut rowval = vec![0usize; total];
        let mut nzval = vec![T::zero(); total];
        let mut used = vec![0usize; n];
        let omitted = {
            let mut slots = Vec::with_capacity(n);
            let (mut rest_r, mut rest_v, mut rest_u) =
                (&mut rowval[..], &mut nzval[..], &mut used[..]);
            for c in 0..n {
                let len = bound[c + 1] - bound[c];
                let (r, tr) = std::mem::take(&mut rest_r).split_at_mut(len);
                let (v, tv) = std::mem::take(&mut rest_v).split_at_mut(len);
                let (u, tu) = std::mem::take(&mut rest_u).split_at_mut(1);
                (rest_r, rest_v, rest_u) = (tr, tv, tu);
                slots.push((c, r, v, &mut u[0]));
            }
            let fill = |(c, rows, vals, used): (usize, &mut [usize], &mut [T], &mut usize)| -> Result<usize, String> {
                let (len, skipped) = self.fill_column::<CHECK, MAXIMA>(c, &owners[c], rows, vals)?;
                *used = len;
                Ok(skipped)
            };
            let results: Vec<Result<usize, String>> =
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| slots.into_par_iter().map(fill).collect()),
                    None => slots.into_iter().map(fill).collect(),
                };
            results.into_iter().sum::<Result<usize, String>>()?
        };
        // Compact each column's used prefix to the front.
        let mut colptr = vec![0usize; n + 1];
        let mut write = 0;
        for c in 0..n {
            let (start, len) = (bound[c], used[c]);
            if write != start {
                for t in 0..len {
                    rowval[write + t] = rowval[start + t];
                    nzval[write + t] = nzval[start + t];
                }
            }
            write += len;
            colptr[c + 1] = write;
        }
        rowval.truncate(write);
        nzval.truncate(write);
        rowval.shrink_to_fit();
        nzval.shrink_to_fit();
        Ok((CscMatrix::new(m, n, colptr, rowval, nzval), omitted))
    }

    /// Fill one column slot; returns the number of entries kept after
    /// dropping zero sampled values and summing repeated rows in order.
    fn fill_column<const CHECK: bool, const MAXIMA: bool>(
        &self,
        c: usize,
        owners: &[(usize, usize)],
        rows: &mut [usize],
        vals: &mut [T],
    ) -> Result<(usize, usize), String> {
        let mut len = 0;
        let mut skipped = 0;
        for idx in self.linear.colptr[c]..self.linear.colptr[c + 1] {
            rows[len] = self.linear.rowval[idx];
            vals[len] = self.linear.nzval[idx];
            len += 1;
        }
        for &(bi, p) in owners {
            let b = &self.blocks[bi];
            let h = b.basis_rows;
            let k = p % b.basis_cols;
            let (s, r) = level_pair(p / b.basis_cols);
            debug_assert!(!MAXIMA || CHECK);
            let mut peak = T::zero();
            for j in 0..h {
                for i in 0..if r == s { j + 1 } else { h } {
                    let row = b.row_start + triangular_number(s * h + j) + r * h + i;
                    let scale = if r != s {
                        T::FRAC_1_SQRT_2()
                    } else if i != j {
                        T::SQRT_2()
                    } else {
                        T::one()
                    };
                    let value = b.weights[p] * b.basis[i + k * h] * b.basis[j + k * h] * scale;
                    if CHECK {
                        let nz_factors = !b.weights[p].is_zero()
                            && !b.basis[i + k * h].is_zero()
                            && !b.basis[j + k * h].is_zero();
                        let exact = crate::solver::default::mul_scaled_4(
                            b.weights[p],
                            b.basis[i + k * h],
                            b.basis[j + k * h],
                            scale,
                        );
                        if !value.is_finite()
                            || !exact.is_finite()
                            || (nz_factors && (value.is_zero() || exact.is_zero()))
                        {
                            return Err("sampled coefficient overflow or underflow".into());
                        }
                    }
                    if value != T::zero() {
                        if MAXIMA {
                            peak = T::max(peak, value.abs());
                            skipped += 1;
                        } else {
                            rows[len] = row;
                            vals[len] = value;
                            len += 1;
                        }
                    }
                }
            }
            if MAXIMA && !peak.is_zero() {
                rows[len] = b.row_start;
                vals[len] = peak;
                len += 1;
                skipped -= 1;
            }
        }
        let rows = &mut rows[..len];
        let vals = &mut vals[..len];
        if !rows.windows(2).all(|w| w[0] < w[1]) {
            // Stable by row, then sum repeats in their original order.
            let mut perm: Vec<usize> = (0..len).collect();
            perm.sort_by_key(|&t| rows[t]);
            let (r0, v0): (Vec<usize>, Vec<T>) = perm.iter().map(|&t| (rows[t], vals[t])).unzip();
            let mut w = 0;
            for t in 0..len {
                if t > 0 && r0[t] == r0[t - 1] {
                    vals[w - 1] += v0[t];
                } else {
                    rows[w] = r0[t];
                    vals[w] = v0[t];
                    w += 1;
                }
            }
            return Ok((w, skipped));
        }
        Ok((len, skipped))
    }
}

/// Per-call `h × kmax` product panel and `h × h` square of one sampled
/// block. Every use writes them before reading, so they are shared per thread.
struct Panels<T> {
    square: Matrix<T>,
    panel: Matrix<T>,
}

fn with_panels<T: FloatT, R>(
    h: usize,
    kmax: usize,
    f: impl FnOnce(&mut Matrix<T>, &mut Matrix<T>) -> R,
) -> R {
    crate::algebra::scratch::with_scratch(|slot: &mut Option<Panels<T>>| {
        let p = slot.get_or_insert_with(|| Panels {
            square: Matrix::zeros((h, h)),
            panel: Matrix::zeros((h, kmax)),
        });
        if p.square.size() != (h, h) {
            p.square.resize((h, h));
        }
        if p.panel.size() != (h, kmax) {
            p.panel.resize((h, kmax));
        }
        f(&mut p.square, &mut p.panel)
    })
}

/// Per-call `side × rank` panel of one sampled block, shared per thread.
fn with_product<T: FloatT, R>(size: (usize, usize), f: impl FnOnce(&mut Matrix<T>) -> R) -> R {
    crate::algebra::scratch::with_scratch(|m: &mut Option<Matrix<T>>| {
        let mat = m.get_or_insert_with(|| Matrix::zeros(size));
        if mat.size() != size {
            mat.resize(size);
        }
        f(mat)
    })
}

mod jump;
mod operator;
mod schur;
mod split;

pub use operator::SampledWorkspace;
use operator::*;
pub use schur::SampledSchurWorkspace;
use split::*;

#[cfg(feature = "serde")]
mod json;
#[cfg(feature = "pmp")]
pub use json::sampled_from_numeric;
#[cfg(feature = "serde")]
pub use json::{SampledGramLayout, SampledJsonProblem};

#[cfg(test)]
mod tests;
