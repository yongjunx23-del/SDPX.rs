//! Nesterov–Todd Schur/Gram workspace for sampled PSD blocks.
use super::*;

/// NT Gram workspace. Its columns retain canonical primitive indices even
/// when basis values or weights are zero.
///
/// The structured update exploits the block-diagonal layout of
/// `I_dim ⊗ Qbasis`: the old code materialized a `side × (dim·count)`
/// matrix `u` whose r-th column block is nonzero only in rows
/// `[r·h, (r+1)·h)` (h = basis_rows) and ran a dense `side²·dim·count`
/// GEMM. The workspace instead stores the packed `h × count` unique basis
/// and computes each output block as `Rinv[:, r·h..] · ub`, a
/// `side·count·h` product — `dim×` less work. Dropped terms are exactly
/// `Rinv·(+0)`; ordered-FMA accumulation makes nonzero results bitwise
/// identical. A `±0` output can differ in sign because skipped zero terms
/// may carry the opposite sign, so zero results are recomputed with the
/// full-side accumulation to preserve bitwise parity.
pub struct SampledSchurWorkspace<T> {
    /// Column-compacted basis, kept only when exact duplicate columns were
    /// merged; otherwise the operator's own basis is read (`unique_basis`).
    pub(super) ub: Option<Vec<T>>,
    /// Allocated on the first owner update; other MPI ranks only use the Gram.
    pub(super) v: Matrix<T>,
    pub(super) gram: Vec<T>,
    /// Per-entry power-of-two scale `2^gram_shifts[tri(j)+i]` factored out of
    /// upper-triangle Gram entry `(i, j)` (`i <= j`) on binary64 when exact
    /// Kulisch fallback is triggered by extreme entries or Gram overflow/underflow.
    gram_shifts: Vec<i64>,
    pub(super) pairs: Vec<(usize, usize)>,
    dim: usize,
    side: usize,
    pub(super) count: usize,
    pub(super) plan_threads: usize,
    pub(super) gemm_tile: usize,
    pub(super) syrk_tile: usize,
    /// Residues of `V`, reused while the scaling (hence `V`) is unchanged.
    v_cache: ResidueCache,
    adjoint_cache: ResidueCache,
    /// Residues of the constant unique basis `ub`, reused across all `dim`
    /// blocks and across every IPM scaling update.
    ub_cache: ResidueCache,
    packed_rhs: Vec<T>,
    quadratic: Vec<T>,
}
impl<T: FloatT> SampledSchurWorkspace<T> {
    /// Allocate NT Gram storage for a validated sampled block.
    pub fn new(b: &SampledBlock<T>) -> Self {
        // Compare complete basis vectors at the working precision. Reuse only
        // exact duplicates; weights and canonical primitive indices stay intact.
        let basis = |k: usize| &b.basis[k * b.basis_rows..(k + 1) * b.basis_rows];
        let mut order: Vec<usize> = (0..b.basis_cols).collect();
        order.sort_by(|&i, &j| basis(i).partial_cmp(basis(j)).unwrap());
        let mut unique = Vec::new();
        let mut map = vec![0; b.basis_cols];
        for k in order {
            if unique.last().map_or(true, |&j| basis(k) != basis(j)) {
                unique.push(k);
            }
            map[k] = unique.len() - 1;
        }
        // Preserve the existing layout on the usual all-distinct input.
        if unique.len() == b.basis_cols {
            for k in 0..b.basis_cols {
                unique[k] = k;
                map[k] = k;
            }
        }
        let count = unique.len();
        let rank = b.dim * count;
        let ub = (count != b.basis_cols).then(|| {
            let h = b.basis_rows;
            unique
                .iter()
                .flat_map(|&original| b.basis[original * h..(original + 1) * h].iter().copied())
                .collect()
        });
        let mut pairs = Vec::with_capacity(b.weights.len());
        for s in 0..b.dim {
            for r in 0..=s {
                for &k in &map {
                    pairs.push((r * count + k, s * count + k));
                }
            }
        }
        let v_cache = ResidueCache::default();
        // Both actions encode the same V. The adjoint generally needs more
        // primes; forward products can reuse that prefix when their prime
        // widths agree. Keep separate caches for incompatible dimensions.
        let adjoint_cache = if ResidueCache::same_prime_width(b.side(), rank) {
            v_cache.clone()
        } else {
            ResidueCache::default()
        };
        Self {
            ub,
            v: Matrix::zeros((b.side(), 0)),
            gram: vec![
                T::zero();
                if T::IS_MPFR {
                    triangular_number(rank)
                } else {
                    rank * rank
                }
            ],
            gram_shifts: vec![0; triangular_number(rank)],
            pairs,
            dim: b.dim,
            side: b.side(),
            count,
            plan_threads: 0,
            gemm_tile: 0,
            syrk_tile: 0,
            v_cache,
            adjoint_cache,
            ub_cache: ResidueCache::default(),
            packed_rhs: Vec::new(),
            quadratic: Vec::new(),
        }
    }
    /// True when every entry of the cached transformed basis `V = Rinv * U` is finite.
    pub(crate) fn v_is_finite(&self) -> bool {
        self.v.data().iter().all(|v| v.is_finite())
    }
    /// The Gram contribution buffer length for the rank-sharded exchange
    /// (packed upper triangle only; `gram_shifts` are exchanged separately as
    /// compact `i64`s only when nonzero).
    pub(crate) fn gram_len(&self) -> usize {
        triangular_number(self.dim * self.count)
    }
    /// Store the upper Gram triangle, column by column.
    pub(crate) fn pack_gram(&self, out: &mut [T]) {
        let n = self.dim * self.count;
        let tri = triangular_number(n);
        if T::IS_MPFR {
            out[..tri].copy_from_slice(&self.gram);
        } else {
            for j in 0..n {
                let lo = triangular_number(j);
                out[lo..lo + j + 1].copy_from_slice(&self.gram[j * n..j * n + j + 1]);
            }
        }
    }
    /// Republish a gathered upper triangle (`pack_gram` layout).
    pub(crate) fn set_gram(&mut self, data: &[T]) {
        let n = self.dim * self.count;
        let tri = triangular_number(n);
        if T::IS_MPFR {
            self.gram.copy_from_slice(&data[..tri]);
        } else {
            let mut p = 0;
            for j in 0..n {
                self.gram[j * n..j * n + j + 1].copy_from_slice(&data[p..p + j + 1]);
                p += j + 1;
            }
        }
    }
    /// True when any packed upper-triangle entry carries a nonzero exponent shift.
    pub(crate) fn has_nonzero_gram_shifts(&self) -> bool {
        self.gram_shifts.iter().any(|&sh| sh != 0)
    }
    /// Zero all `gram_shifts` (fast path when no rank recorded an extreme shift).
    pub(crate) fn clear_gram_shifts(&mut self) {
        self.gram_shifts.fill(0);
    }
    /// Pack per-entry `gram_shifts` into a compact `i64` slice.
    pub(crate) fn pack_gram_shifts(&self, out: &mut [i64]) {
        out.copy_from_slice(&self.gram_shifts);
    }
    /// Republish gathered per-entry `gram_shifts`.
    pub(crate) fn set_gram_shifts(&mut self, data: &[i64]) {
        self.gram_shifts.copy_from_slice(data);
    }
    // Dimensions are fixed by construction; only the current pool width changes.
    pub(crate) fn configure_parallel(&mut self, workers: usize) -> u128 {
        let (side, rank) = (self.side, self.dim * self.count);
        let h = side / self.dim.max(1);
        let words = T::precision_bits().div_ceil(64) as u128;
        // The structured update costs side·count·h per block, dim blocks total.
        let gemm = side as u128 * rank as u128 * h as u128 * words * words;
        let syrk = side as u128 * rank as u128 * (rank + 1) as u128 / 2 * words * words;
        if self.plan_threads != workers {
            self.plan_threads = workers;
            let block_work = gemm / self.dim.max(1) as u128;
            let lanes = workers
                .min(self.count)
                .min((block_work / 4096).min(usize::MAX as u128) as usize);
            self.gemm_tile = if lanes > 1 {
                self.count.div_ceil(lanes)
            } else {
                0
            };
            let lanes = workers
                .min(rank)
                .min((syrk / 4096).min(usize::MAX as u128) as usize);
            self.syrk_tile = if lanes > 1 { rank.div_ceil(lanes) } else { 0 };
        }
        gemm + syrk
    }
    pub(crate) fn has_parallel_columns(&self) -> bool {
        T::IS_MPFR && (self.gemm_tile > 0 || self.syrk_tile > 0)
    }
    /// Update the NT Gram from the inverse scaling factor for this block.
    pub(crate) fn update_with_pool(
        &mut self,
        b: &SampledBlock<T>,
        rinv: &Matrix<T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        assert_eq!(rinv.size(), (b.side(), b.side()));
        assert_eq!(self.side, b.side());
        assert_eq!(self.pairs.len(), b.column_count());
        if b.basis_cols == 0 {
            return;
        }
        if let Some(pool) = pool {
            self.configure_parallel(pool.current_num_threads());
        }
        if self.v.ncols() == 0 {
            self.v.resize((self.side, self.dim * self.count));
        }
        // `self.v` is about to be overwritten for a new IPM scaling; drop stale
        // residue encodings immediately instead of retaining up to 4 old iterations.
        // (`ub_cache` stays intact because the basis `ub` is constant across the solve.)
        self.v_cache.clear();
        if !self.adjoint_cache.ptr_eq(&self.v_cache) {
            self.adjoint_cache.clear();
        }
        let ub = self.ub.as_deref().unwrap_or(&b.basis);
        let (h, count) = (b.basis_rows, self.count);
        sampled_basis_product(
            &mut self.v,
            rinv,
            ub,
            h,
            count,
            self.dim,
            pool,
            self.gemm_tile,
            &mut self.ub_cache,
        );
        self.gram_shifts.fill(0);
        let nrows = self.v.nrows();
        let ncols = self.v.ncols();
        let hi_safe = T::max_value().sqrt().scale_pow2(-16);
        let lo_safe = T::min_positive_value().sqrt().scale_pow2(16);
        let mut all_v_finite = true;
        let mut any_extreme_v = false;
        for &x in self.v.data() {
            if !x.is_finite() {
                all_v_finite = false;
                break;
            }
            let ax = x.abs();
            if ax > T::zero() && (ax > hi_safe || ax < lo_safe) {
                any_extreme_v = true;
            }
        }
        if T::IS_MPFR
            && all_v_finite
            && !any_extreme_v
            && self.side >= 12
            && self.dim * self.count >= 16
            && T::xgemm_upper_exact(
                b'T',
                b'N',
                ncols,
                ncols,
                nrows,
                self.v.data(),
                nrows,
                self.v.data(),
                nrows,
                &mut self.gram,
                pool,
                Some(&mut self.adjoint_cache),
            )
        {
            return;
        }
        if all_v_finite && !any_extreme_v {
            sampled_gram(&mut self.gram, &self.v, pool, self.syrk_tile);
        }
        let need_exact_gram = !all_v_finite
            || any_extreme_v
            || if T::IS_MPFR {
                self.gram.iter().any(|v| !v.is_finite())
            } else {
                (0..ncols).any(|j| (0..=j).any(|i| !self.gram[j * ncols + i].is_finite()))
            };
        if need_exact_gram {
            // Exact per-entry shifted dot product on extreme, nonfinite, or
            // overflowed Gram blocks: overwrites every entry (never leaving
            // stale Gram values), preserves finite column pairs even when
            // another column is nonfinite, and factors out exact power-of-two
            // shifts when a Gram entry exceeds the working exponent range.
            let vdata = self.v.data();
            for j in 0..ncols {
                let col_j = &vdata[j * nrows..(j + 1) * nrows];
                let tri_j = triangular_number(j);
                for i in 0..=j {
                    let col_i = &vdata[i * nrows..(i + 1) * nrows];
                    let (val, shift) = T::dot_slices_shifted_parts(col_i, col_j);
                    if T::IS_MPFR {
                        self.gram[tri_j + i] = val;
                    } else {
                        self.gram[j * ncols + i] = val;
                    }
                    self.gram_shifts[tri_j + i] = shift;
                }
            }
        }
    }
    /// A' H^-1 b from U = Rinv * mat(b) * Rinv'. The transformed
    /// columns V = Rinv * B are already current from the Schur update.
    pub(crate) fn inverse_adjoint(&mut self, b: &SampledBlock<T>, u: &Matrix<T>, out: &mut [T]) {
        let hi_tri = T::max_value().cbrt().scale_pow2(-8);
        let lo_tri = T::min_positive_value().cbrt().scale_pow2(8);
        let is_extreme = |x: T| {
            let ax = x.abs();
            ax.is_finite() && ax > T::zero() && (ax > hi_tri || ax < lo_tri)
        };
        let all_vu_finite = self.v.data().iter().all(|v| v.is_finite())
            && u.data().iter().all(|v| v.is_finite());
        let any_extreme_vu = all_vu_finite
            && (self.v.data().iter().any(|&v| is_extreme(v))
                || u.data().iter().any(|&v| is_extreme(v)));
        if !any_extreme_vu
            && self.side >= 12
            && self.dim * self.count >= 16
            && T::precision_bits() >= 256
        {
            // Pack U without svec rounding. Scalar quadratics use scale 2
            // off the diagonal; bilinear forms expand the symmetric matrix.
            self.packed_rhs.clear();
            for j in 0..self.side {
                self.packed_rhs
                    .extend_from_slice(&u.data()[j * self.side..j * self.side + j + 1]);
            }
            if self.dim > 1
                && T::xsymmetric_bilinear_exact(
                    self.side,
                    self.dim * self.count,
                    self.v.data(),
                    &self.packed_rhs,
                    &self.pairs,
                    out,
                    &mut self.adjoint_cache,
                )
            {
                for (dst, &weight) in out.iter_mut().zip(&b.weights) {
                    *dst = weight * *dst;
                }
                return;
            }
            if self.dim == 1 {
                // All-distinct columns retain canonical order; only compacted
                // bases need an intermediate vector and indexed projection.
                let direct = self.count == self.pairs.len();
                let values = if direct {
                    &mut *out
                } else {
                    self.quadratic
                        .resize(self.pairs.len().max(self.count), T::zero());
                    &mut self.quadratic
                };
                if T::xsvec_quadratic_exact(
                    self.side,
                    self.count,
                    self.v.data(),
                    false,
                    &self.packed_rhs,
                    T::from_u8(2).unwrap(),
                    None,
                    values,
                    Some(&mut self.adjoint_cache),
                ) {
                    if direct {
                        for (dst, &weight) in out.iter_mut().zip(&b.weights) {
                            *dst = weight * *dst;
                        }
                    } else {
                        for ((dst, &(a, _)), &weight) in
                            out.iter_mut().zip(&self.pairs).zip(&b.weights)
                        {
                            *dst = weight * self.quadratic[a];
                        }
                    }
                    return;
                }
            }
        }
        // U is exactly symmetric (the congruence mirrors its triangle).
        // Reading Uᵀ gives contiguous dot operands at the same term order.
        let n = self.side;
        if any_extreme_vu {
            // Exact single-rounded bilinear accumulation `V_aᵀ U V_c` with zero
            // intermediate rounding, overflow, or underflow across both f64 and MPFR.
            for ((value, &(a, c)), &weight) in out.iter_mut().zip(&self.pairs).zip(&b.weights) {
                if weight.is_zero() {
                    *value = T::zero();
                    continue;
                }
                let va = &self.v.data()[a * n..(a + 1) * n];
                let vc = &self.v.data()[c * n..(c + 1) * n];
                let (dv, sh) = T::exact_bilinear_shifted_parts(va, u.data(), vc);
                *value = crate::solver::default::mul_scaled_4_shifted(
                    weight,
                    dv,
                    T::one(),
                    T::one(),
                    sh,
                );
            }
            return;
        }
        with_product(self.v.size(), |product| {
            product.mul(&u.t(), &self.v, T::one(), T::zero());
            // Precompute O(n² + n*rank) cancellation upper bounds so any
            // severe intermediate rounding / sign reversal in `Uᵀ V` or
            // `v_aᵀ (U v_c)` (as well as nonfinite / subnormal outputs)
            // transparently retries with exact `exact_bilinear_shifted_parts`.
            let rank = self.v.ncols();
            let mut u_row_l1 = vec![T::zero(); n];
            let udata = u.data();
            for j in 0..n {
                let u_col = &udata[j * n..(j + 1) * n];
                for i in 0..n {
                    u_row_l1[i] += u_col[i].abs();
                }
            }
            let vdata = self.v.data();
            let mut v_col_inf = vec![T::zero(); rank];
            let mut va_u_bound = vec![T::zero(); rank];
            for col in 0..rank {
                let vc = &vdata[col * n..(col + 1) * n];
                let mut mx = T::zero();
                let mut bd = T::zero();
                for i in 0..n {
                    let av = vc[i].abs();
                    if av > mx {
                        mx = av;
                    }
                    bd += av * u_row_l1[i];
                }
                v_col_inf[col] = mx;
                va_u_bound[col] = bd;
            }
            let n_bits = (usize::BITS - n.max(1).leading_zeros()) as i64;
            let err_shift = (n_bits + 6 - (T::precision_bits() as i64 / 2)).min(-2);
            let min_normal = T::min_positive_value().scale_pow2(4);
            for ((value, &(a, c)), &weight) in out.iter_mut().zip(&self.pairs).zip(&b.weights) {
                let va = &vdata[a * n..(a + 1) * n];
                let pc = &product.data()[c * n..(c + 1) * n];
                let dot = T::dot_slices(va, pc);
                let mut res = weight * dot;
                let m_bound = va_u_bound[a] * v_col_inf[c];
                let cancelled = !m_bound.is_finite()
                    || (m_bound > T::zero() && dot.abs() <= m_bound.scale_pow2(err_shift));
                if all_vu_finite
                    && weight.is_finite()
                    && !weight.is_zero()
                    && (!res.is_finite()
                        || cancelled
                        || (res.abs() < min_normal && !dot.is_zero()))
                {
                    let vc = &vdata[c * n..(c + 1) * n];
                    let (dv, sh) = T::exact_bilinear_shifted_parts(va, udata, vc);
                    res = crate::solver::default::mul_scaled_4_shifted(
                        weight,
                        dv,
                        T::one(),
                        T::one(),
                        sh,
                    );
                }
                *value = res;
            }
        });
    }

    /// Rinv * mat(A*x) * Rinv' = V*C(x)*V'. Assemble C by its exact
    /// canonical pairs; duplicate basis columns and signed weights are retained.
    pub(crate) fn inverse_forward(&mut self, b: &SampledBlock<T>, x: &[T], out: &mut Matrix<T>) {
        let n = self.side;
        let half = T::from_f64(0.5).unwrap();
        let max_safe = T::max_value().cbrt().scale_pow2(-8);
        let min_safe = T::min_positive_value().cbrt().scale_pow2(8);
        let (v, pairs, v_cache) = (&self.v, &self.pairs, &mut self.v_cache);
        let all_inputs_finite = v.data().iter().all(|val| val.is_finite())
            && b.weights.iter().all(|val| val.is_finite())
            && x[b.column_start..b.column_start + pairs.len()]
                .iter()
                .all(|val| val.is_finite());
        let any_v_extreme = all_inputs_finite
            && v.data().iter().any(|&val| {
                let av = val.abs();
                av > T::zero() && (av > max_safe || av < min_safe)
            });
        let any_wx_unsafe = all_inputs_finite
            && pairs.iter().enumerate().any(|(p, &(a, c))| {
                let wp = b.weights[p];
                let xp = x[b.column_start + p];
                if wp.is_zero() || xp.is_zero() {
                    return false;
                }
                let mut w = wp * xp;
                if a != c {
                    w *= half;
                }
                let aw = w.abs();
                !w.is_finite() || aw > max_safe || aw < min_safe
            });
        if any_v_extreme || any_wx_unsafe {
            inverse_forward_exact(v, pairs, b, x, out);
            return;
        }
        with_product(v.size(), |product| {
            if self.dim == 1 && pairs.len() == v.ncols() {
                // Fast diagonal-only path: every column of `product` is overwritten
                // directly without zeroing or FMA chains.
                let vdata = v.data();
                let pdata = product.data_mut();
                for (p, &(a, _)) in pairs.iter().enumerate() {
                    let src = &vdata[a * n..(a + 1) * n];
                    let dst = &mut pdata[a * n..(a + 1) * n];
                    let w = b.weights[p] * x[b.column_start + p];
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = w * s;
                    }
                }
            } else {
                product.data_mut().fill(T::zero());
                let vdata = v.data();
                let pdata = product.data_mut();
                #[cfg(target_arch = "x86_64")]
                let used_avx2 = if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
                    && crate::algebra::has_avx2_fma()
                {
                    #[target_feature(enable = "avx2,fma")]
                    unsafe fn axpy_f64(dst: &mut [f64], src: &[f64], w: f64) {
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = w.mul_add(s, *d);
                        }
                    }
                    // SAFETY: `T == f64` checked by TypeId and CPU supports AVX2+FMA.
                    let pf = unsafe {
                        std::slice::from_raw_parts_mut(
                            pdata.as_mut_ptr().cast::<f64>(),
                            pdata.len(),
                        )
                    };
                    let vf = unsafe {
                        std::slice::from_raw_parts(vdata.as_ptr().cast::<f64>(), vdata.len())
                    };
                    for (p, &(a, c)) in pairs.iter().enumerate() {
                        let mut w = b.weights[p] * x[b.column_start + p];
                        if a != c {
                            w *= half;
                        }
                        let wf = unsafe { *(&w as *const T as *const f64) };
                        unsafe {
                            axpy_f64(&mut pf[c * n..(c + 1) * n], &vf[a * n..(a + 1) * n], wf);
                            if a != c {
                                axpy_f64(&mut pf[a * n..(a + 1) * n], &vf[c * n..(c + 1) * n], wf);
                            }
                        }
                    }
                    true
                } else {
                    false
                };
                #[cfg(not(target_arch = "x86_64"))]
                let used_avx2 = false;
                if !used_avx2 {
                    let axpy = |dst: &mut [T], src: &[T], w: T| {
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = crate::algebra::fast_fma(w, s, *d);
                        }
                    };
                    for (p, &(a, c)) in pairs.iter().enumerate() {
                        let mut w = b.weights[p] * x[b.column_start + p];
                        if a != c {
                            w *= half;
                        }
                        axpy(
                            &mut pdata[c * n..(c + 1) * n],
                            &vdata[a * n..(a + 1) * n],
                            w,
                        );
                        if a != c {
                            axpy(
                                &mut pdata[a * n..(a + 1) * n],
                                &vdata[c * n..(c + 1) * n],
                                w,
                            );
                        }
                    }
                }
            }
            pooled_gemm_sym_cached(out, &*product, &v.t(), None, Some(v_cache));
        });
        if all_inputs_finite && !out.data().iter().all(|val| val.is_finite()) {
            inverse_forward_exact(v, pairs, b, x, out);
        }
    }

    /// Schur entry for zero-based canonical primitive indices in this block.
    pub fn entry(&self, b: &SampledBlock<T>, p: usize, q: usize) -> T {
        let (a, c) = self.pairs[p];
        let (d, e) = self.pairs[q];
        let k_and_s = |i: usize, j: usize| -> (T, i64) {
            let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
            let tri = triangular_number(hi) + lo;
            if T::IS_MPFR {
                (self.gram[tri], self.gram_shifts[tri])
            } else {
                let n = self.dim * self.count;
                (self.gram[hi * n + lo], self.gram_shifts[tri])
            }
        };
        let (wp, wq) = (b.weights[p], b.weights[q]);
        let (kad, sad) = k_and_s(a, d);
        let (kce, sce) = k_and_s(c, e);
        if a == c || d == e {
            return crate::solver::default::mul_scaled_4_shifted(
                wp,
                wq,
                kad,
                kce,
                sad.saturating_add(sce),
            );
        }
        let (kae, sae) = k_and_s(a, e);
        let (kcd, scd) = k_and_s(c, d);
        crate::solver::default::half_sum_mul4_shifted2(
            wp,
            wq,
            kad,
            kce,
            sad.saturating_add(sce),
            kae,
            kcd,
            sae.saturating_add(scd),
        )
    }
}

#[cold]
#[inline(never)]
fn normalize_mant_exp<T: FloatT>(val: T) -> Option<(T, i64)> {
    if val.is_zero() || !val.is_finite() {
        return None;
    }
    let (_, e) = val.frexp_f64()?;
    // Split `-e` in two halves so binary64 subnormals (`e <= -1022`) normalize
    // cleanly without `2.0f64.powi(1024) = Inf`.
    let neg_e = -e;
    let h1 = neg_e / 2;
    let h2 = neg_e - h1;
    Some((val.scale_pow2(h1).scale_pow2(h2), e))
}

#[cold]
#[inline(never)]
fn sum_shifted_terms<T: FloatT>(terms: &mut Vec<(T, i64)>) -> T {
    if terms.is_empty() {
        return T::zero();
    }
    let half_max: i64 = if T::IS_MPFR { 1 << 28 } else { 500 };
    let safe_lo: i64 = if T::IS_MPFR { -(1 << 28) } else { -500 };
    let min_delta = safe_lo.saturating_mul(2);
    let mut u = Vec::new();
    let mut v = Vec::new();
    let mut rest = Vec::new();
    loop {
        if terms.is_empty() {
            return T::zero();
        }
        let max_e = terms.iter().map(|&(_, e)| e).max().unwrap();
        let center = max_e.saturating_sub(half_max);
        u.clear();
        v.clear();
        rest.clear();
        for &(m, e) in terms.iter() {
            let d = e.saturating_sub(center);
            if d >= min_delta {
                let d1 = d / 2;
                let d2 = d - d1;
                u.push(m.scale_pow2(d1));
                v.push(T::one().scale_pow2(d2));
            } else {
                rest.push((m, e));
            }
        }
        let (dv, sh) = T::dot_slices_shifted_parts(&u, &v);
        if rest.is_empty() {
            return crate::solver::default::mul_scaled_4_shifted(
                dv,
                T::one(),
                T::one(),
                T::one(),
                center.saturating_add(sh),
            );
        }
        if let Some((dm, de)) = normalize_mant_exp(dv) {
            let top_e = center.saturating_add(sh).saturating_add(de);
            let rest_max = rest.iter().map(|&(_, e)| e).max().unwrap();
            if top_e.saturating_sub(rest_max) > (T::precision_bits() as i64) + 64 {
                return crate::solver::default::mul_scaled_4_shifted(
                    dv,
                    T::one(),
                    T::one(),
                    T::one(),
                    center.saturating_add(sh),
                );
            }
            rest.push((dm, top_e));
        }
        std::mem::swap(terms, &mut rest);
    }
}

/// Exponent-separated evaluation of `out = V * C(x) * Vᵀ` so extreme `(w, x, V)`
/// scales never overflow or underflow intermediate `w * x * V` products before
/// contracting with the second `V` factor.
#[cold]
#[inline(never)]
fn inverse_forward_exact<T: FloatT>(
    v: &Matrix<T>,
    pairs: &[(usize, usize)],
    b: &SampledBlock<T>,
    x: &[T],
    out: &mut Matrix<T>,
) {
    let n = v.nrows();
    let vdata = v.data();
    let v_parts: Vec<Option<(T, i64)>> = vdata.iter().map(|&val| normalize_mant_exp(val)).collect();
    let wx_parts: Vec<Option<(usize, usize, T, T, i64)>> = pairs
        .iter()
        .enumerate()
        .map(|(p, &(a, c))| {
            let (mw, ew) = normalize_mant_exp(b.weights[p])?;
            let (mx, ex) = normalize_mant_exp(x[b.column_start + p])?;
            let e_sc = if a != c { -1 } else { 0 };
            Some((a, c, mw, mx, ew.saturating_add(ex).saturating_add(e_sc)))
        })
        .collect();
    let mut terms: Vec<(T, i64)> = Vec::with_capacity(pairs.len().saturating_mul(2));
    for j in 0..n {
        for i in 0..=j {
            terms.clear();
            for &(a, c, mw, mx, e_wx) in wx_parts.iter().flatten() {
                if let (Some((mva, eva)), Some((mvc, evc))) =
                    (v_parts[a * n + i], v_parts[c * n + j])
                {
                    let mant = crate::solver::default::mul_scaled_4(mw, mx, mva, mvc);
                    let exp = e_wx.saturating_add(eva).saturating_add(evc);
                    terms.push((mant, exp));
                }
                if a != c {
                    if let (Some((mvc, evc)), Some((mva, eva))) =
                        (v_parts[c * n + i], v_parts[a * n + j])
                    {
                        let mant = crate::solver::default::mul_scaled_4(mw, mx, mvc, mva);
                        let exp = e_wx.saturating_add(evc).saturating_add(eva);
                        terms.push((mant, exp));
                    }
                }
            }
            let val = sum_shifted_terms(&mut terms);
            out[(i, j)] = val;
            if i != j {
                out[(j, i)] = val;
            }
        }
    }
}

fn sampled_gram<T: FloatT>(
    gram: &mut [T],
    v: &Matrix<T>,
    pool: Option<&rayon::ThreadPool>,
    tile: usize,
) {
    if let Some(pool) = pool {
        T::xsyrk_pool(
            b'U',
            b'T',
            v.ncols().try_into().unwrap(),
            v.nrows().try_into().unwrap(),
            T::one(),
            v.data(),
            v.nrows().try_into().unwrap(),
            T::zero(),
            gram,
            v.ncols().try_into().unwrap(),
            pool,
            tile,
        );
    } else {
        T::xsyrk(
            b'U',
            b'T',
            v.ncols().try_into().unwrap(),
            v.nrows().try_into().unwrap(),
            T::one(),
            v.data(),
            v.nrows().try_into().unwrap(),
            T::zero(),
            gram,
            v.ncols().try_into().unwrap(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn sampled_basis_product<T: FloatT>(
    out: &mut Matrix<T>,
    rinv: &Matrix<T>,
    ub: &[T],
    h: usize,
    count: usize,
    dim: usize,
    pool: Option<&rayon::ThreadPool>,
    tile: usize,
    ub_cache: &mut ResidueCache,
) {
    let side = rinv.nrows();
    let (side32, h32, count32) = (
        i32::try_from(side).unwrap(),
        i32::try_from(h).unwrap(),
        i32::try_from(count).unwrap(),
    );
    // Block-diagonal structure: V[:, r·count..) = Rinv[:, r·h..) · ub.
    // Reuse `ub_cache` across all `dim` blocks and across iterations for MPFR RNS.
    let vcols = out.data_mut();
    for r in 0..dim {
        let a = &rinv.data()[r * h * side..(r + 1) * h * side];
        let ccols = &mut vcols[r * count * side..(r + 1) * count * side];
        if T::xgemm_exact(
            b'N',
            b'N',
            side,
            count,
            h,
            a,
            side,
            ub,
            h,
            ccols,
            pool,
            Some(ub_cache),
        ) {
            continue;
        }
        match pool {
            Some(pool) => T::xgemm_pool(
                b'N',
                b'N',
                side32,
                count32,
                h32,
                T::one(),
                a,
                side32,
                ub,
                h32,
                T::zero(),
                ccols,
                side32,
                pool,
                tile,
            ),
            None => T::xgemm(
                b'N',
                b'N',
                side32,
                count32,
                h32,
                T::one(),
                a,
                side32,
                ub,
                h32,
                T::zero(),
                ccols,
                side32,
            ),
        }
    }
}
