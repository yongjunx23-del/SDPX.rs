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
    /// The Gram contribution buffer for the rank-sharded exchange.
    /// Length of the packed upper Gram triangle (the only part ever read).
    pub(crate) fn gram_len(&self) -> usize {
        triangular_number(self.dim * self.count)
    }
    /// Store the upper Gram triangle, column by column.
    pub(crate) fn pack_gram(&self, out: &mut [T]) {
        if T::IS_MPFR {
            out.copy_from_slice(&self.gram);
            return;
        }
        let n = self.dim * self.count;
        for j in 0..n {
            let lo = triangular_number(j);
            out[lo..lo + j + 1].copy_from_slice(&self.gram[j * n..j * n + j + 1]);
        }
    }
    /// Republish a gathered upper triangle (`pack_gram` layout).
    pub(crate) fn set_gram(&mut self, data: &[T]) {
        if T::IS_MPFR {
            self.gram.copy_from_slice(data);
            return;
        }
        let n = self.dim * self.count;
        let mut p = 0;
        for j in 0..n {
            self.gram[j * n..j * n + j + 1].copy_from_slice(&data[p..p + j + 1]);
            p += j + 1;
        }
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
        if T::IS_MPFR
            && self.side >= 12
            && self.dim * self.count >= 16
            && T::xgemm_upper_exact(
                b'T',
                b'N',
                self.v.ncols(),
                self.v.ncols(),
                self.v.nrows(),
                self.v.data(),
                self.v.nrows(),
                self.v.data(),
                self.v.nrows(),
                &mut self.gram,
                pool,
                Some(&mut self.adjoint_cache),
            )
        {
            return;
        }
        sampled_gram(&mut self.gram, &self.v, pool, self.syrk_tile);
    }
    /// A' H^-1 b from U = Rinv * mat(b) * Rinv'. The transformed
    /// columns V = Rinv * B are already current from the Schur update.
    pub(crate) fn inverse_adjoint(&mut self, b: &SampledBlock<T>, u: &Matrix<T>, out: &mut [T]) {
        if self.side >= 12 && self.dim * self.count >= 16 && T::precision_bits() >= 256 {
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
        with_product(self.v.size(), |product| {
            product.mul(&u.t(), &self.v, T::one(), T::zero());
            for ((value, &(a, c)), &weight) in out.iter_mut().zip(&self.pairs).zip(&b.weights) {
                *value = weight
                    * T::dot_fma(
                        (0..n).map(|i| (&self.v.data()[i + a * n], &product.data()[i + c * n])),
                    );
            }
        });
    }

    /// Rinv * mat(A*x) * Rinv' = V*C(x)*V'. Assemble C by its exact
    /// canonical pairs; duplicate basis columns and signed weights are retained.
    pub(crate) fn inverse_forward(&mut self, b: &SampledBlock<T>, x: &[T], out: &mut Matrix<T>) {
        let n = self.side;
        let half = T::from_f64(0.5).unwrap();
        let (v, pairs, v_cache) = (&self.v, &self.pairs, &mut self.v_cache);
        with_product(v.size(), |product| {
            if self.dim == 1 && pairs.len() == v.ncols() {
                // Fast diagonal-only path: every column of `product` is overwritten
                // directly without zeroing or FMA chains.
                let vdata = v.data();
                let pdata = product.data_mut();
                for (p, &(a, _)) in pairs.iter().enumerate() {
                    let w = b.weights[p] * x[b.column_start + p];
                    let src = &vdata[a * n..(a + 1) * n];
                    let dst = &mut pdata[a * n..(a + 1) * n];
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
    }

    /// Schur entry for zero-based canonical primitive indices in this block.
    pub fn entry(&self, b: &SampledBlock<T>, p: usize, q: usize) -> T {
        let (a, c) = self.pairs[p];
        let (d, e) = self.pairs[q];
        let k = |i: usize, j: usize| {
            let col = j.max(i);
            let offset = if T::IS_MPFR {
                triangular_number(col)
            } else {
                col * self.dim * self.count
            };
            self.gram[offset + i.min(j)]
        };
        if a == c || d == e {
            let v = k(a, d) * k(c, e);
            return b.weights[p] * b.weights[q] * v;
        }
        (b.weights[p] * b.weights[q] * (k(a, d) * k(c, e) + k(a, e) * k(c, d))).scale_pow2(-1)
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
