use super::*;
use crate::algebra::*;

// ------------------------------------
// Positive Semidefinite Cone (Scaled triangular form)
// ------------------------------------

pub struct PSDConeData<T> {
    λ: Vec<T>,
    Λisqrt: Vec<T>,
    pub(crate) R: Matrix<T>,
    Rinv: Matrix<T>,
    // Per-iteration RNS residue caches for R and Rinv (invalidated in
    // `update_scaling` / `set_identity_scaling`; zero cost for binary64).
    r_cache: ResidueCache,
    rinv_cache: ResidueCache,
    // G = R R^T, with an authoritative upper triangle. The p-by-p
    // Hessian is generated only into an augmented KKT caller's packed block.
    G: Matrix<T>,
    // W⁻ᵀc = λ \ ds of the latest combined offset c = Wᵀ(λ \ ds), and
    // whether `step_length` bounds a KKT direction from it.
    offset: Vec<T>,
    use_offset: bool,
    // W·Δz of the direction the KKT system just solved, when its solver
    // formed it (`KKTSolver::scaled_preimage`); the next bound consumes it.
    scaled_dz: Vec<T>,
    has_scaled_dz: bool,
}

impl<T> PSDConeData<T>
where
    T: FloatT,
{
    pub fn new(n: usize) -> Self {
        Self {
            λ: vec![T::zero(); n],
            Λisqrt: vec![T::zero(); n],
            R: Matrix::zeros((n, n)),
            Rinv: Matrix::zeros((n, n)),
            r_cache: ResidueCache::default(),
            rinv_cache: ResidueCache::default(),
            G: Matrix::zeros((n, n)),
            offset: Vec::new(),
            use_offset: false,
            scaled_dz: Vec::new(),
            has_scaled_dz: false,
        }
    }
}

// Scratch of one cone call. Every buffer is written before it is read within
// a call, and only R, Rinv, G and λ persist between calls, so each worker
// thread keeps one set for all the cones it serves instead of one per cone.
struct PsdWork<T> {
    n: usize,
    chol1: CholeskyEngine<T>,
    // Larger second factors use mat2 until L2' * L1 consumes them.
    chol2: CholeskyEngine<T>,
    // Scaling consumes Vt before other cone calls reuse it as their third
    // matrix; the next factorization overwrites every entry.
    svd: SVDEngine<T>,
    eig: EigEngine<T>,
    mat1: Matrix<T>,
    mat2: Matrix<T>,
    vector: Vec<T>,
    // Allocated only when dz/ds bounds actually run on two workers.
    second: Option<Box<StepWorkspace<T>>>,
}

struct StepWorkspace<T> {
    eig: EigEngine<T>,
    mat1: Matrix<T>,
    mat2: Matrix<T>,
    mat3: Matrix<T>,
    vector: Vec<T>,
}
impl<T: FloatT> StepWorkspace<T> {
    fn new(n: usize) -> Self {
        Self {
            eig: EigEngine::new(n),
            mat1: Matrix::zeros((n, n)),
            mat2: Matrix::zeros((n, n)),
            mat3: Matrix::zeros((n, n)),
            vector: vec![T::zero(); triangular_number(n)],
        }
    }
}

impl<T: FloatT> PsdWork<T> {
    fn new(n: usize) -> Self {
        Self {
            n,
            chol1: CholeskyEngine::new(n),
            chol2: CholeskyEngine::new(if n <= 3 { n } else { 0 }),
            svd: SVDEngine::new_right((n, n)),
            eig: EigEngine::new(n),
            mat1: Matrix::zeros((n, n)),
            mat2: Matrix::zeros((n, n)),
            vector: vec![T::zero(); triangular_number(n)],
            second: None,
        }
    }
}

/// Run `f` with this thread's scratch for a cone of order `n`. A set serves
/// only its own order, so the Cholesky factors' upper triangles start at zero
/// exactly as in a newly constructed cone. Keep recent orders in both
/// binary64 and MPFR, using the scalar size in the workspace estimate.
fn with_work<T: FloatT, R>(n: usize, f: impl FnOnce(&mut PsdWork<T>) -> R) -> R {
    crate::algebra::scratch::with_scratch(|sets: &mut Vec<PsdWork<T>>| {
        match sets.iter().position(|w| w.n == n) {
            Some(0) => {}
            Some(i) => sets[..=i].rotate_right(1),
            None => {
                sets.insert(0, PsdWork::new(n));
                let threads = crate::algebra::active_pool_threads();
                let work_bytes = if T::IS_MPFR {
                    ((384usize << 20) / threads).clamp(3 << 20, WORK_BYTES_MPFR)
                } else {
                    ((256usize << 20) / threads).clamp(2 << 20, WORK_BYTES)
                };
                let budget = work_bytes / std::mem::size_of::<T>();
                // Most recent first; the current set is always kept.
                // Each `PsdWork` retains ~10 n² scalars across chol/svd/eig/mat buffers.
                let mut used = 0;
                let keep = sets
                    .iter()
                    .position(|w| {
                        used += 10 * w.n * w.n;
                        used > budget
                    })
                    .map_or(sets.len(), |i| i.max(1));
                sets.truncate(keep);
            }
        }
        f(&mut sets[0])
    })
}

/// Estimated bytes of dense cone scratch retained per thread and scalar type.
/// Wide-precision mixed-correlator problems hold 8–15 distinct cone orders whose
/// combined working set is ~20–35 MiB/thread; keeping them resident avoids
/// continuous multi-MB mmap/munmap page-fault churn across iterations.
const WORK_BYTES: usize = 16 << 20;
const WORK_BYTES_MPFR: usize = 24 << 20;

pub struct PSDTriangleCone<T> {
    pub(crate) n: usize,                  // matrix dimension, i.e. matrix is n × n
    numel: usize, // total number of elements in (lower triangle of) the matrix
    pub(crate) data: Box<PSDConeData<T>>, // Boxed so that the SupportedCone::PSDTriangleCone variant stays small
    /// Step lengths only test whether `αmax` is admissible (binary64).
    pub(crate) admit: bool,
}

impl<T> PSDTriangleCone<T>
where
    T: FloatT,
{
    pub fn new(n: usize) -> Self {
        // n >= 0 guaranteed by type limit
        Self {
            n,
            numel: triangular_number(n),
            data: Box::new(PSDConeData::<T>::new(n)),
            admit: false,
        }
    }

    pub(crate) fn scaling_R(&self) -> &Matrix<T> {
        &self.data.R
    }

    /// Verify strict primal-dual interior membership (`s ≻ 0` and `z ≻ 0`) via
    /// Cholesky factorization alone, avoiding the full Golub-Kahan SVD and NT
    /// scaling construction needed only during IPM steps.
    pub(crate) fn verify_primal_dual_interior(&self, s: &[T], z: &[T]) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        if n == 1 {
            return s[0].is_finite() && s[0] > T::zero() && z[0].is_finite() && z[0] > T::zero();
        }
        if !s.iter().all(|v| v.is_finite()) || !z.iter().all(|v| v.is_finite()) {
            return false;
        }
        with_work(n, |w: &mut PsdWork<T>| {
            let (S, Z) = (&mut w.mat1, &mut w.mat2);
            if n <= 3 {
                svec_to_mat(S, s);
                svec_to_mat(Z, z);
                w.chol1.factor(S).is_ok() && w.chol2.factor(Z).is_ok()
            } else {
                let scale = T::FRAC_1_SQRT_2();
                let fill_lower = |dst: &mut Matrix<T>, src: &[T]| {
                    let mut idx = 0usize;
                    for j in 0..n {
                        dst.col_slice_mut(j)[..j].fill(T::zero());
                        for i in 0..=j {
                            dst[(j, i)] = if i == j { src[idx] } else { src[idx] * scale };
                            idx += 1;
                        }
                    }
                };
                fill_lower(S, s);
                let ni: i32 = n.try_into().unwrap();
                let mut info = 0i32;
                T::xpotrf(b'L', ni, S.data_mut(), ni, &mut info);
                if info != 0 {
                    return false;
                }
                fill_lower(Z, z);
                info = 0;
                T::xpotrf(b'L', ni, Z.data_mut(), ni, &mut info);
                info == 0
            }
        })
    }

    pub(super) fn use_offset(&mut self, on: bool) {
        self.data.use_offset = on && !self.data.offset.is_empty();
    }

    /// W·Δz = p1 + τ·p2 of the direction the KKT system just solved, for
    /// its next prepared affine or KKT bound; None clears it.
    pub(super) fn set_scaled_dz(&mut self, dz: Option<(&[T], Option<(T, &[T])>)>) {
        let f = &mut *self.data;
        f.has_scaled_dz = dz.is_some();
        if let Some((p1, p2)) = dz {
            f.scaled_dz.resize(p1.len(), T::zero());
            match p2 {
                Some((τ, p2)) => {
                    for ((d, &a), &b) in f.scaled_dz.iter_mut().zip(p1).zip(p2) {
                        *d = a + τ * b;
                    }
                }
                None => f.scaled_dz.copy_from_slice(p1),
            }
        }
    }

    fn scaled_dz(&self) -> Option<&[T]> {
        self.data.has_scaled_dz.then_some(&self.data.scaled_dz[..])
    }

    pub(crate) fn scaling_Rinv(&self) -> &Matrix<T> {
        &self.data.Rinv
    }

    /// Number of `T` values the scaling state exchange carries per cone:
    /// R and Rinv (n² each), λ (n), plus the authoritative upper triangle of
    /// G = R·Rᵀ (n(n+1)/2) so receiving ranks never recompute O(n³) MPFR SYRK
    /// on remote cones (eliminating anti-scaling `mpi.scale_restore`).
    pub(crate) fn scaling_state_len(&self) -> usize {
        2 * self.n * self.n + self.n + triangular_number(self.n)
    }

    /// Cached R·Rᵀ; only the upper triangle is authoritative.
    pub(crate) fn scaling_gram(&self) -> &Matrix<T> {
        &self.data.G
    }

    /// Copy the state written by a successful NT update. Step offsets and
    /// cached search directions belong to the individual cone.
    pub(super) fn copy_scaling_from(&mut self, other: &Self) {
        let (dst, src) = (&mut self.data, &other.data);
        dst.λ.copy_from_slice(&src.λ);
        dst.Λisqrt.copy_from_slice(&src.Λisqrt);
        dst.R.data_mut().copy_from_slice(src.R.data());
        dst.Rinv.data_mut().copy_from_slice(src.Rinv.data());
        dst.G.data_mut().copy_from_slice(src.G.data());
    }

    /// Pack `[R, Rinv, λ, triu(G)]` on the owning rank after `update_scaling`.
    pub(crate) fn pack_scaling_state(&self, out: &mut [T]) {
        let n = self.n;
        let n2 = n * n;
        let (r, tail) = out.split_at_mut(n2);
        let (ri, tail) = tail.split_at_mut(n2);
        let (lambda, g_triu) = tail.split_at_mut(n);
        r.copy_from_slice(self.data.R.data());
        ri.copy_from_slice(self.data.Rinv.data());
        lambda.copy_from_slice(&self.data.λ);
        let g = self.data.G.data();
        for j in 0..n {
            let off = triangular_number(j);
            g_triu[off..off + j + 1].copy_from_slice(&g[j * n..j * n + j + 1]);
        }
    }

    /// Install a scaling state produced by another rank's `update_scaling`,
    /// restoring `G` directly from its packed upper triangle (O(n²)) instead
    /// of recomputing O(n³) `R·Rᵀ`, and deriving `Λisqrt = sqrt(λ)⁻¹` (O(n)).
    pub(crate) fn unpack_scaling_state(&mut self, src: &[T]) {
        let n = self.n;
        let n2 = n * n;
        debug_assert_eq!(src.len(), self.scaling_state_len());
        let f = &mut self.data;
        f.R.data_mut().copy_from_slice(&src[..n2]);
        f.Rinv.data_mut().copy_from_slice(&src[n2..2 * n2]);
        f.λ.copy_from_slice(&src[2 * n2..2 * n2 + n]);
        f.Λisqrt.copy_from(&f.λ).sqrt().recip();
        let g_triu = &src[2 * n2 + n..];
        let g = f.G.data_mut();
        g.set(T::zero());
        for j in 0..n {
            let off = triangular_number(j);
            g[j * n..j * n + j + 1].copy_from_slice(&g_triu[off..off + j + 1]);
        }
    }
}

impl<T> Cone<T> for PSDTriangleCone<T>
where
    T: FloatT,
{
    fn degree(&self) -> usize {
        self.n
    }

    fn numel(&self) -> usize {
        self.numel
    }

    fn is_symmetric(&self) -> bool {
        true
    }

    fn is_sparse_expandable(&self) -> bool {
        false
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        δ.copy_from(e).recip().scale(e.mean());
        true // scalar equilibration
    }

    // functions relating to unit vectors and cone initialization
    fn margins(&mut self, z: &mut [T], _pd: PrimalOrDualCone) -> (T, T) {
        if z.is_empty() {
            return (T::max_value(), T::zero());
        }
        with_work(self.n, |w: &mut PsdWork<T>| {
            svec_to_mat(&mut w.mat1, z);
            let result = w.eig.eigvals(&mut w.mat1, &mut w.mat2.data);
            w.mat2.data.resize(self.n * self.n, T::zero());
            result.expect("Eigval error");
            let e = &w.eig.λ;
            let α = e.minimum();
            let β = e.iter().fold(T::zero(), |s, x| s + T::max(*x, T::zero())); //= sum(e[e.>0])
            (α, β)
        })
    }

    fn scaled_unit_shift(&self, z: &mut [T], α: T, _pd: PrimalOrDualCone) {
        //adds αI to the vectorized triangle,
        //at elements [1,3,6....n(n+1)/2]
        for k in 0..self.n {
            z[triangular_index(k)] += α
        }
    }

    fn unit_initialization(&self, z: &mut [T], s: &mut [T]) {
        s.fill(T::zero());
        z.fill(T::zero());
        self.scaled_unit_shift(s, T::one(), PrimalOrDualCone::PrimalCone);
        self.scaled_unit_shift(z, T::one(), PrimalOrDualCone::DualCone);
    }

    fn set_identity_scaling(&mut self) {
        self.data.R.set_identity();
        self.data.Rinv.set_identity();
        self.data.G.set_identity();
        if T::IS_MPFR {
            self.data.r_cache = ResidueCache::default();
            self.data.rinv_cache = ResidueCache::default();
        }
    }

    fn update_scaling(&mut self, s: &[T], z: &[T], _μ: T) -> bool {
        if s.is_empty() {
            //bail early on zero length cone
            return true;
        }

        let n = self.n;
        let f = &mut *self.data;
        if T::IS_MPFR {
            f.r_cache = ResidueCache::default();
            f.rinv_cache = ResidueCache::default();
        }
        if n == 2 {
            // Fast closed-form 2×2 NT scaling: avoids generic BLAS dispatch and
            // scratch lookup overhead when thousands of PSD(2) cones exist.
            let inv_sqrt2 = T::FRAC_1_SQRT_2();
            let s00 = s[0];
            let s01 = s[1] * inv_sqrt2;
            let s11 = s[2];
            if !s00.is_finite() || s00 <= T::zero() || !s01.is_finite() {
                return false;
            }
            let l1_00 = s00.sqrt();
            let l1_10 = s01 / l1_00;
            let schur_s = (-l1_10).mul_add(l1_10, s11);
            if !schur_s.is_finite() || schur_s <= T::zero() {
                return false;
            }
            let l1_11 = schur_s.sqrt();

            let z00 = z[0];
            let z01 = z[1] * inv_sqrt2;
            let z11 = z[2];
            if !z00.is_finite() || z00 <= T::zero() || !z01.is_finite() {
                return false;
            }
            let l2_00 = z00.sqrt();
            let l2_10 = z01 / l2_00;
            let schur_z = (-l2_10).mul_add(l2_10, z11);
            if !schur_z.is_finite() || schur_z <= T::zero() {
                return false;
            }
            let l2_11 = schur_z.sqrt();

            // M = L2^T * L1, where L1, L2 are lower triangular.
            // M = [[l2_00*l1_00 + l2_10*l1_10, l2_10*l1_11],
            //      [l2_11*l1_10,               l2_11*l1_11]]
            let m00 = if T::IS_MPFR {
                T::dot_slices(&[l2_00, l2_10], &[l1_00, l1_10])
            } else {
                l2_00.mul_add(l1_00, l2_10 * l1_10)
            };
            let m10 = l2_11 * l1_10;
            let m01 = l2_10 * l1_11;
            let m11 = l2_11 * l1_11;

            // Exact closed-form 2×2 SVD of M = [[m00, m01], [m10, m11]] in full
            // working precision T: left Givens QR -> upper triangular [[f, g], [0, h]],
            // then cancellation-free right singular rotation V and s0, s1 = |f*h| / s0.
            let Some((s0, s1, [v00, v10, v01, v11], _)) =
                crate::algebra::svd_2x2(m00, m10, m01, m11, false).filter(|(s0, s1, _, _)| {
                    *s0 > T::zero() && *s1 > T::zero() && s0.is_finite() && s1.is_finite()
                })
            else {
                return false;
            };
            let rt0 = s0.sqrt();
            let rt1 = s1.sqrt();
            let irt0 = rt0.recip();
            let irt1 = rt1.recip();
            f.λ[0] = s0;
            f.λ[1] = s1;
            f.Λisqrt[0] = irt0;
            f.Λisqrt[1] = irt1;

            // R = L1 * V * diag(irt0, irt1)
            let r00 = (l1_00 * v00) * irt0;
            let r10 = (if T::IS_MPFR {
                T::dot_slices(&[l1_10, l1_11], &[v00, v10])
            } else {
                l1_10.mul_add(v00, l1_11 * v10)
            }) * irt0;
            let r01 = (l1_00 * v01) * irt1;
            let r11 = (if T::IS_MPFR {
                T::dot_slices(&[l1_10, l1_11], &[v01, v11])
            } else {
                l1_10.mul_add(v01, l1_11 * v11)
            }) * irt1;
            f.R[(0, 0)] = r00;
            f.R[(1, 0)] = r10;
            f.R[(0, 1)] = r01;
            f.R[(1, 1)] = r11;

            // X = L1^{-T} * V => solve L1^T * X = V:
            // row 1: x1j = v1j / l1_11
            // row 0: x0j = (v0j - l1_10 * x1j) / l1_00
            // Rinv = diag(rt0, rt1) * X^T => Rinv[(i, j)] = X[(j, i)] * rt_i
            let x10 = v10 / l1_11;
            let x00 = (-l1_10).mul_add(x10, v00) / l1_00;
            let x11 = v11 / l1_11;
            let x01 = (-l1_10).mul_add(x11, v01) / l1_00;
            f.Rinv[(0, 0)] = x00 * rt0;
            f.Rinv[(0, 1)] = x10 * rt0;
            f.Rinv[(1, 0)] = x01 * rt1;
            f.Rinv[(1, 1)] = x11 * rt1;

            // G = R * R^T (upper triangle authoritative).
            let (g00, g01, g11) = if T::IS_MPFR {
                (
                    T::dot_slices(&[r00, r01], &[r00, r01]),
                    T::dot_slices(&[r00, r01], &[r10, r11]),
                    T::dot_slices(&[r10, r11], &[r10, r11]),
                )
            } else {
                (
                    r00.mul_add(r00, r01 * r01),
                    r00.mul_add(r10, r01 * r11),
                    r10.mul_add(r10, r11 * r11),
                )
            };
            f.G[(0, 0)] = g00;
            f.G[(1, 0)] = T::zero();
            f.G[(0, 1)] = g01;
            f.G[(1, 1)] = g11;
            return true;
        }
        with_work(n, |w: &mut PsdWork<T>| {
            let (S, Z) = (&mut w.mat1, &mut w.mat2);
            svec_to_mat(S, s);
            if n <= 3 {
                svec_to_mat(Z, z);
            } else {
                let scale = T::FRAC_1_SQRT_2();
                let mut idx = 0;
                for j in 0..n {
                    Z.col_slice_mut(j)[..j].fill(T::zero());
                    for i in 0..=j {
                        Z[(j, i)] = if i == j { z[idx] } else { z[idx] * scale };
                        idx += 1;
                    }
                }
            }

            //compute Cholesky factors. The S and Z factorizations are
            //independent, so offer the second to an idle ambient worker.
            let (ch1, ch2) = (&mut w.chol1, &mut w.chol2);
            let mut factor_z = || {
                if n <= 3 {
                    ch2.factor(Z)
                } else {
                    let n = n.try_into().unwrap();
                    let mut info = 0;
                    T::xpotrf(b'L', n, Z.data_mut(), n, &mut info);
                    if info != 0 {
                        Err(DenseFactorizationError::Cholesky(info))
                    } else {
                        Ok(())
                    }
                }
            };
            let (c1, c2) = if sdpx_arithmetic::inner_parallel::paired() {
                rayon::join(|| ch1.factor(S), factor_z)
            } else {
                (ch1.factor(S), factor_z())
            };

            // bail if the cholesky factorization fails
            if c1.is_err() || c2.is_err() {
                return false;
            }

            let L1 = &w.chol1.L;
            let L2 = if n <= 3 { &w.chol2.L } else { &w.mat2 };
            let is_f64 = std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>();

            // SVD of L2'*L1: for binary64 use `dtrmm` (half the flops of `dgemm`
            // because L2 is lower triangular). For small/medium MPFR blocks
            // below the RNS-BLAS crossover, both L2 and L1 are lower triangular
            // with contiguous column tails, so exact triangular `dot_slices`
            // cuts work to n^3/3 (1/3 of full GEMM) with identical rounding.
            let tmp = &mut w.mat1;
            if is_f64 && n > 3 {
                tmp.data_mut().copy_from_slice(L1.data());
                let ni = n as i32;
                // SAFETY: checked `T == f64`.
                let (l2_f64, tmp_f64) = unsafe {
                    (
                        std::slice::from_raw_parts(L2.data().as_ptr().cast::<f64>(), n * n),
                        std::slice::from_raw_parts_mut(
                            tmp.data_mut().as_mut_ptr().cast::<f64>(),
                            n * n,
                        ),
                    )
                };
                unsafe {
                    blas::dtrmm(b'L', b'L', b'T', b'N', ni, ni, 1.0, l2_f64, ni, tmp_f64, ni);
                }
            } else if !is_f64
                && n < 48
                && (!T::residue_product_applies(n, n, n) || T::precision_bits() <= 256)
            {
                for j in 0..n {
                    let l1j = L1.col_slice(j);
                    let dst = tmp.col_slice_mut(j);
                    for i in 0..n {
                        let k0 = i.max(j);
                        dst[i] = T::dot_slices(&L2.col_slice(i)[k0..n], &l1j[k0..n]);
                    }
                }
            } else {
                tmp.mul(&L2.t(), L1, T::one(), T::zero());
            }

            // Direct SVD avoids squaring the condition number of L2' * L1.
            // Only V is needed: with L2'L1 = UΛV', R = L1 V Λ^{-1/2} and its
            // exact inverse Rinv = Λ^{-1/2} U' L2' = Λ^{1/2} V' L1^{-1}. Recovering
            // Rinv by one triangular solve replaces the accumulation of U.
            let __ts = std::time::Instant::now();
            // L2 is consumed; its storage can serve as SVD workspace until
            // the inverse construction overwrites it with V.
            let svd_ok = w.svd.factor_right(tmp, &mut w.mat2.data).is_ok();
            w.mat2.data.resize(n * n, T::zero());
            crate::receipt::phase("cone_svd", __ts.elapsed());
            // non-finite or non-converged SVD: report a scaling failure so the
            // solver ends with NumericalError instead of panicking
            if !svd_ok {
                return false;
            }

            // assemble λ (diagonal), R and Rinv.
            f.λ.copy_from(&w.svd.s);
            // Singular values persist in λ; reuse their scratch for both rounded roots.
            w.svd.s.sqrt();
            f.Λisqrt.copy_from(&w.svd.s).recip();

            //f.R = L1*V*Λ^{-1/2} and f.Rinv = Λ^{1/2}*(L1^{-T}*V)' are
            //independent; pair them when inner workers are idle.
            {
                let (R, Rinv, svd, Λi, λ) = (&mut f.R, &mut f.Rinv, &w.svd, &f.Λisqrt, &f.λ);
                let X = &mut w.mat2;
                let n = λ.len();
                let mut build_r = || {
                    if is_f64 && n > 3 {
                        for j in 0..n {
                            for i in 0..n {
                                R[(i, j)] = svd.Vt[(j, i)];
                            }
                        }
                        let ni = n as i32;
                        // SAFETY: checked `T == f64`.
                        let (l1_f64, r_f64) = unsafe {
                            (
                                std::slice::from_raw_parts(L1.data().as_ptr().cast::<f64>(), n * n),
                                std::slice::from_raw_parts_mut(
                                    R.data_mut().as_mut_ptr().cast::<f64>(),
                                    n * n,
                                ),
                            )
                        };
                        unsafe {
                            blas::dtrmm(b'L', b'L', b'N', b'N', ni, ni, 1.0, l1_f64, ni, r_f64, ni);
                        }
                    } else if !is_f64
                        && n < 48
                        && (!T::residue_product_applies(n, n, n) || T::precision_bits() <= 256)
                    {
                        // L1 is lower triangular: pack its lower rows contiguously and
                        // multiply column-by-column against V = Vt^T (half the flops).
                        crate::algebra::scratch::with_scratch(
                            |(l1_rows, v_col): &mut (Vec<T>, Vec<T>)| {
                                l1_rows.resize(n * (n + 1) / 2, T::zero());
                                v_col.resize(n, T::zero());
                                for i in 0..n {
                                    let base = i * (i + 1) / 2;
                                    for k in 0..=i {
                                        l1_rows[base + k] = L1[(i, k)];
                                    }
                                }
                                for j in 0..n {
                                    for k in 0..n {
                                        v_col[k] = svd.Vt[(j, k)];
                                    }
                                    let dst = R.col_slice_mut(j);
                                    for i in 0..n {
                                        let base = i * (i + 1) / 2;
                                        dst[i] = T::dot_slices(
                                            &l1_rows[base..base + i + 1],
                                            &v_col[..i + 1],
                                        );
                                    }
                                }
                            },
                        );
                    } else if T::IS_MPFR {
                        // Put upper-triangular L1ᵀ on the right so `rns_blas::inner_reach`
                        // skips the strictly lower zero triangle (50% fewer GEMM FLOPs):
                        // `Rᵀ = Vt · L1ᵀ`, then transpose into `R`.
                        crate::algebra::scratch::with_scratch(|rt: &mut Vec<T>| {
                            rt.resize(n * n, T::zero());
                            let ni = n as i32;
                            T::xgemm(
                                b'N',
                                b'T',
                                ni,
                                ni,
                                ni,
                                T::one(),
                                svd.Vt.data(),
                                ni,
                                L1.data(),
                                ni,
                                T::zero(),
                                &mut rt[..n * n],
                                ni,
                            );
                            for j in 0..n {
                                let dst = R.col_slice_mut(j);
                                for i in 0..n {
                                    dst[i] = rt[j + i * n];
                                }
                            }
                        });
                    } else {
                        R.mul(L1, &svd.Vt.t(), T::one(), T::zero());
                    }
                    R.rscale(Λi);
                };
                let mut build_rinv = || {
                    if is_f64 && n > 3 {
                        // Rinv = diag(sqrt(λ)) * Vt * L1^{-1} in one right-side dtrsm,
                        // reading Vt and writing Rinv at unit stride with zero transposes.
                        for j in 0..n {
                            let src = svd.Vt.col_slice(j);
                            let dst = Rinv.col_slice_mut(j);
                            for i in 0..n {
                                dst[i] = src[i] * svd.s[i];
                            }
                        }
                        let ni = n as i32;
                        // SAFETY: checked `T == f64`.
                        let (l1_f64, rinv_f64) = unsafe {
                            (
                                std::slice::from_raw_parts(L1.data().as_ptr().cast::<f64>(), n * n),
                                std::slice::from_raw_parts_mut(
                                    Rinv.data_mut().as_mut_ptr().cast::<f64>(),
                                    n * n,
                                ),
                            )
                        };
                        unsafe {
                            blas::dtrsm(
                                b'R', b'L', b'N', b'N', ni, ni, 1.0, l1_f64, ni, rinv_f64, ni,
                            );
                        }
                    } else {
                        for j in 0..n {
                            for i in 0..n {
                                X[(i, j)] = svd.Vt[(j, i)];
                            }
                        }
                        T::xtrsm_lower(n, L1.data(), X.data_mut(), true);
                        for i in 0..n {
                            let root = svd.s[i];
                            for j in 0..n {
                                Rinv[(i, j)] = X[(j, i)] * root;
                            }
                        }
                    }
                };
                if sdpx_arithmetic::inner_parallel::paired() {
                    rayon::join(build_r, build_rinv);
                } else {
                    build_r();
                    build_rinv();
                }
            }

            // Cache only the matrix defining the congruence X -> G X G.
            // Keeping its upper triangle authoritative preserves the original
            // syrk rounding and skron indexing, without a p-by-p cone allocation.
            f.G.data_mut().set(T::zero());
            f.G.syrk(&f.R, T::one(), T::zero(), MatrixTriangle::Triu);

            true
        })
    }

    fn Hs_is_diagonal(&self) -> bool {
        false
    }

    fn get_Hs(&self, Hsblock: &mut [T]) {
        skron_packed(Hsblock, &self.data.G.sym_up());
    }

    fn mul_Hs(&mut self, y: &mut [T], x: &[T], work: &mut [T]) {
        // Preserve the factored action; this route needs no packed Hessian.
        self.mul_W(MatrixShape::N, work, x, T::one(), T::zero()); // work = Wx
        self.mul_W(MatrixShape::T, y, work, T::one(), T::zero()); // y = c Wᵀwork = W^TWx
    }

    fn affine_ds(&self, ds: &mut [T], _s: &[T]) {
        ds.set(T::zero());
        for k in 0..self.n {
            ds[triangular_index(k)] = self.data.λ[k] * self.data.λ[k];
        }
    }

    fn combined_ds_shift(&mut self, shift: &mut [T], step_z: &mut [T], step_s: &mut [T], σμ: T) {
        self._combined_ds_shift_symmetric(shift, step_z, step_s, σμ);
    }

    fn Δs_from_Δz_offset(&mut self, out: &mut [T], ds: &[T], work: &mut [T], _z: &[T]) {
        self._Δs_from_Δz_offset_symmetric(out, ds, work);
        if T::IS_MPFR {
            // `work` holds λ \ ds = W⁻ᵀ·out.
            self.data.offset.resize(work.len(), T::zero());
            self.data.offset.copy_from_slice(work);
        }
    }

    fn step_length(
        &mut self,
        dz: &[T],
        ds: &[T],
        _z: &[T],
        _s: &[T],
        _settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        if self.data.use_offset {
            let scaled = self.scaled_dz().map(|s| s.to_vec());
            let f = &mut *self.data;
            let out = with_work(self.n, |w: &mut PsdWork<T>| {
                let ds = &mut w
                    .second
                    .get_or_insert_with(|| Box::new(StepWorkspace::new(self.n)))
                    .vector;
                let mut ds = std::mem::take(ds);
                let out = kkt_bounds(
                    f,
                    dz,
                    &mut ds,
                    Some(&f.offset.clone()),
                    scaled.as_deref(),
                    αmax,
                    w,
                );
                w.second.as_mut().unwrap().vector = ds;
                out
            });
            self.data.has_scaled_dz = false;
            return out;
        }
        if self.admit {
            // A yes/no bound: one Cholesky of I + αmax·Δ per side replaces
            // the eigensolve, about 20× cheaper at n = 100.
            let f = &mut *self.data;
            let ok = with_work(self.n, |w: &mut PsdWork<T>| {
                admits_component(
                    dz,
                    &f.R,
                    Some(&mut f.r_cache),
                    &f.Λisqrt,
                    false,
                    αmax,
                    &mut w.mat1,
                    &mut w.mat2,
                    &mut w.svd.Vt,
                ) && admits_component(
                    ds,
                    &f.Rinv,
                    Some(&mut f.rinv_cache),
                    &f.Λisqrt,
                    true,
                    αmax,
                    &mut w.mat1,
                    &mut w.mat2,
                    &mut w.svd.Vt,
                )
            });
            let α = if ok { αmax } else { T::zero() };
            return (α, α);
        }
        if sdpx_arithmetic::inner_parallel::paired() {
            let (n, f) = (self.n, &mut *self.data);
            let (r, rinv, r_cache, rinv_cache, lisqrt) = (
                &f.R,
                &f.Rinv,
                &mut f.r_cache,
                &mut f.rinv_cache,
                &f.Λisqrt,
            );
            with_work(n, |w: &mut PsdWork<T>| {
                let PsdWork {
                    mat1,
                    mat2,
                    svd,
                    eig,
                    second,
                    ..
                } = w;
                let StepWorkspace {
                    eig: eig2,
                    mat1: mat4,
                    mat2: mat5,
                    mat3: mat6,
                    ..
                } = second
                    .get_or_insert_with(|| Box::new(StepWorkspace::new(n)))
                    .as_mut();
                rayon::join(
                    || {
                        step_component_inner(
                            dz,
                            r,
                            Some(r_cache),
                            lisqrt,
                            false,
                            αmax,
                            None,
                            mat1,
                            mat2,
                            &mut svd.Vt,
                            eig,
                        )
                    },
                    || {
                        step_component_inner(
                            ds,
                            rinv,
                            Some(rinv_cache),
                            lisqrt,
                            true,
                            αmax,
                            None,
                            mat4,
                            mat5,
                            mat6,
                            eig2,
                        )
                    },
                )
            })
        } else {
            // Callers use min(αz, αs): binary64 caps the second component at
            // the first. (The MPFR certificate depends on the cap.)
            let αz = self.step_component(dz, false, αmax);
            let cap = if !T::IS_MPFR { αz } else { αmax };
            let αs = self.step_component(ds, true, cap);
            (αz, αs)
        }
    }
}

impl<T> PSDTriangleCone<T>
where
    T: FloatT,
{
    fn step_component(&mut self, direction: &[T], primal: bool, αmax: T) -> T {
        let f = &mut *self.data;
        let (rx, cache) = if primal {
            (&f.Rinv, &mut f.rinv_cache)
        } else {
            (&f.R, &mut f.r_cache)
        };
        with_work(self.n, |w: &mut PsdWork<T>| {
            step_component_inner(
                direction,
                rx,
                Some(cache),
                &f.Λisqrt,
                primal,
                αmax,
                None,
                &mut w.mat1,
                &mut w.mat2,
                &mut w.svd.Vt,
                &mut w.eig,
            )
        })
    }

    pub(crate) fn prepare_affine_bounds(&mut self, dz: &mut [T], ds: &mut [T], αmax: T) -> (T, T) {
        if T::IS_MPFR {
            let scaled = self.scaled_dz().map(|s| s.to_vec());
            let f = &mut *self.data;
            let out = with_work(self.n, |w: &mut PsdWork<T>| {
                let out = kkt_bounds(f, dz, ds, None, scaled.as_deref(), αmax, w);
                dz.copy_from_slice(&w.vector);
                out
            });
            self.data.has_scaled_dz = false;
            return out;
        }
        // The dz (dual, R) and ds (primal, Rinv) bounds are independent.
        // With a second scratch set they can run on two ambient workers;
        // without one they fold serially, bitwise identical either way.
        if sdpx_arithmetic::inner_parallel::paired() {
            let (n, f) = (self.n, &mut *self.data);
            let (r, rinv, r_cache, rinv_cache, lisqrt) = (
                &f.R,
                &f.Rinv,
                &mut f.r_cache,
                &mut f.rinv_cache,
                &f.Λisqrt,
            );
            with_work(n, |w: &mut PsdWork<T>| {
                let PsdWork {
                    vector,
                    mat1,
                    mat2,
                    svd,
                    eig,
                    second,
                    ..
                } = w;
                let StepWorkspace {
                    eig: eig2,
                    mat1: mat4,
                    mat2: mat5,
                    mat3: mat6,
                    vector: vector2,
                } = second
                    .get_or_insert_with(|| Box::new(StepWorkspace::new(n)))
                    .as_mut();
                rayon::join(
                    || {
                        let α = step_component_inner(
                            dz,
                            r,
                            Some(r_cache),
                            lisqrt,
                            false,
                            αmax,
                            Some(vector),
                            mat1,
                            mat2,
                            &mut svd.Vt,
                            eig,
                        );
                        dz.copy_from_slice(vector);
                        α
                    },
                    || {
                        let α = step_component_inner(
                            ds,
                            rinv,
                            Some(rinv_cache),
                            lisqrt,
                            true,
                            αmax,
                            Some(vector2),
                            mat4,
                            mat5,
                            mat6,
                            eig2,
                        );
                        ds.copy_from_slice(vector2);
                        α
                    },
                )
            })
        } else {
            let f = &mut *self.data;
            with_work(self.n, |w: &mut PsdWork<T>| {
                let αz = step_component_inner(
                    dz,
                    &f.R,
                    Some(&mut f.r_cache),
                    &f.Λisqrt,
                    false,
                    αmax,
                    Some(&mut w.vector),
                    &mut w.mat1,
                    &mut w.mat2,
                    &mut w.svd.Vt,
                    &mut w.eig,
                );
                dz.copy_from_slice(&w.vector);
                let αs = step_component_inner(
                    ds,
                    &f.Rinv,
                    Some(&mut f.rinv_cache),
                    &f.Λisqrt,
                    true,
                    αz,
                    Some(&mut w.vector),
                    &mut w.mat1,
                    &mut w.mat2,
                    &mut w.svd.Vt,
                    &mut w.eig,
                );
                ds.copy_from_slice(&w.vector);
                (αz, αs)
            })
        }
    }

    pub(super) fn combined_shift_prepared(&mut self, shift: &mut [T], dz: &[T], ds: &[T], σμ: T) {
        if T::IS_MPFR {
            // `kkt_bounds` left ds = −dz − λ, so ds ∘ dz = −dz·dz − λ ∘ dz:
            // one exact symmetric square instead of a termwise-rounded syr2k.
            let (n, λ) = (self.n, &self.data.λ);
            with_work(n, |w: &mut PsdWork<T>| {
                let (D, X) = (&mut w.mat1, &mut w.mat2);
                svec_to_mat(D, dz);
                X.syrk(D, T::one(), T::zero(), MatrixTriangle::Triu);
                let half: T = (0.5).as_T();
                let mut idx = 0;
                for col in 0..n {
                    for row in 0..=col {
                        let sq = if row == col {
                            X[(row, col)]
                        } else {
                            X[(row, col)] * T::SQRT_2()
                        };
                        shift[idx] = -sq - half * (λ[row] + λ[col]) * dz[idx];
                        idx += 1;
                    }
                }
            });
        } else {
            self.circ_op(shift, ds, dz);
        }
        self.scaled_unit_shift(shift, -σμ, PrimalOrDualCone::PrimalCone);
    }
}

// ---------------------------------------------
// operations supported by symmetric cones only
// ---------------------------------------------

impl<T> SymmetricCone<T> for PSDTriangleCone<T>
where
    T: FloatT,
{
    // implements x = λ \ z directly on svec (no svec_to_mat / mat_to_svec round-trip)
    fn λ_inv_circ_op(&mut self, x: &mut [T], z: &[T]) {
        let (n, λ) = (self.n, &self.data.λ);
        let two: T = (2.).as_T();
        let mut idx = 0;
        for j in 0..n {
            let lj = λ[j];
            for i in 0..=j {
                x[idx] = (two * z[idx]) / (λ[i] + lj);
                idx += 1;
            }
        }
    }

    fn mul_W(&mut self, is_transpose: MatrixShape, y: &mut [T], x: &[T], α: T, β: T) {
        mul_Wx_inner(
            is_transpose,
            y,
            x,
            α,
            β,
            &self.data.R,
            Some(&mut self.data.r_cache),
        )
    }

    fn mul_Winv(&mut self, is_transpose: MatrixShape, y: &mut [T], x: &[T], α: T, β: T) {
        mul_Wx_inner(
            is_transpose,
            y,
            x,
            α,
            β,
            &self.data.Rinv,
            Some(&mut self.data.rinv_cache),
        )
    }
}

impl<T: FloatT> PSDTriangleCone<T> {
    /// Gondzio centrality correction (binary64 & full-precision MPFR): push the
    /// eigenvalues of the NT-scaled trial product `V = (λ + α W⁻ᵀΔs) ∘ (λ + α WΔz)`
    /// into `[lo, hi]` and subtract `Q diag(t) Q'` from `ds`, as the second-order
    /// cone does with its spectral values.
    ///
    /// For MPFR, first runs an inexpensive full-precision Cholesky box pre-screen
    /// (`B - lo·I ≻ 0` and `hi·I - B ≻ 0` => zero correction, skipping `xsyevr`);
    /// when outside the box, uses full working-precision `sym_eig` (`T::xsyevr`)
    /// so zero uncertified precision reduction enters MPFR.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn centrality_correction(
        &mut self,
        ds: &mut [T],
        s: &[T],
        z: &[T],
        step_s: &[T],
        step_z: &[T],
        α: T,
        lo: T,
        hi: T,
    ) -> bool {
        use crate::solver::default::band_correction;
        let (n, len) = (self.n, ds.len());
        if n == 0 || !(lo >= T::zero() && hi >= lo && hi.is_finite()) {
            return false;
        }
        crate::algebra::scratch::with_scratch(
            |(ss, zz, v): &mut (Vec<T>, Vec<T>, Vec<T>)| {
                ss.resize(len, T::zero());
                zz.resize(len, T::zero());
                v.resize(len, T::zero());
                // Apply α to trial vectors BEFORE W/W^{-T} to avoid overflow
                // on large step directions prior to scaling.
                v[..len].waxpby(T::one(), s, α, step_s);
                self.mul_Winv(MatrixShape::T, &mut ss[..len], &v[..len], T::one(), T::zero());
                v[..len].waxpby(T::one(), z, α, step_z);
                self.mul_W(MatrixShape::N, &mut zz[..len], &v[..len], T::one(), T::zero());
                self.circ_op(&mut v[..len], &ss[..len], &zz[..len]);

                if T::IS_MPFR {
                    // Under explicit `--search-direction-precision reduced`, use SDPB's
                    // fast scaled f64 centrality eigensolve (`MAX_NORM = 1e8` guard);
                    // in default full-precision mode, preserve exact working-precision
                    // Cholesky box pre-screen + MPFR `sym_eig`.
                    if crate::algebra::active_rns_bits().is_some() {
                        let ten: T = (10.0).as_T();
                        let scale = if hi > T::zero() { hi / ten } else { T::one() };
                        if scale.is_finite() && scale > T::zero() {
                            let inv_scale = T::one() / scale;
                            let lo_r = (lo * inv_scale).to_f64().unwrap_or(0.1);
                            let hi_r = (hi * inv_scale).to_f64().unwrap_or(10.0);
                            if lo_r.is_finite() && hi_r.is_finite() && lo_r >= 0.0 && hi_r >= lo_r {
                                let mut v_f64 = vec![0.0_f64; len];
                                let mut frob_sq = 0.0_f64;
                                let mut ok_f64 = true;
                                for (dst, &src) in v_f64.iter_mut().zip(&v[..len]) {
                                    let Some(fv) = (src * inv_scale).to_f64() else {
                                        ok_f64 = false;
                                        break;
                                    };
                                    if !fv.is_finite() {
                                        ok_f64 = false;
                                        break;
                                    }
                                    *dst = fv;
                                    frob_sq += fv * fv;
                                }
                                if ok_f64 && frob_sq.is_finite() && frob_sq <= 1e16 {
                                    if let Some((a_f64, w_f64)) = svec_eigen_f64(&v_f64, n) {
                                        let mut kept: Vec<(usize, f64)> = Vec::new();
                                        for (k, &lam) in w_f64.iter().enumerate() {
                                            if let Some(tk) = band_correction(lam, lo_r, hi_r) {
                                                if tk != 0.0 && tk.is_finite() {
                                                    kept.push((k, tk));
                                                }
                                            }
                                        }
                                        if kept.is_empty() {
                                            return false;
                                        }
                                        let sq2 = std::f64::consts::SQRT_2;
                                        let mut pos = 0usize;
                                        for j in 0..n {
                                            for i in 0..=j {
                                                let mut acc = 0.0_f64;
                                                for &(k, tk) in &kept {
                                                    acc += tk * a_f64[i + k * n] * a_f64[j + k * n];
                                                }
                                                let s_val = if i == j { acc } else { acc * sq2 };
                                                if s_val != 0.0 && s_val.is_finite() {
                                                    let s_t: T = s_val.as_T();
                                                    ds[pos] -= s_t * scale;
                                                }
                                                pos += 1;
                                            }
                                        }
                                        return true;
                                    }
                                }
                            }
                        }
                        // Fall through to exact full-MPFR centrality path when f64 preconditions fail.
                    }

                    // Default full-precision MPFR path: exact Cholesky box pre-screen + `sym_eig`.
                    let mut b_upper = vec![T::zero(); n * n];
                    let inv_sq2 = T::FRAC_1_SQRT_2();
                    let mut idx = 0usize;
                    for j in 0..n {
                        for i in 0..=j {
                            let val = v[idx];
                            if !val.is_finite() {
                                return false;
                            }
                            b_upper[i + j * n] = if i == j { val } else { val * inv_sq2 };
                            idx += 1;
                        }
                    }
                    if n >= 4 {
                        let mut chk = b_upper.clone();
                        for i in 0..n {
                            chk[i + i * n] -= lo;
                        }
                        let mut info_lo = 0i32;
                        T::xpotrf(b'U', n as i32, &mut chk, n as i32, &mut info_lo);
                        if info_lo == 0 {
                            for j in 0..n {
                                for i in 0..=j {
                                    chk[i + j * n] = if i == j {
                                        hi - b_upper[i + i * n]
                                    } else {
                                        -b_upper[i + j * n]
                                    };
                                }
                            }
                            let mut info_hi = 0i32;
                            T::xpotrf(b'U', n as i32, &mut chk, n as i32, &mut info_hi);
                            if info_hi == 0 {
                                return false;
                            }
                        }
                    }
                    let mut w = vec![T::zero(); n];
                    let mut q = vec![T::zero(); n * n];
                    if !super::ore_linalg::sym_eig(n, &mut b_upper, &mut w, &mut q) {
                        return false;
                    }
                    let mut kept = Vec::new();
                    for (k, &lam) in w.iter().enumerate() {
                        if let Some(tk) = band_correction(lam, lo, hi) {
                            if tk != T::zero() && tk.is_finite() {
                                kept.push((k, tk));
                            }
                        }
                    }
                    if kept.is_empty() {
                        return false;
                    }
                    let sq2 = T::SQRT_2();
                    let mut pos = 0usize;
                    for j in 0..n {
                        for i in 0..=j {
                            let mut acc = T::zero();
                            for &(k, tk) in &kept {
                                acc += tk * q[i + k * n] * q[j + k * n];
                            }
                            ds[pos] -= if i == j { acc } else { acc * sq2 };
                            pos += 1;
                        }
                    }
                    return true;
                }

                let Some((a, w)) = svec_eigen_f64(&v[..len], n) else {
                    return false;
                };
                let (lo_s, hi_s) = (lo.to_f64().unwrap_or(0.), hi.to_f64().unwrap_or(0.));
                if !(lo_s.is_finite() && hi_s.is_finite() && lo_s >= 0.0 && hi_s >= lo_s) {
                    return false;
                }
                let t: Vec<f64> = w
                    .iter()
                    .map(|&l| band_correction(l, lo_s, hi_s).unwrap_or(0.))
                    .collect();
                if t.iter().all(|&x| x == 0.) {
                    return false;
                }
                // ds -= svec(Q diag(t) Q').
                for (d, val) in ds.iter_mut().zip(svec_spectral_f64(&a, n, &t)) {
                    *d -= T::from_f64(val).unwrap();
                }
                true
            },
        )
    }
}

fn mul_Wx_inner<T>(
    is_transpose: MatrixShape,
    y: &mut [T],
    x: &[T],
    α: T,
    β: T,
    Rx: &Matrix<T>,
    cache_a: Option<&mut ResidueCache>,
)
where
    T: FloatT,
{
    if Rx.nrows() == 2 {
        let (a00, a01, a10, a11) = match is_transpose {
            MatrixShape::T => (Rx[(0, 0)], Rx[(0, 1)], Rx[(1, 0)], Rx[(1, 1)]),
            MatrixShape::N => (Rx[(0, 0)], Rx[(1, 0)], Rx[(0, 1)], Rx[(1, 1)]),
        };
        let x00 = x[0];
        let x01 = x[1] * T::FRAC_1_SQRT_2();
        let x11 = x[2];
        let (y00, y01, y11) = if T::IS_MPFR {
            let t00 = T::dot_slices(&[a00, a01], &[x00, x01]);
            let t01 = T::dot_slices(&[a00, a01], &[x01, x11]);
            let t10 = T::dot_slices(&[a10, a11], &[x00, x01]);
            let t11 = T::dot_slices(&[a10, a11], &[x01, x11]);
            (
                T::dot_slices(&[t00, t01], &[a00, a01]),
                T::dot_slices(&[t00, t01], &[a10, a11]) * T::SQRT_2(),
                T::dot_slices(&[t10, t11], &[a10, a11]),
            )
        } else {
            let t00 = a00.mul_add(x00, a01 * x01);
            let t01 = a00.mul_add(x01, a01 * x11);
            let t10 = a10.mul_add(x00, a11 * x01);
            let t11 = a10.mul_add(x01, a11 * x11);
            (
                t00.mul_add(a00, t01 * a01),
                t00.mul_add(a10, t01 * a11) * T::SQRT_2(),
                t10.mul_add(a10, t11 * a11),
            )
        };
        if β == T::zero() {
            y[0] = α * y00;
            y[1] = α * y01;
            y[2] = α * y11;
        } else {
            y[0] = α.mul_add(y00, β * y[0]);
            y[1] = α.mul_add(y01, β * y[1]);
            y[2] = α.mul_add(y11, β * y[2]);
        }
        return;
    }
    with_work(Rx.nrows(), |w: &mut PsdWork<T>| {
        mul_Wx_scratch(
            is_transpose,
            y,
            x,
            α,
            β,
            Rx,
            cache_a,
            &mut w.mat1,
            &mut w.mat2,
            &mut w.svd.Vt,
        )
    })
}

/// Form `Y = Rx * mat(x) * Rx^T` (transpose) or `Rx^T * mat(x) * Rx` (normal)
/// into `workmat2`. Returns whether only `workmat2`'s upper triangle is populated.
#[allow(clippy::too_many_arguments)]
fn mul_Wx_mat<T>(
    is_transpose: MatrixShape,
    x: &[T],
    Rx: &Matrix<T>,
    cache_a: Option<&mut ResidueCache>,
    workmat1: &mut Matrix<T>,
    workmat2: &mut Matrix<T>,
    workmat3: &mut Matrix<T>,
) where
    T: FloatT,
{
    let (X, Y, tmp) = (workmat1, workmat2, workmat3);
    svec_to_mat(X, x);

    let __ts = crate::receipt::start();
    if !T::IS_MPFR {
        match is_transpose {
            MatrixShape::T => {
                tmp.mul(X, &Rx.t(), T::one(), T::zero());
                gemm_sym_upper(Y, Rx, tmp);
            }
            MatrixShape::N => {
                tmp.mul(&Rx.t(), X, T::one(), T::zero());
                gemm_sym_upper(Y, tmp, Rx);
            }
        }
    } else {
        // Both `congruence_exact_sym` and `pooled_gemm_sym` mirror the exact
        // upper triangle into the lower triangle, so `upper_to_svec` is exact
        // without redundant `(Y[i,j] + Y[j,i]) * 0.5` averaging.
        match is_transpose {
            MatrixShape::T => {
                if !congruence_exact_sym(Y, Rx, false, X, None, cache_a) {
                    tmp.mul(X, &Rx.t(), T::one(), T::zero());
                    pooled_gemm_sym(Y, Rx, tmp, None);
                }
            }
            MatrixShape::N => {
                if !congruence_exact_sym(Y, Rx, true, X, None, cache_a) {
                    tmp.mul(&Rx.t(), X, T::one(), T::zero());
                    pooled_gemm_sym(Y, tmp, Rx, None);
                }
            }
        }
    }
    crate::receipt::finish("cone_wprod", __ts);
}

#[allow(clippy::too_many_arguments)]
fn mul_Wx_scratch<T>(
    is_transpose: MatrixShape,
    y: &mut [T],
    x: &[T],
    α: T,
    β: T,
    Rx: &Matrix<T>,
    cache_a: Option<&mut ResidueCache>,
    workmat1: &mut Matrix<T>,
    workmat2: &mut Matrix<T>,
    workmat3: &mut Matrix<T>,
) where
    T: FloatT,
{
    mul_Wx_mat(is_transpose, x, Rx, cache_a, workmat1, workmat2, workmat3);
    let Y = &*workmat2;
    if α == T::one() && β == T::zero() {
        upper_to_svec(y, Y);
    } else {
        let scale = if Y.ncols() > 1 {
            T::SQRT_2()
        } else {
            T::zero()
        };
        let beta_zero = β.is_zero();
        let mut idx = 0;
        for col in 0..Y.ncols() {
            let src = Y.col_slice(col);
            if beta_zero {
                for row in 0..col {
                    y[idx] = α * (src[row] * scale);
                    idx += 1;
                }
                y[idx] = α * src[col];
                idx += 1;
            } else {
                for row in 0..col {
                    y[idx] = α * (src[row] * scale) + β * y[idx];
                    idx += 1;
                }
                y[idx] = α * src[col] + β * y[idx];
                idx += 1;
            }
        }
    }
}

// ---------------------------------------------
// Jordan algebra operations for symmetric cones
// ---------------------------------------------

impl<T> JordanAlgebra<T> for PSDTriangleCone<T>
where
    T: FloatT,
{
    fn circ_op(&mut self, x: &mut [T], y: &[T], z: &[T]) {
        with_work(self.n, |w: &mut PsdWork<T>| {
            let (Y, Z, X) = (&mut w.mat1, &mut w.mat2, &mut w.svd.Vt);
            svec_to_mat(Y, y);
            svec_to_mat(Z, z);

            // X .= (Y*Z + Z*Y)/2
            // NB: works b/c Y and Z are both symmetric
            X.data_mut().set(T::zero()); //X.sym_up() will assert is_triu
            X.syr2k(Y, Z, (0.5).as_T(), T::zero());
            mat_to_svec(x, &X.sym_up());
        })
    }
}

//-----------------------------------------
// internal operations for SDP cones
// ----------------------------------------

/// Bounds of a KKT direction from one congruence. Its complementarity row
/// HₛΔz + Δs = −c gives W⁻ᵀΔs = −WΔz − W⁻ᵀc, where W⁻ᵀc is λ for the
/// affine c = s and `offset` (λ \ ds) for a combined c = Wᵀ(λ \ ds).
/// Leaves WΔz in `w.vector` and W⁻ᵀΔs in `ds`. At MPFR precision the
/// rounding of Δs moves W⁻ᵀΔs by far less than a step bound needs. A
/// `scaled` WΔz from the solver's recovery replaces the congruence: it is
/// the matrix the recovery Δz = R⁻ᵀ·M·R⁻¹ started from, so it differs from
/// a recomputed RᵀΔzR only by the rounding of Δz.
fn kkt_bounds<T: FloatT>(
    f: &mut PSDConeData<T>,
    dz: &[T],
    ds: &mut [T],
    offset: Option<&[T]>,
    scaled: Option<&[T]>,
    αmax: T,
    w: &mut PsdWork<T>,
) -> (T, T) {
    let PsdWork {
        vector,
        mat1,
        mat2,
        svd,
        eig,
        second,
        n,
        ..
    } = w;
    match scaled {
        Some(v) => {
            vector.clear();
            vector.extend_from_slice(v);
        }
        None => mul_Wx_scratch(
            MatrixShape::N,
            vector,
            dz,
            T::one(),
            T::zero(),
            &f.R,
            Some(&mut f.r_cache),
            mat1,
            mat2,
            &mut svd.Vt,
        ),
    }
    for (d, &v) in ds.iter_mut().zip(vector.iter()) {
        *d = -v;
    }
    match offset {
        Some(c) => ds.iter_mut().zip(c).for_each(|(d, &c)| *d -= c),
        None => {
            for (k, &l) in f.λ.iter().enumerate() {
                ds[triangular_index(k)] -= l;
            }
        }
    }
    // Both bounds use αmax, so they are independent: an idle ambient worker
    // takes the second with the caller's inner gate and half its ways.
    let first = |m1: &mut Matrix<T>, e: &mut EigEngine<T>, m2: &mut Matrix<T>| {
        step_length_psd_component(m1, e, vector, &f.Λisqrt, αmax, &mut m2.data)
    };
    if !sdpx_arithmetic::inner_parallel::paired() {
        let αz = first(mat1, eig, mat2);
        return (
            αz,
            step_length_psd_component(mat1, eig, ds, &f.Λisqrt, αmax, &mut mat2.data),
        );
    }
    let n = *n;
    let other = second.get_or_insert_with(|| Box::new(StepWorkspace::new(n)));
    let (inner, ways) = (
        sdpx_arithmetic::inner_parallel::active(),
        crate::algebra::split_hint().div_ceil(2),
    );
    let half = |run: &mut dyn FnMut() -> T| {
        let _gate = sdpx_arithmetic::inner_parallel::Guard::enter_levels(inner, true);
        crate::algebra::with_split_hint(ways, run)
    };
    let ds = &*ds;
    rayon::join(
        || half(&mut || first(mat1, eig, mat2)),
        || {
            half(&mut || {
                step_length_psd_component(
                    &mut other.mat1,
                    &mut other.eig,
                    ds,
                    &f.Λisqrt,
                    αmax,
                    &mut other.mat2.data,
                )
            })
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn step_component_inner<T>(
    direction: &[T],
    rx: &Matrix<T>,
    cache_a: Option<&mut ResidueCache>,
    Λisqrt: &[T],
    primal: bool,
    αmax: T,
    save_wv: Option<&mut Vec<T>>,
    wm1: &mut Matrix<T>,
    wm2: &mut Matrix<T>,
    wm3: &mut Matrix<T>,
    eig: &mut EigEngine<T>,
) -> T
where
    T: FloatT,
{
    if direction.is_empty() {
        return αmax;
    }
    mul_Wx_mat(
        if primal {
            MatrixShape::T
        } else {
            MatrixShape::N
        },
        direction,
        rx,
        cache_a,
        wm1,
        wm2,
        wm3,
    );
    if let Some(wv) = save_wv {
        upper_to_svec(wv, wm2);
    }
    // `wm2` already holds the symmetric matrix (upper triangle authoritative),
    // avoiding a redundant svec pack/unpack round-trip.
    lrscale_symmetric(wm2, Λisqrt);
    step_length_psd_mat(wm2, eig, αmax, &mut wm1.data)
}

fn eigen_upper_f64(mut a: Vec<f64>, n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if !a.iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut w = vec![0f64; n];
    let ni = n as i32;
    if n >= 32 {
        let a_bak = a.clone();
        let (mut info, mut qwork, mut qiwork) = (0i32, [0f64], [0i32]);
        unsafe {
            lapack::dsyevd(
                b'V',
                b'U',
                ni,
                &mut a,
                ni,
                &mut w,
                &mut qwork,
                -1,
                &mut qiwork,
                -1,
                &mut info,
            );
        }
        if info == 0 {
            let lwork = (qwork[0] as usize).max(1 + 6 * n + 2 * n * n);
            let liwork = (qiwork[0] as usize).max(3 + 5 * n);
            let mut work = vec![0f64; lwork];
            let mut iwork = vec![0i32; liwork];
            unsafe {
                lapack::dsyevd(
                    b'V',
                    b'U',
                    ni,
                    &mut a,
                    ni,
                    &mut w,
                    &mut work,
                    lwork as i32,
                    &mut iwork,
                    liwork as i32,
                    &mut info,
                );
            }
            if info == 0 {
                return Some((a, w));
            }
        }
        a = a_bak;
    }
    let (mut info, mut query) = (0, [0f64]);
    unsafe {
        lapack::dsyev(
            b'V', b'U', ni, &mut a, ni, &mut w, &mut query, -1, &mut info,
        )
    };
    let mut work = vec![0f64; (query[0] as usize).max(3 * n)];
    let lwork = work.len() as i32;
    unsafe {
        lapack::dsyev(
            b'V', b'U', ni, &mut a, ni, &mut w, &mut work, lwork, &mut info,
        )
    };
    (info == 0).then_some((a, w))
}

/// Binary64 eigendecomposition `mat(v) = A diag(w) Aᵀ` (divide-and-conquer
/// `dsyevd` for n >= 32, fallback `dsyev`, vectors in the columns of `A`);
/// `None` for a non-finite entry or a LAPACK failure.
pub(crate) fn svec_eigen_f64<T: FloatT>(v: &[T], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Some((Vec::new(), Vec::new()));
    }
    let mut a = vec![0f64; n * n];
    let r = std::f64::consts::FRAC_1_SQRT_2;
    let mut idx = 0;
    for j in 0..n {
        for i in 0..=j {
            let x = v[idx].to_f64().unwrap_or(f64::NAN);
            a[i + j * n] = if i == j { x } else { x * r };
            idx += 1;
        }
    }
    eigen_upper_f64(a, n)
}

/// svec(A diag(t) Aᵀ) over the k with t[k] ≠ 0. Uses BLAS `dgemm` when the
/// active rank is substantial, otherwise contiguous column accumulation.
pub(crate) fn svec_spectral_f64(a: &[f64], n: usize, t: &[f64]) -> Vec<f64> {
    let kept: Vec<usize> = (0..n).filter(|&k| t[k] != 0.).collect();
    let klen = kept.len();
    if klen == 0 {
        return vec![0.0; n * (n + 1) / 2];
    }
    let mut scaled = Vec::with_capacity(klen * n);
    for &k in &kept {
        scaled.extend(a[k * n..(k + 1) * n].iter().map(|&q| q * t[k]));
    }
    let sq2 = std::f64::consts::SQRT_2;
    if klen >= 16 && n >= 64 {
        let mut qsub = Vec::with_capacity(klen * n);
        for &k in &kept {
            qsub.extend_from_slice(&a[k * n..(k + 1) * n]);
        }
        let mut res = vec![0.0f64; n * n];
        let (ni, ki) = (n as i32, klen as i32);
        // Compute only the upper block triangle of symmetric `scaled * qsub^T`.
        const BS: usize = 64;
        for j0 in (0..n).step_by(BS) {
            let jb = (n - j0).min(BS);
            let j1 = j0 + jb;
            unsafe {
                blas::dgemm(
                    b'N',
                    b'T',
                    j1 as i32,
                    jb as i32,
                    ki,
                    1.0,
                    &scaled,
                    ni,
                    &qsub[j0..],
                    ni,
                    0.0,
                    &mut res[j0 * n..],
                    ni,
                );
            }
        }
        let mut out = Vec::with_capacity(n * (n + 1) / 2);
        for j in 0..n {
            let col = &res[j * n..j * n + j + 1];
            for i in 0..j {
                out.push(col[i] * sq2);
            }
            out.push(col[j]);
        }
        return out;
    }
    let mut out = Vec::with_capacity(n * (n + 1) / 2);
    let mut c = vec![-0f64; n];
    for j in 0..n {
        let c = &mut c[..=j];
        for (m, &k) in kept.iter().enumerate() {
            let (u, q) = (&scaled[m * n..m * n + j + 1], a[j + k * n]);
            if m == 0 {
                c.iter_mut().zip(u).for_each(|(c, &u)| *c = u * q);
            } else {
                c.iter_mut().zip(u).for_each(|(c, &u)| *c += u * q);
            }
        }
        out.extend(
            c.iter()
                .enumerate()
                .map(|(i, &v)| if i == j { v } else { v * sq2 }),
        );
    }
    out
}

/// Whether I + α·Δ is positive definite for the scaled step matrix Δ that
/// `step_component_inner` would pass to the eigensolve, i.e. whether α is at
/// most that component's bound.
#[allow(clippy::too_many_arguments)]
fn admits_component<T: FloatT>(
    direction: &[T],
    rx: &Matrix<T>,
    cache_a: Option<&mut ResidueCache>,
    Λisqrt: &[T],
    primal: bool,
    α: T,
    wm1: &mut Matrix<T>,
    wm2: &mut Matrix<T>,
    wm3: &mut Matrix<T>,
) -> bool {
    if direction.is_empty() {
        return true;
    }
    let shape = if primal {
        MatrixShape::T
    } else {
        MatrixShape::N
    };
    mul_Wx_mat(shape, direction, rx, cache_a, wm1, wm2, wm3);
    lrscale_symmetric(wm2, Λisqrt);
    admits(wm2, α, &mut wm1.data)
}

/// Whether I + α·Δ is positive definite (Δ symmetric), by an upper-triangle
/// Cholesky in `buf` (touches only the upper triangle of `delta`).
fn admits<T: FloatT>(delta: &Matrix<T>, α: T, buf: &mut Vec<T>) -> bool {
    let n = delta.nrows();
    buf.resize(n * n, T::zero());
    let src = delta.data();
    for j in 0..n {
        let col_off = j * n;
        for i in 0..j {
            buf[col_off + i] = src[col_off + i] * α;
        }
        buf[col_off + j] = src[col_off + j] * α + T::one();
    }
    let mut info = 0;
    T::xpotrf(b'U', n as i32, buf, n as i32, &mut info);
    info == 0
}

#[derive(Default)]
struct BlockLanczosScratch {
    q: Vec<f64>,
    w: Vec<f64>,
    h: Vec<f64>,
    t_mat: Vec<f64>,
    eig_mat: Vec<f64>,
    eig_vals: Vec<f64>,
    dsyev_work: Vec<f64>,
}

/// Deterministic pseudorandom starting block column `col_id` (length `n`).
fn fill_lanczos_seed(dst: &mut [f64], col_id: usize) {
    let salt = (col_id + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for (i, v) in dst.iter_mut().enumerate() {
        let h = (i.wrapping_mul(2654435761) ^ salt) % 997;
        *v = (h as f64 + 1.0) * if (i + col_id) % 2 == 0 { 1.0 } else { -1.0 };
    }
}

/// Orthonormalize `block` (`n × b`, column-major) against `prev` (`n × prev_cols`)
/// via CGS2 BLAS-3 `dgemm` and thin QR via CGS2 MGS. When `r_out` is `Some`,
/// writes the `b × b` upper-triangular factor `R` (where `block_in = block_out * R`).
/// On rank deflation with `r_out.is_some()`, replaces the deflated direction with
/// a deterministic orthogonal vector while keeping `R[c, c] = 0.0`.
#[allow(clippy::too_many_arguments)]
fn orthonormalize_block<const B: usize>(
    block: &mut [f64],
    prev: &[f64],
    n: usize,
    prev_cols: usize,
    h_buf: &mut [f64],
    mut r_out: Option<&mut [f64]>,
    seed_base: usize,
) -> bool {
    let ni = n as i32;
    let bi = B as i32;
    if prev_cols > 0 {
        let pi = prev_cols as i32;
        for _ in 0..2 {
            unsafe {
                blas::dgemm(
                    b'T', b'N', pi, bi, ni, 1.0, prev, ni, block, ni, 0.0, h_buf, pi,
                );
                blas::dgemm(
                    b'N', b'N', ni, bi, pi, -1.0, prev, ni, h_buf, pi, 1.0, block, ni,
                );
            }
        }
    }
    if let Some(r) = r_out.as_deref_mut() {
        r.fill(0.0);
    }
    for c in 0..B {
        for _ in 0..2 {
            for k in 0..c {
                let (left, right) = block.split_at_mut(c * n);
                let ck = &left[k * n..(k + 1) * n];
                let cc = &mut right[..n];
                let dot = unsafe { blas::ddot(ni, ck, 1, cc, 1) };
                unsafe { blas::daxpy(ni, -dot, ck, 1, cc, 1) };
                if let Some(r) = r_out.as_deref_mut() {
                    r[k + c * B] += dot;
                }
            }
        }
        let cc = &mut block[c * n..(c + 1) * n];
        let nrm = unsafe { blas::ddot(ni, cc, 1, cc, 1) }.sqrt();
        if !nrm.is_finite() {
            return false;
        }
        if nrm > 1e-13 {
            if let Some(r) = r_out.as_deref_mut() {
                r[c + c * B] = nrm;
            }
            let inv = nrm.recip();
            for v in cc.iter_mut() {
                *v *= inv;
            }
            continue;
        }
        // Deflate: on initial Q_0 we bail; on subsequent blocks inject a fresh
        // orthogonal unit vector while leaving R[c, c] = 0.
        if r_out.is_none() {
            return false;
        }
        fill_lanczos_seed(&mut block[c * n..(c + 1) * n], seed_base + c);
        for _ in 0..2 {
            if prev_cols > 0 {
                let pi = prev_cols as i32;
                let cur = &mut block[c * n..(c + 1) * n];
                unsafe {
                    blas::dgemv(b'T', ni, pi, 1.0, prev, ni, cur, 1, 0.0, h_buf, 1);
                    blas::dgemv(b'N', ni, pi, -1.0, prev, ni, h_buf, 1, 1.0, cur, 1);
                }
            }
            for k in 0..c {
                let (left, right) = block.split_at_mut(c * n);
                let ck = &left[k * n..(k + 1) * n];
                let cur = &mut right[..n];
                let dot = unsafe { blas::ddot(ni, ck, 1, cur, 1) };
                unsafe { blas::daxpy(ni, -dot, ck, 1, cur, 1) };
            }
        }
        let cc = &mut block[c * n..(c + 1) * n];
        let nrm2 = unsafe { blas::ddot(ni, cc, 1, cc, 1) }.sqrt();
        if !nrm2.is_finite() || nrm2 <= 1e-13 {
            return false;
        }
        let inv = nrm2.recip();
        for v in cc.iter_mut() {
            *v *= inv;
        }
    }
    true
}

fn admits_f64_raw(a: &[f64], n: usize, α: f64, buf: &mut Vec<f64>) -> bool {
    buf.resize(n * n, 0.0);
    for j in 0..n {
        let col_off = j * n;
        for i in 0..j {
            buf[col_off + i] = a[col_off + i] * α;
        }
        buf[col_off + j] = a[col_off + j] * α + 1.0;
    }
    let mut info = 0i32;
    f64::xpotrf(b'U', n as i32, buf, n as i32, &mut info);
    info == 0
}

fn lanczos_eigval_min_f64_raw(a: &[f64], n: usize, amax: f64, buf: &mut Vec<f64>) -> Option<f64> {
    const B: usize = 4;
    let max_steps = (n / B).min(12);
    if max_steps < 3 {
        return None;
    }
    let max_m = max_steps * B;
    let ni = n as i32;
    let bi = B as i32;
    crate::algebra::scratch::with_scratch(|sc: &mut BlockLanczosScratch| {
        sc.q.resize(max_m * n, 0.0);
        sc.w.resize(B * n, 0.0);
        sc.h.resize(max_m * B, 0.0);
        sc.t_mat.resize(max_m * max_m, 0.0);
        sc.t_mat[..max_m * max_m].fill(0.0);
        sc.eig_mat.resize(max_m * max_m, 0.0);
        sc.eig_vals.resize(max_m, 0.0);
        let work_len = (4 * max_m).max(1);
        sc.dsyev_work.resize(work_len, 0.0);

        for c in 0..B {
            fill_lanczos_seed(&mut sc.q[c * n..(c + 1) * n], c);
        }
        if !orthonormalize_block::<B>(&mut sc.q[..B * n], &[], n, 0, &mut sc.h, None, 0) {
            return None;
        }
        let mut b_prev = [0.0f64; B * B];
        let mut aj = [0.0f64; B * B];
        let mut b_cur = [0.0f64; B * B];

        let try_certify = |m_done: usize,
                           t_mat: &[f64],
                           b_last: &[f64; B * B],
                           eig_mat: &mut [f64],
                           eig_vals: &mut [f64],
                           work: &mut [f64],
                           buf: &mut Vec<f64>|
         -> Option<f64> {
            for c in 0..m_done {
                for r in 0..=c {
                    eig_mat[r + c * m_done] = t_mat[r + c * max_m];
                }
            }
            let mut info = 0i32;
            unsafe {
                lapack::dsyev(
                    b'V',
                    b'U',
                    m_done as i32,
                    &mut eig_mat[..m_done * m_done],
                    m_done as i32,
                    &mut eig_vals[..m_done],
                    work,
                    work.len() as i32,
                    &mut info,
                );
            }
            if info != 0 || !eig_vals[0].is_finite() || eig_vals[0] >= 0.0 {
                return None;
            }
            let lambda = eig_vals[0];
            let z_last = &eig_mat[m_done - B..m_done];
            let mut err_sq = 0.0f64;
            for r in 0..B {
                let mut s = 0.0f64;
                for c in 0..B {
                    s += b_last[r + c * B] * z_last[c];
                }
                err_sq += s * s;
            }
            let ritz_err = err_sq.sqrt();
            if ritz_err > 1e-8 * lambda.abs() {
                return None;
            }
            let αc = (-(1.0 - 1e-8) / lambda).min(amax);
            if admits_f64_raw(a, n, αc, buf) {
                Some(lambda / (1.0 - 1e-8))
            } else {
                None
            }
        };

        for j in 0..max_steps {
            let col0 = j * B;
            let qj = &sc.q[col0 * n..(col0 + B) * n];
            unsafe {
                blas::dgemm(
                    b'N', b'N', ni, bi, ni, 1.0, a, ni, qj, ni, 0.0, &mut sc.w, ni,
                );
            }
            if j > 0 {
                let q_prev = &sc.q[(col0 - B) * n..col0 * n];
                unsafe {
                    blas::dgemm(
                        b'N', b'T', ni, bi, bi, -1.0, q_prev, ni, &b_prev, bi, 1.0, &mut sc.w, ni,
                    );
                }
            }
            unsafe {
                blas::dgemm(
                    b'T', b'N', bi, bi, ni, 1.0, qj, ni, &sc.w, ni, 0.0, &mut aj, bi,
                );
            }
            for c in 0..B {
                for r in 0..=c {
                    let v = 0.5 * (aj[r + c * B] + aj[c + r * B]);
                    aj[r + c * B] = v;
                    aj[c + r * B] = v;
                    sc.t_mat[(col0 + r) + (col0 + c) * max_m] = v;
                }
            }
            unsafe {
                blas::dgemm(
                    b'N', b'N', ni, bi, bi, -1.0, qj, ni, &aj, bi, 1.0, &mut sc.w, ni,
                );
            }
            let prev_cols = col0 + B;
            if !orthonormalize_block::<B>(
                &mut sc.w[..B * n],
                &sc.q[..prev_cols * n],
                n,
                prev_cols,
                &mut sc.h,
                Some(&mut b_cur[..]),
                (j + 1) * B + 17,
            ) {
                return None;
            }
            let steps_done = j + 1;
            let m_done = steps_done * B;
            if steps_done == 3 || steps_done == 6 || steps_done == 9 || steps_done == max_steps {
                if let Some(certified) = try_certify(
                    m_done,
                    &sc.t_mat,
                    &b_cur,
                    &mut sc.eig_mat,
                    &mut sc.eig_vals,
                    &mut sc.dsyev_work,
                    buf,
                ) {
                    return Some(certified);
                }
            }
            if steps_done < max_steps {
                let next_col = col0 + B;
                for c in 0..B {
                    for r in 0..B {
                        sc.t_mat[(col0 + r) + (next_col + c) * max_m] = b_cur[c + r * B];
                    }
                }
                sc.q[next_col * n..(next_col + B) * n].copy_from_slice(&sc.w[..B * n]);
                b_prev = b_cur;
            }
        }
        None
    })
}

/// `dpotrf`-certified Block Lanczos (`B = 4`, BLAS-3 `dgemm`, zero per-call
/// heap allocations via TLS scratch) for large binary64 symmetric matrices.
fn lanczos_eigval_min_f64<T: FloatT>(delta: &Matrix<T>, αmax: T, buf: &mut Vec<T>) -> Option<T> {
    if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>() {
        return None;
    }
    let n = delta.nrows();
    if n < 128 {
        return None;
    }
    let amax = αmax.to_f64()?;
    // SAFETY: checked `T == f64`.
    let a = unsafe { std::slice::from_raw_parts(delta.data().as_ptr().cast::<f64>(), n * n) };
    let buf_f64 = unsafe { &mut *(buf as *mut Vec<T> as *mut Vec<f64>) };
    let val = lanczos_eigval_min_f64_raw(a, n, amax, buf_f64)?;
    T::from_f64(val)
}

fn step_length_psd_component<T>(
    workΔ: &mut Matrix<T>,
    engine: &mut EigEngine<T>,
    d: &[T],
    Λisqrt: &[T],
    αmax: T,
    work: &mut Vec<T>,
) -> T
where
    T: FloatT,
{
    if d.is_empty() {
        return αmax;
    }
    svec_to_mat(workΔ, d);
    lrscale_symmetric(workΔ, Λisqrt);
    step_length_psd_mat(workΔ, engine, αmax, work)
}

fn hypot_t<T: FloatT>(a: T, b: T) -> T {
    let (aa, bb) = (a.abs(), b.abs());
    let (hi, lo) = if aa >= bb { (aa, bb) } else { (bb, aa) };
    if hi == T::zero() {
        return T::zero();
    }
    let r = lo / hi;
    hi * r.mul_add(r, T::one()).sqrt()
}

fn step_length_psd_mat<T>(
    workΔ: &mut Matrix<T>,
    engine: &mut EigEngine<T>,
    αmax: T,
    work: &mut Vec<T>,
) -> T
where
    T: FloatT,
{
    if workΔ.nrows() == 2 {
        let a = workΔ[(0, 0)];
        let b = workΔ[(0, 1)];
        let c = workΔ[(1, 1)];
        let scale = a.abs().max(b.abs()).max(c.abs());
        if !scale.is_finite() {
            return T::zero();
        }
        if scale == T::zero() {
            return αmax;
        }
        let (as_, bs_, cs_) = (a / scale, b / scale, c / scale);
        let half: T = (0.5).as_T();
        let t = (as_ + cs_) * half;
        let d = (as_ - cs_) * half;
        let r = hypot_t(d, bs_);
        let γ_scaled = if t <= T::zero() {
            t - r
        } else {
            let tr = t + r;
            if tr == T::zero() {
                T::zero()
            } else {
                let det = if T::IS_MPFR {
                    T::dot_slices(&[as_, -bs_], &[cs_, bs_])
                } else {
                    as_.mul_add(cs_, -(bs_ * bs_))
                };
                det / tr
            }
        };
        let γ = γ_scaled * scale;
        if !γ.is_finite() {
            return T::zero();
        }
        return if γ < T::zero() {
            T::min(-γ.recip(), αmax)
        } else {
            αmax
        };
    }
    let γ = {
        let __ts = crate::receipt::start();
        // In binary64 a Cholesky shows a cap that does not bind about
        // 20× cheaper than the eigensolve.
        if !T::IS_MPFR && workΔ.nrows() > 3 && admits(workΔ, αmax, work) {
            crate::receipt::finish("cone_eigmin_capped", __ts);
            return αmax;
        }
        let fast = if T::IS_MPFR && workΔ.nrows() > 3 {
            eigval_min_f64(workΔ, αmax, work)
        } else if !T::IS_MPFR && workΔ.nrows() >= 128 {
            lanczos_eigval_min_f64(workΔ, αmax, work)
        } else {
            None
        };
        let v = match fast {
            Some(v) => Some(v),
            None => {
                let result = engine.eigval_min(workΔ, work);
                work.resize(workΔ.nrows() * workΔ.ncols(), T::zero());
                result.ok()
            }
        };
        crate::receipt::finish("cone_eigmin", __ts);
        // a failed eigensolve means an unusable direction: zero step
        match v {
            Some(v) => v,
            None => return T::zero(),
        }
    };

    if γ < T::zero() {
        T::min(-γ.recip(), αmax)
    } else {
        αmax
    }
}

/// Smallest eigenvalue of the full-precision scaled step matrix `Δ` from a
/// Float64 copy, when the step length it implies is certified to 1e-10
/// relative accuracy; `None` falls back to the full-precision solver.
///
/// Householder tridiagonalization and Sturm bisection are backward stable:
/// with the copy's rounding, the true λmin lies within
/// `B = 2(n+1)²ε‖Δ‖_F` of the computed one (a conservative bound). The step
/// `min(-1/λ, αmax)` then changes by at most `B / max(|λ|, 1/αmax)`
/// relatively. Step lengths are a free IPM parameter (the step is scaled by
/// the step fraction and kept interior), so this accuracy is ample.
/// Pure Rust: no shared BLAS/LAPACK state across the pool's threads.
///
/// When `B` is too coarse (on arch0 it misses by 1–10×, while the estimate
/// matches full precision to 1e-14), a full-precision Cholesky of
/// I + αc·Δ at αc = (1 − 1e-10)·min(−1/γ, αmax) decides instead: success
/// proves the true bound exceeds αc, so the returned step is above it by at
/// most 1e-10 relative, as on the a priori path. `buf` is its scratch.
fn eigval_min_f64<T: FloatT>(delta: &Matrix<T>, αmax: T, buf: &mut Vec<T>) -> Option<T> {
    let n = delta.nrows();
    // Scan only the upper triangle of symmetric `delta` to find `max_abs`.
    let src_data = delta.data();
    let mut max_abs = T::zero();
    for j in 0..n {
        let col = j * n;
        for i in 0..=j {
            let src = src_data[col + i];
            if !src.is_finite() {
                return None;
            }
            let ab = src.abs();
            if ab > max_abs {
                max_abs = ab;
            }
        }
    }
    if max_abs == T::zero() {
        return Some(T::zero());
    }
    // For MPFR, rescale by exact zero-multiply power of two `2^(-max_exp)`;
    // for binary64, divide by `max_abs` as before.
    let (mpfr_exp, inv_scale, use_recip) = if T::IS_MPFR {
        let (_, exp) = max_abs.frexp_f64()?;
        (Some(exp), T::one(), false)
    } else {
        let inv = max_abs.recip();
        (None, inv, inv.is_finite() && !inv.is_zero())
    };
    let (gamma_s, sumsq) = crate::algebra::scratch::with_scratch(|a: &mut Vec<f64>| -> Option<(f64, f64)> {
        a.resize(n * n, 0.0);
        let mut sumsq = 0f64;
        for j in 0..n {
            let col = j * n;
            for i in 0..=j {
                let src = src_data[col + i];
                let scaled = if let Some(exp) = mpfr_exp {
                    src.scale_pow2(-exp)
                } else if use_recip {
                    src * inv_scale
                } else {
                    src / max_abs
                };
                let v = scaled.to_f64()?;
                if !v.is_finite() {
                    return None;
                }
                a[col + i] = v;
                if i != j {
                    a[i * n + j] = v;
                    sumsq += 2.0 * v * v;
                } else {
                    sumsq += v * v;
                }
            }
        }
        let g = min_eigenvalue_f64(a, n)?;
        Some((g, sumsq))
    })?;
    let bound_s = 2.0 * ((n + 1) as f64).powi(2) * f64::EPSILON * sumsq.sqrt();
    let floor_s = if αmax > T::zero() && αmax.is_finite() {
        if let Some(exp) = mpfr_exp {
            let scaled = αmax.scale_pow2(exp);
            if scaled > T::zero() && scaled.is_finite() {
                scaled.recip().to_f64().unwrap_or(0.0)
            } else if let Some((am, ae)) = αmax.frexp_f64() {
                let total_exp = ae.saturating_add(exp);
                if total_exp < 1000 && total_exp > -1000 && am > 0.0 {
                    let p2 = f64::from_bits(((1023 - total_exp) as u64) << 52);
                    p2 / am
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            let denom = αmax * max_abs;
            if denom > T::zero() && denom.is_finite() {
                denom.recip().to_f64().unwrap_or(0.0)
            } else {
                0.0
            }
        }
    } else {
        0.0
    };
    let gamma = if let Some(exp) = mpfr_exp {
        T::from_f64(gamma_s)?.scale_pow2(exp)
    } else {
        T::from_f64(gamma_s)? * max_abs
    };
    if !gamma.is_finite() {
        return None;
    }
    if bound_s <= 1e-10 * gamma_s.abs().max(floor_s) {
        return Some(gamma);
    }
    let __ts = std::time::Instant::now();
    let one_m_tol = T::from_f64(1.0 - 1e-10)?;
    let one_p_tol = T::from_f64(1.0 + 1e-10)?;
    let binds = gamma < T::zero() && (-one_m_tol / gamma) < αmax;
    let αc = if binds { -one_m_tol / gamma } else { αmax };
    let certified = if admits(delta, αc, buf) {
        if binds {
            // Two-sided check: also ensure `gamma` is not spuriously too negative
            // from `f64` roundoff (which would shrink the step length).
            let α_hi = (-one_p_tol / gamma).min(αmax);
            !admits(delta, α_hi, buf)
        } else {
            true
        }
    } else {
        false
    };
    crate::receipt::phase("cone_eigmin_certify", __ts.elapsed());
    if certified {
        return Some(gamma);
    }
    // When `f64` loses `lambda_min` to much larger positive eigenvalues (common
    // in high-precision bootstrap SDPs), deflate eigenvalues > 2^-20 ||A||_F via
    // Ostrowski congruence `W = V^T A V` + Schur complement (RNS-BLAS Level-3)
    // and certify the refined bound on the original `delta` with `admits`.
    if n >= 24 {
        if let Some(refined) = refine_min_eig_deflate(delta, αmax, buf) {
            return Some(refined);
        }
    }
    None
}

fn syevr_all_f64(af: &mut [f64], n: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut w_f64 = vec![0.0f64; n];
    let mut z_f64 = vec![0.0f64; n * n];
    let mut isuppz = vec![0i32; 2 * n];
    let mut m_found = 0i32;
    let mut work_q = [0.0f64; 1];
    let mut iwork_q = [0i32; 1];
    let mut info = 0i32;
    let ni = n as i32;
    f64::xsyevr(
        b'V', b'A', b'U', ni, af, ni, 0.0, 0.0, 0, 0, 0.0, &mut m_found, &mut w_f64, &mut z_f64,
        ni, &mut isuppz, &mut work_q, -1, &mut iwork_q, -1, &mut info,
    );
    if info != 0 {
        return None;
    }
    let lwork = (work_q[0] as i32).max(1);
    let liwork = iwork_q[0].max(1);
    let mut work = vec![0.0f64; lwork as usize];
    let mut iwork = vec![0i32; liwork as usize];
    f64::xsyevr(
        b'V', b'A', b'U', ni, af, ni, 0.0, 0.0, 0, 0, 0.0, &mut m_found, &mut w_f64, &mut z_f64,
        ni, &mut isuppz, &mut work, lwork, &mut iwork, liwork, &mut info,
    );
    if info != 0 || m_found as usize != n {
        return None;
    }
    Some((w_f64, z_f64))
}

/// Multiprecision spectral deflation for `lambda_min(delta)` when large positive
/// eigenvalues obscure the smallest eigenvalue in `f64`.
fn refine_min_eig_deflate<T: FloatT>(delta: &Matrix<T>, αmax: T, buf: &mut Vec<T>) -> Option<T> {
    const DEFLATE_RATIO: f64 = 1.0 / ((1u64 << 20) as f64); // 2^-20
    const MAX_LEVELS: usize = 6;
    let mut cur_n = delta.nrows();
    let mut cur: Vec<T> = delta.data().to_vec();
    let one_m_tol = T::from_f64(1.0 - 1e-10)?;

    for _ in 0..MAX_LEVELS {
        let mut max_abs = T::zero();
        for &src in &cur {
            if !src.is_finite() {
                return None;
            }
            let ab = src.abs();
            if ab > max_abs {
                max_abs = ab;
            }
        }
        if max_abs == T::zero() {
            return Some(T::zero());
        }
        let inv_scale = max_abs.recip();
        let use_recip = inv_scale.is_finite() && !inv_scale.is_zero();
        let mut af = vec![0.0f64; cur_n * cur_n];
        let mut sumsq = 0.0f64;
        for j in 0..cur_n {
            for i in 0..cur_n {
                let s1 = cur[i + j * cur_n];
                let s2 = cur[j + i * cur_n];
                let sym = (s1 + s2) * T::from_f64(0.5)?;
                let sc = if use_recip {
                    sym * inv_scale
                } else {
                    sym / max_abs
                };
                let v = sc.to_f64()?;
                if !v.is_finite() {
                    return None;
                }
                af[i + j * cur_n] = v;
                sumsq += v * v;
            }
        }
        let frob = sumsq.sqrt();
        let (w_f64, z_f64) = syevr_all_f64(&mut af, cur_n)?;
        let gamma_s = w_f64[0];
        let bound_s = 2.0 * ((cur_n + 1) as f64).powi(2) * f64::EPSILON * frob;
        let floor_s = if αmax > T::zero() && αmax.is_finite() {
            let denom = αmax * max_abs;
            if denom > T::zero() && denom.is_finite() {
                denom.recip().to_f64().unwrap_or(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        if bound_s <= 1e-10 * gamma_s.abs().max(floor_s) {
            let gamma = T::from_f64(gamma_s)? * max_abs;
            let αc = if gamma < T::zero() {
                let cand = -one_m_tol / gamma;
                if cand < αmax {
                    cand
                } else {
                    αmax
                }
            } else {
                αmax
            };
            if admits(delta, αc, buf) {
                return Some(gamma);
            }
            return None;
        }
        let thresh = DEFLATE_RATIO * frob;
        let big_idx: Vec<usize> = (0..cur_n).filter(|&i| w_f64[i] > thresh).collect();
        let small_idx: Vec<usize> = (0..cur_n).filter(|&i| w_f64[i] <= thresh).collect();
        if big_idx.is_empty() || small_idx.is_empty() {
            return None;
        }
        let (nb, ns) = (big_idx.len(), small_idx.len());
        // Lift f64 eigenvectors into working precision: V = [V_big, V_small]
        let mut vm = vec![T::zero(); cur_n * cur_n];
        for (col_new, &col_old) in big_idx.iter().chain(small_idx.iter()).enumerate() {
            for r in 0..cur_n {
                vm[r + col_new * cur_n] = T::from_f64(z_f64[r + col_old * cur_n])?;
            }
        }
        let mut av = vec![T::zero(); cur_n * cur_n];
        T::xgemm(
            b'N',
            b'N',
            cur_n as i32,
            cur_n as i32,
            cur_n as i32,
            T::one(),
            &cur,
            cur_n as i32,
            &vm,
            cur_n as i32,
            T::zero(),
            &mut av,
            cur_n as i32,
        );
        let mut w = vec![T::zero(); cur_n * cur_n];
        T::xgemm(
            b'T',
            b'N',
            cur_n as i32,
            cur_n as i32,
            cur_n as i32,
            T::one(),
            &vm,
            cur_n as i32,
            &av,
            cur_n as i32,
            T::zero(),
            &mut w,
            cur_n as i32,
        );
        let half = T::from_f64(0.5)?;
        let mut w_bb = vec![T::zero(); nb * nb];
        for j in 0..nb {
            for i in j..nb {
                let v = (w[i + j * cur_n] + w[j + i * cur_n]) * half;
                w_bb[i + j * nb] = v;
                w_bb[j + i * nb] = v;
            }
        }
        let mut chol_info = 0i32;
        T::xpotrf(b'L', nb as i32, &mut w_bb, nb as i32, &mut chol_info);
        if chol_info != 0 {
            return None;
        }
        let mut w_bs = vec![T::zero(); nb * ns];
        for j in 0..ns {
            for i in 0..nb {
                w_bs[i + j * nb] = (w[i + (nb + j) * cur_n] + w[(nb + j) + i * cur_n]) * half;
            }
        }
        T::xtrsm_lower(nb, &w_bb, &mut w_bs, false);
        let mut schur = vec![T::zero(); ns * ns];
        for j in 0..ns {
            for i in 0..ns {
                schur[i + j * ns] =
                    (w[(nb + i) + (nb + j) * cur_n] + w[(nb + j) + (nb + i) * cur_n]) * half;
            }
        }
        T::xgemm(
            b'T',
            b'N',
            ns as i32,
            ns as i32,
            nb as i32,
            -T::one(),
            &w_bs,
            nb as i32,
            &w_bs,
            nb as i32,
            T::one(),
            &mut schur,
            ns as i32,
        );
        cur = schur;
        cur_n = ns;
    }
    None
}

/// Smallest eigenvalue of a symmetric matrix (`a` column-major, both
/// triangles stored; overwritten) by Householder tridiagonalization without
/// vectors and Sturm-count bisection.
fn min_eigenvalue_f64(a: &mut [f64], n: usize) -> Option<f64> {
    // Symmetric matrix: row-major indexing makes all inner `k` loops unit-stride!
    let at = |i: usize, j: usize| i * n + j;
    let mut d = vec![0f64; n];
    let mut e = vec![0f64; n];
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0f64;
        if l > 0 {
            let scale: f64 = (0..=l).map(|k| a[at(i, k)].abs()).sum();
            if scale == 0.0 {
                e[i] = a[at(i, l)];
            } else {
                for k in 0..=l {
                    a[at(i, k)] /= scale;
                    h += a[at(i, k)] * a[at(i, k)];
                }
                let f = a[at(i, l)];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                a[at(i, l)] = f - g;
                let mut f = 0f64;
                for j in 0..=l {
                    let mut g = 0f64;
                    for k in 0..=j {
                        g += a[at(j, k)] * a[at(i, k)];
                    }
                    for k in j + 1..=l {
                        g += a[at(k, j)] * a[at(i, k)];
                    }
                    e[j] = g / h;
                    f += e[j] * a[at(i, j)];
                }
                let hh = f / (h + h);
                for j in 0..=l {
                    let f = a[at(i, j)];
                    let g = e[j] - hh * f;
                    e[j] = g;
                    for k in 0..=j {
                        a[at(j, k)] -= f * e[k] + g * a[at(i, k)];
                    }
                }
            }
        } else {
            e[i] = a[at(i, l)];
        }
        d[i] = h;
    }
    // e[0] served as scratch above; it is not an off-diagonal entry.
    e[0] = 0.0;
    for i in 0..n {
        d[i] = a[at(i, i)];
    }
    // Eigenvalues below x (Sturm sequence of the tridiagonal d, e[1..]).
    let tiny = f64::MIN_POSITIVE / f64::EPSILON;
    let below = |x: f64| {
        let mut count = 0;
        let mut q = d[0] - x;
        for i in 0..n {
            if i > 0 {
                q = d[i] - x - e[i] * e[i] / q;
            }
            if q == 0.0 {
                q = -tiny;
            }
            if q < 0.0 {
                count += 1;
            }
        }
        count
    };
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n {
        let r = e[i].abs() + if i + 1 < n { e[i + 1].abs() } else { 0.0 };
        lo = lo.min(d[i] - r);
        hi = hi.max(d[i] + r);
    }
    if !lo.is_finite() || !hi.is_finite() {
        return None;
    }
    let width = (hi - lo).max(hi.abs().max(lo.abs()) * f64::EPSILON);
    lo -= width * f64::EPSILON;
    hi += width * f64::EPSILON;
    for _ in 0..128 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if below(mid) >= 1 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

// `svec_to_mat` already mirrors this matrix, and congruence uses the same
// diagonal vector on both sides. Scale each symmetric pair once to avoid
// duplicate high-precision multiplications.
fn lrscale_symmetric<T>(matrix: &mut Matrix<T>, d: &[T])
where
    T: FloatT,
{
    let n = matrix.nrows();
    debug_assert_eq!(matrix.ncols(), n);
    debug_assert_eq!(d.len(), n);
    for col in 0..n {
        for row in 0..=col {
            matrix[(row, col)] *= d[row] * d[col];
            if row != col {
                matrix[(col, row)] = matrix[(row, col)];
            }
        }
    }
}

// Direct packed form of the existing symmetric Kronecker formula. Columns
// follow svec's upper-triangular order; each operator column writes only rows
// 0..=col, exactly matching Symmetric::pack_triu. Mirroring A once into TLS
// scratch gives contiguous, branchless inner loops over every column.
fn skron_packed<T>(out: &mut [T], A: &Symmetric<Matrix<T>>)
where
    T: FloatT,
{
    assert!(A.is_triu_src());
    let n = A.nrows();
    assert_eq!(out.len(), triangular_number(triangular_number(n)));
    let sqrt2 = T::SQRT_2();
    crate::algebra::scratch::with_scratch(|g: &mut Vec<T>| {
        g.resize(n * n, T::zero());
        for j in 0..n {
            for i in 0..=j {
                let v = A[(i, j)];
                g[i + j * n] = v;
                g[j + i * n] = v;
            }
        }
        let mut index = 0;
        for l in 0..n {
            let gl = &g[l * n..(l + 1) * n];
            let All = gl[l];
            for k in 0..l {
                let gk = &g[k * n..(k + 1) * n];
                // k != l: j in 0..l covers all i in 0..=j; j == l covers i in 0..=k.
                for j in 0..l {
                    let Ajl = gl[j];
                    let Ajk = gk[j];
                    for i in 0..j {
                        out[index] = gk[i] * Ajl + gl[i] * Ajk;
                        index += 1;
                    }
                    out[index] = sqrt2 * Ajl * Ajk;
                    index += 1;
                }
                let Alk = gl[k];
                for i in 0..=k {
                    out[index] = gk[i] * All + gl[i] * Alk;
                    index += 1;
                }
            }
            // k == l: j in 0..=l covers all i in 0..=j.
            for j in 0..=l {
                let Ajl = gl[j];
                for i in 0..j {
                    out[index] = sqrt2 * gl[i] * Ajl;
                    index += 1;
                }
                out[index] = Ajl * Ajl;
                index += 1;
            }
        }
    });
}

// Retain the upstream full-matrix implementation only as a test reference.
#[cfg(test)]
// produce the upper triangular part of the Symmetric Kronecker product of
// a symmtric matrix A with itself, i.e. triu(A ⊗_s A)
fn skron<T>(out: &mut Matrix<T>, A: &Symmetric<Matrix<T>>)
where
    T: FloatT,
{
    // A is symmetric, so we can use the triu() method
    assert!(A.is_triu_src());

    let sqrt2 = T::SQRT_2();
    let n = A.nrows();

    let mut col = 0;
    for l in 0..n {
        for k in 0..=l {
            let mut row = 0;
            let kl_eq = k == l;

            for j in 0..n {
                let Ajl = A[(j, l)];
                let Ajk = A[(j, k)];

                for i in 0..=j {
                    if row > col {
                        break;
                    }

                    let ij_eq = i == j;

                    out[(row, col)] = {
                        match (ij_eq, kl_eq) {
                            (false, false) => A[(i, k)] * Ajl + A[(i, l)] * Ajk,
                            (true, false) => sqrt2 * Ajl * Ajk,
                            (false, true) => sqrt2 * A[(i, l)] * Ajk,
                            (true, true) => Ajl * Ajl,
                        }
                    };

                    row += 1;
                } //end i
            } //end j
            col += 1;
        } //end k
    } //end l
}
