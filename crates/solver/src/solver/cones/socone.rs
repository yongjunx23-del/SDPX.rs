use super::*;
use crate::algebra::*;

// -------------------------------------
// Second order Cone
// -------------------------------------

pub struct SecondOrderConeSparseData<T> {
    //vectors for rank 2 update representation of W^2
    pub u: Vec<T>,
    pub v: Vec<T>,

    //additional scalar terms for rank-2 rep
    pub d: T,
}

impl<T> SecondOrderConeSparseData<T>
where
    T: FloatT,
{
    pub fn new(dim: usize) -> Self {
        Self {
            u: vec![T::zero(); dim],
            v: vec![T::zero(); dim],
            d: T::one(),
        }
    }
}

pub struct SecondOrderCone<T> {
    pub dim: usize,
    // Single contiguous allocation `[w (dim), λ (dim)]` avoiding two heap
    // allocations per SOC while keeping `SupportedCone<T>` compact at wide
    // precisions.
    buf: Box<[T]>,
    pub η: T,
    pub sparse_data: Option<SecondOrderConeSparseData<T>>,
}

impl<T> SecondOrderCone<T>
where
    T: FloatT,
{
    pub fn new(dim: usize) -> Self {
        const SOC_NO_EXPANSION_MAX_SIZE: usize = 4;

        assert!(dim >= 2);

        let buf = vec![T::zero(); 2 * dim].into_boxed_slice();
        let η = T::zero();

        let sparse_data = {
            if dim > SOC_NO_EXPANSION_MAX_SIZE {
                Some(SecondOrderConeSparseData::new(dim))
            } else {
                None
            }
        };

        Self {
            dim,
            buf,
            η,
            sparse_data,
        }
    }

    #[inline(always)]
    pub(crate) fn w(&self) -> &[T] {
        &self.buf[..self.dim]
    }

    #[inline(always)]
    fn lambda(&self) -> &[T] {
        &self.buf[self.dim..]
    }

    #[inline(always)]
    fn w_and_lambda_mut(&mut self) -> (&mut [T], &mut [T]) {
        self.buf.split_at_mut(self.dim)
    }
}

impl<T> Cone<T> for SecondOrderCone<T>
where
    T: FloatT,
{
    fn degree(&self) -> usize {
        // degree = 1 for SOC, since e'*e = 1
        1
    }

    fn numel(&self) -> usize {
        self.dim
    }

    fn is_symmetric(&self) -> bool {
        true
    }

    fn is_sparse_expandable(&self) -> bool {
        self.sparse_data.is_some()
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        δ.copy_from(e).recip().scale(e.mean());

        true // scalar equilibration
    }

    // functions relating to unit vectors and cone initialization
    fn margins(&mut self, z: &mut [T], _pd: PrimalOrDualCone) -> (T, T) {
        let α = z[0] - z[1..].norm();
        let β = T::max(T::zero(), α);
        (α, β)
    }

    fn scaled_unit_shift(&self, z: &mut [T], α: T, _pd: PrimalOrDualCone) {
        z[0] += α;
    }

    fn unit_initialization(&self, z: &mut [T], s: &mut [T]) {
        s.fill(T::zero());
        z.fill(T::zero());
        self.scaled_unit_shift(s, T::one(), PrimalOrDualCone::PrimalCone);
        self.scaled_unit_shift(z, T::one(), PrimalOrDualCone::DualCone);
    }

    fn set_identity_scaling(&mut self) {
        let dim = self.dim;
        self.buf[..dim].fill(T::zero());
        self.buf[0] = T::one();
        self.η = T::one();

        if let Some(sparse_data) = &mut self.sparse_data {
            sparse_data.d = (0.5).as_T();
            sparse_data.u.fill(T::zero());
            sparse_data.u[0] = T::FRAC_1_SQRT_2();
            sparse_data.v.fill(T::zero());
        }
    }

    fn update_scaling(&mut self, s: &[T], z: &[T], _μ: T) -> bool {
        let two: T = (2.0).as_T();
        let half: T = (0.5).as_T();

        //first calculate the scaled vector w
        let zscale = _sqrt_soc_residual(z);
        let sscale = _sqrt_soc_residual(s);

        // Fail if either s or z is not an interior point or its determinant overflowed.
        if !(zscale.is_finite() && zscale > T::zero() && sscale.is_finite() && sscale > T::zero()) {
            return false;
        }

        //the leading scalar term for W^TW
        self.η = T::sqrt(sscale / zscale);
        if !(self.η.is_finite() && self.η > T::zero()) {
            return false;
        }

        // construct w and normalize in one fused pass
        let sinv = sscale.recip();
        let zinv = zscale.recip();
        let s0_norm = s[0] * sinv;
        let z0_norm = z[0] * zinv;
        let dim = self.dim;
        let (w, lam) = self.w_and_lambda_mut();
        w[0] = s0_norm + z0_norm;
        if dim == 3 {
            w[1] = s[1] * sinv - z[1] * zinv;
            w[2] = s[2] * sinv - z[2] * zinv;
        } else {
            for ((wi, &si), &zi) in w[1..].iter_mut().zip(&s[1..]).zip(&z[1..]) {
                *wi = si * sinv - zi * zinv;
            }
        }

        let wscale = _sqrt_soc_residual(w);
        // Fail if w is not an interior point or overflowed.
        if !(wscale.is_finite() && wscale > T::zero()) {
            return false;
        }
        let winv = wscale.recip();
        w.scale(winv);
        let w1sq = w[1..].sumsq();

        // try to force badly scaled w to come out normalized
        w[0] = T::sqrt(T::one() + w1sq);

        // Compute the scaling point λ = Wz = W^{-T}s in one fused pass.
        let γ = half * wscale;
        let sz_root = T::sqrt(sscale * zscale);
        lam[0] = γ * sz_root;
        let denom_inv = T::recip(s0_norm + z0_norm + two * γ) * sz_root;
        let cs = (γ + z0_norm) * sinv * denom_inv;
        let cz = (γ + s0_norm) * zinv * denom_inv;
        if dim == 3 {
            lam[1] = cs * s[1] + cz * z[1];
            lam[2] = cs * s[2] + cz * z[2];
        } else {
            for ((li, &si), &zi) in lam[1..].iter_mut().zip(&s[1..]).zip(&z[1..]) {
                *li = cs * si + cz * zi;
            }
        }

        // Populate sparse expansion terms if allocated
        if let Some(sparse_data) = &mut self.sparse_data {
            let w = &self.buf[..dim];
            //various intermediate calcs for u,v,d,η
            let α = two * w[0];

            //Scalar d is the upper LH corner of the diagonal
            //term in the rank-2 update form of W^TW
            let wsq = w[0] * w[0] + w1sq;
            let wsqinv = wsq.recip();
            sparse_data.d = half * wsqinv;

            //the vectors for the rank two update
            //representation of W^TW
            let u0 = T::sqrt(wsq - sparse_data.d);
            let u1 = α / u0;
            let v0 = T::zero();
            let v1 = T::sqrt(two * (two + wsqinv) / (two * wsq - wsqinv));

            sparse_data.u[0] = u0;
            sparse_data.u[1..].axpby(u1, &w[1..], T::zero());
            sparse_data.v[0] = v0;
            sparse_data.v[1..].axpby(v1, &w[1..], T::zero());
            if !(sparse_data.d.is_finite()
                && sparse_data.u.is_finite()
                && sparse_data.v.is_finite())
            {
                return false;
            }
        }

        // Verify that the SOC KKT metric assembled by `get_Hs()` and
        // `csc_update_sparsecone()` is finite, using the exact floating-point
        // expressions written into the KKT matrix.
        let eta_sq = self.η * self.η;
        let metric_ok = if let Some(sparse_data) = &self.sparse_data {
            let neg_eta_sq = -eta_sq;
            (eta_sq * sparse_data.d).is_finite()
                && sparse_data.u.iter().all(|&x| (neg_eta_sq * x).is_finite())
                && sparse_data.v.iter().all(|&x| (neg_eta_sq * x).is_finite())
        } else {
            let w0 = self.w()[0];
            let h00_factor =
                (T::SQRT_2() * w0 - T::one()) * (T::SQRT_2() * w0 + T::one());
            let h_diag_bound = (two * w0 * w0 + T::one()) * eta_sq;
            (h00_factor * eta_sq).is_finite() && h_diag_bound.is_finite()
        };
        self.η.is_finite()
            && eta_sq.is_finite()
            && metric_ok
            && self.w().is_finite()
            && self.lambda().is_finite()
    }

    fn Hs_is_diagonal(&self) -> bool {
        self.is_sparse_expandable()
    }

    fn get_Hs(&self, Hsblock: &mut [T]) {
        let eta2 = self.η * self.η;
        if let Some(sparse_data) = &self.sparse_data {
            // For sparse form, we are returning here the diagonal D block
            // from the sparse representation of W^TW, but not the
            // extra two entries at the bottom right of the block.
            Hsblock.fill(eta2);
            Hsblock[0] *= sparse_data.d;
        } else if self.dim == 3 {
            let w = self.w();
            let (w0, w1, w2) = (w[0], w[1], w[2]);
            let two: T = (2.).as_T();
            let one = T::one();
            Hsblock[0] = ((T::SQRT_2() * w0 - one) * (T::SQRT_2() * w0 + one)) * eta2;
            Hsblock[1] = (two * w0 * w1) * eta2;
            Hsblock[2] = (two * w1 * w1 + one) * eta2;
            Hsblock[3] = (two * w0 * w2) * eta2;
            Hsblock[4] = (two * w1 * w2) * eta2;
            Hsblock[5] = (two * w2 * w2 + one) * eta2;
        } else {
            // for dense form, we return H = \eta^2 (2*ww^T - J), where
            // J = diag(1,-I).  We are packing into dense triu form
            let w = self.w();

            // 2 * w[0]^2 - 1., avoiding bad cancellations
            Hsblock[0] =
                (T::SQRT_2() * w[0] - T::one()) * (T::SQRT_2() * w[0] + T::one());

            let mut hidx = 1;
            let two: T = (2.).as_T();

            for col in 1..self.dim {
                let wcol = w[col];
                for row in 0..=col {
                    Hsblock[hidx] = two * w[row] * wcol;
                    hidx += 1
                }
                //go back to add the offset term from J
                Hsblock[hidx - 1] += T::one()
            }
            Hsblock.scale(eta2);
        }
    }

    fn mul_Hs(&mut self, y: &mut [T], x: &[T], _work: &mut [T]) {
        let eta2 = self.η * self.η;
        let w = self.w();
        let c = w.dot(x) * (2.).as_T() * eta2;
        if self.dim == 3 {
            y[0] = c * w[0] - eta2 * x[0];
            y[1] = eta2 * x[1] + c * w[1];
            y[2] = eta2 * x[2] + c * w[2];
            return;
        }
        y[0] = c * w[0] - eta2 * x[0];
        for ((yi, &xi), &wi) in y[1..].iter_mut().zip(&x[1..]).zip(&w[1..]) {
            *yi = eta2 * xi + c * wi;
        }
    }

    fn affine_ds(&self, ds: &mut [T], _s: &[T]) {
        let lam = self.lambda();
        _circ_op(ds, lam, lam);
    }

    fn combined_ds_shift(&mut self, shift: &mut [T], step_z: &mut [T], step_s: &mut [T], σμ: T) {
        self._combined_ds_shift_symmetric(shift, step_z, step_s, σμ);
    }

    fn Δs_from_Δz_offset(&mut self, out: &mut [T], ds: &[T], _work: &mut [T], z: &[T]) {
        // out = Wᵀ(λ \ ds).  Below is equivalent,
        // but appears to be a little more stable

        let resz = _soc_residual(z);
        let w = self.w();
        let lam = self.lambda();

        let λ1ds1 = lam[1..].dot(&ds[1..]);
        let w1ds1 = w[1..].dot(&ds[1..]);

        let linv = lam[0].recip();
        let cz = (lam[0] * ds[0] - λ1ds1) / resz * linv;
        let ceta = self.η * linv;
        let cw = ceta * (w1ds1 / (T::one() + w[0]));

        out[0] = cz * z[0] + ceta * w1ds1;
        if self.dim == 3 {
            out[1] = -cz * z[1] + ceta * ds[1] + cw * w[1];
            out[2] = -cz * z[2] + ceta * ds[2] + cw * w[2];
        } else {
            for (outi, &zi, &dsi, &wi) in
                izip!(out[1..].iter_mut(), &z[1..], &ds[1..], &w[1..])
            {
                *outi = -cz * zi + ceta * dsi + cw * wi;
            }
        }
    }

    fn step_length(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        _settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        let αz = _step_length_soc_component(z, dz, αmax);
        let αs = _step_length_soc_component(s, ds, αmax);

        (αz, αs)
    }
}

// ---------------------------------------------
// operations supported by symmetric cones only
// ---------------------------------------------

impl<T> SymmetricCone<T> for SecondOrderCone<T>
where
    T: FloatT,
{
    fn λ_inv_circ_op(&mut self, x: &mut [T], z: &[T]) {
        _inv_circ_op(x, self.lambda(), z);
    }

    fn mul_W(&mut self, _is_transpose: MatrixShape, y: &mut [T], x: &[T], α: T, β: T) {
        // symmetric, so ignore transpose
        _soc_mul_W_inner(y, x, α, β, self.w(), self.η);
    }

    fn mul_Winv(&mut self, _is_transpose: MatrixShape, y: &mut [T], x: &[T], α: T, β: T) {
        _soc_mul_Winv_inner(y, x, α, β, self.w(), self.η);
    }
}

// ---------------------------------------------
// Jordan algebra operations for symmetric cones
// ---------------------------------------------

impl<T> JordanAlgebra<T> for SecondOrderCone<T>
where
    T: FloatT,
{
    fn circ_op(&mut self, x: &mut [T], y: &[T], z: &[T]) {
        _circ_op(x, y, z);
    }
}

// circ ops don't use self for this cone, so put the actual
// implementations outside so that they can be called by
// other functions with entering borrow check hell

fn _circ_op<T>(x: &mut [T], y: &[T], z: &[T])
where
    T: FloatT,
{
    x[0] = y.dot(z);
    let (y0, z0) = (y[0], z[0]);
    x[1..].waxpby(y0, &z[1..], z0, &y[1..]);
}

fn _inv_circ_op<T>(x: &mut [T], y: &[T], z: &[T])
where
    T: FloatT,
{
    let p = _soc_residual(y);
    let pinv = T::recip(p);
    let v = y[1..].dot(&z[1..]);

    x[0] = (y[0] * z[0] - v) * pinv;

    let c1 = pinv * (v / y[0] - z[0]);
    let c2 = T::recip(y[0]);
    x[1..].waxpby(c1, &y[1..], c2, &z[1..]);
}

// ---------------------------------------------
// internal operations for second order cones
// ---------------------------------------------

fn _soc_residual<T>(z: &[T]) -> T
where
    T: FloatT,
{
    let z1norm = z[1..].norm();
    (z[0] - z1norm) * (z[0] + z1norm)
}

fn _sqrt_soc_residual<T>(z: &[T]) -> T
where
    T: FloatT,
{
    let res = _soc_residual(z);
    if res > T::zero() {
        T::sqrt(res)
    } else {
        T::zero()
    }
}

// find the maximum step length α≥0 so that
// x + αy stays in the SOC
fn _step_length_soc_component<T>(x: &[T], y: &[T], αmax: T) -> T
where
    T: FloatT,
{
    let mut αmax = αmax;

    // upper bound the step length by the maximum allowable
    // step length for the scalar part of the cone
    if x[0] >= T::zero() && y[0] < T::zero() {
        αmax = T::min(αmax, -x[0] / y[0]);
    }

    // assume that x is in the SOC, and find the minimum positive root
    // of the quadratic equation:  ||x₁+αy₁||^2 = (x₀ + αy₀)^2

    let two: T = (2.).as_T();
    let four: T = (4.).as_T();

    let a = _soc_residual(y); //NB: could be negative
    let b = two * (x[0] * y[0] - x[1..].dot(&y[1..]));
    let c = T::max(T::zero(), _soc_residual(x)); //should be ≥0
    let d = b * b - four * a * c;

    if c < T::zero() {
        // This should never be reachable since c ≥ 0 above
        panic!("starting point of line search not in SOC");
    }

    #[allow(clippy::if_same_then_else)] // allows explanation of separate cases
    if (a > T::zero() && b > T::zero()) || d < T::zero() {
        //all negative roots / complex root pair
        //-> infinite step length
        return αmax;
    } else if a.is_zero() {
        // Linear case q(α) = b·α + c = 0 (y on the boundary of K or −K).
        // When y ∈ ∂(−K), b < 0 and the boundary is reached at α = -c / b.
        return if b < T::zero() {
            T::min(αmax, -c / b)
        } else {
            αmax
        };
    } else if c.is_zero() {
        // Initial point on the cone boundary: q(α) = α·(a·α + b) ≥ 0.
        // If b < 0 the ray leaves K immediately (even when y ∈ −int K has a > 0);
        // if b ≥ 0 and a < 0 the ray re-exits at α = -b / a.
        return if b < T::zero() {
            T::zero()
        } else if a >= T::zero() {
            αmax
        } else {
            T::min(αmax, -b / a)
        };
    }

    // if we got this far then we need to calculate a pair
    // of real roots and choose the smallest positive one.
    // We need to be cautious about cancellations though.
    // See §1.4: Goldberg, ACM Computing Surveys, 1991
    // https://dl.acm.org/doi/pdf/10.1145/103162.103163

    let t = {
        if b >= T::zero() {
            -b - T::sqrt(d)
        } else {
            -b + T::sqrt(d)
        }
    };

    let r1: T = (two * c) / t;
    let r2: T = t / (two * a);

    // return the minimum positive root, up to αmax
    let r1 = if r1 < T::zero() { T::infinity() } else { r1 };
    let r2 = if r2 < T::zero() { T::infinity() } else { r2 };

    T::min(αmax, T::min(r1, r2))
}

// Must move the actual implementations of W*x to an outside
// fcn.  The operation λ = Wz produces a borrow conflict
// otherwise because λ is part of the cone's internal data
// and we can't borrow self and &mut λ at the same time.
// Could also have been done using std::mem::take

#[allow(non_snake_case)]
fn _soc_mul_W_inner<T>(y: &mut [T], x: &[T], α: T, β: T, w: &[T], η: T)
where
    T: FloatT,
{
    let ζ = w[1..].dot(&x[1..]);
    if x.len() == 3 {
        let (w0, w1, w2) = (w[0], w[1], w[2]);
        let c = x[0] + ζ / (T::one() + w0);
        let aη = α * η;
        let aηc = aη * c;
        let r0 = aη * (w0 * x[0] + ζ);
        let r1 = aηc * w1 + aη * x[1];
        let r2 = aηc * w2 + aη * x[2];
        if β == T::zero() {
            y[0] = r0;
            y[1] = r1;
            y[2] = r2;
        } else if β == T::one() {
            y[0] += r0;
            y[1] += r1;
            y[2] += r2;
        } else {
            y[0] = r0 + β * y[0];
            y[1] = r1 + β * y[1];
            y[2] = r2 + β * y[2];
        }
        return;
    }
    // use the fast product method from ECOS ECC paper
    let c = x[0] + ζ / (T::one() + w[0]);
    let aη = α * η;
    let aηc = aη * c;

    if β == T::zero() {
        y[0] = aη * (w[0] * x[0] + ζ);
        for ((yi, &wi), &xi) in y[1..].iter_mut().zip(&w[1..]).zip(&x[1..]) {
            *yi = aηc * wi + aη * xi;
        }
    } else if β == T::one() {
        y[0] += aη * (w[0] * x[0] + ζ);
        for ((yi, &wi), &xi) in y[1..].iter_mut().zip(&w[1..]).zip(&x[1..]) {
            *yi += aηc * wi + aη * xi;
        }
    } else {
        y[0] = aη * (w[0] * x[0] + ζ) + β * y[0];
        for ((yi, &wi), &xi) in y[1..].iter_mut().zip(&w[1..]).zip(&x[1..]) {
            *yi = aηc * wi + aη * xi + β * *yi;
        }
    }
}

fn _soc_mul_Winv_inner<T>(y: &mut [T], x: &[T], α: T, β: T, w: &[T], η: T)
where
    T: FloatT,
{
    let ζ = w[1..].dot(&x[1..]);
    if x.len() == 3 {
        let (w0, w1, w2) = (w[0], w[1], w[2]);
        let c = -x[0] + ζ / (T::one() + w0);
        let a_η = α / η;
        let a_ηc = a_η * c;
        let r0 = a_η * (w0 * x[0] - ζ);
        let r1 = a_ηc * w1 + a_η * x[1];
        let r2 = a_ηc * w2 + a_η * x[2];
        if β == T::zero() {
            y[0] = r0;
            y[1] = r1;
            y[2] = r2;
        } else if β == T::one() {
            y[0] += r0;
            y[1] += r1;
            y[2] += r2;
        } else {
            y[0] = r0 + β * y[0];
            y[1] = r1 + β * y[1];
            y[2] = r2 + β * y[2];
        }
        return;
    }
    // use the fast inverse product method from ECOS ECC paper
    let c = -x[0] + ζ / (T::one() + w[0]);
    let a_η = α / η;
    let a_ηc = a_η * c;

    if β == T::zero() {
        y[0] = a_η * (w[0] * x[0] - ζ);
        for ((yi, &wi), &xi) in y[1..].iter_mut().zip(&w[1..]).zip(&x[1..]) {
            *yi = a_ηc * wi + a_η * xi;
        }
    } else if β == T::one() {
        y[0] += a_η * (w[0] * x[0] - ζ);
        for ((yi, &wi), &xi) in y[1..].iter_mut().zip(&w[1..]).zip(&x[1..]) {
            *yi += a_ηc * wi + a_η * xi;
        }
    } else {
        y[0] = a_η * (w[0] * x[0] - ζ) + β * y[0];
        for ((yi, &wi), &xi) in y[1..].iter_mut().zip(&w[1..]).zip(&x[1..]) {
            *yi = a_ηc * wi + a_η * xi + β * *yi;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_length_soc_edge_cases_negative_cone_direction() {
        // Case 1: a == 0 (y on boundary of -K), b < 0 -> exact hit at α = -c / b = 1.
        let a1 = _step_length_soc_component(&[2.0_f64, 0.0], &[-1.0, 1.0], 10.0);
        assert!((a1 - 1.0).abs() < 1e-14, "expected 1.0, got {a1}");

        // Case 2: c == 0 (x on ∂K), y in -int(K) (a > 0, b < 0) -> must exit immediately (α = 0).
        let a2 = _step_length_soc_component(&[1.0_f64, 1.0], &[-2.0, 1.0], 10.0);
        assert_eq!(a2, 0.0);

        // Case 3: c == 0 (x on ∂K), a < 0, b > 0 -> ray crosses interior and exits at -b / a = 2.
        let a3 = _step_length_soc_component(&[1.0_f64, 1.0], &[0.0, -1.0], 10.0);
        assert!((a3 - 2.0).abs() < 1e-14, "expected 2.0, got {a3}");

        // Case 4: c == 0, a == 0, b < 0 -> α = 0.
        let a4 = _step_length_soc_component(&[1.0_f64, 1.0], &[-1.0, 1.0], 10.0);
        assert_eq!(a4, 0.0);
    }
}
