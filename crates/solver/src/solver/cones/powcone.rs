use super::*;
use crate::algebra::*;

// -------------------------------------
// Power Cone
// -------------------------------------

pub struct PowerCone<T> {
    // power defining the cone
    α: T,
    // Hessian of the dual barrier at z
    H_dual: DenseMatrixSym3<T>,

    // scaling matrix, i.e. μH(z)
    pub(crate) Hs: DenseMatrixSym3<T>,

    // gradient of the dual barrier at z
    grad: [T; 3],

    // holds copy of z at scaling point
    z: [T; 3],
}

impl<T> PowerCone<T>
where
    T: FloatT,
{
    pub fn new(α: T) -> Self {
        Self {
            α,
            H_dual: DenseMatrixSym3::zeros(),
            Hs: DenseMatrixSym3::zeros(),
            grad: [T::zero(); 3],
            z: [T::zero(); 3],
        }
    }
}

impl<T> Cone<T> for PowerCone<T>
where
    T: FloatT,
{
    fn degree(&self) -> usize {
        3
    }

    fn numel(&self) -> usize {
        3
    }

    fn is_symmetric(&self) -> bool {
        false
    }

    fn is_sparse_expandable(&self) -> bool {
        false
    }

    fn allows_primal_dual_scaling(&self) -> bool {
        true
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        δ.copy_from(e).recip().scale(e.mean());
        true // scalar equilibration
    }

    fn margins(&mut self, _z: &mut [T], _pd: PrimalOrDualCone) -> (T, T) {
        // We should never end up shifting to this cone, since
        // asymmetric problems should always use unit_initialization
        unreachable!();
    }
    fn scaled_unit_shift(&self, _z: &mut [T], _α: T, _pd: PrimalOrDualCone) {
        // We should never end up shifting to this cone, since
        // asymmetric problems should always use unit_initialization
        unreachable!();
    }

    fn unit_initialization(&self, z: &mut [T], s: &mut [T]) {
        let α = self.α;

        s[0] = (T::one() + α).sqrt();
        s[1] = (T::one() + (T::one() - α)).sqrt();
        s[2] = T::zero();

        (z[0], z[1], z[2]) = (s[0], s[1], s[2]);
    }

    fn set_identity_scaling(&mut self) {
        // We should never use identity scaling because
        // we never want to allow symmetric initialization
        unreachable!();
    }

    fn update_scaling(
        &mut self,
        s: &[T],
        z: &[T],
        μ: T,
        scaling_strategy: ScalingStrategy,
    ) -> bool {
        // update both gradient and Hessian for function f*(z) at the point z
        self.update_dual_grad_H(z);

        // update the scaling matrix Hs
        self.update_Hs(s, z, μ, scaling_strategy);

        // K.z .= z
        self.z.copy_from(z);

        true
    }

    fn Hs_is_diagonal(&self) -> bool {
        false
    }

    fn get_Hs(&self, Hsblock: &mut [T]) {
        // Hs data is already in packed triu form, so just copy
        Hsblock.copy_from(&self.Hs.data);
    }

    fn mul_Hs(&mut self, y: &mut [T], x: &[T], _work: &mut [T]) {
        self.Hs.mul(y, x);
    }

    fn affine_ds(&self, ds: &mut [T], s: &[T]) {
        ds.copy_from(s);
    }

    fn combined_ds_shift(&mut self, shift: &mut [T], step_z: &mut [T], step_s: &mut [T], σμ: T) {
        //3rd order correction requires input variables.z

        let mut η = [T::zero(); 3];
        self.higher_correction(&mut η, step_s, step_z);

        for i in 0..3 {
            shift[i] = self.grad[i] * σμ - η[i];
        }
    }

    fn Δs_from_Δz_offset(&mut self, out: &mut [T], ds: &[T], _work: &mut [T], _z: &[T]) {
        out.copy_from(ds);
    }

    fn step_length(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        let step = settings.linesearch_backtrack_step;
        let αmin = settings.min_terminate_step_length;
        let mut work = [T::zero(); 3];

        let _is_prim_feasible_fcn = |s: &[T]| -> bool { self.is_primal_feasible(s) };
        let _is_dual_feasible_fcn = |s: &[T]| -> bool { self.is_dual_feasible(s) };

        let α = self.α;
        let αz = backtrack_search_screened(
            dz,
            z,
            αmax,
            αmin,
            step,
            _is_dual_feasible_fcn,
            pow_dual_screen,
            α,
            &mut work,
        );
        let αs = backtrack_search_screened(
            ds,
            s,
            αmax,
            αmin,
            step,
            _is_prim_feasible_fcn,
            pow_primal_screen,
            α,
            &mut work,
        );

        (αz, αs)
    }

    fn compute_barrier(&mut self, z: &[T], s: &[T], dz: &[T], ds: &[T], α: T) -> T {
        let mut barrier = T::zero();

        let cur_z = [z[0] + α * dz[0], z[1] + α * dz[1], z[2] + α * dz[2]];
        let cur_s = [s[0] + α * ds[0], s[1] + α * ds[1], s[2] + α * ds[2]];

        barrier += self.barrier_dual(&cur_z);
        barrier += self.barrier_primal(&cur_s);

        barrier
    }
}

//-------------------------------------
// primal-dual scaling
//-------------------------------------

impl<T> NonsymmetricCone<T> for PowerCone<T>
where
    T: FloatT,
{
    // Returns true if s is primal feasible
    fn is_primal_feasible(&self, s: &[T]) -> bool
    where
        T: FloatT,
    {
        let α = self.α;
        let two: T = (2f64).as_T();
        if s[0] > T::zero() && s[1] > T::zero() {
            let res = T::exp(two * α * s[0].logsafe() + two * (T::one() - α) * s[1].logsafe())
                - s[2] * s[2];
            if res > T::zero() {
                return true;
            }
        }
        false
    }

    // Returns true if z is dual feasible
    fn is_dual_feasible(&self, z: &[T]) -> bool
    where
        T: FloatT,
    {
        let α = self.α;
        let two: T = (2.).as_T();

        if z[0] > T::zero() && z[1] > T::zero() {
            let res = T::exp(
                (α * two) * (z[0] / α).logsafe()
                    + (T::one() - α) * (z[1] / (T::one() - α)).logsafe() * two,
            ) - z[2] * z[2];
            if res > T::zero() {
                return true;
            }
        }
        false
    }

    fn barrier_primal(&mut self, s: &[T]) -> T
    where
        T: FloatT,
    {
        // Primal barrier: f(s) = ⟨s,g(s)⟩ - f*(-g(s))
        // NB: ⟨s,g(s)⟩ = -3 = - ν

        let α = self.α;
        let two: T = (2.).as_T();
        let three: T = (3.).as_T();

        let g = self.gradient_primal(s);

        let mut out = T::zero();

        out += ((-g[0] / α).powf(two * α) * (-g[1] / (T::one() - α)).powf(two - α * two)
            - g[2] * g[2])
            .logsafe();
        out += (T::one() - α) * (-g[0]).logsafe();
        out += α * (-g[1]).logsafe() - three;
        out
    }

    fn barrier_dual(&mut self, z: &[T]) -> T
    where
        T: FloatT,
    {
        // Dual barrier:
        // f*(z) = -log((z1/α)^{2α} * (z2/(1-α))^{2(1-α)} - z3*z3) - (1-α)*log(z1) - α*log(z2):
        let α = self.α;
        let two: T = (2.).as_T();
        let arg1 =
            (z[0] / α).powf(two * α) * (z[1] / (T::one() - α)).powf(two - two * α) - z[2] * z[2];

        -arg1.logsafe() - (T::one() - α) * z[0].logsafe() - α * z[1].logsafe()
    }

    fn higher_correction(&mut self, η: &mut [T], ds: &[T], v: &[T])
    where
        T: FloatT,
    {
        // u for H^{-1}*Δs
        let H = &self.H_dual;
        let mut u = [T::zero(); 3];
        let z = &self.z;

        //Fine to use symmetric here because the upper
        //triangle is ignored anyway
        let mut cholH = DenseMatrixSym3::zeros();

        // solve H*u = ds
        let is_success = cholH.cholesky_3x3_explicit_factor(H).is_ok();
        if is_success {
            cholH.cholesky_3x3_explicit_solve(&mut u[..], ds);
        } else {
            η.set(T::zero());
            return;
        }

        let α = self.α;
        let two: T = (2.).as_T();
        let four: T = (4.).as_T();

        let phi = (z[0] / α).powf(two * α) * (z[1] / (T::one() - α)).powf(two - two * α);
        let ψ = phi - z[2] * z[2];

        // Reuse cholH memory for further computation
        let Hψ = &mut cholH;

        η[0] = two * α * phi / z[0];
        η[1] = two * (T::one() - α) * phi / z[1];
        η[2] = -two * z[2];

        // we only need to assign the upper triangle
        // for our 3x3 symmetric type
        Hψ[(0, 1)] = four * α * (T::one() - α) * phi / (z[0] * z[1]);
        Hψ[(0, 0)] = two * α * (two * α - T::one()) * phi / (z[0] * z[0]);
        Hψ[(0, 2)] = T::zero();
        Hψ[(1, 1)] = two * (T::one() - α) * (T::one() - two * α) * phi / (z[1] * z[1]);
        Hψ[(1, 2)] = T::zero();
        Hψ[(2, 2)] = -two;

        let dotψu = u.dot(η);
        let dotψv = v.dot(η);

        let mut Hψv = [T::zero(); 3];
        Hψ.mul(&mut Hψv, v);

        let coef = (u.dot(&Hψv) * ψ - two * dotψu * dotψv) / (ψ * ψ * ψ);
        let coef2 = four
            * α
            * (two * α - T::one())
            * (T::one() - α)
            * phi
            * (u[0] / z[0] - u[1] / z[1])
            * (v[0] / z[0] - v[1] / z[1])
            / ψ;
        let inv_ψ2 = (ψ * ψ).recip();

        η[0] = coef * η[0] - two * (T::one() - α) * u[0] * v[0] / (z[0] * z[0] * z[0])
            + coef2 / z[0]
            + Hψv[0] * dotψu * inv_ψ2;

        η[1] = coef * η[1] - two * α * u[1] * v[1] / (z[1] * z[1] * z[1]) - coef2 / z[1]
            + Hψv[1] * dotψu * inv_ψ2;

        η[2] = coef * η[2] + Hψv[2] * dotψu * inv_ψ2;

        // reuse vector Hψv
        let Hψu = &mut Hψv;
        Hψ.mul(Hψu, &u);

        // @. η <= (η + Hψu*dotψv*inv_ψ2)/2
        η[..].axpby(dotψv * inv_ψ2, Hψu, T::one());
        η[..].scale((0.5).as_T());
    }

    // 3rd-order correction at the point z.  Output is η.
    //
    // 3rd order correction:
    // η = -0.5*[(dot(u,Hψ,v)*ψ - 2*dotψu*dotψv)/(ψ*ψ*ψ)*gψ +
    //            dotψu/(ψ*ψ)*Hψv + dotψv/(ψ*ψ)*Hψu -
    //            dotψuv/ψ + dothuv]
    // where:
    // Hψ = [  2*α*(2*α-1)*ϕ/(z1*z1)     4*α*(1-α)*ϕ/(z1*z2)       0;
    //         4*α*(1-α)*ϕ/(z1*z2)     2*(1-α)*(1-2*α)*ϕ/(z2*z2)   0;
    //         0                       0                          -2;]

    fn update_dual_grad_H(&mut self, z: &[T]) {
        let H = &mut self.H_dual;
        let α = self.α;
        let two: T = (2.).as_T();
        let four: T = (4.).as_T();

        let phi = (z[0] / α).powf(two * α) * (z[1] / (T::one() - α)).powf(two - two * α);
        let ψ = phi - z[2] * z[2];

        let inv_z0 = z[0].recip();
        let inv_z1 = z[1].recip();
        let inv_ψ = ψ.recip();
        let phi_inv_ψ = phi * inv_ψ;
        let one_m_α = T::one() - α;

        // use K.grad as a temporary workspace
        let gψ = &mut self.grad;
        gψ[0] = two * α * phi_inv_ψ * inv_z0;
        gψ[1] = two * one_m_α * phi_inv_ψ * inv_z1;
        gψ[2] = -two * z[2] * inv_ψ;

        // compute_Hessian(K,z,H).   Type is symmetric, so
        // only need to assign upper triangle.
        H[(0, 0)] = gψ[0] * gψ[0] - two * α * (two * α - T::one()) * phi_inv_ψ * (inv_z0 * inv_z0)
            + one_m_α * (inv_z0 * inv_z0);
        H[(0, 1)] = gψ[0] * gψ[1] - four * α * one_m_α * phi_inv_ψ * (inv_z0 * inv_z1);
        H[(1, 1)] = gψ[1] * gψ[1]
            - two * one_m_α * (T::one() - two * α) * phi_inv_ψ * (inv_z1 * inv_z1)
            + α * (inv_z1 * inv_z1);
        H[(0, 2)] = gψ[0] * gψ[2];
        H[(1, 2)] = gψ[1] * gψ[2];
        H[(2, 2)] = gψ[2] * gψ[2] + two * inv_ψ;

        // compute the gradient at z
        gψ[0] = -gψ[0] - one_m_α * inv_z0;
        gψ[1] = -gψ[1] - α * inv_z1;
        gψ[2] = -gψ[2];
    }
}

impl<T> Nonsymmetric3DCone<T> for PowerCone<T>
where
    T: FloatT,
{
    // Compute the primal gradient of f(s) at s
    fn gradient_primal(&self, s: &[T]) -> [T; 3]
    where
        T: FloatT,
    {
        let α = self.α;
        let mut g = [T::zero(); 3];
        let two: T = (2.).as_T();

        // unscaled ϕ
        let phi = (s[0]).powf(two * α) * (s[1]).powf(two - α * two);

        // obtain last element of g from the Newton-Raphson method
        let abs_s = s[2].abs();
        if abs_s > T::epsilon() * phi.sqrt() {
            g[2] = _newton_raphson_powcone(abs_s, phi, α);
            if s[2] < T::zero() {
                g[2] = -g[2];
            }
            g[0] = -(α * g[2] * s[2] + T::one() + α) / s[0];
            g[1] = -((T::one() - α) * g[2] * s[2] + two - α) / s[1];
        } else {
            g[2] = T::zero();
            g[0] = -(T::one() + α) / s[0];
            g[1] = -(two - α) / s[1];
        }
        g
    }

    //getters
    fn split_borrow_mut(
        &mut self,
    ) -> (
        &mut DenseMatrixSym3<T>,
        &mut DenseMatrixSym3<T>,
        &mut [T; 3],
        &mut [T; 3],
    ) {
        (&mut self.H_dual, &mut self.Hs, &mut self.grad, &mut self.z)
    }
}

// ----------------------------------------------
//  internal operations for power cones
//
// Primal Power cone: s1^{α}s2^{1-α} ≥ s3, s1,s2 ≥ 0
// Dual Power cone: (z1/α)^{α} * (z2/(1-α))^{1-α} ≥ z3, z1,z2 ≥ 0

// Newton-Raphson method:
// solve a one-dimensional equation f(x) = 0
// x(k+1) = x(k) - f(x(k))/f'(x(k))
// When we initialize x0 such that 0 < x0 < x*,
// the Newton-Raphson method converges quadratically

fn _newton_raphson_powcone<T>(s3: T, phi: T, α: T) -> T
where
    T: FloatT,
{
    let two: T = (2.).as_T();
    let one_m_α = T::one() - α;
    let ψ = (α * α + one_m_α * one_m_α).recip();
    let s3_sq = s3 * s3;

    // init point x0: by Jensen's inequality on convex t -> ln(c + 1/t),
    // f0(x0) >= 0 (exact root at α = 0.5, strictly 0 < x0 < x* otherwise).
    let x0 =
        -s3.recip() + (ψ * s3 + ((phi / s3_sq + ψ * ψ - T::one()) * phi).sqrt()) / (phi - s3_sq);

    // additional shift due to the choice of dual barrier
    let t0 = -two * α * (α.logsafe()) - two * one_m_α * one_m_α.logsafe();

    // function for f(x) = 0
    let f0 = {
        |x: T| -> T {
            let two = (2.).as_T();
            let t1 = x * x;
            let t2 = (x * two) / s3;
            two * α * (two * α * t1 + (T::one() + α) * t2).logsafe()
                + two * (T::one() - α) * (two * (T::one() - α) * t1 + (two - α) * t2).logsafe()
                - phi.logsafe()
                - (t1 + t2).logsafe()
                - two * t2.logsafe()
                + t0
        }
    };

    // first derivative
    let f1 = {
        |x: T| -> T {
            let two = (2.).as_T();
            let t1 = x * x;
            let t2 = (two * x) / s3;
            (α * α * two) / (α * x + (T::one() + α) / s3)
                + ((T::one() - α) * two) * (T::one() - α) / ((T::one() - α) * x + (two - α) / s3)
                - ((x + s3.recip()) * two) / (t1 + t2)
        }
    };
    newton_raphson_onesided(x0, f0, f1)
}

/// Shared binary64 test `exp(2a·ln u + 2(1−a)·ln v) − w2² > 0` for u, v > 0,
/// where `u`, `v` carry relative errors `ru`, `rv`.
fn pow_residual_sign(u: f64, v: f64, ru: f64, rv: f64, w2: f64, e2: f64, a: f64) -> Option<bool> {
    if !(a >= 1e-100 && (1.0 - a) >= 1e-100) || !u.is_finite() || !v.is_finite() || !w2.is_finite()
    {
        return None;
    }
    let eps = f64::EPSILON;
    let (lu, lv) = (u.ln(), v.ln());
    let x = 2.0 * a * lu + 2.0 * (1.0 - a) * lv;
    let g = x.exp();
    if !g.is_finite() {
        return None;
    }
    let dx = 1.01 * (2.0 * a * ru + 2.0 * (1.0 - a) * rv)
        + 8.0
            * eps
            * ((2.0 * a * lu).abs() + (2.0 * (1.0 - a) * lv).abs() + lu.abs() + lv.abs() + 1.0);
    let g_hi = g.max(f64::MIN_POSITIVE);
    let dg = 1.01 * g_hi * dx.exp_m1() + 4.0 * eps * g_hi + 2.0 * f64::MIN_POSITIVE;
    let w2_sq = w2 * w2;
    let r = g - w2_sq;
    let bound = dg + 2.0 * w2.abs() * e2 + e2 * e2 + 4.0 * eps * w2_sq + 2.0 * f64::MIN_POSITIVE;
    certain_sign(r, bound)
}

/// Binary64 screen for `is_primal_feasible` (see `backtrack_search_screened`).
pub(super) fn pow_primal_screen(w: &[f64], e: &[f64], a: f64) -> Option<bool> {
    match (certain_positive(w[0], e[0]), certain_positive(w[1], e[1])) {
        (Some(false), _) | (_, Some(false)) => return Some(false),
        (Some(true), Some(true)) => {}
        _ => return None,
    }
    pow_residual_sign(w[0], w[1], e[0] / w[0], e[1] / w[1], w[2], e[2], a)
}

/// Binary64 screen for `is_dual_feasible`.
pub(super) fn pow_dual_screen(w: &[f64], e: &[f64], a: f64) -> Option<bool> {
    match (certain_positive(w[0], e[0]), certain_positive(w[1], e[1])) {
        (Some(false), _) | (_, Some(false)) => return Some(false),
        (Some(true), Some(true)) => {}
        _ => return None,
    }
    if !(a >= 1e-100 && (1.0 - a) >= 1e-100) {
        return None;
    }
    let eps = f64::EPSILON;
    pow_residual_sign(
        w[0] / a,
        w[1] / (1.0 - a),
        e[0] / w[0] + 2.0 * eps,
        e[1] / w[1] + 2.0 * eps,
        w[2],
        e[2],
        a,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::FromPrimitive;
    use sdpx_arithmetic::{Bits256, Scalar};

    #[test]
    fn powcone_gradient_primal_matches_dual_inverse_for_asymmetric_alpha() {
        // For a barrier with Legendre dual f*(z), s = -∇f*(z) implies z = -∇f(s).
        // Previously _newton_raphson_powcone hardcoded ψ = 2, failing for α != 0.5.
        for α in [0.1_f64, 0.25, 0.5, 0.9] {
            let mut cone = PowerCone::<f64>::new(α);
            for z in [[1.5, 2.3, 0.8], [3.0, 0.4, -0.35], [1e-18, 1e-18, 0.4e-18]] {
                assert!(cone.is_dual_feasible(&z));
                cone.update_dual_grad_H(&z);
                let g_dual = cone.grad;
                let s = [-g_dual[0], -g_dual[1], -g_dual[2]];
                assert!(cone.is_primal_feasible(&s));
                let g_primal = cone.gradient_primal(&s);
                for k in 0..3 {
                    let err = (g_primal[k] + z[k]).abs();
                    assert!(
                        err <= 1e-11 * z[k].abs().max(1e-30),
                        "α={α} z={z:?} k={k}: -g_primal={} != z={}",
                        -g_primal[k],
                        z[k]
                    );
                }
            }
        }
        // High-precision Bits256 check at α = 0.1.
        let α = Bits256::from_f64(0.1).unwrap();
        let mut cone = PowerCone::<Bits256>::new(α);
        let z = [
            Bits256::from_f64(1.5).unwrap(),
            Bits256::from_f64(2.3).unwrap(),
            Bits256::from_f64(0.8).unwrap(),
        ];
        cone.update_dual_grad_H(&z);
        let g_dual = cone.grad;
        let s = [-g_dual[0], -g_dual[1], -g_dual[2]];
        let g_primal = cone.gradient_primal(&s);
        let tol = Bits256::from_f64(1e-70).unwrap();
        for k in 0..3 {
            assert!((g_primal[k] + z[k]).abs() <= tol * z[k].abs());
        }
    }

    #[test]
    fn pow_screen_rejects_subnormal_and_tiny_alpha_fallbacks() {
        // Subnormal g with underflowed w2^2 must return None (never false Some(true)).
        let g_sub = pow_residual_sign(1e-160, 1e-160, 1e-15, 1e-15, 1e-170, 1e-185, 0.5);
        assert_eq!(g_sub, None);
        // Underflowed α must return None.
        assert_eq!(pow_primal_screen(&[1.0, 1.0, 0.5], &[1e-15; 3], 0.0), None);
        assert_eq!(pow_dual_screen(&[1.0, 1.0, 0.5], &[1e-15; 3], 0.0), None);
    }
}
