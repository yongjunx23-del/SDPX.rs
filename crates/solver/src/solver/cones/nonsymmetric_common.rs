use crate::{algebra::*, solver::core::ScalingStrategy};
use std::ops::{Index, IndexMut};

/// Packed upper-triangle symmetric 3×3 matrix for exponential and 3D power cones.
#[derive(Debug, Clone)]
pub(crate) struct DenseMatrixSym3<T> {
    pub data: [T; 6],
}

impl<T: FloatT> DenseMatrixSym3<T> {
    #[inline]
    fn idx(r: usize, c: usize) -> usize {
        if r < c {
            r + triangular_number(c)
        } else {
            c + triangular_number(r)
        }
    }

    pub(crate) fn zeros() -> Self {
        Self {
            data: [T::zero(); 6],
        }
    }

    pub(crate) fn scaled_from(&mut self, c: T, b: &Self) {
        for i in 0..6 {
            self.data[i] = c * b.data[i];
        }
    }

    pub(crate) fn copy_from(&mut self, src: &Self) {
        self.data.copy_from_slice(&src.data);
    }

    pub(crate) fn mul(&self, y: &mut [T], x: &[T]) {
        let d = &self.data;
        y[0] = d[0] * x[0] + d[1] * x[1] + d[3] * x[2];
        y[1] = d[1] * x[0] + d[2] * x[1] + d[4] * x[2];
        y[2] = d[3] * x[0] + d[4] * x[1] + d[5] * x[2];
    }

    pub(crate) fn norm_fro(&self) -> T {
        let d = &self.data;
        let diag = d[0] * d[0] + d[2] * d[2] + d[5] * d[5];
        let off = (d[1] * d[1] + d[3] * d[3] + d[4] * d[4]) * (2.).as_T();
        (diag + off).sqrt()
    }

    pub(crate) fn quad_form(&self, y: &[T], x: &[T]) -> T {
        let d = &self.data;
        y[0] * (d[0] * x[0] + d[1] * x[1] + d[3] * x[2])
            + y[1] * (d[1] * x[0] + d[2] * x[1] + d[4] * x[2])
            + y[2] * (d[3] * x[0] + d[4] * x[1] + d[5] * x[2])
    }

    pub(crate) fn cholesky_3x3_explicit_factor(
        &mut self,
        a: &Self,
    ) -> Result<(), DenseFactorizationError> {
        let t = a[(0, 0)];
        if t <= T::zero() {
            return Err(DenseFactorizationError::Cholesky(1));
        }
        self[(0, 0)] = t.sqrt();
        self[(1, 0)] = a[(1, 0)] / self[(0, 0)];
        let t = a[(1, 1)] - self[(1, 0)] * self[(1, 0)];
        if t <= T::zero() {
            return Err(DenseFactorizationError::Cholesky(2));
        }
        self[(1, 1)] = t.sqrt();
        self[(2, 0)] = a[(2, 0)] / self[(0, 0)];
        self[(2, 1)] = (a[(2, 1)] - self[(1, 0)] * self[(2, 0)]) / self[(1, 1)];
        let t = a[(2, 2)] - self[(2, 0)] * self[(2, 0)] - self[(2, 1)] * self[(2, 1)];
        if t <= T::zero() {
            return Err(DenseFactorizationError::Cholesky(3));
        }
        self[(2, 2)] = t.sqrt();
        Ok(())
    }

    pub(crate) fn cholesky_3x3_explicit_solve(&self, x: &mut [T], b: &[T]) {
        let c0 = b[0] / self[(0, 0)];
        let c1 = (b[1] - self[(1, 0)] * c0) / self[(1, 1)];
        let c2 = (b[2] - self[(2, 0)] * c0 - self[(2, 1)] * c1) / self[(2, 2)];
        x[2] = c2 / self[(2, 2)];
        x[1] = (c1 - self[(2, 1)] * x[2]) / self[(1, 1)];
        x[0] = (c0 - self[(1, 0)] * x[1] - self[(2, 0)] * x[2]) / self[(0, 0)];
    }
}

impl<T: FloatT> Index<(usize, usize)> for DenseMatrixSym3<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &T {
        &self.data[Self::idx(r, c)]
    }
}

impl<T: FloatT> IndexMut<(usize, usize)> for DenseMatrixSym3<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut T {
        &mut self.data[Self::idx(r, c)]
    }
}

// --------------------------------------
// Traits and blanket implementations for Exponential, 3D Power and ND Power Cones
// -------------------------------------
// Operations supported on all nonsymmetric cones
pub(crate) trait NonsymmetricCone<T: FloatT> {
    // Returns true if s is primal feasible
    fn is_primal_feasible(&self, s: &[T]) -> bool;

    // Returns true if z is dual feasible
    fn is_dual_feasible(&self, z: &[T]) -> bool;

    fn barrier_primal(&mut self, s: &[T]) -> T;

    fn barrier_dual(&mut self, z: &[T]) -> T;

    fn higher_correction(&mut self, η: &mut [T], ds: &[T], v: &[T]);

    fn update_dual_grad_H(&mut self, z: &[T]);
}

// --------------------------------------
// Trait and blanket utlity implementations for Exponential and 3D Power Cones
// -------------------------------------
#[allow(clippy::too_many_arguments)]
pub(crate) trait Nonsymmetric3DCone<T: FloatT> {
    fn gradient_primal(&self, s: &[T]) -> [T; 3];

    fn split_borrow_mut(
        &mut self,
    ) -> (
        &mut DenseMatrixSym3<T>,
        &mut DenseMatrixSym3<T>,
        &mut [T; 3],
        &mut [T; 3],
    );
}

pub(crate) trait Nonsymmetric3DConeUtils<T: FloatT> {
    fn update_Hs(&mut self, s: &[T], z: &[T], μ: T, scaling_strategy: ScalingStrategy);

    fn use_dual_scaling(&mut self, μ: T);

    fn use_primal_dual_scaling(&mut self, s: &[T], z: &[T]);
}

impl<T, C> Nonsymmetric3DConeUtils<T> for C
where
    T: FloatT,
    C: Nonsymmetric3DCone<T>,
{
    fn update_Hs(&mut self, s: &[T], z: &[T], μ: T, scaling_strategy: ScalingStrategy) {
        // Choose the scaling strategy
        if scaling_strategy == ScalingStrategy::Dual {
            // Dual scaling: Hs = μ*H
            self.use_dual_scaling(μ);
        } else {
            self.use_primal_dual_scaling(s, z);
        }
    }

    // implements dual only scaling
    fn use_dual_scaling(&mut self, μ: T) {
        let (H_dual, Hs, _, _) = self.split_borrow_mut();
        Hs.scaled_from(μ, H_dual);
    }

    fn use_primal_dual_scaling(&mut self, s: &[T], z: &[T]) {
        let three: T = (3.).as_T();

        let zt: [T; 3] = self.gradient_primal(s);

        let (H_dual, Hs, grad, _) = self.split_borrow_mut();

        let st = grad;
        let mut δs = [T::zero(); 3];
        let mut tmp = [T::zero(); 3];

        // compute zt,st,μt locally
        // NB: zt,st have different sign convention wrt Mosek paper
        let dot_sz = s.dot(z);
        let μ = dot_sz / three;
        let μt = st[..].dot(&zt[..]) / three;

        // δs = s + μ*st
        // δz = z + μ*zt
        let mut δz = tmp;
        for i in 0..3 {
            δs[i] = s[i] + μ * st[i];
            δz[i] = z[i] + μ * zt[i];
        }
        let dot_δsz = δs[..].dot(&δz[..]);

        let de1 = μ * μt - T::one();
        let de2 = H_dual.quad_form(&zt, &zt) - three * μt * μt;

        // use the primal-dual scaling
        if T::abs(de1) > T::sqrt(T::epsilon()) &&      // too close to central path
           T::abs(de2) > T::epsilon()          &&      // others for numerical stability
           dot_sz > T::zero()                  &&
           dot_δsz > T::zero()
        {
            // compute t
            // tmp = μt*st - H*zt
            H_dual.mul(&mut tmp, &zt);
            for i in 0..3 {
                tmp[i] = μt * st[i] - tmp[i];
            }

            // Hs as a workspace (only need to write the upper triangle)
            Hs.copy_from(H_dual);
            for i in 0..3 {
                for j in i..3 {
                    Hs[(i, j)] -= st[i] * st[j] / three + tmp[i] * tmp[j] / de2;
                }
            }
            let t = μ * Hs.norm_fro(); //Frobenius norm

            // generate the remaining axis
            // axis_z = cross(z,zt)
            let mut axis_z = tmp;
            axis_z[0] = z[1] * zt[2] - z[2] * zt[1];
            axis_z[1] = z[2] * zt[0] - z[0] * zt[2];
            axis_z[2] = z[0] * zt[1] - z[1] * zt[0];
            axis_z.normalize();

            // Hs = s*s'/⟨s,z⟩ + δs*δs'/⟨δs,δz⟩ + t*axis_z*axis_z'
            // (only need to write the upper triangle)
            for i in 0..3 {
                for j in i..3 {
                    Hs[(i, j)] =
                        s[i] * s[j] / dot_sz + δs[i] * δs[j] / dot_δsz + t * axis_z[i] * axis_z[j];
                }
            }

        // use the dual scaling
        } else {
            // Hs = μH when s,z are on the central path
            self.use_dual_scaling(μ);
        }
    }
}

// --------------------------------------
// Traits for general ND cones
// -------------------------------------

// Operations supported on ND nonsymmetrics only.  Note this
// differs from the 3D cone in particular because we don't
// return a 3D tuple for the primal gradient.
pub(crate) trait NonsymmetricNDCone<T: FloatT> {
    // Compute the primal gradient of f(s) at s
    fn gradient_primal(&self, grad: &mut [T], s: &[T]);
}

// --------------------------------------
// utility functions for nonsymmetric cones
// --------------------------------------

// find the maximum step length α≥0 so that
// q + α*dq stays in an exponential or power
// cone, or their respective dual cones.
pub(crate) fn backtrack_search<T>(
    dq: &[T],
    q: &[T],
    α_init: T,
    α_min: T,
    step: T,
    is_in_cone_fcn: impl Fn(&[T]) -> bool,
    work: &mut [T],
) -> T
where
    T: FloatT,
{
    let mut α = α_init;

    loop {
        // work = q + α*dq
        work.waxpby(T::one(), q, α, dq);

        if is_in_cone_fcn(work) {
            break;
        }
        let previous = α;
        α *= step;
        if !α.is_finite() || α >= previous || α <= T::zero() || α < α_min {
            α = T::zero();
            break;
        }
    }
    α
}
/// Certain membership of a trial point computed in binary64: `w` holds the
/// point and `err` a bound on each entry's distance from the working-precision
/// point. Returns `Some(inside)` only when the decision cannot differ from the
/// working-precision test, `None` near the boundary.
pub(crate) type Screen = fn(w: &[f64], err: &[f64], param: f64) -> Option<bool>;

/// [`backtrack_search`] with a binary64 screen: trials the screen decides
/// cost no high-precision `log`/`exp`; only boundary cases use the exact
/// test. The α sequence and every decision are unchanged, so the result is
/// identical. Native precisions (≤ 64 bits) use the exact test directly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backtrack_search_screened<T>(
    dq: &[T],
    q: &[T],
    α_init: T,
    α_min: T,
    step: T,
    is_in_cone_fcn: impl Fn(&[T]) -> bool,
    screen: Screen,
    param: T,
    work: &mut [T],
) -> T
where
    T: FloatT,
{
    if T::precision_bits() <= 64 {
        return backtrack_search(dq, q, α_init, α_min, step, is_in_cone_fcn, work);
    }
    let Some(p64) = param.to_f64().filter(|p| p.is_finite()) else {
        return backtrack_search(dq, q, α_init, α_min, step, is_in_cone_fcn, work);
    };
    #[allow(clippy::too_many_arguments)]
    fn run_screened<T: FloatT>(
        dq: &[T],
        q: &[T],
        α_init: T,
        α_min: T,
        step: T,
        p64: f64,
        q64: &[f64],
        dq64: &[f64],
        w: &mut [f64],
        err: &mut [f64],
        screen: &impl Fn(&[f64], &[f64], f64) -> Option<bool>,
        is_in_cone_fcn: &impl Fn(&[T]) -> bool,
        work: &mut [T],
    ) -> T {
        let mut α = α_init;
        loop {
            let decided = α
                .to_f64()
                .filter(|&a| {
                    a.is_finite()
                        && a.abs() <= 1e10
                        && (α.is_zero() || a.abs() >= f64::MIN_POSITIVE)
                })
                .and_then(|a| {
                    for i in 0..q64.len() {
                        let t = a * dq64[i];
                        w[i] = q64[i] + t;
                        err[i] = 8.0 * f64::EPSILON * (q64[i].abs() + t.abs()) + 1e-290;
                    }
                    screen(w, err, p64)
                });
            let inside = match decided {
                Some(inside) => inside,
                None => {
                    work.waxpby(T::one(), q, α, dq);
                    is_in_cone_fcn(work)
                }
            };
            if inside {
                break;
            }
            let previous = α;
            α *= step;
            if !α.is_finite() || α >= previous || α <= T::zero() || α < α_min {
                α = T::zero();
                break;
            }
        }
        α
    }
    // Stack fast path for 3D cones (ExponentialCone, PowerCone): zero heap allocs.
    if q.len() == 3 {
        let mut q64 = [0.0f64; 3];
        let mut dq64 = [0.0f64; 3];
        for i in 0..3 {
            match (
                q[i].to_f64().filter(|y| y.is_finite() && y.abs() < 1e150),
                dq[i].to_f64().filter(|y| y.is_finite() && y.abs() < 1e150),
            ) {
                (Some(a), Some(b)) => {
                    q64[i] = a;
                    dq64[i] = b;
                }
                _ => return backtrack_search(dq, q, α_init, α_min, step, is_in_cone_fcn, work),
            }
        }
        let (mut w, mut err) = ([0.0f64; 3], [0.0f64; 3]);
        return run_screened(
            dq,
            q,
            α_init,
            α_min,
            step,
            p64,
            &q64,
            &dq64,
            &mut w,
            &mut err,
            &screen,
            &is_in_cone_fcn,
            work,
        );
    }
    let native = |v: &[T]| -> Option<Vec<f64>> {
        v.iter()
            .map(|x| x.to_f64().filter(|y| y.is_finite() && y.abs() < 1e150))
            .collect()
    };
    let Some((q64, dq64)) = native(q).zip(native(dq)) else {
        return backtrack_search(dq, q, α_init, α_min, step, is_in_cone_fcn, work);
    };
    let (mut w, mut err) = (vec![0f64; q.len()], vec![0f64; q.len()]);
    run_screened(
        dq,
        q,
        α_init,
        α_min,
        step,
        p64,
        &q64,
        &dq64,
        &mut w,
        &mut err,
        &screen,
        &is_in_cone_fcn,
        work,
    )
}

/// Decide `r > 0` for a residual `r` computed with absolute error at most
/// `bound`, leaving a factor-of-two margin; `None` when too close to call.
pub(crate) fn certain_sign(r: f64, bound: f64) -> Option<bool> {
    if !r.is_finite() || !bound.is_finite() {
        None
    } else if r > 2.0 * bound {
        Some(true)
    } else if r < -2.0 * bound {
        Some(false)
    } else {
        None
    }
}

/// A coordinate required positive: `Some(false)` if certainly nonpositive,
/// `Some(true)` if positive with relative accuracy better than 1e-6.
pub(crate) fn certain_positive(x: f64, err: f64) -> Option<bool> {
    if x < -err {
        Some(false)
    } else if x > 1e6 * err {
        Some(true)
    } else {
        None
    }
}

pub(crate) fn newton_raphson_onesided<T>(x0: T, f0: impl Fn(T) -> T, f1: impl Fn(T) -> T) -> T
where
    T: FloatT,
{
    // implements NR method from a starting point assumed to be to the
    // left of the true value.   Once a negative step is encountered
    // this function will halt regardless of the calculated correction.

    let mut x = x0;
    let mut iter = 0;
    let four: T = (4.0).as_T();
    let rel_tol = four * T::epsilon();

    while iter < 100 {
        iter += 1;
        let dfdx = f1(x);
        if !dfdx.is_finite() || dfdx == T::zero() {
            break;
        }
        let dx = -f0(x) / dfdx;
        if !dx.is_finite() || dx <= T::zero() {
            break;
        }
        x += dx;
        if dx <= rel_tol * x.abs() {
            break;
        }
    }

    x
}
