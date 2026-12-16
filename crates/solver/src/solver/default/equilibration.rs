#![allow(non_snake_case)]
use crate::algebra::*;

// ---------------
// equilibration data
// ---------------

/// Exact power-of-two $SO^+(1,1)$ Lorentz boost applied to a 3D second-order
/// cone `rows = r0..r0+3` before Ruiz equilibration:
///
/// ```text
/// L = [ (g+1)/2      -σ(g-1)/2     0  ]
///     [ -σ(g-1)/2     (g+1)/2      0  ]   acting on (r0, r0+axis, r0+other)
///     [    0              0       √g  ]
/// ```
/// where `g = 2^(2 * shift)` (`shift >= 1`), `√g = 2^shift`, `axis ∈ {1, 2}`,
/// and `σ = +1` (`sign_pos = true`) or `-1` (`sign_pos = false`).
///
/// `L` is symmetric, preserves `Q_3` (`L Q_3 = Q_3`), leaves `b = (t, σ t, 0)`
/// invariant, and has exact inverse `L^{-1} = g^{-1} L(-σ)`. Because Ruiz
/// equilibration assigns a uniform scalar `e_j` to all 3 rows of a `Q_3` cone,
/// `E` and `L` commute on every boosted block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Soc3Boost {
    /// First row index of the 3-row `Q_3` cone block (`rows = r0..r0+3`).
    pub r0: usize,
    /// Spatial row aligned with `b[r0]` (`1` or `2`).
    pub axis: u8,
    /// Sign of `b[r0 + axis] / b[r0]`: `true` for `+1`, `false` for `-1`.
    pub sign_pos: bool,
    /// Positive integer exponent `p >= 1` such that `g = 2^(2p)` and `√g = 2^p`.
    pub shift: u32,
}

impl Soc3Boost {
    /// Apply `L` in-place to the 3 rows `(r0, r0+1, r0+2)` of `v` in light-cone
    /// coordinates `(v0 + σ vk, v0 - σ vk)`, avoiding cancellation at arbitrary `shift`.
    #[inline]
    pub fn apply_forward<T: FloatT>(&self, v: &mut [T]) {
        let p = self.shift as i64;
        let half = T::from_f64(0.5).unwrap();
        let r0 = self.r0;
        let rk = r0 + self.axis as usize;
        let rj = r0 + (3 - self.axis) as usize;
        let v0 = v[r0];
        let vk = v[rk];
        let vj = v[rj];
        let svk = if self.sign_pos { vk } else { -vk };
        let vp = v0 + svk;
        let vm = (v0 - svk).scale_pow2(2 * p);
        v[r0] = half * (vp + vm);
        let new_svk = half * (vp - vm);
        v[rk] = if self.sign_pos { new_svk } else { -new_svk };
        v[rj] = vj.scale_pow2(p);
    }

    /// Apply `L^{-1} = g^{-1} L(-σ)` in-place to the 3 rows `(r0, r0+1, r0+2)` of `v`
    /// in light-cone coordinates `(v0 + σ vk, (v0 - σ vk) * 2^(-2p))`.
    #[inline]
    pub fn apply_inverse<T: FloatT>(&self, v: &mut [T]) {
        let p = self.shift as i64;
        let half = T::from_f64(0.5).unwrap();
        let r0 = self.r0;
        let rk = r0 + self.axis as usize;
        let rj = r0 + (3 - self.axis) as usize;
        let v0 = v[r0];
        let vk = v[rk];
        let vj = v[rj];
        let svk = if self.sign_pos { vk } else { -vk };
        let vp = v0 + svk;
        let vm = (v0 - svk).scale_pow2(-2 * p);
        v[r0] = half * (vp + vm);
        let new_svk = half * (vp - vm);
        v[rk] = if self.sign_pos { new_svk } else { -new_svk };
        v[rj] = vj.scale_pow2(-p);
    }

    /// Apply the relative light-cone boost `L(delta_p)` in-place to the 3 rows `(r0..r0+3)`
    /// of `v` without passing through unboosted coordinates (`delta_p == 0` is an exact no-op).
    #[inline]
    pub fn apply_delta<T: FloatT>(&self, v: &mut [T], delta_p: i64) {
        if delta_p == 0 {
            return;
        }
        let half = T::from_f64(0.5).unwrap();
        let r0 = self.r0;
        let rk = r0 + self.axis as usize;
        let rj = r0 + (3 - self.axis) as usize;
        let v0 = v[r0];
        let vk = v[rk];
        let vj = v[rj];
        let svk = if self.sign_pos { vk } else { -vk };
        let vp = v0 + svk;
        let vm = (v0 - svk).scale_pow2(2 * delta_p);
        v[r0] = half * (vp + vm);
        let new_svk = half * (vp - vm);
        v[rk] = if self.sign_pos { new_svk } else { -new_svk };
        v[rj] = vj.scale_pow2(delta_p);
    }
}

/// Data from the Ruiz equilibration procedure (plus optional exact `Q_3` Lorentz boosts
/// and exact power-of-two shifts on homogeneous `R_+` rows).
pub struct DefaultEquilibrationData<T> {
    // scaling matrices for problem data equilibration
    // fields d,e,dinv,einv are vectors of scaling values
    // to be treated as diagonal scaling data
    /// Vector of variable scaling terms
    pub d: Vec<T>,
    /// Vector of inverse variable scaling terms
    pub dinv: Vec<T>,
    /// Vector of constraint scaling terms
    pub e: Vec<T>,
    /// Vector of inverse constraint scaling terms
    pub einv: Vec<T>,
    /// overall scaling for objective function
    pub c: T,
    /// Exact `SO^+(1,1)` Lorentz boosts applied to light-cone-aligned `Q_3` cones
    /// before Ruiz equilibration (`A_hat = E L A D`, `b_hat = E L b`).
    pub soc3_boosts: Vec<Soc3Boost>,
    /// Exact power-of-two row shifts `(row, shift)` applied to homogeneous (`b[row] == 0`)
    /// `NonnegativeCone` rows before Ruiz equilibration (`A[row,:] *= 2^shift`).
    pub lin_shifts: Vec<(usize, i64)>,
}

impl<T> DefaultEquilibrationData<T>
where
    T: FloatT,
{
    /// creates a new equilibration object
    pub fn new(n: usize, m: usize) -> Self {
        // Left/Right diagonal scaling for problem data
        let d = vec![T::one(); n];
        let dinv = vec![T::one(); n];
        let e = vec![T::one(); m];
        let einv = vec![T::one(); m];

        let c = T::one();

        Self {
            d,
            dinv,
            e,
            einv,
            c,
            soc3_boosts: Vec::new(),
            lin_shifts: Vec::new(),
        }
    }

    /// Returns `true` if any non-Ruiz exact cone automorphism (`Q_3` boost or `R_+` shift) is active.
    #[inline]
    pub fn has_row_automorphisms(&self) -> bool {
        !self.soc3_boosts.is_empty() || !self.lin_shifts.is_empty()
    }

    /// Apply forward `L` to all boosted `Q_3` blocks and shifted `R_+` rows in `v`.
    #[inline]
    pub fn apply_row_boost(&self, v: &mut [T]) {
        for boost in &self.soc3_boosts {
            boost.apply_forward(v);
        }
        for &(row, shift) in &self.lin_shifts {
            if row < v.len() {
                v[row] = v[row].scale_pow2(shift);
            }
        }
    }

    /// Apply inverse `L^{-1}` to all boosted `Q_3` blocks and shifted `R_+` rows in `v`.
    #[inline]
    pub fn apply_row_unboost(&self, v: &mut [T]) {
        for boost in &self.soc3_boosts {
            boost.apply_inverse(v);
        }
        for &(row, shift) in &self.lin_shifts {
            if row < v.len() {
                v[row] = v[row].scale_pow2(-shift);
            }
        }
    }

    /// Compute `‖L^{-1} E^{-1} v‖_∞` (original primal row space infinity norm).
    pub fn unscaled_primal_row_norm_inf(&self, v: &[T]) -> T {
        if !self.has_row_automorphisms() {
            return v.norm_inf_scaled(&self.einv);
        }
        let mut tmp: Vec<T> = v.iter().zip(&self.einv).map(|(&vi, &ei)| vi * ei).collect();
        self.apply_row_unboost(&mut tmp);
        tmp.norm_inf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::cones::SupportedConeT::*;
    use crate::solver::core::{IPSolver, SolverStatus};
    use crate::solver::default::{DefaultSettings, DefaultSolver};
    use num_traits::{FromPrimitive, One, ToPrimitive, Zero};
    use sdpx_arithmetic::Scalar;

    #[test]
    fn soc3_auto_boost_solves_extreme_unitarity_disc_bits256() {
        type F = sdpx_arithmetic::Bits256;
        let eps_scale = F::from_f64(1.0).unwrap().scale_pow2(-130); // ~7.3e-40
        let one = F::one();
        let zero = F::zero();
        // Maximize x0 + x1 subject to:
        //   disc 1 (O(1)):       (1, 1 - x0, x1) in Q_3  => x0^2 + x1^2 <= 2 x0
        //   disc 2 (1e-40 spin): (1, 1 - eps*(x0 + 0.5*x1), eps*(0.5*x0 - x1)) in Q_3
        //   nonnegative:         x0 >= 0, x1 >= 0
        // Rows:
        //   0: 0*x0 + 0*x1 + s0 = 1
        //   1: x0   + 0*x1 + s1 = 1
        //   2: 0*x0 - x1   + s2 = 0
        //   3: 0*x0 + 0*x1 + s3 = 1
        //   4: eps*x0 + 0.5*eps*x1 + s4 = 1
        //   5: -0.5*eps*x0 + eps*x1 + s5 = 0
        //   6: -x0 + s6 = 0
        //   7: -x1 + s7 = 0
        let half = F::from_f64(0.5).unwrap();
        let a = CscMatrix::new(
            8,
            2,
            vec![0, 4, 8],
            vec![1, 4, 5, 6, 2, 4, 5, 7],
            vec![
                one,
                eps_scale,
                -half * eps_scale,
                -one,
                -one,
                half * eps_scale,
                eps_scale,
                -one,
            ],
        );
        let b = vec![one, one, zero, one, one, zero, zero, zero];
        let p = CscMatrix::<F>::zeros((2, 2));
        let q = vec![-one, -one];
        let cones = vec![
            SecondOrderConeT(3),
            SecondOrderConeT(3),
            NonnegativeConeT(2),
        ];
        let mut settings = DefaultSettings::<F>::default();
        settings.verbose = false;
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).unwrap();
        assert_eq!(
            solver.data.equilibration.soc3_boosts.len(),
            1,
            "tiny-cross-section Q_3 disc must trigger automatic exact SO^+(1,1) boost"
        );
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        // Exact optimum of max (x0 + x1) on (x0 - 1)^2 + x1^2 <= 1 is x0 = 1 + 1/sqrt(2), x1 = 1/sqrt(2), obj = -(1 + sqrt(2)).
        let want_x0 = one + F::from_f64(2.0).unwrap().sqrt().recip();
        let want_x1 = F::from_f64(2.0).unwrap().sqrt().recip();
        let want_obj = -(one + F::from_f64(2.0).unwrap().sqrt());
        let err_obj = (solver.solution.obj_val - want_obj).abs().to_f64().unwrap();
        let err0 = (solver.solution.x[0] - want_x0).abs().to_f64().unwrap();
        let err1 = (solver.solution.x[1] - want_x1).abs().to_f64().unwrap();
        // On a smooth circle boundary, O(tol_gap) objective error gives O(sqrt(tol_gap)) coordinate error.
        assert!(err_obj < 1e-35, "err_obj={err_obj:.3e}");
        assert!(
            err0 < 1e-18 && err1 < 1e-18,
            "err0={err0:.3e} err1={err1:.3e}"
        );
        // Verify unscaled primal & dual feasibility on the original unboosted (A, b, q).
        let mut ax_s = vec![zero; 8];
        a.gemv(&mut ax_s, &solver.solution.x, one, zero);
        for i in 0..8 {
            let r = (ax_s[i] + solver.solution.s[i] - b[i])
                .abs()
                .to_f64()
                .unwrap();
            assert!(r < 1e-30, "unscaled primal residual row {i}: {r:.3e}");
        }
        let mut atz_q = q.clone();
        a.t().gemv(&mut atz_q, &solver.solution.z, one, one);
        for j in 0..2 {
            let r = atz_q[j].abs().to_f64().unwrap();
            assert!(r < 1e-30, "unscaled dual residual col {j}: {r:.3e}");
        }
        // Verify checkpoint/warm-start roundtrip preserves exactness with boosts.
        let mut s2 = DefaultSolver::new(&p, &q, &a, &b, &cones, {
            let mut st = DefaultSettings::<F>::default();
            st.verbose = false;
            st
        })
        .unwrap();
        s2.warm_start_from(&solver).unwrap();
        s2.solve();
        assert_eq!(s2.solution.status, SolverStatus::Solved);
        assert!(
            (s2.solution.obj_val - want_obj).abs().to_f64().unwrap() < 1e-35,
            "warm-started boosted solve diverged"
        );
    }

    #[test]
    fn soc3_auto_boost_warm_start_extreme_shift_bits256() {
        use crate::algebra::CscMatrix;
        use crate::solver::default::{DefaultSettings, DefaultSolver};
        use crate::solver::{SolverStatus, SupportedConeT};
        use num_traits::{One, ToPrimitive, Zero};
        use sdpx_arithmetic::{MpFloat, Scalar};

        type F = MpFloat<4>; // 256-bit
        let zero = F::zero();
        let one = F::one();
        // Second Q_3 cone has scale eps = 2^{-400}, so 2*shift = 400 > 256 bits!
        // Unboosting s back to (1 + 2^{-400}, 1 - 2^{-400}) would round both to 1.0 and
        // collapse the cone interior; differential boost remapping preserves it exactly.
        let eps = one.scale_pow2(-400);
        let p = CscMatrix::<F>::zeros((2, 2));
        let q = vec![-one, -one];
        let mut a = CscMatrix::<F>::zeros((6, 2));
        a.set_entry((1, 0), one);
        a.set_entry((2, 1), -one);
        a.set_entry((4, 0), eps);
        a.set_entry((5, 1), -eps);
        let b = vec![one, one, zero, one, one, zero];
        let cones = vec![
            SupportedConeT::SecondOrderConeT(3),
            SupportedConeT::SecondOrderConeT(3),
        ];
        let mut settings = DefaultSettings::<F>::default();
        settings.verbose = false;
        settings.presolve_enable = false;
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).unwrap();
        assert!(
            solver
                .data
                .equilibration
                .soc3_boosts
                .iter()
                .any(|b| b.shift >= 190),
            "expected extreme shift >= 190 on 2^(-400) cone"
        );
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);

        // Rotate objective slightly and warm-start in place (exercises centered snapshot + update_q).
        // Use exact binary 0.75 = 3/4 so exact optimum is -(1 + sqrt(1 + 9/16)) = -9/4.
        let c1 = F::from_f64(0.75).unwrap();
        let q2 = vec![-one, -c1];
        solver.update_q(&q2).unwrap();
        solver.warm_start_from_self().unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        let want = -F::from_f64(2.25).unwrap();
        let err = (solver.solution.obj_val - want).abs().to_f64().unwrap();
        assert!(err < 1e-35, "warm-started extreme-boost err={err:.3e}");
    }
}
