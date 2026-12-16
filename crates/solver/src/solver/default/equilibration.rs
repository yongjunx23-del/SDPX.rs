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
        self.apply_delta(v, i64::from(self.shift));
    }

    /// Apply `L^{-1} = g^{-1} L(-σ)` in-place to the 3 rows `(r0, r0+1, r0+2)` of `v`
    /// in light-cone coordinates `(v0 + σ vk, (v0 - σ vk) * 2^(-2p))`.
    #[inline]
    pub fn apply_inverse<T: FloatT>(&self, v: &mut [T]) {
        self.apply_delta(v, -i64::from(self.shift));
    }

    /// Inverting a large boost can round the two leading components to
    /// the same magnitude. Round the returned slack's time component up
    /// by at most one ulp if necessary. Never project an exterior input
    /// or change the linear inverse used for residuals and certificates.
    #[inline]
    pub fn apply_inverse_cone<T: FloatT>(&self, v: &mut [T]) {
        self.apply_delta_cone(v, -i64::from(self.shift));
    }

    // Outward rounding is for returned cone points only. The forward
    // transform of a multiplier can lose its entire light-cone component:
    // leave that case to the solver's complementary-witness check.
    fn apply_delta_cone<T: FloatT>(&self, v: &mut [T], delta: i64) {
        let r = self.r0;
        let (t, x, y) = (v[r], v[r + 1], v[r + 2]);
        self.apply_delta(v, delta);
        let (u, a, b) = (v[r], v[r + 1], v[r + 2]);
        if delta > 0 && u == v[r + self.axis as usize].abs() {
            return;
        }
        let margin = |h: T, i: T, j: T| T::dot_slices(&[h, -i, -j], &[h, i, j]);
        if u > T::zero()
            && u.is_finite()
            && margin(u, a, b) < T::zero()
            && t >= T::zero()
            && margin(t, x, y) >= T::zero()
        {
            if let Some((_, e)) = u.frexp_f64() {
                let next = u + T::one().scale_pow2(e - T::precision_bits() as i64);
                if next.is_finite() && margin(next, a, b) >= T::zero() {
                    v[r] = next;
                }
            }
        }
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
        self.apply_forward_rows(v, false);
    }

    pub(super) fn apply_forward_rows(&self, v: &mut [T], cone_point: bool) {
        for boost in &self.soc3_boosts {
            if cone_point {
                boost.apply_delta_cone(v, i64::from(boost.shift));
            } else {
                boost.apply_forward(v);
            }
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

    /// Apply cone-preserving inverse `L^{-1}` to primal slack vector `s`.
    #[inline]
    pub fn apply_row_unboost_cone(&self, s: &mut [T]) {
        for boost in &self.soc3_boosts {
            boost.apply_inverse_cone(s);
        }
        for &(row, shift) in &self.lin_shifts {
            if row < s.len() {
                s[row] = s[row].scale_pow2(-shift);
            }
        }
    }

    /// Remap `(s, z)` on rows `0..limit` from `(src_soc, src_lin)` automorphisms
    /// to `(self.soc3_boosts, self.lin_shifts)` using differential light-cone shifts.
    pub(crate) fn remap_row_automorphisms(
        &self,
        src_soc_all: &[Soc3Boost],
        src_lin_all: &[(usize, i64)],
        s_vec: &mut [T],
        z_vec: &mut [T],
        limit: usize,
    ) {
        let src_soc = &src_soc_all[..src_soc_all.partition_point(|b| b.r0 + 3 <= limit)];
        let dst_soc = &self.soc3_boosts[..self.soc3_boosts.partition_point(|b| b.r0 + 3 <= limit)];
        if src_soc != dst_soc {
            let (mut i, mut j) = (0, 0);
            while i < src_soc.len() || j < dst_soc.len() {
                match (src_soc.get(i), dst_soc.get(j)) {
                    (Some(&sb), Some(&db)) if sb.r0 == db.r0 => {
                        if sb.axis == db.axis && sb.sign_pos == db.sign_pos {
                            let delta = db.shift as i64 - sb.shift as i64;
                            db.apply_delta(s_vec, delta);
                            db.apply_delta(z_vec, -delta);
                        } else {
                            sb.apply_inverse(s_vec);
                            db.apply_forward(s_vec);
                            sb.apply_forward(z_vec);
                            db.apply_inverse(z_vec);
                        }
                        i += 1;
                        j += 1;
                    }
                    (Some(&sb), Some(&db)) if sb.r0 < db.r0 => {
                        sb.apply_inverse(s_vec);
                        sb.apply_forward(z_vec);
                        i += 1;
                    }
                    (Some(&sb), None) => {
                        sb.apply_inverse(s_vec);
                        sb.apply_forward(z_vec);
                        i += 1;
                    }
                    (_, Some(&db)) => {
                        db.apply_forward(s_vec);
                        db.apply_inverse(z_vec);
                        j += 1;
                    }
                    (None, None) => break,
                }
            }
        }
        let src_lin = &src_lin_all[..src_lin_all.partition_point(|&(r, _)| r < limit)];
        let dst_lin = &self.lin_shifts[..self.lin_shifts.partition_point(|&(r, _)| r < limit)];
        if src_lin != dst_lin {
            let (mut i, mut j) = (0, 0);
            while i < src_lin.len() || j < dst_lin.len() {
                match (src_lin.get(i), dst_lin.get(j)) {
                    (Some(&(sr, ss)), Some(&(dr, ds))) if sr == dr => {
                        let delta = ds - ss;
                        if delta != 0 {
                            s_vec[dr] = s_vec[dr].scale_pow2(delta);
                            z_vec[dr] = z_vec[dr].scale_pow2(-delta);
                        }
                        i += 1;
                        j += 1;
                    }
                    (Some(&(sr, ss)), Some(&(dr, _))) if sr < dr => {
                        s_vec[sr] = s_vec[sr].scale_pow2(-ss);
                        z_vec[sr] = z_vec[sr].scale_pow2(ss);
                        i += 1;
                    }
                    (Some(&(sr, ss)), None) => {
                        s_vec[sr] = s_vec[sr].scale_pow2(-ss);
                        z_vec[sr] = z_vec[sr].scale_pow2(ss);
                        i += 1;
                    }
                    (_, Some(&(dr, ds))) => {
                        s_vec[dr] = s_vec[dr].scale_pow2(ds);
                        z_vec[dr] = z_vec[dr].scale_pow2(-ds);
                        j += 1;
                    }
                    (None, None) => break,
                }
            }
        }
    }

    /// Compute `‖L^{-1} E^{-1} v‖_∞` (original primal row space infinity norm).
    pub fn unscaled_primal_row_norm_inf(&self, v: &[T]) -> T {
        if !self.has_row_automorphisms() {
            return v.norm_inf_scaled(&self.einv);
        }
        crate::algebra::scratch::with_scratch(|tmp: &mut Vec<T>| {
            tmp.clear();
            tmp.extend(v.iter().zip(&self.einv).map(|(&vi, &ei)| vi * ei));
            self.apply_row_unboost(tmp);
            tmp.norm_inf()
        })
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
    fn primal_start_presolves_and_centers_a_boundary_disc() {
        fn check<T: FloatT>() {
            use crate::solver::default::DefaultVariables;
            let (z, u) = (T::zero(), T::one());
            // x0 = 1, (1, 1-x1, x1) in Q3. The supplied x1 = 0
            // is feasible but is on the boundary.
            let a = CscMatrix::new(4, 2, vec![0, 1, 3], vec![0, 2, 3], vec![u, u, -u]);
            let mut solver = DefaultSolver::new(
                &CscMatrix::zeros((2, 2)),
                &[z, -u],
                &a,
                &[u, u, u, z],
                &[ZeroConeT(1), SecondOrderConeT(3)],
                DefaultSettings::default(),
            )
            .unwrap();
            assert_eq!(solver.data.n, 1);
            let point = DefaultVariables::from_primal(&solver.data, &[z, z]).unwrap();
            assert_eq!((point.τ, point.κ), (u, u));
            assert!(point.s[0] > point.s[1..].norm());
            assert!(point.z[0] > point.z[1..].norm());
            assert!((point.s.dot(&point.z) - u).abs() < T::epsilon() * (32.0).as_T());
            let point = DefaultVariables::from_primal(&solver.data, &[z, u]).unwrap();
            assert_eq!(point.x, solver.data.equilibration.dinv);
            solver.set_initial_primal(&[z, z]).unwrap();
            assert!(solver.set_initial_primal(&[u]).is_err());
            assert!(solver.check_restart().is_ok());
            solver.solve();
            assert_eq!(solver.solution.status, SolverStatus::Solved);
            for &x in &solver.solution.x {
                assert!((x - u).abs() < solver.settings.tol_feas.sqrt());
            }
        }
        check::<f64>();
        check::<sdpx_arithmetic::Bits256>();
    }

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
    fn inverse_slack_rounds_up_once_only_for_interior_data() {
        type F = sdpx_arithmetic::Bits256;
        let boost = Soc3Boost {
            r0: 0,
            axis: 1,
            sign_pos: true,
            shift: 200,
        };
        let (one, zero) = (F::one(), F::zero());
        let half = one.scale_pow2(-1);
        let mut s = [one, zero, half];
        let mut linear = s;
        boost.apply_inverse(&mut linear);
        boost.apply_inverse_cone(&mut s);
        assert_eq!(s[0] - linear[0], one.scale_pow2(-256));
        assert_eq!(s[1..], linear[1..]);
        assert!(F::dot_slices(&[s[0], -s[1], -s[2]], &s) >= zero);
        let mut exterior = [one, zero, one + one];
        let mut expected = exterior;
        boost.apply_inverse(&mut expected);
        boost.apply_inverse_cone(&mut exterior);
        assert_eq!(exterior, expected);
    }

    #[test]
    fn dual_rounding_repairs_one_ulp_but_not_a_lost_light_coordinate() {
        type F = sdpx_arithmetic::Bits256;
        let one = F::one();
        let two = one + one;
        let src = [
            two + one.scale_pow2(-3),
            one.scale_pow2(-3),
            two + one.scale_pow2(-4),
        ];
        let margin = |v: &[F; 3]| F::dot_slices(&[v[0], -v[1], -v[2]], v);
        assert!(margin(&src) > F::zero());
        for shift in [127, 200] {
            let boost = Soc3Boost {
                r0: 0,
                axis: 1,
                sign_pos: true,
                shift,
            };
            let mut linear = src;
            let mut rounded = src;
            boost.apply_forward(&mut linear);
            boost.apply_delta_cone(&mut rounded, i64::from(shift));
            assert!(margin(&linear) < F::zero());
            if shift == 127 {
                assert_eq!(rounded[0] - linear[0], one.scale_pow2(-1));
                assert_eq!(rounded[1..], linear[1..]);
                assert!(margin(&rounded) >= F::zero());
            } else {
                assert_eq!(linear[0], -linear[1]);
                assert_eq!(rounded, linear);
            }
        }
    }

    #[test]
    fn repeated_partial_updates_do_not_invert_extreme_boosts() {
        type F = sdpx_arithmetic::Bits256;
        let (one, zero) = (F::one(), F::zero());
        let a = CscMatrix::from(&[
            [zero],
            [zero],
            [one.scale_pow2(-400)],
            [one.scale_pow2(-20)],
        ]);
        let p = CscMatrix::identity(1);
        let cones = [SecondOrderConeT(3), NonnegativeConeT(1)];
        let settings = DefaultSettings::<F> {
            presolve_enable: false,
            verbose: false,
            ..Default::default()
        };
        let make = |axis| {
            DefaultSolver::new(
                &p,
                &[-one],
                &a,
                &[one, zero, axis, zero],
                &cones,
                settings.clone(),
            )
            .unwrap()
        };
        let near = make(-one + one.scale_pow2(-160));
        assert!(near.data.equilibration.soc3_boosts.is_empty());
        let mut solver = make(-one);
        assert!(solver.data.equilibration.soc3_boosts[0].shift > 190);
        assert!(!solver.data.equilibration.lin_shifts.is_empty());
        let mut raw = vec![one, zero, -one, zero];
        for (i, x) in [
            (2, zero),
            (1, one.scale_pow2(-220)),
            (2, -one),
            (3, one + one),
            (1, zero),
        ] {
            raw[i] = x;
            solver.update_b(&(vec![i], vec![x])).unwrap();
            let eq = &solver.data.equilibration;
            let mut expected = raw.clone();
            eq.apply_row_boost(&mut expected);
            expected.hadamard(&eq.e);
            assert_eq!(solver.data.b, expected);
            assert_eq!(solver.data.get_normb(), raw.norm_inf());
        }
        let before = solver.data.b.clone();
        assert!(solver.update_b(&(vec![0, 4], vec![zero, one])).is_err());
        assert_eq!(solver.data.b, before);
        assert_eq!(solver.data.boost_input.as_ref().unwrap().b, raw);
        solver.update_q(&(vec![0], vec![-one - one])).unwrap();
        assert_eq!(solver.data.boost_input.as_ref().unwrap().q, [-one - one]);

        #[cfg(feature = "serde")]
        {
            use crate::solver::{JsonProblem, SolverJSONReadWrite};
            use std::io::Seek;
            let mut file = tempfile::tempfile().unwrap();
            solver.save_to_file(&mut file).unwrap();
            file.rewind().unwrap();
            let saved = JsonProblem::<F>::read(file).unwrap();
            assert_eq!(saved.P, p);
            assert_eq!(saved.A, a);
            assert_eq!(saved.q, [-one - one]);
            assert_eq!(saved.b, raw);
        }

        // After a partial update L(1, 0, 0) rounds to an exact boundary
        // ray. Its inverse is feasible in Q3, but violates Ax + s = b.
        solver.update_b(&[one, zero, zero, zero][..]).unwrap();
        let mut v = solver.variables.copy_of();
        v.x.fill(zero);
        v.z.fill(zero);
        v.s.copy_from_slice(&[one, zero, zero, zero]);
        let eq = &solver.data.equilibration;
        eq.apply_row_boost(&mut v.s);
        eq.apply_row_unboost_cone(&mut v.s);
        assert!(solver
            .data
            .boost_input
            .as_ref()
            .unwrap()
            .measure(&v, &mut solver.info));
        assert!(solver.info.res_primal > one.scale_pow2(-3));
        assert_eq!(solver.info.gap_abs, zero);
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

        // Verify unscaled `solution.s` stays strictly/weakly inside Q_3 even when
        // `2 * shift > PRECISION_BITS` while transverse `s_2` is representable.
        for blk in [0usize, 3usize] {
            let (s0, s1, s2) = (
                solver.solution.s[blk],
                solver.solution.s[blk + 1],
                solver.solution.s[blk + 2],
            );
            assert!(s0 >= zero);
            assert!(
                F::dot_slices(&[s0, -s1, -s2], &[s0, s1, s2]) >= zero,
                "unscaled s[{blk}..{}] violated Q_3",
                blk + 3
            );
        }

        // Verify on-disk `--warm-checkpoint` (`SDPXCKP4`) roundtrip preserves
        // extreme-boosted iterates without collapsing `1 +/- 2^(-400)` to boundary.
        let dir = tempfile::tempdir().unwrap();
        let ckpt_path = dir.path().join("extreme_boost.ckpt");
        solver.write_warm_checkpoint(&ckpt_path).unwrap();
        assert_eq!(&std::fs::read(&ckpt_path).unwrap()[..8], b"SDPXCKP4");

        let c2 = F::from_f64(0.5).unwrap();
        let q3 = vec![-one, -c2];
        let mut s_disk = DefaultSolver::new(&p, &q3, &a, &b, &cones, {
            let mut st = DefaultSettings::<F>::default();
            st.verbose = false;
            st.presolve_enable = false;
            st
        })
        .unwrap();
        s_disk.set_restart(&ckpt_path);
        s_disk.check_restart().unwrap();
        s_disk.solve();
        assert_eq!(s_disk.solution.status, SolverStatus::Solved);
        // max (x0 + 0.5 x1) on (x0 - 1)^2 + x1^2 <= 1 -> -(1 + sqrt(1.25))
        let want_disk = -(one + F::from_f64(1.25).unwrap().sqrt());
        let err_disk = (s_disk.solution.obj_val - want_disk)
            .abs()
            .to_f64()
            .unwrap();
        assert!(
            err_disk < 1e-35,
            "disk warm-checkpoint extreme-boost err={err_disk:.3e}"
        );
    }

    #[test]
    fn extreme_q3_keeps_the_essential_axial_multiplier() {
        // min x, w = 1 and (1, 1 - e*x, e*w) in Q3. The dual axis
        // scales as 1/e. Dropping it leaves a stationarity error of one.
        type F = sdpx_arithmetic::Bits256;
        let (one, zero) = (F::one(), F::zero());
        let e = one.scale_pow2(-400);
        let q = [one, zero];
        for (axis, sign) in [(1, one), (2, -one)] {
            let tr = 3 - axis;
            let mut b = [one, zero, zero, one];
            b[axis] = sign;
            let mut a = CscMatrix::<F>::zeros((4, 2));
            a.set_entry((axis, 0), e * sign);
            a.set_entry((tr, 1), -e);
            a.set_entry((3, 1), one);
            let cones = [SecondOrderConeT(3), ZeroConeT(1)];
            let settings = DefaultSettings {
                presolve_enable: false,
                verbose: false,
                ..Default::default()
            };
            let mut solver =
                DefaultSolver::new(&CscMatrix::zeros((2, 2)), &q, &a, &b, &cones, settings)
                    .unwrap();
            solver.solve();
            let sol = &solver.solution;
            assert_eq!(sol.status, SolverStatus::Solved);
            let tol = solver.settings.tol_feas;
            assert!((e * sol.z[0] - one).abs() < tol);
            assert_eq!(sol.z[axis], -sign * sol.z[0]);
            assert_eq!(sol.z[tr], zero);
            assert_eq!(sol.s[tr], zero);
            let mut rd = q.to_vec();
            a.t().gemv(&mut rd, &sol.z, one, one);
            let mut rp = sol.s.clone();
            a.gemv(&mut rp, &sol.x, one, one);
            assert!(rd.iter().all(|v| v.abs() < tol));
            assert!(rp.iter().zip(b).all(|(&s, rhs)| (s - rhs).abs() < tol));
            assert!(F::dot_slices(&sol.s, &sol.z).abs() < solver.settings.tol_gap_abs);
            // The restart vector must still be the original interior point.
            assert!(solver.step_lhs.z[0] > zero);
        }
    }

    #[test]
    fn extreme_q3_certifies_the_returned_dual_and_rejects_an_essential_multiplier() {
        fn run<const N: usize>(transverse: i64, expect: SolverStatus) {
            use sdpx_arithmetic::MpFloat;
            let (one, zero) = (MpFloat::<N>::one(), MpFloat::<N>::zero());
            let cones = [
                SecondOrderConeT(3),
                SecondOrderConeT(3),
                NonnegativeConeT(2),
            ];
            let a = CscMatrix::new(
                8,
                2,
                vec![0, 3, 6],
                vec![1, 4, 6, 2, 5, 7],
                vec![
                    one,
                    one.scale_pow2(-400),
                    -one.scale_pow2(-20),
                    -one,
                    -one.scale_pow2(transverse),
                    one,
                ],
            );
            let p = CscMatrix::zeros((2, 2));
            let q = [-one, -one];
            let b = [one, one, zero, one, one, zero, zero, one + one];
            let settings = DefaultSettings {
                verbose: false,
                ..Default::default()
            };
            let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).unwrap();
            solver.solve();
            let sol = &solver.solution;
            assert_eq!(sol.status, expect);
            assert_eq!(solver.info.status, expect);
            if expect != SolverStatus::Solved {
                return;
            }
            for v in [&sol.s, &sol.z] {
                for c in v[..6].chunks_exact(3) {
                    assert!(c[0] >= zero && MpFloat::dot_slices(&[c[0], -c[1], -c[2]], c) >= zero);
                }
            }
            let mut rd = q.to_vec();
            a.t().gemv(&mut rd, &sol.z, one, one);
            let mut rp = sol.s.clone();
            a.gemv(&mut rp, &sol.x, one, one);
            let tol = solver.settings.tol_feas;
            assert!(rd.iter().all(|v| v.abs() < tol));
            assert!(rp.iter().zip(b).all(|(&s, rhs)| (s - rhs).abs() < tol));
            assert_eq!(sol.obj_val_dual, -MpFloat::dot_slices(&b, &sol.z));
            assert!(
                (sol.obj_val - sol.obj_val_dual).abs() / sol.obj_val.abs()
                    < solver.settings.tol_gap_rel
            );
            let sz = MpFloat::dot_slices(&sol.s, &sol.z).abs();
            assert!(
                sz < solver.settings.tol_gap_abs
                    || sz / sol.obj_val.abs() < solver.settings.tol_gap_rel
            );
            if N == 4 {
                assert!(sol.z[3..6].iter().all(|&v| v == zero));
                // Checkpoint retains the interior iterate, not a zeroed block.
                assert!(solver.step_lhs.z[3] > zero);
                assert!(MpFloat::dot_slices(&sol.s, &sol.z).abs() < solver.settings.tol_gap_abs);
            }
        }
        run::<4>(-200, SolverStatus::Solved);
        // At 512 bits the affine gap passes one iteration before s'z.
        run::<8>(-200, SolverStatus::Solved);
        run::<4>(-198, SolverStatus::NumericalError);
        run::<8>(-198, SolverStatus::NumericalError);
        run::<16>(-198, SolverStatus::Solved);
    }

    #[test]
    fn soc3_auto_boost_parabolic_threshold_and_partial_update_b() {
        type F = sdpx_arithmetic::Bits256;
        let zero = F::zero();
        let one = F::one();
        // O(1) s-wave disc `(1, 1 - x0, -x1) in Q_3` plus parabolic near-threshold
        // disc `(1, 1 - eps_v * x0, -eps_u * x1) in Q_3` with `eps_v = 2^-140` (`v ~ eps^2`)
        // and `eps_u = 2^-70` (`u ~ eps`), plus upper bound `x1 <= b[7]`.
        // Full parabolic boost must select `shift ~ 70` (not `35`), bringing both
        // boosted spatial rows of disc 2 to O(1).
        let eps_u = one.scale_pow2(-70);
        let eps_v = one.scale_pow2(-140);
        let two = F::from_f64(2.0).unwrap();
        let p = CscMatrix::<F>::zeros((2, 2));
        let q = vec![-one, -one];
        let mut a = CscMatrix::<F>::zeros((8, 2));
        a.set_entry((1, 0), one);
        a.set_entry((2, 1), -one);
        a.set_entry((4, 0), eps_v);
        a.set_entry((5, 1), -eps_u);
        a.set_entry((6, 0), -one);
        a.set_entry((7, 1), one);
        let b = vec![one, one, zero, one, one, zero, zero, two];
        let cones = vec![
            SecondOrderConeT(3),
            SecondOrderConeT(3),
            NonnegativeConeT(2),
        ];
        let mut settings = DefaultSettings::<F>::default();
        settings.verbose = false;
        settings.presolve_enable = false;
        settings.input_sparse_dropzeros = false;
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).unwrap();
        assert_eq!(solver.data.equilibration.soc3_boosts.len(), 1);
        let shift = solver.data.equilibration.soc3_boosts[0].shift;
        assert!(
            (68..=72).contains(&shift),
            "parabolic disc must select full shift ~70, got {shift}"
        );
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        for blk in [0usize, 3usize] {
            let (s0, s1, s2) = (
                solver.solution.s[blk],
                solver.solution.s[blk + 1],
                solver.solution.s[blk + 2],
            );
            assert!(F::dot_slices(&[s0, -s1, -s2], &[s0, s1, s2]) >= zero);
        }

        // Partial `update_b` on row 7 (`x1 <= 0.5`) must leave the boosted Q_3 rows
        // `b[3..6]` bitwise untouched and converge accurately from warm start.
        let b_boosted_before = solver.data.b[3..6].to_vec();
        let half = F::from_f64(0.5).unwrap();
        solver.update_b(&(vec![7usize], vec![half])).unwrap();
        assert_eq!(solver.data.b[3..6], b_boosted_before[..]);
        solver.warm_start_from_self().unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        // With x1 <= 0.5 active on (x0 - 1)^2 + x1^2 <= 1, x0 = 1 + sqrt(0.75), obj = -(1.5 + sqrt(0.75)).
        let want = -(F::from_f64(1.5).unwrap() + F::from_f64(0.75).unwrap().sqrt());
        let err = (solver.solution.obj_val - want).abs().to_f64().unwrap();
        assert!(err < 1e-35, "partial update_b warm-start err={err:.3e}");
    }
}
