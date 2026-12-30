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
