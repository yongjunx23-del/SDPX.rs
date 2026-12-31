//! Adaptive search-direction precision (`--search-direction-precision reduced|full`)
//! and termwise rounding-floor verification adapted from SDPB `experimental-cpu`
//! (`cpu-07-direction-precision`, `optimality.cxx`, `Direction_Accuracy.cxx`).
use crate::algebra::*;
use crate::solver::default::{DefaultProblemData, DefaultResiduals, DefaultVariables};

/// Target accurate bits for reduced-precision search directions (SDPB: 32).
pub const TARGET_DIRECTION_BITS: usize = 32;
/// Minimum acceptable accurate bits before automatic full-precision retry (SDPB: 24).
pub const MIN_DIRECTION_BITS: usize = 24;
/// SDPB `optimality.cxx`: rounding-error units and precision cutoff.
pub const NUM_ROUNDING_UNITS: f64 = 1000.0;
pub const MIN_PRECISION_WITHOUT_ROUNDING_ERRORS: usize = 1024;

/// Tracks per-step condition loss, cancellation loss, and retry diagnostics for
/// `--search-direction-precision=reduced`.
#[derive(Clone, Debug, Default)]
pub struct DirectionAccuracy {
    /// Estimated condition-number bit loss of the KKT / Schur factorization.
    pub factor_loss: Option<usize>,
    /// Estimated bit loss from cancellation in step computation.
    pub cancellation_loss: usize,
    /// Number of steps retried at full precision.
    pub repeated_total: usize,
    /// Number of retries triggered because `right_bits < MIN_DIRECTION_BITS`.
    pub repeated_below_min: usize,
    /// Last measured accurate direction bits.
    pub last_right_bits: Option<usize>,
}

impl DirectionAccuracy {
    #[allow(dead_code)]
    pub fn reset(&mut self) {
        self.factor_loss = None;
        self.cancellation_loss = 0;
        self.last_right_bits = None;
    }

    /// Recommend the RNS operand bit budget for the next search-direction solve
    /// (`None` means exact full working precision) given a dynamic target bit
    /// accuracy `target_bits`.
    pub fn next_rns_bits(&self, prec_bits: usize, target_bits: usize) -> Option<usize> {
        // Only activate reduced RNS above 256-bit and when the reduced bit budget
        // stays below 68% of full working precision (where RNS prime savings
        // clearly outweigh the single exact residual check per iteration).
        if prec_bits <= 256 || target_bits * 100 >= prec_bits * 68 {
            return None;
        }
        let target = target_bits.max(TARGET_DIRECTION_BITS);
        let raw_bits = match self.factor_loss {
            // Initial probe: 192 bits at 512-bit, 256 bits at 1024-bit.
            None => (prec_bits / 4).clamp(192, 256).max(target.saturating_add(64)),
            Some(loss) => loss.saturating_add(target).saturating_add(24).max(160),
        };
        // Quantize to 64-bit buckets so `ResidueCache` and RNS weight/CRT tables stay
        // hot across consecutive iterations instead of thrashing on 1-bit jitter.
        let p_bits = raw_bits.div_ceil(64) * 64;
        if p_bits * 100 >= prec_bits * 68 {
            None
        } else {
            Some(p_bits)
        }
    }

    /// Record a failed reduced-precision attempt so the same insufficient bit budget
    /// is never retried on the next iteration.
    pub fn record_retry_failure(&mut self, failed_bits: usize, measured_bits: usize) {
        let needed_loss = failed_bits
            .saturating_sub(measured_bits)
            .saturating_add(48);
        self.factor_loss = Some(match self.factor_loss {
            Some(prev) => prev.max(needed_loss),
            None => needed_loss,
        });
    }

    /// Update `cancellation_loss` from step magnitude vs complementarity trace `tr_xy`.
    pub fn update_cancellation<T: FloatT>(&mut self, step_sq_norm: T, tr_xy: T) {
        if !(step_sq_norm.is_finite() && tr_xy.is_finite() && tr_xy > T::zero()) {
            return;
        }
        if step_sq_norm > tr_xy {
            if let (Some((ms, es)), Some((mt, et))) =
                (step_sq_norm.frexp_f64(), tr_xy.frexp_f64())
            {
                if ms > 0.0 && mt > 0.0 {
                    let log2_ratio = (ms.log2() + es as f64) - (mt.log2() + et as f64);
                    let lost = ((log2_ratio.ceil().max(0.0) as usize) + 1) / 2;
                    self.cancellation_loss = self.cancellation_loss.max(lost);
                }
            }
        }
    }

    /// Update `factor_loss` directly from the observed end-to-end loss
    /// `budget - right_bits` (which already captures both factorization
    /// conditioning and cancellation without double-counting). Only reduced
    /// solves (without full-precision IR) may lower `factor_loss`.
    pub fn update_from_measured(&mut self, used_bits: Option<usize>, right_bits: usize, prec_bits: usize) {
        self.last_right_bits = Some(right_bits);
        let budget = used_bits.unwrap_or(prec_bits);
        let observed_loss = budget.saturating_sub(right_bits);
        if used_bits.is_some() {
            // Smooth upward immediately, decay up to 32 bits/iter so `factor_loss`
            // tracks improving conditioning tightly without lingering at a high probe.
            self.factor_loss = Some(match self.factor_loss {
                Some(prev) => observed_loss.max(prev.saturating_sub(32)),
                None => observed_loss,
            });
        } else if observed_loss > 0 {
            self.factor_loss = Some(match self.factor_loss {
                Some(prev) => prev.max(observed_loss),
                None => observed_loss,
            });
        }
    }
}

/// Deterministic SplitMix64 PRNG (zero external crate dependency) used for
/// SDPB's 3-probe `v^T Q^{-1} v` condition-loss estimator.
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

/// Estimate `factor_loss = max(0, max_{j=0..3} floor(log2(||R^{-T} v_j||_2^2)))`
/// for a scaled upper-triangular Cholesky factor `R` (SDPB `Q_System.cxx:536-559`).
#[allow(dead_code)]
pub fn estimate_cholesky_factor_loss<T: FloatT>(
    n: usize,
    seed: u64,
    mut solve_rt: impl FnMut(&mut [T]),
) -> usize {
    if n == 0 {
        return 0;
    }
    let mut rng = SplitMix64::new(seed);
    let mut v = vec![T::zero(); n];
    let mut max_exp = 0usize;
    for _probe in 0..3 {
        for slot in &mut v {
            *slot = rng.next_unit_f64().as_T();
        }
        solve_rt(&mut v);
        let sq = T::dot_slices(&v, &v);
        if let Some((m, e)) = sq.frexp_f64() {
            if m > 0.0 {
                let log2 = (m.log2() + e as f64).floor();
                if log2 > 0.0 {
                    max_exp = max_exp.max(log2 as usize);
                }
            }
        }
    }
    max_exp
}

/// Reusable scratch workspace for [`measure_direction_bits`] so reduced-precision
/// iterations incur zero per-step heap allocations.
pub struct DirectionCheckScratch<T> {
    pub res: DefaultResiduals<T>,
    pub px_cur: Vec<T>,
}

impl<T: FloatT> DirectionCheckScratch<T> {
    pub fn new(n: usize, m: usize) -> Self {
        Self {
            res: DefaultResiduals::new(n, m),
            px_cur: Vec::new(),
        }
    }
}

/// Measure accurate bits (`right_bits`) of a computed KKT Newton direction
/// `(dx, ds, dz, dtau, dkappa)` against the full-precision KKT equations:
/// - Dual eq (unscaled):   `dinv * (res.rx(step) + rhs.x) == 0`
/// - Primal eq (unscaled): `einv * (res.rz(step) + rhs.z) == 0`
/// - Homogeneous scalar eqs (when `!variables.fixed_tau`):
///   `rhs.τ + q^T dx + b^T dz + dκ + (2/τ) x^T P dx - (x^T P x / τ^2) dτ == 0`
///   and `κ dτ + τ dκ + rhs.κ == 0`.
///
/// For all non-ORE MPFR cones, `kktsystem.solve` computes `step.s = -(Hs * step.z + ds_const)`
/// directly, so any reduced-RNS error in `Hs * step.z` perturbs `step.s` and is directly
/// caught by the full-precision primal equation `res.rz(step) + rhs.z` without recomputing
/// a redundant full-precision `mul_Hs` pass.
///
/// Returns `min(prec_bits, floor(-log2(rel_err)))` in full working precision.
pub fn measure_direction_bits<T: FloatT>(
    data: &DefaultProblemData<T>,
    variables: &DefaultVariables<T>,
    step_lhs: &DefaultVariables<T>,
    step_rhs: &DefaultVariables<T>,
    tol_feas: T,
    tol_gap: T,
    scratch: &mut DirectionCheckScratch<T>,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
) -> usize {
    crate::algebra::with_rns_bits(None, || {
        measure_direction_bits_inner(
            data, variables, step_lhs, step_rhs, tol_feas, tol_gap, scratch, pool,
        )
    })
}

fn measure_direction_bits_inner<T: FloatT>(
    data: &DefaultProblemData<T>,
    variables: &DefaultVariables<T>,
    step_lhs: &DefaultVariables<T>,
    step_rhs: &DefaultVariables<T>,
    tol_feas: T,
    tol_gap: T,
    scratch: &mut DirectionCheckScratch<T>,
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
) -> usize {
    let prec_bits = T::PRECISION_BITS;
    let (n, m) = (data.n, data.m);
    let check_res = &mut scratch.res;
    check_res.update_with_pool(step_lhs, data, pool);

    if !step_lhs.τ.is_finite() || !step_lhs.κ.is_finite() {
        return 0;
    }

    // Guard against a trivially zero step when the RHS is non-zero.
    let step_x = step_lhs.x.norm_inf();
    let step_z = step_lhs.z.norm_inf();
    let step_s = step_lhs.s.norm_inf();
    if !(step_x.is_finite() && step_z.is_finite() && step_s.is_finite()) {
        return 0;
    }
    if step_x.is_zero()
        && step_z.is_zero()
        && step_s.is_zero()
        && (step_rhs.x.norm_inf() > T::zero()
            || step_rhs.z.norm_inf() > T::zero()
            || step_rhs.s.norm_inf() > T::zero())
    {
        return 0;
    }

    // Measure primal/dual linear KKT residuals in unscaled coordinates (matching
    // `DefaultInfo::update` semantics), normalized by the unscaled RHS rather than
    // `||dx||` so huge damped-Laguerre primal variables (`||x|| ~ 1e23`) never
    // mask residual stalls.
    let dinv = &data.equilibration.dinv;
    let einv = &data.equilibration.einv;
    let mut err_x = T::zero();
    let mut rhs_x = T::zero();
    for i in 0..n {
        let s = dinv[i];
        let v = ((check_res.rx[i] + step_rhs.x[i]) * s).abs();
        if !v.is_finite() {
            return 0;
        }
        if v > err_x {
            err_x = v;
        }
        let r = (step_rhs.x[i] * s).abs();
        if r > rhs_x {
            rhs_x = r;
        }
    }
    let mut err_z = T::zero();
    let mut rhs_z = T::zero();
    for i in 0..m {
        let s = einv[i];
        let v = ((check_res.rz[i] + step_rhs.z[i]) * s).abs();
        if !v.is_finite() {
            return 0;
        }
        if v > err_z {
            err_z = v;
        }
        let r = (step_rhs.z[i] * s).abs();
        if r > rhs_z {
            rhs_z = r;
        }
    }

    // Note: even in `fixed_tau` phase, `variables.τ` retains its fixed scale
    // (e.g. `1.2e-36` on `single_L27_1024`), and `DefaultInfo::update` always
    // divides unscaled residuals by `variables.τ`.
    let tau_scale = if variables.τ.is_finite() && variables.τ > T::zero() {
        variables.τ
    } else {
        T::one()
    };
    // Weak-duality-aware residual floors: by weak duality
    // `c^T x + b^T z = -s^T z - x^T r_d + z^T r_p`, so when unscaled `||x||`
    // is huge (e.g. `1e23..1e35` in high-precision PMPs), `r_d` must remain
    // accurate well past `tol_feas` (down to `~tol_gap / (n * ||x||)`) or
    // `|x^T r_d|` freezes the duality gap above `tol_gap`.
    let mut x_unscaled = T::zero();
    for i in 0..n {
        let v = (variables.x[i] * data.equilibration.d[i]).abs();
        if v > x_unscaled {
            x_unscaled = v;
        }
    }
    let mut z_unscaled = T::zero();
    for i in 0..m {
        let v = (variables.z[i] * data.equilibration.e[i]).abs();
        if v > z_unscaled {
            z_unscaled = v;
        }
    }
    let c_eq = data.equilibration.c;
    let x_mag = (x_unscaled / tau_scale).max(T::one());
    let z_mag = if c_eq > T::zero() {
        (z_unscaled / (c_eq * tau_scale)).max(T::one())
    } else {
        (z_unscaled / tau_scale).max(T::one())
    };
    let n_scale: T = (n.max(1) as f64).as_T();
    let m_scale: T = (m.max(1) as f64).as_T();
    let floor_factor: T = (0.01).as_T();
    let normq = data.normq.unwrap_or_else(T::one).max(T::one());
    let normb = data.normb.unwrap_or_else(T::one).max(T::one());
    let x_tol = (tol_feas * normq).min(tol_gap / (x_mag * n_scale));
    let z_tol = (tol_feas * normb).min(tol_gap / (z_mag * m_scale));
    let x_floor = floor_factor * x_tol * tau_scale * c_eq;
    let z_floor = floor_factor * z_tol * tau_scale;
    let denom_x = rhs_x.max(x_floor);
    let denom_z = rhs_z.max(z_floor);
    let rel_x = if denom_x > T::zero() { err_x / denom_x } else { err_x };
    let rel_z = if denom_z > T::zero() { err_z / denom_z } else { err_z };
    let mut rel = rel_x.max(rel_z);

    // Homogeneous self-dual scalar equations (when τ is free).
    if !variables.fixed_tau && variables.τ > T::zero() {
        let mut quad_term = T::zero();
        let mut quad_scale = T::zero();
        if data.P.nnz() > 0 {
            let sym_p = data.P.sym_up();
            if scratch.px_cur.len() != n {
                scratch.px_cur.resize(n, T::zero());
            } else {
                scratch.px_cur.fill(T::zero());
            }
            sym_p.symv(&mut scratch.px_cur, &variables.x, T::one(), T::zero());
            let x_p_dx = scratch.px_cur.dot(&step_lhs.x);
            let x_p_x = scratch.px_cur.dot(&variables.x);
            let t1 = (x_p_dx + x_p_dx) / variables.τ;
            let t2 = (x_p_x / (variables.τ * variables.τ)) * step_lhs.τ;
            quad_term = t1 - t2;
            quad_scale = t1.abs().max(t2.abs());
        }
        let res_tau = (step_rhs.τ
            + check_res.products.qx
            + check_res.products.bz
            + step_lhs.κ
            + quad_term)
            .abs();
        let denom_tau = step_rhs
            .τ
            .abs()
            .max(check_res.products.qx.abs())
            .max(check_res.products.bz.abs())
            .max(step_lhs.κ.abs())
            .max(quad_scale);
        let rel_tau = if denom_tau > T::zero() {
            res_tau / denom_tau
        } else {
            res_tau
        };
        let t_k = variables.κ * step_lhs.τ;
        let k_t = variables.τ * step_lhs.κ;
        let res_kappa = (t_k + k_t + step_rhs.κ).abs();
        let denom_kappa = t_k.abs().max(k_t.abs()).max(step_rhs.κ.abs());
        let rel_kappa = if denom_kappa > T::zero() {
            res_kappa / denom_kappa
        } else {
            res_kappa
        };
        if !rel_tau.is_finite() || !rel_kappa.is_finite() {
            return 0;
        }
        rel = rel.max(rel_tau).max(rel_kappa);
    }

    if !rel.is_finite() {
        return 0;
    }
    if rel.is_zero() {
        return prec_bits;
    }
    match rel.frexp_f64() {
        Some((mant, exp)) if mant > 0.0 => {
            let log2_rel = mant.log2() + exp as f64;
            let bits = (-log2_rel).floor();
            if bits <= 0.0 {
                0
            } else {
                (bits as usize).min(prec_bits)
            }
        }
        _ => 0,
    }
}

/// SDPB `optimality.cxx` relative rounding floor:
/// `1000 * 2^{-64 * ceil(prec / 64)}` when `has_obj && prec < 1024`, else `0`.
#[allow(dead_code)]
pub fn relative_rounding_floor<T: FloatT>(has_objective: bool) -> T {
    let prec = T::PRECISION_BITS;
    if !has_objective || prec >= MIN_PRECISION_WITHOUT_ROUNDING_ERRORS {
        return T::zero();
    }
    let word_bits = if T::IS_MPFR {
        64 * prec.div_ceil(64)
    } else {
        53
    };
    let units: T = (NUM_ROUNDING_UNITS).as_T();
    units.scale_pow2(-(word_bits as i64))
}

/// Check if `(res_primal, res_dual)` satisfy either exact `tol_feas` OR the
/// termwise rounding-error floor (`relative_rounding_floor * termwise_scale`).
#[allow(dead_code)]
pub fn termwise_feasibility_ok<T: FloatT>(
    data: &DefaultProblemData<T>,
    variables: &DefaultVariables<T>,
    residuals: &DefaultResiduals<T>,
    res_primal: T,
    res_dual: T,
    tol_feas: T,
) -> bool {
    if res_primal < tol_feas && res_dual < tol_feas {
        return true;
    }
    let has_obj = !data.q.iter().all(|v| v.is_zero()) || data.P.nnz() > 0;
    let floor = relative_rounding_floor::<T>(has_obj);
    if floor.is_zero() {
        return false;
    }
    let tau = variables.τ.abs().max(T::min_positive_value());
    let x_inf = variables.x.norm_inf() / tau;
    let s_inf = variables.s.norm_inf() / tau;
    let z_inf = variables.z.norm_inf() / tau;
    let b_inf = data.b.norm_inf();
    let q_inf = data.q.norm_inf();
    let a_max = data.A.nzval.iter().fold(T::zero(), |m, &v| m.max(v.abs()));
    let p_max = data.P.nzval.iter().fold(T::zero(), |m, &v| m.max(v.abs()));

    let primal_scale = (a_max * x_inf + s_inf + b_inf).max(T::one());
    let dual_scale = (p_max * x_inf + a_max * z_inf + q_inf).max(T::one());
    let _ = residuals;
    let p_ok = res_primal < tol_feas || res_primal < floor * primal_scale;
    let d_ok = res_dual < tol_feas || res_dual < floor * dual_scale;
    p_ok && d_ok
}
