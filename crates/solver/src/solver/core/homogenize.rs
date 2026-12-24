//! Homogenization τ-scale heuristics: chase detection, restart scale selection,
//! and the transition into the fixed-τ end phase.

use crate::algebra::{AsFloatT, FloatT};
use std::collections::VecDeque;

/// KKT-initializer scale `‖s‖∞·‖z‖∞` above which a wide-type solve starts at
/// the τ-chase restart scale (see `default_start`).
pub(crate) const CHASE_START_SCALE: f64 = 1e15;

/// When to enter the fixed-τ phase: the embedding has settled on a τ > 0
/// point and is in its fast phase. Over the last 10 iterates τ stays within
/// 10% and the larger feasibility residual fell tenfold; the relative gap is
/// at most 1e-8 and the last three steps were at least 0.8. τ can sit on a
/// false plateau before the τ chase (Λ19: 0.15 over iterations 15–24, then
/// 0.0096 from 42; Λ27: 0.066, then a 50-fold fall), and fixing it there
/// cost 8–112 iterations; the fast-phase test waits for the settled value.
/// HSD infeasibility detection has acted by then (τ → 0 with κ bounded
/// never satisfies the τ test).
#[derive(Default)]
pub(crate) struct FixedTauSwitch<T> {
    recent: VecDeque<(T, T, T)>,
}

impl<T: FloatT> FixedTauSwitch<T> {
    const WINDOW: usize = 10;
    const WARM_WINDOW: usize = 3;

    pub(crate) fn observe(
        &mut self,
        gap: T,
        tau: T,
        ktratio: T,
        res: T,
        α: T,
        warm: bool,
    ) -> bool {
        if !(gap.is_finite() && tau.is_finite() && tau > T::zero() && res.is_finite()) {
            self.recent.clear();
            return false;
        }
        self.recent.push_back((tau, res, α));
        if self.recent.len() > Self::WINDOW + 1 {
            self.recent.pop_front();
        }
        if gap > (1e-8).as_T()
            || !ktratio.is_finite()
            || ktratio < T::zero()
            || ktratio > T::one()
        {
            return false;
        }
        let fast = self.recent.len() >= 3
            && self
                .recent
                .iter()
                .rev()
                .take(3)
                .all(|e| e.2 >= (0.8).as_T());
        if !fast {
            return false;
        }
        // Standard settled-τ test (cold or warm starts). Requires κ/τ <= 1
        // (checked above) so fixed-τ can never freeze an unsolvable κ/τ > 1.
        if self.recent.len() > Self::WINDOW {
            let (lo, hi) = self
                .recent
                .iter()
                .fold((T::infinity(), T::zero()), |(lo, hi), e| {
                    (T::min(lo, e.0), T::max(hi, e.0))
                });
            if hi <= lo * (1.1).as_T() && res <= self.recent[0].1 * (0.1).as_T() {
                return true;
            }
        }
        // Accelerated warm-tail test: a warm/exact restart begins near the
        // settled τ; once κ/τ <= 1e-6, τ stays within 10% across 3 fast steps,
        // and feasibility residuals contract at least fourfold, enter fixed-τ
        // without waiting 10 extra factorizations.
        if warm && self.recent.len() > Self::WARM_WINDOW && ktratio <= (1e-6).as_T() {
            let tail_start = self.recent.len() - 1 - Self::WARM_WINDOW;
            let (lo, hi) = self
                .recent
                .iter()
                .skip(tail_start)
                .fold((T::infinity(), T::zero()), |(lo, hi), e| {
                    (T::min(lo, e.0), T::max(hi, e.0))
                });
            if hi <= lo * (1.1).as_T() && res <= self.recent[tail_start].1 * (0.25).as_T() {
                return true;
            }
        }
        false
    }
}

/// Detects a τ chase on a unit-scale first attempt: since the relative gap
/// last improved tenfold, μ fell by 1e4 while τ fell below `1e-2·τ₀`. On
/// Λ27 the gap stalls near 1e-12 while μ keeps falling (451 iterations from
/// τ₀ = 1, 181 from 1e-30). A converging solve lowers μ and the gap together
/// (Λ27-rs iterations 10–25: both about 1e5); in the chase μ falls 1e4 per
/// 20 iterations while the gap stays within 10×. τ < 1e-4·τ₀ held only from
/// iteration 88 on Λ27-rs (gap stalled from 32; τ < 1e-2 from 68), while
/// converging unit starts settle well above 1e-2 (Λ19-rs 0.14, ising11 2.7).
///
/// An automatic start at the restart scale can chase again: Λ35-rs at 1024
/// bits from τ₀ = 3e-39 rises to 3e-33, then from iteration ~115 (gap 1e-12)
/// τ falls 0.12 orders per iteration to 2.5e-89 (605 iterations). Such an
/// attempt is measured against its peak τ and restarts at `deep_tau`. Too
/// small a τ₀ costs far less than a chase: Λ35-rs takes 283–284 iterations
/// from 1e-90 or 1e-120, Λ27-rs 138/158/200 from 1e-29/1e-50/1e-78.
///
/// Below `1e-2·τ₀` a first attempt also fires on a short window: over the
/// last `WINDOW` iterations μ fell at least 30-fold while the gap fell less
/// than half as many decades. Once τ settles the gap falls with μ (slope
/// about 1); in a chase the gap is about μ/τ² with τ falling 0.4 decades
/// per decade of μ, so the slope is 0.2–0.5. A gap that still creeps
/// tenfold every 7–10 iterations keeps re-anchoring the rule above: 12_min
/// (SDPA, 512 bits) has window slopes 0.5 → 0.2 over iterations 33–45 and
/// fired only at 45, csdr3 at tolerance 1e-12 at 46 (window: 39). Healthy
/// landings show such windows only above the τ test (truss5 τ 0.08–0.11,
/// Λ19-rs 0.13).
///
/// The window also fires above `1e-2·τ₀` when the iterate moves out along
/// a ray: over the window τ fell at least fourfold while the unscaled
/// `‖s‖∞` and `‖z‖∞` each stayed within 1.5×, so (x, s, z)/τ only grows.
/// dE3 (256 bits) holds s at 1.07 and z within 1.42× over iterations 25–31
/// while τ falls 0.86 → 0.165, and 12_min both within 1.3× over 11–17 (τ
/// 1.37 → 0.125); their first attempts end Solved at 62 and 51 without the
/// restart, but 12_min's objective is then off by 1.4e-5 and both points'
/// original-coordinate residuals are 1e2–1e12 times those after it. The
/// rule moves dE3 from 41 to 31 and 12_min from 33 to 17. Elsewhere the
/// closest window with that slope and fall keeps the sides within 2.1×
/// (SOCP sched, iteration 7) or 2.9× (truss5).
#[derive(Default)]
pub(crate) struct TauChase<T> {
    anchor: Option<(T, T)>,
    peak: T,
    /// `(gap, μ, τ, ‖s‖∞, ‖z‖∞)` of the last `WINDOW + 1` first-attempt
    /// iterates.
    recent: VecDeque<(T, T, T, T, T)>,
}

impl<T: FloatT> TauChase<T> {
    const WINDOW: usize = 6;

    /// `reference`: the attempt's τ₀, or `None` for its peak τ so far.
    /// `sides`: the iterate's `(‖s‖∞, ‖z‖∞)`, read on first attempts only.
    pub(crate) fn observe(
        &mut self,
        gap: T,
        mu: T,
        tau: T,
        kappa: Option<T>,
        sides: impl FnOnce() -> (T, T),
        reference: Option<T>,
    ) -> bool {
        if !(gap.is_finite() && mu.is_finite() && tau.is_finite() && tau > T::zero()) {
            return false;
        }
        self.peak = T::max(self.peak, tau);
        if let Some(tau0) = reference {
            let (s, z) = sides();
            self.recent.push_back((gap, mu, tau, s, z));
            if self.recent.len() > Self::WINDOW + 1 {
                self.recent.pop_front();
            }
            if let (true, Some(&(gap0, mu0, t0, s0, z0))) =
                (self.recent.len() > Self::WINDOW, self.recent.front())
            {
                let (fell, gained) = (mu0 / mu, gap0 / gap);
                let within = |a: T, b: T| T::max(a / b, b / a) <= (1.5).as_T();
                let ray = t0 >= tau * (4.0).as_T() && within(s, s0) && within(z, z0);
                if (tau < tau0 * (1e-2).as_T() || ray)
                    && fell >= (30.0).as_T()
                    && gained * gained < fell
                {
                    return true;
                }
                // Wide precision: when τ has fallen below 1e-2·τ₀ and keeps
                // shrinking while κ/τ stays small (feasible, not heading to
                // infeasibility), check unscaled complementarity μ/τ² directly.
                // Cancellation against dual residuals can mask a τ chase in
                // `gap` while μ/τ² stalls.
                if T::IS_MPFR
                    && tau < tau0 * (1e-2).as_T()
                    && t0 >= tau * (2.0).as_T()
                    && fell >= (8.0).as_T()
                    && kappa.is_some_and(|k| k.is_finite() && k < tau * (0.1).as_T())
                {
                    let tau_ratio = tau / t0;
                    let comp_gained = fell * tau_ratio * tau_ratio;
                    if comp_gained * comp_gained < fell {
                        return true;
                    }
                }
            }
        }
        // A start's gap is ~0 (equal costs), so a first anchor there never
        // moves. Against the peak, anchor in the convergence phase only:
        // Λ27-rs (no chase) stalls near gap 1e-13 at iterations 89–99 while
        // μ falls 266-fold, and fired from its start anchor.
        if reference.is_none() && gap > (1e-6).as_T() {
            self.anchor = None;
            return false;
        }
        let tau0 = reference.unwrap_or(self.peak);
        match self.anchor {
            Some((best, _)) if gap >= best * (0.1).as_T() => {}
            _ => {
                self.anchor = Some((gap, mu));
                return false;
            }
        }
        let (_, mu0) = self.anchor.unwrap();
        mu <= mu0 * (1e-4).as_T() && tau < tau0 * (1e-2).as_T()
    }

    /// Restart scale: the current τ, at most `eps^(1/8)` (about 1e-29 at
    /// 768 bits, 0.01 in binary64), and at least `max(deep_tau, 1e-20)` deep
    /// for wide types so 128/256-bit restarts do not stall at shallow `eps^(1/8)`.
    pub(crate) fn restart_tau(tau: T) -> T {
        let base = T::epsilon().sqrt().sqrt().sqrt();
        let target = if T::IS_MPFR {
            T::min(base, T::max(Self::deep_tau(), (1e-20).as_T()))
        } else {
            base
        };
        T::min(tau, target)
    }

    /// Second restart scale: 2^-341 (`eps^(1/3)` at 1024 bits, 2.2e-103),
    /// clamped to [`eps^(1/2)`, `eps^(1/3)`]. A restart lands best near the
    /// solution's τ, a property of the problem rather than the precision:
    /// Λ35-s70 settles near τ 1e-100 at 768 and at 1024 bits alike, and
    /// from `eps^(1/3)` = 8.6e-78 at 768 bits it took 568 iterations against
    /// 357 from 1e-103 (l82). Restarting too deep costs about 1 iteration
    /// per decade (Λ35-rs at 1024 bits: 347 from 2.2e-103, 382 from
    /// 1e-139), too shallow about 9, so the scale errs deep. Above 1024
    /// bits it stays `eps^(1/3)`; below 682 bits it is `eps^(1/2)`.
    pub(crate) fn deep_tau() -> T {
        let eps = T::epsilon();
        let target: T = (2.0f64).powi(-341).as_T();
        T::max(eps.sqrt(), T::min(eps.cbrt(), target))
    }

    /// The side a chase restart keeps at its unscaled start: the dual
    /// (`true`) when only the primal grew past its start, the primal when
    /// only the dual did; `None` (both rescaled) otherwise. `now`: the
    /// chased iterate's original-coordinate `(‖s‖∞, ‖z‖∞)`; `start`: the
    /// restart's before scaling.
    pub(crate) fn kept_side(now: (T, T), start: (T, T)) -> Option<bool> {
        match (now.0 > start.0, now.1 > start.1) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            (true, true) => {
                // When one side stayed within an order of magnitude of its
                // start while the other grew past 100×, preserve the near-start
                // side rather than blowing it up by 1/τ₀ on a deep restart.
                let p = now.0 / start.0;
                let d = now.1 / start.1;
                let near: T = (10.0).as_T();
                let far: T = (100.0).as_T();
                if p > far && d <= near {
                    Some(true)
                } else if d > far && p <= near {
                    Some(false)
                } else {
                    None
                }
            }
            (false, false) => None,
        }
    }
}

#[cfg(test)]
mod tau_chase_tests {
    use super::TauChase;

    #[test]
    fn fires_on_gap_stall_with_falling_mu_only() {
        // Healthy run: gap and μ fall together.
        let mut c = TauChase::<f64>::default();
        for k in 0..60 {
            let v = 10f64.powi(-k / 2);
            assert!(!c.observe(v, v, v, Some(v), || (1.0, 1.0), Some(1.0)));
        }
        // Stall: gap flat at 1e-13 while μ falls; fires once μ drops 1e4.
        let mut c = TauChase::<f64>::default();
        let mut fired = None;
        for k in 0..40 {
            let mu = 1e-20 * 10f64.powi(-k);
            if c.observe(1e-13, mu, 1e-11, Some(1e-15), || (1.0, 1.0), Some(1.0)) {
                fired = Some(k);
                break;
            }
        }
        assert_eq!(fired, Some(4));
        // Against the peak: a settled τ never fires; τ falling 100-fold
        // below its peak with a stalled gap does.
        let mut c = TauChase::<f64>::default();
        assert!((0..40).all(|k| {
            !c.observe(
                1e-13,
                10f64.powi(-k),
                1e-33,
                Some(1e-36),
                || (1.0, 1.0),
                None,
            )
        }));
        let mut c = TauChase::<f64>::default();
        let fired = (0..40).position(|k| {
            c.observe(
                1e-17,
                10f64.powi(-2 * k),
                1e-33 * 10f64.powi(-k / 4),
                Some(1e-36),
                || (1.0, 1.0),
                None,
            )
        });
        assert_eq!(fired, Some(12));
        // ... but not from a start-phase anchor (gap above 1e-6).
        let mut c = TauChase::<f64>::default();
        assert!(!c.observe(1e-222, 1.0, 1e-27, Some(1e-30), || (1.0, 1.0), None));
        assert!((0..12).all(|k| {
            !c.observe(
                1e3,
                10f64.powi(-4 * k),
                1e-27,
                Some(1e-30),
                || (1.0, 1.0),
                None,
            )
        }));
        assert!(!c.observe(1e-13, 1e-60, 1e-30, Some(1e-33), || (1.0, 1.0), None));
        assert!(!c.observe(1e-13, 1e-62, 1e-30, Some(1e-33), || (1.0, 1.0), None));
        // A gap creeping tenfold per 8 iterations re-anchors while μ falls
        // only 10^2.7 per period; the window (slope 0.38) fires once τ is
        // below 1e-2·τ₀.
        let mut c = TauChase::<f64>::default();
        let fired = (0..40).position(|k| {
            let k = k as f64;
            let tau = if k < 20.0 { 0.1 } else { 1e-3 };
            c.observe(
                10f64.powf(-k / 8.0),
                10f64.powf(-k / 3.0),
                tau,
                Some(tau * 1e-3),
                || (1.0, 1.0),
                Some(1.0),
            )
        });
        assert_eq!(fired, Some(20));
        // Above 1e-2·τ₀: τ falling 0.15 decades per iteration with s and z
        // fixed (a ray) and the gap at slope 0.3 fires once the window is
        // full; with z doubling per window only the τ test fires, at 14.
        let ray = |grow: f64| {
            let mut c = TauChase::<f64>::default();
            (0..20).position(|k| {
                let (k, mu) = (k as f64, 10f64.powf(-(k as f64) / 2.0));
                let tau = 10f64.powf(-0.15 * k);
                c.observe(
                    mu.powf(0.3),
                    mu,
                    tau,
                    Some(tau * 1e-3),
                    || (1.0, grow.powf(k / 6.0)),
                    Some(1.0),
                )
            })
        };
        assert_eq!(ray(1.0), Some(6));
        assert_eq!(ray(2.0), Some(14));
        assert_eq!(TauChase::<f64>::deep_tau(), f64::EPSILON.sqrt());
        assert_eq!(TauChase::<f64>::restart_tau(1e-11), 1e-11);
        // Asymmetric growth preserves the side that stayed near its start.
        assert_eq!(
            TauChase::<f64>::kept_side((1e6, 2.0), (10.0, 1.0)),
            Some(true)
        );
        assert_eq!(
            TauChase::<f64>::kept_side((2.0, 1e6), (1.0, 10.0)),
            Some(false)
        );
        assert_eq!(TauChase::<f64>::kept_side((1e3, 1e3), (1.0, 1.0)), None);
        // Wide precision detects a μ/τ² stall when τ falls rapidly with small κ/τ,
        // and skips it when κ/τ is large (infeasible trajectory).
        use num_traits::FromPrimitive;
        use sdpx_arithmetic::Bits128;
        let mut c128 = TauChase::<Bits128>::default();
        let fired128 = (0..20).position(|k| {
            let mu = Bits128::from_f64(1e-5 * 10f64.powf(-0.2 * k as f64)).unwrap();
            let tau = Bits128::from_f64(5e-3 * 10f64.powf(-0.1 * k as f64)).unwrap();
            let gap = Bits128::from_f64(1e-2 * 10f64.powf(-0.15 * k as f64)).unwrap();
            let kappa = tau * Bits128::from_f64(1e-4).unwrap();
            c128.observe(
                gap,
                mu,
                tau,
                Some(kappa),
                || {
                    (
                        Bits128::from_f64(10.0).unwrap(),
                        Bits128::from_f64(1.0).unwrap(),
                    )
                },
                Some(Bits128::from_f64(1.0).unwrap()),
            )
        });
        assert_eq!(fired128, Some(6));
        let mut c128_infeas = TauChase::<Bits128>::default();
        assert!((0..20).all(|k| {
            let mu = Bits128::from_f64(1e-5 * 10f64.powf(-0.2 * k as f64)).unwrap();
            let tau = Bits128::from_f64(5e-3 * 10f64.powf(-0.1 * k as f64)).unwrap();
            let gap = Bits128::from_f64(1e-2 * 10f64.powf(-0.15 * k as f64)).unwrap();
            let kappa = Bits128::from_f64(1.0).unwrap();
            !c128_infeas.observe(
                gap,
                mu,
                tau,
                Some(kappa),
                || {
                    (
                        Bits128::from_f64(10.0).unwrap(),
                        Bits128::from_f64(1.0).unwrap(),
                    )
                },
                Some(Bits128::from_f64(1.0).unwrap()),
            )
        }));
        assert_eq!(
            TauChase::<Bits128>::restart_tau(Bits128::from_f64(1e-5).unwrap()),
            TauChase::<Bits128>::deep_tau()
        );
    }

    #[test]
    fn deep_restart_scale_is_precision_independent_where_it_can_be() {
        use crate::algebra::{AsFloatT, FloatT};
        use sdpx_arithmetic::{Bits1024, Bits2048, Bits512, Bits768};
        // (deep, eps^(1/2), eps^(1/3), 2^-341)
        fn parts<T: FloatT>() -> (T, T, T, T) {
            let eps = T::epsilon();
            (
                TauChase::<T>::deep_tau(),
                eps.sqrt(),
                eps.cbrt(),
                (2.0f64).powi(-341).as_T(),
            )
        }
        let (deep, _, cbrt, target) = parts::<Bits1024>();
        assert!(deep == cbrt && deep == target);
        let (deep, _, _, target) = parts::<Bits768>();
        assert!(deep == target);
        let (deep, sqrt, _, _) = parts::<Bits512>();
        assert!(deep == sqrt);
        let (deep, _, cbrt, _) = parts::<Bits2048>();
        assert!(deep == cbrt);
    }

    #[test]
    fn restart_keeps_the_side_that_did_not_grow() {
        // Λ35-rs: primal 1e94 against a start of 1.3e3, dual 1.5e8 against 4.6e9.
        assert_eq!(
            TauChase::<f64>::kept_side((1e94, 1.5e8), (1.3e3, 4.6e9)),
            Some(true)
        );
        assert_eq!(
            TauChase::<f64>::kept_side((1e2, 1e40), (1e3, 1e9)),
            Some(false)
        );
        assert_eq!(TauChase::<f64>::kept_side((1e94, 1e40), (1e3, 1e9)), None);
        assert_eq!(TauChase::<f64>::kept_side((1e2, 1e8), (1e3, 1e9)), None);
    }
}

#[cfg(test)]
mod fixed_tau_switch_tests {
    use super::FixedTauSwitch;

    #[test]
    fn needs_settled_tau_fast_steps_and_small_gap() {
        // Fast phase with τ settled (cold start): fires once 11 iterates exist.
        let mut s = FixedTauSwitch::<f64>::default();
        let fired = (0..30).position(|k| {
            s.observe(
                1e-9 * 0.5f64.powi(k),
                0.0096,
                1e-12,
                1e-3 * 0.5f64.powi(k),
                0.9,
                false,
            )
        });
        assert_eq!(fired, Some(10));
        // Warm restart accelerates entry to 4 iterates (3 transitions) once
        // κ/τ <= 1e-6, τ stays within 10%, steps >= 0.8, and res contracts >= 4x.
        let mut sw_warm = FixedTauSwitch::<f64>::default();
        let mut sw_infeas = FixedTauSwitch::<f64>::default();
        for k in 0..4 {
            let res = 1e-10 * 0.5f64.powi(k);
            assert!(!sw_infeas.observe(1e-12, 1.0, 1e-2, res, 0.95, true));
            let fired = sw_warm.observe(1e-12, 1.0, 1e-12, res, 0.95, true);
            assert_eq!(fired, k == 3);
        }
        // An unsolvable κ/τ > 1 must NEVER trigger either the warm 3-step
        // branch or the standard 10-step branch, even with zero residuals.
        let mut sw_high_kt = FixedTauSwitch::<f64>::default();
        assert!((0..16).all(|_| !sw_high_kt.observe(0.0, 1.0, 8.0, 0.0, 0.9, true)));
        let mut sw_high_kt_cold = FixedTauSwitch::<f64>::default();
        assert!((0..16).all(|_| !sw_high_kt_cold.observe(0.0, 1.0, 8.0, 0.0, 0.9, false)));
        // Λ19-like false plateau: τ flat while steps are short (0.4–0.75),
        // then τ falls 20% per iterate with long steps; neither qualifies.
        let mut s = FixedTauSwitch::<f64>::default();
        assert!((0..40).all(|k| {
            let (tau, α) = if k < 12 {
                (0.15, 0.6)
            } else {
                (0.15 * 0.8f64.powi(k - 12), 0.9)
            };
            !s.observe(1e-9, tau, 1e-12, 1e-3 * 0.5f64.powi(k), α, false)
        }));
        // Short steps or a large gap block it.
        let mut s = FixedTauSwitch::<f64>::default();
        assert!((0..30).all(|k| !s.observe(1e-9, 0.01, 1e-12, 1e-3 * 0.5f64.powi(k), 0.5, false)));
        let mut s = FixedTauSwitch::<f64>::default();
        assert!((0..30).all(|k| !s.observe(1e-6, 0.01, 1e-12, 1e-3 * 0.5f64.powi(k), 0.9, false)));
    }
}
