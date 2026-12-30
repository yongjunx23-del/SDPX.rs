use super::*;
use crate::algebra::*;
use crate::io::PrintTarget;
use crate::solver::core::SolverStatus;
use crate::solver::kkt::LinearSolverInfo;
use crate::timers::*;

/// Solver progress metrics, residuals, and termination tracking.
#[repr(C)]
#[derive(Default, Debug, Clone)]
pub struct DefaultInfo<T> {
    /// interior point path parameter μ
    pub mu: T,
    /// interior point path parameter reduction ratio σ
    pub sigma: T,
    /// step length for the current iteration
    pub step_length: T,
    /// number of iterations
    pub iterations: u32,
    /// primal objective value
    pub cost_primal: T,
    /// dual objective value
    pub cost_dual: T,
    /// primal residual
    pub res_primal: T,
    /// dual residual
    pub res_dual: T,
    /// primal infeasibility residual
    pub res_primal_inf: T,
    /// dual infeasibility residual
    pub res_dual_inf: T,
    /// absolute duality gap
    pub gap_abs: T,
    /// relative duality gap
    pub gap_rel: T,
    /// κ/τ ratio
    pub ktratio: T,
    /// Unnormalized primal and dual residual norms (scaled problem).
    pub(crate) residual_norms: (T, T),

    // previous iterate
    /// primal object value from previous iteration
    pub(crate) prev_cost_primal: T,
    /// dual objective value from previous iteration
    pub(crate) prev_cost_dual: T,
    /// primal residual from previous iteration
    pub(crate) prev_res_primal: T,
    /// dual residual from previous iteration
    pub(crate) prev_res_dual: T,
    /// absolute duality gap from previous iteration
    pub(crate) prev_gap_abs: T,
    /// relative duality gap from previous iteration
    pub(crate) prev_gap_rel: T,
    /// solve time
    pub solve_time: f64,
    /// solver status
    pub status: SolverStatus,

    /// linear solver information
    pub linsolver: LinearSolverInfo,

    // target stream for printing
    pub(crate) stream: PrintTarget,

    /// Objective constant of presolve-fixed variables (original units).
    pub(crate) objective_offset: T,
    /// Original-coordinate primal infeasibility margin `-b^T z`.
    pub(crate) pinf_margin: T,
    /// Original-coordinate primal infeasibility margin scale `||z|| * ||b||`.
    pub(crate) pinf_margin_scale: T,
    /// Scale-invariant primal infeasibility certificate ratio `||A^T z|| / (-b^T z)`.
    pub(crate) pinf_cert_ratio: T,
    /// Original-coordinate dual infeasibility margin `-q^T x`.
    pub(crate) dinf_margin: T,
    /// Original-coordinate dual infeasibility margin scale `||x|| * ||q||`.
    pub(crate) dinf_margin_scale: T,
    /// Scale-invariant dual infeasibility certificate ratio `max(||Px||, ||Ax+s||) / (-q^T x)`.
    pub(crate) dinf_cert_ratio: T,
}

impl<T> DefaultInfo<T>
where
    T: FloatT,
{
    /// creates a new `DefaultInfo` object
    pub fn new() -> Self {
        Self::default()
    }

    fn update_impl(
        &mut self,
        data: &mut DefaultProblemData<T>,
        variables: &DefaultVariables<T>,
        residuals: &DefaultResiduals<T>,
        timers: &Timers,
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    ) {
        let normb = data.get_normb();
        let normq = data.get_normq();
        let eq = &data.equilibration;
        let owner = ResidualOwner {
            products: residuals.products,
            norms: [
                NormView::dense(&variables.x, &eq.d),
                NormView::row_boosted(&variables.z, &eq.e, eq),
                NormView::row_unboosted(&variables.s, &eq.einv, eq),
                NormView::dense(&residuals.rx_inf, &eq.dinv),
                if data.P.nnz() == 0 {
                    NormView::dense(&[], &[])
                } else {
                    NormView::dense(&residuals.Px, &eq.dinv)
                },
                NormView::row_unboosted(&residuals.rz_inf, &eq.einv, eq),
                NormView::row_unboosted(&residuals.rz, &eq.einv, eq),
                NormView::dense(&residuals.rx, &eq.dinv),
            ],
        };
        let summary = ResidualSummary::compute(owner, pool.as_deref());
        let data_norm = data.data_scaled_residuals
            || ((data.sampled_input || data.boost_input.is_some())
                && T::epsilon() < (1e-20).as_T());
        self.update_from_summary(
            &summary,
            variables.τ,
            variables.κ,
            T::recip(eq.c),
            normb,
            normq,
            data_norm,
        );

        // solve time so far (includes setup)
        self.solve_time = timers.total_time().as_secs_f64();
        if let Some(world) = crate::mpi::World::get() {
            // A local deadline must not let one rank leave while its peers
            // enter the next numerical collective. All ranks observe the
            // slowest elapsed clock before applying the same stopping rule.
            self.solve_time = world.allreduce_max_f64(self.solve_time);
        }
    }
    /// Consume global residual statistics without accessing full iterate arrays.
    pub(crate) fn update_from_summary(
        &mut self,
        summary: &ResidualSummary<T>,
        tau: T,
        kappa: T,
        cinv: T,
        normb: T,
        normq: T,
        data_norm: bool,
    ) {
        let τinv = T::recip(tau);
        // primal and dual costs. dot products are invariant w.r.t
        // equilibration, but we still need to back out the overall
        // objective scaling term c

        let xPx_τinvsq_over2 = summary.products.xpx * τinv * τinv / (2.).as_T();
        self.cost_primal = (summary.products.qx * τinv + xPx_τinvsq_over2) * cinv;
        self.cost_dual = (-summary.products.bz * τinv - xPx_τinvsq_over2) * cinv;
        self.cost_primal += self.objective_offset;
        self.cost_dual += self.objective_offset;

        let [mut normx, mut normz, mut norms, rx_inf_ns, px_ns, rz_inf_ns, rz_ns, rx_ns] =
            summary.norms();
        normz *= cinv;

        // variables norms, undoing the equilibration.  Do not unscale
        // by τ yet because the infeasibility residuals are ratios of
        // terms that have no affine parts anyway

        let rx_inf_orig = rx_inf_ns * cinv;
        let px_orig = px_ns * cinv;
        let rz_inf_orig = rz_inf_ns;
        let bz_orig = summary.products.bz * cinv;
        let qx_orig = summary.products.qx * cinv;

        // primal and dual infeasibility residuals (original coordinates).
        // Guard against NaN masking by `T::max(0, NaN) == 0` when P = 0 and rz_inf overflows.
        self.res_primal_inf = if rx_inf_orig.is_finite() {
            rx_inf_orig / T::max(T::one(), normz)
        } else {
            T::nan()
        };
        let dual_inf_num = if px_orig.is_finite() && rz_inf_orig.is_finite() {
            T::max(px_orig, rz_inf_orig)
        } else {
            T::nan()
        };
        self.res_dual_inf = if px_orig.is_finite() && rz_inf_orig.is_finite() {
            T::max(
                px_orig / T::max(T::one(), normx),
                rz_inf_orig / T::max(T::one(), normx + norms),
            )
        } else {
            T::nan()
        };

        // Scale-invariant infeasibility certificate ratios and margins in
        // original coordinates (invariant to positive rescaling of the ray
        // and to Ruiz/objective equilibration).
        self.pinf_margin = -bz_orig;
        self.pinf_margin_scale = normz * normb;
        self.pinf_cert_ratio = if !rx_inf_orig.is_finite() {
            T::nan()
        } else if self.pinf_margin > T::zero() {
            rx_inf_orig / self.pinf_margin
        } else {
            T::infinity()
        };
        self.dinf_margin = -qx_orig;
        self.dinf_margin_scale = normx * normq;
        self.dinf_cert_ratio = if !dual_inf_num.is_finite() {
            T::nan()
        } else if self.dinf_margin > T::zero() {
            dual_inf_num / self.dinf_margin
        } else {
            T::infinity()
        };

        // now back out the τ scaling so we can normalize the unscaled primal / dual errors
        normx *= τinv;
        normz *= τinv;
        norms *= τinv;

        self.residual_norms = (rz_ns, rx_ns);

        // primal and dual residuals.
        // For high-precision sampled PMPs (SDPB format), damped-Laguerre weights routinely
        // make `||x||, ||s|| ~ 10^20..10^40` while `||b||, ||q|| ~ O(1)`; normalizing only
        // by the problem data (`max(1, normb)`, `max(1, normq)`) matches SDPB's residual
        // semantics and prevents premature stopping on infeasible objective plateaus.
        // General problems keep Clarabel's upstream relative normalization.
        // A light-cone boost can likewise produce a dual of size 2^(2p)
        // at shift p. Its norm must not mask lost stationarity on recovery.
        if data_norm {
            self.res_primal = rz_ns * τinv / T::max(T::one(), normb);
            self.res_dual = rx_ns * τinv * cinv / T::max(T::one(), normq);
        } else {
            self.res_primal = rz_ns * τinv / T::max(T::one(), normb + normx + norms);
            self.res_dual = rx_ns * τinv * cinv / T::max(T::one(), normq + normx + normz);
        }

        self.update_gaps();
        self.ktratio = kappa * τinv;
    }

    pub(crate) fn update_gaps(&mut self) {
        self.gap_abs = T::abs(self.cost_primal - self.cost_dual);
        self.gap_rel = self.gap_abs
            / T::max(
                T::one(),
                T::min(T::abs(self.cost_primal), T::abs(self.cost_dual)),
            );
    }
}

impl<T> DefaultInfo<T>
where
    T: FloatT,
{
    pub(crate) fn set_linear_solver_info(&mut self, info: LinearSolverInfo) {
        self.linsolver = info;
    }

    pub(crate) fn reset(&mut self, timers: &mut Timers) {
        self.status = SolverStatus::Unsolved;
        self.iterations = 0;
        self.solve_time = 0f64;

        timers.start_solve();
    }

    pub(crate) fn post_process(&mut self, settings: &DefaultSettings<T>) {
        // if there was an error or we ran out of time
        // or iterations, check for partial convergence

        if self.status.is_errored()
            || matches!(self.status, SolverStatus::MaxIterations)
            || matches!(self.status, SolverStatus::MaxTime)
        {
            self.check_convergence_almost(settings);
        }
    }

    pub(crate) fn finalize(&mut self, timers: &mut Timers) {
        //final check of timers
        self.solve_time = timers.total_time().as_secs_f64();
        if let Some(world) = crate::mpi::World::get() {
            self.solve_time = world.allreduce_max_f64(self.solve_time);
        }
    }

    #[cfg(test)]
    pub(crate) fn update(
        &mut self,
        data: &mut DefaultProblemData<T>,
        variables: &DefaultVariables<T>,
        residuals: &DefaultResiduals<T>,
        timers: &Timers,
    ) {
        self.update_impl(data, variables, residuals, timers, None);
    }

    pub(crate) fn update_with_pool(
        &mut self,
        data: &mut DefaultProblemData<T>,
        variables: &DefaultVariables<T>,
        residuals: &DefaultResiduals<T>,
        timers: &Timers,
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    ) {
        self.update_impl(data, variables, residuals, timers, pool);
    }

    pub(crate) fn check_termination(&mut self, settings: &DefaultSettings<T>, iter: u32) -> bool {
        //  optimality or infeasibility
        // ---------------------
        self.check_convergence_full(settings);

        //  poor progress
        // ----------------------
        if self.status == SolverStatus::Unsolved
            && iter > 1u32
            && (self.res_dual > self.prev_res_dual || self.res_primal > self.prev_res_primal)
        {
            // Poor progress at high tolerance.
            if self.ktratio < T::epsilon() * (100.).as_T()
                && (self.prev_gap_abs < settings.tol_gap_abs
                    || self.prev_gap_rel < settings.tol_gap_rel)
            {
                self.status = SolverStatus::InsufficientProgress;
            }

            // Going backwards. Stop immediately if residuals diverge out of feasibility tolerance.
            #[allow(clippy::collapsible_if)] // nested if for readability
            if self.ktratio < T::one() {
                if (self.res_dual > settings.tol_feas * (100.).as_T()
                    && self.res_dual > self.prev_res_dual * (100.).as_T())
                    || (self.res_primal > settings.tol_feas * (100.).as_T()
                        && self.res_primal > self.prev_res_primal * (100.).as_T())
                {
                    self.status = SolverStatus::InsufficientProgress;
                }
            }
        }

        // time or iteration limits
        // ----------------------
        if self.status == SolverStatus::Unsolved {
            if settings.max_iter == self.iterations {
                self.status = SolverStatus::MaxIterations;
            } else if self.solve_time > settings.time_limit {
                self.status = SolverStatus::MaxTime;
            }
        }

        // return TRUE if we settled on a final status
        self.status != SolverStatus::Unsolved
    }

    pub(crate) fn restart(&mut self) {
        self.status = SolverStatus::Unsolved;
        // A restarted iterate is compared with its own history only.
        self.prev_res_primal = T::infinity();
        self.prev_res_dual = T::infinity();
        self.prev_gap_abs = T::infinity();
        self.prev_gap_rel = T::infinity();
    }

    #[cfg(test)]
    pub(crate) fn save_prev_iterate(
        &mut self,
        variables: &DefaultVariables<T>,
        prev_variables: &mut DefaultVariables<T>,
    ) {
        self.save_prev_scalars();
        prev_variables.copy_from(variables);
    }

    pub(crate) fn save_prev_scalars(&mut self) {
        self.prev_cost_primal = self.cost_primal;
        self.prev_cost_dual = self.cost_dual;
        self.prev_res_primal = self.res_primal;
        self.prev_res_dual = self.res_dual;
        self.prev_gap_abs = self.gap_abs;
        self.prev_gap_rel = self.gap_rel;
    }

    pub(crate) fn reset_to_prev_iterate(
        &mut self,
        variables: &mut DefaultVariables<T>,
        prev_variables: &DefaultVariables<T>,
    ) {
        self.cost_primal = self.prev_cost_primal;
        self.cost_dual = self.prev_cost_dual;
        self.res_primal = self.prev_res_primal;
        self.res_dual = self.prev_res_dual;
        self.gap_abs = self.prev_gap_abs;
        self.gap_rel = self.prev_gap_rel;

        variables.copy_from(prev_variables);
        self.ktratio = variables.κ * T::recip(variables.τ);
    }

    pub(crate) fn save_scalars(&mut self, μ: T, α: T, σ: T, iter: u32) {
        self.mu = μ;
        self.step_length = α;
        self.sigma = σ;
        self.iterations = iter;
    }
}

// Utility functions for convergence checkiing

impl<T> DefaultInfo<T>
where
    T: FloatT,
{
    fn check_convergence_full(&mut self, settings: &DefaultSettings<T>) {
        // "full" tolerances
        let tol_gap_abs = settings.tol_gap_abs;
        let tol_gap_rel = settings.tol_gap_rel;
        let tol_feas = settings.tol_feas;
        let tol_infeas_abs = settings.tol_infeas_abs;
        let tol_infeas_rel = settings.tol_infeas_rel;
        let tol_ktratio = settings.tol_ktratio;

        let solved_status = SolverStatus::Solved;
        let pinf_status = SolverStatus::PrimalInfeasible;
        let dinf_status = SolverStatus::DualInfeasible;

        self.check_convergence(
            tol_gap_abs,
            tol_gap_rel,
            tol_feas,
            tol_infeas_abs,
            tol_infeas_rel,
            tol_ktratio,
            solved_status,
            pinf_status,
            dinf_status,
        );
    }

    fn check_convergence_almost(&mut self, settings: &DefaultSettings<T>) {
        // "almost" tolerances
        let tol_gap_abs = settings.reduced_tol_gap_abs;
        let tol_gap_rel = settings.reduced_tol_gap_rel;
        let tol_feas = settings.reduced_tol_feas;
        let tol_infeas_abs = settings.reduced_tol_infeas_abs;
        let tol_infeas_rel = settings.reduced_tol_infeas_rel;
        let tol_ktratio = settings.reduced_tol_ktratio;

        let solved_status = SolverStatus::AlmostSolved;
        let pinf_status = SolverStatus::AlmostPrimalInfeasible;
        let dinf_status = SolverStatus::AlmostDualInfeasible;

        self.check_convergence(
            tol_gap_abs,
            tol_gap_rel,
            tol_feas,
            tol_infeas_abs,
            tol_infeas_rel,
            tol_ktratio,
            solved_status,
            pinf_status,
            dinf_status,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn check_convergence(
        &mut self,
        tol_gap_abs: T,
        tol_gap_rel: T,
        tol_feas: T,
        tol_infeas_abs: T,
        tol_infeas_rel: T,
        tol_ktratio: T,
        solved_status: SolverStatus,
        pinf_status: SolverStatus,
        dinf_status: SolverStatus,
    ) {
        if self.ktratio <= T::one() && self.is_solved(tol_gap_abs, tol_gap_rel, tol_feas) {
            self.status = solved_status;
        // hardcoded factor 1000 here should be fixed
        } else if self.ktratio.is_finite() && self.ktratio > tol_ktratio.recip() * (1000.0).as_T() {
            if self.is_primal_infeasible(tol_infeas_abs, tol_infeas_rel) {
                self.status = pinf_status;
            } else if self.is_dual_infeasible(tol_infeas_abs, tol_infeas_rel) {
                self.status = dinf_status;
            }
        }
    }

    pub(crate) fn is_solved(&self, tol_gap_abs: T, tol_gap_rel: T, tol_feas: T) -> bool {
        ((self.gap_abs < tol_gap_abs) || (self.gap_rel < tol_gap_rel))
            && (self.res_primal < tol_feas)
            && (self.res_dual < tol_feas)
    }

    fn is_primal_infeasible(&self, tol_infeas_abs: T, tol_infeas_rel: T) -> bool {
        self.pinf_margin.is_finite()
            && self.pinf_margin > T::zero()
            && self.pinf_margin_scale.is_finite()
            && self.pinf_margin > tol_infeas_abs * self.pinf_margin_scale
            && self.pinf_cert_ratio.is_finite()
            && self.pinf_cert_ratio < tol_infeas_rel
    }

    pub(in crate::solver) fn is_dual_infeasible(&self, tol_infeas_abs: T, tol_infeas_rel: T) -> bool {
        self.dinf_margin.is_finite()
            && self.dinf_margin > T::zero()
            && self.dinf_margin_scale.is_finite()
            && self.dinf_margin > tol_infeas_abs * self.dinf_margin_scale
            && self.dinf_cert_ratio.is_finite()
            && self.dinf_cert_ratio < tol_infeas_rel
    }

    /// Opt-in approximate infeasibility-ray early exit for `P = 0` conic
    /// feasibility problems when `settings.feasibility_jump` is enabled.
    ///
    /// By weak conic duality with `P = 0` and an interior iterate `s ∈ K`, `z ∈ K*`:
    /// - Any dual-feasible `z_0 ∈ K*` (`A^T z_0 + q = 0`) must satisfy
    ///   `||z_0|| >= (-q^T x) / ||A x + s|| = 1 / dinf_cert_ratio`;
    /// - Any primal-feasible `(x_0, s_0)` (`A x_0 + s_0 = b`, `s_0 ∈ K`) must satisfy
    ///   `||x_0|| >= (-b^T z) / ||A^T z|| = 1 / pinf_cert_ratio`.
    /// Requiring strictly diverging `κ/τ > max(1e4, prev_ktratio)` (eliminating
    /// shrinking-`κ` extreme-`initial_tau` / bad-restart trajectories) together
    /// with the scale-invariant `is_*_infeasible(tol_infeas_abs, ray_tol)` check
    /// identifies a candidate ray certifying no feasible point of norm `<= 1 / ray_tol`
    /// exists; callers MUST pass the candidate through [`Self::verify_feasibility_jump_exact`]
    /// to eliminate short-row/short-column sequential cancellation before terminating.
    pub(in crate::solver) fn check_feasibility_jump(
        &self,
        settings: &DefaultSettings<T>,
        prev_ktratio: T,
    ) -> Option<SolverStatus> {
        if !self.ktratio.is_finite()
            || !prev_ktratio.is_finite()
            || self.ktratio <= (1e4).as_T()
            || self.ktratio <= prev_ktratio
        {
            return None;
        }
        let ray_tol = settings
            .tol_feas
            .min(settings.tol_infeas_rel)
            .min((1e-8).as_T());
        let margin_tol = settings.tol_infeas_abs;
        if self.is_primal_infeasible(margin_tol, ray_tol) {
            return Some(SolverStatus::PrimalInfeasible);
        }
        if self.is_dual_infeasible(margin_tol, ray_tol) {
            return Some(SolverStatus::DualInfeasible);
        }
        None
    }

    /// Independent exact-accumulated verification of a candidate infeasibility ray
    /// (`PrimalInfeasible` or `DualInfeasible`) before accepting `feasibility_jump`.
    /// Eliminates false certificates caused by sequential floating-point cancellation
    /// on short sparse rows or columns (both `f64` via `Bits256` and MPFR via `dot_slices`).
    pub(in crate::solver) fn verify_feasibility_jump_exact(
        &self,
        data: &DefaultProblemData<T>,
        variables: &DefaultVariables<T>,
        residuals: &DefaultResiduals<T>,
        settings: &DefaultSettings<T>,
        candidate: SolverStatus,
    ) -> bool {
        if data.P.nnz() > 0 || data.equilibration.has_row_automorphisms() {
            return false;
        }
        let ray_tol = settings
            .tol_feas
            .min(settings.tol_infeas_rel)
            .min((1e-8).as_T());
        let margin_tol = settings.tol_infeas_abs;
        let eq = &data.equilibration;
        let cinv = T::recip(eq.c);
        if !cinv.is_finite() {
            return false;
        }

        let exact_dot = |a: &[T], b: &[T]| -> T {
            if T::IS_MPFR {
                T::dot_slices(a, b)
            } else {
                use num_traits::{FromPrimitive, ToPrimitive, Zero};
                use sdpx_arithmetic::{Bits256, Scalar};
                let mut wa = Vec::with_capacity(a.len());
                let mut wb = Vec::with_capacity(b.len());
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let Some(fx) = x.to_f64().and_then(Bits256::from_f64) else {
                        return T::nan();
                    };
                    let Some(fy) = y.to_f64().and_then(Bits256::from_f64) else {
                        return T::nan();
                    };
                    wa.push(fx);
                    wb.push(fy);
                }
                let s = Bits256::dot_slices(&wa, &wb);
                if !s.is_finite() {
                    return T::nan();
                }
                let narrowed = s
                    .to_f64()
                    .and_then(T::from_f64)
                    .unwrap_or_else(T::nan);
                // Reject representational underflow where exact nonzero sum narrows to 0.
                if !narrowed.is_finite() || (s != Bits256::zero() && narrowed == T::zero()) {
                    return T::nan();
                }
                narrowed
            }
        };
        let eps_bound_linear = T::epsilon().scale_pow2(3); // 8 * eps conservative Ruiz + dot error bound
        let safe_unscale = |raw: T, scale: T| -> Option<T> {
            let scaled = raw * scale;
            if !scaled.is_finite() || (raw != T::zero() && scaled == T::zero()) {
                None
            } else {
                Some(scaled)
            }
        };

        match candidate {
            SolverStatus::PrimalInfeasible => {
                if !variables.z.iter().all(|v| v.is_finite()) {
                    return false;
                }
                let margin = -exact_dot(&data.b, &variables.z) * cinv;
                if !margin.is_finite()
                    || margin <= T::zero()
                    || !self.pinf_margin_scale.is_finite()
                    || margin <= margin_tol * self.pinf_margin_scale
                {
                    return false;
                }
                // If sampled blocks are present, defer primal-infeasibility early exit to
                // the full convergence path (CFT bootstrap feasibility uses DualInfeasible).
                if data.sampled.is_some() {
                    return false;
                }
                let mut a_buf = Vec::new();
                let mut z_buf = Vec::new();
                let mut unscaled = Vec::with_capacity(data.n);
                for j in 0..data.n {
                    let range = data.A.colptr[j]..data.A.colptr[j + 1];
                    a_buf.clear();
                    z_buf.clear();
                    a_buf.reserve(range.len());
                    z_buf.reserve(range.len());
                    let mut abs_sum = T::zero();
                    for idx in range {
                        let av = data.A.nzval[idx];
                        let zv = variables.z[data.A.rowval[idx]];
                        a_buf.push(av);
                        z_buf.push(zv);
                        abs_sum += (av * zv).abs();
                    }
                    let scale = eq.dinv[j] * cinv;
                    let raw = exact_dot(&a_buf, &z_buf).abs() + eps_bound_linear * abs_sum;
                    let Some(col_val) = safe_unscale(raw, scale) else {
                        return false;
                    };
                    unscaled.push(col_val);
                }
                let rx_norm = unscaled.norm();
                rx_norm.is_finite() && rx_norm / margin < ray_tol
            }
            SolverStatus::DualInfeasible => {
                if !variables.x.iter().all(|v| v.is_finite())
                    || !variables.s.iter().all(|v| v.is_finite())
                {
                    return false;
                }
                let margin = -exact_dot(&data.q, &variables.x) * cinv;
                if !margin.is_finite()
                    || margin <= T::zero()
                    || !self.dinf_margin_scale.is_finite()
                    || margin <= margin_tol * self.dinf_margin_scale
                {
                    return false;
                }
                // Build compact CSR index over linear rows (using `operator.linear()`
                // for sampled problems where `data.A` may be compacted after KKT setup)
                // so every row of `A x + s` is verified with exact accumulation + error bound.
                let lin = data.sampled.as_ref().map_or(&data.A, |op| op.linear());
                let m = data.m;
                let mut row_counts = vec![0usize; m];
                for &r in &lin.rowval {
                    row_counts[r] += 1;
                }
                let mut row_ptr = vec![0usize; m + 1];
                for i in 0..m {
                    row_ptr[i + 1] = row_ptr[i] + row_counts[i];
                }
                let nnz = row_ptr[m];
                let mut write_pos = row_ptr[..m].to_vec();
                let mut csr_col = vec![0usize; nnz];
                let mut csr_nz = vec![0usize; nnz];
                for j in 0..data.n {
                    for idx in lin.colptr[j]..lin.colptr[j + 1] {
                        let r = lin.rowval[idx];
                        let p = write_pos[r];
                        csr_col[p] = j;
                        csr_nz[p] = idx;
                        write_pos[r] = p + 1;
                    }
                }
                // For sampled problems, PSD rows have `row_counts[r] == 0` in `lin` and
                // we add a length-dependent `2 * (basis_cols + 16) * eps * (block_forward_abs + |s|)`
                // bound so arbitrary-length BLAS/MPFR forward accumulation errors are covered.
                let mut sampled_abs: Vec<Option<(T, T)>> = vec![None; m];
                if let Some(op) = &data.sampled {
                    for (bi, b) in op.blocks().iter().enumerate() {
                        let abs_fwd = op.block_forward_abs(bi, &variables.x);
                        let side = b.dim * b.basis_rows;
                        let len = side * (side + 1) / 2;
                        if abs_fwd.len() != len {
                            return false;
                        }
                        let blk_eps = T::epsilon()
                            * T::from_usize(2 * b.basis_cols.saturating_add(16))
                                .unwrap_or_else(|| (1e6).as_T());
                        for (k, &av) in abs_fwd.iter().enumerate() {
                            sampled_abs[b.row_start + k] = Some((av, blk_eps));
                        }
                    }
                }
                let mut a_buf = Vec::new();
                let mut x_buf = Vec::new();
                let one = T::one();
                let mut unscaled = Vec::with_capacity(m);
                for i in 0..m {
                    let raw = if let Some((abs_bx, blk_eps)) = sampled_abs[i] {
                        if row_ptr[i] != row_ptr[i + 1] {
                            // Overlapping linear + sampled row: decline early jump.
                            return false;
                        }
                        let abs_sum = abs_bx + variables.s[i].abs();
                        residuals.rz_inf[i].abs() + blk_eps * abs_sum
                    } else {
                        let start = row_ptr[i];
                        let end = row_ptr[i + 1];
                        a_buf.clear();
                        x_buf.clear();
                        a_buf.reserve(end - start + 1);
                        x_buf.reserve(end - start + 1);
                        let mut abs_sum = variables.s[i].abs();
                        for p in start..end {
                            let av = lin.nzval[csr_nz[p]];
                            let xv = variables.x[csr_col[p]];
                            a_buf.push(av);
                            x_buf.push(xv);
                            abs_sum += (av * xv).abs();
                        }
                        a_buf.push(variables.s[i]);
                        x_buf.push(one);
                        exact_dot(&a_buf, &x_buf).abs() + eps_bound_linear * abs_sum
                    };
                    let Some(row_val) = safe_unscale(raw, eq.einv[i]) else {
                        return false;
                    };
                    unscaled.push(row_val);
                }
                let rz_norm = unscaled.norm();
                rz_norm.is_finite() && rz_norm / margin < ray_tol
            }
            _ => false,
        }
    }
}

