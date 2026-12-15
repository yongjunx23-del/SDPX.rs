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
        let summary = if !eq.has_row_automorphisms() {
            let owner = ResidualOwner {
                products: residuals.products,
                norms: [
                    NormView::dense(&variables.x, &eq.d),
                    NormView::dense(&variables.z, &eq.e),
                    NormView::dense(&variables.s, &eq.einv),
                    NormView::dense(&residuals.rx_inf, &eq.dinv),
                    if data.P.nnz() == 0 {
                        NormView::dense(&[], &[])
                    } else {
                        NormView::dense(&residuals.Px, &eq.dinv)
                    },
                    NormView::dense(&residuals.rz_inf, &eq.einv),
                    NormView::dense(&residuals.rz, &eq.einv),
                    NormView::dense(&residuals.rx, &eq.dinv),
                ],
            };
            ResidualSummary::compute(owner, pool.as_deref())
        } else {
            let m = variables.s.len();
            let ones = vec![T::one(); m];
            let mut z_unb: Vec<T> = variables
                .z
                .iter()
                .zip(&eq.e)
                .map(|(&v, &s)| v * s)
                .collect();
            let mut s_unb: Vec<T> = variables
                .s
                .iter()
                .zip(&eq.einv)
                .map(|(&v, &s)| v * s)
                .collect();
            let mut rz_inf_unb: Vec<T> = residuals
                .rz_inf
                .iter()
                .zip(&eq.einv)
                .map(|(&v, &s)| v * s)
                .collect();
            let mut rz_unb: Vec<T> = residuals
                .rz
                .iter()
                .zip(&eq.einv)
                .map(|(&v, &s)| v * s)
                .collect();
            eq.apply_row_boost(&mut z_unb);
            eq.apply_row_unboost(&mut s_unb);
            eq.apply_row_unboost(&mut rz_inf_unb);
            eq.apply_row_unboost(&mut rz_unb);
            let owner = ResidualOwner {
                products: residuals.products,
                norms: [
                    NormView::dense(&variables.x, &eq.d),
                    NormView::dense(&z_unb, &ones),
                    NormView::dense(&s_unb, &ones),
                    NormView::dense(&residuals.rx_inf, &eq.dinv),
                    if data.P.nnz() == 0 {
                        NormView::dense(&[], &[])
                    } else {
                        NormView::dense(&residuals.Px, &eq.dinv)
                    },
                    NormView::dense(&rz_inf_unb, &ones),
                    NormView::dense(&rz_unb, &ones),
                    NormView::dense(&residuals.rx, &eq.dinv),
                ],
            };
            ResidualSummary::compute(owner, pool.as_deref())
        };
        let sampled_data_norm = data.sampled_input && T::epsilon() < (1e-20).as_T();
        self.update_from_summary(
            &summary,
            variables.τ,
            variables.κ,
            T::recip(eq.c),
            normb,
            normq,
            sampled_data_norm,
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
        sampled_data_norm: bool,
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
        self.res_primal_inf = rx_inf_orig / T::max(T::one(), normz);
        self.res_dual_inf = T::max(
            px_orig / T::max(T::one(), normx),
            rz_inf_orig / T::max(T::one(), normx + norms),
        );

        // Scale-invariant infeasibility certificate ratios and margins in
        // original coordinates (invariant to positive rescaling of the ray
        // and to Ruiz/objective equilibration).
        self.pinf_margin = -bz_orig;
        self.pinf_margin_scale = normz * normb;
        self.pinf_cert_ratio = if self.pinf_margin > T::zero() {
            rx_inf_orig / self.pinf_margin
        } else {
            T::infinity()
        };
        self.dinf_margin = -qx_orig;
        self.dinf_margin_scale = normx * normq;
        self.dinf_cert_ratio = if self.dinf_margin > T::zero() {
            T::max(px_orig, rz_inf_orig) / self.dinf_margin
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
        if sampled_data_norm {
            self.res_primal = rz_ns * τinv / T::max(T::one(), normb);
            self.res_dual = rx_ns * τinv * cinv / T::max(T::one(), normq);
        } else {
            self.res_primal = rz_ns * τinv / T::max(T::one(), normb + normx + norms);
            self.res_dual = rx_ns * τinv * cinv / T::max(T::one(), normq + normx + normz);
        }

        // absolute and relative gaps
        self.gap_abs = T::abs(self.cost_primal - self.cost_dual);
        self.gap_rel = self.gap_abs
            / T::max(
                T::one(),
                T::min(T::abs(self.cost_primal), T::abs(self.cost_dual)),
            );

        // κ/τ ratio (scaled)
        self.ktratio = kappa * τinv;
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

    pub(crate) fn post_process(
        &mut self,
        residuals: &DefaultResiduals<T>,
        settings: &DefaultSettings<T>,
    ) {
        // if there was an error or we ran out of time
        // or iterations, check for partial convergence

        if self.status.is_errored()
            || matches!(self.status, SolverStatus::MaxIterations)
            || matches!(self.status, SolverStatus::MaxTime)
        {
            self.check_convergence_almost(residuals, settings);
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

    pub(crate) fn check_termination(
        &mut self,
        residuals: &DefaultResiduals<T>,
        settings: &DefaultSettings<T>,
        iter: u32,
    ) -> bool {
        //  optimality or infeasibility
        // ---------------------
        self.check_convergence_full(residuals, settings);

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
    fn check_convergence_full(
        &mut self,
        residuals: &DefaultResiduals<T>,
        settings: &DefaultSettings<T>,
    ) {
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
            residuals,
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

    fn check_convergence_almost(
        &mut self,
        residuals: &DefaultResiduals<T>,
        settings: &DefaultSettings<T>,
    ) {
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
            residuals,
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
        residuals: &DefaultResiduals<T>,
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
            if self.is_primal_infeasible(residuals, tol_infeas_abs, tol_infeas_rel) {
                self.status = pinf_status;
            } else if self.is_dual_infeasible(residuals, tol_infeas_abs, tol_infeas_rel) {
                self.status = dinf_status;
            }
        }
    }

    fn is_solved(&self, tol_gap_abs: T, tol_gap_rel: T, tol_feas: T) -> bool {
        ((self.gap_abs < tol_gap_abs) || (self.gap_rel < tol_gap_rel))
            && (self.res_primal < tol_feas)
            && (self.res_dual < tol_feas)
    }

    fn is_primal_infeasible(
        &self,
        _residuals: &DefaultResiduals<T>,
        tol_infeas_abs: T,
        tol_infeas_rel: T,
    ) -> bool {
        self.pinf_margin.is_finite()
            && self.pinf_margin > T::zero()
            && self.pinf_margin_scale.is_finite()
            && self.pinf_margin > tol_infeas_abs * self.pinf_margin_scale
            && self.pinf_cert_ratio.is_finite()
            && self.pinf_cert_ratio < tol_infeas_rel
    }

    fn is_dual_infeasible(
        &self,
        _residuals: &DefaultResiduals<T>,
        tol_infeas_abs: T,
        tol_infeas_rel: T,
    ) -> bool {
        self.dinf_margin.is_finite()
            && self.dinf_margin > T::zero()
            && self.dinf_margin_scale.is_finite()
            && self.dinf_margin > tol_infeas_abs * self.dinf_margin_scale
            && self.dinf_cert_ratio.is_finite()
            && self.dinf_cert_ratio < tol_infeas_rel
    }
}

#[cfg(test)]
#[path = "tests/info_accuracy.rs"]
mod accuracy_tests;
