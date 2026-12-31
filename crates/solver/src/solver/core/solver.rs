use super::callbacks::{SolverCallbacks, TerminationCallback};
use super::checkpoint::Identity;
use super::homogenize::{FixedTauSwitch, TauChase, CHASE_START_SCALE};
use super::SettingsError;
use crate::algebra::*;
use crate::solver::cones::{CompositeCone, Cone};
use crate::solver::default::{
    DefaultInfo, DefaultKKTSystem, DefaultProblemData, DefaultResiduals, DefaultSettings,
    DefaultSolution, DefaultVariables, RestartKind,
};
use crate::solver::kkt::HasLinearSolverInfo;
use crate::timers::*;
use std::io::Write;

// ---------------------------------
// Solver status type
// ---------------------------------

/// Status of solver at termination
#[repr(C)]
#[derive(PartialEq, Eq, Clone, Debug, Copy, Default)]
pub enum SolverStatus {
    /// Problem is not solved (solver hasn't run).
    #[default]
    Unsolved = 0,
    /// Solver terminated with a solution.
    Solved,
    /// Problem is primal infeasible.  Solution returned is a certificate of primal infeasibility.
    PrimalInfeasible,
    /// Problem is dual infeasible.  Solution returned is a certificate of dual infeasibility.
    DualInfeasible,
    /// Solver terminated with a solution (reduced accuracy)
    AlmostSolved,
    /// Problem is primal infeasible.  Solution returned is a certificate of primal infeasibility (reduced accuracy).
    AlmostPrimalInfeasible,
    /// Problem is dual infeasible.  Solution returned is a certificate of dual infeasibility (reduced accuracy).
    AlmostDualInfeasible,
    /// Iteration limit reached before solution or infeasibility certificate found.
    MaxIterations,
    /// Time limit reached before solution or infeasibility certificate found.
    MaxTime,
    /// Solver terminated with a numerical error
    NumericalError,
    /// Solver terminated due to lack of progress.
    InsufficientProgress,
    /// Solver terminated by user callback
    CallbackTerminated,
    /// `find_dual_feasible`: the dual iterate passed the jump test. The
    /// solution's y certifies dual feasibility; the gap is not closed.
    DualFeasible,
    /// Working precision was exhausted (e.g. full-precision KKT factorization
    /// failed or end-of-solve residual cleanup could not meet tolerance).
    /// Callers can escalate precision and restart from the saved checkpoint.
    HigherPrecisionNeeded,
}

impl SolverStatus {
    pub(crate) fn is_infeasible(&self) -> bool {
        matches!(
            *self,
            |SolverStatus::PrimalInfeasible| SolverStatus::DualInfeasible
                | SolverStatus::AlmostPrimalInfeasible
                | SolverStatus::AlmostDualInfeasible
        )
    }

    pub(crate) fn is_errored(&self) -> bool {
        // status is any of the error codes
        matches!(
            *self,
            SolverStatus::NumericalError
                | SolverStatus::InsufficientProgress
                | SolverStatus::HigherPrecisionNeeded
        )
    }
}

#[repr(u32)]
#[derive(PartialEq, Eq, Clone, Debug, Copy)]
pub enum StepDirection {
    Affine,
    Combined,
}

impl std::fmt::Display for SolverStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

// ---------------------------------
// top level solver container type
// ---------------------------------

/// Top-level conic optimization solver.
pub struct Solver<T: FloatT> {
    pub data: DefaultProblemData<T>,
    pub variables: DefaultVariables<T>,
    pub residuals: DefaultResiduals<T>,
    pub kktsystem: DefaultKKTSystem<T>,
    pub cones: CompositeCone<T>,
    pub step_lhs: DefaultVariables<T>,
    pub step_rhs: DefaultVariables<T>,
    pub prev_vars: DefaultVariables<T>,
    pub info: DefaultInfo<T>,
    pub solution: DefaultSolution<T>,
    pub(crate) settings: DefaultSettings<T>, // not public to avoid unchecked modifications
    /// Original sampled complementarity limits when the caller applies a
    /// tighter guard to the objective gap. Cleared on a settings update.
    pub(crate) sampled_gap_limits: Option<(T, T)>,
    pub timers: Option<Timers>,
    pub(crate) callbacks: SolverCallbacks<DefaultInfo<T>>,
    /// Starting τ of the current attempt (`initial_tau` until a restart).
    pub(crate) start_tau: Option<T>,
    /// Original-coordinate `(‖s‖∞, ‖z‖∞)` of an attempt stopped for a τ
    /// chase, for the restart's choice of the side to rescale.
    pub(crate) chase_sides: Option<(T, T)>,
    /// The scaling of the current iterate, formed during its residual update
    /// (`evaluate`), with its success flag, for the next `scale`.
    pub(crate) prescaled: Option<bool>,
    /// Optional in-memory warm-start checkpoint (zero-disk warm start for FFI/Rust).
    pub(crate) restart_checkpoint: Option<Box<WarmStart<T>>>,
    /// Validated file checkpoint cached by `check_restart(&self)` so a
    /// subsequent `solve()` reuses the exact agreed payload without re-reading
    /// the pathname from disk.
    pub(crate) validated_file_restart:
        std::sync::Mutex<Option<(std::path::PathBuf, Box<crate::solver::core::Checkpoint<T>>)>>,
    /// `(iter, identity)` of the pre-unscale internal iterate preserved in
    /// `self.step_lhs` at the end of the last `solve()`.
    pub(crate) last_iterate_meta: Option<(u32, Identity)>,
    /// Well-centered mid-solve checkpoint captured before the solver dives deep
    /// onto the cone boundary, used automatically for nearby-parameter hot
    /// starts (`q` / `b` updates) to avoid boundary sticking while keeping
    /// exact continuation on the final iterate.
    pub(crate) centered_warm_snapshot: Option<Box<crate::solver::core::Checkpoint<T>>>,
    /// Optional target relative gap floor for capturing `centered_warm_snapshot`
    /// (`--warm-checkpoint` / `--warm-gap`). When `None`, adapts automatically
    /// to the problem type and requested `tol_gap_rel`.
    pub(crate) warm_checkpoint_gap: Option<T>,
    /// Iteration number of the most recently written checkpoint file during the
    /// current `solve()`, used to avoid duplicate writes at `finish()`.
    pub(crate) last_checkpoint_iter: Option<u32>,
    /// Whether `self.cones` scaling currently matches the saved `self.step_lhs`
    /// iterate (tracked independently of `self.prescaled`).
    pub(crate) step_lhs_cones_scaled: bool,
    /// Whether `self.kktsystem` currently holds a valid factorization for the
    /// saved `self.step_lhs` iterate (tracked independently of `self.prescaled`).
    pub(crate) step_lhs_kkt_valid: bool,
}

fn _print_banner(out: &mut dyn Write, is_verbose: bool) -> std::io::Result<()> {
    if !is_verbose {
        return std::io::Result::Ok(());
    }
    let rule = "-".repeat(61);
    writeln!(out, "{rule}")?;
    writeln!(
        out,
        "SDPX v{} - homogeneous interior-point conic solver{}",
        crate::VERSION,
        if cfg!(debug_assertions) {
            " (debug build)"
        } else {
            ""
        }
    )?;
    writeln!(
        out,
        "Float64 and MPFR arithmetic; IPM core derived from Clarabel.rs"
    )?;
    writeln!(out, "(Apache-2.0, see provenance/upstream.json)")?;
    writeln!(out, "{rule}")?;
    std::io::Result::Ok(())
}

impl<T: FloatT> Solver<T> {
    pub fn set_termination_callback(
        &mut self,
        callback: impl TerminationCallback<DefaultInfo<T>> + 'static,
    ) {
        self.callbacks.termination_callback = Some(Box::new(callback));
    }

    pub fn unset_termination_callback(&mut self) {
        self.callbacks.termination_callback = None;
    }

    /// Write the accepted iterate to `path` every `every` iterations.
    /// Call [`Self::check_restart`] before restarting from such a file.
    pub fn set_checkpoint(&mut self, path: impl Into<std::path::PathBuf>, every: u32) {
        self.callbacks.checkpoint.path = Some(path.into());
        self.callbacks.checkpoint.every = every.max(1);
    }

    /// Disable periodic/completion checkpoint writing.
    pub fn clear_checkpoint(&mut self) {
        self.callbacks.checkpoint.path = None;
    }

    /// Start the next `solve` from a checkpoint file instead of the default start.
    pub fn set_restart(&mut self, path: impl Into<std::path::PathBuf>) {
        self.callbacks.checkpoint.restart = Some(path.into());
        self.restart_checkpoint = None;
        *self.validated_file_restart.get_mut().unwrap() = None;
    }

    /// Start the next `solve` from an in-memory [`Checkpoint`] (exact
    /// continuation, nearby hot start, or append-cone warm start).
    pub fn set_restart_checkpoint(&mut self, checkpoint: crate::solver::core::Checkpoint<T>) {
        self.set_warm_start(WarmStart {
            checkpoint,
            centered_disc: false,
            preserve_barrier: false,
        });
    }

    /// Start the next `solve` from an in-memory [`Checkpoint`] while preserving
    /// its barrier scale μ (skipping the adaptive interior pullback). Intended
    /// for Skydive / interior-point continuation steps where `(x, s, z)` has
    /// already been kept strictly interior by a cone-safe predictor step.
    pub fn set_skydive_checkpoint(&mut self, checkpoint: crate::solver::core::Checkpoint<T>) {
        self.set_warm_start(WarmStart {
            checkpoint,
            centered_disc: false,
            preserve_barrier: true,
        });
    }

    fn set_warm_start(&mut self, start: WarmStart<T>) {
        self.restart_checkpoint = Some(Box::new(start));
        self.callbacks.checkpoint.restart = None;
        *self.validated_file_restart.get_mut().unwrap() = None;
    }

    /// Configure an infeasible-start HSD iterate from original primal
    /// coordinates of an LP or SOCP. The affine slacks are shifted into the
    /// interior, their duals are Jordan inverses, and τ = κ = 1. Presolved
    /// fixed columns take the values implied by the problem. This replaces
    /// a configured restart only on success. Clear with [`Self::clear_restart`].
    pub fn set_initial_primal(&mut self, x: &[T]) -> std::io::Result<()> {
        self.set_initial_guess(DefaultVariables::from_primal(&self.data, x)?)
    }

    /// Warm-start a model with equality and nonnegative rows in original
    /// coordinates. `mu` sets the starting complementarity per inequality.
    /// Active duals and inactive affine slacks are moved to the central path.
    /// Requires that presolve has not changed the row or column space.
    pub fn set_initial_lp_point(&mut self, x: &[T], z: &[T], mu: T) -> std::io::Result<()> {
        self.set_initial_guess(DefaultVariables::from_guess(&self.data, x, Some((z, mu)))?)
    }

    fn set_initial_guess(&mut self, v: DefaultVariables<T>) -> std::io::Result<()> {
        let id = self
            .data
            .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref());
        let point = v.snapshot_checkpoint(&self.data, 0, id)?;
        self.set_restart_checkpoint(point);
        Ok(())
    }

    /// Clear any configured file or in-memory restart so the next `solve` uses
    /// the default starting point.
    pub fn clear_restart(&mut self) {
        self.callbacks.checkpoint.restart = None;
        self.restart_checkpoint = None;
        *self.validated_file_restart.get_mut().unwrap() = None;
    }

    /// Snapshot the last solved internal iterate as an in-memory [`Checkpoint`]
    /// for zero-disk warm starting of another (or updated) solver instance.
    pub fn snapshot_checkpoint(&self) -> std::io::Result<crate::solver::core::Checkpoint<T>> {
        let Some((iter, id)) = self.last_iterate_meta else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "solver has no valid solved internal iterate to snapshot",
            ));
        };
        self.step_lhs.snapshot_checkpoint(&self.data, iter, id)
    }

    /// Capture the interior iterate for a related problem without retaining
    /// the source solver or its factorization. A final snapshot is used when
    /// the solve finished before an interior checkpoint was captured.
    pub fn warm_checkpoint(&self) -> std::io::Result<crate::solver::core::Checkpoint<T>> {
        match &self.centered_warm_snapshot {
            Some(ck) => Ok((**ck).clone()),
            None => self.snapshot_checkpoint(),
        }
    }

    /// Configure the target relative duality gap floor for capturing the
    /// centered warm-start snapshot (`warm_checkpoint` / `write_warm_checkpoint`).
    /// Must satisfy `0 < gap < 1` so the capture window is non-empty.
    /// Pass `None` to restore automatic adaptation.
    pub fn set_warm_checkpoint_gap(&mut self, gap: Option<T>) -> std::io::Result<()> {
        if let Some(g) = gap {
            if !(g.is_finite() && g > T::zero() && g < T::one()) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "warm checkpoint gap must be finite and strictly in (0, 1)",
                ));
            }
        }
        self.warm_checkpoint_gap = gap;
        Ok(())
    }

    /// Whether the most recent solve captured a genuinely centered mid-solve
    /// warm-start snapshot (as opposed to falling back to the final iterate).
    pub fn has_centered_warm_snapshot(&self) -> bool {
        self.centered_warm_snapshot.is_some()
    }

    /// Write the centered mid-solve warm-start snapshot (if captured before
    /// deep boundary convergence) to a checkpoint file (`SDPXCKP1`)
    /// for nearby parameter scans (`--warm-checkpoint` / Navigator workflows).
    /// Falls back to the final accepted iterate if no mid-solve snapshot was captured.
    pub fn write_warm_checkpoint(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(ck) = &self.centered_warm_snapshot {
            return ck.write_file(path);
        }
        let Some((iter, id)) = self.last_iterate_meta else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "solver has no valid solved internal iterate to snapshot",
            ));
        };
        self.step_lhs.validate_checkpoint_state(&self.data)?;
        self.step_lhs
            .write_checkpoint_with_id(&self.data, path, iter, id)
    }

    fn select_warm_checkpoint(
        &self,
        target_values: u64,
        same_structure: bool,
    ) -> std::io::Result<WarmStart<T>> {
        let same_values = self
            .last_iterate_meta
            .is_some_and(|(_, id)| id.values == target_values);
        let deep_boundary = self.info.gap_rel.is_finite() && self.info.gap_rel < (1e-10).as_T();
        if same_structure && !same_values && deep_boundary && self.centered_warm_snapshot.is_some()
        {
            return Ok(WarmStart {
                checkpoint: self.warm_checkpoint()?,
                centered_disc: self.data.has_wide_disc_boost(),
                preserve_barrier: false,
            });
        }
        Ok(WarmStart {
            checkpoint: self.snapshot_checkpoint()?,
            centered_disc: false,
            preserve_barrier: false,
        })
    }

    /// Configure this solver to warm-start from `src`'s last solved iterate
    /// (supports identical structure, nearby `q`/`b`, and appended cones),
    /// validating compatibility before mutating `self`.
    ///
    /// For exact same-problem continuation (`values_hash` matches), uses the
    /// final solved iterate; for nearby-parameter scans (`q`/`b` changed),
    /// prefers the centered mid-solve snapshot if available
    /// so boundary overshoots do not stall the next parameter step.
    pub fn warm_start_from(&mut self, src: &Self) -> std::io::Result<()> {
        let same_structure = self.data.n == src.data.n && self.data.m == src.data.m;
        let target_id = self
            .data
            .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref());
        let ckpt = src.select_warm_checkpoint(target_id.values, same_structure)?;
        DefaultVariables::validate_checkpoint_with_id(&self.data, &ckpt.checkpoint, target_id)?;
        self.set_warm_start(ckpt);
        Ok(())
    }

    /// Configure this solver to warm-start in place from its own previous solve
    /// (typically after `update_q` / `update_b` on a persistent handle).
    pub fn warm_start_from_self(&mut self) -> std::io::Result<()> {
        let target_id = self
            .data
            .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref());
        let ckpt = self.select_warm_checkpoint(target_id.values, true)?;
        DefaultVariables::validate_checkpoint_with_id(&self.data, &ckpt.checkpoint, target_id)?;
        self.set_warm_start(ckpt);
        Ok(())
    }

    fn has_restart(&self) -> bool {
        self.callbacks.checkpoint.restart.is_some() || self.restart_checkpoint.is_some()
    }

    pub fn settings(&self) -> &DefaultSettings<T> {
        &self.settings
    }

    pub fn update_settings(&mut self, settings: DefaultSettings<T>) -> Result<(), SettingsError> {
        settings.validate_as_update(&self.settings)?;
        self.settings = settings;
        self.sampled_gap_limits = None;
        self.step_lhs_kkt_valid = false;
        Ok(())
    }

    /// Require a smaller objective gap while keeping the sampled PSD
    /// complementarity check at the requested tolerances. A central iterate
    /// can have s'z much larger than the difference of objective values.
    /// The guard lasts until the next `update_settings` call.
    pub fn tighten_objective_gap(&mut self, factor: usize) -> Result<(), SettingsError> {
        if factor == 0 {
            return Err(SettingsError::BadFieldValue("gap guard"));
        }
        let factor = T::from_usize(factor).unwrap();
        let s = &mut self.settings;
        if self.data.sampled.is_some() && !self.data.has_audit_input() {
            self.sampled_gap_limits
                .get_or_insert((s.tol_gap_abs, s.tol_gap_rel));
        }
        s.tol_gap_abs /= factor;
        s.tol_gap_rel /= factor;
        Ok(())
    }

    /// Read and validate a checkpoint file once against this solver's problem
    /// (for MPI payload agreement and single-read CLI restart).
    pub fn load_restart_file(
        &self,
        path: &std::path::Path,
    ) -> std::io::Result<crate::solver::core::Checkpoint<T>> {
        let id = self
            .data
            .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref());
        let ckpt = crate::solver::core::checkpoint::read::<T>(path, self.data.n, self.data.m)?;
        DefaultVariables::validate_checkpoint_with_id(&self.data, &ckpt, id)?;
        Ok(ckpt)
    }

    /// Check that the restart source (file or in-memory checkpoint) matches
    /// this problem (exact structure, nearby same-cone structure, or compatible
    /// cone prefix) and precision, and can be restored into a valid cone
    /// interior without mutating the solver.
    ///
    /// Under MPI, verifies all ranks load an identical checkpoint before
    /// running trial restoration (which may execute distributed residual
    /// collectives).
    pub fn check_restart(&self) -> std::io::Result<()> {
        let mut from_file_path: Option<std::path::PathBuf> = None;
        let has_source =
            self.restart_checkpoint.is_some() || self.callbacks.checkpoint.restart.is_some();
        let identity = has_source.then(|| {
            self.data
                .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref())
        });
        let loaded = if let Some(start) = &self.restart_checkpoint {
            Ok(Some((
                start.checkpoint.clone(),
                start.centered_disc,
                start.preserve_barrier,
            )))
        } else if let Some(path) = &self.callbacks.checkpoint.restart {
            from_file_path = Some(path.clone());
            let id = identity.unwrap();
            crate::solver::core::checkpoint::read::<T>(path, self.data.n, self.data.m)
                .and_then(|ck| {
                    DefaultVariables::validate_checkpoint_with_id(&self.data, &ck, id)?;
                    Ok(Some((ck, false, false)))
                })
        } else {
            Ok(None)
        };
        if !crate::mpi::all_succeeded(loaded.is_ok()) {
            return Err(loaded.err().unwrap_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "another MPI rank failed to load or validate the restart checkpoint",
                )
            }));
        }
        let maybe = loaded?;
        if crate::mpi::World::get().is_some() {
            let (ck_ref, cd, pb) = match maybe.as_ref() {
                Some((c, cd, pb)) => (Some(c), *cd, *pb),
                None => (None, false, false),
            };
            let sig = super::checkpoint::Checkpoint::mpi_signature(ck_ref, cd, pb)?;
            if !crate::mpi::agree_signature(sig) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "MPI ranks disagree on restart checkpoint payload or presence",
                ));
            }
        }
        let Some((ckpt, centered_disc, preserve_barrier)) = maybe else {
            return Ok(());
        };
        let id = identity.unwrap();
        if from_file_path.is_none() {
            DefaultVariables::validate_checkpoint_with_id(&self.data, &ckpt, id)?;
        }
        let mut trial_vars = self.variables.new_like();
        let mut trial_cones = CompositeCone::new(&self.data.cones);
        trial_vars.apply_checkpoint_with_id(
            &self.data,
            &mut trial_cones,
            None,
            &ckpt,
            centered_disc,
            preserve_barrier,
            id,
        )?;
        if let Some(path) = from_file_path {
            if let Ok(mut guard) = self.validated_file_restart.lock() {
                *guard = Some((path, Box::new(ckpt)));
            }
        }
        Ok(())
    }
}

// ---------------------------------
// IPSolver trait and its standard implementation.
// ---------------------------------

/// An interior point solver implementing a predictor-corrector scheme.
pub trait IPSolver<T> {
    /// Run the solver
    fn solve(&mut self);
}

impl<T: FloatT> IPSolver<T> for Solver<T> {
    fn solve(&mut self) {
        let affinity = crate::solver::cones::SolveAffinityGuard::enter(
            crate::solver::core::worker_budget(self.settings.max_threads as usize),
        );
        // Long vector operations on this thread use the cone worker pool.
        let _vector_pool = crate::algebra::VectorPoolGuard::install(self.cones.thread_pool());
        self.kktsystem.reset_solve();

        // Timers live in an Option so the solver's fields can be borrowed
        // freely while they run.
        let mut timers = self.timers.take().unwrap();
        _print_banner(self.info.print_target(), self.settings.verbose).unwrap();
        self.info
            .print_configuration(&self.settings, &self.data, &self.cones)
            .unwrap();
        self.info.print_status_header(&self.settings).unwrap();
        self.info.reset(&mut timers);

        let mut state = IterationState::new();
        // Check once whether any MPI rank registered a termination callback;
        // if any rank did, every rank must participate in the per-iteration
        // `mpi::any_true` reduction so asymmetric callbacks never deadlock.
        let any_callback = crate::mpi::any_true(self.callbacks.termination_callback.is_some());
        let corrections = self
            .settings
            .max_centrality_correctors
            .unwrap_or_else(|| self.kktsystem.corrector_budget(&self.data));
        let mut corrector =
            (corrections != 0 && self.cones.is_symmetric() && self.cones.has_correctable())
                .then(|| (self.variables.new_like(), corrections));
        let mut ore_retry = self
            .cones
            .has_ore()
            .then(|| (self.variables.new_like(), self.variables.new_like()));

        // Problem coefficients are fixed within this solve. Never reuse across updates.
        let mut snapshot_id = None;
        timeit! {"solve"; {
        self.start_tau = None;
        self.chase_sides = None;
        self.last_iterate_meta = None;
        self.centered_warm_snapshot = None;
        self.step_lhs_cones_scaled = false;
        self.step_lhs_kkt_valid = false;
        // Strong Lorentz boosts leave very little dual headroom near the
        // boundary. For repeated objective changes prefer a checkpoint
        // with at least 10% relative gap under the same residual gate.
        let (lo, hi, residual_limit) = if let Some(target) = self.warm_checkpoint_gap {
            let hi = T::min(T::one(), target * (1e3).as_T());
            let res_gate = if self.data.has_wide_disc_boost() {
                (1e-2).as_T()
            } else {
                (1e-3).as_T()
            };
            (target, hi, res_gate)
        } else if self.data.has_wide_disc_boost() {
            ((1e-1).as_T(), T::one(), (1e-2).as_T())
        } else {
            // For sampled PSD operators, keep the restart away from a
            // nearly singular face. A changed interpolation map can turn
            // a tiny eigenvalue into a short step and extra refinement.
            let residual = (1e-3).as_T();
            let floor = if T::IS_MPFR && self.data.sampled.is_some() {
                residual
            } else if T::IS_MPFR && self.settings.tol_gap_rel < (1e-10).as_T() {
                T::min(
                    T::max(self.settings.tol_gap_rel.sqrt(), (1e-8).as_T()),
                    (1e-5).as_T(),
                )
            } else {
                (1e-5).as_T()
            };
            (floor, (1e-2).as_T(), residual)
        };
        let fallback_lo = if self.warm_checkpoint_gap.is_some() {
            lo * (0.1).as_T()
        } else {
            T::min(lo * (0.1).as_T(), (1e-6).as_T())
        };
        self.last_checkpoint_iter = None;
        let mut start_ok = false;
        timeit! {"default start"; {
            if let Ok(kind) = self.start_point() {
                state.restart = kind;
                start_ok = true;
            }
        }}
        if !crate::mpi::all_succeeded(start_ok) {
            self.info.status = SolverStatus::NumericalError;
            self.info.cost_primal = T::nan();
            self.info.cost_dual = T::nan();
            self.info.res_primal = T::infinity();
            self.info.res_dual = T::infinity();
            self.info.res_primal_inf = T::infinity();
            self.info.res_dual_inf = T::infinity();
            self.info.gap_abs = T::infinity();
            self.info.gap_rel = T::infinity();
            self.info.ktratio = T::nan();
            self.info.mu = T::nan();
            self.info.sigma = T::nan();
            self.info.step_length = T::zero();
            self.info.iterations = 0;
            self.solution.status = SolverStatus::NumericalError;
            self.solution.obj_val = T::nan();
            self.solution.obj_val_dual = T::nan();
            self.solution.r_prim = T::infinity();
            self.solution.r_dual = T::infinity();
            self.solution.iterations = 0;
            self.solution.x.fill(T::nan());
            self.solution.s.fill(T::nan());
            self.solution.z.fill(T::nan());
            self.last_iterate_meta = None;
            self.centered_warm_snapshot = None;
            timers.stop_solve();
            self.info.finalize(&mut timers);
            self.solution.finalize(&self.info);
            self.timers.replace(timers);
            return;
        }
        timeit! {"IP iteration"; {
        'attempts: loop {
        let mut chase = TauChase::default();
        let mut switch = FixedTauSwitch::default();
        let mut restoration_attempts: u32 = 0;
        let mut last_restoration_iter: u32 = 0;
        let mut chase_tau = None;
        let mut best_gap = T::infinity();
        let mut last_residual = None;
        loop {
            self.evaluate(&mut state, &timers);
            // Keep a fallback if the gap skips the preferred interval.
            let in_sweet_spot = self.info.gap_rel.is_finite()
                && self.info.gap_rel <= hi
                && (self.info.gap_rel >= lo
                    || (self.centered_warm_snapshot.is_none()
                        && self.info.gap_rel >= fallback_lo));
            if state.iter >= 1
                && !self.variables.fixed_tau
                && self.variables.τ > T::zero()
                && self.variables.κ > T::zero()
                && self.variables.τ.is_finite()
                && self.variables.κ.is_finite()
                && in_sweet_spot
                && self.info.res_primal <= residual_limit
                && self.info.res_dual <= residual_limit
            {
                let id = *snapshot_id.get_or_insert_with(|| {
                    self.data
                        .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref())
                });
                if let Ok(snap) =
                    self.variables
                        .snapshot_checkpoint(&self.data, state.iter, id)
                {
                    self.centered_warm_snapshot = Some(Box::new(snap));
                }
            }
            // Exact directions never increase the residual norms, so growth
            // means the solves are no longer accurate enough: refine harder
            // from here on. Do not escalate permanently on a reduced-precision
            // step's expected residual noise.
            let residual = self.info.residual_norms;
            if !state.last_used_reduced
                && last_residual.is_some_and(|(lp, ld)| residual.0 > lp || residual.1 > ld)
            {
                self.kktsystem.refine_further();
            }
            last_residual = Some(residual);
            if self.terminate(&mut state, &affinity, any_callback).stop() {
                // The iteration limit can coincide with a scheduled checkpoint.
                // Save the advanced iterate before finish() picks the best point.
                if self.info.status == SolverStatus::MaxIterations && state.α > T::zero() {
                    self.write_checkpoint(state.iter, &mut snapshot_id, false);
                }
                break;
            }
            // A first attempt from the user's τ₀ watches τ against τ₀; an
            // automatic start or restart above the deep scale watches τ
            // against its own peak and restarts at the deep scale.
            let reference = match self.start_tau {
                None if self.settings.initial_tau >= (1e-10).as_T() => {
                    Some(Some(self.settings.initial_tau))
                }
                Some(t)
                    if self.settings.initial_tau == T::one() && t > TauChase::<T>::deep_tau() =>
                {
                    Some(None)
                }
                _ => None,
            };
            if let (Some(reference), true, true, false, true) = (
                reference,
                self.settings.auto_start_scale,
                !self.has_restart(),
                self.variables.fixed_tau,
                best_gap > (1e-6).as_T(),
            ) {
                let (tau, gap) = (self.variables.τ, self.info.gap_rel);
                let sides = || self.variables.slack_dual_norms();
                if chase.observe(
                    gap,
                    state.μ,
                    tau,
                    Some(self.variables.κ),
                    sides,
                    reference,
                ) {
                    chase_tau = Some(match reference {
                        Some(_) => TauChase::restart_tau(tau),
                        None => T::min(tau, TauChase::<T>::deep_tau()),
                    });
                    let (s, z) = self.variables.slack_dual_norms();
                    self.chase_sides = Some((s / tau, z / tau));
                    break;
                }
            }
            let (tau, gap) = (self.variables.τ, self.info.gap_rel);
            if gap.is_finite() {
                best_gap = T::min(best_gap, gap);
            }
            let warm_restart = matches!(
                state.restart,
                Some(RestartKind::Warm | RestartKind::Exact)
            );
            if self.settings.fixed_tau_phase
                && !self.variables.fixed_tau
                && switch.observe(
                    gap,
                    tau,
                    self.info.ktratio,
                    T::max(self.info.res_primal, self.info.res_dual),
                    state.α,
                    warm_restart,
                )
            {
                self.variables.fixed_tau = true;
                if self.settings.verbose {
                    let _ = writeln!(
                        self.info.print_target(),
                        "fixed tau phase: from iteration {}, tau {:.1e}",
                        state.iter,
                        tau
                    );
                }
                // μ now counts the cones only.
                state.μ = self.variables.calc_mu(&self.residuals, &self.cones);
            }
            self.write_checkpoint(state.iter, &mut snapshot_id, false);
            if !self.scale(&state) {
                break;
            }
            // Count each Newton step, including a feasibility repair using an existing factor.
            state.iter += 1;
            let trim_pool = self.cones.thread_pool();
            crate::receipt::trim_heap_with_caches(state.iter == 1, || {
                crate::algebra::scratch::trim_all_caches(trim_pool.as_deref());
            });
            if state.iter <= 3 && crate::receipt::profile_requested() {
                crate::receipt::memory_mark(&format!("iteration {} start", state.iter));
            }
            // A fixed-tau feasibility repair needs the current residuals,
            // but any positive cone metric. Reuse the previous refined
            // disc system only when it supplies its own Hs * dz. The cone
            // scalings can already be at the new point in evaluate().
            let repair_eligible = restoration_attempts == 0
                || (restoration_attempts < 2
                    && state.iter >= last_restoration_iter.saturating_add(3));
            let repair = repair_eligible && self.feasibility_lags();
            let reused = repair
                && crate::mpi::all_succeeded(
                    self.data.has_wide_disc_boost() && self.kktsystem.has_refined_metric(),
                )
                && self.try_feasibility_step();
            if !reused {
                if self.direction(&mut state, ore_retry.as_mut().map(|(a, _)| a)).stop() {
                    break;
                }
                if self.step_length(&mut state, corrector.as_mut(), ore_retry.as_mut()).stop() {
                    break;
                }
            }
            if repair {
                last_restoration_iter = state.iter;
                if reused || self.try_feasibility_step() {
                    restoration_attempts = u32::MAX;
                    state.α = T::one();
                    state.σ = T::zero();
                } else {
                    restoration_attempts += 1;
                }
            }
            // Keep the previous iterate in case the next one is a dud
            // (the variables are kept by `advance_from` below).
            self.info.save_prev_scalars();
            state.prev_ktratio = self.info.ktratio;
            state.attempt_steps = state.attempt_steps.saturating_add(1);
            timeit! {"iterate update"; {
            self.variables.advance_from(
                &mut self.prev_vars,
                &self.step_lhs,
                state.α,
                self.cones.thread_pool(),
            );
            }}
        }
        // A large starting scale overshoots on some problems: restart with
        // a 1e10 times larger τ₀ (up to the unit start) within the same
        // iteration budget, as SDPA's guidance to retune lambdaStar. An
        // attempt that already reached a relative gap of 1e-6 did not
        // overshoot; restarting it discards the iterate (Λ35 at 768 bits
        // restarted from gap 1e-37 at iteration 723).
        let tau = self.start_tau.unwrap_or(self.settings.initial_tau);
        let failed = matches!(
            self.info.status,
            SolverStatus::InsufficientProgress
                | SolverStatus::NumericalError
                | SolverStatus::HigherPrecisionNeeded
        );
        if chase_tau.is_none()
            && !(failed
                && tau < T::one()
                && best_gap > (1e-6).as_T()
                && state.iter < self.settings.max_iter
                && !self.has_restart())
        {
            break 'attempts;
        }
        let next = match chase_tau {
            Some(found) => found,
            None => T::min(T::one(), tau * (1e10).as_T()),
        };
        if self.settings.verbose {
            let status = self.info.status;
            let _ = writeln!(
                self.info.print_target(),
                "restart: {} at iteration {}, initial tau {:.1e} -> {:.1e}",
                if chase_tau.is_some() { "tau chase".to_string() } else { format!("{status:?}") },
                state.iter,
                tau,
                next
            );
        }
        self.start_tau = Some(next);
        self.info.restart();
        self.kktsystem.reset_solve();
        let iter = state.iter;
        state = IterationState::new();
        state.iter = iter;
        self.default_start();
        }
        }}
        }}

        // Without a final step the last line reports the stopping iterate.
        if state.α.is_zero() {
            self.info
                .save_scalars(state.μ, state.α, state.σ, state.iter);
            self.info.print_status(&self.settings).unwrap();
        }
        timeit! {"post-process"; {
            self.finish(&timers, snapshot_id);
        }}
        timers.stop_solve();
        self.info.finalize(&mut timers);
        crate::receipt::memory_mark("solved");
        self.solution.finalize(&self.info);
        self.info.print_footer(&self.settings).unwrap();
        self.timers.replace(timers);
    }
}

/// The source of an in-memory point matters. User-supplied and file
/// checkpoints never acquire the internal centering hint.
pub(crate) struct WarmStart<T: FloatT> {
    checkpoint: crate::solver::core::Checkpoint<T>,
    centered_disc: bool,
    preserve_barrier: bool,
}

/// Scalars carried from one interior-point iteration to the next.
struct IterationState<T> {
    iter: u32,
    dir_acc: super::direction_precision::DirectionAccuracy,
    dir_check_scratch: Option<super::direction_precision::DirectionCheckScratch<T>>,
    last_used_reduced: bool,
    last_rns_bits: Option<usize>,
    last_min_dir_bits: usize,
    force_full_next: bool,
    force_full_remaining: bool,
    reduced_rollbacks: u32,
    attempt_steps: u32,
    restart: Option<RestartKind>,
    μ: T,
    σ: T,
    α: T,
    prev_ktratio: T,
    last_dual_jump_iter: Option<u32>,
    last_dual_jump_res: T,
}

impl<T: FloatT> IterationState<T> {
    fn new() -> Self {
        Self {
            iter: 0,
            dir_acc: super::direction_precision::DirectionAccuracy::default(),
            dir_check_scratch: None,
            last_used_reduced: false,
            last_rns_bits: None,
            last_min_dir_bits: super::direction_precision::MIN_DIRECTION_BITS,
            force_full_next: false,
            force_full_remaining: false,
            reduced_rollbacks: 0,
            attempt_steps: 0,
            restart: None,
            μ: T::zero(),
            σ: T::one(),
            α: T::zero(),
            prev_ktratio: T::infinity(),
            last_dual_jump_iter: None,
            last_dual_jump_res: T::infinity(),
        }
    }

    fn should_try_dual_jump(&self, iter: u32, res_dual: T) -> bool {
        match self.last_dual_jump_iter {
            None => true,
            Some(prev_iter) => {
                iter.saturating_sub(prev_iter) >= 4
                    || (self.last_dual_jump_res > T::zero()
                        && res_dual < self.last_dual_jump_res
                        && res_dual * (4.0).as_T() <= self.last_dual_jump_res)
            }
        }
    }

    fn record_dual_jump_attempt(&mut self, iter: u32, res_dual: T) {
        self.last_dual_jump_iter = Some(iter);
        self.last_dual_jump_res = res_dual;
    }
}

/// What the driver does after a stage of an iteration.
enum Flow {
    /// Continue with the next stage.
    Proceed,
    /// Leave the main loop.
    Stop,
}

impl Flow {
    fn stop(&self) -> bool {
        matches!(self, Flow::Stop)
    }
}

impl<T: FloatT> Solver<T> {
    /// Keep the iteration budget local even for exact continuation.
    fn start_point(&mut self) -> std::io::Result<Option<RestartKind>> {
        let from_file;
        let cached = self
            .validated_file_restart
            .get_mut()
            .ok()
            .and_then(|slot| slot.take());
        let loaded: std::io::Result<Option<(&crate::solver::core::Checkpoint<T>, bool, bool)>> =
            if let Some(start) = self.restart_checkpoint.as_deref() {
                Ok(Some((
                    &start.checkpoint,
                    start.centered_disc,
                    start.preserve_barrier,
                )))
            } else if let Some(path) = self.callbacks.checkpoint.restart.as_deref() {
                if let Some((cached_path, ck)) = cached.filter(|(p, _)| p.as_path() == path) {
                    let _ = cached_path;
                    from_file = *ck;
                    Ok(Some((&from_file, false, false)))
                } else {
                    match super::checkpoint::read(path, self.data.n, self.data.m) {
                        Ok(ck) => {
                            from_file = ck;
                            Ok(Some((&from_file, false, false)))
                        }
                        Err(e) => Err(e),
                    }
                }
            } else {
                Ok(None)
            };
        if !crate::mpi::all_succeeded(loaded.is_ok()) {
            return Err(loaded.err().unwrap_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "another MPI rank failed to read the restart checkpoint",
                )
            }));
        }
        let maybe = loaded?;
        if crate::mpi::World::get().is_some() {
            let (ck_ref, cd, pb) = match maybe {
                Some((c, cd, pb)) => (Some(c), cd, pb),
                None => (None, false, false),
            };
            let sig = super::checkpoint::Checkpoint::mpi_signature(ck_ref, cd, pb)?;
            if !crate::mpi::agree_signature(sig) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "MPI ranks disagree on restart checkpoint payload or presence",
                ));
            }
        }
        let Some((ckpt, centered_disc, preserve_barrier)) = maybe else {
            self.default_start();
            return Ok(None);
        };
        let id = self
            .data
            .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref());
        let kind = self.variables.apply_checkpoint_with_id(
            &self.data,
            &mut self.cones,
            Some(&mut self.residuals),
            ckpt,
            centered_disc,
            preserve_barrier,
            id,
        )?;
        Ok(Some(if ckpt.iter == 0 {
            RestartKind::Warm
        } else {
            kind
        }))
    }

    /// Residuals, μ and convergence measures of the current iterate.
    fn evaluate(&mut self, state: &mut IterationState<T>, timers: &Timers) {
        // Symmetric cone scalings do not depend on μ: the iterate's
        // scaling starts with its residual products, which the scaling's
        // idle workers run (the slowest cones set that phase alone).
        // Nothing before `scale` changes s or z without leaving the loop.
        // One process only: MPI ranks keep their collectives in order.
        self.prescaled = None;
        let pool = self.cones.thread_pool();
        timeit! {"residual update"; {
        if self.cones.is_symmetric() && crate::mpi::World::get().is_none() {
            let (variables, cones, prescaled) =
                (&self.variables, &mut self.cones, &mut self.prescaled);
            let μ = state.μ;
            self.residuals.update_with_runner(variables, &self.data, pool, &mut |jobs| {
                let ok;
                timeit! {"scale cones"; {
                ok = crate::algebra::with_rns_bits(None, || {
                    variables.scale_cones_with_tail(cones, μ, jobs)
                });
                }}
                *prescaled = Some(ok);
            });
        } else {
            self.residuals.update_with_pool(&self.variables, &self.data, pool);
        }
        }}
        timeit! {"mu+info"; {
        state.μ = self.variables.calc_mu(&self.residuals, &self.cones);
        // Record the scalars of the latest iteration (μ at iteration zero).
        self.info.save_scalars(state.μ, state.α, state.σ, state.iter);
        self.info.update_with_pool(
            &mut self.data,
            &self.variables,
            &self.residuals,
            timers,
            self.cones.thread_pool(),
        );
        }}
        self.info.print_status(&self.settings).unwrap();
    }

    /// Callback and internal termination tests (with strategy fallback).
    fn terminate(
        &mut self,
        state: &mut IterationState<T>,
        affinity: &crate::solver::cones::SolveAffinityGuard,
        any_callback: bool,
    ) -> Flow {
        let callback_stop = if any_callback {
            let local = if self.callbacks.termination_callback.is_some() {
                let _callback_affinity = affinity.suspend();
                self.callbacks.check_termination(&self.info)
            } else {
                false
            };
            crate::mpi::any_true(local)
        } else {
            false
        };
        if callback_stop {
            self.info.status = SolverStatus::CallbackTerminated;
            return Flow::Stop;
        }
        if state.iter == 0
            && self.data.m == 0
            && self.data.P.nnz() == 0
            && self.info.is_dual_infeasible(
                self.settings.tol_infeas_abs,
                self.settings.tol_infeas_rel,
            )
        {
            self.info.status = SolverStatus::DualInfeasible;
            return Flow::Stop;
        }
        let is_done = self.info.check_termination(&self.settings, state.iter);
        if !is_done {
            let want_feas_jump = if self.settings.feasibility_jump
                && self.data.P.nnz() == 0
                && state.attempt_steps >= 2
                && self.prescaled != Some(false)
                && self.variables.κ.is_finite()
                && self.variables.κ > T::zero()
                && self.variables.τ.is_finite()
                && self.variables.τ >= T::zero()
            {
                self.info
                    .check_feasibility_jump(&self.settings, state.prev_ktratio)
                    .filter(|&cand| {
                        self.info.verify_feasibility_jump_exact(
                            &self.data,
                            &self.variables,
                            &self.residuals,
                            &self.settings,
                            cand,
                        )
                    })
            } else {
                None
            };
            // Skip all jump MPI agreements when both jump options are disabled
            // (settings are globally agreed across ranks before solving).
            if self.settings.feasibility_jump {
                if crate::mpi::all_succeeded(want_feas_jump == Some(SolverStatus::PrimalInfeasible))
                {
                    self.info.status = SolverStatus::PrimalInfeasible;
                    return Flow::Stop;
                }
                if crate::mpi::all_succeeded(want_feas_jump == Some(SolverStatus::DualInfeasible))
                {
                    self.info.status = SolverStatus::DualInfeasible;
                    return Flow::Stop;
                }
            }
            if self.settings.find_dual_feasible {
                let can_dual_jump = self.data.P.nnz() == 0 && self.data.jump.is_some();
                let local_try_dual_jump = if can_dual_jump {
                    let tol_sqrt = self.settings.tol_feas.sqrt();
                    let orig_gate = self.info.res_primal.is_finite()
                        && self.info.res_dual.is_finite()
                        && T::max(self.info.res_primal, self.info.res_dual) < tol_sqrt;
                    let relaxed_gate = self.settings.feasibility_jump
                        && self.variables.τ.is_finite()
                        && self.variables.τ > T::zero()
                        && self.info.ktratio.is_finite()
                        && self.info.ktratio <= (1e4).as_T()
                        && self.info.res_dual.is_finite()
                        && self.info.res_dual < tol_sqrt.max((1e-6).as_T())
                        && state.should_try_dual_jump(state.iter, self.info.res_dual);
                    orig_gate || relaxed_gate
                } else {
                    false
                };
                if crate::mpi::all_succeeded(local_try_dual_jump) {
                    state.record_dual_jump_attempt(state.iter, self.info.res_dual);
                    let cert = self
                        .solution
                        .try_dual_jump(&self.data, &self.variables, &self.settings);
                    if crate::mpi::all_succeeded(cert.is_some()) {
                        if let Some(z_corr) = cert {
                            self.solution.commit_dual_jump(z_corr);
                        }
                        self.info.status = SolverStatus::DualFeasible;
                        return Flow::Stop;
                    }
                }
            }
            return Flow::Proceed;
        }
        // A nonzero affine residual can leave s'z above tolerance even
        // when the objective gap is small. Sampled problems also check
        // complementarity at the output. Continue in place using the
        // existing homogeneous dot while there is iteration and time budget.
        if self.info.status == SolverStatus::Solved
            && (self.data.has_audit_input() || self.data.sampled.is_some())
            && state.iter < self.settings.max_iter
            && self.info.solve_time <= self.settings.time_limit
        {
            let tau_inv = T::recip(self.variables.τ);
            let sz = self.residuals.products.sz * tau_inv * tau_inv / self.data.equilibration.c;
            if !self.complementarity_ok(sz) {
                self.info.status = SolverStatus::Unsolved;
                return Flow::Proceed;
            }
        }
        if self.info.status == SolverStatus::InsufficientProgress {
            // Recover old iterate since "insufficient progress" often involves degradation.
            self.info
                .reset_to_prev_iterate(&mut self.variables, &self.prev_vars);
            self.prescaled = None;
            let can_recover_reduced = crate::mpi::all_succeeded(
                state.last_used_reduced
                    && state.iter < self.settings.max_iter
                    && self.info.solve_time <= self.settings.time_limit,
            );
            if can_recover_reduced {
                // Recompute residuals & μ for the restored iterate before retrying
                // in full working precision so we finish to `Solved` instead of
                // stopping early at `AlmostSolved`.
                let pool = self.cones.thread_pool();
                self.residuals
                    .update_with_pool(&self.variables, &self.data, pool);
                state.μ = self.variables.calc_mu(&self.residuals, &self.cones);
                state.reduced_rollbacks = state.reduced_rollbacks.saturating_add(1);
                let tail_scale: T = (1e4).as_T();
                let near_tail = self.info.gap_abs < self.settings.tol_gap_abs * tail_scale
                    || self.info.gap_rel < self.settings.tol_gap_rel * tail_scale;
                if crate::mpi::any_true(near_tail) || state.reduced_rollbacks >= 2 {
                    state.force_full_remaining = true;
                } else {
                    state.force_full_next = true;
                    state.dir_acc.factor_loss = Some(
                        state
                            .dir_acc
                            .factor_loss
                            .unwrap_or(128)
                            .saturating_add(64),
                    );
                }
                state.last_used_reduced = false;
                state.last_rns_bits = None;
                self.info.status = SolverStatus::Unsolved;
                return Flow::Proceed;
            }
        }
        Flow::Stop
    }

    /// Reuse this solve's identity for periodic, final and centered checkpoints.
    /// Final writes run before unscaling and only for valid homogeneous iterates.
    fn write_checkpoint(&mut self, iter: u32, id: &mut Option<Identity>, final_write: bool) {
        let Some(path) = self.callbacks.checkpoint.path.as_deref() else {
            return;
        };
        let due = if final_write {
            self.last_checkpoint_iter != Some(iter)
                && !matches!(
                    self.info.status,
                    SolverStatus::NumericalError | SolverStatus::Unsolved
                )
        } else {
            iter > 0 && iter % self.callbacks.checkpoint.every.max(1) == 0
        };
        if due && crate::mpi::is_root() {
            let pool = self.cones.thread_pool();
            let id = *id.get_or_insert_with(|| {
                self.data.checkpoint_identity_with_pool(pool.as_deref())
            });
            if let Err(e) = self
                .variables
                .write_checkpoint_with_id(&self.data, path, iter, id)
            {
                eprintln!("checkpoint {}: {e}", path.display());
            } else {
                self.last_checkpoint_iter = Some(iter);
            }
        }
    }

    /// Update the cone scalings; `false` ends the solve.
    fn scale(&mut self, state: &IterationState<T>) -> bool {
        let is_scaling_success = match self.prescaled.take() {
            Some(ok) => ok,
            None => {
                let ok;
                timeit! {"scale cones"; {
                    ok = crate::algebra::with_rns_bits(None, || {
                        self.variables.scale_cones(&mut self.cones, state.μ)
                    });
                }}
                ok
            }
        };
        if crate::mpi::all_succeeded(is_scaling_success) {
            true
        } else {
            self.info.status = SolverStatus::NumericalError;
            false
        }
    }

    /// Minimum accurate direction bits required on the current homogeneous IPM
    /// iterate. With unscaled weak-duality-aware residual checks in
    /// `measure_direction_bits`, 32 accurate bits (~10 decimal digits relative
    /// to the current RHS) already tracks the full-precision Newton trajectory
    /// tightly; on actively diverging infeasibility rays (`κ/τ` growing past
    /// `1e12`), transition cleanly to exact full precision.
    fn required_direction_bits(&self, state: &IterationState<T>) -> usize {
        let growing_kt = !self.variables.fixed_tau
            && self.info.ktratio.is_finite()
            && state.prev_ktratio.is_finite()
            && self.info.ktratio > state.prev_ktratio;
        let mut bits = if growing_kt {
            if self.info.ktratio > (1e12).as_T() {
                T::PRECISION_BITS
            } else if self.info.ktratio > (1e6).as_T() {
                64
            } else {
                super::direction_precision::TARGET_DIRECTION_BITS
            }
        } else {
            super::direction_precision::TARGET_DIRECTION_BITS
        };
        if let Some(w) = crate::mpi::World::get() {
            bits = (w.allreduce_max_f64(bits as f64).max(0.0) as usize).min(T::PRECISION_BITS);
        }
        bits
    }

    fn effective_kkt_settings(&self, rns_bits: Option<usize>) -> DefaultSettings<T> {
        let mut s = self.settings.clone();
        if rns_bits.is_some() {
            s.iterative_refinement_enable = false;
            s.iterative_refinement_max_iter = 0;
            s.static_regularization_enable = false;
        }
        s
    }

    /// Predictor and corrector directions with optional SDPB `experimental-cpu`
    /// adaptive search-direction precision (`--search-direction-precision=reduced`).
    fn direction(
        &mut self,
        state: &mut IterationState<T>,
        mut ore_affine: Option<&mut DefaultVariables<T>>,
    ) -> Flow {
        let reduced_mode =
            self.settings.search_direction_precision == "reduced" && T::IS_MPFR;
        // Force full precision on step 1 or when gap is close to target tolerance
        // so end-of-solve residual cleanup converges identically to full mode.
        let near_end_scale: T = (100.0).as_T();
        let near_end = self.info.gap_abs < self.settings.tol_gap_abs * near_end_scale
            || self.info.gap_rel < self.settings.tol_gap_rel * near_end_scale;
        let force_full = state.force_full_remaining || std::mem::take(&mut state.force_full_next);
        let min_dir_bits = if reduced_mode {
            self.required_direction_bits(state)
        } else {
            super::direction_precision::MIN_DIRECTION_BITS
        };
        let target_dir_bits = min_dir_bits.saturating_add(32).min(T::PRECISION_BITS);
        let rns_bits = if reduced_mode && state.iter > 1 && !near_end && !force_full {
            state.dir_acc.next_rns_bits(T::PRECISION_BITS, target_dir_bits)
        } else {
            None
        };
        state.last_used_reduced = rns_bits.is_some();
        state.last_rns_bits = rns_bits;
        state.last_min_dir_bits = min_dir_bits;

        let mut ok = self.direction_attempt(
            state,
            ore_affine.as_mut().map(|v| &mut **v),
            rns_bits,
        );
        if reduced_mode && rns_bits.is_some() {
            let mut need_retry = !ok;
            let mut measured_bits = 0usize;
            if ok {
                let check_scratch = state.dir_check_scratch.get_or_insert_with(|| {
                    super::direction_precision::DirectionCheckScratch::new(self.data.n, self.data.m)
                });
                let pool = self.cones.thread_pool();
                let tol_gap = T::min(self.settings.tol_gap_abs, self.settings.tol_gap_rel);
                measured_bits = super::direction_precision::measure_direction_bits(
                    &self.data,
                    &self.variables,
                    &self.step_lhs,
                    &self.step_rhs,
                    self.settings.tol_feas,
                    tol_gap,
                    check_scratch,
                    pool,
                );
                if let Some(w) = crate::mpi::World::get() {
                    let min_b = w.allreduce_min_f64(measured_bits as f64);
                    measured_bits = min_b.max(0.0) as usize;
                }
                if measured_bits < min_dir_bits {
                    need_retry = true;
                    state.dir_acc.repeated_below_min += 1;
                }
            }
            if crate::receipt::profile_requested() {
                eprintln!(
                    "DIR_PREC iter={} rns_bits={:?} ok={} measured_bits={} min_req={} need_retry={} factor_loss={:?}",
                    state.iter,
                    rns_bits,
                    ok,
                    measured_bits,
                    min_dir_bits,
                    need_retry,
                    state.dir_acc.factor_loss,
                );
            }
            if need_retry {
                if let Some(failed_b) = rns_bits {
                    state.dir_acc.record_retry_failure(failed_b, measured_bits);
                }
                state.dir_acc.repeated_total += 1;
                state.last_used_reduced = false;
                state.last_rns_bits = None;
                ok = self.direction_attempt(state, ore_affine, None);
            } else if ok {
                let tr_xy = self.variables.s.dot(&self.variables.z).abs();
                let step_sq = self.step_lhs.s.dot(&self.step_lhs.s)
                    + self.step_lhs.z.dot(&self.step_lhs.z);
                if let Some(w) = crate::mpi::World::get() {
                    let ratio_f = if tr_xy > T::zero() {
                        (step_sq / tr_xy).to_f64().unwrap_or(1.0)
                    } else {
                        1.0
                    };
                    let max_r = w.allreduce_max_f64(ratio_f);
                    state
                        .dir_acc
                        .update_cancellation(max_r.as_T(), T::one());
                } else {
                    state.dir_acc.update_cancellation(step_sq, tr_xy);
                }
                state
                    .dir_acc
                    .update_from_measured(rns_bits, measured_bits, T::PRECISION_BITS);
            }
        }

        if ok {
            Flow::Proceed
        } else {
            self.info.status = if reduced_mode {
                SolverStatus::HigherPrecisionNeeded
            } else {
                SolverStatus::NumericalError
            };
            state.α = T::zero();
            Flow::Stop
        }
    }

    fn direction_attempt(
        &mut self,
        state: &mut IterationState<T>,
        ore_affine: Option<&mut DefaultVariables<T>>,
        rns_bits: Option<usize>,
    ) -> bool {
        let effective_settings = self.effective_kkt_settings(rns_bits);

        // The affine RHS sits beside the constant RHS so the KKT update
        // reuses one factorization and multi-RHS solve.
        timeit! {"affine rhs"; {
        self.step_rhs
            .affine_step_rhs(&self.residuals, &self.variables, &self.cones);
        }}
        let mut ok: bool;
        timeit! {"kkt update"; {
            ok = crate::algebra::with_rns_bits(rns_bits, || {
                self.kktsystem.update_affine(&self.data, &self.cones, &self.step_rhs, &self.variables, &effective_settings)
            });
        }}
        if state.iter <= 3 && crate::receipt::profile_requested() {
            crate::receipt::memory_mark(&format!("iteration {} kkt updated", state.iter));
        }
        ok = crate::mpi::all_succeeded(ok);
        timeit! {"kkt solve"; {
            ok = ok && crate::algebra::with_rns_bits(rns_bits, || {
                self.kktsystem.solve(
                    &mut self.step_lhs,
                    &self.step_rhs,
                    &self.data,
                    &self.variables,
                    &mut self.cones,
                    StepDirection::Affine,
                    &effective_settings,
                )
            });
        }}
        ok = crate::mpi::all_succeeded(ok);

        // The corrector runs only after a successful predictor.
        if ok {
            if let Some(affine) = ore_affine {
                affine.copy_from(&self.step_lhs);
            }
            let full_corrector = state.iter > 1
                || matches!(
                    state.restart,
                    Some(RestartKind::Exact | RestartKind::CenteredDisc)
                );
            timeit! {"affine step len"; {
            state.α = if full_corrector {
                self.variables.prepare_affine_step_length(&mut self.step_lhs, &mut self.cones, &effective_settings)
            } else {
                self.get_step_length(StepDirection::Affine)
            };
            }}
            state.σ = self.centering_parameter(state.α);
            timeit! {"combined rhs"; {
            if full_corrector {
                self.step_rhs.combined_step_rhs_prepared(&self.residuals, &self.variables,
                    &mut self.cones, &mut self.step_lhs, state.σ, state.μ);
            } else {
                // A reduced Mehrotra correction in the first iteration
                // accommodates badly centred starting points.
                self.step_rhs.combined_step_rhs(
                    &self.residuals,
                    &self.variables,
                    &mut self.cones,
                    &mut self.step_lhs,
                    state.σ,
                    state.μ,
                    state.α,
                );
            }
            }}
            timeit! {"kkt solve" ; {
                ok = crate::algebra::with_rns_bits(rns_bits, || {
                    self.kktsystem.solve(
                        &mut self.step_lhs,
                        &self.step_rhs,
                        &self.data,
                        &self.variables,
                        &mut self.cones,
                        StepDirection::Combined,
                        &effective_settings,
                    )
                });
            }}
        }
        crate::mpi::all_succeeded(ok)
    }

    // If feasibility lags well past the requested gap, the fixed-τ system
    // can remove both residuals in one backsolve. Keep Δs + H Δz = 0 and
    // the current factor. The outer loop still checks convergence as usual.
    // Under `--search-direction-precision=reduced`, also trigger end-of-solve
    // residual cleanup (`remove_errors_where_solve_ends`) once the gap is closed.
    fn feasibility_lags(&self) -> bool {
        if !self.variables.fixed_tau || self.data.P.nnz() != 0 || !self.cones.is_symmetric() {
            return false;
        }
        let r = T::max(self.info.res_primal, self.info.res_dual);
        let margin = T::one() - self.settings.max_step_fraction;
        r * margin > self.settings.tol_feas
            && (self.info.gap_abs < self.settings.tol_gap_abs * margin
                || self.info.gap_rel < self.settings.tol_gap_rel * margin)
    }

    /// Produce a candidate (x,z) for a separate sampled feasibility proof.
    /// Use the NT metric at the final interior iterate as a right inverse for
    /// the two linear residuals. This is an orthogonal projection in that
    /// metric. It neither replaces the solution nor certifies cone membership.
    /// The caller must verify positivity and sign on the original input.
    #[cfg(feature = "serde")]
    pub fn project_sampled_witness(&mut self) -> Option<(Vec<T>, Vec<T>)> {
        if self.solution.status != SolverStatus::Solved
            || self.data.sampled.is_none()
            || self.data.presolver.is_some()
            || self.data.P.nnz() != 0
            || self.last_iterate_meta.is_none()
            || !self.cones.is_symmetric()
            || crate::mpi::World::get().is_some()
        {
            return None;
        }
        // finish() retained this copy in solver coordinates for warm starts.
        // Keep it intact, even on an unsuccessful projection.
        let mut point = self.step_lhs.new_like();
        point.copy_from(&self.step_lhs);
        point.fixed_tau = true;
        let mut residual = DefaultResiduals::new(self.data.n, self.data.m);
        let pool = self.cones.thread_pool();
        residual.update_with_pool(&point, &self.data, pool.clone());
        let mu = point.calc_mu(&residual, &self.cones);
        self.prescaled = None;
        self.step_lhs_cones_scaled = false;
        self.step_lhs_kkt_valid = false;
        if !point.scale_cones(&mut self.cones, mu)
            || !self
                .kktsystem
                .update(&self.data, &self.cones, &self.settings)
        {
            return None;
        }
        // With fixed tau, Δs + H Δz = 0. Reuse the factor once more to
        // remove the rounding error in the first correction.
        for pass in 0..2 {
            if pass != 0 {
                residual.update_with_pool(&point, &self.data, pool.clone());
            }
            Self::feasibility_rhs(&mut self.step_rhs, &residual);
            if !self.kktsystem.solve(
                &mut self.prev_vars,
                &self.step_rhs,
                &self.data,
                &point,
                &mut self.cones,
                StepDirection::Combined,
                &self.settings,
            ) {
                return None;
            }
            point.add_step(&self.prev_vars, T::one());
        }
        point.unscale(&self.data, false);
        (point.x.is_finite() && point.z.is_finite()).then_some((point.x, point.z))
    }

    /// Solve the linearized KKT system at the last interior iterate (reusing
    /// the current NT scaling & factorization when available) for an arbitrary
    /// external perturbation `(rx_orig, rz_orig)` in original problem coordinates:
    ///
    /// ```text
    /// P dx + Aᵀ dz = rx_orig
    /// A dx + ds    = rz_orig
    /// ds + H dz    = 0
    /// ```
    ///
    /// Returns `(dx, ds, dz)` in original coordinates. Intended for Skydive
    /// exact linear-response tangent & Hessian computation (arXiv:2307.09561)
    /// at the cost of a single backsolve per external parameter direction.
    pub fn solve_kkt_tangent(
        &mut self,
        rx_orig: &[T],
        rz_orig: &[T],
    ) -> Option<(Vec<T>, Vec<T>, Vec<T>)> {
        let (n, m) = (self.data.n, self.data.m);
        if rx_orig.len() != n
            || rz_orig.len() != m
            || self.data.presolver.is_some()
            || self.last_iterate_meta.is_none()
            || !self.cones.is_symmetric()
            || self.data.equilibration.has_row_automorphisms()
        {
            return None;
        }
        let mut point = self.step_lhs.new_like();
        point.copy_from(&self.step_lhs);
        if !(point.τ.is_finite() && point.τ > T::zero()) {
            return None;
        }
        point.fixed_tau = true;
        // Ensure both cone scaling and KKT factorization match `point` (`step_lhs`).
        // Never rely on `self.prescaled`, which only tracks cone scaling during
        // `evaluate()` and does not guarantee that `kktsystem.update()` ran at `point`.
        if !self.step_lhs_kkt_valid {
            let mu = point.calc_mu(&self.residuals, &self.cones);
            if !self.step_lhs_cones_scaled {
                if !point.scale_cones(&mut self.cones, mu) {
                    return None;
                }
                self.step_lhs_cones_scaled = true;
            }
            if !self
                .kktsystem
                .update(&self.data, &self.cones, &self.settings)
            {
                return None;
            }
            self.step_lhs_kkt_valid = true;
        }
        let eq = &self.data.equilibration;
        for j in 0..n {
            self.step_rhs.x[j] = eq.c * eq.d[j] * rx_orig[j];
        }
        for i in 0..m {
            // `rz = A x + s - τ b`, so cancelling `A dx + ds = rz_orig` sets `rhs.z = -e ∘ rz_orig`.
            self.step_rhs.z[i] = -(eq.e[i] * rz_orig[i]);
        }
        self.step_rhs.s.fill(T::zero());
        self.step_rhs.τ = T::zero();
        self.step_rhs.κ = T::zero();
        if !self.kktsystem.solve(
            &mut self.prev_vars,
            &self.step_rhs,
            &self.data,
            &point,
            &mut self.cones,
            StepDirection::Combined,
            &self.settings,
        ) {
            self.step_lhs_kkt_valid = false;
            return None;
        }
        let cinv = T::recip(eq.c);
        let dx: Vec<T> = self
            .prev_vars
            .x
            .iter()
            .zip(&eq.d)
            .map(|(&v, &d)| v * d)
            .collect();
        let ds: Vec<T> = self
            .prev_vars
            .s
            .iter()
            .zip(&eq.einv)
            .map(|(&v, &ei)| v * ei)
            .collect();
        let dz: Vec<T> = self
            .prev_vars
            .z
            .iter()
            .zip(&eq.e)
            .map(|(&v, &e)| v * e * cinv)
            .collect();
        if dx.is_finite() && ds.is_finite() && dz.is_finite() {
            Some((dx, ds, dz))
        } else {
            None
        }
    }

    /// Extrapolate the last interior iterate along a linear-response predictor
    /// `(dx_orig, ds_orig, dz_orig)` in original coordinates, clamping to the
    /// cone-safe fraction `min(1, safety * α_max)` (`0 < safety < 1`) so `(s, z)`
    /// stays strictly interior. Returns `(checkpoint, alpha_used)`.
    pub fn extrapolate_checkpoint(
        &mut self,
        dx_orig: &[T],
        ds_orig: &[T],
        dz_orig: &[T],
        safety: T,
    ) -> Option<(crate::solver::core::Checkpoint<T>, T)> {
        let (n, m) = (self.data.n, self.data.m);
        if dx_orig.len() != n
            || ds_orig.len() != m
            || dz_orig.len() != m
            || !(safety.is_finite() && safety > T::zero() && safety < T::one())
            || !self.cones.is_symmetric()
            || self.data.presolver.is_some()
            || self.data.equilibration.has_row_automorphisms()
        {
            return None;
        }
        let (iter, id) = self.last_iterate_meta?;
        let mut point = self.step_lhs.new_like();
        point.copy_from(&self.step_lhs);
        point.fixed_tau = self.step_lhs.fixed_tau;
        if !(point.τ.is_finite() && point.τ > T::zero()) {
            return None;
        }
        // Equality constraints require both the original direction `ds_orig`
        // and the base equality slack to be identically zero.
        for (cone, rng) in self.cones.iter().zip(&self.cones.rng_cones) {
            if matches!(cone, crate::solver::cones::SupportedCone::ZeroCone(_))
                && (ds_orig[rng.clone()].iter().any(|v| *v != T::zero())
                    || point.s[rng.clone()].iter().any(|v| *v != T::zero()))
            {
                return None;
            }
        }
        let eq = &self.data.equilibration;
        let tau = point.τ;
        let mut step = self.step_lhs.new_like();
        for j in 0..n {
            step.x[j] = (dx_orig[j] * eq.dinv[j]) * tau;
        }
        for i in 0..m {
            step.s[i] = (ds_orig[i] * eq.e[i]) * tau;
            step.z[i] = (dz_orig[i] * eq.einv[i] * eq.c) * tau;
        }
        step.τ = T::zero();
        step.κ = T::zero();
        if !(step.x.is_finite() && step.s.is_finite() && step.z.is_finite()) {
            return None;
        }
        // Ensure cone scalings (R, R⁻¹, Λ⁻¹/²) correspond to `point` before
        // calling `cones.step_length`, which relies on cached PSD scalings.
        if !self.step_lhs_cones_scaled {
            let mu = point.calc_mu(&self.residuals, &self.cones);
            if !point.scale_cones(&mut self.cones, mu) {
                return None;
            }
            self.step_lhs_cones_scaled = true;
            self.step_lhs_kkt_valid = false;
        }
        let cap = T::one() / safety;
        let (az, as_) = self.cones.step_length(
            &step.z,
            &step.s,
            &point.z,
            &point.s,
            &self.settings,
            cap,
        );
        let alpha = T::min(T::one(), safety * T::min(az, as_));
        if !(alpha.is_finite() && alpha > T::zero()) {
            return None;
        }
        point.add_step(&step, alpha);
        // Explicitly verify strict cone interiority of `(point.s, point.z)`:
        // - NonnegativeCone: `update_scaling` returns `true` unconditionally, so check `> 0`.
        // - SecondOrderCone: check strict Lorentz interior `x[0] > ||x[1..]||` without overflow.
        // - PSDTriangleCone: verified via fallible Cholesky in `point.scale_cones` below.
        for (cone, rng) in self.cones.iter().zip(&self.cones.rng_cones) {
            match cone {
                crate::solver::cones::SupportedCone::NonnegativeCone(_) => {
                    if point.s[rng.clone()]
                        .iter()
                        .chain(&point.z[rng.clone()])
                        .any(|v| !(v.is_finite() && *v > T::zero()))
                    {
                        return None;
                    }
                }
                crate::solver::cones::SupportedCone::SecondOrderCone(_) => {
                    if !crate::solver::default::is_strictly_soc(&point.s[rng.clone()])
                        || !crate::solver::default::is_strictly_soc(&point.z[rng.clone()])
                    {
                        return None;
                    }
                }
                crate::solver::cones::SupportedCone::ZeroCone(_) => {
                    if point.s[rng.clone()].iter().any(|v| *v != T::zero()) {
                        return None;
                    }
                }
                _ => {}
            }
        }
        // Verify strict PSD interior membership via fallible cone scaling (Cholesky)
        // rather than `margins()`, which can panic on extreme `eigvals2` overflow.
        self.step_lhs_cones_scaled = false;
        self.step_lhs_kkt_valid = false;
        let mu_next = point.calc_mu(&self.residuals, &self.cones);
        if !(mu_next.is_finite() && point.scale_cones(&mut self.cones, mu_next)) {
            return None;
        }
        let ck = point.snapshot_checkpoint(&self.data, iter, id).ok()?;
        Some((ck, alpha))
    }

    fn feasibility_rhs(rhs: &mut DefaultVariables<T>, residual: &DefaultResiduals<T>) {
        rhs.x.copy_from_slice(&residual.rx);
        rhs.z.copy_from_slice(&residual.rz);
        rhs.s.fill(T::zero());
        rhs.τ = T::zero();
        rhs.κ = T::zero();
    }

    fn try_feasibility_step(&mut self) -> bool {
        let rhs = &mut self.step_rhs;
        Self::feasibility_rhs(rhs, &self.residuals);

        // The previous point is dead after the iteration's stop/retry checks.
        // advance_from overwrites it whether or not this trial succeeds.
        let trial = &mut self.prev_vars;
        let ok = self.kktsystem.solve(
            trial,
            rhs,
            &self.data,
            &self.variables,
            &mut self.cones,
            StepDirection::Combined,
            &self.settings,
        );
        if !crate::mpi::all_succeeded(ok) {
            return false;
        }
        // A fractional step would leave the residuals in place. Require the
        // same interior margin as the regular step, on both sides of the cone.
        let cap = self.settings.max_step_fraction.recip();
        let (az, as_) = self.cones.step_length(
            &trial.z,
            &trial.s,
            &self.variables.z,
            &self.variables.s,
            &self.settings,
            cap,
        );
        let safe = az >= cap
            && as_ >= cap
            && trial.x.is_finite()
            && trial.s.is_finite()
            && trial.z.is_finite();
        if !crate::mpi::all_succeeded(safe) {
            return false;
        }
        std::mem::swap(&mut self.step_lhs, trial);
        true
    }

    /// Final step length (with Gondzio centrality correctors and matrix-free
    /// ORE corrector-free retry when eligible).
    fn step_length(
        &mut self,
        state: &mut IterationState<T>,
        corrector: Option<&mut (DefaultVariables<T>, u32)>,
        ore_retry: Option<&mut (DefaultVariables<T>, DefaultVariables<T>)>,
    ) -> Flow {
        let flow;
        timeit! {"final step len"; {
        let α_aff = state.α;
        state.α = self.get_step_length(StepDirection::Combined);
        if let Some((corrected, budget)) = corrector {
            self.centrality_correctors(state, corrected, *budget);
        }
        if let Some((affine, spare)) = ore_retry {
            // Retry without the third-order corrector when the combined step
            // was materially shortened relative to the affine step (or fell
            // below the critical floor), avoiding wasted retries when the
            // affine step itself was already constrained.
            let threshold: T = if T::IS_MPFR || self.cones.has_free_ore() {
                let half: T = (0.5).as_T();
                T::min(half, T::max(half * α_aff, (0.1).as_T()))
            } else {
                (1e-4).as_T()
            };
            if state.iter > 1 && state.α < threshold {
                self.retry_without_corrector(state, affine, spare);
            }
        }
        flow = if state.α <= T::zero() {
            // A zero step leaves the iterate, and so the next direction,
            // unchanged. Short positive steps continue: runs of them
            // precede recovery (Λ35: α 8e-5 at iteration 598, then 4e-4,
            // 0.03, 0.5, 0.7 and the escape), and max_iter and
            // time_limit bound a genuine stall.
            self.info.status = SolverStatus::InsufficientProgress;
            state.α = T::zero();
            Flow::Stop
        } else {
            Flow::Proceed
        };
        }}
        flow
    }

    /// A short combined step on operator relative entropy
    /// cones can come from the third-order corrector overshooting. Retry the
    /// combined direction without the third-order corrector (reusing the KKT
    /// factorization) and keep it whenever its step length is longer.
    fn retry_without_corrector(
        &mut self,
        state: &mut IterationState<T>,
        affine: &DefaultVariables<T>,
        spare: &mut DefaultVariables<T>,
    ) {
        spare.copy_from(&self.step_lhs);
        self.step_lhs.copy_from(affine);
        self.step_rhs
            .affine_step_rhs(&self.residuals, &self.variables, &self.cones);
        // Removing only the entropy correction can leave the same short
        // step on a matrix-free block. In wide precision also drop the
        // affine products on the symmetric cones and the τκ pair. Keep σ
        // and use the same factorization and interior tests for both trials.
        let correction = if T::IS_MPFR && self.cones.has_free_ore() {
            T::zero()
        } else {
            T::one()
        };
        self.cones.ore_corrector(false);
        self.step_rhs.combined_step_rhs(
            &self.residuals,
            &self.variables,
            &mut self.cones,
            &mut self.step_lhs,
            state.σ,
            state.μ,
            correction,
        );
        self.cones.ore_corrector(true);
        let eff_settings = self.effective_kkt_settings(state.last_rns_bits);
        let ok = crate::algebra::with_rns_bits(state.last_rns_bits, || {
            self.kktsystem.solve(
                &mut self.step_lhs,
                &self.step_rhs,
                &self.data,
                &self.variables,
                &mut self.cones,
                StepDirection::Combined,
                &eff_settings,
            )
        });
        let mut accepted = crate::mpi::all_succeeded(ok);
        if accepted && state.last_used_reduced && T::IS_MPFR {
            let check_scratch = state.dir_check_scratch.get_or_insert_with(|| {
                super::direction_precision::DirectionCheckScratch::new(self.data.n, self.data.m)
            });
            let pool = self.cones.thread_pool();
            let tol_gap = T::min(self.settings.tol_gap_abs, self.settings.tol_gap_rel);
            let mut ore_bits = super::direction_precision::measure_direction_bits(
                &self.data,
                &self.variables,
                &self.step_lhs,
                &self.step_rhs,
                self.settings.tol_feas,
                tol_gap,
                check_scratch,
                pool,
            );
            if let Some(w) = crate::mpi::World::get() {
                ore_bits = w.allreduce_min_f64(ore_bits as f64).max(0.0) as usize;
            }
            if ore_bits < state.last_min_dir_bits {
                accepted = false;
            }
        }
        let α = if accepted {
            self.get_step_length(StepDirection::Combined)
        } else {
            T::zero()
        };
        if α > state.α {
            state.α = α;
        } else {
            self.step_lhs.copy_from(spare);
        }
    }

    /// Gondzio multiple centrality correctors on the combined direction.
    fn centrality_correctors(
        &mut self,
        state: &mut IterationState<T>,
        corrected: &mut DefaultVariables<T>,
        budget: u32,
    ) {
        // Colombo & Gondzio (2008): aim for a longer step α̃, push the
        // trial complementarity products back into the centrality band
        // and keep the corrected direction only if the step grows by 1%.
        // Each corrector reuses the factorization (one more solve).
        let long_step = if budget > 2 {
            (0.92).as_T()
        } else {
            (0.9).as_T()
        };
        for _ in 0..budget {
            let α = state.α;
            if !(α > T::zero() && α < long_step) {
                return;
            }
            // SDPB experimental-cpu `centrality_correction.hxx`:
            // avoid massive overshoot on tiny steps (`alpha < 0.1` -> `min(2*alpha, 1)`)
            // and interpolate `target_mu = (1 - target) * mu + target * sigma * mu`.
            let two: T = (2.0).as_T();
            let target = if α >= (0.1).as_T() {
                T::min(T::one(), α * (1.5).as_T() + (0.3).as_T())
            } else {
                T::min(T::one(), two * α)
            };
            let target_mu = (T::one() - target) * state.μ + target * (state.σ * state.μ);
            let fast_cent_bits =
                (state.last_used_reduced && T::IS_MPFR).then_some(T::PRECISION_BITS);
            let changed;
            timeit! {"corrector rhs"; {
                changed = crate::algebra::with_rns_bits(fast_cent_bits, || {
                    self.step_rhs.centrality_correction(
                        &self.step_lhs,
                        &self.variables,
                        &mut self.cones,
                        target,
                        target_mu,
                    )
                });
            }}
            let any_changed = !crate::mpi::all_succeeded(!changed);
            if !any_changed {
                return;
            }
            let corr_settings = self.effective_kkt_settings(state.last_rns_bits);
            let ok;
            timeit! {"corrector solve"; {
                ok = crate::algebra::with_rns_bits(state.last_rns_bits, || {
                    self.kktsystem.solve(
                        corrected,
                        &self.step_rhs,
                        &self.data,
                        &self.variables,
                        &mut self.cones,
                        StepDirection::Combined,
                        &corr_settings,
                    )
                });
            }}
            if !crate::mpi::all_succeeded(ok) {
                return;
            }
            if state.last_used_reduced && T::IS_MPFR {
                let finite = corrected.x.is_finite()
                    && corrected.s.is_finite()
                    && corrected.z.is_finite()
                    && corrected.τ.is_finite()
                    && corrected.κ.is_finite();
                if !crate::mpi::all_succeeded(finite) {
                    return;
                }
            }
            let (gain, mut α_new) = (α * (1.01).as_T(), T::zero());
            timeit! {"corrector step len"; {
                // Where a cheap admissibility test exists, a rejection
                // costs only that test.
                if self.variables.step_admits(
                    corrected, &mut self.cones, &self.settings, gain) != Some(false) {
                    α_new = self.variables.calc_step_length(
                        corrected,
                        &mut self.cones,
                        &self.settings,
                        StepDirection::Combined,
                    );
                }
            }}
            if α_new < gain {
                // Codex #10 §2.4 zero-solve weighted Gondzio fallback: when the full
                // corrector overshoots, test the damped blend `0.5 * D + 0.5 * D'`
                // (preserves exact linear feasibility RHS with zero extra KKT solves!).
                let half = (0.5).as_T();
                corrected.x.axpby(half, &self.step_lhs.x, half);
                corrected.s.axpby(half, &self.step_lhs.s, half);
                corrected.z.axpby(half, &self.step_lhs.z, half);
                corrected.τ = half * self.step_lhs.τ + half * corrected.τ;
                corrected.κ = half * self.step_lhs.κ + half * corrected.κ;
                let mut α_half = T::zero();
                timeit! {"corrector step len"; {
                    if self.variables.step_admits(
                        corrected, &mut self.cones, &self.settings, gain) != Some(false) {
                        α_half = self.variables.calc_step_length(
                            corrected,
                            &mut self.cones,
                            &self.settings,
                            StepDirection::Combined,
                        );
                    }
                }}
                if α_half < gain {
                    return;
                }
                self.step_lhs.copy_from(corrected);
                state.α = α_half;
                // Stop correcting after accepting the half-blend so `self.step_rhs`
                // (which holds the full unblended corrector RHS) is never reused inconsistently.
                break;
            }
            self.step_lhs.copy_from(corrected);
            state.α = α_new;
        }
    }

    fn refresh_residuals(&mut self, timers: &Timers) {
        let pool = self.cones.thread_pool();
        self.residuals
            .update_with_pool(&self.variables, &self.data, pool.clone());
        self.info.update_with_pool(
            &mut self.data,
            &self.variables,
            &self.residuals,
            timers,
            pool,
        );
    }

    /// Status refinement and solution extraction after the main loop.
    fn finish(&mut self, timers: &Timers, mut snapshot_id: Option<Identity>) {
        self.info
            .set_linear_solver_info(self.kktsystem.linear_solver_info());
        if self.info.status == SolverStatus::InsufficientProgress {
            // Rollback restored the iterate; recompute its residuals and
            // infeasibility products before the reduced convergence test.
            self.refresh_residuals(timers);
        }
        self.info.post_process(&self.settings);
        // Preserve the pre-unscale internal iterate for zero-disk warm starts
        // and write the final checkpoint if configured.
        self.step_lhs_cones_scaled = false;
        self.step_lhs_kkt_valid = false;
        if self.variables.τ > T::zero()
            && self.variables.κ > T::zero()
            && self.variables.τ.is_finite()
            && self.variables.κ.is_finite()
        {
            self.step_lhs.copy_from(&self.variables);
            self.step_lhs.fixed_tau = self.variables.fixed_tau;
            self.write_checkpoint(self.info.iterations, &mut snapshot_id, true);
            let id = *snapshot_id.get_or_insert_with(|| {
                self.data
                    .checkpoint_identity_with_pool(self.cones.thread_pool().as_deref())
            });
            self.last_iterate_meta = Some((self.info.iterations, id));
        }
        self.solution
            .post_process(&self.data, &mut self.variables, &self.info);
        if self.info.status == SolverStatus::Solved {
            let ok = if !self.data.equilibration.soc3_boosts.is_empty() {
                self.certify_boosted_solution(timers)
            } else {
                !self.data.has_audit_input() || self.check_unscaled_witness()
            };
            if !ok {
                self.info.status = SolverStatus::NumericalError;
                self.solution.status = SolverStatus::NumericalError;
            }
        }
        if self.info.status == SolverStatus::Solved {
            if let Some(pre) = &self.data.presolver {
                let err = pre.lifted_residual(&self.solution.x);
                self.info.res_primal = T::max(self.info.res_primal, err);
                self.solution.r_prim = self.info.res_primal;
                if err >= self.settings.tol_feas {
                    self.info.status = SolverStatus::NumericalError;
                    self.solution.status = SolverStatus::NumericalError;
                }
            }
        }
        crate::algebra::scratch::trim_all_caches(self.cones.thread_pool().as_deref());
    }

    fn complementarity_ok(&self, sz: T) -> bool {
        let mag = T::min(self.info.cost_primal.abs(), self.info.cost_dual.abs());
        if let Some((abs, rel)) = self.sampled_gap_limits {
            return sz.abs() < T::max(abs, mag * rel);
        }
        sz.abs() < self.settings.tol_gap_abs
            || sz.abs() / T::max(T::one(), mag) < self.settings.tol_gap_rel
    }

    /// Two opposite leading entries can round to equality while a
    /// transverse entry remains nonzero. One ulp on the leading entry
    /// can cost more than the entire gap. Keep the interior iterate for
    /// restarts. Try the inactive witness first, then the complementary
    /// axial rays if removing the whole multiplier breaks stationarity.
    fn certify_boosted_solution(&mut self, timers: &Timers) -> bool {
        let margin = |v: &[T]| T::dot_slices(&[v[0], -v[1], -v[2]], v);
        let mut collapsed = Vec::new();
        let mut valid = true;
        for boost in &self.data.equilibration.soc3_boosts {
            let rows = boost.r0..boost.r0 + 3;
            let s = &self.variables.s[rows.clone()];
            let z = &self.variables.z[rows.clone()];
            let slack = margin(s);
            valid &= s[0] >= T::zero() && slack >= T::zero() && slack.is_finite();
            let dual = margin(z);
            if z[0] >= T::zero() && dual >= T::zero() && dual.is_finite() {
                continue;
            }
            let old = &self.step_lhs.z[rows];
            if !(z[0] > T::zero()
                && z[boost.axis as usize] == if boost.sign_pos { -z[0] } else { z[0] }
                && z.is_finite()
                && dual < T::zero()
                && old[0] > T::zero()
                && margin(old) >= T::zero())
            {
                valid = false;
                break;
            }
            collapsed.push(*boost);
        }
        if !crate::mpi::all_succeeded(valid) {
            return false;
        }
        if crate::mpi::all_succeeded(collapsed.is_empty()) {
            return self.check_unscaled_witness();
        }
        for axial in [false, true] {
            self.variables.copy_from(&self.step_lhs);
            for b in &collapsed {
                let z = &mut self.variables.z[b.r0..b.r0 + 3];
                if axial {
                    z[3 - b.axis as usize] = T::zero();
                } else {
                    z.fill(T::zero());
                }
            }
            self.refresh_residuals(timers);
            self.variables.unscale(&self.data, false);
            if axial {
                // A boost leaves the axial rays invariant. Express them in
                // the original units: even a single outward ulp in s[0]
                // multiplied by z[0] can otherwise swamp complementarity.
                for b in &collapsed {
                    let s = &mut self.variables.s[b.r0..b.r0 + 3];
                    let axis = b.axis as usize;
                    s[axis] = if b.sign_pos { s[0] } else { -s[0] };
                    s[3 - axis] = T::zero();
                }
            }
            self.solution.lift_unscaled(&self.data, &self.variables);
            let ok = self.check_unscaled_witness();
            if crate::receipt::profile_requested() {
                eprintln!(
                    "Q3_RECOVERY blocks={} axial={axial} certified={ok}",
                    collapsed.len()
                );
            }
            if ok {
                return true;
            }
        }
        self.variables.copy_from(&self.step_lhs);
        self.refresh_residuals(timers);
        self.solution
            .post_process(&self.data, &mut self.variables, &self.info);
        false
    }

    fn check_unscaled_witness(&mut self) -> bool {
        let settings = &self.settings;
        let passes = |info: &DefaultInfo<T>| {
            info.is_solved(
                settings.tol_gap_abs,
                settings.tol_gap_rel,
                settings.tol_feas,
            )
        };
        let scaled_ok = passes(&self.info);
        let measured = if self.data.boost_input.is_some() {
            self.data.measure_boost_input(
                &self.variables.x,
                &self.variables.s,
                &self.variables.z,
                self.cones.thread_pool(),
                &mut self.info,
            )
        } else if let Some(raw) = self.data.audit_input() {
            let point = &self.solution;
            raw.measure_point(&point.x, &point.s, &point.z, &mut self.info)
        } else {
            return false;
        };
        self.solution.obj_val = self.info.cost_primal;
        self.solution.obj_val_dual = self.info.cost_dual;
        self.solution.r_prim = self.info.res_primal;
        self.solution.r_dual = self.info.res_dual;
        crate::mpi::all_succeeded(
            scaled_ok
                && measured
                && passes(&self.info)
                && self.complementarity_ok(self.solution.s.dot(&self.solution.z)),
        )
    }

    /// Find an initial condition.
    fn default_start(&mut self) {
        // For an unconstrained linear objective, K = 0 has no solution
        // for a nonzero cost RHS. Start with its exact recession ray so
        // the ordinary original-coordinate certificate can check it.
        if self.data.m == 0 && self.data.P.nnz() == 0 {
            self.variables.unit_initialization(&self.cones);
            let norm = self.data.q.norm_inf();
            if norm > T::zero() {
                for (x, &q) in self.variables.x.iter_mut().zip(&self.data.q) {
                    *x = -q / norm;
                }
            }
            return;
        }
        let mut dual_start = false;
        if self.cones.is_symmetric() {
            // set all scalings to identity (or zero for the zero cone)
            self.cones.set_identity_scaling();
            // Refactor under explicit full-precision RNS scope so concurrent reduced solvers
            // cannot leak their bit budget into initialization.
            let timer = crate::receipt::start();
            crate::algebra::with_rns_bits(None, || {
                self.kktsystem
                    .update(&self.data, &self.cones, &self.settings);
            });
            crate::receipt::finish("start.update", timer);
            // solve for primal/dual initial points via KKT
            let timer = crate::receipt::start();
            let ok = crate::algebra::with_rns_bits(None, || {
                self.kktsystem
                    .solve_initial_point(&mut self.variables, &self.data, &self.settings)
            });
            crate::receipt::finish("start.solve", timer);
            // An accepted KKT start whose slacks and duals are already
            // huge in equilibrated units leads a unit-τ solve into a τ
            // chase: start at the chase-restart scale instead. Raw
            // ‖s‖∞·‖z‖∞: gravity256 0.29, ising11 8.8e4, Λ19-rs 1.8e12
            // (converge from τ₀ = 1); Λ27-rs 6.4e17, Λ35-rs 1.1e24
            // (chase, restarted at iterations 68 and 82).
            if ok
                && self.settings.auto_start_scale
                && self.start_tau.is_none()
                && self.settings.initial_tau == T::one()
                && !self.has_restart()
            {
                self.start_tau = if self.variables.slack_dual_scale() > (CHASE_START_SCALE).as_T() {
                    Some(TauChase::restart_tau(T::one()))
                } else {
                    self.data.disc_start_tau(self.settings.tol_gap_rel)
                };
                // Keep the shifted KKT dual in its original scale.
                dual_start = self.start_tau.is_some();
            }
            // fix up (z,s) so that they are in the cone
            let timer = crate::receipt::start();
            self.variables.symmetric_initialization(&mut self.cones);
            crate::receipt::finish("start.shift", timer);
            // a failed or degenerate KKT initializer is not a valid
            // starting point; fall back to the unit interior point, at
            // the data's scale unless the caller chose τ₀
            if !ok {
                let restart = self.start_tau.is_some();
                if !restart
                    && self.settings.auto_initial_tau
                    && self.settings.initial_tau == T::one()
                {
                    let disc_gap = (self.settings.auto_start_scale && !self.has_restart())
                        .then_some(self.settings.tol_gap_rel);
                    let candidate = self.data.unit_start_tau(disc_gap);
                    if candidate < T::one() {
                        self.start_tau = Some(candidate);
                    }
                }
                // A rejected KKT start is degenerate in x (‖x‖∞ up to
                // 1e77), but its shifted dual is finite and near its
                // final scale: below τ₀ = 1, keep it and start only the
                // primal at unit slacks and x = 0 (Λ27: z/τ 1e10 at
                // iteration 1 otherwise, 1.4e5 at the solution). The
                // automatic τ₀ = 1/max d is at least the equilibration
                // bound (eps^(1/4) by default), so the two sides stay
                // well within the precision; a caller's τ₀ keeps the
                // unit start. A chase restart keeps it too when the
                // chased dual stayed within it (the side rule below):
                // otherwise the dual restarts at 1/τ₀ and spends ~150
                // iterations shrinking back (Λ35-s70 at 1024 bits:
                // dual objective −4e107 after the restart at 152).
                let chased_within = self
                    .chase_sides
                    .is_some_and(|(_, z)| z <= self.variables.slack_dual_norms().1);
                dual_start = (!restart || chased_within)
                    && self.settings.initial_tau == T::one()
                    && self.start_tau.is_some_and(|t| t < T::one())
                    && !self.has_restart()
                    && self.variables.unit_primal_initialization(&self.cones);
                if !dual_start {
                    self.variables.unit_initialization(&self.cones);
                }
            }
        } else {
            // Assigns unit (z,s) and zeros the primal variables
            self.variables.unit_initialization(&self.cones);
        }
        let tau = self.start_tau.unwrap_or(self.settings.initial_tau);
        // After a τ chase only the side that outgrew its start needs the
        // deep scale. The other keeps its unscaled start instead of
        // shrinking back from 1/τ₀ (Λ35-rs: the dual ends near 1e8, its
        // KKT start 4.6e9, the primal near 1e94).
        let keep = self
            .chase_sides
            .take()
            .and_then(|now| TauChase::kept_side(now, self.variables.slack_dual_norms()))
            .or(dual_start.then_some(true));
        if tau != T::one() {
            self.variables.set_initial_tau(tau);
            if let Some(dual) = keep.filter(|_| tau < T::one()) {
                self.variables.keep_start_side(dual);
                if self.settings.verbose {
                    let side = if dual { "dual" } else { "primal" };
                    let _ = writeln!(
                        self.info.print_target(),
                        "restart: {side} keeps its start scale"
                    );
                }
            }
        }
    }

    fn centering_parameter(&self, α: T) -> T {
        let remainder = T::one() - α;
        // Sampled feasibility systems have b = 0. Center a little more
        // strongly to avoid repeated short steps near a sampled PSD face.
        let mut σ =
            if T::IS_MPFR && self.data.sampled.is_some() && self.data.normb == Some(T::zero()) {
                remainder * remainder
            } else {
                T::powi(remainder, 3)
            };
        // A nearly tangent disc can limit the affine step for the whole
        // product. Avoid spending several correctors only re-centering.
        if self.data.has_wide_disc_boost() {
            σ = σ.min((0.04).as_T());
        }
        σ.max(self.settings.centering_floor)
    }

    fn get_step_length(&mut self, step_direction: StepDirection) -> T {
        //step length to stay within the cones
        if step_direction == StepDirection::Combined {
            self.variables
                .calc_kkt_step_length(&self.step_lhs, &mut self.cones, &self.settings)
        } else {
            self.variables.calc_step_length(
                &self.step_lhs,
                &mut self.cones,
                &self.settings,
                step_direction,
            )
        }
    }
}

#[cfg(test)]
fn sampled_test_problem(rhs: sdpx_arithmetic::Bits256) -> Solver<sdpx_arithmetic::Bits256> {
    use crate::solver::{DefaultSolver, SampledBlock, SupportedConeT::PSDTriangleConeT};
    use num_traits::{One, Zero};
    use sdpx_arithmetic::Bits256 as F;
    let (z, o) = (F::zero(), F::one());
    DefaultSolver::new_sampled(
        &CscMatrix::zeros((1, 1)),
        &[o],
        &CscMatrix::zeros((3, 1)),
        &[rhs, z, rhs],
        &[PSDTriangleConeT(2)],
        vec![SampledBlock {
            row_start: 0,
            column_start: 0,
            dim: 1,
            basis_rows: 2,
            basis_cols: 1,
            basis: vec![o, o],
            weights: vec![-o],
        }],
        DefaultSettings {
            verbose: false,
            presolve_enable: false,
            ..DefaultSettings::default()
        },
    )
    .unwrap()
}
