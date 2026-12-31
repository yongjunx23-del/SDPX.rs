use crate::{algebra::*, solver::core::SettingsError};

#[cfg(feature = "serde")]
use serde::{de::DeserializeOwned, Deserialize, Serialize};

#[cfg(feature = "serde")]
fn is_false(v: &bool) -> bool {
    !*v
}

#[cfg(feature = "serde")]
mod time_limit_serde {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(if v.is_infinite() && v.is_sign_positive() {
            f64::MAX
        } else {
            *v
        })
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        let v = f64::deserialize(d)?;
        Ok(if v == f64::MAX { f64::INFINITY } else { v })
    }
}

/// Error returned when [`DefaultSettingsBuilder::build`] fails validation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DefaultSettingsBuilderError {
    /// A configured field failed settings validation.
    #[error("{0}")]
    ValidationError(String),
}

macro_rules! define_default_settings {
    (
        $(
            $(#[doc = $doc:expr])*
            $(#[serde($($wire:tt)*)])?
            pub $field:ident : $ty:ty = $default:expr
        ),* $(,)?
    ) => {
        /// Settings for the SDPX interior-point solver.
        #[derive(Debug, Clone)]
        #[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
        #[cfg_attr(feature = "serde", serde(bound = "T: Serialize + DeserializeOwned"))]
        #[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
        pub struct DefaultSettings<T: FloatT> {
            $(
                $(#[doc = $doc])*
                $(#[cfg_attr(feature = "serde", serde($($wire)*))])?
                pub $field: $ty,
            )*
        }

        /// Builder for [`DefaultSettings`].
        #[derive(Debug, Clone)]
        pub struct DefaultSettingsBuilder<T: FloatT> {
            $(
                $(#[doc = $doc])*
                pub $field: Option<$ty>,
            )*
        }

        impl<T: FloatT> Default for DefaultSettingsBuilder<T> {
            fn default() -> Self {
                Self {
                    $(
                        $field: None,
                    )*
                }
            }
        }

        impl<T: FloatT> DefaultSettingsBuilder<T> {
            $(
                $(#[doc = $doc])*
                pub fn $field(&mut self, value: $ty) -> &mut Self {
                    self.$field = Some(value);
                    self
                }
            )*

            /// Validate configured fields and build [`DefaultSettings`], filling
            /// any unset fields with their precision-appropriate defaults.
            pub fn build(&self) -> Result<DefaultSettings<T>, DefaultSettingsBuilderError> {
                self.validate()?;
                Ok(DefaultSettings {
                    $(
                        $field: match &self.$field {
                            Some(value) => value.clone(),
                            None => $default,
                        },
                    )*
                })
            }
        }

        impl<T: FloatT> Default for DefaultSettings<T> {
            fn default() -> Self {
                Self {
                    $(
                        $field: $default,
                    )*
                }
            }
        }
    };
}

define_default_settings! {
    ///maximum number of iterations
    pub max_iter: u32 = 200,

    /// Limit on extra Gondzio centrality corrections per Newton step.
    /// None selects the budget from the condensed system. Zero disables them.
    // Omit automatic mode so existing strict readers can reuse default settings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_centrality_correctors: Option<u32> = None,

    ///maximum run time (seconds)
    #[serde(with = "time_limit_serde")]
    pub time_limit: f64 = f64::INFINITY,

    ///verbose printing
    pub verbose: bool = true,

    ///maximum interior point step length
    pub max_step_fraction: T = (0.99).as_T(),

    ///lower bound on the centering parameter σ = (1-α_aff)³; 0 keeps the
    ///pure Mehrotra rule (SDPA/SDPB use a fixed 0.1 once feasible)
    pub centering_floor: T = T::zero(),

    ///starting τ of the homogeneous embedding, with κ = 1/τ so that τκ = 1.
    ///τ₀ plays the role of SDPA's/SDPB's initial matrix scale 1/τ₀ (SDPB's
    ///default 1e20): when the solution is large in the equilibrated units, a
    ///unit start spends many iterations driving τ down (Λ27 spins 0–50: 451
    ///iterations at 1, 295 at 1e-20, 181 at 1e-30) while a small solution
    ///pays for a large start (ising11: 52 at 1, 77 at 1e-20). A solve from
    ///τ₀ < 1 that stops on insufficient progress or a numerical error
    ///restarts with τ₀ 1e10 times larger, up to the unit start.
    pub initial_tau: T = T::one(),

    ///restart once when a first attempt from τ₀ ≥ 1e-10 chases τ: τ fell
    ///below 1e-2·τ₀ and, since the relative gap last improved tenfold, μ
    ///fell by 1e4, or over the last 6 iterations μ fell 30-fold while the
    ///gap fell less than half as many decades and either τ is below
    ///1e-2·τ₀ or τ fell fourfold with ‖s‖∞ and ‖z‖∞ within 1.5× (the
    ///iterate moving out along a ray). The restart uses
    ///τ₀ = min(τ, eps^(1/8)) (Λ27: 451
    ///iterations from 1, 181 from 1e-30). On by default for wide types: it
    ///only acts on a unit start, i.e. an accepted KKT start (SDPB 3.1
    ///resampled Ising inputs: Λ27-rs 345 → 230 iterations with the former
    ///1e10 trigger; ising11, Λ19-rs and gravity256 unchanged). Binary64
    ///keeps it off. Before the data-scaled τ₀ rule, Λ19 showed the signature
    ///at iteration 71 and lost 45 iterations to the restart (2026-10-08).
    ///For strongly boosted affine discs, also scale the primal KKT start
    ///by a bounded power of two derived from the requested relative gap.
    pub auto_start_scale: bool = !is_primitive::<T>(),

    ///enter a fixed-τ end phase once the embedding has settled on τ > 0
    ///(τ within 10% over 10 iterates, gap ≤ 1e-8, steps ≥ 0.8): later
    ///directions keep Δτ = Δκ = 0, μ counts the cones only, and the constant
    ///right-hand side is no longer solved. Termination tests are unchanged.
    ///Single-process solver only. Λ19/s50/Λ27/ising11 at 768/512 bits:
    ///−14%/−10%/−4%/−6% time, same points (2026-10-09 journal). Off by
    ///default in binary64: the Float64 scoreboard gains nothing (43/44 cases
    ///identical) and SDP_arch0 drops from Solved/22 to AlmostSolved/23.
    pub fixed_tau_phase: bool = !is_primitive::<T>(),

    ///when the KKT initial point is rejected and the unit start is used, and
    ///`initial_tau` is left at 1, start from τ₀ = min(1, 1/max d) with d
    ///the column equilibration scales. The unit start carries no scale of
    ///its own; the accepted KKT start (ising11, binary64 SDPs) is unchanged.
    pub auto_initial_tau: bool = true,

    ///absolute duality gap tolerance
    pub tol_gap_abs: T = accuracy_default::<T>(1e-8),

    ///relative duality gap tolerance
    pub tol_gap_rel: T = accuracy_default::<T>(1e-8),

    ///feasibility check tolerance (primal and dual)
    pub tol_feas: T = accuracy_default::<T>(1e-8),

    /// Sampled (SDPB) problems only: stop with `DualFeasible` once the dual
    /// iterate passes an SDPB-style jump test. The functional y is kept, each
    /// Gram matrix gets the smallest correction that satisfies the dual
    /// equalities exactly, and the corrected matrices must be positive
    /// definite (Cholesky at working precision). This certifies c - B y as a
    /// sum of squares, i.e. an excluded point in a feasibility scan. The test
    /// runs once both residuals are below sqrt(tol_feas) (or, with
    /// `feasibility_jump`, once `res_dual` is small with throttled retries).
    pub find_dual_feasible: bool = false,

    /// Opt-in approximate infeasibility ray early-exit for conic feasibility
    /// problems (`P = 0`): once `κ/τ > 1e4` and strictly increasing (after at
    /// least 2 accepted IPM steps in the current attempt with valid cone
    /// scaling) and an exact-accumulated audit confirms the homogeneous Farkas
    /// ray (`DualInfeasible` or `PrimalInfeasible`) meets `tol_infeas_abs`
    /// margin and `cert_ratio < min(tol_feas, 1e-8)` (certifying no feasible
    /// point of norm `<= 1 / ray_tol` exists), stop immediately instead of
    /// extrapolating `κ/τ` to `1000 / tol_ktratio`. When combined with
    /// `find_dual_feasible`, also permits `dual_jump` once `res_dual` is small
    /// (with throttled retries) without waiting for `res_primal`.
    #[serde(skip_serializing_if = "is_false")]
    pub feasibility_jump: bool = false,

    ///absolute infeasibility tolerance (primal and dual)
    pub tol_infeas_abs: T = accuracy_default::<T>(1e-8),

    ///relative infeasibility tolerance (primal and dual)
    pub tol_infeas_rel: T = accuracy_default::<T>(1e-8),

    ///κ/τ tolerance
    pub tol_ktratio: T = accuracy_default::<T>(1e-6),

    ///reduced absolute duality gap tolerance
    // NB: reduced_tol_infeas_abs is *smaller* when relaxed, since
    // we are checking that we are this far into the interior of
    // an inequality when checking.   Smaller for this value means
    // "less margin required"
    pub reduced_tol_gap_abs: T = reduced_accuracy_default::<T>(5e-5),

    ///reduced relative duality gap tolerance
    pub reduced_tol_gap_rel: T = reduced_accuracy_default::<T>(5e-5),

    ///reduced feasibility check tolerance (primal and dual)
    pub reduced_tol_feas: T = reduced_accuracy_default::<T>(1e-4),

    ///reduced absolute infeasibility tolerance (primal and dual)
    pub reduced_tol_infeas_abs: T = reduced_margin_default::<T>(5e-12),

    ///reduced relative infeasibility tolerance (primal and dual)
    pub reduced_tol_infeas_rel: T = reduced_accuracy_default::<T>(5e-5),

    ///reduced κ/τ tolerance
    pub reduced_tol_ktratio: T = reduced_accuracy_default::<T>(1e-4),

    ///enable data equilibration pre-scaling
    pub equilibrate_enable: bool = true,

    /// maximum equilibration scaling iterations
    pub equilibrate_max_iter: u32 = 10,

    ///minimum equilibration scaling allowed
    pub equilibrate_min_scaling: T = equilibrate_bound_default::<T>(1e-4, false),

    ///maximum equilibration scaling allowed
    pub equilibrate_max_scaling: T = equilibrate_bound_default::<T>(1e+4, true),

    ///line search backtracking
    pub linesearch_backtrack_step: T = (0.8).as_T(),

    ///backtracking floor for operator relative entropy cones;
    ///only a zero step ends the solve
    pub min_terminate_step_length: T = step_floor_default(1e-4),

    ///maximum worker budget for cone phases and multithreaded KKT solvers
    ///0 uses available CPUs, capped by a positive RAYON_NUM_THREADS limit
    pub max_threads: u32 = 0,

    ///direct linear solver method(e.g. "qdldl", "auto")
    pub direct_solve_method: String = "auto".to_string(),

    ///KKT formulation: structural automatic selection, augmented, or condensed
    pub kkt_form: String = "auto".to_string(),

    ///enable KKT static regularization
    pub static_regularization_enable: bool = true,

    ///KKT static regularization parameter (MPFR: none; see `static_shift_default`)
    pub static_regularization_constant: T = static_shift_default::<T>(1e-8),

    ///additional regularization parameter w.r.t. the maximum abs diagonal term
    pub static_regularization_proportional: T = if is_primitive::<T>() { T::epsilon() * T::epsilon() } else { T::zero() },

    ///enable KKT dynamic regularization (immutable after setup; MPFR: off)
    pub dynamic_regularization_enable: bool = is_primitive::<T>(),

    ///KKT dynamic regularization threshold (immutable after setup)
    pub dynamic_regularization_eps: T = regularization_default::<T>(1e-13),

    ///KKT dynamic regularization shift (immutable after setup)
    pub dynamic_regularization_delta: T = linear_default::<T>(2e-7),

    ///KKT direct solve with iterative refinement
    pub iterative_refinement_enable: bool = true,

    ///iterative refinement relative tolerance
    pub iterative_refinement_reltol: T = linear_default::<T>(1e-13),

    ///iterative refinement absolute tolerance
    pub iterative_refinement_abstol: T = linear_default::<T>(1e-12),

    ///iterative refinement maximum iterations
    pub iterative_refinement_max_iter: u32 = 10,

    ///iterative refinement stalling tolerance
    pub iterative_refinement_stop_ratio: T = (5.0).as_T(),

    ///refine with restarted GMRES preconditioned by the factorization
    ///(GMRES-IR) instead of stationary refinement. Each inner step costs one
    ///factor solve and one exact product, like a stationary step, but removes
    ///the few slowly contracting error directions of a nearly singular KKT
    ///in a few steps. Steps count against `iterative_refinement_max_iter`.
    pub iterative_refinement_gmres: bool = false,

    ///enable presolve constraint reduction
    pub presolve_enable: bool = true,

    ///explicitly drop structural zeros from sparse data inputs
    ///Caution: this will disable parametric updating functionality
    ///See also ['dropzeros'][crate::algebra::CscMatrix::dropzeros]
    ///for dropping structural zeros before passing to the solver
    pub input_sparse_dropzeros: bool = false,

    /// Search-direction precision policy (SDPB `experimental-cpu` `cpu-07`):
    /// `"full"` (default, exact working precision) or `"reduced"` (adaptive
    /// reduced RNS bit budget for KKT factorization/solves while keeping
    /// iterates, residuals, and termination checks at full precision, with
    /// automatic full-precision retry whenever `direction_bits < 24`).
    #[serde(default = "default_search_direction_precision")]
    pub search_direction_precision: String = "full".to_string(),
}

#[cfg(feature = "serde")]
fn default_search_direction_precision() -> String {
    "full".to_string()
}

// Same precision policy as SDPX.jl/src/settings.jl. Primitive defaults retain
// the upstream values; MPFR defaults use the scalar's own epsilon, with the
// reduced family kept strictly looser than the strict one (see
// `reduced_accuracy_default` and `reduced_margin_default`).
#[inline(always)]
fn is_primitive<T: FloatT>() -> bool {
    !T::IS_MPFR
}
fn accuracy_default<T: FloatT>(primitive: f64) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else {
        T::epsilon().sqrt()
    }
}
/// Reduced ("almost") counterpart of [`accuracy_default`].
///
/// Primitive types keep upstream Clarabel's reduced values. MPFR cannot reuse
/// `accuracy_default` here: it returns `sqrt(eps)` for *every* non-primitive
/// type, so a reduced tolerance built from it is bit-identical to the strict
/// one and `check_convergence_almost` can never admit a point that the strict
/// gate already rejected, leaving the almost-statuses unreachable above 53
/// bits. `eps^(1/4)` is exactly one half-order looser than the strict
/// `eps^(1/2)`, and still far tighter than any binary64 tolerance.
/// Cumulative Ruiz scaling bound. Binary64 keeps upstream's `1e-4`, which is
/// about `eps^(1/4)`; MPFR uses the same rule at its own precision. Bootstrap
/// inputs have column scales spread over 1e80+, and a 1e4 cap leaves the
/// solution that badly scaled, so every residual carries eps·|K||x| error
/// and refinement stalls (Λ19 spins 0–50 stopped at gap 1e-28 at 768 bits).
fn equilibrate_bound_default<T: FloatT>(primitive: f64, upper: bool) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else if upper {
        T::epsilon().sqrt().sqrt().recip()
    } else {
        T::epsilon().sqrt().sqrt()
    }
}

/// Backtracking floor of operator relative entropy cone step searches. Binary64 keeps
/// upstream's `1e-4`, about `eps^(1/4)`; MPFR uses the same rule at its own
/// precision. A fixed `1e-4` turns any shorter feasible step into a zero step,
/// which ends the solve, although high precision resolves far shorter steps.
fn step_floor_default<T: FloatT>(primitive: f64) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else {
        T::epsilon().sqrt().sqrt()
    }
}

fn reduced_accuracy_default<T: FloatT>(primitive: f64) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else {
        T::epsilon().sqrt().sqrt()
    }
}
/// Reduced infeasibility *margin* default.
///
/// The infeasibility trigger keeps upstream's direction: a relaxed margin is
/// *smaller* than the strict one (`5e-12 < 1e-8` in binary64), because the test
/// asks how far inside the interior the iterate is. MPFR therefore uses
/// `eps^(3/4)`, one half-order below the strict `eps^(1/2)`.
fn reduced_margin_default<T: FloatT>(primitive: f64) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else {
        let root = T::epsilon().sqrt();
        root * root.sqrt()
    }
}
fn linear_default<T: FloatT>(primitive: f64) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else {
        let root = T::epsilon().sqrt();
        root * root.sqrt()
    }
}

/// MPFR KKT regularization: none by default, as SDPB 2+ (no static shift, no
/// pivot replacement; precision carries the factorization). A factorization
/// that actually fails escalates from `eps^(15/16)` (see the direct solver).
/// Λ35 at 768 bits: the former `eps^(15/16)` shift with `eps^(3/4)` pivot
/// replacement stalled at 1.5e-26 objective error (InsufficientProgress at
/// 887); without both it is Solved in 691 iterations (task 17). Binary64
/// keeps upstream's values.
fn static_shift_default<T: FloatT>(primitive: f64) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else {
        T::zero()
    }
}

/// `eps^(15/16)` in MPFR: the dynamic pivot threshold (used only when dynamic
/// regularization is enabled explicitly) and the first escalation shift.
pub(crate) fn regularization_default<T: FloatT>(primitive: f64) -> T {
    if is_primitive::<T>() {
        primitive.as_T()
    } else {
        let quarter = T::epsilon().sqrt().sqrt();
        let sixteenth = quarter.sqrt().sqrt();
        T::epsilon() / sixteenth
    }
}

macro_rules! check_immutable_setting {
    ($self:expr, $prev:expr, $field:ident) => {
        if $self.$field != $prev.$field {
            return Err(SettingsError::ImmutableSetting(stringify!($field)));
        }
    };
}

impl<T> DefaultSettings<T>
where
    T: FloatT,
{
    /// Check option names and numerical values required for safe control flow.
    pub fn validate(&self) -> Result<(), SettingsError> {
        //check that the choice of LDL solver (string) is valid
        validate_direct_solve_method(&self.direct_solve_method)?;
        validate_kkt_form(&self.kkt_form)?;
        validate_search_direction_precision(&self.search_direction_precision)?;
        validate_linesearch_backtrack_step(self.linesearch_backtrack_step)?;
        if !(self.centering_floor >= T::zero() && self.centering_floor < T::one()) {
            return Err(SettingsError::BadFieldValue("centering_floor"));
        }
        if !(self.initial_tau.is_finite()
            && self.initial_tau > T::zero()
            && self.initial_tau <= T::one())
        {
            return Err(SettingsError::BadFieldValue("initial_tau"));
        }

        Ok(())
    }

    /// check that a settings object is valid as an updated collection
    /// of settings for a solver that has already been initialized.   This
    /// should reject changed to parameters that are only applicable during
    /// solver initialization.  Calls `validate()` internally to check
    /// that values are also legal.
    pub fn validate_as_update(&self, prev: &Self) -> Result<(), SettingsError> {
        self.validate()?;

        check_immutable_setting!(self, prev, equilibrate_enable);
        check_immutable_setting!(self, prev, equilibrate_max_iter);
        check_immutable_setting!(self, prev, equilibrate_min_scaling);
        check_immutable_setting!(self, prev, equilibrate_max_scaling);
        check_immutable_setting!(self, prev, max_threads);
        check_immutable_setting!(self, prev, direct_solve_method);
        check_immutable_setting!(self, prev, kkt_form);
        check_immutable_setting!(self, prev, dynamic_regularization_enable);
        check_immutable_setting!(self, prev, dynamic_regularization_eps);
        check_immutable_setting!(self, prev, dynamic_regularization_delta);
        check_immutable_setting!(self, prev, presolve_enable);
        check_immutable_setting!(self, prev, input_sparse_dropzeros);
        check_immutable_setting!(self, prev, find_dual_feasible);

        Ok(())
    }
}

// pre build checker (for auto-validation when using the builder)

impl From<SettingsError> for DefaultSettingsBuilderError {
    fn from(e: SettingsError) -> Self {
        DefaultSettingsBuilderError::ValidationError(e.to_string())
    }
}

/// Automatic pre-build settings validation
impl<T> DefaultSettingsBuilder<T>
where
    T: FloatT,
{
    /// check that all specified builder fields are valid
    pub fn validate(&self) -> Result<(), SettingsError> {
        if let Some(ref direct_solve_method) = self.direct_solve_method {
            validate_direct_solve_method(direct_solve_method)?;
        }
        if let Some(ref kkt_form) = self.kkt_form {
            validate_kkt_form(kkt_form)?;
        }
        if let Some(ref sdp_mode) = self.search_direction_precision {
            validate_search_direction_precision(sdp_mode)?;
        }
        if let Some(step) = self.linesearch_backtrack_step {
            validate_linesearch_backtrack_step(step)?;
        }
        if let Some(floor) = self.centering_floor {
            if !(floor >= T::zero() && floor < T::one()) {
                return Err(SettingsError::BadFieldValue("centering_floor"));
            }
        }
        if let Some(tau) = self.initial_tau {
            if !(tau.is_finite() && tau > T::zero() && tau <= T::one()) {
                return Err(SettingsError::BadFieldValue("initial_tau"));
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------
// individual validation functions go here
// ---------------------------------------------------------

fn validate_linesearch_backtrack_step<T: FloatT>(step: T) -> Result<(), SettingsError> {
    if !step.is_finite() || step <= T::zero() || step >= T::one() {
        return Err(SettingsError::BadFieldValue("linesearch_backtrack_step"));
    }
    Ok(())
}

fn validate_kkt_form(form: &str) -> Result<(), SettingsError> {
    match form {
        "auto" | "augmented" | "condensed" => Ok(()),
        _ => Err(SettingsError::BadFieldValue("kkt_form")),
    }
}

fn validate_search_direction_precision(mode: &str) -> Result<(), SettingsError> {
    match mode {
        "full" | "reduced" => Ok(()),
        _ => Err(SettingsError::BadFieldValue("search_direction_precision")),
    }
}

fn validate_direct_solve_method(direct_solve_method: &str) -> Result<(), SettingsError> {
    match direct_solve_method {
        "auto" => Ok(()),
        "qdldl" => Ok(()),
        _ => Err(SettingsError::BadFieldValue("direct_solve_method")),
    }
}

