//! SDPX solver: unified single-node/MPI HSD predictor/corrector solver and sampled operators.

pub(crate) mod cones;
pub(crate) mod core;
pub mod default;
pub mod first_order;
#[cfg(not(test))]
mod frontend;
pub(crate) mod kkt;
pub mod sampled;

pub use crate::solver::cones::{SupportedConeT, SupportedConeT::*};
pub use crate::solver::core::CoreSettings;
#[cfg(feature = "serde")]
pub use crate::solver::core::SolverJSONReadWrite;
pub use crate::solver::core::{Checkpoint, IPSolver, SolverStatus};
#[cfg(not(test))]
#[doc(hidden)]
pub use crate::solver::frontend::PrecompiledSolver;
pub use crate::solver::kkt::LinearSolverInfo;

pub use crate::solver::default::*;
pub use crate::solver::first_order::*;
pub use crate::solver::sampled::*;
