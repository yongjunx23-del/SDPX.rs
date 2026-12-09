//! HSD predictor/corrector loop, core settings, checkpoints, and callbacks.

pub mod callbacks;
pub(crate) mod checkpoint;

mod homogenize;
mod settings;
mod solver;
pub use settings::*;
pub use solver::*;
