//! HSD predictor/corrector loop, core settings, checkpoints, and callbacks.

pub mod callbacks;
pub(crate) mod checkpoint;
pub(crate) mod direction_precision;

mod homogenize;
mod settings;
mod solver;
pub use checkpoint::Checkpoint;
pub use direction_precision::{
    estimate_cholesky_factor_loss, measure_direction_bits, relative_rounding_floor,
    termwise_feasibility_ok, DirectionAccuracy, MIN_DIRECTION_BITS, TARGET_DIRECTION_BITS,
};
pub use settings::*;
pub use solver::*;
