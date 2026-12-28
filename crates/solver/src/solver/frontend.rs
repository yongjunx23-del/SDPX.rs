//! Pre-monomorphized solver entry points for the compiled frontend precisions.
//!
//! Instantiating `DefaultSolver<T>` once inside `sdpx-solver` lets both the
//! `sdpx` CLI binary and the `sdpx-ffi` C ABI library link against the same
//! codegenned solver instances instead of compiling the generic solver twice
//! per precision.
#![allow(missing_docs)]

use crate::algebra::{CscMatrix, FloatT};
use crate::solver::{
    BinaryProblem, DataUpdateError, DefaultSettings, DefaultSolver, IPSolver, SampledBlock,
    SolverError, SupportedConeT,
};

#[cfg(feature = "serde")]
use crate::solver::JsonProblem;

/// Precompiled frontend entry points for a compiled precision `Self`.
#[doc(hidden)]
pub trait PrecompiledSolver: FloatT {
    fn precompiled_new_sampled(
        p: &CscMatrix<Self>,
        q: &[Self],
        a: &CscMatrix<Self>,
        b: &[Self],
        cones: &[SupportedConeT],
        blocks: Vec<SampledBlock<Self>>,
        settings: DefaultSettings<Self>,
    ) -> Result<DefaultSolver<Self>, SolverError>;

    fn precompiled_solve(solver: &mut DefaultSolver<Self>);

    fn precompiled_update_q(
        solver: &mut DefaultSolver<Self>,
        q: &[Self],
    ) -> Result<(), DataUpdateError>;

    fn precompiled_update_b(
        solver: &mut DefaultSolver<Self>,
        b: &[Self],
    ) -> Result<(), DataUpdateError>;

    fn precompiled_update_q_and_b(
        solver: &mut DefaultSolver<Self>,
        q: &[Self],
        b: &[Self],
    ) -> Result<(), DataUpdateError>;

    fn precompiled_binary_into_solver(
        problem: BinaryProblem<Self>,
        settings: DefaultSettings<Self>,
    ) -> Result<DefaultSolver<Self>, SolverError>;

    #[cfg(feature = "serde")]
    fn precompiled_into_solver(
        problem: JsonProblem<Self>,
    ) -> Result<DefaultSolver<Self>, SolverError>;
}

macro_rules! impl_precompiled_solver {
    ([] $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        $(
            // Separate module per precision so rustc distributes each
            // precision's monomorphization root graph across distinct CGUs.
            #[allow(non_snake_case)]
            mod $variant {
                use super::*;

                impl PrecompiledSolver for $scalar {
                    #[inline(never)]
                    fn precompiled_new_sampled(
                        p: &CscMatrix<Self>,
                        q: &[Self],
                        a: &CscMatrix<Self>,
                        b: &[Self],
                        cones: &[SupportedConeT],
                        blocks: Vec<SampledBlock<Self>>,
                        settings: DefaultSettings<Self>,
                    ) -> Result<DefaultSolver<Self>, SolverError> {
                        if blocks.is_empty() {
                            DefaultSolver::new(p, q, a, b, cones, settings)
                        } else {
                            DefaultSolver::new_sampled(p, q, a, b, cones, blocks, settings)
                        }
                    }

                    #[inline(never)]
                    fn precompiled_solve(solver: &mut DefaultSolver<Self>) {
                        solver.solve();
                    }

                    #[inline(never)]
                    fn precompiled_update_q(
                        solver: &mut DefaultSolver<Self>,
                        q: &[Self],
                    ) -> Result<(), DataUpdateError> {
                        solver.update_q(q)
                    }

                    #[inline(never)]
                    fn precompiled_update_b(
                        solver: &mut DefaultSolver<Self>,
                        b: &[Self],
                    ) -> Result<(), DataUpdateError> {
                        solver.update_b(b)
                    }

                    #[inline(never)]
                    fn precompiled_update_q_and_b(
                        solver: &mut DefaultSolver<Self>,
                        q: &[Self],
                        b: &[Self],
                    ) -> Result<(), DataUpdateError> {
                        solver.update_q_and_b(q, b)
                    }

                    #[inline(never)]
                    fn precompiled_binary_into_solver(
                        problem: BinaryProblem<Self>,
                        settings: DefaultSettings<Self>,
                    ) -> Result<DefaultSolver<Self>, SolverError> {
                        problem.into_solver_with_settings(settings)
                    }

                    #[cfg(feature = "serde")]
                    #[inline(never)]
                    fn precompiled_into_solver(
                        problem: JsonProblem<Self>,
                    ) -> Result<DefaultSolver<Self>, SolverError> {
                        problem.into_solver()
                    }
                }
            }
        )*
    };
}

sdpx_arithmetic::with_frontend_precisions!(impl_precompiled_solver);
