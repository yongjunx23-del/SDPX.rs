// Public HSD fields τ and κ use the notation of the solver.
#![allow(mixed_script_confusables)]

mod api_dimension_checks;
mod basic_eq_constrained;
mod basic_lp;
mod basic_qp;
mod basic_sdp;
mod basic_socp;
mod basic_unconstrained;
mod binary_format;
mod callbacks;
mod checkpoint;
mod data_updating;
mod direction_checks;
mod equilibration_bounds;
mod json_io;
mod mpfr_dense;
mod mpfr_gemm_syrk;
mod mpfr_parallel;
mod mpfr_workspace;
mod native_input;
mod oprelentr_limit;
mod pmp_solve;
mod presolve;
mod print_streams;
mod rns_scaling;
mod sampled_integration;
mod sampled_solver;
mod start_scale;
