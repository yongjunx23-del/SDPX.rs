pub mod arrow;
pub mod config;
pub(super) mod dense_block;
pub(super) use dense_block::may_pack_primal;
pub mod qdldl;

/// Shared threshold and replacement for Cholesky pivots and signed LDL diagonals.
fn pivot_rule<T: crate::algebra::FloatT>(
    settings: &crate::solver::CoreSettings<T>,
) -> Option<(T, T)> {
    settings.dynamic_regularization_enable.then_some((
        settings.dynamic_regularization_eps,
        settings.dynamic_regularization_delta,
    ))
}

/// AMD permutation, its inverse and the symbolic statistics of one KKT pattern.
pub(crate) type AmdOrdering = (Vec<usize>, Vec<usize>, amd::Info);

/// A shared layout can use a threaded factor when any rank has workers.
/// This choice never resizes the local pool or changes explicit widths.
fn factor_workers(requested: usize) -> usize {
    if requested == 0 {
        if let Some(w) = crate::mpi::World::get() {
            return w.plan_workers;
        }
    }
    crate::solver::core::worker_budget(requested)
}

/// A sparse factor that still needs half of the dense elimination's
/// arithmetic saves too little once several workers are available: the
/// pooled dense kernels use the whole pool, the sparse factors far less of it
/// (Ising 41/85-site condensed systems: faer ran 1.3 of 8 and 7.6 of 64
/// workers). A `serial` sparse factor (QDLDL at MPFR) loses once its
/// arithmetic exceeds the dense one spread over the pool. The ordering stays
/// with the caller for the sparse solver.
fn dense_factor<T: crate::algebra::FloatT>(
    k: &crate::algebra::CscMatrix<T>,
    settings: &crate::solver::CoreSettings<T>,
    amd: &mut Option<AmdOrdering>,
    serial: bool,
) -> bool {
    let workers = factor_workers(settings.max_threads as usize);
    let fill = k.colptr[k.n] as f64 / ((k.n as f64) * (k.n as f64 + 1.) / 2.);
    if workers < 2 || (!serial && fill < 0.1) {
        return false;
    }
    let info = &amd
        .get_or_insert_with(|| crate::qdldl::get_amd_ordering(k, 1.5))
        .2;
    // Multiply-subtract pairs, as the AMD statistics count them.
    let sparse = (info.n_div + info.n_mult_subs_ldl) as f64;
    let dense = (k.n as f64).powi(3) / 6.;
    if serial {
        sparse * workers as f64 >= dense
    } else {
        sparse >= 0.5 * dense
    }
}

pub(crate) fn amd_order<T>(KKT: &crate::algebra::CscMatrix<T>) -> AmdOrdering
where
    T: crate::algebra::FloatT,
{
    let amd_dense_scale = 1.5; // magic number from QDLDL
    let (perm, iperm, info) = crate::qdldl::get_amd_ordering(KKT, amd_dense_scale);
    (perm, iperm, info)
}
