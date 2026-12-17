use super::qdldl::QDLDLDirectLDLSolver;
use crate::{
    algebra::{CscMatrix, FloatT, MatrixTriangle},
    solver::{kkt::direct::BoxedDirectLDLSolver, CoreSettings},
};
use sdpx_arithmetic::MpFloat;

/// The last argument is an AMD ordering of the same pattern computed earlier
/// in backend selection (`None` when none was needed).
type LDLConstructor<T> = fn(
    &CscMatrix<T>,
    &[i8],
    &CoreSettings<T>,
    Option<super::AmdOrdering>,
) -> BoxedDirectLDLSolver<T>;

/// Sparse numerical-provider selection, separate from scalar arithmetic.
/// Implementations select only backends that support their scalar type.
pub trait LDLConfiguration: Sized {
    fn get_ldlsolver_config(
        settings: &CoreSettings<Self>,
    ) -> (MatrixTriangle, LDLConstructor<Self>)
    where
        Self: FloatT;

    /// An implicit upper triangle is supported only by providers which
    /// factor and certify it without the CSC row indices.
    #[doc(hidden)]
    fn packed_schur_solver(
        _n: usize,
        _m: usize,
        _nnz_a: usize,
        _settings: &CoreSettings<Self>,
    ) -> Option<LDLConstructor<Self>>
    where
        Self: FloatT,
    {
        None
    }

    #[doc(hidden)]
    fn auto_ldlsolver(
        matrix: &CscMatrix<Self>,
        signs: &[i8],
        settings: &CoreSettings<Self>,
        amd: Option<super::AmdOrdering>,
    ) -> BoxedDirectLDLSolver<Self>
    where
        Self: FloatT;
}

impl LDLConfiguration for f64 {
    fn packed_schur_solver(
        n: usize,
        m: usize,
        nnz_a: usize,
        settings: &CoreSettings<Self>,
    ) -> Option<LDLConstructor<Self>> {
        use super::dense_block::DenseBlockSolver;
        if settings.direct_solve_method != "auto"
            || !DenseBlockSolver::implicit_fits(n, m, nnz_a, settings.max_threads as usize)
        {
            return None;
        }
        Some(|k, signs, settings, _| {
            let n = signs.iter().take_while(|&&s| s == 1).count();
            Box::new(DenseBlockSolver::from_upper(k, signs, settings, n, true))
        })
    }

    fn get_ldlsolver_config(
        settings: &CoreSettings<Self>,
    ) -> (MatrixTriangle, LDLConstructor<Self>) {
        match settings.direct_solve_method.as_str() {
            "auto" => (MatrixTriangle::Triu, |m, d, s, amd| {
                Self::auto_ldlsolver(m, d, s, amd)
            }),
            "qdldl" => (MatrixTriangle::Triu, |m, d, s, amd| {
                Box::new(QDLDLDirectLDLSolver::new(m, d, s, amd.map(|o| o.0)))
            }),
            method => panic!("LDL backend {method:?} is unavailable for f64"),
        }
    }

    fn auto_ldlsolver(
        matrix: &CscMatrix<Self>,
        signs: &[i8],
        settings: &CoreSettings<Self>,
        mut amd: Option<super::AmdOrdering>,
    ) -> BoxedDirectLDLSolver<Self> {
        use super::dense_block::DenseBlockSolver;
        let dense = DenseBlockSolver::eligible(matrix, signs, settings, &mut amd);
        // Don't even walk the graph of a packed leading clique when its
        // cube alone rules out the flipped orientation.
        let packed = dense.is_some_and(|n| {
            matrix.colptr[n] == n * (n + 1) / 2
                && 5 * (n as u128).pow(3) >= 3 * (matrix.n as u128).pow(3)
        });
        if !packed {
            if let Some(solver) = try_arrow(matrix, signs, settings, &mut amd, dense.is_some()) {
                return solver;
            }
        }
        if let Some(n) = dense {
            return Box::new(DenseBlockSolver::new(matrix, signs, settings, n));
        }
        Box::new(QDLDLDirectLDLSolver::new(
            matrix,
            signs,
            settings,
            amd.map(|o| o.0),
        ))
    }
}

/// Compare symbolic plans, then allocate only the winning orientation.
/// The flipped signs are moved into the solver. Its source negates K once.
fn try_arrow<T: FloatT>(
    matrix: &CscMatrix<T>,
    signs: &[i8],
    settings: &CoreSettings<T>,
    amd: &mut Option<super::AmdOrdering>,
    dense: bool,
) -> Option<BoxedDirectLDLSolver<T>> {
    use super::arrow::ArrowLDLSolver as Arrow;
    let mut plan = |s: &[i8]| {
        let known = amd.as_ref().map_or(0, |o| o.2.lnz);
        Arrow::plan(matrix, s, known, amd).filter(|p| !dense || p.beats_dense(matrix.n))
    };
    let positive = plan(signs);
    let flipped = signs
        .contains(&-1)
        .then(|| signs.iter().map(|&s| -s).collect::<Vec<_>>());
    let negative = flipped.as_deref().and_then(plan);
    if let Some(p) = negative.filter(|p| positive.as_ref().is_none_or(|q| p.work3 < q.work3)) {
        let inner = Arrow::from_plan(
            matrix,
            flipped.unwrap(),
            settings,
            p,
            amd.take().map(|o| o.0),
        );
        return Some(Box::new(inner.into_negated()));
    }
    let p = positive?;
    Some(Box::new(Arrow::from_plan(
        matrix,
        signs.to_vec(),
        settings,
        p,
        amd.take().map(|o| o.0),
    )))
}

impl<const N: usize> LDLConfiguration for MpFloat<N> {
    fn get_ldlsolver_config(
        settings: &CoreSettings<Self>,
    ) -> (MatrixTriangle, LDLConstructor<Self>) {
        match settings.direct_solve_method.as_str() {
            // "auto" promotes eligible quasidefinite systems to the dense
            // multi-leaf arrow factorization; "qdldl" pins the baseline.
            "auto" => (MatrixTriangle::Triu, |m, d, s, amd| {
                Self::auto_ldlsolver(m, d, s, amd)
            }),
            "qdldl" => (MatrixTriangle::Triu, |m, d, s, amd| {
                Box::new(QDLDLDirectLDLSolver::new(m, d, s, amd.map(|o| o.0)))
            }),
            method => panic!(
                "LDL backend {method:?} does not support {}-bit arithmetic",
                Self::PRECISION_BITS
            ),
        }
    }

    fn auto_ldlsolver(
        matrix: &CscMatrix<Self>,
        signs: &[i8],
        settings: &CoreSettings<Self>,
        mut amd: Option<super::AmdOrdering>,
    ) -> BoxedDirectLDLSolver<Self> {
        if let Some(solver) = try_arrow(matrix, signs, settings, &mut amd, false) {
            return solver;
        }
        // The arrow planner already retried the storage bound with AMD
        // fill when necessary. Reuse that ordering for all remaining paths.
        let info = &amd.get_or_insert_with(|| super::amd_order(matrix)).2;
        if crate::receipt::profile_requested() {
            eprintln!(
                "MP_LDL n={} lnz={} flops={:.3e}",
                matrix.n,
                info.lnz,
                (info.n_div + info.n_mult_subs_ldl) as f64
            );
        }
        // No arrow structure: promote to one pooled dense leaf when serial
        // QDLDL would cost more, then to an elimination-tree arrow (its trunk
        // as border), otherwise fall back to QDLDL.
        if let Some(solver) =
            super::arrow::ArrowLDLSolver::try_dense(matrix, signs, settings, &mut amd)
        {
            return Box::new(solver);
        }
        if let Some(solver) =
            super::arrow::ArrowLDLSolver::try_etree(matrix, signs, settings, &mut amd)
        {
            return Box::new(solver);
        }
        Box::new(QDLDLDirectLDLSolver::new(
            matrix,
            signs,
            settings,
            amd.map(|o| o.0),
        ))
    }
}
