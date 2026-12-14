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
        // The dense test may order the pattern; the sparse solver
        // then reuses that ordering.
        if let Some(solver) =
            super::dense_block::DenseBlockSolver::try_new(matrix, signs, settings, &mut amd)
                .map(|s| Box::new(s) as BoxedDirectLDLSolver<f64>)
                .or_else(|| {
                    let known = amd.as_ref().map_or(0, |(_, _, info)| info.lnz);
                    let perm = amd.as_ref().map(|(p, _, _)| p);
                    try_arrow(matrix, signs, settings, known, perm)
                })
        {
            return solver;
        }
        Box::new(QDLDLDirectLDLSolver::new(
            matrix,
            signs,
            settings,
            amd.map(|o| o.0),
        ))
    }
}

/// Select the lower-work orientation of `ArrowLDLSolver` (positive vs negated),
/// always falling back to the alternate orientation if the preferred one is rejected.
fn try_arrow<T: FloatT>(
    matrix: &CscMatrix<T>,
    signs: &[i8],
    settings: &CoreSettings<T>,
    ldl_nnz: usize,
    perm: Option<&Vec<usize>>,
) -> Option<BoxedDirectLDLSolver<T>> {
    use super::arrow::ArrowLDLSolver as Arrow;
    let flipped: Vec<i8> = signs.iter().map(|&s| -s).collect();
    let negated_first = Arrow::work(matrix, &flipped, ldl_nnz)
        .is_some_and(|w| Arrow::work(matrix, signs, ldl_nnz).is_none_or(|p| w < p));
    let negated = || {
        Arrow::try_negated(matrix, signs, settings, perm.cloned(), ldl_nnz)
            .map(|a| Box::new(a) as BoxedDirectLDLSolver<T>)
    };
    let positive = || {
        Arrow::try_new(matrix, signs, settings, ldl_nnz)
            .map(|a| Box::new(a) as BoxedDirectLDLSolver<T>)
    };
    if negated_first {
        negated().or_else(positive)
    } else {
        positive().or_else(negated)
    }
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
        amd: Option<super::AmdOrdering>,
    ) -> BoxedDirectLDLSolver<Self> {
        let arrow = |ldl_nnz: usize, perm: Option<&Vec<usize>>| {
            try_arrow(matrix, signs, settings, ldl_nnz, perm)
        };
        let ordered = amd.is_some();
        let known = amd.as_ref().map_or(0, |(_, _, info)| info.lnz);
        if let Some(solver) = arrow(known, amd.as_ref().map(|(perm, _, _)| perm)) {
            return solver;
        }
        // No arrow fits the stored KKT's storage bound: QDLDL's own AMD
        // ordering, which the QDLDL fallback needs anyway, gives its factor
        // size for a second storage test.
        let ordering = amd.unwrap_or_else(|| crate::qdldl::get_amd_ordering(matrix, 1.5));
        let info = &ordering.2;
        if crate::receipt::profile_requested() {
            eprintln!(
                "MP_LDL n={} lnz={} flops={:.3e}",
                matrix.n,
                info.lnz,
                (info.n_div + info.n_mult_subs_ldl) as f64
            );
        }
        if !ordered {
            if let Some(solver) = arrow(info.lnz, Some(&ordering.0)) {
                return solver;
            }
        }
        // No arrow structure: promote to one pooled dense leaf when serial
        // QDLDL would cost more, then to an elimination-tree arrow (its trunk
        // as border), otherwise fall back to QDLDL.
        let mut amd = Some(ordering);
        if let Some(solver) =
            super::arrow::ArrowLDLSolver::try_dense(matrix, signs, settings, &mut amd)
        {
            return Box::new(solver);
        }
        if let Some(solver) = amd
            .as_ref()
            .and_then(|o| super::arrow::ArrowLDLSolver::try_etree(matrix, signs, settings, o))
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
