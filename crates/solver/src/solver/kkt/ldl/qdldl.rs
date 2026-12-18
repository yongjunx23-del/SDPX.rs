#![allow(non_snake_case)]
use crate::algebra::*;
use crate::qdldl::*;
use crate::solver::core::CoreSettings;
use crate::solver::kkt::direct::DirectLDLSolver;
use crate::solver::kkt::HasLinearSolverInfo;
use crate::solver::kkt::LinearSolverInfo;

pub struct QDLDLDirectLDLSolver<T> {
    //KKT matrix and its QDLDL factorization
    factors: QDLDLFactorisation<T>,
}

impl<T> QDLDLDirectLDLSolver<T>
where
    T: FloatT,
{
    pub fn new(
        KKT: &CscMatrix<T>,
        Dsigns: &[i8],
        settings: &CoreSettings<T>,
        perm: Option<Vec<usize>>,
    ) -> Self {
        assert!(KKT.is_square(), "KKT matrix is not square");

        // occasionally we find that the default AMD parameters give a bad ordering, particularly
        // for some big matrices.  In particular, KKT conditions for QPs are sometimes worse
        // than their SOC counterparts for very large problems.   This is because the SOC form
        // is artificially "big", with extra rows, so the dense row threshold is effectively a
        // different value.   We fix a bit more generous AMD_DENSE here, which should perhaps
        // be user-settable.

        //make a logical factorization to determine memory allocations

        let opts = QDLDLSettings {
            logical: true, // allocate memory only on init
            Dsigns: Some(Dsigns.to_vec()),
            regularize_enable: settings.dynamic_regularization_enable,
            regularize_eps: settings.dynamic_regularization_eps,
            regularize_delta: settings.dynamic_regularization_delta,
            amd_dense_scale: 1.5,
            perm,
        };

        let factors = QDLDLFactorisation::<T>::new(KKT, Some(opts)).unwrap();

        Self { factors }
    }

    /// A dormant bordered fallback must pick up every current value, including
    /// the outer solver's temporary shifts. Release a failed symbolic factor
    /// immediately: on large sparse problems it can occupy several GiB.
    pub(super) fn refactor_fallback(
        slot: &mut Option<Box<Self>>,
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        perm: Option<&[usize]>,
    ) -> bool {
        let solver = slot.get_or_insert_with(|| {
            Box::new(Self::new(k, signs, settings, perm.map(<[usize]>::to_vec)))
        });
        solver.update_prefix(&k.nzval);
        let ok = solver.refactor(k);
        if !ok {
            *slot = None;
        }
        ok
    }
}

impl<T> HasLinearSolverInfo for QDLDLDirectLDLSolver<T>
where
    T: FloatT,
{
    fn linear_solver_info(&self) -> LinearSolverInfo {
        LinearSolverInfo {
            name: "qdldl".to_string(),
            threads: 1,
            direct: true,
            nnzA: self.factors.nnzA(),
            nnzL: self.factors.nnzL(),
        }
    }
}

impl<T> DirectLDLSolver<T> for QDLDLDirectLDLSolver<T>
where
    T: FloatT,
{
    fn update_values(&mut self, index: &[usize], values: &[T]) {
        //Update values that are stored within
        //the reordered copy held internally by QDLDL.
        self.factors.update_values(index, values);
    }

    fn update_from_kkt(&mut self, kkt: &CscMatrix<T>, index: &[usize]) {
        self.factors.update_from_kkt(&kkt.nzval, index);
    }

    fn update_prefix(&mut self, values: &[T]) {
        self.factors.update_prefix(values);
    }

    fn scale_values(&mut self, index: &[usize], scale: T) {
        self.factors.scale_values(index, scale);
    }

    fn solve(&mut self, _kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]) {
        // NB: QDLDL solves in place
        x.copy_from(b);
        self.factors.solve(x);
    }

    fn solve_many(&mut self, _kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T], ncols: usize) {
        self.factors.solve_many(x, b, ncols);
    }

    fn refactor(&mut self, _kkt: &CscMatrix<T>) -> bool {
        //QDLDL has maintained its own version of the permuted
        //KKT matrix through custom update/scale/offset methods,
        //so we ignore the KKT matrix provided by the caller
        self.factors.refactor().is_ok() && self.factors.Dinv.is_finite()
    }
}
