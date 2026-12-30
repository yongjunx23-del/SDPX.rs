#![allow(non_snake_case)]

use crate::algebra::*;

impl<T> Matrix<T>
where
    T: FloatT,
{
    // implements self = C = αA*A' + βC
    // The matrix input A can itself be
    // an Adjoint matrix, in which case the
    // result amounts to C = αA'*A + βC
    pub(crate) fn syrk<MATA>(&mut self, A: &MATA, α: T, β: T, uplo: MatrixTriangle)
    where
        MATA: DenseMatrix<T>,
    {
        assert!(self.nrows() == A.nrows());
        assert!(self.ncols() == A.nrows());

        if self.nrows() == 0 {
            return;
        }

        let uplo = uplo.as_blas_char();
        let transA = A.shape().as_blas_char();
        let n = A.nrows().try_into().unwrap();
        let k = A.ncols().try_into().unwrap();
        let lda = if A.shape() == MatrixShape::N { n } else { k };
        let ldc = n;

        #[rustfmt::skip]
        T::xsyrk(uplo,transA,n,k,α,A.data(),lda,β,self.data_mut(),ldc);
    }
}

/// Dispatch upper-triangle `C = alpha * op(A) * op(A)^T` (or `A^T * A`) with
/// optional Rayon pool (`beta = 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn syrk_upper_dispatch<T: FloatT>(
    trans: u8,
    d: usize,
    k: usize,
    alpha: T,
    a: &[T],
    lda: usize,
    gram: &mut [T],
    pool: Option<&rayon::ThreadPool>,
    tile: usize,
) {
    let di = i32::try_from(d).unwrap();
    let ki = i32::try_from(k).unwrap();
    let ldai = i32::try_from(lda).unwrap();
    match pool.filter(|p| p.current_num_threads() > 1) {
        Some(pool) => T::xsyrk_pool(
            b'U',
            trans,
            di,
            ki,
            alpha,
            a,
            ldai,
            T::zero(),
            gram,
            di,
            pool,
            tile,
        ),
        None => T::xsyrk(b'U', trans, di, ki, alpha, a, ldai, T::zero(), gram, di),
    }
}

