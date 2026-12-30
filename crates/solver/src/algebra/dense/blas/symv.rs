#![allow(non_snake_case)]

use crate::algebra::{DenseMatrix, FloatT, Matrix, ShapedMatrix, Symmetric};

impl<T> Symmetric<'_, Matrix<T>>
where
    T: FloatT,
{
    // implements y = αA*x + βy
    pub(crate) fn symv(&self, x: &[T], y: &mut [T], α: T, β: T) {
        let (m, n) = self.size();
        assert!(m == n);

        // standard BLAS ?symv arguments for computing matrix-vector product
        let uplo = self.uplo.as_blas_char();
        let n = n.try_into().unwrap();
        let a = self.src.data();
        let lda = n;
        let incx = 1;
        let incy = 1;
        T::xsymv(uplo, n, α, a, lda, x, incx, β, y, incy);
    }
}

