#![allow(non_snake_case)]

use crate::algebra::*;

pub(crate) struct CholeskyEngine<T> {
    /// lower triangular factor (stored as square dense)
    pub L: Matrix<T>,
}

impl<T> CholeskyEngine<T>
where
    T: FloatT,
{
    pub fn new(n: usize) -> Self {
        let L = Matrix::<T>::zeros((n, n));
        Self { L }
    }

    pub fn n(&self) -> usize {
        self.L.nrows()
    }

    fn checkdim_factor<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        if !A.is_square() || A.nrows() != self.n() {
            Err(DenseFactorizationError::IncompatibleDimension)
        } else {
            Ok(())
        }
    }
}

impl<T> CholeskyEngine<T>
where
    T: FloatT,
{
    pub(crate) fn factor<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        self.checkdim_factor(A)?;
        match self.n() {
            1 => self.factor1(A),
            2 => self.factor2(A),
            _ => self.factorblas(A),
        }
    }

    #[cfg(test)]
    pub(crate) fn logdet(&self) -> T {
        let mut ld = T::zero();
        let n = self.L.nrows();
        for i in 0..n {
            ld += T::ln(self.L[(i, i)]);
        }
        ld + ld
    }
}

// trivial implementation for 1x1 matrices

impl<T> CholeskyEngine<T>
where
    T: FloatT,
{
    fn factor1<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        let A = A.data()[0];
        if !A.is_finite() || A <= T::zero() {
            // check for positive definite
            Err(DenseFactorizationError::Cholesky(1))
        } else {
            self.L[(0, 0)] = A.sqrt();
            Ok(())
        }
    }

    fn factor2<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        let a00 = A[(0, 0)];
        if !a00.is_finite() || a00 <= T::zero() {
            return Err(DenseFactorizationError::Cholesky(1));
        }
        let l00 = a00.sqrt();
        let a01 = A[(0, 1)];
        if !a01.is_finite() {
            return Err(DenseFactorizationError::Cholesky(2));
        }
        let l10 = a01 / l00;
        let a11 = A[(1, 1)];
        let schur = (-l10).mul_add(l10, a11);
        if !schur.is_finite() || schur <= T::zero() {
            return Err(DenseFactorizationError::Cholesky(2));
        }
        self.L[(0, 0)] = l00;
        self.L[(1, 0)] = l10;
        self.L[(0, 1)] = T::zero();
        self.L[(1, 1)] = schur.sqrt();
        Ok(())
    }
}

// implementation for arbitrary size matrices

impl<T> CholeskyEngine<T>
where
    T: FloatT,
{
    fn factorblas<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        // ?potrf factors in place, so first copy A onto
        // our internal factor matrix L.  We reference the
        // upper triangle of A, but want a lower triangular
        // result.  LAPACK factors triu inputs to U^TU, and
        // tril inputs to LL^T, so first copy the triu part
        // of A into tril of L before we factor it
        let At = A.t();
        let n = self.L.nrows();
        for j in 0..n {
            for i in j..n {
                self.L[(i, j)] = At[(i, j)];
            }
        }

        // standard BLAS ?potrf arguments for computing
        // cholesky decomposition
        let uplo = MatrixTriangle::Tril.as_blas_char();
        let An = self.L.nrows().try_into().unwrap();
        let a = self.L.data_mut();
        let lda = An;
        let info = &mut 0_i32; // output info

        T::xpotrf(uplo, An, a, lda, info);

        if *info != 0 {
            return Err(DenseFactorizationError::Cholesky(*info));
        }

        Ok(())
    }
}

// ---- unit testing ----
