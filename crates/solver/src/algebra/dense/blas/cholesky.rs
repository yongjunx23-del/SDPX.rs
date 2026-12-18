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

#[cfg(test)]
mod test {

    use super::*;

    fn test_data_2x2<T: FloatT>() -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        // Create a symmetric matrix S
        let S = Matrix::<T>::from(&[[(4.0).as_T(), (1.0).as_T()], [(1.0).as_T(), (3.0).as_T()]]);

        // Solution matrix X with 2 columns
        let X = Matrix::<T>::from(&[[(2.0).as_T(), (3.0).as_T()], [(1.0).as_T(), (2.0).as_T()]]);

        // Right-hand side B = S*X
        let B = Matrix::<T>::from(&[[(9.0).as_T(), (14.0).as_T()], [(5.0).as_T(), (9.0).as_T()]]);

        (S, X, B)
    }

    #[rustfmt::skip]
    fn test_data_3x3<T: FloatT>() -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        let S = Matrix::<T>::from(&[
            [(8.0).as_T(), (-2.0).as_T(), (4.0).as_T()],
            [(-2.0).as_T(), (12.0).as_T(), (2.0).as_T()],
            [(4.0).as_T(), (2.0).as_T(), (6.0).as_T()]
        ]);

        let X = Matrix::<T>::from(&[
            [(1.0).as_T(), (2.0).as_T()], //
            [(3.0).as_T(), (4.0).as_T()], //
            [(5.0).as_T(), (6.0).as_T()],
        ]);

        let B = Matrix::<T>::from(&[
            [(22.0).as_T(), (32.0).as_T()], //
            [(44.0).as_T(), (56.0).as_T()], //
            [(40.0).as_T(), (52.0).as_T()],
        ]);

        (S, X, B)
    }

    #[rustfmt::skip]
    fn test_data_4x4<T: FloatT>() -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        // Create a symmetric matrix S
        let S = Matrix::<T>::from(&[
            [(10.0).as_T(), (2.0).as_T(),  (3.0).as_T(),  (1.0).as_T()],
            [(2.0).as_T(),  (8.0).as_T(),  (0.0).as_T(),  (3.0).as_T()],
            [(3.0).as_T(),  (0.0).as_T(),  (6.0).as_T(),  (2.0).as_T()],
            [(1.0).as_T(),  (3.0).as_T(),  (2.0).as_T(),  (9.0).as_T()],
        ]);

        // Solution matrix X with 2 columns
        let X = Matrix::<T>::from(&[
            [(1.0).as_T(), (2.0).as_T()],
            [(2.0).as_T(), (3.0).as_T()],
            [(3.0).as_T(), (1.0).as_T()],
            [(4.0).as_T(), (2.0).as_T()],
        ]);

        // Right-hand side B = S*X
        let B = Matrix::<T>::from(&[
            [(27.0).as_T(), (31.0).as_T()],
            [(30.0).as_T(), (34.0).as_T()],
            [(29.0).as_T(), (16.0).as_T()],
            [(49.0).as_T(), (31.0).as_T()],
        ]);

        (S, X, B)
    }

    fn run_test<T>(S: &mut Matrix<T>, tolfn: fn(T) -> T)
    where
        T: FloatT,
    {
        use crate::algebra::{DenseMatrix, VectorMath};

        let n = S.nrows();
        let Scopy = S.clone(); //S is corrupted after factorization

        let mut eng = CholeskyEngine::<T>::new(n);
        assert!(eng.factor(S).is_ok());

        let mut M = Matrix::<T>::zeros((n, n));
        M.mul(&eng.L, &eng.L.t(), T::one(), T::zero());
        assert!(M.data().norm_inf_diff(Scopy.data()) < tolfn((1e-8).as_T()));
    }

    macro_rules! generate_test_cholesky {
        ($fxx:ty, $test_name:ident, $tolfn:ident) => {
            #[test]
            fn $test_name() {
                let (mut S, _, _) = test_data_2x2::<$fxx>();
                run_test(&mut S, |x| x.$tolfn());

                let (mut S, _, _) = test_data_3x3::<$fxx>();
                run_test(&mut S, |x| x.$tolfn());

                let (mut S, _, _) = test_data_4x4::<$fxx>();
                run_test(&mut S, |x| x.$tolfn());
            }
        };
    }

    generate_test_cholesky!(f64, test_cholesky_f64, abs);

    #[test]
    fn test_cholesky_2x2_mpfr256() {
        use num_traits::{FromPrimitive, One, Zero};
        use sdpx_arithmetic::Scalar;
        type F = sdpx_arithmetic::Bits256;
        let (mut S, _, _) = test_data_2x2::<F>();
        run_test(&mut S, |x| x.abs());
        // Near-singular 2x2 SPD matrix exercises cancellation-free FMA Schur complement.
        let eps = F::from_f64(1e-30).unwrap();
        let one = F::one();
        let mut ill = Matrix::<F>::from(&[[one, one], [one, one + eps]]);
        let copy = ill.clone();
        let mut eng = CholeskyEngine::<F>::new(2);
        assert!(eng.factor(&mut ill).is_ok());
        let mut prod = Matrix::<F>::zeros((2, 2));
        prod.mul(&eng.L, &eng.L.t(), F::one(), F::zero());
        let diff = prod.data().norm_inf_diff(copy.data());
        assert!(
            diff < F::epsilon() * F::from_f64(16.0).unwrap(),
            "diff={diff}"
        );
    }

    macro_rules! generate_test_cholesky_logdet {
        ($fxx:ty, $test_name:ident, $tolfn:ident) => {
            #[test]
            #[allow(clippy::excessive_precision)]
            fn $test_name() {
                #[rustfmt::skip]
            let mut S = Matrix::<$fxx>::from(
            &[[ 8., -2., 4.],
              [-2., 12., 2.],
              [ 4.,  2., 6.]]);

                let mut eng = CholeskyEngine::<$fxx>::new(3);
                assert!(eng.factor(&mut S).is_ok());
                assert!((eng.logdet() - 5.69035945432406).abs() < (1e-10 as $fxx).$tolfn());
            }
        };
    }

    generate_test_cholesky_logdet!(f64, test_cholesky_logdet_f64, abs);
}
