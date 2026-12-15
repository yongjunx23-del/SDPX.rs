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
    #[cfg(feature = "cuda")]
    {
        if !T::IS_MPFR
            && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
            && d.saturating_mul(d).saturating_mul(k) >= sdpx_cuda::MIN_F64_WORK
            && sdpx_cuda::available()
        {
            let ta = trans.to_ascii_uppercase();
            let tb = if ta == b'N' { b'T' } else { b'N' };
            let a_f64 = unsafe { std::slice::from_raw_parts(a.as_ptr().cast::<f64>(), a.len()) };
            let g_f64 =
                unsafe { std::slice::from_raw_parts_mut(gram.as_mut_ptr().cast::<f64>(), gram.len()) };
            let alpha_f64 = alpha.to_f64().unwrap();
            if sdpx_cuda::gemm_f64(
                ta, tb, d, d, k, alpha_f64, a_f64, lda, a_f64, lda, 0.0, g_f64, d, true,
            ) {
                return;
            }
        }
    }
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

#[test]
fn syrk_upper_dispatch_covers_alpha_stride_layouts_and_pools() {
    // Non-unit alpha, strided lda > k_main, both 'T' and 'N' layouts, 1-thread and 2-thread pools.
    let (d, k, lda) = (3usize, 2usize, 4usize);
    // Column-major lda × d matrix with sentinel garbage in rows k..lda.
    let mut a_t = vec![999.0f64; lda * d];
    // Effective k × d matrix: [[1, 2, 3], [4, 5, 6]]
    a_t[0] = 1.0;
    a_t[1] = 4.0;
    a_t[lda] = 2.0;
    a_t[lda + 1] = 5.0;
    a_t[2 * lda] = 3.0;
    a_t[2 * lda + 1] = 6.0;

    // Row-major k × d (== col-major d × k) for 'N' layout.
    let a_n = vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let alpha = 2.5f64;
    // Upper triangle of 2.5 * A^T A:
    // (0,0)=2.5*17=42.5, (0,1)=2.5*22=55.0, (1,1)=2.5*29=72.5,
    // (0,2)=2.5*27=67.5, (1,2)=2.5*36=90.0, (2,2)=2.5*45=112.5
    let expected = [
        (0, 0, 42.5),
        (0, 1, 55.0),
        (1, 1, 72.5),
        (0, 2, 67.5),
        (1, 2, 90.0),
        (2, 2, 112.5),
    ];

    for workers in [0usize, 1, 2] {
        let pool = (workers > 0).then(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
        });
        let mut g_t = vec![-123.0f64; d * d];
        syrk_upper_dispatch(b'T', d, k, alpha, &a_t, lda, &mut g_t, pool.as_ref(), 1);
        let mut g_n = vec![-123.0f64; d * d];
        syrk_upper_dispatch(b'N', d, k, alpha, &a_n, d, &mut g_n, pool.as_ref(), 1);
        for &(i, j, val) in &expected {
            assert!((g_t[i + j * d] - val).abs() < 1e-12);
            assert!((g_n[i + j * d] - val).abs() < 1e-12);
        }
    }
}

macro_rules! generate_test_syrk {
    ($fxx:ty, $test_name:ident) => {
        #[test]
        fn $test_name() {
            let (m, n) = (2, 3);
            let A = Matrix::<$fxx>::from(&[
                [1., 2., 3.], //
                [4., 5., 6.], //
            ]);

            let mut AAt = Matrix::<$fxx>::zeros((m, m));
            AAt.syrk(&A, 1.0, 0.0, MatrixTriangle::Triu);

            //NB: wrote to upper triangle only
            let AAt_test = Matrix::<$fxx>::from(&[
                [14., 32.], //
                [0., 77.],  //
            ]);

            assert_eq!(AAt, AAt_test);

            let mut AtA = Matrix::<$fxx>::zeros((n, n));
            AtA.data_mut().fill(1.0);
            AtA.syrk(&A.t(), 2.0, 1.0, MatrixTriangle::Triu);

            //NB: writes to upper triangle only
            let AtA_test = Matrix::<$fxx>::from(&[
                [35., 45., 55.], //
                [1., 59., 73.],  //
                [1., 1., 91.],   //
            ]);

            assert_eq!(AtA, AtA_test);
        }
    };
}

generate_test_syrk!(f64, test_syrk_f64);
