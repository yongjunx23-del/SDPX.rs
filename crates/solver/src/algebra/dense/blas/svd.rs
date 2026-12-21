#![allow(non_snake_case)]

use crate::algebra::*;
use core::cmp::min;

#[cfg(test)]
pub(crate) struct SVDBlasWorkVectors<T> {
    pub work: Vec<T>,
}

#[cfg(test)]
impl<T: FloatT> Default for SVDBlasWorkVectors<T> {
    fn default() -> Self {
        let work = vec![T::one()];
        Self { work }
    }
}

pub(crate) struct SVDEngine<T> {
    /// Computed singular values
    pub s: Vec<T>,

    /// Row count of the input matrix.
    m: usize,

    /// Right singular vectors stored in transposed form (`min(m, n) × n`).
    pub Vt: Matrix<T>,

    #[cfg(test)]
    pub U: Matrix<T>,

    #[cfg(test)]
    pub blas: Option<SVDBlasWorkVectors<T>>,
}

impl<T> SVDEngine<T>
where
    T: FloatT,
{
    /// Reserve only the requested right vectors.
    pub(crate) fn new_right(size: (usize, usize)) -> Self {
        let (m, n) = size;
        let s = vec![T::zero(); min(m, n)];
        let Vt = Matrix::<T>::zeros((min(m, n), n));
        Self {
            s,
            m,
            Vt,
            #[cfg(test)]
            U: Matrix::<T>::zeros((m, 0)),
            #[cfg(test)]
            blas: None,
        }
    }

    fn checkdim_factor<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        let (m, n) = A.size();

        if self.m != m || self.Vt.ncols() != n {
            Err(DenseFactorizationError::IncompatibleDimension)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
impl<T> SVDEngine<T>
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
        self.U.resize((A.nrows(), min(A.nrows(), A.ncols())));

        if A.is_square() && A.nrows() == 1 {
            self.factor1(A)
        } else if A.is_square() && A.nrows() == 2 {
            self.factor2(A, true)
        } else {
            self.factorblas(A)
        }
    }
}

// trivial implementation for 1x1 and 2x2 matrices
impl<T> SVDEngine<T>
where
    T: FloatT,
{
    #[cfg(test)]
    fn factor1<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        self.U[(0, 0)] = T::one();
        self.Vt[(0, 0)] = T::one();
        self.s[0] = A[(0, 0)];

        if self.s[0] < T::zero() {
            self.s[0] = -self.s[0];
            self.U[(0, 0)] = -T::one();
        };
        Ok(())
    }

    /// Exact closed-form 2×2 SVD (left Givens QR to upper-triangular `B`
    /// followed by Demmel–Kahan `DLASV2`-style sign-separated orthogonal SVD).
    /// Preserves full working precision for both `f64` and `MpFloat<N>`
    /// without forming `AᵀA`.
    fn factor2<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
        compute_u: bool,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        let Some((sigma0, sigma1, [vb00, vb10, vb01, vb11], _u)) =
            svd_2x2(A[(0, 0)], A[(1, 0)], A[(0, 1)], A[(1, 1)], compute_u)
        else {
            return Err(DenseFactorizationError::SVD(1));
        };
        self.s[0] = sigma0;
        self.s[1] = sigma1;
        // Vt = V_B^T
        self.Vt[(0, 0)] = vb00;
        self.Vt[(0, 1)] = vb10;
        self.Vt[(1, 0)] = vb01;
        self.Vt[(1, 1)] = vb11;
        #[cfg(test)]
        if compute_u {
            let [u00, u10, u01, u11] = _u;
            self.U[(0, 0)] = u00;
            self.U[(1, 0)] = u10;
            self.U[(0, 1)] = u01;
            self.U[(1, 1)] = u11;
        }
        Ok(())
    }
}

/// Exact closed-form 2×2 SVD of `A = [[a00, a01], [a10, a11]]` (left Givens QR
/// followed by Demmel–Kahan `DLASV2`-style sign-separated orthogonal SVD).
/// Returns `(sigma0, sigma1, [v00, v10, v01, v11], [u00, u10, u01, u11])`
/// where `sigma0 >= sigma1 >= 0` and `V = [[v00, v01], [v10, v11]]`.
/// When `compute_u` is false, the `U` entries are zeros.
pub(crate) fn svd_2x2<T: FloatT>(
    a00: T,
    a10: T,
    a01: T,
    a11: T,
    compute_u: bool,
) -> Option<(T, T, [T; 4], [T; 4])> {
    if !a00.is_finite() || !a10.is_finite() || !a01.is_finite() || !a11.is_finite() {
        return None;
    }

    let hypot2 = |x: T, y: T| -> T {
        let ax = x.abs();
        let ay = y.abs();
        let (hi, lo) = if ax >= ay { (ax, ay) } else { (ay, ax) };
        if hi == T::zero() {
            T::zero()
        } else if !hi.is_finite() {
            hi
        } else {
            let r = lo / hi;
            hi * r.mul_add(r, T::one()).sqrt()
        }
    };

    // Step 1: Left Givens rotation Q1^T * A = [[f, g], [0, h]],
    // where Q1 = [[c1, -s1], [s1, c1]].
    let (c1, s1, mut f, g, mut h) = if a10 == T::zero() {
        (T::one(), T::zero(), a00, a01, a11)
    } else {
        let r = hypot2(a00, a10);
        let c1 = a00 / r;
        let s1 = a10 / r;
        let (g, h) = if T::IS_MPFR {
            (
                T::dot_slices(&[c1, s1], &[a01, a11]),
                T::dot_slices(&[-s1, c1], &[a01, a11]),
            )
        } else {
            let g = c1.mul_add(a01, s1 * a11);
            let h = (-s1).mul_add(a01, c1 * a11);
            (g, h)
        };
        (c1, s1, r, g, h)
    };

    // Step 2: Ensure |f| >= |h| by transposing + row/col swap (B' = P B^T P).
    let swapped = h.abs() > f.abs();
    if swapped {
        std::mem::swap(&mut f, &mut h);
    }

    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let scale_max = fa.max(ga);

    let (sigma0, sigma1, cl, sl, cr, sr) = if scale_max == T::zero() {
        (
            T::zero(),
            T::zero(),
            T::one(),
            T::zero(),
            T::one(),
            T::zero(),
        )
    } else if ga == T::zero() {
        (fa, ha, T::one(), T::zero(), T::one(), T::zero())
    } else {
        // Normalize into [0, 1] so squares and products never overflow.
        let fn_ = fa / scale_max;
        let gn_ = ga / scale_max;
        let hn_ = ha / scale_max;
        let half: T = (0.5).as_T();
        let s_sum = hypot2(fn_ + hn_, gn_);
        let s_diff = hypot2(fn_ - hn_, gn_);
        let s0_n = (s_sum + s_diff) * half;
        let sigma0 = s0_n * scale_max;
        let sigma1 = if ha == T::zero() {
            T::zero()
        } else {
            (fa / sigma0) * ha
        };

        // Right singular angle phi in [0, pi/2] from
        // cot(2*phi) = ((fn - hn)*(fn + hn) - gn^2) / (2 * fn * gn).
        let dm = fn_ - hn_;
        let sm = fn_ + hn_;
        let a_tau = if T::IS_MPFR {
            T::dot_slices(&[dm, -gn_], &[sm, gn_])
        } else {
            let w = gn_ * gn_;
            let e = gn_.mul_add(gn_, -w);
            dm.mul_add(sm, -w) - e
        };
        let b_tau = (fn_ + fn_) * gn_;
        let h_tau = hypot2(a_tau, b_tau);
        let (cr, sr) = if h_tau == T::zero() {
            (T::one(), T::zero())
        } else if a_tau >= T::zero() {
            let t = b_tau / (a_tau + h_tau);
            let cr = T::one() / hypot2(T::one(), t);
            (cr, t * cr)
        } else {
            let u = b_tau / (h_tau - a_tau);
            let sr = T::one() / hypot2(T::one(), u);
            (u * sr, sr)
        };

        // Left singular vector u0 = B_+ * v0 / ||B_+ * v0|| (all terms >= 0).
        let u00 = fn_.mul_add(cr, gn_ * sr);
        let u10 = hn_ * sr;
        let ru = hypot2(u00, u10);
        let (cl, sl) = if ru == T::zero() {
            (T::one(), T::zero())
        } else {
            (u00 / ru, u10 / ru)
        };
        (sigma0, sigma1, cl, sl, cr, sr)
    };

    // Re-apply sign factors: B' = diag(sf, sh) * B_+ * diag(1, sg).
    let sf = if f < T::zero() { -T::one() } else { T::one() };
    let sgn_g = if g < T::zero() { -T::one() } else { T::one() };
    let sgn_h = if h < T::zero() { -T::one() } else { T::one() };
    let sg = sf * sgn_g;
    let sh = sgn_h * sg;

    // U' = diag(sf, sh) * [[cl, -sl], [sl, cl]]
    let u00 = sf * cl;
    let u01 = -sf * sl;
    let u10 = sh * sl;
    let u11 = sh * cl;
    // V' = diag(1, sg) * [[cr, -sr], [sr, cr]]
    let v00 = cr;
    let v01 = -sr;
    let v10 = sg * sr;
    let v11 = sg * cr;

    // Undo swap: if swapped, U_B = P V' and V_B = P U'.
    let (ub00, ub01, ub10, ub11, vb00, vb01, vb10, vb11) = if swapped {
        (v10, v11, v00, v01, u10, u11, u00, u01)
    } else {
        (u00, u01, u10, u11, v00, v01, v10, v11)
    };

    let u_out = if compute_u {
        // U = Q1 * U_B where Q1 = [[c1, -s1], [s1, c1]].
        if T::IS_MPFR {
            [
                T::dot_slices(&[c1, -s1], &[ub00, ub10]),
                T::dot_slices(&[s1, c1], &[ub00, ub10]),
                T::dot_slices(&[c1, -s1], &[ub01, ub11]),
                T::dot_slices(&[s1, c1], &[ub01, ub11]),
            ]
        } else {
            [
                c1.mul_add(ub00, -s1 * ub10),
                s1.mul_add(ub00, c1 * ub10),
                c1.mul_add(ub01, -s1 * ub11),
                s1.mul_add(ub01, c1 * ub11),
            ]
        }
    } else {
        [T::zero(); 4]
    };
    Some((sigma0, sigma1, [vb00, vb10, vb01, vb11], u_out))
}

// implementation for arbitrary size (square) matrices

impl<T> SVDEngine<T>
where
    T: FloatT,
{
    /// Singular values and right singular vectors (`Vt`) only; `U` is left
    /// unspecified. Skipping the left vectors removes their rotation
    /// accumulation and reflector reconstruction for callers that can
    /// recover the left factor algebraically. The caller lends its workspace.
    pub(crate) fn factor_right<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
        work: &mut Vec<T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        self.checkdim_factor(A)?;
        if A.is_square() {
            match A.nrows() {
                1 => {
                    self.Vt[(0, 0)] = T::one();
                    self.s[0] = A[(0, 0)].abs();
                    return Ok(());
                }
                2 => return self.factor2(A, false),
                _ => {}
            }
        }
        let m: i32 = self.m.try_into().unwrap();
        let n: i32 = self.Vt.ncols().try_into().unwrap();
        let ldvt = min(m, n);
        // Binary64 divide-and-conquer SVD (`dgesdd` with JOBZ='O', overwriting
        // `A` with U and writing `Vt` in place) is 3-8x faster than `dgesvd`
        // for order >= 48; falls back to `dgesvd` if `dgesdd` fails to converge.
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() && m == n && m >= 48 {
            let ok = crate::algebra::scratch::with_scratch(
                |(a_bak, iwork): &mut (Vec<f64>, Vec<i32>)| {
                    let a_slice = A.data_mut();
                    let a_f64 = unsafe {
                        std::slice::from_raw_parts_mut(
                            a_slice.as_mut_ptr().cast::<f64>(),
                            a_slice.len(),
                        )
                    };
                    let s_f64 = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.s.as_mut_ptr().cast::<f64>(),
                            self.s.len(),
                        )
                    };
                    let vt_slice = self.Vt.data_mut();
                    let vt_f64 = unsafe {
                        std::slice::from_raw_parts_mut(
                            vt_slice.as_mut_ptr().cast::<f64>(),
                            vt_slice.len(),
                        )
                    };
                    a_bak.clear();
                    a_bak.extend_from_slice(a_f64);
                    iwork.resize(8 * (n as usize), 0);
                    let mut dummy_u = [0.0f64; 1];
                    let mut qwork = [0.0f64; 1];
                    let mut info = 0i32;
                    unsafe {
                        lapack::dgesdd(
                            b'O',
                            m,
                            n,
                            a_f64,
                            m,
                            s_f64,
                            &mut dummy_u,
                            1,
                            vt_f64,
                            ldvt,
                            &mut qwork,
                            -1,
                            iwork,
                            &mut info,
                        );
                    }
                    if info == 0 {
                        let lwork = (qwork[0] as usize).max(1);
                        if let Ok(lwork_i32) = i32::try_from(lwork) {
                            if lwork > work.len() {
                                work.reserve_exact(lwork - work.len());
                            }
                            work.resize(lwork, T::zero());
                            let work_f64 = unsafe {
                                std::slice::from_raw_parts_mut(
                                    work.as_mut_ptr().cast::<f64>(),
                                    lwork,
                                )
                            };
                            unsafe {
                                lapack::dgesdd(
                                    b'O',
                                    m,
                                    n,
                                    a_f64,
                                    m,
                                    s_f64,
                                    &mut dummy_u,
                                    1,
                                    vt_f64,
                                    ldvt,
                                    work_f64,
                                    lwork_i32,
                                    iwork,
                                    &mut info,
                                );
                            }
                        } else {
                            info = -1;
                        }
                    }
                    if info == 0 {
                        true
                    } else {
                        a_f64.copy_from_slice(a_bak);
                        false
                    }
                },
            );
            if ok {
                return Ok(());
            }
        }
        let (a, s, vt) = (A.data_mut(), &mut self.s, self.Vt.data_mut());
        let mut dummy_u = [T::zero(); 1];
        let info = &mut 0_i32;
        let mut lwork = -1_i32;
        for i in 0..2 {
            T::xgesvd(
                b'N',
                b'S',
                m,
                n,
                a,
                m,
                s,
                &mut dummy_u,
                1,
                vt,
                ldvt,
                work,
                lwork,
                info,
            );
            if *info != 0 {
                return Err(DenseFactorizationError::SVD(*info));
            }
            if i == 0 {
                lwork = work[0].to_i32().unwrap();
                // The caller lends a dead matrix; avoid geometric growth
                // retaining another matrix-sized allocation.
                if lwork as usize > work.len() {
                    work.reserve_exact(lwork as usize - work.len());
                }
                work.resize(lwork as usize, T::zero());
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn factorblas<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        // standard BLAS ?gesvd arguments for economy size SVD.

        let m = self.m;
        let n = self.Vt.ncols();

        // unwrap or populate on the first call
        let blaswork = self.blas.get_or_insert_with(SVDBlasWorkVectors::default);

        let job = b'S'; // compact.
        let m = m.try_into().unwrap();
        let n = n.try_into().unwrap();
        let a = A.data_mut();
        let lda = m;
        let s = &mut self.s; // singular values go here
        let u = self.U.data_mut(); // U data goes here
        let ldu = m; // leading dim of U
        let vt = self.Vt.data_mut(); // Vt data goes here
        let ldvt = min(m, n); // leading dim of Vt
        let work = &mut blaswork.work;
        let mut lwork = -1_i32; // -1 => config to request required work size
        let info = &mut 0_i32; // output info

        for i in 0..2 {
            T::xgesvd(
                job, job, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info,
            );
            if *info != 0 {
                return Err(DenseFactorizationError::SVD(*info));
            }

            // resize work vector and reset length
            if i == 0 {
                lwork = work[0].to_i32().unwrap();
                work.resize(lwork as usize, T::zero());
            }
        }
        Ok(())
    }
}

// ---- unit testing ----

#[cfg(test)]
mod test {
    use super::*;

    fn test_solve_data_2x2<T: FloatT>() -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        // Create a symmetric matrix S
        let A = Matrix::<T>::from(&[[(4.0).as_T(), (1.0).as_T()], [(1.0).as_T(), (3.0).as_T()]]);

        // Solution matrix X with 2 columns
        let X = Matrix::<T>::from(&[[(2.0).as_T(), (3.0).as_T()], [(1.0).as_T(), (2.0).as_T()]]);

        // Right-hand side B = S*X
        let B = Matrix::<T>::from(&[[(9.0).as_T(), (14.0).as_T()], [(5.0).as_T(), (9.0).as_T()]]);

        (A, X, B)
    }

    #[rustfmt::skip]
    fn test_solve_data_3x3<T: FloatT>() -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        let A = Matrix::<T>::from(&[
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

        (A, X, B)
    }

    #[rustfmt::skip]
    fn test_solve_data_4x4<T: FloatT>() -> (Matrix<T>, Matrix<T>, Matrix<T>) {
        // Create a symmetric matrix S
        let A = Matrix::<T>::from(&[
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

        (A, X, B)
    }

    fn test_factor_data_2x2<T: FloatT>() -> Matrix<T> {
        let (A, _, _) = test_solve_data_2x2::<T>();
        A
    }
    fn test_factor_data_3x3<T: FloatT>() -> Matrix<T> {
        let (A, _, _) = test_solve_data_3x3::<T>();
        A
    }
    fn test_factor_data_4x4<T: FloatT>() -> Matrix<T> {
        let (A, _, _) = test_solve_data_4x4::<T>();
        A
    }

    #[rustfmt::skip]
    fn test_factor_data_2x4<T: FloatT>() -> Matrix<T> {
        Matrix::<T>::from(&[
            [(10.0).as_T(), (2.0).as_T(),  (3.0).as_T(),  (1.0).as_T()],
            [(2.0).as_T(),  (8.0).as_T(),  (0.0).as_T(),  (3.0).as_T()],
        ])
    }

    #[rustfmt::skip]
    fn test_factor_data_4x2<T: FloatT>() -> Matrix<T> {
        Matrix::<T>::from(&[
            [(10.0).as_T(), (2.0).as_T()],
            [(2.0).as_T(),  (8.0).as_T()],
            [(3.0).as_T(),  (1.0).as_T()],
            [(0.0).as_T(),  (3.0).as_T()],
        ])
    }

    fn is_descending_order<T: FloatT>(s: &[T]) -> bool {
        // is_sorted is only available post v1.82
        s.windows(2).all(|w| w[0] >= w[1])
    }

    fn run_svd_factor_test<T>(A: &mut Matrix<T>, tolfn: fn(T) -> T)
    where
        T: FloatT,
    {
        use crate::algebra::{DenseMatrix, VectorMath};

        let Acopy = A.clone(); //A is corrupted after factorization

        let mut eng = SVDEngine::<T>::new_right(A.size());

        assert!(eng.factor(A).is_ok());

        let mut M = Matrix::<T>::zeros((1, 1));
        M.resize(A.size()); //manual resize for test coverage

        let U = &eng.U;
        let s = &eng.s;
        let Vt = &eng.Vt;

        assert!(is_descending_order(s));

        //reconstruct matrix from SVD
        let mut Us = U.clone();
        for c in 0..s.len() {
            for r in 0..Us.nrows() {
                Us[(r, c)] *= s[c];
            }
        }
        M.mul(&Us, Vt, T::one(), T::zero());
        assert!(M.data().norm_inf_diff(Acopy.data()) < tolfn((1e-10).as_T()));
    }

    macro_rules! generate_test_svd_factor {
        ($fxx:ty, $test_name:ident, $tolfn:ident) => {
            #[test]
            fn $test_name() {
                let mut A = test_factor_data_2x2::<$fxx>();
                run_svd_factor_test(&mut A, |x| x.$tolfn());

                let mut A = test_factor_data_3x3::<$fxx>();
                run_svd_factor_test(&mut A, |x| x.$tolfn());

                let mut A = test_factor_data_4x4::<$fxx>();
                run_svd_factor_test(&mut A, |x| x.$tolfn());

                let mut A = test_factor_data_2x4::<$fxx>();
                run_svd_factor_test(&mut A, |x| x.$tolfn());

                let mut A = test_factor_data_4x2::<$fxx>();
                run_svd_factor_test(&mut A, |x| x.$tolfn());
            }
        };
    }

    generate_test_svd_factor!(f64, test_svd_factor_f64, abs);

    fn check_svd2_precision<T: FloatT>() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64) * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let one = T::one();
        let tiny = T::from_f64(1e-28)
            .unwrap()
            .max(T::epsilon() * T::from_f64(16.0).unwrap());
        let mut cases = vec![
            [[one, one], [T::zero(), tiny]],
            [[one, tiny], [T::zero(), one]],
            [[tiny, one], [T::zero(), one]],
            [[one, one], [one, one + tiny]],
            [[one, -one], [-one, one - tiny]],
            [[T::zero(), one], [-one, T::zero()]],
            [[T::zero(), T::zero()], [T::zero(), T::zero()]],
            [[one, T::zero()], [T::zero(), -tiny]],
            [[-tiny, one], [one, one]],
            [
                [T::from_f64(1e150).unwrap(), T::from_f64(1e150).unwrap()],
                [T::zero(), T::from_f64(1e-150).unwrap()],
            ],
        ];
        for _ in 0..64 {
            cases.push([
                [T::from_f64(next()).unwrap(), T::from_f64(next()).unwrap()],
                [T::from_f64(next()).unwrap(), T::from_f64(next()).unwrap()],
            ]);
        }
        let tol = T::epsilon() * T::from_f64(64.0).unwrap();
        for mat in cases {
            let orig = Matrix::<T>::from(&mat);
            let mut a = orig.clone();
            let mut eng = SVDEngine::<T>::new_right((2, 2));
            eng.factor(&mut a).unwrap();
            assert!(eng.s[0] >= eng.s[1] && eng.s[1] >= T::zero());
            // Orthogonality of U and Vt.
            let mut utu = Matrix::<T>::zeros((2, 2));
            utu.mul(&eng.U.t(), &eng.U, T::one(), T::zero());
            let mut vtv = Matrix::<T>::zeros((2, 2));
            vtv.mul(&eng.Vt, &eng.Vt.t(), T::one(), T::zero());
            let eye = Matrix::<T>::identity(2);
            assert!(
                utu.data().norm_inf_diff(eye.data()) <= tol,
                "U not orthogonal"
            );
            assert!(
                vtv.data().norm_inf_diff(eye.data()) <= tol,
                "Vt not orthogonal"
            );
            // Reconstruction U * diag(s) * Vt == orig.
            let mut us = eng.U.clone();
            for c in 0..2 {
                for r in 0..2 {
                    us[(r, c)] *= eng.s[c];
                }
            }
            let mut rec = Matrix::<T>::zeros((2, 2));
            rec.mul(&us, &eng.Vt, T::one(), T::zero());
            let scale = orig.data().norm_inf().max(T::one());
            assert!(
                rec.data().norm_inf_diff(orig.data()) <= tol * scale,
                "SVD2 reconstruction err={}, scale={scale}",
                rec.data().norm_inf_diff(orig.data())
            );
            // factor_right agrees with factor on s and Vt.
            let mut a2 = orig.clone();
            let mut eng2 = SVDEngine::<T>::new_right((2, 2));
            eng2.factor_right(&mut a2, &mut Vec::new()).unwrap();
            assert_eq!(eng2.s, eng.s);
            assert_eq!(eng2.Vt.data(), eng.Vt.data());
        }
    }

    #[test]
    fn test_svd2_precision_all_types() {
        check_svd2_precision::<f64>();
        check_svd2_precision::<sdpx_arithmetic::Bits128>();
        check_svd2_precision::<sdpx_arithmetic::Bits256>();
    }
}
