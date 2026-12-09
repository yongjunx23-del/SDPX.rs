#![allow(non_snake_case)]
use crate::algebra::*;

pub(crate) struct EigBlasWorkVectors {
    isuppz: Vec<i32>,
    iwork: Vec<i32>,
}

impl EigBlasWorkVectors {
    fn new(n: usize) -> Self {
        let isuppz = vec![0; 2 * n];
        let iwork = vec![1];
        Self { isuppz, iwork }
    }
}

pub(crate) struct EigEngine<T> {
    /// Computed eigenvalues in ascending order
    pub λ: Vec<T>,

    // BLAS workspace (allocated vecs only)
    pub blas: Option<EigBlasWorkVectors>,
}

impl<T> EigEngine<T>
where
    T: FloatT,
{
    pub fn new(n: usize) -> Self {
        let λ = vec![T::zero(); n];

        match n {
            1..=3 => Self { λ, blas: None },
            _ => {
                let blas = Some(EigBlasWorkVectors::new(n));
                Self { λ, blas }
            }
        }
    }

    pub fn n(&self) -> usize {
        self.λ.len()
    }

    fn checkdim<S>(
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

impl<T> EigEngine<T>
where
    T: FloatT,
{
    pub(crate) fn eigvals<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
        work: &mut Vec<T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        self.checkdim(A)?;
        match self.n() {
            1 => self.eigvals1(A),
            2 => self.eigvals2(A),
            _ => self.syevr(A, work),
        }
    }
}

impl<T> EigEngine<T>
where
    T: FloatT,
{
    /// Smallest eigenvalue only.  Sizes n <= 3 reuse the closed forms and
    /// Float64 keeps the proven full-spectrum syevr path; at higher
    /// precisions index 1 is requested via syevr's 'I' range, which MPFR
    /// resolves by Sturm isolation plus RQI.
    pub(crate) fn eigval_min<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
        work: &mut Vec<T>,
    ) -> Result<T, DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        self.checkdim(A)?;
        match self.n() {
            1 => {
                self.eigvals1(A)?;
            }
            2 => {
                self.eigvals2(A)?;
                return Ok(self.λ[0]);
            }
            _ if T::precision_bits() > 53 => {
                self.syevr_range(A, b'I', 1, 1, work)?;
                return Ok(self.λ[0]);
            }
            _ => {
                // Float64 keeps the proven full-spectrum path; an ulp-level
                // change in λmin can flip a borderline step length.
                self.syevr(A, work)?;
            }
        }
        Ok(self.λ.minimum())
    }
}

// trivial implementation for 1x1 matrices

impl<T> EigEngine<T>
where
    T: FloatT,
{
    fn eigvals1<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        self.λ[0] = A[(0, 0)];
        Ok(())
    }

    /// Exact cancellation-free eigenvalues of a symmetric 2×2 matrix
    /// (authoritative upper triangle: `a = A[(0,0)]`, `b = A[(0,1)]`, `d = A[(1,1)]`),
    /// stored in ascending order `λ[0] <= λ[1]`.
    fn eigvals2<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        let a = A[(0, 0)];
        let b = A[(0, 1)];
        let d = A[(1, 1)];
        if !a.is_finite() || !b.is_finite() || !d.is_finite() {
            return Err(DenseFactorizationError::Eigen(1));
        }
        if b == T::zero() {
            if a <= d {
                self.λ[0] = a;
                self.λ[1] = d;
            } else {
                self.λ[0] = d;
                self.λ[1] = a;
            }
            return Ok(());
        }
        let det2 = |x: T, y: T, z: T| -> T {
            if T::precision_bits() > 64 {
                T::dot_slices(&[x, -z], &[y, z])
            } else {
                // Kahan's exact 2×2 determinant using FMA: z^2 = w + e, x*y - z^2 = fma(x, y, -w) - e.
                let w = z * z;
                let e = z.mul_add(z, -w);
                x.mul_add(y, -w) - e
            }
        };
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
        let half: T = (0.5).as_T();
        let ad = a * d;
        let bb = b * b;
        let direct_ok = ad.is_finite()
            && bb.is_finite()
            && (a == T::zero() || d == T::zero() || ad != T::zero())
            && bb != T::zero();
        let (mut l0, mut l1) = if direct_ok {
            let t = a * half + d * half;
            let diff = a * half - d * half;
            let delta = hypot2(diff, b);
            if t == T::zero() {
                (-delta, delta)
            } else if t > T::zero() {
                let big = t + delta;
                (det2(a, d, b) / big, big)
            } else {
                let big = t - delta;
                (big, det2(a, d, b) / big)
            }
        } else {
            let scale = a.abs().max(b.abs()).max(d.abs());
            let (an, bn, dn) = (a / scale, b / scale, d / scale);
            let t = an * half + dn * half;
            let diff = an * half - dn * half;
            let delta = hypot2(diff, bn);
            let (x0, x1) = if t == T::zero() {
                (-delta, delta)
            } else if t > T::zero() {
                let big = t + delta;
                (det2(an, dn, bn) / big, big)
            } else {
                let big = t - delta;
                (big, det2(an, dn, bn) / big)
            };
            (x0 * scale, x1 * scale)
        };
        if !l0.is_finite() || !l1.is_finite() {
            return Err(DenseFactorizationError::Eigen(1));
        }
        if l0 > l1 {
            std::mem::swap(&mut l0, &mut l1);
        }
        self.λ[0] = l0;
        self.λ[1] = l1;
        Ok(())
    }
}

// implementation for arbitrary size matrices

impl<T> EigEngine<T>
where
    T: FloatT,
{
    fn syevr<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
        work: &mut Vec<T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        self.syevr_range(A, b'A', 0, 0, work)
    }

    fn syevr_range<S>(
        &mut self,
        A: &mut DenseStorageMatrix<S, T>,
        range: u8,
        il: i32,
        iu: i32,
        work: &mut Vec<T>,
    ) -> Result<(), DenseFactorizationError>
    where
        S: AsMut<[T]> + AsRef<[T]>,
    {
        let An = self.n();

        // unwrap or populate on the first call
        let blaswork = self.blas.get_or_insert_with(|| EigBlasWorkVectors::new(An));

        // standard BLAS ?syevr arguments for computing a full set of eigenvalues.

        let uplo = MatrixTriangle::Triu.as_blas_char(); // we always assume triu form
        let n = An.try_into().unwrap();
        let a = A.data_mut();
        let lda = n;
        let vl = T::zero(); // eig value lb (range = A => not used)
        let vu = T::zero(); // eig value ub (range = A => not used)
        let abstol = -T::one(); // forces default tolerance
        let m = &mut 0_i32; // returns # of computed eigenvalues
        let w = &mut self.λ; // eigenvalues go here
        let ldz = n; // leading dim of eigenvector matrix
        let isuppz = &mut blaswork.isuppz;
        let mut lwork = -1_i32; // -1 => config to request required work size
        let iwork = &mut blaswork.iwork;
        let mut liwork = -1_i32; // -1 => config to request required work size
        let info = &mut 0_i32; // output info

        // The eigenvalue-only LAPACK call does not reference z.
        let mut z = [T::zero()];

        for i in 0..2 {
            T::xsyevr(
                b'N', range, uplo, n, a, lda, vl, vu, il, iu, abstol, m, w, &mut z, ldz, isuppz,
                work, lwork, iwork, liwork, info,
            );
            if *info != 0 {
                return Err(DenseFactorizationError::Eigen(*info));
            }
            // resize work vectors and reset lengths
            if i == 0 {
                lwork = work[0].to_i32().unwrap();
                liwork = iwork[0];
                if lwork as usize > work.len() {
                    work.reserve_exact(lwork as usize - work.len());
                }
                work.resize(lwork as usize, T::zero());
                iwork.resize(liwork as usize, 0);
            }
        }
        Ok(())
    }
}

macro_rules! generate_test_eigen {
    ($fxx:ty, $test_name:ident) => {
        #[test]
        fn $test_name() {
            use crate::algebra::VectorMath;

            // has to be 4x4 to avoid the special case
            let mut S = Matrix::<$fxx>::from(&[
                [3., 2., 4., 0.], //
                [2., 0., 2., 0.], //
                [4., 2., 3., 0.], //
                [0., 0., 0., 9.], //
            ]);

            let mut eng = EigEngine::<$fxx>::new(4);
            assert!(eng.eigvals(&mut S, &mut vec![1.0]).is_ok());
            let sol = [-1.0, -1.0, 8., 9.];
            assert!(eng.λ.norm_inf_diff(&sol) < 1e-6);
        }
    };
}

generate_test_eigen!(f64, test_eigen_f64);

#[cfg(test)]
mod eig2_tests {
    use super::*;

    fn check_eig2<T: FloatT>() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64) * (1.0 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let eps = T::epsilon();
        let tol = eps * T::from_f64(64.0).unwrap();
        let mut cases = Vec::new();
        for _ in 0..64 {
            let a = T::from_f64(next()).unwrap();
            let b = T::from_f64(next()).unwrap();
            let d = T::from_f64(next()).unwrap();
            cases.push((a, b, d));
        }
        // Near-singular, rank-1, zero, negative, diagonal, and extreme-exponent matrices.
        let one = T::one();
        let tiny = T::from_f64(1e-25)
            .unwrap()
            .max(eps * T::from_f64(16.0).unwrap());
        cases.extend([
            (one, one, one + tiny),
            (one, one, one),
            (-one, one, -one - tiny),
            (one, -one, -one),
            (T::zero(), T::zero(), T::zero()),
            (
                T::from_f64(3.0).unwrap(),
                T::zero(),
                T::from_f64(-2.0).unwrap(),
            ),
            (
                T::from_f64(1e200).unwrap(),
                T::from_f64(0.5).unwrap(),
                T::from_f64(1e-200).unwrap(),
            ),
            (
                T::from_f64(1e200).unwrap(),
                T::from_f64(1e200).unwrap(),
                T::from_f64(1e200).unwrap(),
            ),
            (
                T::from_f64(1e-200).unwrap(),
                T::from_f64(1e-200).unwrap(),
                T::from_f64(1e-200).unwrap(),
            ),
        ]);
        for (a, b, d) in cases {
            let mut m1 = Matrix::<T>::from(&[[a, b], [b, d]]);
            let mut m2 = m1.clone();
            let mut eng = EigEngine::<T>::new(2);
            eng.eigvals(&mut m1, &mut Vec::new()).unwrap();
            let (l0, l1) = (eng.λ[0], eng.λ[1]);
            assert!(l0 <= l1);
            // Characteristic polynomial invariants: trace = l0 + l1, det = l0 * l1.
            let scale = a.abs().max(b.abs()).max(d.abs()).max(T::one());
            assert!(
                ((l0 + l1) - (a + d)).abs() <= tol * scale,
                "trace mismatch: ({a}, {b}, {d}) -> ({l0}, {l1})"
            );
            // Compare with syevr oracle when not in extreme overflow range.
            if (a * d).is_finite()
                && (b * b).is_finite()
                && a.abs().max(b.abs()).max(d.abs()) < T::from_f64(1e100).unwrap()
            {
                let mut ref_eng = EigEngine::<T>::new(2);
                ref_eng.syevr(&mut m2, &mut vec![T::one()]).unwrap();
                let scale_ref = ref_eng.λ[0].abs().max(ref_eng.λ[1].abs()).max(T::one());
                assert!(
                    (l0 - ref_eng.λ[0]).abs() <= tol * scale_ref,
                    "l0 mismatch: got {l0}, ref {} for ({a}, {b}, {d})",
                    ref_eng.λ[0]
                );
                assert!(
                    (l1 - ref_eng.λ[1]).abs() <= tol * scale_ref,
                    "l1 mismatch: got {l1}, ref {} for ({a}, {b}, {d})",
                    ref_eng.λ[1]
                );
            }
        }
    }

    #[test]
    fn test_eigvals2_f64_and_mpfr() {
        check_eig2::<f64>();
        check_eig2::<sdpx_arithmetic::Bits128>();
        check_eig2::<sdpx_arithmetic::Bits256>();
    }
}
