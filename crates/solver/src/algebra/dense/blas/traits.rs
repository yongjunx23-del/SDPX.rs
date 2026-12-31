#![cfg_attr(rustfmt, rustfmt_skip)]
#![allow(clippy::too_many_arguments, missing_docs)]

// Standard imports via blas-lapack-rs crates. The solver crate has no Python
// runtime dependency; the public language boundary is the separate native ABI.
#[cfg(feature = "sdp-openblas")]
extern crate blas_src;
#[cfg(feature = "sdp-openblas")]
extern crate lapack_src;
use lapack::*;
use blas::*;

pub trait BlasFloatT:
    private::BlasFloatSealed
    + XsyevrScalar
    + XpotrfScalar
    + XgesvdScalar
    + XgemmScalar
    + XsymvScalar
    + XsyrkScalar
    + Xsyr2kScalar
{}

impl BlasFloatT for f64 {}

mod private {
  pub trait BlasFloatSealed {}
  impl BlasFloatSealed for f64 {}
}


// --------------------------------------
// ?syevr : Symmetric eigen decomposition
// --------------------------------------

pub trait XsyevrScalar: Sized {
    fn xsyevr(
        jobz: u8, range: u8, uplo: u8, n: i32, a: &mut [Self], lda: i32, vl: Self, vu: Self, il: i32, iu: i32,
        abstol: Self, m: &mut i32, w: &mut [Self], z: &mut [Self], ldz: i32, isuppz: &mut [i32],
        work: &mut [Self], lwork: i32, iwork: &mut [i32], liwork: i32, info: &mut i32,
    );
}

#[inline]
fn blas_mat_ok(len: usize, rows: i32, cols: i32, ld: i32) -> bool {
    if rows < 0 || cols < 0 || ld < 1 {
        return false;
    }
    let (r, c, l) = (rows as usize, cols as usize, ld as usize);
    if l < r {
        return false;
    }
    if r == 0 || c == 0 {
        return true;
    }
    (c - 1)
        .checked_mul(l)
        .and_then(|off| off.checked_add(r))
        .is_some_and(|need| len >= need)
}

#[inline]
fn blas_vec_ok(len: usize, n: i32, inc: i32) -> bool {
    if n < 0 || inc == 0 {
        return false;
    }
    let nu = n as usize;
    if nu == 0 {
        return true;
    }
    let step = inc.unsigned_abs() as usize;
    (nu - 1)
        .checked_mul(step)
        .and_then(|off| off.checked_add(1))
        .is_some_and(|need| len >= need)
}

impl XsyevrScalar for f64 {
    fn xsyevr(
        jobz: u8, range: u8, uplo: u8, n: i32, a: &mut [Self], lda: i32, vl: Self, vu: Self, il: i32, iu: i32,
        abstol: Self, m: &mut i32, w: &mut [Self], z: &mut [Self], ldz: i32, isuppz: &mut [i32],
        work: &mut [f64], lwork: i32, iwork: &mut [i32], liwork: i32, info: &mut i32,
    ) {
        let jobz = jobz.to_ascii_uppercase();
        let range = range.to_ascii_uppercase();
        let uplo = uplo.to_ascii_uppercase();
        let wantz = jobz == b'V';
        if jobz != b'N' && jobz != b'V' {
            *info = -1;
            return;
        }
        if !matches!(range, b'A' | b'V' | b'I') {
            *info = -2;
            return;
        }
        if uplo != b'L' && uplo != b'U' {
            *info = -3;
            return;
        }
        if n < 0 {
            *info = -4;
            return;
        }
        if !blas_mat_ok(a.len(), n, n, lda) {
            *info = -6;
            return;
        }
        if range == b'V' && n > 0 && !(vu > vl) {
            *info = -8;
            return;
        }
        if range == b'I' {
            if n == 0 {
                if il != 1 {
                    *info = -9;
                    return;
                }
                if iu != 0 {
                    *info = -10;
                    return;
                }
            } else {
                if il < 1 || il > n {
                    *info = -9;
                    return;
                }
                if iu < il || iu > n {
                    *info = -10;
                    return;
                }
            }
        }
        let min_ldz = if wantz { n.max(1) } else { 1 };
        if ldz < min_ldz {
            *info = -15;
            return;
        }
        let lquery = lwork == -1 || liwork == -1;
        let min_lwork = if n <= 1 {
            Some(1i32)
        } else {
            26i32.checked_mul(n)
        };
        let min_liwork = if n <= 1 {
            Some(1i32)
        } else {
            10i32.checked_mul(n)
        };
        if lquery {
            if work.is_empty() {
                *info = -18;
                return;
            }
            if iwork.is_empty() {
                *info = -20;
                return;
            }
        } else {
            if min_lwork.is_none_or(|mw| lwork < mw) || work.len() < lwork as usize {
                *info = -18;
                return;
            }
            if min_liwork.is_none_or(|mi| liwork < mi) || iwork.len() < liwork as usize {
                *info = -20;
                return;
            }
        }
        let nu = n as usize;
        if !lquery {
            if w.len() < nu {
                *info = -13;
                return;
            }
            if wantz {
                let z_cols = if range == b'I' {
                    if n == 0 { 0 } else { iu - il + 1 }
                } else {
                    n
                };
                if !blas_mat_ok(z.len(), n, z_cols, ldz) {
                    *info = -15;
                    return;
                }
                if nu > 0 && isuppz.len() < 2 * nu {
                    *info = -16;
                    return;
                }
            }
        }
        unsafe {
            dsyevr(
                jobz, range, uplo, n, a, lda, vl, vu, il, iu, abstol, m,
                w, z, ldz, isuppz, work, lwork, iwork, liwork, info,
            );
        }
    }
}

// --------------------------------------
// ?potrf : Cholesky decomposition
// --------------------------------------

pub trait XpotrfScalar: Sized {
    fn xpotrf(
        uplo: u8, n: i32, a: &mut [Self], lda: i32, info: &mut i32
    );
    /// Pool-parallel variant of [`Self::xpotrf`]; falls back to [`Self::xpotrf`] for native types.
    fn xpotrf_pool(
        uplo: u8, n: i32, a: &mut [Self], lda: i32, info: &mut i32, _pool: Option<&rayon::ThreadPool>,
    ) {
        Self::xpotrf(uplo, n, a, lda, info);
    }
    /// Fail-fast pool-parallel Cholesky for preconditioning: skips the unblocked
    /// Level-2 retry after a recursive Level-3 pivot failure (caller already
    /// rejects ill-conditioned factors). Defaults to [`Self::xpotrf_pool`].
    fn xpotrf_pool_fast(
        uplo: u8, n: i32, a: &mut [Self], lda: i32, info: &mut i32, pool: Option<&rayon::ThreadPool>,
    ) {
        Self::xpotrf_pool(uplo, n, a, lda, info, pool);
    }
    /// Solve L*X=B (or L'*X=B), with a square lower-triangular factor.
    /// MPFR uses recursive Level-3 RNS-BLAS halving above `n = 96` (`n = 64` at
    /// `>= 512` bits) when `nrhs >= 16` and unit-stride row-staged `dot_slices`
    /// in the basecase; native types use BLAS `dtrsm`.
    fn xtrsm_lower(n: usize, a: &[Self], b: &mut [Self], transpose: bool)
    where Self: crate::algebra::FloatT {
        Self::xtrsm_lower_pool(n, a, b, transpose, None);
    }
    /// Pool-parallel variant of [`Self::xtrsm_lower`].
    fn xtrsm_lower_pool(
        n: usize, a: &[Self], b: &mut [Self], transpose: bool, pool: Option<&rayon::ThreadPool>,
    )
    where Self: crate::algebra::FloatT {
        use rayon::prelude::*;
        if n == 0 { return; }
        assert_eq!(a.len(), n*n);
        assert_eq!(b.len() % n, 0);
        let rhs = b.len() / n;
        if rhs == 0 { return; }
        // Single-RHS triangular solves divide directly without scratch allocation.
        if rhs == 1 {
            for step in 0..n {
                let i = if transpose { n - 1 - step } else { step };
                let solved = if transpose {
                    Self::dot_slices(&a[i * n + i + 1..(i + 1) * n], &b[i + 1..n])
                } else {
                    Self::dot_fma((0..i).map(|k| (&a[i + k * n], &b[k])))
                };
                b[i] = (b[i] - solved) / a[i + i * n];
            }
            return;
        }
        // Basecase multi-RHS operating directly on strided `(a, lda)` and `(b, ldb)`:
        // caches safe diagonal reciprocals and, for `L*X=B`, stages L's strict lower
        // triangle in packed row-major order so every inner dot is unit-stride `dot_slices`.
        fn solve_base<T: crate::algebra::FloatT>(
            n: usize, rhs: usize, a: &[T], lda: usize, b: &mut [T], ldb: usize, transpose: bool,
        ) {
            let b_used = (rhs - 1) * ldb + n;
            let b = &mut b[..b_used];
            crate::algebra::scratch::with_scratch(|(inv_diag, l_rows): &mut (Vec<T>, Vec<T>)| {
                inv_diag.clear();
                inv_diag.reserve(n);
                for i in 0..n {
                    let inv = a[i + i * lda].recip();
                    inv_diag.push(if inv.is_finite() && !inv.is_zero() { inv } else { T::zero() });
                }
                if !transpose {
                    l_rows.clear();
                    l_rows.reserve(n * (n - 1) / 2);
                    for i in 0..n {
                        for k in 0..i {
                            l_rows.push(a[i + k * lda]);
                        }
                    }
                }
                let inv_slice: &[T] = inv_diag;
                let l_slice: &[T] = l_rows;
                let solve = |column: &mut [T]| {
                    if transpose {
                        for i in (0..n).rev() {
                            let solved = T::dot_slices(&a[i * lda + i + 1..i * lda + n], &column[i + 1..n]);
                            let inv = inv_slice[i];
                            column[i] = if !inv.is_zero() {
                                (column[i] - solved) * inv
                            } else {
                                (column[i] - solved) / a[i + i * lda]
                            };
                        }
                    } else {
                        for i in 0..n {
                            let row_off = i * i.saturating_sub(1) / 2;
                            let solved = T::dot_slices(&l_slice[row_off..row_off + i], &column[..i]);
                            let inv = inv_slice[i];
                            column[i] = if !inv.is_zero() {
                                (column[i] - solved) * inv
                            } else {
                                (column[i] - solved) / a[i + i * lda]
                            };
                        }
                    }
                };
                let tasks = sdpx_arithmetic::inner_parallel::tasks(
                    (n * n * rhs) as u128 / 2 * sdpx_arithmetic::inner_parallel::weight(T::precision_bits()),
                    rhs,
                );
                if tasks > 1 {
                    b.par_chunks_mut(ldb).with_min_len(rhs.div_ceil(tasks)).for_each(solve);
                } else {
                    b.chunks_mut(ldb).for_each(solve);
                }
            });
        }
        // Recursive Level-3 halving for large wide-precision multi-RHS solves:
        // moves >75% of flops into RNS-BLAS `xgemm`/`xgemm_pool` with a single reused scratch buffer.
        let trsm_base = if Self::precision_bits() >= 512 { 64 } else { 96 };
        if Self::IS_MPFR && n > trsm_base && rhs >= 16 {
            fn solve_rec<T: crate::algebra::FloatT>(
                n: usize, rhs: usize, a: &[T], lda: usize, b: &mut [T], ldb: usize, transpose: bool,
                prod: &mut [T], base: usize, pool: Option<&rayon::ThreadPool>,
            ) {
                if n <= base {
                    solve_base(n, rhs, a, lda, b, ldb, transpose);
                    return;
                }
                let (n1, n2) = (n / 2, n - n / 2);
                if !transpose {
                    solve_rec(n1, rhs, a, lda, b, ldb, false, prod, base, pool);
                    let p = &mut prod[..n2 * rhs];
                    match pool.filter(|pl| pl.current_num_threads() > 1) {
                        Some(pl) => T::xgemm_pool(
                            b'N', b'N', n2 as i32, rhs as i32, n1 as i32,
                            T::one(), &a[n1..], lda as i32, b, ldb as i32,
                            T::zero(), p, n2 as i32, pl, 32,
                        ),
                        None => T::xgemm(
                            b'N', b'N', n2 as i32, rhs as i32, n1 as i32,
                            T::one(), &a[n1..], lda as i32, b, ldb as i32,
                            T::zero(), p, n2 as i32,
                        ),
                    }
                    for c in 0..rhs {
                        let dst = &mut b[c * ldb + n1..c * ldb + n];
                        let src = &p[c * n2..(c + 1) * n2];
                        for (d, &v) in dst.iter_mut().zip(src) { *d -= v; }
                    }
                    solve_rec(n2, rhs, &a[n1 + n1 * lda..], lda, &mut b[n1..], ldb, false, prod, base, pool);
                } else {
                    solve_rec(n2, rhs, &a[n1 + n1 * lda..], lda, &mut b[n1..], ldb, true, prod, base, pool);
                    let p = &mut prod[..n1 * rhs];
                    match pool.filter(|pl| pl.current_num_threads() > 1) {
                        Some(pl) => T::xgemm_pool(
                            b'T', b'N', n1 as i32, rhs as i32, n2 as i32,
                            T::one(), &a[n1..], lda as i32, &b[n1..], ldb as i32,
                            T::zero(), p, n1 as i32, pl, 32,
                        ),
                        None => T::xgemm(
                            b'T', b'N', n1 as i32, rhs as i32, n2 as i32,
                            T::one(), &a[n1..], lda as i32, &b[n1..], ldb as i32,
                            T::zero(), p, n1 as i32,
                        ),
                    }
                    for c in 0..rhs {
                        let dst = &mut b[c * ldb..c * ldb + n1];
                        let src = &p[c * n1..(c + 1) * n1];
                        for (d, &v) in dst.iter_mut().zip(src) { *d -= v; }
                    }
                    solve_rec(n1, rhs, a, lda, b, ldb, true, prod, base, pool);
                }
            }
            let max_prod = (n - n / 2) * rhs;
            crate::algebra::scratch::with_scratch(|prod: &mut Vec<Self>| {
                prod.resize(max_prod, Self::zero());
                solve_rec(n, rhs, a, n, b, n, transpose, &mut prod[..max_prod], trsm_base, pool);
            });
            return;
        }
        solve_base(n, rhs, a, n, b, n, transpose);
    }
}

impl XpotrfScalar for f64 {
    fn xpotrf(uplo: u8, n: i32, a: &mut [Self], lda: i32, info: &mut i32) {
        if !matches!(uplo, b'L' | b'l' | b'U' | b'u') {
            *info = -1;
            return;
        }
        if n < 0 {
            *info = -2;
            return;
        }
        let nu = n as usize;
        if lda < 1 || (lda as usize) < nu {
            *info = -4;
            return;
        }
        if nu == 0 {
            *info = 0;
            return;
        }
        let needed = (nu - 1)
            .checked_mul(lda as usize)
            .and_then(|off| off.checked_add(nu));
        if needed.is_none_or(|req| a.len() < req) {
            *info = -4;
            return;
        }
        unsafe { dpotrf(uplo, n, a, lda, info); }
    }
    fn xtrsm_lower(n: usize, a: &[Self], b: &mut [Self], transpose: bool) {
        if n == 0 { return; }
        assert_eq!(a.len(), n * n);
        assert_eq!(b.len() % n, 0);
        let rows = i32::try_from(n).unwrap();
        let cols = i32::try_from(b.len() / n).unwrap();
        unsafe {
            dtrsm(
                b'L', b'L', if transpose { b'T' } else { b'N' }, b'N',
                rows, cols, 1.0, a, rows, b, rows,
            );
        }
    }
    fn xtrsm_lower_pool(
        n: usize, a: &[Self], b: &mut [Self], transpose: bool, _pool: Option<&rayon::ThreadPool>,
    ) {
        Self::xtrsm_lower(n, a, b, transpose);
    }
}


// --------------------------------------
// ?gesvd : SVD (QR method)
// --------------------------------------

pub trait XgesvdScalar: Sized {
    fn xgesvd(
        jobu: u8, jobvt: u8,m: i32, n: i32, a: &mut [Self], lda: i32,
        s: &mut [Self], u: &mut [Self], ldu: i32, vt: &mut [Self], ldvt: i32,
        work: &mut [Self], lwork: i32, info: &mut i32
    );
}

impl XgesvdScalar for f64 {
    fn xgesvd(
        jobu: u8, jobvt: u8, m: i32, n: i32, a: &mut [Self], lda: i32,
        s: &mut [Self], u: &mut [Self], ldu: i32, vt: &mut [Self], ldvt: i32,
        work: &mut [Self], lwork: i32, info: &mut i32,
    ) {
        let jobu = jobu.to_ascii_uppercase();
        let jobvt = jobvt.to_ascii_uppercase();
        if !matches!(jobu, b'A' | b'S' | b'O' | b'N') {
            *info = -1;
            return;
        }
        if !matches!(jobvt, b'A' | b'S' | b'O' | b'N') || (jobu == b'O' && jobvt == b'O') {
            *info = -2;
            return;
        }
        if m < 0 {
            *info = -3;
            return;
        }
        if n < 0 {
            *info = -4;
            return;
        }
        if !blas_mat_ok(a.len(), m, n, lda) {
            *info = -6;
            return;
        }
        let min_mn = m.min(n);
        let max_mn = m.max(n);
        let min_ldu = if matches!(jobu, b'A' | b'S') { m.max(1) } else { 1 };
        if ldu < min_ldu {
            *info = -9;
            return;
        }
        let min_ldvt = match jobvt {
            b'A' => n.max(1),
            b'S' => min_mn.max(1),
            _ => 1,
        };
        if ldvt < min_ldvt {
            *info = -11;
            return;
        }
        // Standard LAPACK DGESVD algorithmic minimum:
        // - Path 1 (m >= n, jobu == 'N') and Path 1t (n > m, jobvt == 'N'): max(1, 5*min(m,n))
        // - All other paths: max(1, 3*min(m,n) + max(m,n), 5*min(m,n))
        let min_lwork = if min_mn == 0 {
            Some(1i32)
        } else if (m >= n && jobu == b'N') || (n > m && jobvt == b'N') {
            5i32.checked_mul(min_mn).map(|b| 1i32.max(b))
        } else {
            let t1 = 3i32.checked_mul(min_mn).and_then(|v| v.checked_add(max_mn));
            let t2 = 5i32.checked_mul(min_mn);
            t1.zip(t2).map(|(a, b)| 1i32.max(a).max(b))
        };
        if lwork == -1 {
            if work.is_empty() {
                *info = -13;
                return;
            }
        } else if min_lwork.is_none_or(|mw| lwork < mw) || work.len() < lwork as usize {
            *info = -13;
            return;
        }
        if lwork != -1 {
            if s.len() < min_mn as usize {
                *info = -7;
                return;
            }
            let u_cols = match jobu {
                b'A' => m,
                b'S' => min_mn,
                _ => 0,
            };
            if u_cols > 0 && !blas_mat_ok(u.len(), m, u_cols, ldu) {
                *info = -9;
                return;
            }
            let vt_rows = match jobvt {
                b'A' => n,
                b'S' => min_mn,
                _ => 0,
            };
            if vt_rows > 0 && !blas_mat_ok(vt.len(), vt_rows, n, ldvt) {
                *info = -11;
                return;
            }
        }
        unsafe {
            dgesvd(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info);
        }
    }
}


// --------------------------------------
// ?gemm : matrix matrix multiply
// --------------------------------------

pub trait XgemmScalar: Sized {
    fn xgemm(
        transa: u8, transb: u8, m: i32, n: i32, k: i32, alpha: Self, a: &[Self],
        lda: i32, b: &[Self], ldb: i32, beta: Self, c: &mut [Self], ldc: i32
    );
    // Native BLAS retains one opaque call; MPFR overrides with disjoint output
    // tiles in this caller-owned pool, without changing scalar accumulation.
    fn xgemm_pool(
        transa: u8, transb: u8, m: i32, n: i32, k: i32, alpha: Self, a: &[Self],
        lda: i32, b: &[Self], ldb: i32, beta: Self, c: &mut [Self], ldc: i32,
        _pool: &rayon::ThreadPool, _column_tile: usize
    ) { Self::xgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc); }
    // Full exact product `op(a)·op(b)` into `c` (ldc = m) with optional constant
    // `cache_b` residue cache. Only exact residue-BLAS implements it; `false`
    // means nothing was written.
    fn xgemm_exact(
        _transa: u8, _transb: u8, _m: usize, _n: usize, _k: usize, _a: &[Self], _lda: usize,
        _b: &[Self], _ldb: usize, _c: &mut [Self], _pool: Option<&rayon::ThreadPool>,
        _cache_b: Option<&mut ResidueCache>
    ) -> bool { false }
    // Like `xgemm_exact`, accumulating `c += op(a)·op(b)` directly during CRT
    // writeback (avoids a separate full-output staging buffer + scatter pass).
    fn xgemm_exact_add(
        _transa: u8, _transb: u8, _m: usize, _n: usize, _k: usize, _a: &[Self], _lda: usize,
        _b: &[Self], _ldb: usize, _c: &mut [Self], _pool: Option<&rayon::ThreadPool>,
        _cache_b: Option<&mut ResidueCache>
    ) -> bool { false }
    // Upper triangle (`i <= j`) of `op(a)·op(b)` into `c` when the exact
    // product is known to be symmetric. Square outputs of length n*(n+1)/2
    // are packed by column; other outputs use ldc = m. Only exact residue-BLAS
    // kernel implements it; `false` means nothing was written.
    // `cache_b` optionally keeps `b`'s residues when it is a constant operand.
    fn xgemm_upper_exact(
        _transa: u8, _transb: u8, _m: usize, _n: usize, _k: usize, _a: &[Self], _lda: usize,
        _b: &[Self], _ldb: usize, _c: &mut [Self], _pool: Option<&rayon::ThreadPool>,
        _cache_b: Option<&mut ResidueCache>
    ) -> bool { false }
    // Upper triangle of Σ zᵀ·y over `(y, d, columns)` blocks (`y` column-major
    // `d.len() × columns.len()` over sorted global columns, `z = diag(d)·y`
    // rounded entrywise), each entry the exact sum rounded once into
    // `c[i + j*m]` (`i <= j`).
    // Use the output only on success: `false` may leave partial writes.
    fn xgemm_blocks_upper_exact(
        _m: usize, _blocks: &[(&[Self], &[Self], &[usize])], _c: &mut [Self],
        _pool: Option<&rayon::ThreadPool>
    ) -> bool { false }
    // Upper triangle of `bᵀ·b` for a row-major `k × m` operand `b`, each entry
    // the exact sum rounded once into `c[i + j*m]` (`i <= j`).
    // Use the output only on success: `false` may leave partial writes.
    fn xsyrk_rows_upper_exact(
        _m: usize, _k: usize, _b: &[Self], _c: &mut [Self],
        _pool: Option<&rayon::ThreadPool>
    ) -> bool { false }
    // Upper triangle of `bᵀ·b` restricted to columns `columns`, written directly
    // into packed upper-triangle slice `c` of length `tri(columns.end) - tri(columns.start)`.
    fn xsyrk_rows_upper_packed_columns_exact(
        _m: usize, _k: usize, _columns: std::ops::Range<usize>, _b: &[Self], _c: &mut [Self],
        _pool: Option<&rayon::ThreadPool>
    ) -> bool { false }
    // As above, but repeatedly fill a reusable row panel. The first argument
    // to fill is its global row offset. Return the number of complete rows
    // produced so no variable-height block straddles a tile.
    // Each selected column gets every inner term before its single rounding.
    fn xsyrk_row_panels_exact(
        _m: usize, _k: usize, _columns: std::ops::Range<usize>, _panel: &mut [Self], _c: &mut [Self],
        _pool: Option<&rayon::ThreadPool>, _fill: &mut dyn FnMut(usize, &mut [Self]) -> usize,
    ) -> bool { false }
    // Upper triangle of `aᵀ·diag(d)·a` for a constant column-major `k × m`
    // operand `a` (its residues kept in `cache_a`), each entry the exact sum
    // rounded once. Reset `cache_a` whenever `a` changes.
    // Only the exact residue kernel implements it. Use the output only on
    // success: `false` may leave partial writes.
    fn diag_congruence_upper_exact(
        _m: usize, _k: usize, _a: &[Self], _d: &[Self], _c: &mut [Self],
        _pool: Option<&rayon::ThreadPool>, _cache_a: &mut ResidueCache
    ) -> bool { false }
    // Whether the exact residue-BLAS kernel applies to this shape at four
    // limbs and above (the gate of the quadratic forms).
    fn residue_blas_applies(_m: usize, _n: usize, _k: usize) -> bool { false }
    // Whether residue kernels amortize their encoding for an exact `d × d`
    // Gram of `k` terms per entry (`exact_gram_upper`, the rows SYRK and the
    // blocked upper products); contiguous exact dots below it. A `cached`
    // constant operand re-encodes only its weights.
    fn residue_gram_applies(_d: usize, _k: usize, _cached: bool) -> bool { false }
    // Whether `xgemm_upper_exact` (and the matching `xgemm` path) uses the
    // exact residue-BLAS kernel for this shape.
    fn residue_product_applies(_m: usize, _n: usize, _k: usize) -> bool { false }
    // `v[k] = Σ_{i≤j} c_ij·x_t·q_ik·q_jk` (svec `x`, `c_ij = sqrt2` off the
    // diagonal) for `q` of size h × kmax, rounded once from the exact value.
    // Passing scale 2 instead of sqrt2 accepts an unscaled packed symmetric X.
    // `abs_q` evaluates the form on |q| while reading (and caching) q itself.
    fn xsvec_quadratic_exact(
        _h: usize, _kmax: usize, _q: &[Self], _abs_q: bool, _x: &[Self], _sqrt2: Self,
        _pool: Option<&rayon::ThreadPool>, _out: &mut [Self], _cache_q: Option<&mut ResidueCache>
    ) -> bool where Self: Sized { false }
    // Selected q_aᵀ X q_b values for symmetric, unscaled packed X, rounded
    // once from each exact bilinear form. Use the outputs only on success.
    fn xsymmetric_bilinear_exact(
        _h: usize, _columns: usize, _q: &[Self], _x: &[Self],
        _pairs: &[(usize, usize)], _out: &mut [Self], _cache_q: &mut ResidueCache
    ) -> bool { false }
    // `op(a)·x·op(a)ᵀ` (m × m, x is k × k) rounded once from the exact value
    // into `c` (ldc = m); upper triangle only when `upper_only`.
    fn xcongruence_exact(
        _transa: u8, _m: usize, _k: usize, _a: &[Self], _lda: usize, _x: &[Self], _ldx: usize,
        _c: &mut [Self], _upper_only: bool, _pool: Option<&rayon::ThreadPool>,
        _cache_a: Option<&mut ResidueCache>
    ) -> bool { false }
    /// Residue-resident `Q = diag_add + sum_b P_b^T P_b` -> Tiled Cholesky
    /// (`R^T R = D Q D`, `D = diag(2^{-exponents})`), avoiding floating-point
    /// materialization of `Q`. Returns `Some((exponents, r_upper))` on success.
    fn xresidue_gram_cholesky(
        _blocks: &[(&[Self], &[usize], usize)],
        _diag_add: Option<&[Self]>,
        _n_cols: usize,
        _pool: Option<&rayon::ThreadPool>,
    ) -> Option<(Vec<i64>, Vec<Self>)>
    where
        Self: Sized,
    {
        None
    }

}

impl XgemmScalar for f64 {
    fn xgemm(
        transa: u8, transb: u8, m: i32, n: i32, k: i32, alpha: Self, a: &[Self],
        lda: i32, b: &[Self], ldb: i32, beta: Self, c: &mut [Self], ldc: i32,
    ) {
        assert!(matches!(transa, b'N' | b'n' | b'T' | b't' | b'C' | b'c'));
        assert!(matches!(transb, b'N' | b'n' | b'T' | b't' | b'C' | b'c'));
        assert!(m >= 0 && n >= 0 && k >= 0);
        let (ra, ca) = if matches!(transa, b'N' | b'n') { (m, k) } else { (k, m) };
        let (rb, cb) = if matches!(transb, b'N' | b'n') { (k, n) } else { (n, k) };
        assert!(blas_mat_ok(a.len(), ra, ca, lda));
        assert!(blas_mat_ok(b.len(), rb, cb, ldb));
        assert!(blas_mat_ok(c.len(), m, n, ldc));
        if m == 0 || n == 0 {
            return;
        }
        unsafe {
            dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
    }
    fn xgemm_pool(
        transa: u8, transb: u8, m: i32, n: i32, k: i32, alpha: Self, a: &[Self],
        lda: i32, b: &[Self], ldb: i32, beta: Self, c: &mut [Self], ldc: i32,
        pool: &rayon::ThreadPool, column_tile: usize,
    ) {
        let transa = transa.to_ascii_uppercase();
        let transb = transb.to_ascii_uppercase();
        assert!(matches!(transa, b'N' | b'T' | b'C'));
        assert!(matches!(transb, b'N' | b'T' | b'C'));
        assert!(m >= 0 && n >= 0 && k >= 0);
        let (ra, ca) = if transa == b'N' { (m, k) } else { (k, m) };
        let (rb, cb) = if transb == b'N' { (k, n) } else { (n, k) };
        assert!(blas_mat_ok(a.len(), ra, ca, lda));
        assert!(blas_mat_ok(b.len(), rb, cb, ldb));
        assert!(blas_mat_ok(c.len(), m, n, ldc));
        if m == 0 || n == 0 {
            return;
        }
        let (mu, nu, ku) = (m as usize, n as usize, k as usize);
        let (ldb_u, ldc_u) = (ldb as usize, ldc as usize);
        if pool.current_num_threads() <= 1
            || nu < 128
            || (mu as u128) * (nu as u128) * (ku as u128) < 128u128 * 128 * 128
            || c.len() < ldc_u.saturating_mul(nu)
        {
            return Self::xgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        }
        use rayon::prelude::*;
        let tile = column_tile.clamp(32, 64);
        let b_no_trans = transb == b'N';
        pool.install(|| {
            c[..ldc_u * nu]
                .par_chunks_mut(tile * ldc_u)
                .enumerate()
                .for_each(|(p, c_slab)| {
                    let j0 = p * tile;
                    let nb = c_slab.len() / ldc_u;
                    let b_off = if b_no_trans { j0 * ldb_u } else { j0 };
                    concurrent_f64_gemm(
                        transa, transb, mu, nb, ku, alpha, a, lda.max(0) as usize,
                        &b[b_off..], ldb_u, beta, c_slab, ldc_u,
                    );
                });
        });
    }
}

// --------------------------------------
// ?symv : matrix vector multiply (symmetric)
// --------------------------------------

pub trait XsymvScalar: Sized {
    fn xsymv(
        uplo: u8, n: i32, alpha: Self, a: &[Self], lda: i32,
        x: &[Self], incx: i32, beta: Self, y: &mut [Self], incy: i32
    );
}


impl XsymvScalar for f64 {
    fn xsymv(
        uplo: u8, n: i32, alpha: Self, a: &[Self], lda: i32,
        x: &[Self], incx: i32, beta: Self, y: &mut [Self], incy: i32,
    ) {
        assert!(matches!(uplo, b'L' | b'l' | b'U' | b'u'));
        assert!(n >= 0 && incx != 0 && incy != 0);
        assert!(blas_mat_ok(a.len(), n, n, lda));
        assert!(blas_vec_ok(x.len(), n, incx));
        assert!(blas_vec_ok(y.len(), n, incy));
        if n == 0 {
            return;
        }
        unsafe { dsymv(uplo, n, alpha, a, lda, x, incx, beta, y, incy); }
    }
}


// --------------------------------------
// ?syrk : symmetric rank k update
// --------------------------------------

/// Primitive BLAS implementations require dense output storage. MPFR also
/// accepts packed upper columns when `uplo = U`, `ldc = n` and
/// `c.len() = n * (n + 1) / 2`; `xsyrk_pool` uses the same layout.
pub trait XsyrkScalar: Sized {
    fn xsyrk(
        uplo: u8, trans: u8, n: i32, k: i32, alpha: Self,
        a: &[Self], lda: i32, beta: Self, c: &mut [Self], ldc: i32
    );
    fn xsyrk_pool(
        uplo: u8, trans: u8, n: i32, k: i32, alpha: Self,
        a: &[Self], lda: i32, beta: Self, c: &mut [Self], ldc: i32,
        _pool: &rayon::ThreadPool, _column_tile: usize
    ) { Self::xsyrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc); }

}


impl XsyrkScalar for f64 {
    fn xsyrk(
        uplo: u8, trans: u8, n: i32, k: i32, alpha: Self,
        a: &[Self], lda: i32, beta: Self, c: &mut [Self], ldc: i32,
    ) {
        assert!(matches!(uplo, b'L' | b'l' | b'U' | b'u'));
        assert!(matches!(trans, b'N' | b'n' | b'T' | b't' | b'C' | b'c'));
        assert!(n >= 0 && k >= 0);
        let (ra, ca) = if matches!(trans, b'N' | b'n') { (n, k) } else { (k, n) };
        assert!(blas_mat_ok(a.len(), ra, ca, lda));
        assert!(blas_mat_ok(c.len(), n, n, ldc));
        if n == 0 {
            return;
        }
        unsafe { dsyrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc); }
    }
    fn xsyrk_pool(
        uplo: u8, trans: u8, n: i32, k: i32, alpha: Self,
        a: &[Self], lda: i32, beta: Self, c: &mut [Self], ldc: i32,
        pool: &rayon::ThreadPool, column_tile: usize,
    ) {
        let uplo = uplo.to_ascii_uppercase();
        let trans = trans.to_ascii_uppercase();
        assert!(matches!(uplo, b'L' | b'U'));
        assert!(matches!(trans, b'N' | b'T' | b'C'));
        assert!(n >= 0 && k >= 0);
        let (ra, ca) = if trans == b'N' { (n, k) } else { (k, n) };
        assert!(blas_mat_ok(a.len(), ra, ca, lda));
        assert!(blas_mat_ok(c.len(), n, n, ldc));
        if n == 0 {
            return;
        }
        let (nu, ku) = (n as usize, k as usize);
        let (lda_u, ldc_u) = (lda as usize, ldc as usize);
        if pool.current_num_threads() <= 1
            || nu < 128
            || (nu as u128) * (nu as u128) * (ku as u128) < 128u128 * 128 * 128
            || uplo != b'U'
            || c.len() < ldc_u.saturating_mul(nu)
        {
            return Self::xsyrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
        }
        use rayon::prelude::*;
        let tile = column_tile.clamp(32, 64);
        let is_nt = trans == b'N';
        let (ta, tb) = if is_nt { (b'N', b'T') } else { (b'T', b'N') };
        pool.install(|| {
            c[..ldc_u * nu]
                .par_chunks_mut(tile * ldc_u)
                .enumerate()
                .for_each(|(p, c_slab)| {
                    let j0 = p * tile;
                    let nb = c_slab.len() / ldc_u;
                    let a_j0 = if is_nt { &a[j0..] } else { &a[j0 * lda_u..] };
                    if j0 > 0 {
                        concurrent_f64_gemm(
                            ta, tb, j0, nb, ku, alpha, a, lda_u,
                            a_j0, lda_u, beta, c_slab, ldc_u,
                        );
                    }
                    unsafe {
                        dsyrk(
                            b'U', trans, nb as i32, k, alpha, a_j0, lda,
                            beta, &mut c_slab[j0..], ldc,
                        );
                    }
                });
        });
    }
}

// --------------------------------------
// ?syrk : symmetric rank 2k update
// --------------------------------------

pub trait Xsyr2kScalar: Sized {
    fn xsyr2k(
        uplo: u8, trans: u8, n: i32, k: i32, alpha: Self, a: &[Self], lda: i32,
        b: &[Self], ldb: i32, beta: Self, c: &mut [Self], ldc: i32
    );
}


impl Xsyr2kScalar for f64 {
    fn xsyr2k(
        uplo: u8, trans: u8, n: i32, k: i32, alpha: Self, a: &[Self], lda: i32,
        b: &[Self], ldb: i32, beta: Self, c: &mut [Self], ldc: i32,
    ) {
        assert!(matches!(uplo, b'L' | b'l' | b'U' | b'u'));
        assert!(matches!(trans, b'N' | b'n' | b'T' | b't' | b'C' | b'c'));
        assert!(n >= 0 && k >= 0);
        let (ra, ca) = if matches!(trans, b'N' | b'n') { (n, k) } else { (k, n) };
        assert!(blas_mat_ok(a.len(), ra, ca, lda));
        assert!(blas_mat_ok(b.len(), ra, ca, ldb));
        assert!(blas_mat_ok(c.len(), n, n, ldc));
        if n == 0 {
            return;
        }
        unsafe { dsyr2k(uplo, trans, n, k, alpha, a, lda, b, ldb, beta, c, ldc); }
    }
}

// Inline MPFR precision modes share the dense provider boundary.
#[path = "mpfr/mod.rs"]
mod mpfr;
#[path = "rns_blas/mod.rs"]
mod rns_blas;
pub(crate) use rns_blas::microgemm::{concurrent_f64_gemm, gemm_f64_ab};
pub(crate) use rns_blas::trim_buffers as trim_rns_buffers;
pub(crate) use rns_blas::{
    active_rns_bits, measured_ways, planned_ways, split_hint, with_rns_bits, with_split_hint,
    ResidueCache,
};
