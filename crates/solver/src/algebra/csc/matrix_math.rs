use crate::algebra::*;
use std::iter::zip;

impl<T: FloatT> MatrixVectorMultiply<T> for CscMatrix<T> {
    fn gemv(&self, y: &mut [T], x: &[T], a: T, b: T) {
        _csc_axpby_N(self, y, x, a, b);
    }
}

impl<T: FloatT> MatrixVectorMultiply<T> for Adjoint<'_, CscMatrix<T>> {
    fn gemv(&self, y: &mut [T], x: &[T], a: T, b: T) {
        _csc_axpby_T(self.src, y, x, a, b);
    }
}

impl<T: FloatT> SymMatrixMath<T> for Symmetric<'_, CscMatrix<T>> {
    fn symv(&self, y: &mut [T], x: &[T], a: T, b: T) {
        _csc_symv_unsafe(self.src, self.uplo, y, x, a, b)
    }

    fn quad_form(&self, y: &[T], x: &[T]) -> T {
        _csc_quad_form(self.src, self.uplo, y, x)
    }
}

impl<T: FloatT> MatrixMath<T> for CscMatrix<T> {
    fn col_sums(&self, sums: &mut [T]) {
        assert_eq!(self.n, sums.len());
        for (col, sum) in sums.iter_mut().enumerate() {
            let rng = self.colptr[col]..self.colptr[col + 1];
            *sum = self.nzval[rng].sum();
        }
    }

    fn row_sums(&self, sums: &mut [T]) {
        assert_eq!(self.m, sums.len());
        sums.fill(T::zero());
        for (&row, &val) in zip(&self.rowval, &self.nzval) {
            sums[row] += val;
        }
    }

    fn col_norms(&self, norms: &mut [T]) {
        norms.fill(T::zero());
        self.col_norms_no_reset(norms);
    }

    fn col_norms_no_reset(&self, norms: &mut [T]) {
        assert_eq!(norms.len(), self.colptr.len() - 1);

        for (i, v) in norms.iter_mut().enumerate() {
            *v = self
                .nzval
                .iter()
                .take(self.colptr[i + 1])
                .skip(self.colptr[i])
                .fold(*v, |m, &nzval| T::max(m, T::abs(nzval)));
        }
    }

    fn col_norms_sym(&self, norms: &mut [T]) {
        norms.fill(T::zero());
        self.col_norms_sym_no_reset(norms);
    }

    fn col_norms_sym_no_reset(&self, norms: &mut [T]) {
        assert_eq!(norms.len(), self.colptr.len() - 1);

        for i in 0..norms.len() {
            for j in self.colptr[i]..self.colptr[i + 1] {
                let tmp = T::abs(self.nzval[j]);
                let r = self.rowval[j];
                norms[i] = T::max(norms[i], tmp);
                norms[r] = T::max(norms[r], tmp);
            }
        }
    }

    fn row_norms(&self, norms: &mut [T]) {
        norms.fill(T::zero());
        self.row_norms_no_reset(norms);
    }

    fn row_norms_no_reset(&self, norms: &mut [T]) {
        assert_eq!(self.rowval.len(), *self.colptr.last().unwrap());

        for (row, val) in zip(&self.rowval, &self.nzval) {
            norms[*row] = T::max(norms[*row], T::abs(*val));
        }
    }
}

impl<T: FloatT> MatrixMathMut<T> for CscMatrix<T> {
    //scalar mut operations
    fn scale(&mut self, c: T) {
        self.nzval.scale(c);
    }

    fn negate(&mut self) {
        self.nzval.negate();
    }

    fn lscale(&mut self, l: &[T]) {
        for (val, row) in zip(&mut self.nzval, &self.rowval) {
            *val *= l[*row];
        }
    }

    fn rscale(&mut self, r: &[T]) {
        let colptr = &self.colptr;
        let vals = &mut self.nzval;

        assert_eq!(vals.len(), *colptr.last().unwrap());
        for i in 0..self.n {
            vals[colptr[i]..colptr[i + 1]].scale(r[i]);
        }
    }

    fn lrscale(&mut self, l: &[T], r: &[T]) {
        assert_eq!(self.nzval.len(), *self.colptr.last().unwrap());

        for (col, &ri) in r.iter().enumerate() {
            let (first, last) = (self.colptr[col], self.colptr[col + 1]);
            let vals = &mut self.nzval[first..last];
            let rows = &self.rowval[first..last];

            for (val, row) in zip(vals, rows) {
                *val *= l[*row] * ri;
            }
        }
    }
}

#[inline]
fn scale_output<T: FloatT>(y: &mut [T], beta: T) {
    if beta.is_zero() {
        y.fill(T::zero());
    } else if beta == T::one() {
    } else if beta == -T::one() {
        y.negate();
    } else {
        y.scale(beta);
    }
}

#[cfg(test)]
#[allow(non_snake_case)]
fn _csc_symv_safe<T: FloatT>(
    A: &CscMatrix<T>,
    _uplo: MatrixTriangle,
    y: &mut [T],
    x: &[T],
    a: T,
    b: T,
) {
    // NB: this function works identically regardless of uplo.  Implemented
    // this for for consistency with _csc_quad_form interface

    scale_output(y, b);

    assert!(x.len() == A.n);
    assert!(y.len() == A.n);
    assert!(A.n == A.m);

    for (col, &xcol) in x.iter().enumerate() {
        let first = A.colptr[col];
        let last = A.colptr[col + 1];
        let rows = &A.rowval[first..last];
        let nzvals = &A.nzval[first..last];

        for (&row, &Aij) in zip(rows, nzvals) {
            y[row] += a * Aij * xcol;

            if row != col {
                //don't double up on the diagonal
                y[col] += a * Aij * x[row];
            }
        }
    }
}

// Safety: The function below checks that x and y are compatible with
// the dimensions of A, so safety is assured so long as the the matrix
// A as rowval and colptr arrays that are consistent with its dimension.
// A bounds checked version is provided above.
//
// This `unsafe`d version is preferred to the multiplication K*x, with K
// the symmetric KKT matrix, and is used heavily in iterative refinement of
// direct linear solves.
#[allow(non_snake_case)]
fn _csc_symv_unsafe<T: FloatT>(
    A: &CscMatrix<T>,
    _uplo: MatrixTriangle,
    y: &mut [T],
    x: &[T],
    a: T,
    b: T,
) {
    // NB: this function works identically regardless of uplo.  Implemented
    // this for for consistency with _csc_quad_form interface

    scale_output(y, b);

    assert!(x.len() == A.n);
    assert!(y.len() == A.n);
    assert!(A.n == A.m);
    unsafe {
        for col in 0..A.n {
            symv_column(A, col, y, x, a);
        }
    }
}

#[inline(always)]
unsafe fn symv_column<T: FloatT>(A: &CscMatrix<T>, col: usize, y: &mut [T], x: &[T], a: T) {
    let first = *A.colptr.get_unchecked(col);
    let last = *A.colptr.get_unchecked(col + 1);
    let xcol = *x.get_unchecked(col);
    // y[col] is held in a register: within this column it is written
    // only here, so the operation sequence on it is unchanged.
    let mut ycol = *y.get_unchecked(col);
    let rows = &A.rowval[first..last];
    let vals = &A.nzval[first..last];
    if a == T::one() {
        for (&row, &Aij) in zip(rows, vals) {
            if row == col {
                ycol += Aij * xcol;
            } else {
                *y.get_unchecked_mut(row) += Aij * xcol;
                ycol += Aij * (*x.get_unchecked(row));
            }
        }
    } else if a == -T::one() {
        for (&row, &Aij) in zip(rows, vals) {
            let v = -Aij;
            if row == col {
                ycol += v * xcol;
            } else {
                *y.get_unchecked_mut(row) += v * xcol;
                ycol += v * (*x.get_unchecked(row));
            }
        }
    } else {
        for (&row, &Aij) in zip(rows, vals) {
            let v = a * Aij;
            if row == col {
                ycol += v * xcol;
            } else {
                *y.get_unchecked_mut(row) += v * xcol;
                ycol += v * (*x.get_unchecked(row));
            }
        }
    }
    *y.get_unchecked_mut(col) = ycol;
}

/// Most adjacent columns one [`SymvRuns`] run sweeps together.
const SYMV_RUN: usize = 4;
/// Shortest off-diagonal column worth a run (LP_agg's runs of 16-19 rows
/// cost 6%).
const SYMV_RUN_ROWS: usize = 64;

/// Runs of adjacent long columns of an upper CSC triangle whose off-diagonal
/// rows all lie above the run and mostly coincide (dense constraint rows of
/// an augmented KKT), each column's diagonal (if stored) last. A run keeps
/// its merged row list and, per merged row, the mask of columns storing it;
/// [`csc_symv_runs`] sweeps the run's columns together.
#[derive(Default)]
pub(crate) struct SymvRuns {
    /// First column, column count and merged row range.
    runs: Vec<(usize, usize, std::ops::Range<usize>)>,
    rows: Vec<usize>,
    masks: Vec<u8>,
}

impl SymvRuns {
    pub(crate) fn new<T>(a: &CscMatrix<T>) -> Self {
        let off = |j: usize| {
            let (p, q) = (a.colptr[j], a.colptr[j + 1]);
            &a.rowval[p..if q > p && a.rowval[q - 1] == j {
                q - 1
            } else {
                q
            }]
        };
        let mut out = Self::default();
        let (mut merged, mut next) = (Vec::new(), Vec::new());
        let mut j = 0;
        while j < a.n {
            let first = off(j);
            let mut len = 1;
            if first.len() >= SYMV_RUN_ROWS && first[first.len() - 1] < j {
                merged.clear();
                merged.extend(first.iter().map(|&r| (r, 1u8)));
                let mut shortest = first.len();
                while len < SYMV_RUN && j + len < a.n {
                    let rows = off(j + len);
                    if rows.len() < SYMV_RUN_ROWS || rows[rows.len() - 1] >= j {
                        break;
                    }
                    // Sorted merge; each column must cover 4/5 of the union.
                    next.clear();
                    let (mut p, mut q) = (0, 0);
                    while p < merged.len() || q < rows.len() {
                        let (r, m) = merged.get(p).copied().unwrap_or((usize::MAX, 0));
                        let s = rows.get(q).copied().unwrap_or(usize::MAX);
                        if r <= s {
                            next.push((r, if r == s { m | 1 << len } else { m }));
                            p += 1;
                            q += usize::from(r == s);
                        } else {
                            next.push((s, 1 << len));
                            q += 1;
                        }
                    }
                    if 4 * next.len() > 5 * shortest.min(rows.len()) {
                        break;
                    }
                    shortest = shortest.min(rows.len());
                    std::mem::swap(&mut merged, &mut next);
                    len += 1;
                }
            }
            if len > 1 {
                let begin = out.rows.len();
                out.rows.extend(merged.iter().map(|&(r, _)| r));
                out.masks.extend(merged.iter().map(|&(_, m)| m));
                out.runs.push((j, len, begin..out.rows.len()));
            }
            j += len;
        }
        out
    }
}

/// `_csc_symv_unsafe` with each run's columns swept together: every y[row]
/// takes its updates in column order and every column its own row-order
/// sum, so the product is bitwise unchanged while the run's column sums
/// form independent dependency chains.
pub(crate) fn csc_symv_runs<T: FloatT>(
    A: &CscMatrix<T>,
    runs: &SymvRuns,
    y: &mut [T],
    x: &[T],
    a: T,
    b: T,
) {
    scale_output(y, b);
    assert!(x.len() == A.n && y.len() == A.n && A.n == A.m);
    let mut col = 0;
    // SAFETY: as `_csc_symv_unsafe`; the runs come from A's pattern.
    unsafe {
        for (start, len, range) in &runs.runs {
            for c in col..*start {
                symv_column(A, c, y, x, a);
            }
            let (rows, masks) = (&runs.rows[range.clone()], &runs.masks[range.clone()]);
            match len {
                2 => symv_run::<T, 2>(A, *start, rows, masks, y, x, a),
                3 => symv_run::<T, 3>(A, *start, rows, masks, y, x, a),
                _ => symv_run::<T, SYMV_RUN>(A, *start, rows, masks, y, x, a),
            }
            col = start + len;
        }
        for c in col..A.n {
            symv_column(A, c, y, x, a);
        }
    }
}

#[inline(always)]
unsafe fn symv_run<T: FloatT, const R: usize>(
    A: &CscMatrix<T>,
    c0: usize,
    rows: &[usize],
    masks: &[u8],
    y: &mut [T],
    x: &[T],
    a: T,
) {
    #[inline(always)]
    unsafe fn sweep<T: FloatT, const R: usize>(
        A: &CscMatrix<T>,
        c0: usize,
        rows: &[usize],
        masks: &[u8],
        y: &mut [T],
        x: &[T],
        scale: impl Fn(T) -> T,
    ) {
        let mut pos: [usize; R] = std::array::from_fn(|k| *A.colptr.get_unchecked(c0 + k));
        let xc: [T; R] = std::array::from_fn(|k| *x.get_unchecked(c0 + k));
        // No merged row lies in the run, so these sums start from y as each
        // column would see it.
        let mut yc: [T; R] = std::array::from_fn(|k| *y.get_unchecked(c0 + k));
        for (&row, &mask) in rows.iter().zip(masks) {
            let xr = *x.get_unchecked(row);
            let mut yr = *y.get_unchecked(row);
            let mut term = |k: usize| {
                let v = scale(*A.nzval.get_unchecked(pos[k]));
                pos[k] += 1;
                yr += v * xc[k];
                yc[k] += v * xr;
            };
            if u32::from(mask) == (1 << R) - 1 {
                for k in 0..R {
                    term(k);
                }
            } else {
                for k in 0..R {
                    if mask >> k & 1 != 0 {
                        term(k);
                    }
                }
            }
            *y.get_unchecked_mut(row) = yr;
        }
        for k in 0..R {
            // A remaining entry is the column's diagonal.
            if pos[k] < *A.colptr.get_unchecked(c0 + k + 1) {
                yc[k] += scale(*A.nzval.get_unchecked(pos[k])) * xc[k];
            }
            *y.get_unchecked_mut(c0 + k) = yc[k];
        }
    }
    if a == T::one() {
        sweep::<T, R>(A, c0, rows, masks, y, x, |v| v);
    } else if a == -T::one() {
        sweep::<T, R>(A, c0, rows, masks, y, x, |v| -v);
    } else {
        sweep::<T, R>(A, c0, rows, masks, y, x, |v| a * v);
    }
}

#[allow(non_snake_case)]
#[allow(clippy::comparison_chain)]
fn _csc_quad_form<T: FloatT>(M: &CscMatrix<T>, uplo: MatrixTriangle, y: &[T], x: &[T]) -> T {
    assert_eq!(M.n, M.m);
    assert_eq!(x.len(), M.n);
    assert_eq!(y.len(), M.n);
    assert!(M.colptr.len() == M.n + 1);
    assert!(M.nzval.len() == M.rowval.len());

    if M.n == 0 {
        return T::zero();
    }
    if T::precision_bits() > 53
        && M.nzval.is_empty()
        && x.iter().all(|v| v.is_finite())
        && y.iter().all(|v| v.is_finite())
    {
        return T::zero();
    }

    let mut out = T::zero();

    let cmp = match uplo {
        MatrixTriangle::Triu => usize::lt,
        MatrixTriangle::Tril => usize::gt,
    };

    for col in 0..M.n {
        //column number

        let mut tmp1 = T::zero();
        let mut tmp2 = T::zero();

        //start / stop indices for the current column
        let first = M.colptr[col];
        let last = M.colptr[col + 1];

        let values = &M.nzval[first..last];
        let rows = &M.rowval[first..last];

        for (&Mv, &row) in zip(values, rows) {
            if cmp(&row, &col) {
                //triangular terms only
                tmp1 += Mv * x[row];
                tmp2 += Mv * y[row];
            } else if row == col {
                out += Mv * x[col] * y[col];
            } else {
                panic!("Input matrix should be in triangular form.");
            }
        }
        out += tmp1 * y[col] + tmp2 * x[col];
    }
    out
}

// sparse matrix-vector multiply, no transpose
#[allow(non_snake_case)]
/// Wide-precision output `y + a·Σ terms`: one exact accumulation of y and
/// the products for a = ±1 (the -1 case negates the exact sum of -y and the
/// products; round-to-nearest is symmetric), else y + a·dot. The pooled and
/// rank-sharded sparse products use the same formula.
pub(crate) fn wide_output<'a, T: FloatT + 'a>(
    y: T,
    terms: impl Iterator<Item = (&'a T, &'a T)> + Clone,
    a: T,
    one: T,
) -> T {
    fn with_head<'s, 'a: 's, T: FloatT + 'a>(
        head: &'s T,
        one: &'s T,
        terms: impl Iterator<Item = (&'a T, &'a T)> + Clone,
    ) -> T {
        T::dot_fma(std::iter::once((head, one)).chain(terms.map(|(p, q)| (p as &'s T, q as &'s T))))
    }
    if a == one {
        with_head(&y, &one, terms)
    } else if a == -one {
        -with_head(&-y, &one, terms)
    } else {
        y + a * T::dot_fma(terms)
    }
}

fn _csc_axpby_N<T: FloatT>(A: &CscMatrix<T>, y: &mut [T], x: &[T], a: T, b: T) {
    //first do the b*y part
    if b.is_zero() {
        y.fill(T::zero());
    } else if b == T::one() {
    } else if b == -T::one() {
        y.negate();
    } else {
        y.scale(b);
    }

    // if a is zero, we're done
    if a.is_zero() {
        return;
    }

    assert_eq!(A.nzval.len(), *A.colptr.last().unwrap());
    assert_eq!(x.len(), A.n);

    // Wide precision with dense enough rows: group the entries by row and
    // accumulate each output exactly, rounded once (see `_csc_axpby_T`).
    if T::precision_bits() > 64 && A.nnz() >= 4 * A.m {
        let mut ptr = vec![0usize; A.m + 1];
        for &r in &A.rowval {
            ptr[r + 1] += 1;
        }
        for i in 0..A.m {
            ptr[i + 1] += ptr[i];
        }
        let mut next = ptr.clone();
        let mut entries = vec![(0usize, 0usize); A.nnz()];
        for j in 0..A.n {
            for k in A.colptr[j]..A.colptr[j + 1] {
                let r = A.rowval[k];
                entries[next[r]] = (k, j);
                next[r] += 1;
            }
        }
        let one = T::one();
        for (i, yi) in y.iter_mut().enumerate() {
            let terms = entries[ptr[i]..ptr[i + 1]]
                .iter()
                .map(|&(k, j)| (&A.nzval[k], &x[j]));
            *yi = wide_output(*yi, terms, a, one);
        }
        return;
    }

    //y += A*x
    if a == T::one() {
        for (j, xj) in x.iter().enumerate().take(A.n) {
            for i in A.colptr[j]..A.colptr[j + 1] {
                y[A.rowval[i]] += A.nzval[i] * *xj;
            }
        }
    } else if a == -T::one() {
        for (j, xj) in x.iter().enumerate().take(A.n) {
            for i in A.colptr[j]..A.colptr[j + 1] {
                y[A.rowval[i]] -= A.nzval[i] * *xj;
            }
        }
    } else {
        for (j, xj) in x.iter().enumerate().take(A.n) {
            for i in A.colptr[j]..A.colptr[j + 1] {
                y[A.rowval[i]] += a * A.nzval[i] * *xj;
            }
        }
    }
}

// sparse matrix-vector multiply, transposed
#[allow(non_snake_case)]
fn _csc_axpby_T<T: FloatT>(A: &CscMatrix<T>, y: &mut [T], x: &[T], a: T, b: T) {
    //first do the b*y part
    if b.is_zero() {
        y.fill(T::zero());
    } else if b == T::one() {
    } else if b == -T::one() {
        y.negate();
    } else {
        y.scale(b);
    }

    // if a is zero, we're done
    if a.is_zero() {
        return;
    }

    assert_eq!(A.nzval.len(), *A.colptr.last().unwrap());
    assert_eq!(x.len(), A.m);

    // Wide precision: each output is one exact accumulation of y_j and its
    // column's products, rounded once (a general scale rounds a·dot once
    // more). Short columns keep the FMA chain below.
    if T::precision_bits() > 64 {
        let one = T::one();
        for (j, yj) in y.iter_mut().enumerate().take(A.n) {
            let (s, e) = (A.colptr[j], A.colptr[j + 1]);
            if e - s < 4 {
                for k in s..e {
                    let (v, xv) = (A.nzval[k], x[A.rowval[k]]);
                    if a == one {
                        *yj += v * xv;
                    } else if a == -one {
                        *yj -= v * xv;
                    } else {
                        *yj += a * v * xv;
                    }
                }
                continue;
            }
            let terms = (s..e).map(|k| (&A.nzval[k], &x[A.rowval[k]]));
            *yj = wide_output(*yj, terms, a, one);
        }
        return;
    }

    //y += A*x, a column dot each. Four columns run in lockstep for
    // independent add chains; every column keeps its own term order and the
    // same separate multiply and add, so values are unchanged.
    // Same products as the scalar loops: v·x, -(v·x) (y - p == y + -p), and
    // (a·v)·x for a general scale.
    let (one, minus_one) = (a == T::one(), a == -T::one());
    let column = |j: usize| (A.colptr[j], A.colptr[j + 1]);
    let term = |k: usize| {
        let (v, xr) = (A.nzval[k], x[A.rowval[k]]);
        if one {
            v * xr
        } else if minus_one {
            -(v * xr)
        } else {
            a * v * xr
        }
    };
    let mut j = 0;
    while j + 4 <= A.n {
        let c = [column(j), column(j + 1), column(j + 2), column(j + 3)];
        let mut acc = [y[j], y[j + 1], y[j + 2], y[j + 3]];
        let common = c.iter().map(|&(s, e)| e - s).min().unwrap();
        for t in 0..common {
            for q in 0..4 {
                acc[q] += term(c[q].0 + t);
            }
        }
        for q in 0..4 {
            for k in c[q].0 + common..c[q].1 {
                acc[q] += term(k);
            }
            y[j + q] = acc[q];
        }
        j += 4;
    }
    for (j, yj) in y.iter_mut().enumerate().take(A.n).skip(j) {
        let (s, e) = column(j);
        for k in s..e {
            *yj += term(k);
        }
    }
}

#[test]
fn test_symv_safe_and_unsafe() {
    let Aup = CscMatrix::from(&[
        [4.0, -3.0, 7.0, 0.0],
        [0.0, 8.0, -1.0, 0.0],
        [0.0, 0.0, 2.0, -3.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);

    let Alo: CscMatrix = Aup.t().into();

    let x = vec![1., 2., -3., -4.];
    let a = -2.;
    let b = 3.;

    let mut y = vec![0., 1., -1., 2.];
    _csc_symv_unsafe(&Aup, MatrixTriangle::Triu, &mut y, &x, a, b);
    assert_eq!(y, vec![46.0, -29.0, -25.0, -4.0]);

    let mut y = vec![0., 1., -1., 2.];
    _csc_symv_unsafe(&Alo, MatrixTriangle::Tril, &mut y, &x, a, b);
    assert_eq!(y, vec![46.0, -29.0, -25.0, -4.0]);

    let mut y = vec![0., 1., -1., 2.];
    _csc_symv_safe(&Aup, MatrixTriangle::Triu, &mut y, &x, a, b);
    assert_eq!(y, vec![46.0, -29.0, -25.0, -4.0]);

    let mut y = vec![0., 1., -1., 2.];
    _csc_symv_safe(&Alo, MatrixTriangle::Tril, &mut y, &x, a, b);
    assert_eq!(y, vec![46.0, -29.0, -25.0, -4.0]);

    // beta = 0 must overwrite stale NaN/Inf entries rather than computing 0 * NaN.
    let expected_zero_beta = vec![46.0, -32.0, -22.0, -10.0];
    let dirty = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 123.0];
    let runs = SymvRuns::new(&Aup);
    let mut y = dirty.clone();
    _csc_symv_safe(&Aup, MatrixTriangle::Triu, &mut y, &x, a, 0.0);
    assert_eq!(y, expected_zero_beta);
    let mut y = dirty.clone();
    _csc_symv_unsafe(&Aup, MatrixTriangle::Triu, &mut y, &x, a, 0.0);
    assert_eq!(y, expected_zero_beta);
    let mut y = dirty;
    csc_symv_runs(&Aup, &runs, &mut y, &x, a, 0.0);
    assert_eq!(y, expected_zero_beta);
}
