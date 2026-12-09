//! Dense positive-definite/quasidefinite leaf LDLᵀ factorization and triangular sweeps.

use super::*;

/// Wide [`DenseLeaf`] LDLᵀ of the order-`n` block at `l` (leading dimension
/// `ld`) in place, left-looking: entry (i, j) is one exact dot product of
/// rows of L and W = L·D (rounded entrywise), rounded once, instead of j
/// fused updates. Rows are packed row-major so both operands are contiguous,
/// and dots start at the row envelope (`first`, local to the block; the
/// skipped products are exact zeros, so values are unchanged). `split`:
/// after each panel of `FACTOR_PANEL` pivots, the later rows take the
/// panel's columns in parallel, one join per panel; every entry is the same
/// dot, so the factor is bitwise the serial one. On success the lower
/// triangle holds the unit lower L and `dinv` its D⁻¹; the strict upper
/// triangle is untouched.
#[allow(clippy::too_many_arguments)]
pub(super) fn ldl_dots<T: FloatT>(
    l: &mut [T],
    ld: usize,
    n: usize,
    first: &[usize],
    sign: &(dyn Fn(usize) -> T + Sync),
    reg: Option<(T, T)>,
    regularize_count: &mut usize,
    split: bool,
    dinv: &mut [T],
) -> Result<(), &'static str> {
    use sdpx_arithmetic::inner_parallel as ip;
    let row = |i: usize| i * (i + 1) / 2;
    // Every entry of r and w is written before it is read. A split factor's
    // workers all read them, so the pool writes them first and their pages
    // spread over its NUMA nodes.
    let mut r = crate::algebra::scratch::spread_here(row(n), |_| T::zero(), split);
    let mut w = crate::algebra::scratch::spread_here(row(n), |_| T::zero(), split);
    let mut d = vec![T::zero(); n];
    let a = &*l;
    // entry (i, j) from row i's first j entries and row j of W
    let entry = |i: usize, j: usize, ri: &[T], wj: &[T], dinv: T| {
        if first[i] > j {
            return T::zero();
        }
        let lo = first[i].max(first[j]);
        (a[i + j * ld] - T::dot_slices(&ri[lo..j], &wj[lo..j])) * dinv
    };
    let mut p = 0;
    while p < n {
        let pe = if split { (p + FACTOR_PANEL).min(n) } else { n };
        for j in p..pe {
            let fj = first[j];
            let (rj, wj) = (&r[row(j) + fj..row(j) + j], &w[row(j) + fj..row(j) + j]);
            let mut dj = a[j + j * ld] - T::dot_slices(rj, wj);
            if dj.is_zero() && !rj.is_empty() {
                // Rounding the dot before the difference can cancel a tiny
                // pivot to zero (BFSS L11 and L13 trunks: a = round(dot),
                // a ≠ 0, so QDLDL took over); the exact difference rounded
                // once is that pivot. Nonzero pivots keep their bits.
                let minus_one = -T::one();
                dj = -T::dot_fma(rj.iter().zip(wj).chain([(&a[j + j * ld], &minus_one)]));
            }
            let dj = DenseLeaf::<T>::pivot(dj, sign(j), reg, regularize_count)?;
            d[j] = dj;
            dinv[j] = T::one() / dj;
            let (wh, wt) = w.split_at_mut(row(j + 1));
            let wj = &wh[row(j)..row(j) + j];
            for i in j + 1..pe {
                let v = entry(i, j, &r[row(i)..row(i) + i], wj, dinv[j]);
                r[row(i) + j] = v;
                wt[row(i) - row(j + 1) + j] = v * dj;
            }
        }
        if pe < n {
            let (_, mut rt) = r.split_at_mut(row(pe));
            let (wh, mut wt) = w.split_at_mut(row(pe));
            let mut rows = Vec::with_capacity(n - pe);
            for i in pe..n {
                let (ri, rrest) = rt.split_at_mut(i + 1);
                let (wi, wrest) = wt.split_at_mut(i + 1);
                rows.push((i, ri, wi));
                (rt, wt) = (rrest, wrest);
            }
            let (dinv, d) = (&*dinv, &d);
            let panel = |(i, ri, wi): &mut (usize, &mut [T], &mut [T])| {
                for j in p..pe {
                    let v = entry(*i, j, ri, &wh[row(j)..row(j) + j], dinv[j]);
                    ri[j] = v;
                    wi[j] = v * d[j];
                }
            };
            // rows per task: one grain of dot work
            let work = ip::weight(T::precision_bits() as usize) * ((pe - p) * pe) as u128;
            let tile = (ip::grain() / work.max(1)).max(1) as usize;
            rows.par_iter_mut().with_min_len(tile).for_each(panel);
        }
        p = pe;
    }
    for j in 0..n {
        l[j + j * ld] = T::one();
        for i in j + 1..n {
            l[i + j * ld] = r[row(i) + j];
        }
    }
    Ok(())
}

/// Recursive [`ldl_dots`] of the order-`n` block at `l` (leading dimension
/// `ld`, row envelope `first` local to the block). A cut of the envelope
/// (no row from `c` on reaches a column before `c`) leaves the coupling
/// block an exact zero, so the two sides factor independently (concurrently
/// when `ways > 1`); otherwise the block halves: W21 = A21·L11⁻ᵀ
/// ([`solve_unit_lower_t`]), L21 = W21·D1⁻¹, and A22 −= L21·W21ᵀ as one
/// exact product (each entry the exact sum rounded once, then subtracted).
/// Envelope zeros stay exact zeros, so `first` remains the factor's
/// envelope. Blocks up to `REC_BASE` take [`ldl_dots`]. `ways`: spare workers
/// granted to the products and base factors.
#[allow(clippy::too_many_arguments)]
fn ldl_rec<T: FloatT>(
    l: &mut [T],
    ld: usize,
    n: usize,
    first: &[usize],
    sign: &(dyn Fn(usize) -> T + Sync),
    reg: Option<(T, T)>,
    regularize_count: &mut usize,
    ways: usize,
    dinv: &mut [T],
) -> Result<(), &'static str> {
    if n <= rec_base::<T>() {
        return ldl_dots(l, ld, n, first, sign, reg, regularize_count, ways > 1, dinv);
    }
    // the cut nearest the middle, if any
    let mut low = n;
    let mut cut = None;
    for c in (1..n).rev() {
        low = low.min(first[c]);
        if low >= c && cut.is_none_or(|k: usize| c.abs_diff(n / 2) < k.abs_diff(n / 2)) {
            cut = Some(c);
        }
    }
    if let Some(c) = cut {
        let (left, right) = l.split_at_mut(c * ld);
        let (d1, d2) = dinv.split_at_mut(c);
        let tail: Vec<usize> = first[c..].iter().map(|&f| f - c).collect();
        let sign2 = |k: usize| sign(c + k);
        let mut count2 = 0;
        let first_side = || {
            ldl_rec(
                left,
                ld,
                c,
                &first[..c],
                sign,
                reg,
                regularize_count,
                ways,
                d1,
            )
        };
        let second_side = || {
            ldl_rec(
                &mut right[c..],
                ld,
                n - c,
                &tail,
                &sign2,
                reg,
                &mut count2,
                ways,
                d2,
            )
        };
        // The larger side stays on this worker: a worker waiting for a
        // stolen larger side would take unrelated work meanwhile (BFSS
        // L11u: the 2m side of a 3m ORE leaf, after the m side).
        let (r1, r2) = if 2 * c >= n {
            join_if(ways > 1, first_side, second_side)
        } else {
            let (r2, r1) = join_if(ways > 1, second_side, first_side);
            (r1, r2)
        };
        *regularize_count += count2;
        return r1.and(r2);
    }
    let (n1, n2) = (n / 2, n - n / 2);
    let (left, right) = l.split_at_mut(n1 * ld);
    let (d1, d2) = dinv.split_at_mut(n1);
    ldl_rec(
        left,
        ld,
        n1,
        &first[..n1],
        sign,
        reg,
        regularize_count,
        ways,
        d1,
    )?;
    // Copy A21 into contiguous `w` first so `solve_unit_lower_t` reads L11
    // directly from `left` without allocating or copying an `n1 × n1` buffer.
    let mut w = zeros(n2 * n1, ways);
    for_columns(&mut w, n2, n1, n2, ways, |j, column| {
        column.copy_from_slice(&left[n1 + j * ld..n1 + j * ld + n2])
    });
    let low: Vec<usize> = first[n1..].iter().map(|&f| f.min(n1)).collect();
    solve_unit_lower_t(n2, n1, left, ld, &mut w, n2, &low, ways);
    // W21 is now in `w`; write L21 = W21·D1⁻¹ into `left[n1..]`.
    for_columns(left, ld, n1, n2, ways, |j, column| {
        let dj = d1[j];
        for (dst, &wj) in column[n1..n1 + n2].iter_mut().zip(&w[j * n2..(j + 1) * n2]) {
            *dst = wj * dj;
        }
    });
    let l21 = &left[n1..];
    // packed (a, b), a ≤ b, is the Schur term (b, a)
    let mut packed = zeros(n2 * (n2 + 1) / 2, ways);
    let upper = crate::algebra::with_split_hint(ways, || {
        T::xgemm_upper_exact(
            b'N',
            b'T',
            n2,
            n2,
            n1,
            &w,
            n2,
            l21,
            ld,
            &mut packed,
            None,
            None,
        )
    });
    if upper {
        for_columns(right, ld, n2, n2, ways, |a, column| {
            for b in a..n2 {
                column[n1 + b] -= packed[b * (b + 1) / 2 + a];
            }
        });
    } else {
        let mut s = zeros(n2 * n2, ways);
        exact_product(
            (b'N', b'T'),
            (n2, n2, n1),
            (&w, n2),
            (l21, ld),
            &mut s,
            ways,
        );
        for_columns(right, ld, n2, n2, ways, |a, column| {
            for b in a..n2 {
                column[n1 + b] -= s[a + b * n2];
            }
        });
    }
    // the temporaries would otherwise stay alive through the tail recursion
    drop((w, packed));
    let tail: Vec<usize> = first[n1..].iter().map(|&f| f.saturating_sub(n1)).collect();
    let sign2 = |k: usize| sign(n1 + k);
    ldl_rec(
        &mut right[n1..],
        ld,
        n2,
        &tail,
        &sign2,
        reg,
        regularize_count,
        ways,
        d2,
    )
}

/// X·Lᵀ = B for X (`m × n`, overwriting B with leading dimension `ldb`), L
/// unit lower of order `n` (its diagonal is not read): recursive halves of L
/// with one exact product update between them; up to `REC_BASE` columns,
/// rows of B solve independently by exact dots from their first nonzero
/// column (`low`, at most `n`: the skipped entries stay exact zeros).
#[allow(clippy::too_many_arguments)]
fn solve_unit_lower_t<T: FloatT>(
    m: usize,
    n: usize,
    l: &[T],
    ldl: usize,
    b: &mut [T],
    ldb: usize,
    low: &[usize],
    ways: usize,
) {
    use sdpx_arithmetic::inner_parallel as ip;
    if n <= rec_base::<T>() {
        let lr: Vec<T> = (0..n * n).map(|e| l[e / n + e % n * ldl]).collect();
        let mut rows = zeros(m * n, ways);
        let source = &*b;
        // each row gathers its own entries of B
        let solve = |(i, x): (usize, &mut [T])| {
            for (j, v) in x.iter_mut().enumerate() {
                *v = source[i + j * ldb];
            }
            for j in low[i]..n {
                let lo = low[i];
                x[j] -= T::dot_slices(&x[lo..j], &lr[j * n + lo..j * n + j]);
            }
        };
        if ways > 1 {
            // rows per task: one grain of dot work
            let work = ip::weight(T::precision_bits() as usize) * (n * n / 2).max(1) as u128;
            let tile = (ip::grain() / work).max(1) as usize;
            rows.par_chunks_mut(n)
                .enumerate()
                .with_min_len(tile)
                .for_each(solve);
        } else {
            rows.chunks_mut(n).enumerate().for_each(solve);
        }
        for_columns(b, ldb, n, m, ways, |j, column| {
            for (i, v) in column[..m].iter_mut().enumerate() {
                *v = rows[i * n + j];
            }
        });
        return;
    }
    let (n1, n2) = (n / 2, n - n / 2);
    solve_unit_lower_t(
        m,
        n1,
        l,
        ldl,
        b,
        ldb,
        &low.iter().map(|&f| f.min(n1)).collect::<Vec<_>>(),
        ways,
    );
    let (b1, b2) = b.split_at_mut(n1 * ldb);
    let mut p = zeros(m * n2, ways);
    exact_product(
        (b'N', b'T'),
        (m, n2, n1),
        (b1, ldb),
        (&l[n1..], ldl),
        &mut p,
        ways,
    );
    for_columns(b2, ldb, n2, m, ways, |j, column| {
        for (v, &pv) in column[..m].iter_mut().zip(&p[j * m..(j + 1) * m]) {
            *v -= pv;
        }
    });
    drop(p);
    let low2: Vec<usize> = low.iter().map(|&f| f.saturating_sub(n1)).collect();
    solve_unit_lower_t(m, n2, &l[n1 + n1 * ldl..], ldl, b2, ldb, &low2, ways);
}

/// `c = op(a)·op(b)` (`m × n`, inner `k`): one exact sum rounded once per
/// entry, with `ways` offered to the residue product.
fn exact_product<T: FloatT>(
    (ta, tb): (u8, u8),
    (m, n, k): (usize, usize, usize),
    (a, lda): (&[T], usize),
    (b, ldb): (&[T], usize),
    c: &mut [T],
    ways: usize,
) {
    crate::algebra::with_split_hint(ways, || {
        let (mi, ni, ki) = (m as i32, n as i32, k as i32);
        T::xgemm(
            ta,
            tb,
            mi,
            ni,
            ki,
            T::one(),
            a,
            lda as i32,
            b,
            ldb as i32,
            T::zero(),
            c,
            mi,
        )
    });
}

/// `len` zeros, written by the pool when `ways > 1`.
pub(super) fn zeros<T: FloatT>(len: usize, ways: usize) -> Vec<T> {
    if ways > 1 {
        rayon::iter::repeat_n(T::zero(), len).collect()
    } else {
        vec![T::zero(); len]
    }
}

/// `f(j, x[j·ld..])` for the first `cols` columns of `x` (leading dimension
/// `ld`, `rows` elements each touched), split over the pool when `ways > 1`.
/// The recursive factor's and solve's copies, scalings and updates: each
/// element is rounded once by its own column, so the split never changes a
/// bit (Ising 85-site, 128 bits: serial, they held the leaf factor's thread
/// for 4–5 s of 10 while the pool waited).
pub(super) fn for_columns<T: FloatT>(
    x: &mut [T],
    ld: usize,
    cols: usize,
    rows: usize,
    ways: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    use sdpx_arithmetic::inner_parallel as ip;
    if ways > 1 {
        // columns per task: one grain of element work
        let work = ip::weight(T::precision_bits() as usize) * rows.max(1) as u128;
        let tile = (ip::grain() / work).max(1) as usize;
        x.par_chunks_mut(ld)
            .take(cols)
            .enumerate()
            .with_min_len(tile)
            .for_each(|(j, column)| f(j, column));
    } else {
        x.chunks_mut(ld)
            .take(cols)
            .enumerate()
            .for_each(|(j, column)| f(j, column));
    }
}

/// `rayon::join` when spare workers may take `b`; under a board offer `b`
/// is posted instead, so this thread never waits in a join.
pub(super) fn join_if<RA: Send, RB: Send>(
    paired: bool,
    a: impl FnOnce() -> RA + Send,
    b: impl FnOnce() -> RB + Send,
) -> (RA, RB) {
    use sdpx_arithmetic::inner_parallel::board;
    use std::sync::Mutex;
    if !paired {
        return (a(), b());
    }
    if !board::offered() {
        return rayon::join(a, b);
    }
    let (a, b) = (Mutex::new(Some(a)), Mutex::new(Some(b)));
    let (ra, rb) = (Mutex::new(None), Mutex::new(None));
    board::run(2, &|i| {
        if i == 0 {
            *ra.lock().unwrap() = a.lock().unwrap().take().map(|f| f());
        } else {
            *rb.lock().unwrap() = b.lock().unwrap().take().map(|f| f());
        }
    });
    (
        ra.into_inner().unwrap().unwrap(),
        rb.into_inner().unwrap().unwrap(),
    )
}

/// Unpivoted dense LDLᵀ with the same per-pivot dynamic regularization
/// semantics as QDLDL: a pivot that violates its expected sign by more than
/// `eps` is clamped to `delta * sign` and counted.
pub(super) struct DenseLeaf<T> {
    pub(super) n: usize,
    pub(super) l: Vec<T>,
    pub(super) dinv: Vec<T>,
    /// Row block of every backward sweep of this factor.
    pub(super) back: usize,
    /// First nonzero column of each row of a factored leaf (empty: none
    /// recorded). L keeps this envelope exactly: the products that would
    /// fill it in are exact zeros.
    pub(super) first: Vec<usize>,
}

impl<T: FloatT> DenseLeaf<T> {
    pub(super) fn new(n: usize, back: usize) -> Self {
        Self {
            n,
            l: vec![T::zero(); n * n],
            dinv: vec![T::zero(); n],
            back,
            first: Vec::new(),
        }
    }

    pub(super) fn pivot(
        mut d: T,
        sign: T,
        reg: Option<(T, T)>,
        count: &mut usize,
    ) -> Result<T, &'static str> {
        if !d.is_finite() {
            return Err("nonfinite_pivot");
        }
        if let Some((eps, delta)) = reg {
            if d * sign < eps {
                d = delta * sign;
                *count += 1;
            }
        }
        if d.is_zero() {
            return Err("zero_pivot");
        }
        Ok(d)
    }

    /// `split`: run each step's trailing update over columns in parallel
    /// (inside the caller's pool). Every entry receives the same sequence of
    /// fused updates, so the factor is bitwise identical.
    #[cfg(test)]
    pub(super) fn factor(
        &mut self,
        a: &[T],
        sign: i8,
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        self.factor_signed(a, &[sign], reg, regularize_count, split)
    }

    #[cfg(test)]
    pub(super) fn factor_signed(
        &mut self,
        a: &[T],
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        self.l.copy_from_slice(a);
        self.factor_signed_loaded(signs, reg, regularize_count, split)
    }

    /// [`Self::factor_signed`] of the matrix already in `l`.
    pub(super) fn factor_signed_loaded(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        let n = self.n;
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() && n >= 64 {
            return self.factor_panels_f64(signs, reg, regularize_count, split);
        }
        if split && n > f64_scaled::<T>(SPLIT_FACTOR_MIN, 8) {
            return self.factor_panels(signs, reg, regularize_count);
        }
        for k in 0..n {
            let s = T::from_i8(signs[if signs.len() == 1 { 0 } else { k }]).unwrap();
            let d = Self::pivot(self.l[k + k * n], s, reg, regularize_count)?;
            self.dinv[k] = T::one() / d;
            self.l[k + k * n] = T::one();
            for i in k + 1..n {
                self.l[i + k * n] *= self.dinv[k];
            }
            for j in k + 1..n {
                let v = self.l[j + k * n] * d;
                for i in j..n {
                    self.l[i + j * n] =
                        crate::algebra::fast_fma(-self.l[i + k * n], v, self.l[i + j * n]);
                }
            }
        }
        Ok(())
    }

    /// Binary64 BLAS-3 panel LDLᵀ factorization: factors `PANEL = 64` pivot
    /// columns at a time and applies the trailing rank-`b` Schur update via
    /// fixed 64-column `dgemm` slabs. Both serial and `split` modes execute
    /// the exact same `dgemm` slabs, preserving bitwise thread-count invariance.
    fn factor_panels_f64(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        if T::PRECISION_BITS > 53 {
            unreachable!("factor_panels_f64 is binary64-only");
        }
        debug_assert!(std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>());
        const PANEL: usize = 64;
        let n = self.n;
        let mut d = vec![0.0f64; n];
        crate::algebra::scratch::with_scratch(|w: &mut Vec<f64>| {
            let mut p = 0;
            while p < n {
                let pe = (p + PANEL).min(n);
                for k in p..pe {
                    let s = T::from_i8(signs[if signs.len() == 1 { 0 } else { k }]).unwrap();
                    let dk = Self::pivot(self.l[k + k * n], s, reg, regularize_count)?;
                    d[k] = dk.to_f64().unwrap();
                    self.dinv[k] = T::one() / dk;
                    self.l[k + k * n] = T::one();
                    for i in k + 1..n {
                        self.l[i + k * n] *= self.dinv[k];
                    }
                    for j in k + 1..pe {
                        let v = self.l[j + k * n] * dk;
                        for i in j..n {
                            self.l[i + j * n] =
                                crate::algebra::fast_fma(-self.l[i + k * n], v, self.l[i + j * n]);
                        }
                    }
                }
                if pe < n {
                    let b = pe - p;
                    let rem = n - pe;
                    // SAFETY: checked `T == f64`.
                    let l_f64 = unsafe {
                        std::slice::from_raw_parts_mut(self.l.as_mut_ptr().cast::<f64>(), n * n)
                    };
                    let (head, tail) = l_f64.split_at_mut(pe * n);
                    let panel = &head[p * n..];
                    w.resize(rem * b, 0.0);
                    for q in 0..b {
                        let dk = d[p + q];
                        let pcol = &panel[q * n + pe..q * n + n];
                        let wcol = &mut w[q * rem..(q + 1) * rem];
                        for (dst, &src) in wcol.iter_mut().zip(pcol) {
                            *dst = src * dk;
                        }
                    }
                    let w_ref = &w[..rem * b];
                    let update_slab = |(s, slab): (usize, &mut [f64])| {
                        let j0 = pe + s * PANEL;
                        let cb = slab.len() / n;
                        let rows = n - j0;
                        unsafe {
                            blas::dgemm(
                                b'N',
                                b'T',
                                rows as i32,
                                cb as i32,
                                b as i32,
                                -1.0,
                                &panel[j0..],
                                n as i32,
                                &w_ref[j0 - pe..],
                                rem as i32,
                                1.0,
                                &mut slab[j0..],
                                n as i32,
                            );
                        }
                    };
                    if split && rem > PANEL {
                        tail.par_chunks_mut(PANEL * n)
                            .enumerate()
                            .for_each(update_slab);
                    } else {
                        tail.chunks_mut(PANEL * n).enumerate().for_each(update_slab);
                    }
                }
                p = pe;
            }
            Ok(())
        })
    }

    /// [`Self::factor_signed`] in panels of `FACTOR_PANEL` pivots: each
    /// panel's columns are factored serially, then every later column
    /// receives the panel's updates in ascending pivot order in one parallel
    /// pass (one join per panel instead of per pivot). Entry (i, j) still
    /// sees the fused updates k = 0, 1, ..., j-1 in order with the same
    /// operands, so the factor is bitwise identical to the serial loop.
    pub(super) fn factor_panels(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
    ) -> Result<(), &'static str> {
        let n = self.n;
        let mut d = vec![T::zero(); n];
        let mut p = 0;
        while p < n {
            let pe = (p + FACTOR_PANEL).min(n);
            for k in p..pe {
                let s = T::from_i8(signs[if signs.len() == 1 { 0 } else { k }]).unwrap();
                let dk = Self::pivot(self.l[k + k * n], s, reg, regularize_count)?;
                d[k] = dk;
                self.dinv[k] = T::one() / dk;
                self.l[k + k * n] = T::one();
                for i in k + 1..n {
                    self.l[i + k * n] *= self.dinv[k];
                }
                for j in k + 1..pe {
                    let v = self.l[j + k * n] * dk;
                    for i in j..n {
                        self.l[i + j * n] =
                            crate::algebra::fast_fma(-self.l[i + k * n], v, self.l[i + j * n]);
                    }
                }
            }
            if pe < n {
                let (head, tail) = self.l.split_at_mut(pe * n);
                let panel = &head[p * n..];
                let d = &d[p..pe];
                tail.par_chunks_mut(n)
                    .enumerate()
                    .for_each(|(offset, column)| {
                        let j = pe + offset;
                        for (q, &dk) in d.iter().enumerate() {
                            let pivot = &panel[q * n..(q + 1) * n];
                            let v = pivot[j] * dk;
                            for i in j..n {
                                column[i] = crate::algebra::fast_fma(-pivot[i], v, column[i]);
                            }
                        }
                    });
            }
            p = pe;
        }
        Ok(())
    }

    /// A leaf's [`Self::factor_signed`]: large wide-type leaves factor
    /// recursively, the others by exact dots.
    pub(super) fn factor_leaf(
        &mut self,
        a: &[T],
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        if split {
            let n = self.n;
            let (l, a) = (self.l.par_chunks_mut(n), a.par_chunks(n));
            l.zip(a).for_each(|(l, a)| l.copy_from_slice(a));
        } else {
            self.l.copy_from_slice(a);
        }
        self.factor_loaded(Some(a), signs, reg, regularize_count, split)
    }

    /// [`Self::factor_leaf`] of the matrix already in `l`; its exact-dots
    /// retry reloads `a`. Without `a` (the border assembles its symmetric
    /// Schur complement in `l`, generic leaves load theirs from the KKT), the
    /// strict upper triangle, which no factor writes, and the saved diagonal
    /// restore the matrix.
    pub(super) fn factor_loaded(
        &mut self,
        a: Option<&[T]>,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        self.envelope(split);
        if T::precision_bits() > 64 {
            let n = self.n;
            if n >= rec_factor_min::<T>() {
                // One rounding per level can cancel a pivot to an exact zero
                // that exact dots keep nonzero (BFSS L13 t5 r2.368 max,
                // iteration 85: the trunk fell back to serial QDLDL). Such a
                // leaf refactors by exact dots.
                let diagonal: Vec<T> = match a {
                    Some(_) => Vec::new(),
                    None => self.l.iter().step_by(n + 1).copied().collect(),
                };
                let mut count = 0;
                if self.factor_rec(signs, reg, &mut count, split).is_ok() {
                    *regularize_count += count;
                    return Ok(());
                }
                if crate::receipt::profile_requested() {
                    eprintln!("ARROW_REC_RETRY n={n}");
                }
                match a {
                    Some(a) => self.l.copy_from_slice(a),
                    None => {
                        mirror_upper(&mut self.l, n, false);
                        for (v, d) in self.l.iter_mut().step_by(n + 1).zip(diagonal) {
                            *v = d;
                        }
                    }
                }
            }
            return self.factor_dots(signs, reg, regularize_count, split);
        }
        self.factor_signed_loaded(signs, reg, regularize_count, split)
    }

    /// Each row's first nonzero column of `l` (`first`).
    pub(super) fn envelope(&mut self, split: bool) {
        let (n, a) = (self.n, &self.l);
        let first = |i: usize| (0..i).find(|&k| !a[i + k * n].is_zero()).unwrap_or(i);
        self.first.clear();
        if split {
            (0..n)
                .into_par_iter()
                .with_min_len(64)
                .map(first)
                .collect_into_vec(&mut self.first);
        } else {
            self.first.extend((0..n).map(first));
        }
    }

    /// Left-looking [`Self::factor_signed`] for wide types: entry (i, j) is
    /// one exact dot product of rows of L and W = L·D (rounded entrywise),
    /// rounded once, instead of j fused updates ([`ldl_dots`]).
    pub(super) fn factor_dots(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        let n = self.n;
        let sign = |k: usize| T::from_i8(signs[if signs.len() == 1 { 0 } else { k }]).unwrap();
        ldl_dots(
            &mut self.l,
            n,
            n,
            &self.first,
            &sign,
            reg,
            regularize_count,
            split,
            &mut self.dinv,
        )
    }

    /// Recursive [`Self::factor_dots`] for wide leaves from `REC_FACTOR_MIN`:
    /// [`ldl_rec`] makes the panel solve and the Schur update large exact
    /// products, so residue operands are encoded once per large product
    /// instead of every entry taking its own exact dot. Thread-invariant but
    /// not bitwise equal to [`Self::factor_dots`] (one rounding per level).
    /// `split`: the leaf may use the pool's spare workers.
    pub(super) fn factor_rec(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        let n = self.n;
        let sign = |k: usize| T::from_i8(signs[if signs.len() == 1 { 0 } else { k }]).unwrap();
        let ways = if split {
            rayon::current_num_threads()
        } else {
            1
        };
        let mut count = 0;
        let ok = ldl_rec(
            &mut self.l,
            n,
            n,
            &self.first,
            &sign,
            reg,
            &mut count,
            ways,
            &mut self.dinv,
        );
        *regularize_count += count;
        ok
    }

    pub(super) fn forward(&self, x: &mut [T]) {
        self.forward_suffix(x, 0);
    }

    /// [`Self::forward_many`] split over the ambient pool (`cols`
    /// row-interleaved columns, entry (i, c) at `i * cols + c`): once a row
    /// block is final, every later row applies that block's columns in
    /// ascending order (rows are independent), then the next block finishes
    /// serially. Each entry sees the serial FMA order, so results are
    /// bitwise identical.
    pub(super) fn forward_blocked(&self, x: &mut [T], cols: usize, block: usize) {
        let n = self.n;
        let mut r0 = 0;
        while r0 < n {
            let r1 = (r0 + block).min(n);
            // Column-outer loop reads `self.l[i + k * n]` at unit stride while
            // updating every row `i` in the exact ascending `k` order.
            for k in r0..r1 {
                let col = &self.l[k * n..];
                let (head, tail) = x.split_at_mut((k + 1) * cols);
                let xk = &head[k * cols..];
                for (row, &lk) in tail[..(r1 - k - 1) * cols]
                    .chunks_mut(cols)
                    .zip(&col[k + 1..r1])
                {
                    let l = -lk;
                    for (v, &xk_c) in row.iter_mut().zip(xk) {
                        *v = crate::algebra::fast_fma(l, xk_c, *v);
                    }
                }
            }
            let (head, tail) = x.split_at_mut(r1 * cols);
            let done = &head[r0 * cols..r1 * cols];
            let rows_per = (block / 2).max(1);
            tail.par_chunks_mut(rows_per * cols)
                .enumerate()
                .for_each(|(p, rows)| {
                    let i_start = r1 + p * rows_per;
                    let nrows = rows.len() / cols;
                    for (k, xk) in (r0..r1).zip(done.chunks(cols)) {
                        let l_col = &self.l[i_start + k * n..i_start + nrows + k * n];
                        for (row, &lk) in rows.chunks_mut(cols).zip(l_col) {
                            let l = -lk;
                            for (v, &xk_c) in row.iter_mut().zip(xk) {
                                *v = crate::algebra::fast_fma(l, xk_c, *v);
                            }
                        }
                    }
                });
            r0 = r1;
        }
    }

    // Omitted leading RHS coordinates are structurally zero. Forward solve
    // leaves them zero, so compact coupling panels need only the suffix.
    pub(super) fn forward_suffix(&self, x: &mut [T], start: usize) {
        let n = self.n;
        let len = x.len();
        for k in 0..len {
            let xk = x[k];
            let col = &self.l[(k + start) * n + start..];
            for i in k + 1..len {
                x[i] = crate::algebra::fast_fma(-col[i], xk, x[i]);
            }
        }
    }

    /// Copy the negated factor rows from `start` into the strict upper
    /// triangle, which no sweep reads after factoring (the next factor
    /// recopies its input): row `r` lies at `l[r * n + start..=r * n + r]`,
    /// ending in the unit diagonal.
    pub(super) fn stage_rows(&mut self, start: usize) {
        let n = self.n;
        for r in start..n {
            for k in start..r {
                self.l[k + r * n] = -self.l[r + k * n];
            }
            self.l[r + r * n] = T::one();
        }
    }

    /// [`Self::forward_suffix`] after [`Self::stage_rows`] for the columns of
    /// `x` (`n - start` entries each): each entry is `x[i] - Σ L x` as one
    /// exact dot product rounded once. Never less accurate than the FMA
    /// chain, but not bitwise equal to it. Each staged row is read once for
    /// all columns.
    pub(super) fn forward_suffix_rows(&self, x: &mut [T], start: usize) {
        let n = self.n;
        let width = n - start;
        for i in 0..width {
            let r = i + start;
            let lo = self.first.get(r).map_or(start, |&f| f.max(start));
            let row = &self.l[r * n + lo..=r * n + r];
            for column in x.chunks_mut(width) {
                column[i] = T::dot_slices(row, &column[lo - start..=i]);
            }
        }
    }

    /// [`Self::forward_suffix_rows`] for the suffix rows `rows` of a panel of
    /// columns (`x`, `n - start` rows per column): row halves with one exact
    /// product update of the lower half between them, so a panel reads L once
    /// instead of once per column; blocks up to `REC_BASE` rows take the
    /// staged-row dots. One rounding per level, as in [`ldl_rec`]. `ways`:
    /// workers granted to the products and to the columns of the blocks and
    /// updates; every entry is computed alike, so the bits do not depend on it.
    pub(super) fn forward_panel_rows(
        &self,
        x: &mut [T],
        start: usize,
        rows: std::ops::Range<usize>,
        ways: usize,
        product: &mut [T],
    ) {
        use sdpx_arithmetic::inner_parallel as ip;
        let (n, width) = (self.n, self.n - start);
        let (r0, r1) = (rows.start, rows.end);
        if r1 - r0 <= rec_base::<T>() {
            let solve = |column: &mut [T]| {
                for i in r0..r1 {
                    let r = i + start;
                    let lo = self
                        .first
                        .get(r)
                        .map_or(start, |&f| f.max(start))
                        .max(r0 + start);
                    let v = T::dot_slices(&self.l[r * n + lo..=r * n + r], &column[lo - start..=i]);
                    column[i] = v;
                }
            };
            if ways > 1 {
                // columns per task: one grain of dot work
                let work = ip::weight(T::precision_bits() as usize)
                    * ((r1 - r0) * (r1 - r0) / 2).max(1) as u128;
                let tile = (ip::grain() / work).max(1) as usize;
                x.par_chunks_mut(width).with_min_len(tile).for_each(solve);
            } else {
                x.chunks_mut(width).for_each(solve);
            }
            return;
        }
        let h = (r0 + r1) / 2;
        self.forward_panel_rows(x, start, r0..h, ways, product);
        let (m, cols) = (r1 - h, x.len() / width);
        let p = &mut product[..m * cols];
        exact_product(
            (b'N', b'N'),
            (m, cols, h - r0),
            (&self.l[start + h + (start + r0) * n..], n),
            (&x[r0..], width),
            p,
            ways,
        );
        let update = |(column, update): (&mut [T], &[T])| {
            for (v, &u) in column[h..r1].iter_mut().zip(update) {
                *v -= u;
            }
        };
        if ways > 1 {
            x.par_chunks_mut(width)
                .zip(p.par_chunks(m))
                .for_each(update);
        } else {
            x.chunks_mut(width).zip(p.chunks(m)).for_each(update);
        }
        self.forward_panel_rows(x, start, h..r1, ways, product);
    }

    /// [`Self::backward_many`] split over the ambient pool (row-interleaved
    /// columns as in [`Self::forward_blocked`]): the bottom row block
    /// finishes serially, then every earlier row applies that block's columns
    /// in parallel. A row sums its terms block by block from the bottom,
    /// ascending within a block: the `back` order of the serial sweep, so
    /// the bits are identical.
    pub(super) fn backward_blocked(&self, x: &mut [T], cols: usize) {
        let n = self.n;
        let block = self.back;
        let mut r1 = n;
        while r1 > 0 {
            let r0 = r1.saturating_sub(block);
            for i in (r0..r1).rev() {
                for k in i + 1..r1 {
                    let l = -self.l[k + i * n];
                    for c in 0..cols {
                        x[i * cols + c] =
                            crate::algebra::fast_fma(l, x[k * cols + c], x[i * cols + c]);
                    }
                }
            }
            let (head, tail) = x.split_at_mut(r0 * cols);
            let done = &tail[..(r1 - r0) * cols];
            let rows_per = (block / 2).max(1);
            head.par_chunks_mut(rows_per * cols)
                .enumerate()
                .for_each(|(p, rows)| {
                    for (j, row) in rows.chunks_mut(cols).enumerate() {
                        let i = p * rows_per + j;
                        let column = &self.l[r0 + i * n..r1 + i * n];
                        for (&lk, xk) in column.iter().zip(done.chunks(cols)) {
                            let nl = -lk;
                            for (v, &xk) in row.iter_mut().zip(xk) {
                                *v = crate::algebra::fast_fma(nl, xk, *v);
                            }
                        }
                    }
                });
            r1 = r0;
        }
    }

    /// Backward sweep in the `back` order.
    pub(super) fn backward(&self, x: &mut [T]) {
        let n = self.n;
        for i in (0..n).rev() {
            let mut r1 = n;
            while r1 > i + 1 {
                let r0 = r1.saturating_sub(self.back);
                for k in r0.max(i + 1)..r1 {
                    x[i] = crate::algebra::fast_fma(-self.l[k + i * n], x[k], x[i]);
                }
                r1 = r0;
            }
        }
    }

    // Row-major RHS lanes keep each factor coefficient live across columns.
    // Column-outer traversal reads `self.l` at unit stride while preserving
    // every entry's exact single-RHS accumulation order.
    pub(super) fn forward_many(&self, x: &mut [T], cols: usize) {
        let n = self.n;
        for k in 0..n {
            let col = &self.l[k * n..];
            let (head, tail) = x.split_at_mut((k + 1) * cols);
            let xk = &head[k * cols..];
            for (row, &lk) in tail.chunks_mut(cols).zip(&col[k + 1..n]) {
                let l = -lk;
                for (v, &xk_c) in row.iter_mut().zip(xk) {
                    *v = crate::algebra::fast_fma(l, xk_c, *v);
                }
            }
        }
    }
    pub(super) fn backward_many(&self, x: &mut [T], cols: usize) {
        let n = self.n;
        for i in (0..n).rev() {
            let mut r1 = n;
            while r1 > i + 1 {
                let r0 = r1.saturating_sub(self.back);
                for k in r0.max(i + 1)..r1 {
                    let l = -self.l[k + i * n];
                    for c in 0..cols {
                        x[i * cols + c] =
                            crate::algebra::fast_fma(l, x[k * cols + c], x[i * cols + c]);
                    }
                }
                r1 = r0;
            }
        }
    }

    /// `L D Lᵀ x = b` for a row-interleaved panel (entry (i, c) at
    /// `i * cols + c`); every column keeps the single-RHS order.
    pub(super) fn solve_many(&self, x: &mut [T], cols: usize) {
        self.forward_many(x, cols);
        for j in 0..self.n {
            for c in 0..cols {
                x[j * cols + c] *= self.dinv[j];
            }
        }
        self.backward_many(x, cols);
    }

    /// Apply a batch kernel to `chunks` column ranges of the row-interleaved
    /// panel `x` (entry (i, c) at `i * cols + c`) in parallel. Columns are
    /// independent, so the result equals one call over all columns.
    pub(super) fn chunked(
        &self,
        x: &mut [T],
        cols: usize,
        chunks: usize,
        kernel: impl Fn(&Self, &mut [T], usize) + Sync,
    ) {
        let n = self.n;
        let source: &[T] = x;
        let parts: Vec<Vec<T>> = (0..chunks)
            .into_par_iter()
            .map(|p| {
                let (c0, c1) = (cols * p / chunks, cols * (p + 1) / chunks);
                let mut part = Vec::with_capacity(n * (c1 - c0));
                for i in 0..n {
                    part.extend_from_slice(&source[i * cols + c0..i * cols + c1]);
                }
                kernel(self, &mut part, c1 - c0);
                part
            })
            .collect();
        for (p, part) in parts.iter().enumerate() {
            let (c0, c1) = (cols * p / chunks, cols * (p + 1) / chunks);
            let width = c1 - c0;
            for i in 0..n {
                x[i * cols + c0..i * cols + c1].copy_from_slice(&part[i * width..(i + 1) * width]);
            }
        }
    }

    pub(super) fn solve(&self, x: &mut [T]) {
        self.forward(x);
        for (x, d) in x.iter_mut().zip(&self.dinv) {
            *x *= *d;
        }
        self.backward(x);
    }

    /// [`Self::solve`] with both sweeps split over the ambient pool (the
    /// serial order).
    pub(super) fn solve_blocked(&self, x: &mut [T]) {
        self.forward_blocked(x, 1, FORWARD_BLOCK);
        for (x, d) in x.iter_mut().zip(&self.dinv) {
            *x *= *d;
        }
        self.backward_blocked(x, 1);
    }

    /// `solve` with the forward sweep split over `pool`. Rows are processed
    /// in blocks: once a block is final, every later row applies that
    /// block's columns in ascending order (rows are independent), then the
    /// next block finishes serially; the backward sweep is blocked the same
    /// way from the bottom ([`Self::backward_blocked`]).
    pub(super) fn solve_pooled(&self, x: &mut [T], pool: Option<&rayon::ThreadPool>) {
        match pool.filter(|p| {
            p.current_num_threads() > 1 && self.n >= f64_scaled::<T>(2 * FORWARD_BLOCK, 16)
        }) {
            Some(pool) => pool.install(|| self.solve_blocked(x)),
            None => self.solve(x),
        }
    }

    pub(super) fn solve_many_pooled(
        &self,
        x: &mut [T],
        cols: usize,
        pool: Option<&rayon::ThreadPool>,
    ) {
        if cols <= 1 {
            if cols == 1 {
                self.solve_pooled(x, pool);
            }
            return;
        }
        match pool.filter(|p| {
            p.current_num_threads() > 1 && self.n >= f64_scaled::<T>(2 * FORWARD_BLOCK, 16)
        }) {
            Some(pool) => pool.install(|| {
                self.forward_blocked(x, cols, FORWARD_BLOCK);
                x.par_chunks_mut(cols)
                    .zip(self.dinv.par_iter())
                    .for_each(|(row, &d)| {
                        for v in row {
                            *v *= d;
                        }
                    });
                self.backward_blocked(x, cols);
            }),
            None => self.solve_many(x, cols),
        }
    }
}

/// Shared base of a buffer whose parallel writers touch disjoint entries.
pub(super) struct Base<T>(pub(super) *mut T);
// SAFETY: every user writes disjoint entries (see each use).
unsafe impl<T: Send> Sync for Base<T> {}

/// Copy the strict upper triangle of the order-`t` column-major `s` into its
/// lower triangle, in blocks of 64 rows (over the ambient pool when
/// `parallel`), 64 columns at a time.
pub(super) fn mirror_upper<T: FloatT>(s: &mut [T], t: usize, parallel: bool) {
    const B: usize = 64;
    let base = Base(s.as_mut_ptr());
    let block = |b: usize| {
        let base = &base;
        let rows = b * B..((b + 1) * B).min(t);
        for i0 in (0..rows.end).step_by(B) {
            for j in rows.clone() {
                for i in i0..(i0 + B).min(j) {
                    // SAFETY: block `rows` alone reads (i, j) for i < j in
                    // its columns and writes (j, i) in its rows.
                    unsafe { *base.0.add(j + i * t) = *base.0.add(i + j * t) };
                }
            }
        }
    };
    if parallel {
        (0..t.div_ceil(B)).into_par_iter().for_each(block);
    } else {
        (0..t.div_ceil(B)).for_each(block);
    }
}
