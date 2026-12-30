//! Shared dense matrix kernels and inner-parallel work helpers for the
//! operator relative entropy cones (`OpRelEntropyCone` and `OpRelEntropyLimitCone`).
#![allow(non_snake_case)]

use crate::algebra::*;
use rayon::prelude::*;

/// Order up to which the recursive wide kernels take exact dots (64 activates
/// RNS-BLAS Schur updates for `ORE14_128bit`'s `210 × 210` `S₀` as well).
pub(super) const BASE: usize = 64;

/// Tasks for `mul_adds` exact multiply-adds over `items` independent
/// pieces: more than one only on a solver-pool lane with spare workers (the
/// inner-parallel gate) or with ways granted to the calling block
/// (`with_split_hint` on a pool thread). Entries stay one dot each, so
/// results do not depend on the split.
fn tasks_for_bits(prec_bits: usize, mul_adds: usize, items: usize) -> usize {
    use sdpx_arithmetic::inner_parallel as ip;
    let work = mul_adds as u128 * ip::weight(prec_bits);
    let hint = rayon::current_thread_index().map_or(1, |_| crate::algebra::split_hint());
    ip::tasks(work, items).max(ip::tasks_if(hint > 1, work, items).min(hint))
}

pub(super) fn tasks<T: FloatT>(mul_adds: usize, items: usize) -> usize {
    tasks_for_bits(T::precision_bits() as usize, mul_adds, items)
}

#[inline(never)]
fn items_dyn(prec_bits: usize, count: usize, mul_adds: usize, f: &(dyn Fn(usize) + Sync)) {
    use sdpx_arithmetic::inner_parallel::board;
    let t = tasks_for_bits(prec_bits, mul_adds, count);
    if t <= 1 {
        (0..count).for_each(f);
    } else if board::offered() {
        board::run(count, f);
    } else {
        // At most `t` pieces: an n² pass split by items at n = 256 woke
        // every worker for 50 µs of work (0.6 ms per CG step at 32 threads).
        (0..count)
            .into_par_iter()
            .with_min_len(count.div_ceil(t))
            .for_each(f);
    }
}

/// `f(k)` for `k < count` when [`tasks`] grants a split of `mul_adds`:
/// posted on the scaling queue's board, whose idle workers only help posts,
/// else on the pool. Who runs an item never changes it.
#[inline(always)]
pub(super) fn items<T: FloatT>(count: usize, mul_adds: usize, f: impl Fn(usize) + Sync) {
    items_dyn(T::precision_bits() as usize, count, mul_adds, &f);
}

/// A buffer whose parallel items write disjoint entries.
pub(super) struct Out<T>(pub(super) *mut T);
// SAFETY: every user writes each entry from one item alone.
unsafe impl<T> Sync for Out<T> {}

/// `f(k, piece)` over the `len`-element pieces of `out` (the last may be
/// shorter), split as [`items`].
pub(super) fn pieces<T: FloatT>(
    out: &mut [T],
    len: usize,
    mul_adds: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let (base, total) = (Out(out.as_mut_ptr()), out.len());
    items::<T>(total.div_ceil(len), mul_adds, |k| {
        let (start, base) = (k * len, &base);
        let end = (start + len).min(total);
        // SAFETY: piece k is [start, end), owned by item k alone.
        f(k, unsafe {
            std::slice::from_raw_parts_mut(base.0.add(start), end - start)
        });
    });
}

/// `vec![T::zero(); len]` written as [`items`]: a large buffer's first
/// touch is otherwise a serial pass of its owner.
pub(super) fn zeros<T: FloatT>(len: usize) -> Vec<T> {
    const PIECE: usize = 1 << 14;
    let mut v: Vec<T> = Vec::with_capacity(len);
    let base = Out(v.as_mut_ptr());
    items::<T>(len.div_ceil(PIECE), len, |k| {
        let base = &base;
        for e in k * PIECE..(k * PIECE + PIECE).min(len) {
            // SAFETY: entry e lies within the capacity and is written once.
            unsafe { base.0.add(e).write(T::zero()) };
        }
    });
    // SAFETY: every entry was written above.
    unsafe { v.set_len(len) };
    v
}

/// Columns `0..cols` of the `rows`-row block at `a` (leading dimension
/// `ld`) as [`pieces`] of `ld` entries, the last cut at the block's end.
fn columns<T: FloatT>(
    a: &mut [T],
    (rows, cols, ld): (usize, usize, usize),
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if cols > 0 {
        pieces::<T>(&mut a[..(cols - 1) * ld + rows], ld, rows * cols, f);
    }
}

/// `rayon::join` when a spare worker can take `b` (the paired gate);
/// outside a pool rayon would use its global pool.
pub(super) fn join_if<RA: Send, RB: Send>(
    paired: bool,
    a: impl FnOnce() -> RA + Send,
    b: impl FnOnce() -> RB + Send,
) -> (RA, RB) {
    if paired {
        rayon::join(a, b)
    } else {
        (a(), b())
    }
}

/// Whether an order-`n` cone's step trials split their kernels: based on the
/// `(2m)³ / 6` cost of `S₀` (`2m = n(n+1)`), not `n³` alone, so `ORE14` at
/// 128-bit and `ORE20` at binary64 activate inner splitting while tiny cones
/// (`n <= 7`) stay serial.
pub(super) fn heavy<T: FloatT>(n: usize) -> bool {
    use sdpx_arithmetic::inner_parallel as ip;
    let m2 = (n * (n + 1)) as u128;
    (m2.saturating_pow(3) / 6).saturating_mul(ip::weight(T::precision_bits() as usize))
        >= 4 * ip::grain()
}

/// `c = op(a)·op(b)` (`m × n`, inner `k`): one exact sum rounded once per
/// entry, with the spare workers [`tasks`] grants offered to the residue
/// product.
pub(super) fn product<T: FloatT>(
    (ta, tb): (u8, u8),
    (m, n, k): (usize, usize, usize),
    (a, lda): (&[T], usize),
    (b, ldb): (&[T], usize),
    c: &mut [T],
) {
    let ways = tasks::<T>(m * n * k, usize::MAX);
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

#[inline]
pub(super) fn tri(i: usize, j: usize) -> usize {
    // svec index of (i, j), i ≤ j (upper triangle by column)
    j * (j + 1) / 2 + i
}

/// Narrowest column tile of [`gemm_jobs`]: narrower tiles are matrix-vector
/// products that reread `a`.
const GEMM_TILE: usize = 32;

/// `c = op(a)·op(b)` (`n × n`) for each job `(ta, tb, a, b, c)`. Binary64 runs
/// the jobs' column tiles (`>= GEMM_TILE` wide, ~2 per worker) on the pool when
/// [`tasks`] grants a split; wide precision runs each job through `T::xgemm`.
pub(super) fn gemm_jobs<T: FloatT>(n: usize, jobs: &mut [(bool, bool, &[T], &[T], &mut [T])]) {
    if n == 0 || jobs.is_empty() {
        return;
    }
    let work = jobs.len() * n * n * n;
    let (ni, t) = (n as i32, |x: bool| if x { b'T' } else { b'N' });
    let mul = |ta, tb, a: &[T], b: &[T], out: &mut [T], cols: usize| {
        T::xgemm(
            t(ta),
            t(tb),
            ni,
            cols as i32,
            ni,
            T::one(),
            a,
            ni,
            b,
            ni,
            T::zero(),
            out,
            ni,
        );
    };
    if T::IS_MPFR {
        if jobs.len() == 1 {
            let ways = tasks::<T>(work, usize::MAX);
            let (ta, tb, a, b, c) = &mut jobs[0];
            crate::algebra::with_split_hint(ways, || mul(*ta, *tb, a, b, &mut c[..n * n], n));
            return;
        }
        let job_ways = tasks::<T>(work, jobs.len());
        if job_ways <= 1 {
            let split = tasks::<T>(n * n * n, usize::MAX);
            for (ta, tb, a, b, c) in jobs {
                crate::algebra::with_split_hint(split, || mul(*ta, *tb, a, b, &mut c[..n * n], n));
            }
            return;
        }
        let per_job = (tasks::<T>(work, usize::MAX) / job_ways.max(1)).max(1);
        let outs: Vec<Out<T>> = jobs.iter_mut().map(|j| Out(j.4.as_mut_ptr())).collect();
        let ins: Vec<(bool, bool, &[T], &[T])> = jobs.iter().map(|j| (j.0, j.1, j.2, j.3)).collect();
        items::<T>(jobs.len(), work, |item| {
            let (ta, tb, a, b) = ins[item];
            // SAFETY: each item owns its distinct output slice `jobs[item].4`.
            let out = unsafe { std::slice::from_raw_parts_mut(outs[item].0, n * n) };
            crate::algebra::with_split_hint(per_job, || mul(ta, tb, a, b, out, n));
        });
        return;
    }
    let ways = if n >= GEMM_TILE {
        tasks::<T>(work, jobs.len() * n.div_ceil(GEMM_TILE)).min(2 * rayon::current_num_threads())
    } else {
        1
    };
    let len = if ways <= 1 {
        n
    } else {
        n.div_ceil(ways.div_ceil(jobs.len())).max(GEMM_TILE).min(n)
    };
    let tiles = n.div_ceil(len);
    // Most calls are a single small product. The unsplit paths need
    // neither the pointer arrays nor shared access to mutable outputs.
    if tiles == 1 && (ways <= 1 || jobs.len() == 1) {
        for (ta, tb, a, b, c) in jobs {
            mul(*ta, *tb, a, b, &mut c[..n * n], n);
        }
        return;
    }
    let outs: Vec<Out<T>> = jobs.iter_mut().map(|j| Out(j.4.as_mut_ptr())).collect();
    let ins: Vec<(bool, bool, &[T], &[T])> = jobs.iter().map(|j| (j.0, j.1, j.2, j.3)).collect();
    items::<T>(jobs.len() * tiles, work, |item| {
        let ((ta, tb, a, b), c0) = (ins[item / tiles], item % tiles * len);
        let cols = len.min(n - c0);
        // SAFETY: this item alone owns columns `[c0, c0 + cols)` of its output.
        let out =
            unsafe { std::slice::from_raw_parts_mut(outs[item / tiles].0.add(c0 * n), cols * n) };
        let b = &b[if tb { c0 } else { c0 * n }..];
        mul(ta, tb, a, b, out, cols);
    });
}

pub(super) fn gemm<T: FloatT>(ta: bool, tb: bool, n: usize, a: &[T], b: &[T], c: &mut [T]) {
    gemm_jobs(n, &mut [(ta, tb, a, b, c)]);
}

/// Lower Cholesky factor in place (upper triangle zeroed); false unless ≻ 0.
/// Wide types go left-looking on rows, each entry one exact dot product
/// rounded once (3× faster than potrf's FMA chains at order 72); binary64
/// keeps LAPACK.
pub(super) fn cholesky<T: FloatT>(n: usize, a: &mut [T]) -> bool {
    if !factor_lower(n, a) {
        return false;
    }
    for j in 1..n {
        a[j * n..j * n + j].fill(T::zero());
    }
    true
}

// Write only the requested triangle. S₀ reuses the other half for row access.
fn factor_lower<T: FloatT>(n: usize, a: &mut [T]) -> bool {
    if T::IS_MPFR {
        return cholesky_rec(n, a, n);
    }
    let mut info = 0;
    T::xpotrf(b'L', n as i32, a, n as i32, &mut info);
    info == 0 && (0..n).all(|i| a[i + i * n].is_finite() && a[i + i * n] > T::zero())
}

/// Wide [`cholesky`] of the order-`n` block at `a` (leading dimension `ld`),
/// left-looking on rows, writing only the lower triangle (upper untouched):
/// each entry one exact dot product rounded once.
fn cholesky_dots<T: FloatT>(n: usize, a: &mut [T], ld: usize) -> bool {
    use sdpx_arithmetic::inner_parallel as ip;
    crate::algebra::scratch::with_scratch(|(r, col): &mut (Vec<T>, Vec<T>)| {
        r.resize(n * n, T::zero());
        // rows per piece: quarter-grain keeps 16 workers busy on n = 64..128
        let grain = (ip::grain() / 4 / ip::weight(T::precision_bits() as usize)).max(1);
        for j in 0..n {
            let rj = j * n;
            let aj = j * ld;
            let d = a[j + aj] - T::dot_slices(&r[rj..rj + j], &r[rj..rj + j]);
            if !(d.is_finite() && d > T::zero()) {
                return false;
            }
            let d = d.sqrt();
            let inv_d = d.recip();
            r[rj + j] = d;
            let rr: &[T] = r;
            let entry = |i: usize| {
                (a[i + aj] - T::dot_slices(&rr[i * n..i * n + j], &rr[rj..rj + j])) * inv_d
            };
            let rows = n - j - 1;
            let tile = (grain / j.max(1) as u128).max(1) as usize;
            col.resize(rows, T::zero());
            pieces::<T>(col, tile, rows * j, |k, p| {
                for (q, v) in p.iter_mut().enumerate() {
                    *v = entry(j + 1 + k * tile + q);
                }
            });
            for (i, &v) in (j + 1..n).zip(col.iter()) {
                r[i * n + j] = v;
            }
        }
        for j in 0..n {
            let aj = j * ld;
            for i in j..n {
                a[i + aj] = r[j + i * n];
            }
        }
        true
    })
}

/// Lower Cholesky factor of the order-`n` block at `a` (leading dimension
/// `ld`) in place, upper triangle untouched. Halving recursively makes the
/// panel solve and the Schur update large exact products (each entry the
/// exact sum rounded once, then subtracted), so residue operands are encoded
/// once per large product; blocks up to [`BASE`] take [`cholesky_dots`].
fn cholesky_rec<T: FloatT>(n: usize, a: &mut [T], ld: usize) -> bool {
    if n <= BASE {
        return cholesky_dots(n, a, ld);
    }
    let (n1, n2) = (n / 2, n - n / 2);
    factor_panel(n1, n2, n1, a, ld) && factor_trailing(n1, n2, a, ld)
}

// Factor the leading n1 rows and solve the n2 rows starting at offset.
// An independent panel in between is structurally zero.
fn factor_panel<T: FloatT>(n1: usize, n2: usize, offset: usize, a: &mut [T], ld: usize) -> bool {
    if !cholesky_rec(n1, a, ld) {
        return false;
    }
    solve_panel(n2, n1, offset, a, ld);
    true
}

fn factor_trailing<T: FloatT>(n1: usize, n2: usize, a: &mut [T], ld: usize) -> bool {
    let n = n1 + n2;
    let (left, right) = a.split_at_mut(n1 * ld);
    let l21 = &left[n1..];
    // packed (j, i), j ≤ i, is the Schur term (i, j)
    let mut packed = zeros::<T>(n2 * (n2 + 1) / 2);
    let ways = tasks::<T>(n2 * n2 * n1 / 2, usize::MAX);
    let upper = crate::algebra::with_split_hint(ways, || {
        T::xgemm_upper_exact(
            b'N',
            b'T',
            n2,
            n2,
            n1,
            l21,
            ld,
            l21,
            ld,
            &mut packed,
            None,
            None,
        )
    });
    if upper {
        columns(right, (n, n2, ld), |j, c| {
            for i in j..n2 {
                c[n1 + i] -= packed[i * (i + 1) / 2 + j];
            }
        });
    } else {
        let mut s = vec![T::zero(); n2 * n2];
        product((b'N', b'T'), (n2, n2, n1), (l21, ld), (l21, ld), &mut s);
        for j in 0..n2 {
            for i in j..n2 {
                right[n1 + i + j * ld] -= s[i + j * n2];
            }
        }
    }
    cholesky_rec(n2, &mut right[n1..], ld)
}

/// Solve X·Lᵀ = B in place. The first n rows contain L and the m
/// right-hand sides start at row offset in the same strided panel.
/// An intervening independent block, if any, is left untouched.
fn solve_panel<T: FloatT>(m: usize, n: usize, offset: usize, a: &mut [T], ld: usize) {
    debug_assert!(offset >= n && offset + m <= ld);
    if n <= BASE {
        crate::algebra::scratch::with_scratch(
            |(lr, inv_diag, rows): &mut (Vec<T>, Vec<T>, Vec<T>)| {
                lr.resize(n * n, T::zero());
                inv_diag.resize(n, T::zero());
                for c in 0..n {
                    let lc = &a[c * ld..];
                    inv_diag[c] = lc[c].recip();
                    for r in c..n {
                        lr[r * n + c] = lc[r];
                    }
                }
                rows.resize(m * n, T::zero());
                let b = &mut a[offset..];
                let (lr_ref, inv_ref): (&[T], &[T]) = (lr, inv_diag);
                pieces::<T>(&mut rows[..m * n], n, m * n * n / 2, |r, x| {
                    for j in 0..n {
                        let v = b[j * ld + r] - T::dot_slices(&x[..j], &lr_ref[j * n..j * n + j]);
                        x[j] = v * inv_ref[j];
                    }
                });
                columns(b, (m, n, ld), |c, bc| {
                    for r in 0..m {
                        bc[r] = rows[r * n + c];
                    }
                });
            },
        );
        return;
    }
    let (n1, n2) = (n / 2, n - n / 2);
    solve_panel(m, n1, offset, a, ld);
    // L21 and the solved columns of B are disjoint rows of the same
    // panel. Both are read-only during the update into the right panel.
    let (left, right) = a.split_at_mut(n1 * ld);
    crate::algebra::scratch::with_scratch(|p: &mut Vec<T>| {
        p.resize(m * n2, T::zero());
        product(
            (b'N', b'T'),
            (m, n2, n1),
            (&left[offset..], ld),
            (&left[n1..], ld),
            p,
        );
        columns(&mut right[offset..], (m, n2, ld), |j, c| {
            for (c, &v) in c.iter_mut().zip(&p[j * m..(j + 1) * m]) {
                *c -= v;
            }
        });
    });
    solve_panel(m, n2, offset - n1, &mut right[n1..], ld);
}


/// L⁻¹ of a lower triangular L by forward substitution (lower triangle),
/// each entry one exact dot product; binary64 solves against the identity
/// with TRSM.
pub(super) fn lower_inverse<T: FloatT>(n: usize, l: &[T], li: &mut [T]) {
    li.fill(T::zero());
    if !T::IS_MPFR {
        (0..n).for_each(|i| li[i + i * n] = T::one());
        T::xtrsm_lower(n, l, li, false);
        return;
    }
    if n > BASE {
        return lower_inverse_rec(n, l, n, li, n);
    }
    lower_inverse_dots(n, l, n, li, n);
}

fn lower_inverse_dots<T: FloatT>(n: usize, l: &[T], ldl: usize, li: &mut [T], ldli: usize) {
    crate::algebra::scratch::with_scratch(|(rows, inv_diag): &mut (Vec<T>, Vec<T>)| {
        rows.resize(n * n, T::zero());
        inv_diag.resize(n, T::zero());
        for j in 0..n {
            let lj = &l[j * ldl..];
            inv_diag[j] = lj[j].recip();
            for i in j..n {
                rows[j + i * n] = lj[i];
            }
        }
        let (rows_ref, inv_ref): (&[T], &[T]) = (rows, inv_diag);
        // columns are independent
        columns(li, (n, n, ldli), |col, lc| {
            lc[col] = inv_ref[col];
            for i in col + 1..n {
                let v = T::dot_slices(&rows_ref[i * n + col..i * n + i], &lc[col..i]);
                lc[i] = -v * inv_ref[i];
            }
        });
    });
}

/// L⁻¹ (`x`, leading dimension `ldx`, strict upper triangle left zero) of
/// the order-`n` lower L at `l`: X21 = −X22·(L21·X11) from the inverses of
/// the halves, two exact products per level; up to [`BASE`],
/// [`lower_inverse_dots`]. The second product is formed transposed,
/// X21ᵀ = −Tᵀ·X22ᵀ, so both right operands are triangular and the residue
/// product skips their zero inner terms.
fn lower_inverse_rec<T: FloatT>(n: usize, l: &[T], ldl: usize, x: &mut [T], ldx: usize) {
    if n <= BASE {
        return lower_inverse_dots(n, l, ldl, x, ldx);
    }
    let (n1, n2) = (n / 2, n - n / 2);
    let (x1, x2) = x.split_at_mut(n1 * ldx);
    let split = rayon::current_thread_index().is_some()
        && tasks::<T>((n1 * n1 * n1 + n2 * n2 * n2) / 6, 2) > 1;
    join_if(
        split,
        || lower_inverse_rec(n1, l, ldl, x1, ldx),
        || lower_inverse_rec(n2, &l[n1 + n1 * ldl..], ldl, &mut x2[n1..], ldx),
    );
    let mut t = zeros::<T>(n2 * n1);
    product(
        (b'N', b'N'),
        (n2, n1, n1),
        (&l[n1..], ldl),
        (x, ldx),
        &mut t,
    );
    let mut p = zeros::<T>(n1 * n2);
    product(
        (b'T', b'T'),
        (n1, n2, n2),
        (&t, n2),
        (&x[n1 + n1 * ldx..], ldx),
        &mut p,
    );
    columns(x, (n, n1, ldx), |j, c| {
        for i in 0..n2 {
            c[n1 + i] = -p[j + i * n1];
        }
    });
}

/// Inverse of a symmetric positive definite matrix from its lower factor:
/// L⁻ᵀL⁻¹ (LAPACK's potri: a third of the products of solving against the
/// identity), each entry one exact dot product of two columns of L⁻¹.
/// `None` if an entry is not finite. Each buffer is freed after its last
/// use: the four order-2652 S₀ of Hubbard all3, inverted together, held L,
/// L⁻¹, the inverse and the product's residues at once (1.67 GB each).
pub(super) fn spd_inverse<T: FloatT>(n: usize, mut l: Vec<T>) -> Option<Vec<T>> {
    if n == 0 {
        return Some(l);
    }
    let finite = |v: &[T]| v.iter().all(|v| v.is_finite());
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: `T` is `f64`, checked by `TypeId`. `dpotri` computes
        // (L L^T)^{-1} in place in the lower triangle using half the flops
        // and zero extra n×n allocations compared to trsm + syrk.
        let l_f64: &mut [f64] =
            unsafe { std::slice::from_raw_parts_mut(l.as_mut_ptr() as *mut f64, l.len()) };
        let ni = n as i32;
        let mut info = 0i32;
        unsafe {
            lapack::dpotri(b'L', ni, l_f64, ni, &mut info);
        }
        if info != 0 {
            return None;
        }
        mirror_lower(n, &mut l);
        return finite(&l).then_some(l);
    }
    let mut li = zeros::<T>(n * n);
    lower_inverse(n, &l, &mut li);
    drop(l);
    // One exact symmetric product (residue operands encoded once), else
    // exact dots: either way each entry is one exact sum rounded once.
    if T::residue_product_applies(n, n, n) {
        let mut packed = zeros::<T>(n * (n + 1) / 2);
        let ways = tasks::<T>(n * n * n / 2, usize::MAX);
        let exact = crate::algebra::with_split_hint(ways, || {
            T::xgemm_upper_exact(b'T', b'N', n, n, n, &li, n, &li, n, &mut packed, None, None)
        });
        if exact {
            drop(li);
            let mut out = zeros::<T>(n * n);
            pieces::<T>(&mut out, n, n * n, |j, oc| {
                oc[..=j].copy_from_slice(&packed[j * (j + 1) / 2..j * (j + 1) / 2 + j + 1]);
                for i in j + 1..n {
                    oc[i] = packed[i * (i + 1) / 2 + j];
                }
            });
            return finite(&packed).then_some(out);
        }
    }
    let mut out = zeros::<T>(n * n);
    pieces::<T>(&mut out, n, n * n * n / 6, |j, oc| {
        for i in j..n {
            oc[i] = T::dot_slices(&li[i + i * n..(i + 1) * n], &li[i + j * n..(j + 1) * n]);
        }
    });
    mirror_lower(n, &mut out);
    finite(&out).then_some(out)
}

pub(super) fn symmetrize<T: FloatT>(n: usize, a: &mut [T]) {
    // Item k owns the pairs whose larger index lies in its block of W.
    const W: usize = 16;
    let half: T = (0.5).as_T();
    let base = Out(a.as_mut_ptr());
    items::<T>(n.div_ceil(W), n * n / 2, |k| {
        let (a, j0, j1) = (&base, k * W, (k * W + W).min(n));
        for i in 0..j1 {
            for j in j0.max(i + 1)..j1 {
                // SAFETY: (i, j) and (j, i) belong to item k alone.
                unsafe {
                    let (u, l) = (a.0.add(i + j * n), a.0.add(j + i * n));
                    let v = (*u + *l) * half;
                    *u = v;
                    *l = v;
                }
            }
        }
    });
}

/// Symmetric eigendecomposition (ascending), vectors in `u`.
pub(super) fn sym_eig<T: FloatT>(n: usize, a: &mut [T], w: &mut [T], u: &mut [T]) -> bool {
    crate::algebra::scratch::with_scratch(
        |(isuppz, work, iwork): &mut (Vec<i32>, Vec<T>, Vec<i32>)| {
            let ni = n as i32;
            let (mut m, mut info) = (0, 0);
            isuppz.resize(2 * n.max(1), 0);
            if work.is_empty() {
                work.push(T::zero());
            }
            if iwork.is_empty() {
                iwork.push(0);
            }
            let (zero, tol) = (T::zero(), -T::one());
            T::xsyevr(
                b'V', b'A', b'U', ni, a, ni, zero, zero, 0, 0, tol, &mut m, w, u, ni, isuppz, work,
                -1, iwork, -1, &mut info,
            );
            if info != 0 {
                return false;
            }
            let lwork = work[0].to_usize().unwrap_or(1).max(1);
            let liwork = iwork[0].max(1) as usize;
            work.resize(lwork, T::zero());
            iwork.resize(liwork, 0);
            T::xsyevr(
                b'V',
                b'A',
                b'U',
                ni,
                a,
                ni,
                zero,
                zero,
                0,
                0,
                tol,
                &mut m,
                w,
                u,
                ni,
                isuppz,
                work,
                lwork as i32,
                iwork,
                liwork as i32,
                &mut info,
            );
            info == 0 && m == ni
        },
    )
}

pub(super) fn smat<T: FloatT>(n: usize, x: &[T], out: &mut [T]) {
    let r = T::FRAC_1_SQRT_2();
    if n < 64 {
        for j in 0..n {
            for i in 0..j {
                let v = x[tri(i, j)] * r;
                out[i + j * n] = v;
                out[j + i * n] = v;
            }
            out[j + j * n] = x[tri(j, j)];
        }
        return;
    }
    pieces::<T>(&mut out[..n * n], n, n * n, |j, col| {
        for (i, o) in col.iter_mut().enumerate() {
            *o = match i.cmp(&j) {
                std::cmp::Ordering::Less => x[tri(i, j)] * r,
                std::cmp::Ordering::Equal => x[tri(j, j)],
                std::cmp::Ordering::Greater => x[tri(j, i)] * r,
            };
        }
    });
}

pub(super) fn svec<T: FloatT>(n: usize, a: &[T], out: &mut [T]) {
    let r = T::FRAC_1_SQRT_2();
    if n < 64 {
        for j in 0..n {
            for i in 0..j {
                out[tri(i, j)] = (a[i + j * n] + a[j + i * n]) * r;
            }
            out[tri(j, j)] = a[j + j * n];
        }
        return;
    }
    let base = Out(out[..n * (n + 1) / 2].as_mut_ptr());
    items::<T>(n, n * n, |j| {
        let base = &base;
        for i in 0..j {
            // SAFETY: entries `tri(·, j)` of column `j` belong to item `j` alone.
            unsafe { *base.0.add(tri(i, j)) = (a[i + j * n] + a[j + i * n]) * r };
        }
        // SAFETY: as above.
        unsafe { *base.0.add(tri(j, j)) = a[j + j * n] };
    });
}

/// [`congruence`] of each `n × n` matrix stacked in `m`, batching binary64
/// products across all stacked matrices as one [`gemm_jobs`] call per side.
pub(super) fn congruences<T: FloatT>(
    n: usize,
    b: &[T],
    m: &[T],
    left_t: bool,
    tmp: &mut [T],
    out: &mut [T],
) {
    let nn = n * n;
    if T::IS_MPFR {
        for ((mi, ti), oi) in m
            .chunks_exact(nn)
            .zip(tmp.chunks_exact_mut(nn))
            .zip(out.chunks_exact_mut(nn))
        {
            congruence(n, b, mi, left_t, ti, oi);
        }
        return;
    }
    let mut jobs: Vec<_> = m
        .chunks_exact(nn)
        .zip(tmp.chunks_exact_mut(nn))
        .map(|(m, t)| (false, !left_t, m, b, t))
        .collect();
    gemm_jobs(n, &mut jobs);
    let mut jobs: Vec<_> = tmp
        .chunks_exact(nn)
        .zip(out.chunks_exact_mut(nn))
        .map(|(t, o)| (left_t, false, b, t, o))
        .collect();
    gemm_jobs(n, &mut jobs);
    for o in out.chunks_exact_mut(nn) {
        symmetrize(n, o);
    }
}

/// `out = Bᵀ·M·B` (`left_t`) or `B·M·Bᵀ` for symmetric `M`, through `tmp`.
/// At wide precision, routes through one exact upper-triangle RNS congruence
/// (rounded once, sharing `B`'s residues and inner-parallel split hint) when
/// profitable, falling back to `product` + `symmetrize`.
pub(super) fn congruence<T: FloatT>(
    n: usize,
    b: &[T],
    m: &[T],
    left_t: bool,
    tmp: &mut [T],
    out: &mut [T],
) {
    congruence_cached(n, b, m, left_t, tmp, out, None);
}

pub(super) fn congruence_cached<T: FloatT>(
    n: usize,
    b: &[T],
    m: &[T],
    left_t: bool,
    tmp: &mut [T],
    out: &mut [T],
    cache_a: Option<&mut crate::algebra::ResidueCache>,
) {
    if T::IS_MPFR && n > 0 {
        let ta = if left_t { b'T' } else { b'N' };
        let ways = tasks::<T>(2 * n * n * n, usize::MAX);
        let exact = crate::algebra::with_split_hint(ways, || {
            T::xcongruence_exact(ta, n, n, b, n, m, n, out, true, None, cache_a)
        });
        if exact {
            for j in 0..n {
                for i in 0..j {
                    out[j + i * n] = out[i + j * n];
                }
            }
            return;
        }
    }
    if left_t {
        product((b'N', b'N'), (n, n, n), (m, n), (b, n), tmp); // M B
        product((b'T', b'N'), (n, n, n), (b, n), (tmp, n), out); // Bᵀ M B
    } else {
        product((b'N', b'T'), (n, n, n), (m, n), (b, n), tmp); // M Bᵀ
        product((b'N', b'N'), (n, n, n), (b, n), (tmp, n), out); // B M Bᵀ
    }
    symmetrize(n, out);
}

pub(super) const DOT_PANEL_MIN: usize = 4 * BASE;

pub(super) fn mirror_lower<T: FloatT>(n: usize, a: &mut [T]) {
    for j in 1..n {
        for i in 0..j {
            a[j * n + i] = a[i * n + j];
        }
    }
}

/// An S₀ entry couples two unordered pairs only if they share an index.
/// Split the spectrum in half. Eliminate pairs internal to either half
/// independently, then update the common cross-pair block once.
pub(super) fn spectral_order<T: FloatT>(n: usize) -> Vec<usize> {
    let a = n / 2;
    if !T::IS_MPFR || a * (a + 1) < BASE {
        return Vec::new();
    }
    let m = n * (n + 1) / 2;
    let mut order = Vec::with_capacity(2 * m);
    for side in [0, 2, 1] {
        for start in [0, m] {
            for j in 0..n {
                for i in 0..=j {
                    if usize::from(i >= a) + usize::from(j >= a) == side {
                        order.push(start + tri(i, j));
                    }
                }
            }
        }
    }
    order
}

pub(super) fn spectral_cholesky<T: FloatT>(n: usize, matrix: &mut [T]) -> bool {
    use sdpx_arithmetic::inner_parallel as ip;
    let (a, b) = (n / 2, n - n / 2);
    let (p, q) = (a * (a + 1), b * (b + 1));
    let (k, m) = (p + q, 2 * a * b);
    let d = k + m;
    debug_assert!(d >= DOT_PANEL_MIN && matrix.len() == d * d);
    let (first, second) = matrix[..k * d].split_at_mut(p * d);
    let paired = rayon::current_thread_index().is_some() && tasks::<T>(k * k * m, 2) > 1;
    let (inner, pairs, hint) = (ip::active(), ip::paired(), crate::algebra::split_hint());
    let panel = |cols, offset, block: &mut [T]| {
        let _guard = ip::Guard::enter_levels(inner, pairs);
        crate::algebra::with_split_hint(if paired { hint.div_ceil(2) } else { hint }, || {
            factor_panel(cols, m, offset, block, d)
        })
    };
    let (left, right) = join_if(
        paired,
        || panel(p, k, first),
        || panel(q, q, &mut second[p..]),
    );
    if !left || !right || !factor_trailing(k, m, matrix, d) {
        return false;
    }
    mirror_lower(d, matrix);
    true
}

/// Store the rows of a large S₀ factor in its otherwise unused upper
/// triangle. Panel solves and products then read contiguous exact dots.
/// Other Cholesky callers still receive a triangular matrix.
pub(super) fn schur_cholesky<T: FloatT>(n: usize, a: &mut [T]) -> bool {
    if n < DOT_PANEL_MIN || std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        return cholesky(n, a);
    }
    if !factor_lower(n, a) {
        return false;
    }
    mirror_lower(n, a);
    true
}

/// L x = b. Only the current panel depends on the preceding pivot.
/// Remaining rows consume the solved panel as independent exact dots.
fn solve_lower<T: FloatT>(l: &[T], out: &mut [T], mut inverse: Option<&mut [T]>) {
    let dim = out.len();
    let panel = dim >= DOT_PANEL_MIN;
    let width = if panel { BASE } else { dim.max(1) };
    let _guard =
        rayon::current_thread_index().map(|_| sdpx_arithmetic::inner_parallel::Guard::enter());
    for first in (0..dim).step_by(width) {
        let end = (first + width).min(dim);
        let (solved, tail) = out.split_at_mut(end);
        for j in first..end {
            let col = &l[j * dim..];
            if panel && j > first {
                solved[j] -= T::dot_slices(&col[first..j], &solved[first..j]);
            }
            let x = if let Some(inv) = inverse.as_deref_mut() {
                inv[j] = col[j].recip();
                solved[j] * inv[j]
            } else {
                solved[j] / col[j]
            };
            solved[j] = x;
            if !panel {
                for i in j + 1..end {
                    solved[i] -= col[i] * x;
                }
            }
        }
        if !tail.is_empty() {
            const ROWS: usize = 16;
            pieces::<T>(tail, ROWS, (end - first) * (dim - end), |k, rows| {
                for (i, y) in (end + k * ROWS..).zip(rows) {
                    *y -= T::dot_slices(&l[i * dim + first..i * dim + end], &solved[first..end]);
                }
            });
        }
    }
}

/// Solve `L Lᵀ out = v` given the [`schur_cholesky`] factor (`dim × dim`,
/// column-major), without forming `(L Lᵀ)⁻¹`. Uses `blas::dtrsv` for binary64
/// and exact dots for wide precision.
pub(super) fn cholesky_solve<T: FloatT>(dim: usize, l: &[T], v: &[T], out: &mut [T]) {
    if dim == 0 {
        return;
    }
    out[..dim].copy_from_slice(&v[..dim]);
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: `T` is `f64`, checked by `TypeId`.
        unsafe {
            let lf = std::slice::from_raw_parts(l.as_ptr() as *const f64, dim * dim);
            let of = std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut f64, dim);
            let d = dim as i32;
            blas::dtrsv(b'L', b'N', b'N', d, lf, d, of, 1);
            blas::dtrsv(b'L', b'T', b'N', d, lf, d, of, 1);
        }
        return;
    }
    crate::algebra::scratch::with_scratch(|inv_diag: &mut Vec<T>| {
        inv_diag.resize(dim, T::zero());
        solve_lower(l, &mut out[..dim], Some(inv_diag));
        // Lᵀ x = y. A solved panel is contiguous in every earlier column.
        let _guard =
            rayon::current_thread_index().map(|_| sdpx_arithmetic::inner_parallel::Guard::enter());
        let width = if dim >= DOT_PANEL_MIN { BASE } else { dim };
        for first in (0..dim).step_by(width).rev() {
            let end = (first + width).min(dim);
            for j in (first..end).rev() {
                let mut value = out[j];
                if j + 1 < end {
                    value -= T::dot_slices(&l[j * dim + j + 1..j * dim + end], &out[j + 1..end]);
                }
                out[j] = value * inv_diag[j];
            }
            if first > 0 {
                const ROWS: usize = 8;
                let (rest, solved) = out[..end].split_at_mut(first);
                pieces::<T>(rest, ROWS, first * (end - first), |k, rows| {
                    for (j, y) in (k * ROWS..).zip(rows) {
                        *y -= T::dot_slices(&l[j * dim + first..j * dim + end], solved);
                    }
                });
            }
        }
    });
}

/// Compute `wᵀ (L Lᵀ)⁻¹ w = ‖L⁻¹ w‖²` given the [`schur_cholesky`] factor
/// (`dim × dim`, column-major). Uses `blas::dtrsv` + `ddot` for binary64.
pub(super) fn cholesky_norm<T: FloatT>(dim: usize, l: &[T], mut w: Vec<T>) -> T {
    if dim == 0 {
        return T::zero();
    }
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: `T` is `f64`, checked by `TypeId`.
        let q = unsafe {
            let lf = std::slice::from_raw_parts(l.as_ptr() as *const f64, dim * dim);
            let wf = std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut f64, dim);
            let d = dim as i32;
            blas::dtrsv(b'L', b'N', b'N', d, lf, d, wf, 1);
            blas::ddot(d, wf, 1, wf, 1)
        };
        return T::from_f64(q).unwrap();
    }
    solve_lower(l, &mut w[..dim], None);
    w[..dim].iter().fold(T::zero(), |q, &x| q + x * x)
}

/// Apply `out = L Lᵀ v` given the [`schur_cholesky`] factor (`dim × dim`,
/// column-major): `u = Lᵀ v`, `out = L u`. Uses `blas::dtrmv` for binary64
/// and contiguous `dot_slices` for wide precision.
pub(super) fn cholesky_apply<T: FloatT>(dim: usize, l: &[T], v: &[T], out: &mut [T]) {
    if dim == 0 {
        return;
    }
    out[..dim].copy_from_slice(&v[..dim]);
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: `T` is `f64`, checked by `TypeId`.
        unsafe {
            let lf = std::slice::from_raw_parts(l.as_ptr() as *const f64, dim * dim);
            let of = std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut f64, dim);
            let d = dim as i32;
            blas::dtrmv(b'L', b'T', b'N', d, lf, d, of, 1);
            blas::dtrmv(b'L', b'N', b'N', d, lf, d, of, 1);
        }
        return;
    }
    crate::algebra::scratch::with_scratch(|u: &mut Vec<T>| {
        u.resize(dim, T::zero());
        const ROWS: usize = 16;
        let _guard =
            rayon::current_thread_index().map(|_| sdpx_arithmetic::inner_parallel::Guard::enter());
        let work = dim * dim / 2;
        let width = if tasks::<T>(work, dim) > 1 { ROWS } else { dim };
        // Lᵀ v has independent contiguous dots. For L u, own rows and
        // accumulate columns in ascending order, including the diagonal.
        pieces::<T>(u, width, work, |k, rows| {
            for (j, y) in (k * width..).zip(rows) {
                let col = &l[j * dim..];
                *y = T::dot_slices(&col[j..dim], &v[j..dim]);
            }
        });
        pieces::<T>(&mut out[..dim], width, work, |k, rows| {
            let first = k * width;
            if dim >= DOT_PANEL_MIN {
                for (i, y) in (first..).zip(rows) {
                    *y = T::dot_slices(&l[i * dim..=i * dim + i], &u[..=i]);
                }
                return;
            }
            rows.fill(T::zero());
            for (j, &x) in u[..first + rows.len()].iter().enumerate() {
                let lo = j.saturating_sub(first);
                let col = &l[j * dim + first + lo..];
                for (y, &a) in rows[lo..].iter_mut().zip(col) {
                    *y += a * x;
                }
            }
        });
    });
}

/// Lazy cached inverse `S₀⁻¹` computed on demand only when augmented KKT
/// requests `get_Hs` (eliminated/condensed ORE cones never form `S₀⁻¹`).
pub(super) struct LazyInverse<T>(pub(super) std::sync::OnceLock<Vec<T>>);

impl<T> Default for LazyInverse<T> {
    fn default() -> Self {
        Self(std::sync::OnceLock::new())
    }
}

impl<T: Clone> Clone for LazyInverse<T> {
    fn clone(&self) -> Self {
        let lock = std::sync::OnceLock::new();
        if let Some(v) = self.0.get() {
            let _ = lock.set(v.clone());
        }
        Self(lock)
    }
}

/// Common barrier-oracle interface shared by `OpRelEntropyCone` and
/// `OpRelEntropyLimitCone` for third-order correctors, line search, and
/// barrier evaluation.
pub(super) trait OreOracle<T: FloatT>: Sized + Send {
    fn ensure_second_order(&mut self);
    fn hess_prod(&mut self, d: &[T], out: &mut [T]);
    #[cfg(test)]
    fn gradient(&self, out: &mut [T]);
}

/// Packs the block-diagonal eigen-coordinate scaling `D = diag(Z ⊗_s Z, S₀⁻¹) / μ`
/// into `hs_block`, supporting both compact `[tri(tn), tri(ny)]` and full
/// `tri(tn + ny)` layouts.
pub(super) fn pack_ore_hs<T: FloatT>(
    n: usize,
    ny: usize,
    inv_mu: T,
    zh: &[T],
    s0i: &[T],
    hs_block: &mut [T],
) {
    let tn = triangular_number(n);
    let compact = hs_block.len() == triangular_number(tn) + triangular_number(ny);
    let sqrt2 = T::SQRT_2();
    let z = |i: usize, j: usize| zh[i + j * n];
    let mut idx = 0;
    for l in 0..n {
        for k in 0..=l {
            for j in 0..=l {
                for i in 0..=j {
                    if tri(i, j) > tri(k, l) {
                        break;
                    }
                    hs_block[idx] = inv_mu
                        * match (i == j, k == l) {
                            (false, false) => z(i, k) * z(j, l) + z(i, l) * z(j, k),
                            (true, false) => sqrt2 * z(j, l) * z(j, k),
                            (false, true) => sqrt2 * z(i, l) * z(j, k),
                            (true, true) => z(j, l) * z(j, l),
                        };
                    idx += 1;
                }
            }
        }
    }
    for j in 0..ny {
        if !compact {
            hs_block[idx..idx + tn].fill(T::zero());
            idx += tn;
        }
        for i in 0..=j {
            hs_block[idx] = if s0i.is_empty() {
                T::nan()
            } else {
                inv_mu * s0i[i + j * ny]
            };
            idx += 1;
        }
    }
}

/// ∇³f(s)[h, h] by central differences of the gradient along h/‖h‖ₛ with step ε_mach^¼.
#[cfg(test)]
pub(super) fn ore_third_order<T: FloatT, O: OreOracle<T>>(
    s: &[T],
    h: &[T],
    make: impl Fn(&[T]) -> Option<O>,
) -> Option<Vec<T>> {
    let mut o = make(s)?;
    let mut hh = vec![T::zero(); h.len()];
    o.hess_prod(h, &mut hh);
    let norm2 = hh.dot(h);
    if !(norm2 > T::zero()) || !norm2.is_finite() {
        return None;
    }
    let eps = T::epsilon().sqrt().sqrt().min((0.25).as_T());
    let step = eps / norm2.sqrt();
    let mut g0 = vec![T::zero(); h.len()];
    o.gradient(&mut g0);
    let mut out = vec![T::zero(); h.len()];
    let mut w = vec![T::zero(); h.len()];
    for sign in [T::one(), -T::one()] {
        w.waxpby(T::one(), s, sign * step, h);
        let p = make(&w)?;
        p.gradient(&mut hh);
        out.iter_mut().zip(&hh).for_each(|(o, &g)| *o += g);
    }
    let scale = norm2 / (eps * eps);
    out.iter_mut()
        .zip(&g0)
        .for_each(|(o, &g)| *o = (*o - g - g) * scale);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Points `s ± t a` with `‖t a‖ₛ = ε_mach^¼` (inside the Dikin ellipsoid),
/// returning `(t, oracle(s + ta), oracle(s - ta))`.
#[allow(clippy::type_complexity)]
pub(super) fn ore_mixed_points<T: FloatT, O: OreOracle<T>>(
    s: &[T],
    at_s: Option<&mut O>,
    a: &[T],
    paired: bool,
    make: &(impl Fn(&[T]) -> Option<O> + Sync),
) -> Option<(T, O, O)> {
    let mut fresh = None;
    let o = match at_s {
        Some(o) => o,
        None => fresh.insert(make(s)?),
    };
    let mut ha = vec![T::zero(); a.len()];
    o.hess_prod(a, &mut ha);
    let norm2 = ha.dot(a);
    if !(norm2 > T::zero()) || !norm2.is_finite() {
        return None;
    }
    let eps = T::epsilon().sqrt().sqrt().min((0.1).as_T());
    let t = eps / norm2.sqrt();
    let point = |sign: T| {
        let mut w = vec![T::zero(); a.len()];
        w.waxpby(T::one(), s, sign * t, a);
        let mut p = make(&w)?;
        p.ensure_second_order();
        Some(p)
    };
    let (plus, minus) = join_if(paired, || point(T::one()), || point(-T::one()));
    Some((t, plus?, minus?))
}

/// `∇³f(s)[a, b] = d/dt ∇²f(s + ta)b` by central differences at the points of
/// [`ore_mixed_points`].
pub(super) fn ore_third_mixed_at<T: FloatT, O: OreOracle<T>>(
    (t, mut plus, mut minus): (T, O, O),
    b: &[T],
    paired: bool,
) -> Option<Vec<T>> {
    let prod = |o: &mut O| {
        let mut h = vec![T::zero(); b.len()];
        o.hess_prod(b, &mut h);
        h
    };
    let (hp, hm) = join_if(paired, || prod(&mut plus), || prod(&mut minus));
    let mut out = vec![T::zero(); b.len()];
    for (sign, h) in [(T::one(), &hp), (-T::one(), &hm)] {
        out.iter_mut().zip(h).for_each(|(o, &h)| *o += sign * h);
    }
    let scale = (t + t).recip();
    out.iter_mut().for_each(|o| *o *= scale);
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// Finish the matrix-free combined shift. The caller supplied Hs⁻¹s in
/// `shift`. Use μ Hs Δz = −μ(Δs+s) from the affine equation.
#[allow(clippy::too_many_arguments)]
pub(super) fn ore_free_shift<T: FloatT, O: OreOracle<T>>(
    shift: &mut [T],
    s: &[T],
    z: &[T],
    step_s: &[T],
    mu: T,
    σμ: T,
    corrector: bool,
    at_s: Option<&mut O>,
    make: &(impl Fn(&[T]) -> Option<O> + Sync),
) {
    let c = σμ / mu;
    for ((o, &z), &s) in shift.iter_mut().zip(z).zip(s) {
        *o = z - c * *o - s;
    }
    if !corrector {
        return;
    }
    let w: Vec<T> = step_s.iter().zip(s).map(|(&d, &s)| -mu * (d + s)).collect();
    let paired = sdpx_arithmetic::inner_parallel::paired();
    let points = ore_mixed_points(s, at_s, step_s, paired, make);
    if let Some(v) = points.and_then(|p| ore_third_mixed_at(p, &w, paired)) {
        let σ = (σμ / mu).max(T::zero()).min(T::one());
        let half: T = (0.5).as_T();
        let weight = half * (T::one() - σ.cbrt());
        shift
            .iter_mut()
            .zip(&v)
            .for_each(|(o, &v)| *o -= weight * v);
    }
}

/// Shared `combined_ds_shift` for ORE and ORE-limit cones:
/// `ds = Hs z − (1 + σμ/μ)s − ½(1 − σ^{1/3}) Hs ∇³f(s)[Δs, H⁻¹Δz]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn ore_combined_ds_shift<T: FloatT, O: OreOracle<T>>(
    shift: &mut [T],
    step_z: &[T],
    step_s: &[T],
    σμ: T,
    mu: T,
    s: &[T],
    z: &[T],
    hz: &mut [T],
    at_s: Option<&mut O>,
    hs_prod: &(impl Fn(&mut [T], &[T]) + Sync),
    make_oracle: &(impl Fn(&[T]) -> Option<O> + Sync),
) {
    let paired = sdpx_arithmetic::inner_parallel::paired();
    let len = shift.len();
    let ((_, w), points) = join_if(
        paired,
        || {
            join_if(
                paired,
                || hs_prod(hz, z),
                || {
                    let mut w = vec![T::zero(); len];
                    hs_prod(&mut w, step_z);
                    w.iter_mut().for_each(|v| *v *= mu);
                    w
                },
            )
        },
        || ore_mixed_points(s, at_s, step_s, paired, make_oracle),
    );
    let c = T::one() + σμ / mu;
    for ((o, &h), &si) in shift.iter_mut().zip(hz.iter()).zip(s) {
        *o = h - c * si;
    }
    if let Some(v) = points.and_then(|p| ore_third_mixed_at(p, &w, paired)) {
        let mut u = vec![T::zero(); v.len()];
        hs_prod(&mut u, &v);
        let σ = (σμ / mu).max(T::zero()).min(T::one());
        let half: T = (0.5).as_T();
        let weight = half * (T::one() - σ.cbrt());
        shift
            .iter_mut()
            .zip(&u)
            .for_each(|(o, &ui)| *o -= weight * ui);
    }
}

/// Shared local-metric affine predictor step estimate for factored ORE and
/// ORE-limit cones.
#[allow(clippy::too_many_arguments)]
pub(super) fn ore_affine_estimate<T: FloatT>(
    mu: T,
    nu: T,
    dz: &[T],
    ds: &[T],
    z: &[T],
    s: &[T],
    work: &mut [T],
    min_step: T,
    backtrack: T,
    mut alpha: T,
    hs_prod: impl FnOnce(&mut [T], &[T]),
) -> Option<T> {
    hs_prod(work, z);
    let p = s.dot(z);
    let dp = s.dot(dz);
    let a = mu * z.dot(work);
    let b = mu * dz.dot(work);
    // Hs dz = -s - ds for the affine direction. One application of
    // Hs therefore suffices for the entire quadratic in alpha.
    let c = -mu * (dp + ds.dot(dz));
    if !(p > T::zero() && a > T::zero() && c > T::zero() && b.is_finite()) {
        return None;
    }
    // The squared distance to the central ray is nu - (s'z)^2/q.
    // 3/2 is a predictor target, never a dual feasibility threshold.
    let weight = nu - T::from_f64(1.5).unwrap();
    // A zero user cutoff must not turn an unattainable predictor
    // target into an unbounded search through the MPFR exponent range.
    let floor = min_step.max(T::epsilon());
    while alpha > floor {
        let dot = p + alpha * dp;
        let norm = a + alpha * (b + b + alpha * c);
        if norm > T::zero() && dot > T::zero() && weight * norm < dot * dot {
            return Some(alpha);
        }
        alpha *= backtrack;
    }
    None
}

/// Primal local-metric affine predictor step estimate for matrix-free ORE and
/// ORE-limit cones using a single `O(n³)` Hessian product `Hs⁻¹ Δs = μ ∇²f(s) Δs`.
/// Computes the exact scale-invariant central-ray distance in the `∇²f(s)` metric
/// (exact primal counterpart of [`ore_affine_estimate`]) without any eigensolve or PCG.
#[allow(clippy::too_many_arguments)]
pub(super) fn ore_affine_estimate_free<T: FloatT>(
    mu: T,
    nu: T,
    dz: &[T],
    ds: &[T],
    z: &[T],
    s: &[T],
    work: &mut [T],
    min_step: T,
    backtrack: T,
    mut alpha: T,
    hess_mul: impl FnOnce(&mut [T], &[T]),
) -> Option<T> {
    if !(mu > T::zero()) {
        return None;
    }
    hess_mul(work, ds);
    let inv_mu = mu.recip();
    let bp = s.dot(work) * inv_mu;
    let cp = ds.dot(work) * inv_mu;
    let sz = s.dot(z);
    let s_dz = s.dot(dz);
    let ds_z = ds.dot(z);
    let ds_dz = ds.dot(dz);
    if !(sz > T::zero() && cp > T::zero() && bp.is_finite() && cp.is_finite()) {
        return None;
    }
    let weight = nu - T::from_f64(1.5).unwrap();
    let floor = min_step.max(T::epsilon());
    while alpha > floor {
        let gp = nu + alpha * bp;
        let qp = nu + alpha * (bp + bp + alpha * cp);
        let pair_sz = sz + alpha * (s_dz + ds_z + alpha * ds_dz);
        if gp > T::zero()
            && qp > T::zero()
            && pair_sz > T::zero()
            && sz + alpha * s_dz > T::zero()
            && weight * qp < gp * gp
        {
            return Some(alpha);
        }
        alpha *= backtrack;
    }
    None
}

/// Shared certification test at trial step `α` for ORE and ORE-limit cones.
pub(super) fn ore_certifies<T: FloatT, O>(
    dz: &[T],
    ds: &[T],
    z: &[T],
    s: &[T],
    α: T,
    make_oracle: impl FnOnce(&[T]) -> Option<O>,
    dual_ok: impl FnOnce(&mut O, &[T], &[T]) -> bool,
) -> bool {
    let mut p = vec![T::zero(); s.len()];
    p.waxpby(T::one(), s, α, ds);
    let mut q = vec![T::zero(); z.len()];
    q.waxpby(T::one(), z, α, dz);
    make_oracle(&p).is_some_and(|mut o| dual_ok(&mut o, &p, &q))
}

/// Shared `combined_ds_shift` dispatch for non-matrix-free ORE and ORE-limit cones.
#[allow(clippy::too_many_arguments)]
pub(super) fn ore_combined_shift_dispatch<T: FloatT, O: OreOracle<T>>(
    corrector: bool,
    shift: &mut [T],
    step_z: &[T],
    step_s: &[T],
    σμ: T,
    mu: T,
    s: &[T],
    z: &[T],
    hz: &mut [T],
    at_s: Option<&mut O>,
    hs_prod: &(impl Fn(&mut [T], &[T]) + Sync),
    make_oracle: &(impl Fn(&[T]) -> Option<O> + Sync),
) {
    if !corrector {
        hs_prod(shift, z);
        let c = T::one() + σμ / mu;
        for (o, &si) in shift.iter_mut().zip(s) {
            *o -= c * si;
        }
        return;
    }
    ore_combined_ds_shift(
        shift,
        step_z,
        step_s,
        σμ,
        mu,
        s,
        z,
        hz,
        at_s,
        hs_prod,
        make_oracle,
    );
}

/// Shared primal+dual speculative backtracking line search for ORE and ORE-limit cones.
#[allow(clippy::too_many_arguments)]
pub(super) fn ore_step_length<T: FloatT, O: OreOracle<T>>(
    n: usize,
    trial_bytes: usize,
    exact_pairs: bool,
    dz: &[T],
    ds: &[T],
    z: &[T],
    s: &[T],
    step: T,
    αmin: T,
    αmax: T,
    work: &mut [T],
    cg: &mut u32,
    make_oracle: &(impl Fn(&[T]) -> Option<O> + Sync),
    dual_ok: &(impl Fn(&mut O, &[T], &[T], &mut u32) -> bool + Sync),
) -> (T, T) {
    let mut wz = vec![T::zero(); work.len()];
    let pool_ways = rayon::current_thread_index().map_or(1, |_| rayon::current_num_threads());
    // A trial builds an oracle and may factor a dense Schur block.
    // Probe a short prefix before committing the whole pool to a long
    // backtrack. Several cones can already be searching concurrently.
    let window = if T::IS_MPFR { 4 } else { pool_ways };
    let mut at = None;
    let mut saved: Vec<(T, O)> = Vec::new();
    let αs = if αmax <= αmin {
        T::zero()
    } else {
        work.waxpby(T::one(), s, αmax, ds);
        if let Some(o) = make_oracle(work) {
            at = Some((αmax, o));
            αmax
        } else if pool_ways > 1 {
            let mut α = αmax * step;
            let mut found = T::zero();
            let mut width = window.min(pool_ways);
            while α > αmin {
                let mut batch = Vec::with_capacity(width);
                while batch.len() < width && α > αmin {
                    batch.push(α);
                    α *= step;
                }
                width = (2 * width).min(pool_ways);
                let mut trials: Vec<Option<O>> = batch
                    .par_iter()
                    .map(|&a| {
                        let mut p = vec![T::zero(); s.len()];
                        p.waxpby(T::one(), s, a, ds);
                        make_oracle(&p)
                    })
                    .collect();
                if let Some(i) = trials.iter().position(Option::is_some) {
                    found = batch[i];
                    work.waxpby(T::one(), s, found, ds);
                    at = Some((found, trials[i].take().unwrap()));
                    // Retain valid prebuilt oracles at smaller step lengths in
                    // this batch so the dual backtrack reuses them directly.
                    for k in i + 1..batch.len() {
                        if let Some(o) = trials[k].take() {
                            saved.push((batch[k], o));
                        }
                    }
                    break;
                }
            }
            found
        } else {
            let mut α = αmax * step;
            let mut found = T::zero();
            while α > αmin {
                work.waxpby(T::one(), s, α, ds);
                at = make_oracle(work).map(|o| (α, o));
                if at.is_some() {
                    found = α;
                    break;
                }
                α *= step;
            }
            found
        }
    };
    let trial_bytes = trial_bytes.max(1);
    let ways = pool_ways.min(((512 << 20) / trial_bytes).max(1));
    let split = heavy::<T>(n);
    // Exact pairs (`set_kkt`) start at αs so the certified pair can be taken as is.
    let mut α = if exact_pairs { αs } else { αmax };
    let mut αz = T::zero();
    'search: while α > αmin {
        if α >= αs || ways == 1 {
            let _inner = (split && rayon::current_thread_index().is_some())
                .then(sdpx_arithmetic::inner_parallel::Guard::enter);
            wz.waxpby(T::one(), z, α, dz);
            let a = α.min(αs);
            if at.as_ref().is_none_or(|(b, _)| *b != a) {
                work.waxpby(T::one(), s, a, ds);
                if !(work.dot(&wz) > T::zero()) {
                    α *= step;
                    continue;
                }
                if let Some(pos) = saved.iter().position(|(b, _)| *b == a) {
                    at = Some(saved.swap_remove(pos));
                } else {
                    at = make_oracle(work).map(|o| (a, o));
                }
            }
            if at.as_mut().is_some_and(|(_, o)| dual_ok(o, work, &wz, cg)) {
                αz = α;
                break;
            }
            α *= step;
            continue;
        }
        let mut batch = Vec::with_capacity(ways);
        while batch.len() < ways && α > αmin {
            batch.push(α);
            α *= step;
        }
        let start = *cg;
        // Every trial in the original batch must see the same CG hint.
        // Propagate the first success, or the maximum only if all fail.
        let mut remaining = &batch[..];
        let mut width = window;
        let mut failed = None;
        while !remaining.is_empty() {
            let (part, rest) = remaining.split_at(width.min(remaining.len()));
            remaining = rest;
            width *= 2;
            let prebuilt: Vec<(T, Option<O>)> = part
                .iter()
                .map(|&a| {
                    let o = saved
                        .iter()
                        .position(|(b, _)| *b == a)
                        .map(|pos| saved.swap_remove(pos).1);
                    (a, o)
                })
                .collect();
            let inner_trials = split && part.len() < pool_ways;
            let trials: Vec<(bool, u32)> = prebuilt
                .into_par_iter()
                .map(|(a, cached)| {
                    let _inner = inner_trials.then(sdpx_arithmetic::inner_parallel::Guard::enter);
                    let mut p = vec![T::zero(); s.len()];
                    p.waxpby(T::one(), s, a, ds);
                    let mut q = vec![T::zero(); z.len()];
                    q.waxpby(T::one(), z, a, dz);
                    let mut local_cg = start;
                    // Necessary Dikin condition <p, q> > 0 before constructing an O(n^3) oracle.
                    if !(p.dot(&q) > T::zero()) {
                        return (false, local_cg);
                    }
                    let ok = cached
                        .or_else(|| make_oracle(&p))
                        .is_some_and(|mut o| dual_ok(&mut o, &p, &q, &mut local_cg));
                    (ok, local_cg)
                })
                .collect();
            for (&a, (ok, hint)) in part.iter().zip(trials) {
                if ok {
                    (αz, *cg) = (a, hint);
                    break 'search;
                }
                failed = failed.max(Some(hint));
            }
        }
        *cg = failed.unwrap_or(start);
    }
    (αz, αs)
}

// ---------------------------------------------------------------------------
// Shared divided-difference & central-point helpers for Real, Limit, and
// Hermitian operator relative entropy cones.
// ---------------------------------------------------------------------------

/// Start of column `(p, q)`, `p <= q`, of packed symmetric `g⁽²⁾`
/// (`n(n+1)(n+2)/6` entries in all).
#[inline(always)]
pub(super) fn d2_col(n: usize, p: usize, q: usize) -> usize {
    let tet = |k: usize| k * (k + 1) * (k + 2) / 6;
    tet(n) - tet(n - p) + (q - p) * (2 * n - q - p + 1) / 2
}

/// Read symmetric `g⁽²⁾[a, b, c]` from packed storage (`d2_col`).
#[inline(always)]
pub(super) fn d2_at<T: Copy>(d2: &[T], n: usize, a: usize, b: usize, c: usize) -> T {
    let mut v = [a, b, c];
    if v[0] > v[1] {
        v.swap(0, 1);
    }
    if v[1] > v[2] {
        v.swap(1, 2);
        if v[0] > v[1] {
            v.swap(0, 1);
        }
    }
    d2[d2_col(n, v[0], v[1]) + v[2] - v[1]]
}

/// Scalar central point `(t, x, y)` of the 1D relative entropy cone, `s = −∇f(s)`,
/// refined to full working precision by [`central_point`].
const CENTRAL: [f64; 3] = [0.8278383990656786, 0.8051020015847954, 1.290927709856958];

/// Sum of `r^(2k)/(2k+1)`, `k >= 0`, i.e. `atanh(r)/r`, for `|r| <= 1/8`.
pub(super) fn atanh_ratio<T: FloatT>(r: T) -> T {
    let r2 = r * r;
    let (mut term, mut sum) = (T::one(), T::one());
    let eps = T::epsilon();
    let mut k = 1usize;
    loop {
        term *= r2;
        let t = term / (2 * k + 1).as_T();
        sum += t;
        if t <= eps * sum {
            return sum;
        }
        k += 1;
    }
}

/// First divided difference of `g = −log` at `(a, b)`, with `ln a`, `ln b` given.
/// Scales by `max(a, b)` so extreme-range `f64` inputs (e.g. `1e308`) never overflow `a + b`.
pub(super) fn divided1<T: FloatT>(a: T, b: T, la: T, lb: T) -> T {
    if a == b {
        return -a.recip();
    }
    let m = a.max(b);
    let (am, bm) = (a / m, b / m);
    let s = am + bm;
    let r = (am - bm) / s;
    if r.abs() <= (0.125).as_T() {
        -((T::one() + T::one()) / s) / m * atanh_ratio(r)
    } else {
        -(la - lb) / (a - b)
    }
}

/// Second divided difference of `g = −log` at `(v[0], v[1], v[2])`, given `g⁽¹⁾` values.
pub(super) fn divided2<T: FloatT>(v: [T; 3], d1: impl Fn(usize, usize) -> T) -> T {
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&p, &q| v[p].partial_cmp(&v[q]).unwrap_or(std::cmp::Ordering::Equal));
    let (lo, mid, hi) = (idx[0], idx[1], idx[2]);
    let sixteen: T = (16.0).as_T();
    if (v[hi] - v[lo]) > v[hi] / sixteen + v[lo] / sixteen {
        return (d1(mid, hi) - d1(mid, lo)) / (v[hi] - v[lo]);
    }
    let three: T = (3.0).as_T();
    // Clustered mean avoids overflow at f64::MAX while preserving precision when values are close.
    let m = v[lo] + ((v[mid] - v[lo]) + (v[hi] - v[lo])) / three;
    let u = [(v[0] - m) / m, (v[1] - m) / m, (v[2] - m) / m];
    let umax = u[0].abs().max(u[1].abs()).max(u[2].abs());
    let (mut e1, mut e2, mut e3) = (T::one(), T::one(), T::one());
    let mut sum: T = (0.5).as_T();
    let mut bound = T::one();
    let eps = T::epsilon();
    let mut j = 1usize;
    loop {
        e1 *= u[0];
        e2 = u[1] * e2 + e1;
        e3 = u[2] * e3 + e2;
        let t = e3 / (j + 2).as_T();
        if j % 2 == 1 {
            sum -= t;
        } else {
            sum += t;
        }
        bound *= umax;
        if bound * ((j + 1) as f64 / 2.0).as_T() <= eps * sum.abs() || j > 4096 {
            break;
        }
        j += 1;
    }
    // Divide twice by m rather than multiplying by (1/m)^2 so extreme-range f64 values
    // (e.g. 6e-155 where (1/m)^2 overflows while 0.5/m^2 is finite) remain representable.
    (sum / m) / m
}

fn solve3<T: FloatT>(mut a: [[T; 3]; 3], mut b: [T; 3]) -> [T; 3] {
    for c in 0..3 {
        let piv = (c..3)
            .max_by(|&i, &j| {
                a[i][c]
                    .abs()
                    .partial_cmp(&a[j][c].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..3 {
            let f = a[r][c] / a[c][c];
            for k in c..3 {
                let v = a[c][k];
                a[r][k] -= f * v;
            }
            let v = b[c];
            b[r] -= f * v;
        }
    }
    let mut x = [T::zero(); 3];
    for r in (0..3).rev() {
        let mut v = b[r];
        for k in r + 1..3 {
            v -= a[r][k] * x[k];
        }
        x[r] = v / a[r][r];
    }
    x
}

/// Scalar central point refined by Newton's method at the working precision
/// (shared by Real, Limit, and Hermitian ORE cones).
pub(super) fn central_point<T: FloatT>() -> [T; 3] {
    let mut p: [T; 3] = [CENTRAL[0].as_T(), CENTRAL[1].as_T(), CENTRAL[2].as_T()];
    for _ in 0..12 {
        let [t, x, y] = p;
        let r = (x / y).ln();
        let zeta = t - x * r;
        let one = T::one();
        let f = [
            t - zeta.recip(),
            x - x.recip() + (r + one) / zeta,
            y - y.recip() - x / (y * zeta),
        ];
        // dζ = dt − (r+1)dx + (x/y)dy, dr = dx/x − dy/y
        let dz = [one, -(r + one), x / y];
        let dr = [T::zero(), x.recip(), -y.recip()];
        let z2 = zeta * zeta;
        let mut jac = [[T::zero(); 3]; 3];
        for c in 0..3 {
            let id = |row: usize| if row == c { one } else { T::zero() };
            jac[0][c] = id(0) + dz[c] / z2;
            jac[1][c] = id(1) * (one + (x * x).recip()) + dr[c] / zeta - (r + one) * dz[c] / z2;
            let dx = id(1);
            let dy = id(2);
            jac[2][c] = dy * (one + (y * y).recip())
                - (dx / (y * zeta) - x * dy / (y * y * zeta) - x * dz[c] / (y * z2));
        }
        let step = solve3(jac, f);
        let mut size = T::zero();
        for i in 0..3 {
            p[i] -= step[i];
            size = size.max(step[i].abs());
        }
        if size <= T::epsilon() {
            break;
        }
    }
    p
}

#[cfg(test)]
mod extreme_range_tests {
    use super::{divided1, divided2};

    #[test]
    fn divided_differences_handle_extreme_f64_range() {
        let big = 1e308_f64;
        let d1_big = divided1(big, big, big.ln(), big.ln());
        assert!(d1_big.is_finite() && (d1_big + 1e-308).abs() <= 1e-322);

        let tiny = 6e-155_f64;
        let d2_tiny = divided2([tiny, tiny, tiny], |_, _| -tiny.recip());
        assert!(d2_tiny.is_finite() && (d2_tiny - (0.5 / tiny) / tiny).abs() <= 1e295);

        let max = f64::MAX;
        let d2_max = divided2([max, max, max], |_, _| -max.recip());
        assert!(d2_max.is_finite() && d2_max == 0.0);
    }
}
