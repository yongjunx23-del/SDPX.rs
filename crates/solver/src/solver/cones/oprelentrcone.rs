#![allow(non_snake_case)]
//! Operator relative entropy cone
//!
//! K = cl{(T, X, Y) : X, Y ≻ 0, T ⪰ D(X, Y)},  D(X, Y) = X^½ g(X^-½ Y X^-½) X^½,
//! g = −log, for n×n symmetric T, X, Y stacked in SDPX's scaled triangle
//! form (the PSD cone's svec). D(X, Y) = −X^½ log(X^-½ Y X^-½) X^½ is picos'
//! `oprelentr(X, Y)` and QICS' `OpPerspecEpi(n, "log")`.
//!
//! Barrier f = −logdet(T − D) − logdet X − logdet Y, ν = 3n. Only the primal
//! barrier is known, so the cone uses it as the scaling: Hs = (μ∇²f(s))⁻¹ and
//! the centrality condition z = −μ∇f(s) linearizes to
//! Δs + HsΔz = −(Hs z − σs) for the target σμ (`combined_ds_shift`).
//!
//! Everything is evaluated in the generalized eigenbasis of (X, Y):
//! X = LLᵀ, L⁻¹YL⁻ᵀ = UΛUᵀ, Q = L⁻ᵀU (QᵀXQ = I, QᵀYQ = Λ), P = XQ = LU = Q⁻ᵀ.
//! Primal directions map as M ↦ QᵀMQ, covectors as M ↦ PᵀMP and back as
//! M ↦ QMQᵀ. There Ẑ = QᵀTQ − g(Λ) = Qᵀ(T − D)Q and W = Ẑ⁻¹, the derivative
//! of D is entrywise, DD[H, K]ᵢⱼ = cᵢⱼHᵢⱼ + g⁽¹⁾ᵢⱼKᵢⱼ, and
//! ∇²f = Lᵀ·diag(W⊗W, S₀)·L with L = [I −DD; 0 I] and S₀ the (X, Y) Schur
//! block (`schur_apply`). So (∇²f)⁻¹ needs only S₀⁻¹ (size 2m, m = n(n+1)/2)
//! and the explicit Ẑ⊗Ẑ, which keeps W's conditioning from being squared.
//!
//! Dual iterates are kept in K* by a Dikin test at the trial primal point:
//! z ∈ int K* when ⟨z, s⟩² > (ν − 1)⟨z, (∇²f)⁻¹z⟩. Bounding ∇²f below by
//! dropping S₀'s (positive semidefinite) curvature of D gives an upper bound
//! of the quadratic form in O(n³) (`dual_form`); it is exact on the central
//! path, where z ∝ −∇f(s).

use super::*;
use crate::algebra::*;
use rayon::prelude::*;

/// Tasks for `mul_adds` exact multiply-adds over `items` independent
/// pieces: more than one only on a solver-pool lane with spare workers (the
/// inner-parallel gate) or with ways granted to the calling block
/// (`with_split_hint` on a pool thread). Entries stay one dot each, so
/// results do not depend on the split.
fn tasks<T: FloatT>(mul_adds: usize, items: usize) -> usize {
    use sdpx_arithmetic::inner_parallel as ip;
    let work = mul_adds as u128 * ip::weight(T::precision_bits() as usize);
    let hint = rayon::current_thread_index().map_or(1, |_| crate::algebra::split_hint());
    ip::tasks(work, items).max(ip::tasks_if(hint > 1, work, items).min(hint))
}

/// `f(k)` for `k < count` when [`tasks`] grants a split of `mul_adds`:
/// posted on the scaling queue's board, whose idle workers only help posts,
/// else on the pool. Who runs an item never changes it.
fn items<T: FloatT>(count: usize, mul_adds: usize, f: impl Fn(usize) + Sync) {
    use sdpx_arithmetic::inner_parallel::board;
    let tasks = tasks::<T>(mul_adds, count);
    if tasks <= 1 {
        (0..count).for_each(f);
    } else if board::offered() {
        board::run(count, &f);
    } else {
        // at most `tasks` pieces: an n² pass split by items at n = 256 woke
        // every worker for 50 µs of work (0.6 ms per CG step at 32 threads)
        (0..count)
            .into_par_iter()
            .with_min_len(count.div_ceil(tasks))
            .for_each(&f);
    }
}

/// A buffer whose parallel items write disjoint entries.
struct Out<T>(*mut T);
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

/// Whether an order-`n` cone's step trials split their kernels: its oracle
/// (about n³ multiply-adds) carries a grain of inner-parallel work. L10's
/// cones of n ≤ 14 at 128 bits lost 1–2% to splitting theirs (the scale
/// phase's SVDs slowed too); BFSS's n = 34 and 38 gain.
pub(super) fn heavy<T: FloatT>(n: usize) -> bool {
    use sdpx_arithmetic::inner_parallel as ip;
    n.pow(3) as u128 * ip::weight(T::precision_bits() as usize) >= ip::grain()
}

/// Whether an order-`n` cone never forms S₀ (order n(n+1)): binary64 from
/// n = 64, wider types once its dense storage would exceed 1 GiB. At
/// n = 256, S₀ alone is 35 GB and its factor 10¹⁴ multiply-adds. Such a
/// cone uses only Hessian products Hs⁻¹ = μ∇²f (O(n³)): the condensed KKT
/// eliminates it with its rows scaled by Hs⁻¹ (`hess_mul`), its combined
/// shift is returned so scaled, and its dual test brackets the exact form
/// by conjugate gradients on S₀ (`Oracle::dual_ok`) without a factor. The
/// binary64 bound is measured (journal 2026-11-25): the thermal N = 5 lower
/// bound's first 35 iterations took 2.25× longer with its n = 64 cone dense.
pub(crate) fn matrix_free<T: FloatT>(n: usize) -> bool {
    let m2 = (n * (n + 1)) as u128;
    (T::precision_bits() <= 53 && n >= 64) || m2 * m2 * std::mem::size_of::<T>() as u128 > 1 << 30
}

/// Conjugate-gradient step cap of a matrix-free cone's dual test.
const CG_STEPS: usize = 2000;

/// Scalar central point (t, x, y) of the relative entropy cone, s = −∇f(s);
/// refined to the working precision by `central_point`.
const CENTRAL: [f64; 3] = [0.8278383990656786, 0.8051020015847954, 1.290927709856958];

/// Order up to which the recursive wide kernels take exact dots.
const BASE: usize = 128;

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

/// Narrowest column tile of [`gemm_jobs`]: narrower tiles are
/// matrix-vector products that reread `a` (n = 256: 22 ms per S₀ product
/// with one-column tiles at 8 to 64 threads).
const GEMM_TILE: usize = 32;

/// `c = op(a)·op(b)` (n × n) for each job `(ta, tb, a, b, c)`. Binary64 runs
/// the jobs' column tiles, at least [`GEMM_TILE`] wide and about two per
/// worker, as one set of pool items when [`tasks`] grants a split: BLAS
/// keeps one thread, and the matrix-free cone's products are otherwise
/// serial calls. Tile widths follow the thread count, so points can differ
/// between thread counts (thermal N=5, 35 iterations: equal at 32 and 64
/// threads, not at 8 or 16).
fn gemm_jobs<T: FloatT>(n: usize, jobs: &mut [(bool, bool, &[T], &[T], &mut [T])]) {
    let work = jobs.len() * n * n * n;
    let ways = if T::precision_bits() <= 53 {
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
    let outs: Vec<Out<T>> = jobs.iter_mut().map(|j| Out(j.4.as_mut_ptr())).collect();
    let ins: Vec<(bool, bool, &[T], &[T])> = jobs.iter().map(|j| (j.0, j.1, j.2, j.3)).collect();
    let product = |item: usize| {
        let ((ta, tb, a, b), c0) = (ins[item / tiles], item % tiles * len);
        let cols = len.min(n - c0);
        let (ni, t) = (n as i32, |x: bool| if x { b'T' } else { b'N' });
        // SAFETY: this item alone owns columns [c0, c0 + cols) of its output.
        let out =
            unsafe { std::slice::from_raw_parts_mut(outs[item / tiles].0.add(c0 * n), cols * n) };
        // columns c0.. of op(b): b's columns, or its rows for bᵀ
        let b = &b[if tb { c0 } else { c0 * n }..];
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
    if tiles == 1 {
        (0..jobs.len()).for_each(product);
    } else {
        items::<T>(jobs.len() * tiles, work, product);
    }
}

/// `c = op(a)·op(b)` (order n), as [`gemm_jobs`].
pub(super) fn gemm<T: FloatT>(ta: bool, tb: bool, n: usize, a: &[T], b: &[T], c: &mut [T]) {
    gemm_jobs(n, &mut [(ta, tb, a, b, c)]);
}

/// Lower Cholesky factor in place (upper triangle zeroed); false unless ≻ 0.
/// Wide types go left-looking on rows, each entry one exact dot product
/// rounded once (3× faster than potrf's FMA chains at order 72); binary64
/// keeps LAPACK.
pub(super) fn cholesky<T: FloatT>(n: usize, a: &mut [T]) -> bool {
    if T::precision_bits() <= 53 {
        let mut info = 0;
        T::xpotrf(b'L', n as i32, a, n as i32, &mut info);
        if info != 0 {
            return false;
        }
        for j in 0..n {
            for i in 0..j {
                a[i + j * n] = T::zero();
            }
        }
        return (0..n).all(|i| a[i + i * n].is_finite() && a[i + i * n] > T::zero());
    }
    if n > BASE {
        if !cholesky_rec(n, a, n) {
            return false;
        }
        for j in 1..n {
            a[j * n..j * n + j].fill(T::zero());
        }
        return true;
    }
    cholesky_dots(n, a)
}

/// Wide [`cholesky`] of order `n`, left-looking on rows: each entry one
/// exact dot product rounded once (3× faster than potrf's FMA chains at
/// order 72).
fn cholesky_dots<T: FloatT>(n: usize, a: &mut [T]) -> bool {
    use sdpx_arithmetic::inner_parallel as ip;
    let mut r = vec![T::zero(); n * n];
    let mut col = Vec::with_capacity(n);
    // rows per piece: one grain of dot work
    let grain = ip::grain() / ip::weight(T::precision_bits() as usize);
    for j in 0..n {
        let rj = j * n;
        let d = a[j + j * n] - T::dot_slices(&r[rj..rj + j], &r[rj..rj + j]);
        if !(d.is_finite() && d > T::zero()) {
            return false;
        }
        let d = d.sqrt();
        r[rj + j] = d;
        let rr = &r;
        let entry =
            |i: usize| (a[i + j * n] - T::dot_slices(&rr[i * n..i * n + j], &rr[rj..rj + j])) / d;
        let rows = n - j - 1;
        let tile = (grain / j.max(1) as u128).max(1) as usize;
        col.resize(rows, T::zero());
        pieces::<T>(&mut col, tile, rows * j, |k, p| {
            for (q, v) in p.iter_mut().enumerate() {
                *v = entry(j + 1 + k * tile + q);
            }
        });
        for (i, &v) in (j + 1..n).zip(&col) {
            r[i * n + j] = v;
        }
    }
    for j in 0..n {
        for i in 0..n {
            a[i + j * n] = if i < j { T::zero() } else { r[j + i * n] };
        }
    }
    true
}

/// Lower Cholesky factor of the order-`n` block at `a` (leading dimension
/// `ld`) in place, upper triangle untouched. Halving recursively makes the
/// panel solve and the Schur update large exact products (each entry the
/// exact sum rounded once, then subtracted), so residue operands are encoded
/// once per large product; blocks up to [`BASE`] take [`cholesky_dots`].
fn cholesky_rec<T: FloatT>(n: usize, a: &mut [T], ld: usize) -> bool {
    if n <= BASE {
        let mut b = vec![T::zero(); n * n];
        for j in 0..n {
            b[j + j * n..(j + 1) * n].copy_from_slice(&a[j + j * ld..n + j * ld]);
        }
        if !cholesky_dots(n, &mut b) {
            return false;
        }
        for j in 0..n {
            a[j + j * ld..n + j * ld].copy_from_slice(&b[j + j * n..(j + 1) * n]);
        }
        return true;
    }
    let (n1, n2) = (n / 2, n - n / 2);
    if !cholesky_rec(n1, a, ld) {
        return false;
    }
    let l11: Vec<T> = (0..n1 * n1).map(|e| a[e % n1 + e / n1 * ld]).collect();
    solve_lower_t(n2, n1, &l11, n1, &mut a[n1..], ld);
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

/// X·Lᵀ = B for X (`m × n`, overwriting B with leading dimension `ldb`),
/// L lower of order `n`: recursive halves of L with one exact product
/// update between them; up to [`BASE`] columns, rows of B solve
/// independently by exact dots.
fn solve_lower_t<T: FloatT>(m: usize, n: usize, l: &[T], ldl: usize, b: &mut [T], ldb: usize) {
    if n <= BASE {
        let lr: Vec<T> = (0..n * n).map(|e| l[e / n + e % n * ldl]).collect();
        let mut rows: Vec<T> = (0..m * n).map(|e| b[e / n + e % n * ldb]).collect();
        pieces::<T>(&mut rows, n, m * n * n / 2, |_, x| {
            for j in 0..n {
                let v = x[j] - T::dot_slices(&x[..j], &lr[j * n..j * n + j]);
                x[j] = v / lr[j + j * n];
            }
        });
        for (e, v) in rows.into_iter().enumerate() {
            b[e / n + e % n * ldb] = v;
        }
        return;
    }
    let (n1, n2) = (n / 2, n - n / 2);
    solve_lower_t(m, n1, l, ldl, b, ldb);
    let (b1, b2) = b.split_at_mut(n1 * ldb);
    let mut p = zeros::<T>(m * n2);
    product(
        (b'N', b'T'),
        (m, n2, n1),
        (b1, ldb),
        (&l[n1..], ldl),
        &mut p,
    );
    columns(b2, (m, n2, ldb), |j, c| {
        for (c, &v) in c.iter_mut().zip(&p[j * m..(j + 1) * m]) {
            *c -= v;
        }
    });
    solve_lower_t(m, n2, &l[n1 + n1 * ldl..], ldl, b2, ldb);
}

/// L⁻¹ of a lower triangular L by forward substitution (lower triangle),
/// each entry one exact dot product; binary64 solves against the identity
/// with TRSM.
pub(super) fn lower_inverse<T: FloatT>(n: usize, l: &[T], li: &mut [T]) {
    if T::precision_bits() <= 53 {
        li.fill(T::zero());
        (0..n).for_each(|i| li[i + i * n] = T::one());
        T::xtrsm_lower(n, l, li, false);
        return;
    }
    if n > BASE {
        return lower_inverse_rec(n, l, n, li, n);
    }
    lower_inverse_dots(n, l, li);
}

fn lower_inverse_dots<T: FloatT>(n: usize, l: &[T], li: &mut [T]) {
    let mut rows = vec![T::zero(); n * n];
    for j in 0..n {
        for i in j..n {
            rows[j + i * n] = l[i + j * n];
        }
    }
    // columns are independent
    pieces::<T>(li, n, n * n * n / 6, |col, lc| {
        lc[col] = T::one() / l[col + col * n];
        for i in col + 1..n {
            let v = T::dot_slices(&rows[i * n + col..i * n + i], &lc[col..i]);
            lc[i] = -v / l[i + i * n];
        }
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
        let lb: Vec<T> = (0..n * n).map(|e| l[e % n + e / n * ldl]).collect();
        let mut xb = vec![T::zero(); n * n];
        lower_inverse_dots(n, &lb, &mut xb);
        for j in 0..n {
            x[j + j * ldx..n + j * ldx].copy_from_slice(&xb[j + j * n..(j + 1) * n]);
        }
        return;
    }
    let (n1, n2) = (n / 2, n - n / 2);
    lower_inverse_rec(n1, l, ldl, x, ldx);
    lower_inverse_rec(n2, &l[n1 + n1 * ldl..], ldl, &mut x[n1 + n1 * ldx..], ldx);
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
pub(super) fn spd_inverse<T: FloatT>(n: usize, l: Vec<T>) -> Option<Vec<T>> {
    let mut li = zeros::<T>(n * n);
    lower_inverse(n, &l, &mut li);
    drop(l);
    let finite = |v: &[T]| v.iter().all(|v| v.is_finite());
    let mirror = |out: &mut [T]| {
        for j in 0..n {
            for i in j + 1..n {
                out[j + i * n] = out[i + j * n];
            }
        }
    };
    if T::precision_bits() <= 53 {
        let mut out = zeros::<T>(n * n);
        let ni = n as i32;
        T::xsyrk(
            b'L',
            b'T',
            ni,
            ni,
            T::one(),
            &li,
            ni,
            T::zero(),
            &mut out,
            ni,
        );
        mirror(&mut out);
        return finite(&out).then_some(out);
    }
    // One exact symmetric product (residue operands encoded once), else
    // exact dots: either way each entry is one exact sum rounded once.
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
    drop(packed);
    let mut out = zeros::<T>(n * n);
    pieces::<T>(&mut out, n, n * n * n / 6, |j, oc| {
        for i in j..n {
            oc[i] = T::dot_slices(&li[i + i * n..(i + 1) * n], &li[i + j * n..(j + 1) * n]);
        }
    });
    mirror(&mut out);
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
    let ni = n as i32;
    let (mut m, mut info) = (0, 0);
    let mut isuppz = vec![0i32; 2 * n.max(1)];
    let mut work = vec![T::zero(); 1];
    let mut iwork = vec![0i32; 1];
    let (zero, tol) = (T::zero(), -T::one());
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
        &mut isuppz,
        &mut work,
        -1,
        &mut iwork,
        -1,
        &mut info,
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
        &mut isuppz,
        &mut work,
        lwork as i32,
        &mut iwork,
        liwork as i32,
        &mut info,
    );
    info == 0 && m == ni
}

/// By columns, as [`pieces`]: a conjugate-gradient step at n = 256 converts
/// four of these (65536 entries each).
pub(super) fn smat<T: FloatT>(n: usize, x: &[T], out: &mut [T]) {
    let r = T::FRAC_1_SQRT_2();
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

/// By columns, as [`items`] (see [`smat`]).
pub(super) fn svec<T: FloatT>(n: usize, a: &[T], out: &mut [T]) {
    let r = T::FRAC_1_SQRT_2();
    let base = Out(out[..n * (n + 1) / 2].as_mut_ptr());
    items::<T>(n, n * n, |j| {
        let base = &base;
        for i in 0..j {
            // SAFETY: the entries tri(·, j) of column j belong to item j alone.
            unsafe { *base.0.add(tri(i, j)) = (a[i + j * n] + a[j + i * n]) * r };
        }
        // SAFETY: as above.
        unsafe { *base.0.add(tri(j, j)) = a[j + j * n] };
    });
}

/// `out = Bᵀ·M·B` (`left_t`) or `B·M·Bᵀ`, through `tmp`.
pub(super) fn congruence<T: FloatT>(
    n: usize,
    b: &[T],
    m: &[T],
    left_t: bool,
    tmp: &mut [T],
    out: &mut [T],
) {
    let nn = n * n;
    congruences(n, b, &m[..nn], left_t, &mut tmp[..nn], &mut out[..nn]);
}

/// [`congruence`] of each n×n matrix stacked in `m`, the products of all as
/// one set of [`gemm_jobs`] per side.
fn congruences<T: FloatT>(n: usize, b: &[T], m: &[T], left_t: bool, tmp: &mut [T], out: &mut [T]) {
    let nn = n * n;
    let mut jobs: Vec<_> = m
        .chunks_exact(nn)
        .zip(tmp.chunks_exact_mut(nn))
        .map(|(m, t)| (false, !left_t, m, b, t)) // M B or M Bᵀ
        .collect();
    gemm_jobs(n, &mut jobs);
    let mut jobs: Vec<_> = tmp
        .chunks_exact(nn)
        .zip(out.chunks_exact_mut(nn))
        .map(|(t, o)| (left_t, false, b, t, o)) // Bᵀ M B or B M Bᵀ
        .collect();
    gemm_jobs(n, &mut jobs);
    for o in out.chunks_exact_mut(nn) {
        symmetrize(n, o);
    }
}

/// Entries of X·S (`right`) or S·X on the rows and columns touched by a
/// symmetric unit S. Every contributing entry takes one product. Scratch
/// outside this support may still hold values from the previous column.
fn mul_unit<T: FloatT>(
    n: usize,
    x: &[T],
    s: &[T],
    (p, q): (usize, usize),
    right: bool,
    out: &mut [T],
    support: &[(usize, usize)],
) {
    for &(i, j) in support {
        out[i + j * n] = T::zero();
    }
    for (r, c) in [(p, q), (q, p)]
        .into_iter()
        .take(if p == q { 1 } else { 2 })
    {
        let v = s[r + c * n];
        if v == T::zero() {
            continue;
        }
        for a in 0..n {
            if right {
                out[a + c * n] = x[a + r * n] * v; // (XS)[a, c] = X[a, r]·S[r, c]
            } else {
                out[r + a * n] = v * x[c + a * n]; // (SX)[r, a] = S[r, c]·X[c, a]
            }
        }
    }
}

/// Sum of rᵏ/(2k+1), k ≥ 0, i.e. atanh(r)/r, for |r| ≤ 1/8.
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

/// First divided difference of g = −log at (a, b), with ln a, ln b given.
fn divided1<T: FloatT>(a: T, b: T, la: T, lb: T) -> T {
    let s = a + b;
    let r = (a - b) / s;
    if r.abs() <= (0.125).as_T() {
        // ln(a/b) = 2·atanh(r), a − b = r·s: no cancellation for close a, b.
        -(T::one() + T::one()) / s * atanh_ratio(r)
    } else {
        -(la - lb) / (a - b)
    }
}

/// Start of column (p, q), p ≤ q, of the packed g⁽²⁾: its entries (p, q, r),
/// r = q..n, follow one another, columns q = p..n make slab p, and the slabs
/// follow in p (n(n+1)(n+2)/6 entries in all).
#[inline]
fn d2_col(n: usize, p: usize, q: usize) -> usize {
    let tet = |k: usize| k * (k + 1) * (k + 2) / 6;
    tet(n) - tet(n - p) + (q - p) * (2 * n - q - p + 1) / 2
}

/// Second divided difference of g = −log at (a, b, c), given g⁽¹⁾ values.
fn divided2<T: FloatT>(v: [T; 3], d1: impl Fn(usize, usize) -> T) -> T {
    // Order the nodes; (lo, hi) carries the widest gap.
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&p, &q| v[p].partial_cmp(&v[q]).unwrap_or(std::cmp::Ordering::Equal));
    let (lo, mid, hi) = (idx[0], idx[1], idx[2]);
    if (v[hi] - v[lo]) > (v[hi] + v[lo]) / (16.0).as_T() {
        return (d1(mid, hi) - d1(mid, lo)) / (v[hi] - v[lo]);
    }
    // Taylor series at the mean m: Σⱼ (−1)ʲ hⱼ(u)/(j+2) / m², u = (v − m)/m,
    // hⱼ the complete homogeneous symmetric polynomial (|u| ≤ 1/8 here).
    let m = (v[0] + v[1] + v[2]) / (3.0).as_T();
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
        // |hⱼ| ≤ (j+1)(j+2)/2·umaxʲ
        if bound * ((j + 1) as f64 / 2.0).as_T() <= eps * sum.abs() || j > 4096 {
            break;
        }
        j += 1;
    }
    sum / (m * m)
}

/// The first divided differences g⁽¹⁾ of g = −log at λ (logarithms `ln`,
/// values `g`) and c = (gᵢ+gⱼ)/2 − g⁽¹⁾ᵢⱼ(λᵢ+λⱼ)/2 (n×n).
fn first_kernels<T: FloatT>(lam: &[T], ln: &[T], g: &[T]) -> (Vec<T>, Vec<T>) {
    let n = lam.len();
    let half: T = (0.5).as_T();
    let mut d1 = vec![T::zero(); n * n];
    let mut c = vec![T::zero(); n * n];
    for j in 0..n {
        for i in 0..n {
            let v = if i == j {
                -lam[i].recip()
            } else {
                divided1(lam[i], lam[j], ln[i], ln[j])
            };
            d1[i + j * n] = v;
            c[i + j * n] = half * (g[i] + g[j]) - half * v * (lam[i] + lam[j]);
        }
    }
    (d1, c)
}

/// Value of the logarithmic barrier from the slack and domain Cholesky
/// factors and the negative logarithms of the generalized eigenvalues.
pub(super) fn barrier_value<T: FloatT>(
    n: usize,
    slack: &[T],
    k: usize,
    domain: &[T],
    g: &[T],
) -> T {
    let two = T::one() + T::one();
    let logdet = |order: usize, l: &[T]| {
        (0..order).fold(T::zero(), |v, i| v + two * l[i * (order + 1)].ln())
    };
    let three: T = (3.0).as_T();
    -logdet(n, slack) - three * logdet(k, domain) + g.iter().fold(T::zero(), |v, &x| v + x)
}

/// Barrier oracle at an interior point, in the generalized eigenbasis.
#[derive(Clone)]
pub(crate) struct Oracle<T> {
    n: usize,
    q: Vec<T>,
    p: Vec<T>,
    pub(super) lam: Vec<T>,
    g: Vec<T>,
    /// g⁽¹⁾ (n×n) and c = (gᵢ+gⱼ)/2 − g⁽¹⁾ᵢⱼ(λᵢ+λⱼ)/2, the X-part of DD.
    pub(super) d1: Vec<T>,
    pub(super) c: Vec<T>,
    /// g⁽²⁾ at the sorted triples (packed, `d2_col`), built on demand for
    /// Hessian products, with the point's constant Schur operands
    /// V = g⁽¹⁾∘W and C = ⅜(ΛV + VΛ) − ⅛(GW + WG) (n×n each).
    d2: Vec<T>,
    vaa: Vec<T>,
    zh: Vec<T>,
    lz: Vec<T>,
    w: Vec<T>,
    /// Lower Cholesky factor of S₀ (built on demand; None if S₀ is not ≻ 0).
    s0l: Option<Option<Vec<T>>>,
}

impl<T: FloatT> Oracle<T> {
    /// None unless s is interior.
    pub(crate) fn new(n: usize, s: &[T]) -> Option<Self> {
        Self::factor(n, s, None)
    }

    /// Also evaluate the barrier for feasible-primal line search.
    #[cfg(any(test, feature = "serde"))]
    pub(super) fn with_value(n: usize, s: &[T]) -> Option<(Self, T)> {
        let mut value = T::zero();
        let oracle = Self::factor(n, s, Some(&mut value))?;
        Some((oracle, value))
    }

    fn factor(n: usize, s: &[T], value: Option<&mut T>) -> Option<Self> {
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let (st, rest) = s.split_at(m);
        let (sx, sy) = rest.split_at(m);
        let mut lx = vec![T::zero(); nn];
        smat(n, sx, &mut lx);
        if !cholesky(n, &mut lx) {
            return None;
        }
        let mut li = vec![T::zero(); nn];
        lower_inverse(n, &lx, &mut li);
        let mut y = vec![T::zero(); nn];
        smat(n, sy, &mut y);
        let mut tmp = vec![T::zero(); nn];
        let mut psi = vec![T::zero(); nn];
        congruence(n, &li, &y, false, &mut tmp, &mut psi);
        let mut lam = vec![T::zero(); n];
        let mut u = vec![T::zero(); nn];
        if !sym_eig(n, &mut psi, &mut lam, &mut u) {
            return None;
        }
        if !lam.iter().all(|&l| l.is_finite() && l > T::zero()) {
            return None;
        }
        let mut q = vec![T::zero(); nn];
        gemm(true, false, n, &li, &u, &mut q);
        let mut p = vec![T::zero(); nn];
        gemm(false, false, n, &lx, &u, &mut p);
        let ln: Vec<T> = lam.iter().map(|&l| l.ln()).collect();
        let g: Vec<T> = ln.iter().map(|&l| -l).collect();
        let mut zh = vec![T::zero(); nn];
        let mut tm = vec![T::zero(); nn];
        smat(n, st, &mut tm);
        congruence(n, &q, &tm, true, &mut tmp, &mut zh);
        for i in 0..n {
            zh[i + i * n] -= g[i];
        }
        let mut lz = zh.clone();
        if !cholesky(n, &mut lz) {
            return None;
        }
        let w = spd_inverse(n, lz.clone())?;
        let (d1, c) = first_kernels(&lam, &ln, &g);
        if let Some(value) = value {
            *value = barrier_value(n, &lz, n, &lx, &g);
        }
        Some(Self {
            n,
            q,
            p,
            lam,
            g,
            d1,
            c,
            d2: Vec::new(),
            vaa: Vec::new(),
            s0l: None,
            zh,
            lz,
            w,
        })
    }

    /// The eigenbasis kernels of λ and W alone, for the products of S₀ (the
    /// limit cone's VV block, `oprelentrlimitcone`).
    pub(super) fn eigen_part(lam: Vec<T>, w: Vec<T>) -> Self {
        let ln: Vec<T> = lam.iter().map(|&l| l.ln()).collect();
        let g: Vec<T> = ln.iter().map(|&l| -l).collect();
        let (d1, c) = first_kernels(&lam, &ln, &g);
        Self {
            n: lam.len(),
            q: Vec::new(),
            p: Vec::new(),
            lam,
            g,
            d1,
            c,
            d2: Vec::new(),
            vaa: Vec::new(),
            s0l: None,
            zh: Vec::new(),
            lz: Vec::new(),
            w,
        }
    }

    pub(super) fn ensure_d2(&mut self) {
        let n = self.n;
        if !self.d2.is_empty() {
            return;
        }
        let (d1, lam) = (&self.d1, &self.lam);
        // g⁽²⁾ at each sorted triple a ≤ b ≤ c, by columns (a, b) on the
        // pool, which also spreads the first touch over the workers' NUMA
        // nodes. A dense n³ array, filled serially, held six copies of each
        // value on one node (n = 256: 134 MB per oracle).
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (a..n).map(move |b| (a, b))).collect();
        let len = d2_col(n, n - 1, n - 1) + 1;
        let mut d2: Vec<T> = Vec::with_capacity(len);
        let base = Out(d2.as_mut_ptr());
        items::<T>(pairs.len(), 64 * len, |k| {
            let (base, (a, b)) = (&base, pairs[k]);
            let col = d2_col(n, a, b);
            for c in b..n {
                let ids = [a, b, c];
                let x = divided2(ids.map(|i| lam[i]), |p, q| d1[ids[p] + ids[q] * n]);
                // SAFETY: column (a, b) belongs to this item alone.
                unsafe { base.0.add(col + c - b).write(x) };
            }
        });
        // SAFETY: the columns tile the packed array, written above.
        unsafe { d2.set_len(len) };
        self.d2 = d2;
        let nn = n * n;
        let mut vaa = vec![T::zero(); 2 * nn];
        let (v, cm) = vaa.split_at_mut(nn);
        let (lam, g, w) = (&self.lam, &self.g, &self.w);
        let (q38, q18): (T, T) = ((0.375).as_T(), (0.125).as_T());
        for j in 0..n {
            for i in 0..n {
                let ij = i + j * n;
                v[ij] = self.d1[ij] * w[ij];
                cm[ij] = q38 * (lam[i] + lam[j]) * v[ij] - q18 * (g[i] + g[j]) * w[ij];
            }
        }
        self.vaa = vaa;
    }

    /// Primal gradient ∇f(s) (svec, stacked T, X, Y).
    pub(crate) fn gradient(&self, out: &mut [T]) {
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let mut e = vec![T::zero(); nn];
        let mut tmp = vec![T::zero(); nn];
        let mut b = vec![T::zero(); nn];
        for part in 0..3 {
            for j in 0..n {
                for i in 0..n {
                    let w = self.w[i + j * n];
                    e[i + j * n] = match part {
                        0 => -w,
                        1 => self.c[i + j * n] * w,
                        _ => self.d1[i + j * n] * w,
                    };
                }
                match part {
                    1 => e[j + j * n] -= T::one(),
                    2 => e[j + j * n] -= self.lam[j].recip(),
                    _ => {}
                }
            }
            congruence(n, &self.q, &e, false, &mut tmp, &mut b);
            svec(n, &b, &mut out[part * m..(part + 1) * m]);
        }
    }

    /// Schur block S₀[H, K] in eigen-coordinates, with the T block eliminated.
    pub(super) fn schur_apply(
        &self,
        h: &[T],
        k: &[T],
        out_h: &mut [T],
        out_k: &mut [T],
        ws: &mut Vec<T>,
    ) {
        let n = self.n;
        // E1 and F1 by columns on the pool
        let (nn, ef) = (n * n, self.ef());
        ws.resize(8 * nn, T::zero());
        let (e1, rest) = ws.split_at_mut(nn);
        let f1p = Out(rest[nn..].as_mut_ptr());
        pieces::<T>(e1, n, 2 * nn, |j, col| {
            let f1p = &f1p;
            for (i, e) in col.iter_mut().enumerate() {
                let (ev, fv) = ef(i, j, h[i + j * n], k[i + j * n]);
                *e = ev;
                // SAFETY: column j of F1 belongs to this item alone.
                unsafe { *f1p.0.add(i + j * n) = fv };
            }
        });
        let entry = self.schur_terms(h, k, ws, None, &[]);
        // Each term commutes under i ↔ j (g⁽¹⁾, Γ, H and K are exactly
        // symmetric), so both outputs are: one triangle, mirrored.
        let (ohp, okp) = (Out(out_h.as_mut_ptr()), Out(out_k.as_mut_ptr()));
        items::<T>(n, 15 * n * n, |j| {
            let (ohp, okp) = (&ohp, &okp);
            for i in j..n {
                let (a, b) = entry(i, j);
                // SAFETY: (i, j) and (j, i), i ≥ j, belong to item j alone.
                unsafe {
                    (*ohp.0.add(i + j * n), *ohp.0.add(j + i * n)) = (a, a);
                    (*okp.0.add(i + j * n), *okp.0.add(j + i * n)) = (b, b);
                }
            }
        });
    }

    /// S₀p for svec p (both halves) into `sp`, through the n×n scratch `h`,
    /// `k`: the conjugate gradients' product. Each output entry is the one
    /// `svec` of [`Self::schur_apply`]'s exactly symmetric outputs rounds,
    /// (a + a)/√2 off the diagonal, written once.
    fn s0_mul(&self, p: &[T], sp: &mut [T], (h, k): (&mut [T], &mut [T]), ws: &mut Vec<T>) {
        let n = self.n;
        let (m, nn) = (n * (n + 1) / 2, n * n);
        let r = T::FRAC_1_SQRT_2();
        // H and K (`smat` of both halves), E1 and F1 in one pass by columns
        ws.resize(8 * nn, T::zero());
        let ef = self.ef();
        let (ph, pk) = p.split_at(m);
        let (hp, kp, wp) = (
            Out(h.as_mut_ptr()),
            Out(k.as_mut_ptr()),
            Out(ws.as_mut_ptr()),
        );
        items::<T>(n, 4 * nn, |j| {
            let (hp, kp, wp) = (&hp, &kp, &wp);
            for i in 0..n {
                let t = if i < j { tri(i, j) } else { tri(j, i) };
                let (hv, kv) = if i == j {
                    (ph[t], pk[t])
                } else {
                    (ph[t] * r, pk[t] * r)
                };
                let (e, f) = ef(i, j, hv, kv);
                let ij = i + j * n;
                // SAFETY: column j of H, K, E1 and F1 belongs to item j alone.
                unsafe {
                    (*hp.0.add(ij), *kp.0.add(ij)) = (hv, kv);
                    (*wp.0.add(ij), *wp.0.add(2 * nn + ij)) = (e, f);
                }
            }
        });
        let entry = self.schur_terms(h, k, ws, None, &[]);
        let base = Out(sp.as_mut_ptr());
        items::<T>(n, 15 * nn, |j| {
            let base = &base;
            for i in j..n {
                let (a, b) = entry(i, j);
                let (a, b) = if i == j {
                    (a, b)
                } else {
                    ((a + a) * r, (b + b) * r)
                };
                // SAFETY: entries tri(j, ·) of both halves belong to item j alone.
                unsafe { (*base.0.add(tri(j, i)), *base.0.add(m + tri(j, i))) = (a, b) };
            }
        });
    }

    /// E1 = K − (λᵢ+λⱼ)H/2 and F1 = g⁽¹⁾∘E1 at (i, j), from H and K there.
    fn ef(&self) -> impl Fn(usize, usize, T, T) -> (T, T) + Sync + '_ {
        let (n, lam, d1) = (self.n, &self.lam, &self.d1);
        let half: T = (0.5).as_T();
        move |i, j, h, k| {
            let e = k - half * (lam[i] + lam[j]) * h;
            (e, d1[i + j * n] * e)
        }
    }

    /// The terms of [`Self::schur_apply`]: entry (i, j) of both outputs, for
    /// i ≥ j (Γ keeps its lower triangle), or on a unit's `support`.
    fn schur_terms<'a>(
        &'a self,
        h: &'a [T],
        k: &'a [T],
        ws: &'a mut Vec<T>,
        unit: Option<(usize, usize)>,
        support: &[(usize, usize)],
    ) -> impl Fn(usize, usize) -> (T, T) + Sync + 'a {
        let n = self.n;
        let nn = n * n;
        ws.resize(8 * nn, T::zero());
        let (e1, rest) = ws.split_at_mut(nn);
        let (gam, rest) = rest.split_at_mut(nn);
        let (f1, rest) = rest.split_at_mut(nn);
        let (m1, rest) = rest.split_at_mut(nn);
        let (m2, rest) = rest.split_at_mut(nn);
        let (m3, rest) = rest.split_at_mut(nn);
        let (m4, rest) = rest.split_at_mut(nn);
        let (m5, _) = rest.split_at_mut(nn);
        let (lam, g, d1, w) = (&self.lam, &self.g, &self.d1, &self.w);
        let (v, cm) = self.vaa.split_at(nn);
        let (half, q14): (T, T) = ((0.5).as_T(), (0.25).as_T());
        // Γ_ab = Σ_c g⁽²⁾[a,b,c](W_ac E1_cb + E1_ac W_cb); E1 is zero outside
        // rows and columns p, q for a unit. g⁽²⁾, W and E1 are exactly
        // symmetric: each term reads whichever copy is contiguous.
        let d2 = &self.d2;
        let g2 = |a: usize, b: usize, c: usize| {
            let mut v = [a, b, c];
            v.sort_unstable();
            d2[d2_col(n, v[0], v[1]) + v[2] - v[1]]
        };
        let term = |a: usize, b: usize, c: usize, e1: &[T]| {
            let t = w[c + a * n] * e1[c + b * n] + e1[c + a * n] * w[c + b * n];
            g2(a, b, c) * t
        };
        match unit {
            None => {
                // (the caller formed E1 and F1)
                // Γ is exactly symmetric (each term commutes under a ↔ b): its
                // lower triangle by columns a, each entry Γ_ab (b ≥ a) summed
                // over c in order. Column a reads g⁽²⁾ in contiguous runs:
                // c < a from columns (c, a); for c ≥ a, one pass over column
                // (a, c) adds term c to Γ_ab, b ≥ c, and completes Γ_ac with
                // its terms c' > c (two passes streamed it twice). Column a
                // costs (n² − a²)/2: items pair the heavy columns with the
                // light ones (a, n − 1 − a), or the first pieces took
                // half again the average.
                let (e1, f1) = (&*e1, &*f1);
                let gp = Out(gam.as_mut_ptr());
                let gamma = || {
                    items::<T>(n, 3 * n * nn / 2, |k| {
                        let (gp, a) = (&gp, if k % 2 == 0 { k / 2 } else { n - 1 - k / 2 });
                        // SAFETY: column a belongs to item k alone.
                        let acc =
                            unsafe { std::slice::from_raw_parts_mut(gp.0.add(a + a * n), n - a) };
                        acc.fill(T::zero());
                        for c in 0..n {
                            let (wca, eca) = (w[c + a * n], e1[c + a * n]);
                            if c < a {
                                let col = d2_col(n, c, a);
                                let (g, wc, ec) = (
                                    &d2[col..col + n - a],
                                    &w[a + c * n..(c + 1) * n],
                                    &e1[a + c * n..(c + 1) * n],
                                );
                                for (((acc, &g), &wcb), &ecb) in
                                    acc.iter_mut().zip(g).zip(wc).zip(ec)
                                {
                                    *acc += g * (wca * ecb + eca * wcb);
                                }
                                continue;
                            }
                            let col = d2_col(n, a, c);
                            let (g, wc, ec) = (
                                &d2[col..col + n - c],
                                &w[c + c * n..(c + 1) * n],
                                &e1[c + c * n..(c + 1) * n],
                            );
                            let (wa, ea) = (
                                &w[c + 1 + a * n..(a + 1) * n],
                                &e1[c + 1 + a * n..(a + 1) * n],
                            );
                            let (first, rest) = acc[c - a..].split_first_mut().unwrap();
                            *first += g[0] * (wca * ec[0] + eca * wc[0]);
                            let mut s = *first;
                            for (((((acc, &g), &wcb), &ecb), &wra), &era) in rest
                                .iter_mut()
                                .zip(&g[1..])
                                .zip(&wc[1..])
                                .zip(&ec[1..])
                                .zip(wa)
                                .zip(ea)
                            {
                                *acc += g * (wca * ecb + eca * wcb);
                                s += g * (wra * ecb + era * wcb);
                            }
                            *first = s;
                        }
                    })
                };
                // V H, W H, K V, C H and W F1. The inner-parallel gate and
                // split hint are per thread: a worker that steals this half
                // takes them along, or it ran the five products serially
                // (n = 256, 32 threads: 7.0 ms per conjugate-gradient step,
                // against 3.0 ms after Γ in sequence).
                use sdpx_arithmetic::inner_parallel as ip;
                let grant = (ip::active(), ip::paired(), crate::algebra::split_hint());
                let products = || {
                    let _gate = ip::Guard::enter_levels(grant.0, grant.1);
                    crate::algebra::with_split_hint(grant.2, || {
                        gemm_jobs(
                            n,
                            &mut [
                                (false, false, v, h, &mut *m1),
                                (false, false, w, h, &mut *m2),
                                (false, false, k, v, &mut *m3),
                                (false, false, cm, h, &mut *m4),
                                (false, false, w, f1, &mut *m5),
                            ],
                        )
                    })
                };
                // Γ streams g⁽²⁾ from memory while the products compute
                join_if(grant.1, gamma, products);
            }
            Some((p, q)) => {
                let ef = self.ef();
                for &(i, j) in support {
                    (e1[i + j * n], f1[i + j * n]) = ef(i, j, h[i + j * n], k[i + j * n]);
                }
                let cs = &[p.min(q), p.max(q)][..1 + (p != q) as usize];
                for &(a, b) in support {
                    let mut acc = T::zero();
                    for &c in cs {
                        acc += term(a, b, c, e1);
                    }
                    gam[a + b * n] = acc;
                }
                mul_unit(n, v, h, (p, q), true, m1, support);
                mul_unit(n, w, h, (p, q), true, m2, support);
                mul_unit(n, v, k, (p, q), false, m3, support);
                mul_unit(n, cm, h, (p, q), true, m4, support);
                mul_unit(n, w, f1, (p, q), true, m5, support);
            }
        }
        let (gam, m1, m2, m3, m4, m5): (&[T], &[T], &[T], &[T], &[T], &[T]) =
            (gam, m1, m2, m3, m4, m5);
        move |i: usize, j: usize| {
            let (ij, ji) = (i + j * n, j + i * n);
            let (li, lj, gi, gj) = (lam[i], lam[j], g[i], g[j]);
            // the full product keeps Γ's lower triangle only
            let gij = if unit.is_none() && i < j {
                gam[ji]
            } else {
                gam[ij]
            };
            let dj = d1[ij] * half * (m2[ij] + m2[ji]); // g⁽¹⁾∘J, J = (WH + HW)/2
            let dhq =
                -half * (m3[ij] + m3[ji]) + (m4[ij] + m4[ji]) + q14 * (lj * m1[ij] + li * m1[ji])
                    - half * (li + lj) * gij
                    + half * (m5[ij] + m5[ji])
                    - half * (li + lj) * dj
                    + q14 * (gj * m2[ij] + gi * m2[ji]);
            let dkq = -half * (m1[ij] + m1[ji]) + gij + dj;
            (h[ij] + dhq, k[ij] / (li * lj) + dkq)
        }
    }

    /// Hessian product ∇²f(s)[d] (svec in, svec out).
    pub(crate) fn hess_prod(&mut self, d: &[T], out: &mut [T]) {
        self.ensure_d2();
        self.hess_prod_ready(d, out);
    }

    /// [`Self::hess_prod`] once g⁽²⁾ is built.
    pub(crate) fn hess_prod_ready(&self, d: &[T], out: &mut [T]) {
        debug_assert!(!self.d2.is_empty());
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        // the three parts' congruences as one set of products per side
        let mut mats = vec![T::zero(); 3 * nn];
        let mut tmp = vec![T::zero(); 3 * nn];
        let mut x = vec![T::zero(); 3 * nn];
        // If only T varies, DD[H,K] and S₀[H,K] vanish exactly. The
        // pullback through DDᵀ below still contributes to both X and Y.
        let t_only = d[m..].iter().all(|&v| v == T::zero());
        let len = if t_only { nn } else { 3 * nn };
        for (d, x) in d.chunks_exact(m).zip(x[..len].chunks_exact_mut(nn)) {
            smat(n, d, x);
        }
        congruences(
            n,
            &self.q,
            &x[..len],
            true,
            &mut tmp[..len],
            &mut mats[..len],
        );
        let (s, hk) = mats.split_at_mut(nn);
        // outputs (R, S₀h − DDᵀR) stacked in x
        let (r, ohk) = x.split_at_mut(nn);
        let (oh, ok) = ohk.split_at_mut(nn);
        if !t_only {
            let (h, k) = hk.split_at(nn);
            self.schur_apply(h, k, oh, ok, &mut Vec::new());
            for ij in 0..nn {
                s[ij] -= self.c[ij] * h[ij] + self.d1[ij] * k[ij];
            }
        }
        // R = W(S − DD[H,K])W
        congruence(n, &self.w, s, false, &mut tmp, r);
        for ij in 0..nn {
            oh[ij] -= self.c[ij] * r[ij];
            ok[ij] -= self.d1[ij] * r[ij];
        }
        congruences(n, &self.q, &x, false, &mut tmp, &mut mats);
        for (part, mat) in mats.chunks_exact(nn).enumerate() {
            svec(n, mat, &mut out[part * m..(part + 1) * m]);
        }
    }

    /// S₀⁻¹ (column-major, size 2m) in eigen svec coordinates.
    pub(crate) fn schur_inverse(&mut self) -> Option<Vec<T>> {
        let m2 = self.n * (self.n + 1);
        let l = self.schur_factor()?;
        let timer = crate::receipt::start();
        let s0i = spd_inverse(m2, l);
        crate::receipt::finish("ore.schur_inverse", timer);
        s0i
    }

    /// Lower Cholesky factor of S₀ (column-major, size 2m).
    fn schur_factor(&mut self) -> Option<Vec<T>> {
        let mut s0 = self.schur_matrix();
        let timer = crate::receipt::start();
        let ok = cholesky(2 * triangular_number(self.n), &mut s0);
        crate::receipt::finish("ore.schur_cholesky", timer);
        ok.then_some(s0)
    }

    /// S₀ (column-major, size 2m) from its unit columns.
    pub(super) fn schur_matrix(&mut self) -> Vec<T> {
        self.ensure_d2();
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let m2 = 2 * m;
        let mut s0 = zeros::<T>(m2 * m2);
        let pairs: Vec<_> = (0..n).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
        let this = &*self;
        pieces::<T>(&mut s0, n * m2, 16 * m2 * nn, |piece, cols| {
            let mut h = vec![T::zero(); nn];
            let mut k = vec![T::zero(); nn];
            let mut ws = Vec::new();
            let mut support = Vec::with_capacity(4 * n);
            for (offset, column) in cols.chunks_exact_mut(m2).enumerate() {
                let col = piece * n + offset;
                this.schur_unit_column(
                    pairs[col % m],
                    col < m,
                    &mut h,
                    &mut k,
                    &mut ws,
                    &mut support,
                    column,
                );
            }
        });
        symmetrize(m2, &mut s0);
        s0
    }

    /// Write a symmetric coordinate's image into an initially zero Schur column.
    /// Only rows and columns p and q can contribute to either symmetric matrix.
    #[allow(clippy::too_many_arguments)]
    fn schur_unit_column(
        &self,
        (p, q): (usize, usize),
        first: bool,
        h: &mut [T],
        k: &mut [T],
        ws: &mut Vec<T>,
        support: &mut Vec<(usize, usize)>,
        column: &mut [T],
    ) {
        let n = self.n;
        let m = n * (n + 1) / 2;
        support.clear();
        for j in 0..n {
            if j == p || j == q {
                support.extend((0..n).map(|i| (i, j)));
            } else {
                support.push((p, j));
                if p != q {
                    support.push((q, j));
                }
            }
        }
        let inv_root_two = T::FRAC_1_SQRT_2();
        let unit = if p == q { T::one() } else { inv_root_two };
        let basis = if first { &mut *h } else { &mut *k };
        basis[p + q * n] = unit;
        basis[q + p * n] = unit;
        {
            let entry = self.schur_terms(h, k, ws, Some((p, q)), support);
            for &(i, j) in support.iter().filter(|&&(i, j)| i <= j) {
                let (mut a, mut b) = entry(i, j);
                if i != j {
                    let (at, bt) = entry(j, i);
                    a = (a + at) * inv_root_two;
                    b = (b + bt) * inv_root_two;
                }
                let pos = tri(i, j);
                column[pos] = a;
                column[m + pos] = b;
            }
        }
        let basis = if first { h } else { k };
        basis[p + q * n] = T::zero();
        basis[q + p * n] = T::zero();
    }

    /// ⟨z, (∇²f)⁻¹z⟩ = t + vᵀS₀⁻¹v with t = tr(ẐR̂ẐR̂) = ‖LzᵀR̂Lz‖²,
    /// R̂ = PᵀZ_TP and v = svec(Û + c∘R̂, V̂ + g⁽¹⁾∘R̂). Returns (t, v) and
    /// the diagonal of B = diag(1, λᵢλⱼ) ⪰ S₀⁻¹ (exact on the central path).
    fn dual_parts(&self, z: &[T]) -> (T, Vec<T>, Vec<T>) {
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let mut x = vec![T::zero(); nn];
        let mut tmp = vec![T::zero(); nn];
        let mut hat = vec![T::zero(); 3 * nn];
        for part in 0..3 {
            smat(n, &z[part * m..(part + 1) * m], &mut x);
            congruence(
                n,
                &self.p,
                &x,
                true,
                &mut tmp,
                &mut hat[part * nn..(part + 1) * nn],
            );
        }
        let (r, rest) = hat.split_at_mut(nn);
        let (u, v) = rest.split_at_mut(nn);
        congruence(n, &self.lz, r, true, &mut tmp, &mut x);
        let t = x.iter().fold(T::zero(), |a, &t| a + t * t);
        for ij in 0..nn {
            u[ij] += self.c[ij] * r[ij];
            v[ij] += self.d1[ij] * r[ij];
        }
        let mut w = vec![T::zero(); 2 * m];
        svec(n, u, &mut w[..m]);
        svec(n, v, &mut w[m..]);
        let mut b = vec![T::one(); 2 * m];
        for j in 0..n {
            for i in 0..=j {
                b[m + tri(i, j)] = self.lam[i] * self.lam[j];
            }
        }
        (t, w, b)
    }

    /// ⟨z, (∇²f)⁻¹z⟩ (`exact`, through S₀'s factor) or its upper bound with
    /// B in place of S₀⁻¹ (`dual_parts`).
    pub(crate) fn dual_form(&mut self, z: &[T], exact: bool) -> Option<T> {
        let (t, w, b) = self.dual_parts(z);
        if exact {
            Some(t + self.schur_norm(w)?)
        } else {
            Some(w.iter().zip(&b).fold(t, |a, (&w, &b)| a + b * w * w))
        }
    }

    /// wᵀS₀⁻¹w = ‖L₀⁻¹w‖² by forward substitution (S₀'s factor built once
    /// per oracle).
    fn schur_norm(&mut self, mut w: Vec<T>) -> Option<T> {
        if self.s0l.is_none() {
            self.s0l = Some(self.schur_factor());
        }
        let l = self.s0l.as_ref().unwrap().as_ref()?;
        let m2 = w.len();
        let mut q = T::zero();
        for j in 0..m2 {
            let wj = w[j] / l[j + j * m2];
            q += wj * wj;
            for i in j + 1..m2 {
                w[i] -= l[i + j * m2] * wj;
            }
        }
        Some(q)
    }

    /// `ok(⟨z, (∇²f)⁻¹z⟩)` for a monotone `ok` (true below a limit), decided
    /// as the exact form would be. For any x and r = v − S₀x,
    /// vᵀS₀⁻¹v = 2vᵀx − xᵀS₀x + rᵀS₀⁻¹r with 0 ≤ rᵀS₀⁻¹r ≤ rᵀBr. Conjugate
    /// gradients on S₀ narrow these bounds, two O(n³) S₀ products per step
    /// (one recomputes the residual for the bounds). The first step takes B,
    /// which decides points near the central path (one_L12 at 128 bits, first
    /// iterations: 20 of 27 tests). Otherwise CG starts over, preconditioned
    /// by the current iterate's S₀⁻¹ (`s0i` at eigenbasis `p0`, from
    /// `update_scaling`), which fits the trial points of its step: N = QᵀP₀
    /// carries covectors to P₀'s coordinates (NᵀMN) and the product back
    /// (NMNᵀ). Synthetic n=20 at 128 bits: every test decided within 4 steps,
    /// B alone left 177 of 230 open.
    /// S₀'s O(n⁶) factor decides only what about as many steps as it costs
    /// leave open. That budget is halved `cg` times: the caller counts tests
    /// CG left open since it last decided one (`cg` += 1, or 0 on a decision).
    pub(crate) fn dual_ok(
        &mut self,
        z: &[T],
        ok: impl Fn(T) -> bool,
        cg: &mut u32,
        (p0, s0i): (&[T], &[T]),
    ) -> bool {
        let (t, w, b) = self.dual_parts(z);
        let upper = w.iter().zip(&b).fold(t, |a, (&w, &b)| a + b * w * w);
        if ok(upper) {
            return true;
        }
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let m2 = w.len();
        // the factor's (2m)³/6 multiply-adds and 2m unit columns of ≈ 24n²
        // each against ≈ 26n³ + (2m)² per CG step (S₀ products, the
        // preconditioner's congruences and S₀⁻¹ product), above order `BASE`
        // with the factor's residue products ≈ 4.6× cheaper per multiply-add
        // (one_matrix_L12f at 128 bits, n = 42: factor 1.4 s; measured
        // factor/step 3.7, 7.4, 17 at n = 4, 8, 20); binary64 factors with
        // LAPACK, far cheaper per multiply-add than CG's products
        // (one_matrix_L12: 18.6 s without CG, 24.1 s with)
        let budget = if T::precision_bits() <= 53 {
            0
        } else {
            let per = if m2 > BASE { 28 } else { 6 };
            ((m2.pow(3) / per + 24 * m2 * n * n) / (26 * n.pow(3) + m2 * m2))
                .max(1)
                .checked_shr(*cg)
                .unwrap_or(0)
        };
        if !ok(t) {
            return false;
        }
        // On diagonal directions H = diag(h), K = Λ diag(k), the scalar
        // perspective contributes Wᵢᵢ(hᵢ − kᵢ)² to hᵢ² + kᵢ². Inverting
        // each 2-by-2 restriction in its sum and difference coordinates
        // gives a lower bound on the full inverse quadratic form.
        let half: T = (0.5).as_T();
        let mut lower = t;
        for (i, &lambda) in self.lam.iter().enumerate() {
            let j = tri(i, i);
            let sum = lambda.mul_add(w[m + j], w[j]);
            let difference = half * (-lambda).mul_add(w[m + j], w[j]);
            lower += (half * sum) * sum + (difference / (half + self.w[i * (n + 1)])) * difference;
        }
        // Leave a rounding margin for both squares per coordinate.
        let guard: T = (2 * n + 8).as_T();
        let guarded = lower - lower * (guard * T::epsilon());
        if guarded < lower && !ok(guarded) {
            return false;
        }
        if s0i.is_empty() {
            return self.dual_ok_free(t, &w, &b, ok);
        }
        if budget == 0 || self.s0l.is_some() {
            return self.schur_norm(w).is_some_and(|q| ok(t + q));
        }
        self.ensure_d2();
        let split = heavy::<T>(n);
        let mut nm = vec![T::zero(); nn];
        gemm(true, false, n, &self.q, p0, &mut nm);
        let (mut a, mut tmp, mut c) = (
            vec![T::zero(); nn],
            vec![T::zero(); nn],
            vec![T::zero(); nn],
        );
        let mut v = vec![T::zero(); m2];
        let mut pre = |r: &[T], out: &mut [T]| {
            for part in 0..2 {
                smat(n, &r[part * m..(part + 1) * m], &mut a);
                congruence(n, &nm, &a, true, &mut tmp, &mut c);
                svec(n, &c, &mut v[part * m..(part + 1) * m]);
            }
            // S₀⁻¹ is symmetric: its row i is column i
            if split {
                // rows in pieces (BFSS n = 38 at 256 bits: 2.2M exact
                // multiply-adds)
                let v = &*v;
                pieces::<T>(out, n, m2 * m2, |k, o| {
                    for (i, o) in (k * n..).zip(o) {
                        *o = T::dot_slices(&s0i[i * m2..(i + 1) * m2], v);
                    }
                });
            } else {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = T::dot_slices(&s0i[i * m2..(i + 1) * m2], &v);
                }
            }
            for part in 0..2 {
                smat(n, &out[part * m..(part + 1) * m], &mut a);
                congruence(n, &nm, &a, false, &mut tmp, &mut c);
                svec(n, &c, &mut out[part * m..(part + 1) * m]);
            }
        };
        let mut x = vec![T::zero(); m2];
        let mut r = w.clone();
        let mut br: Vec<T> = r.iter().zip(&b).map(|(&r, &b)| r * b).collect();
        let mut p = br.clone();
        let mut rho = r.dot(&br);
        let mut sp = vec![T::zero(); m2];
        let (mut h, mut k) = (vec![T::zero(); nn], vec![T::zero(); nn]);
        let mut ws = Vec::new();
        for step in 0..budget {
            self.s0_mul(&p, &mut sp, (&mut h, &mut k), &mut ws);
            let psp = p.dot(&sp);
            if !(psp > T::zero()) {
                break;
            }
            let alpha = rho / psp;
            x.axpby(alpha, &p, T::one());
            // Bounds need r = w − S₀x, not CG's recursively rounded residual.
            self.s0_mul(&x, &mut sp, (&mut h, &mut k), &mut ws);
            r.waxpby(T::one(), &w, -T::one(), &sp);
            let wx = w.dot(&x);
            let low = t + wx + wx - x.dot(&sp);
            let upper = r.iter().zip(&b).fold(low, |a, (&r, &b)| a + b * r * r);
            if ok(upper) {
                *cg = 0;
                return true;
            }
            if !ok(low) {
                *cg = 0;
                return false;
            }
            if step == 0 {
                // B's step left it open: CG starts over on the transported S₀⁻¹
                x.fill(T::zero());
                r.copy_from(&w);
            }
            pre(&r, &mut br);
            let rho1 = r.dot(&br);
            let beta = if step == 0 { T::zero() } else { rho1 / rho };
            rho = rho1;
            for i in 0..m2 {
                p[i] = br[i] + beta * p[i];
            }
        }
        *cg += 1;
        self.schur_norm(w).is_some_and(|q| ok(t + q))
    }
}

impl<T: FloatT> Oracle<T> {
    /// `ok(t + wᵀS₀⁻¹w)` for a matrix-free cone, which never factors S₀:
    /// conjugate gradients on S₀x = w preconditioned by B, with Gauss
    /// (lower) and Gauss–Radau (upper) quadrature bounds of wᵀS₀⁻¹w
    /// (Meurant & Tichý, CGQ). S₀ ⪰ B⁻¹ puts BS₀'s spectrum at or above 1,
    /// the prescribed node; the bounds take one S₀ product per step and
    /// start from the B bound. A test still open after `CG_STEPS` fails: a
    /// shorter step is certified instead.
    fn dual_ok_free(&mut self, t: T, w: &[T], b: &[T], ok: impl Fn(T) -> bool) -> bool {
        // Binary64 `mul_add` is a libm call on x86-64 without the FMA target
        // feature: the steps' two serial chains take the instruction where
        // the CPU has it (the same rounding).
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: the feature was detected above.
            return unsafe { self.cg_fma(t, w, b, ok) };
        }
        self.cg(t, w, b, ok)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn cg_fma(&mut self, t: T, w: &[T], b: &[T], ok: impl Fn(T) -> bool) -> bool {
        self.cg(t, w, b, ok)
    }

    /// [`Self::dual_ok_free`]'s conjugate gradients.
    #[inline(always)]
    fn cg(&mut self, t: T, w: &[T], b: &[T], ok: impl Fn(T) -> bool) -> bool {
        self.ensure_d2();
        let (n, m2) = (self.n, w.len());
        let nn = n * n;
        let mut r = w.to_vec();
        let mut z: Vec<T> = r.iter().zip(b).map(|(&r, &b)| r * b).collect();
        let mut p = z.clone();
        let mut sp = vec![T::zero(); m2];
        let (mut h, mut k) = (vec![T::zero(); nn], vec![T::zero(); nn]);
        let mut ws = Vec::new();
        let mut rho = chain(&r, &z);
        let (mut low, mut radau) = (t, T::one());
        for _ in 0..CG_STEPS {
            self.s0_mul(&p, &mut sp, (&mut h, &mut k), &mut ws);
            let psp = chain(&p, &sp);
            if !(psp > T::zero()) {
                break;
            }
            let gamma = rho / psp;
            low += gamma * rho;
            // r ← r − γ·S₀p, z = B r and rho1 = r·z in one pass (the
            // operations and order of `axpby`, then `dot`)
            let mut rho1 = T::zero();
            for (((r, z), &s), &b) in r.iter_mut().zip(z.iter_mut()).zip(&sp).zip(b) {
                *r = -gamma * s + *r;
                *z = *r * b;
                rho1 = r.mul_add(*z, rho1);
            }
            let delta = rho1 / rho;
            let d = (radau - gamma).max(T::zero());
            radau = d / (d + delta);
            if ok(low + radau * rho1) {
                return true;
            }
            if !ok(low) {
                return false;
            }
            for (p, &z) in p.iter_mut().zip(&z) {
                *p = z + delta * *p;
            }
            rho = rho1;
        }
        false
    }
}

/// `x·y` rounded as `dot` (one `mul_add` chain), inlined into its caller's
/// target features.
#[inline(always)]
fn chain<T: FloatT>(x: &[T], y: &[T]) -> T {
    let mut acc = T::zero();
    for (&x, &y) in x.iter().zip(y) {
        acc = x.mul_add(y, acc);
    }
    acc
}

/// Largest α ≤ αmax, backtracking by `step`, with `ok(α)`; 0 below αmin.
pub(super) fn search<T: FloatT>(αmax: T, αmin: T, step: T, mut ok: impl FnMut(T) -> bool) -> T {
    let mut α = αmax;
    while α > αmin && !ok(α) {
        α *= step;
    }
    if α > αmin {
        α
    } else {
        T::zero()
    }
}

/// Scalar central point refined by Newton's method at the working precision.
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

fn solve3<T: FloatT>(mut a: [[T; 3]; 3], mut b: [T; 3]) -> [T; 3] {
    for c in 0..3 {
        let piv = (c..3)
            .max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap())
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

/// The cone's change of KKT row coordinates. With 𝒫[M] = PMPᵀ,
/// (μ∇²f)⁻¹ = N·D·Nᵀ, N = 𝒫·[I DD; 0 I], D = diag(Ẑ⊗Ẑ, S₀⁻¹)/μ. Forming
/// N·D·Nᵀ explicitly adds D's T-block (O(μ²) on the boundary) to O(1)
/// terms, so it is lost once μ² falls below the rounding unit. The augmented
/// KKT instead takes the cone's rows as N⁻¹A with −D on its diagonal and
/// maps the solution back by N⁻ᵀ.
#[derive(Clone, Default)]
pub(crate) struct OpRelEntropyRows<T> {
    n: usize,
    q: Vec<T>,
    /// DD in svec form: the X (c) and Y (g⁽¹⁾) coefficients
    dc: Vec<T>,
    dk: Vec<T>,
}

impl<T: FloatT> OpRelEntropyRows<T> {
    fn parts(&self, b: &[T], v: &mut [T], left_t: bool) {
        congruence_parts(self.n, b, v, left_t);
    }

    /// v ← N⁻¹v
    pub(crate) fn to_eigen(&self, v: &mut [T]) {
        self.parts(&self.q, v, true);
        self.minus_dd(v);
    }

    /// [`Self::to_eigen`] of a v that is zero outside the sorted rows `nz`.
    /// Each part's congruence runs over the indices its entries touch
    /// (Hubbard all3's order-51 columns: 67 of 3·51). The skipped terms are
    /// exact zeros, which wide types' exact dots drop, so the values are
    /// `to_eigen`'s; binary64 keeps BLAS's dense order.
    pub(crate) fn to_eigen_sparse(&self, v: &mut [T], nz: &[usize]) {
        if T::precision_bits() <= 53 {
            return self.to_eigen(v);
        }
        let m = self.dc.len();
        for (p, part) in v.chunks_exact_mut(m).enumerate() {
            let lo = nz.partition_point(|&k| k < p * m);
            let hi = nz.partition_point(|&k| k < (p + 1) * m);
            if lo < hi {
                congruence_sparse(self.n, &self.q, &nz[lo..hi], p * m, part);
            }
        }
        self.minus_dd(v);
    }

    /// The T rows' −DD·(X, Y) term of N⁻¹.
    fn minus_dd(&self, v: &mut [T]) {
        let m = self.dc.len();
        let (t, xy) = v.split_at_mut(m);
        let (x, y) = xy.split_at(m);
        for i in 0..m {
            t[i] -= self.dc[i] * x[i] + self.dk[i] * y[i];
        }
    }

    /// v ← N⁻ᵀv
    pub(crate) fn from_eigen(&self, v: &mut [T]) {
        let m = self.dc.len();
        let (t, xy) = v.split_at_mut(m);
        let (x, y) = xy.split_at_mut(m);
        for i in 0..m {
            x[i] -= self.dc[i] * t[i];
            y[i] -= self.dk[i] * t[i];
        }
        self.parts(&self.q, v, false);
    }
}

/// Each of the three svec parts of v ← BᵀMB (`left_t`) or BMBᵀ.
fn congruence_parts<T: FloatT>(n: usize, b: &[T], v: &mut [T], left_t: bool) {
    let m = n * (n + 1) / 2;
    let nn = n * n;
    let mut x = vec![T::zero(); 3 * nn];
    let mut tmp = vec![T::zero(); 3 * nn];
    let mut out = vec![T::zero(); 3 * nn];
    for (part, x) in v.chunks_exact(m).zip(x.chunks_exact_mut(nn)) {
        smat(n, part, x);
    }
    congruences(n, b, &x, left_t, &mut tmp, &mut out);
    for (part, out) in v.chunks_exact_mut(m).zip(out.chunks_exact(nn)) {
        svec(n, out, part);
    }
}

/// One part's `v ← BᵀMB` (as [`congruence_parts`]) for an M whose nonzeros
/// lie at the sorted svec indices `nz` (offset by `base`). M·B vanishes
/// outside the rows R those entries touch, so both products sum over R.
fn congruence_sparse<T: FloatT>(n: usize, b: &[T], nz: &[usize], base: usize, v: &mut [T]) {
    let ij: Vec<_> = nz
        .iter()
        .map(|&k| upper_triangular_index_to_coord(k - base))
        .collect();
    let mut idx: Vec<usize> = ij.iter().flat_map(|&(i, j)| [i, j]).collect();
    idx.sort_unstable();
    idx.dedup();
    let r = idx.len();
    let mut at = vec![0; n];
    idx.iter().enumerate().for_each(|(a, &i)| at[i] = a);
    let s = T::FRAC_1_SQRT_2();
    let mut x = vec![T::zero(); r * r];
    for (&k, &(i, j)) in nz.iter().zip(&ij) {
        let (a, c) = (at[i], at[j]);
        if i == j {
            x[a + a * r] = v[k - base];
        } else {
            let w = v[k - base] * s;
            x[a + c * r] = w;
            x[c + a * r] = w;
        }
    }
    let br: Vec<T> = (0..n)
        .flat_map(|j| idx.iter().map(move |&p| b[p + j * n]))
        .collect();
    let mut tmp = vec![T::zero(); r * n];
    product((b'N', b'N'), (r, n, r), (&x, r), (&br, r), &mut tmp); // (M·B)[R, :]
    let mut out = vec![T::zero(); n * n];
    product((b'T', b'N'), (n, n, r), (&br, r), (&tmp, r), &mut out); // Bᵀ·M·B
    symmetrize(n, &mut out);
    svec(n, &out, v);
}

#[derive(Clone)]
pub struct OpRelEntropyConeData<T> {
    μ: T,
    s: Vec<T>,
    z: Vec<T>,
    /// Hs = N·D·Nᵀ (`OpRelEntropyRows`): N's parts, Ẑ and S₀⁻¹
    rows: OpRelEntropyRows<T>,
    p: Vec<T>,
    zh: Vec<T>,
    s0i: Vec<T>,
    work: Vec<T>,
    /// Dual tests CG left open since it last decided one or the scaling
    /// moved (`Oracle::dual_ok`).
    cg: u32,
    /// The scaling's oracle at s (g⁽²⁾ built), for the corrector's ∇²f(s).
    at_s: Option<Oracle<T>>,
    /// Whether a matrix-free combined shift takes the third-order corrector
    /// (`CompositeCone::ore_corrector`).
    corrector: bool,
    /// The combined search's step fraction (`CompositeCone::kkt_step_length`)
    /// and the step whose exact pair it certified (0 if none).
    kkt: Option<T>,
    certified: T,
}

#[derive(Clone)]
pub struct OpRelEntropyCone<T> {
    pub n: usize,
    data: Box<OpRelEntropyConeData<T>>,
}

impl<T: FloatT> OpRelEntropyCone<T> {
    pub fn new(n: usize) -> Self {
        let d = 3 * triangular_number(n);
        Self {
            n,
            data: Box::new(OpRelEntropyConeData {
                μ: T::one(),
                s: vec![T::zero(); d],
                z: vec![T::zero(); d],
                rows: OpRelEntropyRows::default(),
                p: Vec::new(),
                zh: Vec::new(),
                s0i: Vec::new(),
                work: vec![T::zero(); d],
                cg: 0,
                at_s: None,
                corrector: true,
                kkt: None,
                certified: T::zero(),
            }),
        }
    }

    fn dim(&self) -> usize {
        3 * triangular_number(self.n)
    }

    fn nu(&self) -> T {
        (3 * self.n).as_T()
    }

    /// ∇³f(s)[h, h] by central differences of the gradient along h/‖h‖ₛ
    /// with step ε_mach^¼ (relative error ≈ ε_mach^½): the third-order
    /// adjustment of the combined step needs it only as a corrector.
    #[cfg(test)]
    fn third_order(&self, h: &[T]) -> Option<Vec<T>> {
        let s = &self.data.s;
        let mut o = Oracle::new(self.n, s)?;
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
            let p = Oracle::new(self.n, &w)?;
            p.gradient(&mut hh);
            out.iter_mut().zip(&hh).for_each(|(o, &g)| *o += g);
        }
        // (g₊ − 2g₀ + g₋)/ε² · ‖h‖ₛ²
        let scale = norm2 / (eps * eps);
        out.iter_mut()
            .zip(&g0)
            .for_each(|(o, &g)| *o = (*o - g - g) * scale);
        out.iter().all(|v| v.is_finite()).then_some(out)
    }

    #[cfg(test)]
    fn third_mixed(&self, a: &[T], b: &[T]) -> Option<Vec<T>> {
        self.third_mixed_at(self.mixed_points(None, a, false)?, b, false)
    }

    /// The points s ± ta of [`Self::third_mixed_at`] with ‖ta‖ₛ = ε_mach^¼
    /// (inside the Dikin ellipsoid, so both are interior), as (t, oracles);
    /// `at_s` is the oracle at s if already built.
    /// Ẑ = T − D(X, Y) carries absolute rounding ≈ ε_mach, so the
    /// quotient's rounding error grows as λ_min(Ẑ) shrinks: at ε_mach^⅓ it
    /// exceeded the corrector itself near the end of two_L4 at 128 bits
    /// (λ_min(Ẑ) ≤ 4e-23), while the truncation term ε_mach^½ stays small.
    #[allow(clippy::type_complexity)]
    fn mixed_points(
        &self,
        at_s: Option<&mut Oracle<T>>,
        a: &[T],
        paired: bool,
    ) -> Option<(T, Oracle<T>, Oracle<T>)> {
        let s = &self.data.s;
        let mut fresh = None;
        let o = match at_s {
            Some(o) => o,
            None => fresh.insert(Oracle::new(self.n, s)?),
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
            let mut p = Oracle::new(self.n, &w)?;
            p.ensure_d2();
            Some(p)
        };
        let (plus, minus) = join_if(paired, || point(T::one()), || point(-T::one()));
        Some((t, plus?, minus?))
    }

    /// ∇³f(s)[a, b] = d/dt ∇²f(s + ta)b by central differences at the
    /// points of [`Self::mixed_points`].
    fn third_mixed_at(
        &self,
        (t, mut plus, mut minus): (T, Oracle<T>, Oracle<T>),
        b: &[T],
        paired: bool,
    ) -> Option<Vec<T>> {
        let prod = |o: &mut Oracle<T>| {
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

    /// y = Hs x = N·D·Nᵀx.
    fn hs_prod(&self, y: &mut [T], x: &[T]) {
        let n = self.n;
        let m = triangular_number(n);
        let data = &self.data;
        let rows = &data.rows;
        let mut v = x[..3 * m].to_vec();
        congruence_parts(n, &data.p, &mut v, true);
        for i in 0..m {
            let t = v[i];
            v[m + i] += rows.dc[i] * t;
            v[2 * m + i] += rows.dk[i] * t;
        }
        let nn = n * n;
        let (mut a, mut tmp, mut b) = (
            vec![T::zero(); nn],
            vec![T::zero(); nn],
            vec![T::zero(); nn],
        );
        smat(n, &v[..m], &mut a);
        congruence(n, &data.zh, &a, false, &mut tmp, &mut b);
        let inv = data.μ.recip();
        svec(n, &b, &mut y[..m]);
        let m2 = 2 * m;
        // S₀⁻¹v in row pieces: each entry sums its columns in order, so
        // the split does not change it.
        let (vs, s0i) = (&v[m..3 * m], &data.s0i);
        debug_assert!(!s0i.is_empty(), "a matrix-free cone has no Hs product");
        pieces::<T>(&mut y[m..3 * m], n, m2 * m2, |piece, rows| {
            let i0 = piece * n;
            rows.fill(T::zero());
            for (j, &vj) in vs.iter().enumerate() {
                let col = &s0i[j * m2 + i0..][..rows.len()];
                for (y, &c) in rows.iter_mut().zip(col) {
                    *y += c * vj;
                }
            }
        });
        y[..3 * m].iter_mut().for_each(|t| *t *= inv);
        for i in 0..m {
            y[i] += rows.dc[i] * y[m + i] + rows.dk[i] * y[2 * m + i];
        }
        congruence_parts(n, &data.p, &mut y[..3 * m], false);
    }

    pub(crate) fn rows(&self) -> &OpRelEntropyRows<T> {
        &self.data.rows
    }

    /// `combined_ds_shift` of a matrix-free cone, so that the caller's
    /// ds = s + shift is the combined ds scaled by Hs⁻¹ = μ∇²f(s) (the rows
    /// the condensed KKT takes, `OreElim`):
    /// Hs⁻¹ds = z − (σμ/μ)Hs⁻¹s − ½(1 − σ^⅓)∇³f(s)[Δs, μHsΔz].
    /// The affine solve satisfies Δs + HsΔz = −s on these rows, so
    /// μHsΔz = −μ(Δs + s) needs no inverse.
    fn combined_ds_shift_free(&mut self, shift: &mut [T], step_s: &[T], σμ: T) {
        let mu = self.data.μ;
        let s = &self.data.s;
        self.hess_mul(shift, s);
        let c = σμ / mu;
        for ((o, &z), &s) in shift.iter_mut().zip(&self.data.z).zip(s) {
            *o = z - c * *o - s;
        }
        if !self.data.corrector {
            return;
        }
        let w: Vec<T> = step_s.iter().zip(s).map(|(&d, &s)| -mu * (d + s)).collect();
        let paired = sdpx_arithmetic::inner_parallel::paired();
        let mut at_s = self.data.at_s.take();
        let points = self.mixed_points(at_s.as_mut(), step_s, paired);
        self.data.at_s = at_s;
        if let Some(v) = points.and_then(|p| self.third_mixed_at(p, &w, paired)) {
            let σ = (σμ / mu).max(T::zero()).min(T::one());
            let half: T = (0.5).as_T();
            let weight = half * (T::one() - σ.cbrt());
            shift
                .iter_mut()
                .zip(&v)
                .for_each(|(o, &v)| *o -= weight * v);
        }
    }

    /// Whether this cone never forms S₀ (`matrix_free`).
    pub(crate) fn matrix_free(&self) -> bool {
        matrix_free::<T>(self.n)
    }

    /// y = Hs⁻¹x = μ∇²f(s)x, from the scaling's oracle (g⁽²⁾ built).
    pub(crate) fn hess_mul(&self, y: &mut [T], x: &[T]) {
        let oracle = self.data.at_s.as_ref().expect("scaling oracle");
        oracle.hess_prod_ready(x, y);
        let mu = self.data.μ;
        y.iter_mut().for_each(|v| *v *= mu);
    }

    /// z passes the Dikin test at the primal point s of `oracle`:
    /// r = (ν−1)⟨z, ∇²f(s)⁻¹z⟩/⟨s,z⟩² < 1 certifies z ∈ int K* (r₀ =
    /// (ν−1)/ν on the central path). The O(n³) bound first, then the exact
    /// form (QICS's proximity test), bracketed by conjugate gradients before
    /// S₀'s factor: the bound can be far above it off the central path
    /// (two_matrix_L6: r 0.913 by the bound, 0.8333 exact).
    fn dual_ok(&self, oracle: &mut Oracle<T>, s: &[T], z: &[T], cg: &mut u32) -> bool {
        let sz = s.dot(z);
        if !(sz > T::zero()) || !z.iter().all(|v| v.is_finite()) {
            return false;
        }
        let nub = self.nu() - T::one();
        oracle.dual_ok(z, |q| nub * q < sz * sz, cg, (&self.data.p, &self.data.s0i))
    }

    pub(crate) fn set_corrector(&mut self, on: bool) {
        self.data.corrector = on;
    }

    /// A matrix-free cone's combined search tests exact pairs below
    /// `fraction` of its cap, so the step it certifies can be taken as is:
    /// the core's fraction of a certified step need not certify, since the
    /// iterates sit at r ≈ 1 (thermal N=5: 0.8 certified, 0.792 down to 0.1
    /// rejected), while the cap keeps the other cones' margin.
    pub(crate) fn set_kkt(&mut self, fraction: Option<T>) {
        self.data.kkt = fraction;
    }

    /// The step of the last combined search's certified exact pair, cleared.
    pub(crate) fn take_certified(&mut self) -> T {
        std::mem::replace(&mut self.data.certified, T::zero())
    }

    /// Whether the pair at step α is certified (r < 1): the step the core
    /// takes, f·min over the cones, is not the trial each cone tested.
    pub(crate) fn certifies(&self, dz: &[T], ds: &[T], z: &[T], s: &[T], α: T) -> bool {
        let mut p = vec![T::zero(); s.len()];
        p.waxpby(T::one(), s, α, ds);
        let mut q = vec![T::zero(); z.len()];
        q.waxpby(T::one(), z, α, dz);
        let mut cg = self.data.cg;
        Oracle::new(self.n, &p).is_some_and(|mut o| self.dual_ok(&mut o, &p, &q, &mut cg))
    }
}

impl<T> Cone<T> for OpRelEntropyCone<T>
where
    T: FloatT,
{
    fn degree(&self) -> usize {
        3 * self.n
    }

    fn numel(&self) -> usize {
        self.dim()
    }

    fn is_symmetric(&self) -> bool {
        false
    }

    fn is_sparse_expandable(&self) -> bool {
        false
    }

    fn allows_primal_dual_scaling(&self) -> bool {
        false
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        // one scalar for the whole cone: (T, X, Y) ↦ c(T, X, Y) keeps K
        δ.copy_from(e).recip().scale(e.mean());
        true
    }

    fn margins(&mut self, _z: &mut [T], _pd: PrimalOrDualCone) -> (T, T) {
        // nonsymmetric problems always use unit_initialization
        unreachable!();
    }

    fn scaled_unit_shift(&self, _z: &mut [T], _α: T, _pd: PrimalOrDualCone) {
        unreachable!();
    }

    fn unit_initialization(&self, z: &mut [T], s: &mut [T]) {
        let n = self.n;
        let m = triangular_number(n);
        let [t, x, y] = central_point::<T>();
        s.set(T::zero());
        for i in 0..n {
            let k = tri(i, i);
            s[k] = t;
            s[m + k] = x;
            s[2 * m + k] = y;
        }
        z.copy_from(s);
    }

    fn set_identity_scaling(&mut self) {
        unreachable!();
    }

    fn update_scaling(
        &mut self,
        s: &[T],
        z: &[T],
        μ: T,
        _scaling_strategy: ScalingStrategy,
    ) -> bool {
        // Nothing reads the previous S₀⁻¹ or oracle while they are rebuilt
        // (a failed update ends the solve), and they would otherwise coexist
        // with the new inverse's buffers.
        self.data.s0i = Vec::new();
        self.data.at_s = None;
        let Some(mut oracle) = Oracle::new(self.n, s) else {
            return false;
        };
        let s0i = if self.matrix_free() {
            oracle.ensure_d2();
            Vec::new()
        } else {
            let Some(s0i) = oracle.schur_inverse() else {
                return false;
            };
            s0i
        };
        let n = self.n;
        let m = triangular_number(n);
        let data = &mut self.data;
        let rows = &mut data.rows;
        rows.n = n;
        rows.dc.resize(m, T::zero());
        rows.dk.resize(m, T::zero());
        for j in 0..n {
            for i in 0..=j {
                rows.dc[tri(i, j)] = oracle.c[i + j * n];
                rows.dk[tri(i, j)] = oracle.d1[i + j * n];
            }
        }
        rows.q = oracle.q.clone();
        data.p = oracle.p.clone();
        data.zh = oracle.zh.clone();
        data.at_s = Some(oracle);
        data.s0i = s0i;
        // the next searches have a fresh preconditioner: forgive one open test
        data.cg = data.cg.saturating_sub(1);
        data.μ = μ;
        data.s.copy_from(s);
        data.z.copy_from(z);
        true
    }

    fn Hs_is_diagonal(&self) -> bool {
        false
    }

    fn get_Hs(&self, Hsblock: &mut [T]) {
        debug_assert!(
            !self.matrix_free(),
            "a matrix-free operator relative entropy cone needs the condensed KKT"
        );
        // D in the KKT's eigen row coordinates (`OpRelEntropyRows`)
        let n = self.n;
        let m = triangular_number(n);
        let (zh, s0i) = (&self.data.zh, &self.data.s0i);
        let inv = self.data.μ.recip();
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
                        Hsblock[idx] = inv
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
        let m2 = 2 * m;
        for j in 0..m2 {
            Hsblock[idx..idx + m].fill(T::zero());
            idx += m;
            for i in 0..=j {
                Hsblock[idx] = inv * s0i[i + j * m2];
                idx += 1;
            }
        }
    }

    fn mul_Hs(&mut self, y: &mut [T], x: &[T], _work: &mut [T]) {
        self.hs_prod(y, x);
    }

    fn affine_ds(&self, ds: &mut [T], s: &[T]) {
        ds.copy_from(s);
    }

    fn combined_ds_shift(&mut self, shift: &mut [T], step_z: &mut [T], step_s: &mut [T], σμ: T) {
        // ds = Hs z − (σμ/μ)s; the caller adds affine_ds = s.
        // Mehrotra term of z + σμ∇f(s) = 0 (Dahl–Andersen, primal side):
        // ds −= ½ Hs ∇³f(s)[Δs, H⁻¹Δz], H⁻¹ = μHs; for the orthant
        // this is (ΔsΔz)/z, the symmetric-cone corrector. Hs z, H⁻¹Δz and
        // the difference points are independent; a spare worker takes the
        // second of each pair.
        let paired = sdpx_arithmetic::inner_parallel::paired();
        if self.matrix_free() {
            return self.combined_ds_shift_free(shift, step_s, σμ);
        }
        let mut hz = std::mem::take(&mut self.data.work);
        let mut at_s = self.data.at_s.take();
        let (this, len, step_z) = (&*self, shift.len(), &*step_z);
        let mu = this.data.μ;
        let ((_, w), points) = join_if(
            paired,
            || {
                join_if(
                    paired,
                    || this.hs_prod(&mut hz, &this.data.z),
                    || {
                        let mut w = vec![T::zero(); len];
                        this.hs_prod(&mut w, step_z);
                        w.iter_mut().for_each(|v| *v *= mu);
                        w
                    },
                )
            },
            || this.mixed_points(at_s.as_mut(), step_s, paired),
        );
        let c = T::one() + σμ / mu;
        for ((o, &h), &s) in shift.iter_mut().zip(&hz).zip(&self.data.s) {
            *o = h - c * s;
        }
        self.data.work = hz;
        self.data.at_s = at_s;
        if let Some(v) = points.and_then(|p| self.third_mixed_at(p, &w, paired)) {
            let mut u = vec![T::zero(); v.len()];
            self.hs_prod(&mut u, &v);
            // weighted by α_aff (σ = (1 − α_aff)³): the full term
            // overshoots after short affine steps
            let σ = (σμ / mu).max(T::zero()).min(T::one());
            let half: T = (0.5).as_T();
            let w = half * (T::one() - σ.cbrt());
            shift.iter_mut().zip(&u).for_each(|(o, &u)| *o -= w * u);
        }
    }

    fn Δs_from_Δz_offset(&mut self, out: &mut [T], ds: &[T], _work: &mut [T], _z: &[T]) {
        out.copy_from(ds);
    }

    fn step_length(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        let step = settings.linesearch_backtrack_step;
        let αmin = settings.min_terminate_step_length;
        let n = self.n;
        let kkt = self.data.kkt;
        let αmax = kkt.map_or(αmax, |f| f * αmax);
        let mut work = std::mem::take(&mut self.data.work);
        let mut wz = vec![T::zero(); work.len()];
        // primal: s + α ds interior; the oracle at αs serves the dual test
        let mut at = None;
        let αs = search(αmax, αmin, step, |α| {
            work.waxpby(T::one(), s, α, ds);
            at = Oracle::new(n, &work).map(|o| (α, o));
            at.is_some()
        });
        // dual: z + α dz certified at the trial primal point s + min(α, αs) ds
        // (`work` holds the point of `at`). A certificate at the current s
        // admits pairs far off the central path after the joint step:
        // two_matrix_L4 at 256 bits reached r = 1.22 at the new s, where no
        // dual step certifies (AlmostSolved at 1e-42). Neighbouring trials
        // are alike, and so are later searches: each test CG leaves open
        // halves the next one's budget (one_matrix_L12f: from iteration 40
        // every search's first trial ran the whole budget, then factored).
        // Trials below αs each have their own primal point and oracle; idle
        // pool workers take the next ones of the chain at once and the first
        // that passes wins, as in order (one_matrix_L12f: about seven such
        // trials per late affine search, each a factor of S₀).
        let mut cg = self.data.cg;
        // outside a pool (one solver thread) rayon would use its global pool
        let ways = rayon::current_thread_index().map_or(1, |_| rayon::current_num_threads());
        // Each inconclusive trial can form an S₀ factor. Bound speculative
        // factor storage, with headroom for its construction and scratch;
        // a single larger trial still runs, sharing its work with idle lanes.
        let m2 = n * (n + 1);
        // a matrix-free trial holds an oracle instead (g⁽²⁾ packed, n³/6);
        // charging it 2n³ keeps n = 256 at two lanes, faster than one or
        // four at 32 threads (journal 2026-11-25)
        let trial_bytes = if self.matrix_free() {
            2 * n.pow(3) * std::mem::size_of::<T>()
        } else {
            2 * m2 * m2 * std::mem::size_of::<T>()
        };
        let ways = ways.min(((512 << 20) / trial_bytes).max(1));
        let split = heavy::<T>(n);
        let this = &*self;
        // exact pairs (`set_kkt`) start at αs
        let mut α = if kkt.is_some() { αs } else { αmax };
        let mut αz = T::zero();
        while α > αmin {
            if α >= αs || ways == 1 {
                let _inner = (split && rayon::current_thread_index().is_some())
                    .then(sdpx_arithmetic::inner_parallel::Guard::enter);
                wz.waxpby(T::one(), z, α, dz);
                let a = α.min(αs);
                if at.as_ref().is_none_or(|(b, _)| *b != a) {
                    work.waxpby(T::one(), s, a, ds);
                    at = Oracle::new(n, &work).map(|o| (a, o));
                }
                if at
                    .as_mut()
                    .is_some_and(|(_, o)| this.dual_ok(o, &work, &wz, &mut cg))
                {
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
            let start = cg;
            let trials: Vec<(bool, u32)> = batch
                .par_iter()
                .map(|&a| {
                    // workers done with short trials help the long ones
                    let _inner = split.then(sdpx_arithmetic::inner_parallel::Guard::enter);
                    let mut p = vec![T::zero(); s.len()];
                    p.waxpby(T::one(), s, a, ds);
                    let mut q = vec![T::zero(); z.len()];
                    q.waxpby(T::one(), z, a, dz);
                    let mut cg = start;
                    let ok = Oracle::new(n, &p)
                        .is_some_and(|mut o| this.dual_ok(&mut o, &p, &q, &mut cg));
                    (ok, cg)
                })
                .collect();
            if let Some(i) = trials.iter().position(|t| t.0) {
                (αz, cg) = (batch[i], trials[i].1);
                break;
            }
            cg = trials.iter().map(|t| t.1).max().unwrap_or(cg);
        }
        self.data.work = work;
        self.data.cg = cg;
        if kkt.is_some() {
            self.data.certified = αz;
        }
        (αz, αs)
    }

    fn compute_barrier(&mut self, z: &[T], s: &[T], dz: &[T], ds: &[T], α: T) -> T {
        // f(s) + f*(z) ≈ −ν(1 + ln μ̃) + ½(B(z)/μ̃² − ν), μ̃ = ⟨s, z⟩/ν: the
        // conjugate's second-order expansion about −μ̃∇f(s), with the O(n³)
        // upper bound B of the inverse-Hessian norm (`dual_form`). Used only
        // beside exponential or power cones (`barrier_backtrack`); the dual
        // step is certified in `step_length`.
        let mut ws = std::mem::take(&mut self.data.work);
        ws.waxpby(T::one(), s, α, ds);
        let mut wz = vec![T::zero(); ws.len()];
        wz.waxpby(T::one(), z, α, dz);
        let out = match Oracle::new(self.n, &ws) {
            None => T::infinity(),
            Some(mut o) => {
                let nu = self.nu();
                let mu = ws.dot(&wz) / nu;
                if !(mu > T::zero()) {
                    T::infinity()
                } else {
                    let half: T = (0.5).as_T();
                    -nu * (T::one() + mu.ln())
                        + half * (o.dual_form(&wz, false).unwrap() / (mu * mu) - nu)
                }
            }
        };
        self.data.work = ws;
        out
    }
}

#[cfg(test)]
#[path = "tests/oprelentrcone.rs"]
mod tests;
