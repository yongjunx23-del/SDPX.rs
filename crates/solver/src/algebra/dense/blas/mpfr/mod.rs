//! Precision-preserving dense kernels for the inline MPFR scalar.
//!
//! Column-major/triangle conventions follow the Clarabel BLAS provider and
//! BFLA's generic Cholesky/triangular kernels. SVD uses Householder reduction
//! and bidiagonal QR (never an eigendecomposition of a Gram matrix). Symmetric
//! eigendecomposition uses Householder tridiagonalization and implicit QL
//! iteration with Wilkinson shifts (EISPACK tql2 structure). All arithmetic,
//! scaling, and stopping criteria remain at the scalar's declared precision.
#![allow(clippy::too_many_arguments)]
use super::*;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;
use sdpx_arithmetic::{MpFloat, Scalar};
type F<const N: usize> = MpFloat<N>;

// Tasks worth offering to the ambient Rayon pool for `mul_adds` exact
// multiply-adds over `items` independent pieces: only solver-pool lanes set
// the inner-parallel gate, so par iterators here join the solver pool, and
// every task carries at least one grain of work (small blocks stay serial).
fn inner_tasks<const N: usize>(mul_adds: usize, items: usize) -> usize {
    let weight = sdpx_arithmetic::inner_parallel::weight(<F<N> as Scalar>::precision_bits());
    sdpx_arithmetic::inner_parallel::tasks(mul_adds as u128 * weight, items)
}

fn upper(c: u8) -> u8 {
    c.to_ascii_uppercase()
}
fn tri(c: u8) -> bool {
    matches!(upper(c), b'U' | b'L')
}
fn trans(c: u8) -> bool {
    matches!(upper(c), b'N' | b'T' | b'C')
}
fn sym<const N: usize>(a: &[F<N>], ld: usize, i: usize, j: usize, u: u8) -> F<N> {
    *sym_ref(a, ld, i, j, u)
}
fn sym_ref<const N: usize>(a: &[F<N>], ld: usize, i: usize, j: usize, u: u8) -> &F<N> {
    if (upper(u) == b'U' && i <= j) || (upper(u) == b'L' && i >= j) {
        &a[i + j * ld]
    } else {
        &a[j + i * ld]
    }
}
fn vi(i: usize, n: usize, inc: i32) -> usize {
    if inc > 0 {
        i * inc as usize
    } else {
        (n - 1 - i) * (-inc as i64) as usize
    }
}
fn valid(a: usize, rows: i32, cols: i32, ld: i32) -> bool {
    rows >= 0
        && cols >= 0
        && ld >= rows.max(1)
        && (rows == 0 || cols == 0 || a >= (cols as usize - 1) * ld as usize + rows as usize)
}
fn axpby<const N: usize>(alpha: F<N>, x: F<N>, beta: F<N>, y: F<N>) -> F<N> {
    let p = if alpha == F::zero() {
        F::zero()
    } else if alpha == F::one() {
        x
    } else if alpha == -F::one() {
        -x
    } else {
        alpha * x
    };
    if beta == F::zero() {
        p
    } else if beta == F::one() {
        p + y
    } else if beta == -F::one() {
        p - y
    } else {
        p + beta * y
    }
}
// Each tile contains complete output columns. Padding and the unused SYRK
// triangle remain untouched; each output owns its original scalar p-loop.
fn output_columns<const N: usize>(
    c: &mut [F<N>],
    rows: usize,
    columns: usize,
    ld: usize,
    inner: usize,
    parallel: Option<(&rayon::ThreadPool, usize)>,
    column: impl Fn(usize, &mut [F<N>]) + Sync,
) {
    let used = (columns - 1) * ld + rows;
    let tasks = inner_tasks::<N>(rows * columns * inner.max(1), columns);
    if let Some((pool, tile)) =
        parallel.filter(|(pool, tile)| pool.current_num_threads() > 1 && *tile > 0)
    {
        let tile = tile.min(columns);
        pool.install(|| {
            c[..used]
                .par_chunks_mut(tile * ld)
                .enumerate()
                .for_each(|(t, values)| {
                    for (j, values) in values.chunks_mut(ld).enumerate() {
                        column(t * tile + j, &mut values[..rows]);
                    }
                })
        });
    } else if tasks > 1 {
        // Called on a solver-pool lane without an explicit pool: offer
        // complete-column tiles to the ambient pool.
        let tile = columns.div_ceil(tasks);
        c[..used]
            .par_chunks_mut(tile * ld)
            .enumerate()
            .for_each(|(t, values)| {
                for (j, values) in values.chunks_mut(ld).enumerate() {
                    column(t * tile + j, &mut values[..rows]);
                }
            });
    } else {
        for j in 0..columns {
            column(j, &mut c[j * ld..j * ld + rows]);
        }
    }
}
// Prefix sums count touched entries, so the common inner dimension cancels
// from SYRK's balancing ratio. u128 covers all validated BLAS dimensions.
fn syrk_prefix(n: usize, end: usize, upper: bool) -> u128 {
    let end = end as u128;
    if upper {
        end * (end + 1) / 2
    } else {
        end * (2 * n as u128 - end + 1) / 2
    }
}
fn syrk_cut(n: usize, begin: usize, end: usize, lanes: usize, upper: bool) -> usize {
    let left_lanes = lanes / 2;
    let base = syrk_prefix(n, begin, upper);
    let target = (syrk_prefix(n, end, upper) - base) * left_lanes as u128;
    // Reserve at least one complete column for every remaining leaf.
    let first = begin + left_lanes;
    let mut lo = first;
    let mut hi = end - (lanes - left_lanes);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if (syrk_prefix(n, mid, upper) - base) * (lanes as u128) < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let error = |cut| ((syrk_prefix(n, cut, upper) - base) * lanes as u128).abs_diff(target);
    if lo > first && error(lo - 1) <= error(lo) {
        lo - 1
    } else {
        lo
    }
}
fn split_syrk_columns<const N: usize>(
    c: &mut [F<N>],
    n: usize,
    ld: usize,
    begin: usize,
    end: usize,
    lanes: usize,
    upper: bool,
    packed: bool,
    column: &(impl Fn(usize, &mut [F<N>]) + Sync),
) {
    if lanes == 1 {
        for j in begin..end {
            let start = if packed {
                j * (j + 1) / 2 - begin * (begin + 1) / 2
            } else {
                (j - begin) * ld
            };
            let len = if packed { j + 1 } else { n };
            column(j, &mut c[start..start + len]);
        }
    } else {
        let cut = syrk_cut(n, begin, end, lanes, upper);
        let offset = if packed {
            cut * (cut + 1) / 2 - begin * (begin + 1) / 2
        } else {
            (cut - begin) * ld
        };
        let (left, right) = c.split_at_mut(offset);
        rayon::join(
            || split_syrk_columns(left, n, ld, begin, cut, lanes / 2, upper, packed, column),
            || split_syrk_columns(right, n, ld, cut, end, lanes - lanes / 2, upper, packed, column),
        );
    }
}
fn syrk_output_columns<const N: usize>(
    c: &mut [F<N>],
    n: usize,
    ld: usize,
    upper: bool,
    inner: usize,
    parallel: Option<(&rayon::ThreadPool, usize)>,
    column: impl Fn(usize, &mut [F<N>]) + Sync,
) {
    let tasks = inner_tasks::<N>(n * (n + 1) / 2 * inner.max(1), n);
    let packed = upper && ld == n && c.len() == n * (n + 1) / 2;
    let used = if packed { c.len() } else { (n - 1) * ld + n };
    if let Some((pool, tile)) = parallel.filter(|(p, t)| p.current_num_threads() > 1 && *t > 0) {
        // Retain the existing configured number of column tasks, changing
        // only their boundaries. Splits borrow disjoint slices; no scratch.
        let lanes = n.div_ceil(tile.min(n));
        pool.install(|| {
            split_syrk_columns(
                &mut c[..used],
                n,
                ld,
                0,
                n,
                lanes,
                upper,
                packed,
                &column,
            )
        });
    } else if tasks > 1 {
        // Ambient-pool fallback on a solver-pool lane; split_syrk_columns
        // keeps the triangular load balanced across lanes.
        let lanes = tasks;
        split_syrk_columns(
            &mut c[..used],
            n,
            ld,
            0,
            n,
            lanes,
            upper,
            packed,
            &column,
        );
    } else {
        split_syrk_columns(&mut c[..used], n, ld, 0, n, 1, upper, packed, &column);
    }
}

impl<const N: usize> private::BlasFloatSealed for F<N> {}
impl<const N: usize> BlasFloatT for F<N> {}
fn gemm<const N: usize>(
    ta: u8,
    tb: u8,
    m: i32,
    n: i32,
    k: i32,
    alpha: F<N>,
    a: &[F<N>],
    lda: i32,
    b: &[F<N>],
    ldb: i32,
    beta: F<N>,
    c: &mut [F<N>],
    ldc: i32,
    parallel: Option<(&rayon::ThreadPool, usize)>,
) {
    assert!(trans(ta) && trans(tb) && m >= 0 && n >= 0 && k >= 0);
    assert!(valid(
        a.len(),
        if upper(ta) == b'N' { m } else { k },
        if upper(ta) == b'N' { k } else { m },
        lda
    ));
    assert!(
        valid(
            b.len(),
            if upper(tb) == b'N' { k } else { n },
            if upper(tb) == b'N' { n } else { k },
            ldb
        ) && valid(c.len(), m, n, ldc)
    );
    if m == 0 || n == 0 {
        return;
    }
    // Small, narrow updates on a worker with spare lanes spend more time
    // packing primes and merging CRT than on parallel, correctly rounded
    // column dots. Leave larger products and serial callers on the usual path.
    let direct_panel = parallel.is_none()
        && sdpx_arithmetic::inner_parallel::active()
        && m.max(n).max(k) <= 224
        && m.min(n).min(k) <= 64
        && rayon::current_num_threads() >= 8;
    if !direct_panel
        && alpha != F::<N>::zero()
        && (residue_product_profitable::<N>(m as usize, n as usize, k as usize)
            || (N >= 16 && m == n && n == k && m >= 12))
    {
        // Real `MpFloat<N>`: conjugate transpose `'C'` is identical to `'T'`.
        let rns_ta = if upper(ta) == b'N' { b'N' } else { b'T' };
        let rns_tb = if upper(tb) == b'N' { b'N' } else { b'T' };
        let (mu, nu) = (m as usize, n as usize);
        let exact_product = |out: &mut [F<N>]| {
            super::rns_blas::gemm(
                rns_ta,
                rns_tb,
                mu,
                nu,
                k as usize,
                a,
                lda as usize,
                b,
                ldb as usize,
                false,
                parallel.map(|(pool, _)| pool),
                out,
                None,
            )
        };
        if alpha == F::<N>::one() && beta == F::<N>::zero() && ldc == m {
            // Most scaling products overwrite a compact matrix. Reconstruct
            // directly into it, avoiding a full MPFR temporary and copy.
            if exact_product(&mut c[..mu * nu]) {
                return;
            }
        } else {
            struct GemmProductBuf<const M: usize>(Vec<F<M>>);
            impl<const M: usize> Default for GemmProductBuf<M> {
                fn default() -> Self {
                    Self(Vec::new())
                }
            }
            let done = crate::algebra::scratch::with_scratch(|buf: &mut GemmProductBuf<N>| {
                if buf.0.len() < mu * nu {
                    buf.0.resize(mu * nu, F::<N>::zero());
                }
                let product = &mut buf.0[..mu * nu];
                if exact_product(product) {
                    let prod_ro: &[F<N>] = &*product;
                    output_columns(c, mu, nu, ldc as usize, 1, parallel, |j, col| {
                        let src = &prod_ro[j * mu..(j + 1) * mu];
                        for (dst, &p) in col.iter_mut().zip(src) {
                            *dst = axpby(alpha, p, beta, *dst);
                        }
                    });
                    true
                } else {
                    false
                }
            });
            if done {
                return;
            }
        }
    }
    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let (lda_u, ldb_u) = (lda as usize, ldb as usize);
    let ta_n = upper(ta) == b'N';
    let tb_n = upper(tb) == b'N';
    let nonzero_alpha = alpha != F::<N>::zero() && ku > 0;
    // Transpose strided operands once into contiguous k-length rows so every
    // inner dot hits the 8-wide AVX-512 IFMA batched `exactdot` path.
    let a_t: Vec<F<N>> = if nonzero_alpha && ta_n && ku >= 8 && nu >= 2 {
        let mut buf = vec![F::<N>::zero(); mu * ku];
        for p in 0..ku {
            let col = &a[p * lda_u..p * lda_u + mu];
            for i in 0..mu {
                buf[i * ku + p] = col[i];
            }
        }
        buf
    } else {
        Vec::new()
    };
    let b_t: Vec<F<N>> = if nonzero_alpha && !tb_n && ku >= 8 && mu >= 2 {
        let mut buf = vec![F::<N>::zero(); nu * ku];
        for p in 0..ku {
            let col = &b[p * ldb_u..p * ldb_u + nu];
            for j in 0..nu {
                buf[j * ku + p] = col[j];
            }
        }
        buf
    } else {
        Vec::new()
    };
    let column = |j: usize, column: &mut [F<N>]| {
        if !nonzero_alpha {
            for ci in column.iter_mut() {
                *ci = axpby(alpha, F::<N>::zero(), beta, *ci);
            }
            return;
        }
        let b_slice: Option<&[F<N>]> = if tb_n {
            Some(&b[j * ldb_u..j * ldb_u + ku])
        } else if !b_t.is_empty() {
            Some(&b_t[j * ku..(j + 1) * ku])
        } else {
            None
        };
        if let Some(bs) = b_slice {
            if !ta_n {
                for i in 0..mu {
                    let v = F::dot_slices(&a[i * lda_u..i * lda_u + ku], bs);
                    column[i] = axpby(alpha, v, beta, column[i]);
                }
                return;
            } else if !a_t.is_empty() {
                for i in 0..mu {
                    let v = F::dot_slices(&a_t[i * ku..(i + 1) * ku], bs);
                    column[i] = axpby(alpha, v, beta, column[i]);
                }
                return;
            }
        }
        for i in 0..mu {
            let (a0, da) = if ta_n { (i, lda_u) } else { (i * lda_u, 1) };
            let (b0, db) = if tb_n { (j * ldb_u, 1) } else { (j, ldb_u) };
            let v = F::dot_fma((0..ku).map(|p| (&a[a0 + p * da], &b[b0 + p * db])));
            column[i] = axpby(alpha, v, beta, column[i]);
        }
    };
    output_columns(c, mu, nu, ldc as usize, ku, parallel, column);
}
/// Structural gate for the exact residue-BLAS product: enough multiply work
/// per output to amortize encode and CRT reconstruction. Both paths return the
/// same correctly rounded values. Measured serial square GEMM break-even on
/// AMD EPYC 7742 (2026-09-30): the residue kernel wins from 24³ (1.14× at 512
/// bits, 1.20× at 768, 1.50× at 1024) and is 1.7–2.4× faster at 40³.
fn residue_blas_profitable<const N: usize>(m: usize, n: usize, k: usize) -> bool {
    N >= 4 && k >= 24 && m * n >= 576
}

/// [`residue_blas_profitable`] for products whose other path is the same
/// exact dots (`gemm`, `xgemm_upper_exact`): two- and three-limb types join
/// from 64³. Serial on Apple M-series with Accelerate (2026-10-14), at
/// exponent spreads 2^±4 to 2^±200, the residue product was 2.0–4.8× faster
/// than per-entry exact dots at 64³ and 6–22× at 512³; below 48³ it could
/// lose.
fn residue_product_profitable<const N: usize>(m: usize, n: usize, k: usize) -> bool {
    residue_blas_profitable::<N>(m, n, k) || (N >= 2 && k >= 64 && m * n >= 4096)
}

impl<const N: usize> XgemmScalar for F<N> {
    fn residue_blas_applies(m: usize, n: usize, k: usize) -> bool {
        residue_blas_profitable::<N>(m, n, k)
    }
    fn residue_product_applies(m: usize, n: usize, k: usize) -> bool {
        residue_product_profitable::<N>(m, n, k)
    }
    fn residue_gram_applies(d: usize, k: usize, cached: bool) -> bool {
        // A cached constant operand keeps narrow Grams on residues: fixed-a's
        // 22-row fixed block took 104 ms per assembly as exact dots (128 bits).
        N >= 2 && k >= 24 && (cached || d * d >= 576)
    }
    fn xsvec_quadratic_exact(
        h: usize,
        kmax: usize,
        q: &[Self],
        abs_q: bool,
        x: &[Self],
        sqrt2: Self,
        pool: Option<&rayon::ThreadPool>,
        out: &mut [Self],
        cache_q: Option<&mut super::ResidueCache>,
    ) -> bool {
        // A cached dense quadratic form reconstructs only kmax outputs,
        // so it amortizes residue work at smaller shapes than a full GEMM.
        let cached_dense = N >= 4
            && h >= 12
            && kmax >= 16
            && sqrt2 == num_traits::FromPrimitive::from_u8(2).unwrap()
            && cache_q.is_some();
        (residue_blas_profitable::<N>(h, kmax, h) || cached_dense)
            && super::rns_blas::svec_quadratic(h, kmax, q, abs_q, x, sqrt2, pool, out, cache_q)
    }
    fn xsymmetric_bilinear_exact(
        h: usize,
        columns: usize,
        q: &[Self],
        x: &[Self],
        pairs: &[(usize, usize)],
        out: &mut [Self],
        cache_q: &mut super::ResidueCache,
    ) -> bool {
        N >= 4
            && h >= 12
            && columns >= 16
            && super::rns_blas::symmetric_bilinear(h, columns, q, x, pairs, out, cache_q)
    }
    fn xcongruence_exact(
        ta: u8,
        m: usize,
        k: usize,
        a: &[Self],
        lda: usize,
        x: &[Self],
        ldx: usize,
        c: &mut [Self],
        upper_only: bool,
        pool: Option<&rayon::ThreadPool>,
        cache_a: Option<&mut super::ResidueCache>,
    ) -> bool {
        residue_blas_profitable::<N>(m, m, k)
            && super::rns_blas::congruence(ta, m, k, a, lda, x, ldx, upper_only, pool, c, cache_a)
    }
    fn diag_congruence_upper_exact(
        m: usize,
        k: usize,
        a: &[Self],
        d: &[Self],
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
        cache_a: &mut super::ResidueCache,
    ) -> bool {
        super::rns_blas::diag_congruence(m, k, a, d, true, pool, c, cache_a)
    }
    fn xgemm_exact(
        ta: u8,
        tb: u8,
        m: usize,
        n: usize,
        k: usize,
        a: &[Self],
        lda: usize,
        b: &[Self],
        ldb: usize,
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
        cache_b: Option<&mut super::ResidueCache>,
    ) -> bool {
        residue_product_profitable::<N>(m, n, k)
            && super::rns_blas::gemm(ta, tb, m, n, k, a, lda, b, ldb, false, pool, c, cache_b)
    }
    fn xgemm_exact_add(
        ta: u8,
        tb: u8,
        m: usize,
        n: usize,
        k: usize,
        a: &[Self],
        lda: usize,
        b: &[Self],
        ldb: usize,
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
        cache_b: Option<&mut super::ResidueCache>,
    ) -> bool {
        residue_product_profitable::<N>(m, n, k)
            && super::rns_blas::gemm_accum(ta, tb, m, n, k, a, lda, b, ldb, false, pool, c, cache_b)
    }
    fn xgemm_upper_exact(
        ta: u8,
        tb: u8,
        m: usize,
        n: usize,
        k: usize,
        a: &[Self],
        lda: usize,
        b: &[Self],
        ldb: usize,
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
        cache_b: Option<&mut super::ResidueCache>,
    ) -> bool {
        residue_product_profitable::<N>(m, n, k)
            && super::rns_blas::gemm(ta, tb, m, n, k, a, lda, b, ldb, true, pool, c, cache_b)
    }
    fn xgemm_blocks_upper_exact(
        m: usize,
        blocks: &[(&[Self], &[Self], &[usize])],
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        let rows: usize = blocks.iter().map(|b| b.1.len()).sum();
        // Every block row is one rank-one term of many outputs, so exact dots
        // cost far more per term than residue products already at 128 bits.
        Self::residue_gram_applies(m, rows, false) && super::rns_blas::gemm_blocks_upper(m, blocks, c, pool)
    }
    fn xsyrk_row_panels_exact(
        m: usize,
        k: usize,
        columns: std::ops::Range<usize>,
        panel: &mut [Self],
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
        fill: &mut dyn FnMut(usize, &mut [Self]) -> usize,
    ) -> bool {
        if !Self::residue_gram_applies(m, k, false) || m == 0 || panel.len() < m {
            return false;
        }
        let rows = panel.len() / m;
        let saved = k
            .saturating_mul(m)
            .saturating_sub(panel.len())
            .saturating_mul(std::mem::size_of::<Self>());
        super::rns_blas::syrk_panels(m, columns, c, pool, saved, |push| {
            let mut start = 0;
            while start < k {
                let tile = &mut panel[..rows.min(k - start) * m];
                let count = fill(start, tile);
                if count == 0 || !push(&tile[..count * m]) {
                    return false;
                }
                start += count;
            }
            true
        })
    }
    fn xsyrk_rows_upper_exact(
        m: usize,
        k: usize,
        b: &[Self],
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        Self::residue_gram_applies(m, k, false) && super::rns_blas::syrk_rows_upper(m, k, b, c, pool)
    }
    fn xsyrk_rows_upper_packed_columns_exact(
        m: usize,
        k: usize,
        columns: std::ops::Range<usize>,
        b: &[Self],
        c: &mut [Self],
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        Self::residue_gram_applies(m, k, false)
            && super::rns_blas::syrk_rows_upper_packed_columns(m, k, columns, b, c, pool)
    }
    fn xgemm(
        ta: u8,
        tb: u8,
        m: i32,
        n: i32,
        k: i32,
        alpha: Self,
        a: &[Self],
        lda: i32,
        b: &[Self],
        ldb: i32,
        beta: Self,
        c: &mut [Self],
        ldc: i32,
    ) {
        gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, None);
    }
    fn xgemm_pool(
        ta: u8,
        tb: u8,
        m: i32,
        n: i32,
        k: i32,
        alpha: Self,
        a: &[Self],
        lda: i32,
        b: &[Self],
        ldb: i32,
        beta: Self,
        c: &mut [Self],
        ldc: i32,
        pool: &rayon::ThreadPool,
        column_tile: usize,
    ) {
        gemm(
            ta,
            tb,
            m,
            n,
            k,
            alpha,
            a,
            lda,
            b,
            ldb,
            beta,
            c,
            ldc,
            Some((pool, column_tile)),
        );
    }
}
impl<const N: usize> XsymvScalar for F<N> {
    fn xsymv(
        u: u8,
        n: i32,
        alpha: Self,
        a: &[Self],
        lda: i32,
        x: &[Self],
        incx: i32,
        beta: Self,
        y: &mut [Self],
        incy: i32,
    ) {
        assert!(tri(u) && valid(a.len(), n, n, lda) && incx != 0 && incy != 0);
        let n = n as usize;
        let ld = lda as usize;
        let is_upper = upper(u) == b'U';
        let gather_dot = |i: usize, row_buf: &mut [Self]| -> Self {
            if is_upper {
                row_buf[..=i].copy_from_slice(&a[i * ld..i * ld + i + 1]);
                for p in (i + 1)..n {
                    row_buf[p] = a[i + p * ld];
                }
            } else {
                for p in 0..i {
                    row_buf[p] = a[i + p * ld];
                }
                row_buf[i..n].copy_from_slice(&a[i * ld + i..i * ld + n]);
            }
            Self::dot_slices(&row_buf[..n], &x[..n])
        };
        let row_val = |i: usize| -> Self {
            if alpha == Self::zero() {
                return Self::zero();
            }
            if incx == 1 {
                if is_upper {
                    let head = a[i * ld..i * ld + i + 1].iter().zip(&x[..=i]);
                    let tail = (i + 1..n).map(|p| (&a[i + p * ld], &x[p]));
                    Self::dot_fma(head.chain(tail))
                } else {
                    let head = (0..i).map(|p| (&a[i + p * ld], &x[p]));
                    let tail = a[i * ld + i..i * ld + n].iter().zip(&x[i..n]);
                    Self::dot_fma(head.chain(tail))
                }
            } else {
                Self::dot_fma((0..n).map(|p| (sym_ref(a, ld, i, p, u), &x[vi(p, n, incx)])))
            }
        };
        let tasks = inner_tasks::<N>(n * n, n);
        if alpha != Self::zero() && incx == 1 && n >= 16 {
            if tasks > 1 && incy == 1 {
                y[..n]
                    .par_iter_mut()
                    .with_min_len(n.div_ceil(tasks))
                    .enumerate()
                    .for_each_init(
                        || vec![Self::zero(); n],
                        |row_buf, (i, yi)| {
                            *yi = axpby(alpha, gather_dot(i, row_buf), beta, *yi);
                        },
                    );
            } else {
                crate::algebra::scratch::with_scratch(|row_buf: &mut Vec<Self>| {
                    row_buf.resize(n, Self::zero());
                    for i in 0..n {
                        let q = vi(i, n, incy);
                        y[q] = axpby(alpha, gather_dot(i, &mut row_buf[..n]), beta, y[q]);
                    }
                });
            }
        } else if tasks > 1 && incy == 1 {
            y[..n]
                .par_iter_mut()
                .with_min_len(n.div_ceil(tasks))
                .enumerate()
                .for_each(|(i, yi)| {
                    *yi = axpby(alpha, row_val(i), beta, *yi);
                });
        } else {
            for i in 0..n {
                let q = vi(i, n, incy);
                y[q] = axpby(alpha, row_val(i), beta, y[q]);
            }
        }
    }
}
fn syrk<const N: usize>(
    u: u8,
    t: u8,
    n: i32,
    k: i32,
    alpha: F<N>,
    a: &[F<N>],
    lda: i32,
    beta: F<N>,
    c: &mut [F<N>],
    ldc: i32,
    parallel: Option<(&rayon::ThreadPool, usize)>,
) {
    assert!(tri(u) && trans(t) && n >= 0 && k >= 0);
    let packed = upper(u) == b'U' && ldc == n && c.len() == (n as usize) * (n as usize + 1) / 2;
    assert!(packed || valid(c.len(), n, n, ldc));
    assert!(valid(
        a.len(),
        if upper(t) == b'N' { n } else { k },
        if upper(t) == b'N' { k } else { n },
        lda
    ));
    if n == 0 {
        return;
    }
    // Route profitable SYRK calls (including beta != 0, 'L', and padded ldc)
    // through exact residue-BLAS. Compact upper beta == 0 writes directly into
    // `c`; general layouts reconstruct into a TLS packed triangle and apply
    // parallel `axpby`, mirroring `xsyr2k`.
    let is_upper = upper(u) == b'U';
    let (nu, ku, lda_u, ldc_u) = (n as usize, k as usize, lda as usize, ldc as usize);
    if alpha != F::<N>::zero()
        && ku > 0
        && residue_product_profitable::<N>(nu, nu, ku)
    {
        // Real `MpFloat<N>`: conjugate transpose `'C'` is identical to `'T'`.
        let ta = if upper(t) == b'N' { b'N' } else { b'T' };
        let tb = if ta == b'N' { b'T' } else { b'N' };
        if is_upper && ldc_u == nu && beta == F::<N>::zero() {
            if super::rns_blas::gemm(
                ta,
                tb,
                nu,
                nu,
                ku,
                a,
                lda_u,
                a,
                lda_u,
                true,
                parallel.map(|(pool, _)| pool),
                c,
                None,
            ) {
                // Scale after the correctly rounded dot, just as the scalar loop does.
                if alpha != F::<N>::one() {
                    syrk_output_columns(c, nu, ldc_u, true, 1, parallel, |j, col| {
                        for v in &mut col[..=j] {
                            *v *= alpha;
                        }
                    });
                }
                return;
            }
        } else {
            match super::rns_blas::syrk_admissible(
                ta,
                nu,
                ku,
                a,
                lda_u,
                parallel.map(|(pool, _)| pool),
            ) {
                super::rns_blas::SyrkAdmission::Zero => {
                    let zero = F::<N>::zero();
                    syrk_output_columns(c, nu, ldc_u, is_upper, 1, parallel, |j, cj| {
                        let range = if is_upper { 0..j + 1 } else { j..nu };
                        for v in &mut cj[range] {
                            *v = axpby(alpha, zero, beta, *v);
                        }
                    });
                    return;
                }
                super::rns_blas::SyrkAdmission::Rejected => {}
                super::rns_blas::SyrkAdmission::Admitted => {
                    // Bound general-SYRK temporary packed triangle to <= 64 MiB
                    // and allocate locally (never retained in TLS scratch) so
                    // giant padded/nonzero-beta SYRKs fall back cleanly to the
                    // zero-temporary scalar path.
                    const SYRK_TEMP_BUDGET_BYTES: usize = 64 << 20;
                    let tri_len = nu * (nu + 1) / 2;
                    let tri_bytes = tri_len.saturating_mul(std::mem::size_of::<F<N>>());
                    if tri_bytes <= SYRK_TEMP_BUDGET_BYTES {
                        let mut tri = vec![F::<N>::zero(); tri_len];
                        if super::rns_blas::gemm(
                            ta,
                            tb,
                            nu,
                            nu,
                            ku,
                            a,
                            lda_u,
                            a,
                            lda_u,
                            true,
                            parallel.map(|(pool, _)| pool),
                            &mut tri,
                            None,
                        ) {
                            let tri_slice: &[F<N>] = &tri;
                            syrk_output_columns(c, nu, ldc_u, is_upper, 1, parallel, |j, cj| {
                                if is_upper {
                                    let base = j * (j + 1) / 2;
                                    for i in 0..=j {
                                        cj[i] = axpby(alpha, tri_slice[base + i], beta, cj[i]);
                                    }
                                } else {
                                    for i in j..nu {
                                        cj[i] = axpby(
                                            alpha,
                                            tri_slice[i * (i + 1) / 2 + j],
                                            beta,
                                            cj[i],
                                        );
                                    }
                                }
                            });
                            return;
                        }
                    }
                }
            }
        }
    }
    const SYRK_TEMP_BUDGET_BYTES: usize = 64 << 20;
    let t_n = upper(t) == b'N';
    let a_t_bytes = nu
        .saturating_mul(ku)
        .saturating_mul(std::mem::size_of::<F<N>>());
    let a_t: Vec<F<N>> = if alpha != F::<N>::zero()
        && t_n
        && ku >= 8
        && nu >= 4
        && a_t_bytes <= SYRK_TEMP_BUDGET_BYTES
    {
        let mut buf = vec![F::<N>::zero(); nu * ku];
        for p in 0..ku {
            let col = &a[p * lda_u..p * lda_u + nu];
            for i in 0..nu {
                buf[i * ku + p] = col[i];
            }
        }
        buf
    } else {
        Vec::new()
    };
    let column = |j: usize, column: &mut [F<N>]| {
        for i in 0..nu {
            if (upper(u) == b'U' && i > j) || (upper(u) == b'L' && i < j) {
                continue;
            }
            let mut v = F::<N>::zero();
            if alpha != F::<N>::zero() && ku > 0 {
                v = if !t_n {
                    F::dot_slices(&a[i * lda_u..i * lda_u + ku], &a[j * lda_u..j * lda_u + ku])
                } else if !a_t.is_empty() {
                    F::dot_slices(&a_t[i * ku..(i + 1) * ku], &a_t[j * ku..(j + 1) * ku])
                } else {
                    F::dot_fma_repeatable((0..ku).map(|p| (&a[i + p * lda_u], &a[j + p * lda_u])))
                };
            }
            column[i] = axpby(alpha, v, beta, column[i]);
        }
    };
    syrk_output_columns(
        c,
        n as usize,
        ldc as usize,
        upper(u) == b'U',
        k as usize,
        parallel,
        column,
    );
}
impl<const N: usize> XsyrkScalar for F<N> {
    fn xsyrk(
        u: u8,
        t: u8,
        n: i32,
        k: i32,
        alpha: Self,
        a: &[Self],
        lda: i32,
        beta: Self,
        c: &mut [Self],
        ldc: i32,
    ) {
        syrk(u, t, n, k, alpha, a, lda, beta, c, ldc, None);
    }
    fn xsyrk_pool(
        u: u8,
        t: u8,
        n: i32,
        k: i32,
        alpha: Self,
        a: &[Self],
        lda: i32,
        beta: Self,
        c: &mut [Self],
        ldc: i32,
        pool: &rayon::ThreadPool,
        column_tile: usize,
    ) {
        syrk(
            u,
            t,
            n,
            k,
            alpha,
            a,
            lda,
            beta,
            c,
            ldc,
            Some((pool, column_tile)),
        );
    }
}
impl<const N: usize> Xsyr2kScalar for F<N> {
    fn xsyr2k(
        u: u8,
        t: u8,
        n: i32,
        k: i32,
        alpha: Self,
        a: &[Self],
        lda: i32,
        b: &[Self],
        ldb: i32,
        beta: Self,
        c: &mut [Self],
        ldc: i32,
    ) {
        assert!(tri(u) && trans(t) && n >= 0 && k >= 0 && valid(c.len(), n, n, ldc));
        let (r, s) = if upper(t) == b'N' { (n, k) } else { (k, n) };
        assert!(valid(a.len(), r, s, lda) && valid(b.len(), r, s, ldb));
        let (n, k) = (n as usize, k as usize);
        let (lda, ldb, ldc) = (lda as usize, ldb as usize, ldc as usize);
        if n == 0 {
            return;
        }
        // When profitable, compute the fused symmetric rank-2k upper triangle
        // S_ij = round(op(A)_i·op(B)_j^T + op(B)_i·op(A)_j^T) in the residue domain
        // (half the CRT outputs and exact single-rounding per entry).
        let is_upper = upper(u) == b'U';
        if alpha != Self::zero() && k > 0 && residue_product_profitable::<N>(n, n, k) {
            let rns_t = if upper(t) == b'N' { b'N' } else { b'T' };
            let tri_len = n * (n + 1) / 2;
            let ok = crate::algebra::scratch::with_scratch(|tri: &mut Vec<Self>| {
                tri.resize(tri_len, Self::zero());
                if !super::rns_blas::syr2k_upper(rns_t, n, k, a, lda, b, ldb, None, &mut tri[..tri_len]) {
                    return false;
                }
                let tri_slice: &[Self] = &tri[..tri_len];
                syrk_output_columns(c, n, ldc, is_upper, 1, None, |j, cj| {
                    if is_upper {
                        let base = j * (j + 1) / 2;
                        for i in 0..=j {
                            cj[i] = axpby(alpha, tri_slice[base + i], beta, cj[i]);
                        }
                    } else {
                        for i in j..n {
                            cj[i] = axpby(alpha, tri_slice[i * (i + 1) / 2 + j], beta, cj[i]);
                        }
                    }
                });
                true
            });
            if ok {
                return;
            }
        }
        // Pack 2k-length contiguous rows [op(A)_i, op(B)_i] and [op(B)_j, op(A)_j]
        // so every triangular entry hits 8-wide AVX-512 IFMA `dot_slices` with exact single rounding.
        let t_n = upper(t) == b'N';
        let (ab_rows, ba_rows) = if alpha != Self::zero() && k >= 8 && n >= 4 {
            let k2 = 2 * k;
            let mut ab = vec![Self::zero(); n * k2];
            let mut ba = vec![Self::zero(); n * k2];
            if t_n {
                for p in 0..k {
                    let acol = &a[p * lda..p * lda + n];
                    let bcol = &b[p * ldb..p * ldb + n];
                    for i in 0..n {
                        ab[i * k2 + p] = acol[i];
                        ab[i * k2 + k + p] = bcol[i];
                        ba[i * k2 + p] = bcol[i];
                        ba[i * k2 + k + p] = acol[i];
                    }
                }
            } else {
                for i in 0..n {
                    let ai = &a[i * lda..i * lda + k];
                    let bi = &b[i * ldb..i * ldb + k];
                    ab[i * k2..i * k2 + k].copy_from_slice(ai);
                    ab[i * k2 + k..i * k2 + k2].copy_from_slice(bi);
                    ba[i * k2..i * k2 + k].copy_from_slice(bi);
                    ba[i * k2 + k..i * k2 + k2].copy_from_slice(ai);
                }
            }
            (ab, ba)
        } else {
            (Vec::new(), Vec::new())
        };
        // Output columns are disjoint and read only a/b, so they can join
        // the ambient pool while the solver's inner-parallel gate is active.
        syrk_output_columns(c, n, ldc, is_upper, 2 * k.max(1), None, |j, cj| {
            let (lo, hi) = if is_upper { (0, j + 1) } else { (j, n) };
            let k2 = 2 * k;
            for i in lo..hi {
                let mut v = Self::zero();
                if alpha != Self::zero() && k > 0 {
                    if !ab_rows.is_empty() {
                        v = Self::dot_slices(
                            &ab_rows[i * k2..(i + 1) * k2],
                            &ba_rows[j * k2..(j + 1) * k2],
                        );
                    } else {
                        let (a_i, da) = if t_n { (i, lda) } else { (i * lda, 1) };
                        let (a_j, _) = if t_n { (j, lda) } else { (j * lda, 1) };
                        let (b_i, db) = if t_n { (i, ldb) } else { (i * ldb, 1) };
                        let (b_j, _) = if t_n { (j, ldb) } else { (j * ldb, 1) };
                        let t1 = (0..k).map(|p| (&a[a_i + p * da], &b[b_j + p * db]));
                        let t2 = (0..k).map(|p| (&b[b_i + p * db], &a[a_j + p * da]));
                        v = Self::dot_fma(t1.chain(t2));
                    }
                }
                cj[i] = axpby(alpha, v, beta, cj[i]);
            }
        });
    }
}
#[inline(always)]
const fn potrf_rec_base<const N: usize>() -> usize {
    if N <= 2 {
        192
    } else if N <= 4 {
        128
    } else if N <= 8 {
        64
    } else {
        48
    }
}

/// Unblocked lower Cholesky on `n × n` block with leading dimension `ld`,
/// staging completed lower rows in packed row-major order for unit-stride `dot_slices`.
fn potrf_lower_dots<const N: usize>(n: usize, a: &mut [F<N>], ld: usize) -> i32 {
    let row = |i: usize| i * (i + 1) / 2;
    crate::algebra::scratch::with_scratch(|r: &mut Vec<F<N>>| {
        let need = row(n);
        r.resize(need, F::zero());
        for j in 0..n {
            let rj = &r[row(j)..row(j) + j];
            let d = a[j + j * ld] - F::dot_slices(rj, rj);
            a[j + j * ld] = d;
            if !d.is_finite() || d <= F::zero() {
                return (j + 1) as i32;
            }
            let d = d.sqrt();
            a[j + j * ld] = d;
            let tail = n - j - 1;
            if tail == 0 {
                continue;
            }
            let inv_d = d.recip();
            let use_recip = inv_d.is_finite() && !inv_d.is_zero();
            let scale_div = |num: F<N>| if use_recip { num * inv_d } else { num / d };
            let tasks = inner_tasks::<N>(tail * j.max(1), tail);
            let (done_r, tail_r) = r.split_at_mut(row(j + 1));
            let pivot = &done_r[row(j)..row(j) + j];
            let base = row(j + 1);
            if tasks > 1 {
                struct RawPtr<T>(*mut T);
                // SAFETY: each index `t` owns disjoint row `j + 1 + t` in `tail_r`.
                unsafe impl<T> Sync for RawPtr<T> {}
                let rptr = RawPtr(tail_r.as_mut_ptr());
                let col = &mut a[j * ld + j + 1..j * ld + n];
                col.par_iter_mut()
                    .enumerate()
                    .with_min_len(tail.div_ceil(tasks))
                    .for_each(|(t, q)| {
                        let i = j + 1 + t;
                        let off = row(i) - base;
                        let rp = (&rptr).0;
                        // SAFETY: row `i` occupies `[off..off + i]` exclusively for task `t`.
                        let ri = unsafe { std::slice::from_raw_parts_mut(rp.add(off), i) };
                        let solved = F::dot_slices(&ri[..j], pivot);
                        let v = scale_div(*q - solved);
                        *q = v;
                        ri[j] = v;
                    });
            } else {
                for i in j + 1..n {
                    let off = row(i) - base;
                    let solved = F::dot_slices(&tail_r[off..off + j], pivot);
                    let v = scale_div(a[i + j * ld] - solved);
                    a[i + j * ld] = v;
                    tail_r[off + j] = v;
                }
            }
        }
        0
    })
}

/// Solve `X · Lᵀ = B` (`m × n`, `L` lower `n × n`, overwriting `B` with stride `ldb`)
/// via recursive halving + RNS-BLAS `xgemm` updates above `POTRF_REC_BASE`.
fn trsm_right_lower_t<const N: usize>(
    m: usize,
    n: usize,
    l: &[F<N>],
    ldl: usize,
    b: &mut [F<N>],
    ldb: usize,
) {
    if n <= potrf_rec_base::<N>() {
        crate::algebra::scratch::with_scratch(
            |(lr, rows, inv_diag): &mut (Vec<F<N>>, Vec<F<N>>, Vec<F<N>>)| {
                lr.resize(n * n, F::zero());
                inv_diag.clear();
                inv_diag.reserve(n);
                for j in 0..n {
                    for i in j..n {
                        lr[j + i * n] = l[i + j * ldl];
                    }
                    let inv = l[j + j * ldl].recip();
                    inv_diag.push(if inv.is_finite() && !inv.is_zero() {
                        inv
                    } else {
                        F::zero()
                    });
                }
                rows.resize(m * n, F::zero());
                for j in 0..n {
                    for i in 0..m {
                        rows[j + i * n] = b[i + j * ldb];
                    }
                }
                let lr_slice: &[F<N>] = &lr[..n * n];
                let inv_slice: &[F<N>] = inv_diag;
                let tasks = inner_tasks::<N>(m * n * n / 2, m);
                let solve_row = |x: &mut [F<N>]| {
                    for j in 0..n {
                        let v = x[j] - F::dot_slices(&x[..j], &lr_slice[j * n..j * n + j]);
                        let inv = inv_slice[j];
                        x[j] = if !inv.is_zero() {
                            v * inv
                        } else {
                            v / lr_slice[j + j * n]
                        };
                    }
                };
                if tasks > 1 {
                    rows[..m * n]
                        .par_chunks_mut(n)
                        .with_min_len(m.div_ceil(tasks))
                        .for_each(solve_row);
                } else {
                    rows[..m * n].chunks_mut(n).for_each(solve_row);
                }
                for j in 0..n {
                    for i in 0..m {
                        b[i + j * ldb] = rows[j + i * n];
                    }
                }
            },
        );
        return;
    }
    let (n1, n2) = (n / 2, n - n / 2);
    trsm_right_lower_t(m, n1, l, ldl, b, ldb);
    let (b1, b2) = b.split_at_mut(n1 * ldb);
    let mut prod = vec![F::zero(); m * n2];
    F::xgemm(
        b'N',
        b'T',
        m as i32,
        n2 as i32,
        n1 as i32,
        F::one(),
        b1,
        ldb as i32,
        &l[n1..],
        ldl as i32,
        F::zero(),
        &mut prod,
        m as i32,
    );
    for j in 0..n2 {
        let dst = &mut b2[j * ldb..j * ldb + m];
        let src = &prod[j * m..(j + 1) * m];
        for (d, &v) in dst.iter_mut().zip(src) {
            *d -= v;
        }
    }
    trsm_right_lower_t(m, n2, &l[n1 + n1 * ldl..], ldl, b2, ldb);
}

/// Recursive Level-3 lower Cholesky using RNS-BLAS `xgemm_upper_exact` Schur updates.
fn potrf_lower_rec<const N: usize>(n: usize, a: &mut [F<N>], ld: usize, base: usize) -> i32 {
    if n <= base {
        return potrf_lower_dots(n, a, ld);
    }
    let (n1, n2) = (n / 2, n - n / 2);
    let info1 = potrf_lower_rec(n1, a, ld, base);
    if info1 != 0 {
        return info1;
    }
    let mut l11 = vec![F::zero(); n1 * n1];
    for j in 0..n1 {
        l11[j * n1 + j..(j + 1) * n1].copy_from_slice(&a[j * ld + j..j * ld + n1]);
    }
    trsm_right_lower_t(n2, n1, &l11, n1, &mut a[n1..], ld);
    let (left, right) = a.split_at_mut(n1 * ld);
    let l21 = &left[n1..];
    let mut packed = vec![F::zero(); n2 * (n2 + 1) / 2];
    if F::xgemm_upper_exact(b'N', b'T', n2, n2, n1, l21, ld, l21, ld, &mut packed, None, None) {
        let sub_tasks = inner_tasks::<N>(n2 * (n2 + 1) / 2, n2);
        if sub_tasks > 1 && n2 >= 64 {
            let packed_ro: &[F<N>] = &packed;
            let used = (n2 - 1) * ld + n;
            right[..used]
                .par_chunks_mut(ld)
                .enumerate()
                .for_each(|(j, col_full)| {
                    let col = &mut col_full[n1..n];
                    for i in j..n2 {
                        col[i] -= packed_ro[i * (i + 1) / 2 + j];
                    }
                });
        } else {
            for j in 0..n2 {
                let col = &mut right[j * ld + n1..j * ld + n];
                for i in j..n2 {
                    col[i] -= packed[i * (i + 1) / 2 + j];
                }
            }
        }
    } else {
        let mut s = vec![F::zero(); n2 * n2];
        F::xgemm(
            b'N',
            b'T',
            n2 as i32,
            n2 as i32,
            n1 as i32,
            F::one(),
            l21,
            ld as i32,
            l21,
            ld as i32,
            F::zero(),
            &mut s,
            n2 as i32,
        );
        for j in 0..n2 {
            let col = &mut right[j * ld + n1..j * ld + n];
            let scol = &s[j * n2..(j + 1) * n2];
            for i in j..n2 {
                col[i] -= scol[i];
            }
        }
    }
    let info2 = potrf_lower_rec(n2, &mut right[n1..], ld, base);
    if info2 != 0 {
        return n1 as i32 + info2;
    }
    0
}

/// Unblocked upper Cholesky on `n × n` block with leading dimension `ld`.
fn potrf_upper_dots<const N: usize>(n: usize, a: &mut [F<N>], ld: usize) -> i32 {
    for j in 0..n {
        let d = a[j + j * ld] - F::dot_slices(&a[j * ld..j * ld + j], &a[j * ld..j * ld + j]);
        a[j + j * ld] = d;
        if !d.is_finite() || d <= F::zero() {
            return (j + 1) as i32;
        }
        let d = d.sqrt();
        a[j + j * ld] = d;
        let tail = n - j - 1;
        if tail == 0 {
            continue;
        }
        let inv_d = d.recip();
        let use_recip = inv_d.is_finite() && !inv_d.is_zero();
        let scale_div = |num: F<N>| if use_recip { num * inv_d } else { num / d };
        let tasks = inner_tasks::<N>(tail * j.max(1), tail);
        let (head, right) = a.split_at_mut((j + 1) * ld);
        let pivot = &head[j * ld..j * ld + j];
        if tasks > 1 {
            let len = (tail * ld).min(right.len());
            right[..len]
                .par_chunks_mut(ld)
                .with_min_len(tail.div_ceil(tasks))
                .for_each(|col| {
                    col[j] = scale_div(col[j] - F::dot_slices(&col[..j], pivot));
                });
        } else {
            for t in 0..tail {
                let col = &mut right[t * ld..t * ld + j + 1];
                col[j] = scale_div(col[j] - F::dot_slices(&col[..j], pivot));
            }
        }
    }
    0
}

impl<const N: usize> XpotrfScalar for F<N> {
    fn xpotrf(u: u8, n: i32, a: &mut [Self], lda: i32, info: &mut i32) {
        *info = if !tri(u) {
            -1
        } else if n < 0 {
            -2
        } else if !valid(a.len(), n, n, lda) {
            -4
        } else {
            0
        };
        if *info != 0 {
            return;
        }
        let n = n as usize;
        let ld = lda as usize;
        let base = potrf_rec_base::<N>();
        if upper(u) == b'L' {
            if n > base {
                // Save lower triangle locally before recursive Level-3 attempt
                // so borderline pivot failures fall back cleanly without
                // retaining full-sized O(n²) matrices in TLS scratch.
                let tri = n * (n + 1) / 2;
                let mut backup = vec![Self::zero(); tri];
                let mut k = 0;
                for j in 0..n {
                    let len = n - j;
                    backup[k..k + len].copy_from_slice(&a[j * ld + j..j * ld + n]);
                    k += len;
                }
                let rc = potrf_lower_rec(n, a, ld, base);
                if rc == 0 {
                    return;
                }
                let mut k = 0;
                for j in 0..n {
                    let len = n - j;
                    a[j * ld + j..j * ld + n].copy_from_slice(&backup[k..k + len]);
                    k += len;
                }
            }
            *info = potrf_lower_dots(n, a, ld);
        } else {
            if n > base {
                // Transpose upper triangle into local lower storage, factorize
                // via recursive Level-3 `potrf_lower_rec`, then transpose back.
                let mut lower = vec![Self::zero(); n * n];
                for j in 0..n {
                    for i in 0..=j {
                        lower[j + i * n] = a[i + j * ld];
                    }
                }
                let rc = potrf_lower_rec(n, &mut lower, n, base);
                if rc == 0 {
                    for j in 0..n {
                        for i in 0..=j {
                            a[i + j * ld] = lower[j + i * n];
                        }
                    }
                    return;
                }
            }
            *info = potrf_upper_dots(n, a, ld);
        }
    }
}

mod dc;
mod eigen;
mod dqds;
mod svd;
#[cfg(test)]
use eigen::*;
use dqds::*;
use svd::*;

#[cfg(test)]
mod syrk_partition_tests;

#[cfg(test)]
mod tridiagonal_tests;

#[cfg(test)]
mod xsyr2k_ldc_tests {
    use super::*;
    use num_traits::{FromPrimitive, ToPrimitive};
    use sdpx_arithmetic::Bits128;

    #[test]
    fn mpfr_xsyr2k_with_padded_ldc_no_panic() {
        let (n, k, ldc) = (3usize, 2usize, 5usize);
        let a: Vec<Bits128> = (0..n * k)
            .map(|i| Bits128::from_f64((i + 1) as f64).unwrap())
            .collect();
        let b: Vec<Bits128> = (0..n * k)
            .map(|i| Bits128::from_f64((i + 2) as f64).unwrap())
            .collect();
        let mut c = vec![Bits128::from_f64(7.0).unwrap(); ldc * n];
        Bits128::xsyr2k(
            b'U',
            b'N',
            n as i32,
            k as i32,
            Bits128::one(),
            &a,
            n as i32,
            &b,
            n as i32,
            Bits128::zero(),
            &mut c,
            ldc as i32,
        );
        // Verify C = A*B^T + B*A^T on upper triangle and padding entries remain untouched.
        for j in 0..n {
            for i in 0..=j {
                let mut expected = 0.0;
                for p in 0..k {
                    let aip = (i + p * n + 1) as f64;
                    let bjp = (j + p * n + 2) as f64;
                    let bip = (i + p * n + 2) as f64;
                    let ajp = (j + p * n + 1) as f64;
                    expected += aip * bjp + bip * ajp;
                }
                let got = c[i + j * ldc].to_f64().unwrap();
                assert!((got - expected).abs() < 1e-12, "({i},{j}): got {got} expected {expected}");
            }
            for i in n..ldc {
                assert_eq!(c[i + j * ldc].to_f64().unwrap(), 7.0);
            }
        }
    }

    #[test]
    fn mpfr_level3_xpotrf_and_xtrsm_lower_accuracy() {
        use sdpx_arithmetic::Bits256;

        let n = 80usize;
        let rhs = 20usize;
        // Build well-conditioned SPD A = B^T B + n*I (column-major).
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
            Bits256::from_f64(v).unwrap()
        };
        let bmat: Vec<Bits256> = (0..n * n).map(|_| next()).collect();
        let mut a_orig = vec![Bits256::zero(); n * n];
        for j in 0..n {
            for i in j..n {
                let mut acc = Bits256::zero();
                for k in 0..n {
                    acc += bmat[k + i * n] * bmat[k + j * n];
                }
                if i == j {
                    acc += Bits256::from_f64(n as f64).unwrap();
                }
                a_orig[i + j * n] = acc;
                a_orig[j + i * n] = acc;
            }
        }

        // Factorize lower triangle via recursive Level-3 RNS-BLAS path directly (base=32)
        // as well as through `xpotrf` (which dispatches `potrf_lower_dots` for n <= 192).
        let mut a_l = a_orig.clone();
        assert_eq!(potrf_lower_rec(n, &mut a_l, n, 32), 0);
        let mut a_l_api = a_orig.clone();
        let mut info = -1;
        Bits256::xpotrf(b'L', n as i32, &mut a_l_api, n as i32, &mut info);
        assert_eq!(info, 0);
        for j in 0..n {
            for i in j..n {
                let err = (a_l[i + j * n] - a_l_api[i + j * n]).abs().to_f64().unwrap();
                assert!(err < 1e-65, "potrf_lower_rec vs xpotrf mismatch at ({i},{j}): {err:e}");
            }
        }
        // Check ||L L^T - A||_inf < 1e-65.
        let mut max_err = 0.0f64;
        for j in 0..n {
            for i in j..n {
                let mut acc = Bits256::zero();
                for k in 0..=j {
                    acc += a_l[i + k * n] * a_l[j + k * n];
                }
                let err = (acc - a_orig[i + j * n]).abs().to_f64().unwrap();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(max_err < 1e-65, "potrf(L) max_err = {max_err:e}");

        // Factorize upper triangle (transposes through potrf_lower_rec).
        let mut a_u = a_orig.clone();
        info = -1;
        Bits256::xpotrf(b'U', n as i32, &mut a_u, n as i32, &mut info);
        assert_eq!(info, 0);
        for j in 0..n {
            for i in 0..=j {
                let err = (a_u[i + j * n] - a_l[j + i * n]).abs().to_f64().unwrap();
                assert!(err < 1e-68, "potrf(U) mismatch at ({i},{j}): {err:e}");
            }
        }

        // Verify xtrsm_lower for both transpose=false and transpose=true (exercises recursive RNS-BLAS path).
        let rhs_orig: Vec<Bits256> = (0..n * rhs).map(|_| next()).collect();
        for transpose in [false, true] {
            let mut x = rhs_orig.clone();
            Bits256::xtrsm_lower(n, &a_l, &mut x, transpose);
            let mut max_res = 0.0f64;
            for c in 0..rhs {
                for i in 0..n {
                    let mut acc = Bits256::zero();
                    if !transpose {
                        for k in 0..=i {
                            acc += a_l[i + k * n] * x[k + c * n];
                        }
                    } else {
                        for k in i..n {
                            acc += a_l[k + i * n] * x[k + c * n];
                        }
                    }
                    let err = (acc - rhs_orig[i + c * n]).abs().to_f64().unwrap();
                    if err > max_res {
                        max_res = err;
                    }
                }
            }
            assert!(
                max_res < 1e-65,
                "xtrsm_lower(transpose={transpose}) max_res = {max_res:e}"
            );
        }

        // Verify indefinite matrix fails cleanly with info > 0.
        let mut bad = a_orig;
        bad[70 + 70 * n] = Bits256::from_f64(-1.0).unwrap();
        info = 0;
        Bits256::xpotrf(b'L', n as i32, &mut bad, n as i32, &mut info);
        assert!(info > 0, "expected positive info for indefinite matrix, got {info}");
    }

    #[test]
    fn mpfr_fast_givens_tridiagonal_ql_accuracy() {
        use sdpx_arithmetic::Bits256;

        let n = 72usize; // >= 64 triggers row-major qt + Fast Givens path
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
            Bits256::from_f64(v).unwrap()
        };
        let d_orig: Vec<Bits256> = (0..n)
            .map(|i| Bits256::from_f64((i as f64) * 0.1).unwrap() + next())
            .collect();
        let e_orig: Vec<Bits256> = (0..n - 1).map(|_| next()).collect();

        let mut d = d_orig.clone();
        let mut e = vec![Bits256::zero(); n];
        e[..n - 1].copy_from_slice(&e_orig);
        let mut q = vec![Bits256::zero(); n * n];
        for i in 0..n {
            q[i + i * n] = Bits256::one();
        }
        eigen::tridiagonal_ql(&mut d, &mut e, &mut q, n).unwrap();

        // Check orthogonality ||Q^T Q - I||_inf < 1e-65 and reconstruction ||Q diag(d) Q^T - T||_inf < 1e-65.
        let mut max_orth = 0.0f64;
        let mut max_rec = 0.0f64;
        for i in 0..n {
            for j in i..n {
                let mut orth = Bits256::zero();
                let mut rec = Bits256::zero();
                for k in 0..n {
                    orth += q[k + i * n] * q[k + j * n];
                    rec += q[i + k * n] * d[k] * q[j + k * n];
                }
                let eye = if i == j { Bits256::one() } else { Bits256::zero() };
                let oerr = (orth - eye).abs().to_f64().unwrap();
                if oerr > max_orth {
                    max_orth = oerr;
                }
                let tij = if i == j {
                    d_orig[i]
                } else if j == i + 1 {
                    e_orig[i]
                } else {
                    Bits256::zero()
                };
                let rerr = (rec - tij).abs().to_f64().unwrap();
                if rerr > max_rec {
                    max_rec = rerr;
                }
            }
        }
        assert!(max_orth < 1e-65, "Fast Givens orth error = {max_orth:e}");
        assert!(max_rec < 1e-65, "Fast Givens reconstruction error = {max_rec:e}");
    }

    #[test]
    fn mpfr_blocked_level3_xsyevr_accuracy() {
        use sdpx_arithmetic::Bits256;

        let n = 112usize; // >= 96 exercises blocked Level-3 tridiagonalize + WY form_q + Fast Givens FMA
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
            Bits256::from_f64(v).unwrap()
        };
        let mut a_orig = vec![Bits256::zero(); n * n];
        for j in 0..n {
            for i in 0..=j {
                let v = next();
                a_orig[i + j * n] = v;
                a_orig[j + i * n] = v;
            }
        }
        let mut a = a_orig.clone();
        let mut w = vec![Bits256::zero(); n];
        let mut z = vec![Bits256::zero(); n * n];
        let mut isuppz = vec![0i32; 2 * n];
        let mut work_q = [Bits256::zero(); 1];
        let mut iwork_q = [0i32; 1];
        let mut m = 0i32;
        let mut info = -1i32;
        Bits256::xsyevr(
            b'V', b'A', b'U', n as i32, &mut a, n as i32,
            Bits256::zero(), Bits256::zero(), 0, 0, Bits256::zero(),
            &mut m, &mut w, &mut z, n as i32, &mut isuppz,
            &mut work_q, -1, &mut iwork_q, -1, &mut info,
        );
        assert_eq!(info, 0);
        let lwork = work_q[0].to_f64().unwrap() as i32;
        let liwork = iwork_q[0].max(1);
        let mut work = vec![Bits256::zero(); lwork as usize];
        let mut iwork = vec![0i32; liwork as usize];
        Bits256::xsyevr(
            b'V', b'A', b'U', n as i32, &mut a, n as i32,
            Bits256::zero(), Bits256::zero(), 0, 0, Bits256::zero(),
            &mut m, &mut w, &mut z, n as i32, &mut isuppz,
            &mut work, lwork, &mut iwork, liwork, &mut info,
        );
        assert_eq!(info, 0);
        assert_eq!(m as usize, n);

        // Verify orthogonality ||Z^T Z - I||_inf < 1e-65
        let mut max_orth = 0.0f64;
        for j in 0..n {
            for i in 0..=j {
                let d = Bits256::dot_slices(&z[i * n..(i + 1) * n], &z[j * n..(j + 1) * n]);
                let target = if i == j { Bits256::one() } else { Bits256::zero() };
                let err = (d - target).abs().to_f64().unwrap();
                if err > max_orth {
                    max_orth = err;
                }
            }
        }
        assert!(max_orth < 1e-65, "blocked xsyevr max_orth = {max_orth:e}");

        // Verify spectral residual ||A * z_j - w_j * z_j||_inf < 1e-65
        let mut max_res = 0.0f64;
        for j in 0..n {
            let zj = &z[j * n..(j + 1) * n];
            let wj = w[j];
            for i in 0..n {
                let mut acc = Bits256::zero();
                for k in 0..n {
                    acc += a_orig[i + k * n] * zj[k];
                }
                let err = (acc - wj * zj[i]).abs().to_f64().unwrap();
                if err > max_res {
                    max_res = err;
                }
            }
        }
        assert!(max_res < 1e-65, "blocked xsyevr max_res = {max_res:e}");
    }



    #[test]
    fn mpfr_cuppen_dc_tridiagonal_accuracy() {
        fn check<const N: usize>(n: usize, clustered: bool) {
            let mut d = vec![F::<N>::zero(); n];
            let mut e = vec![F::<N>::zero(); n];
            let mut st: u64 = 0x517cc1b727220a95 ^ (n as u64);
            let mut next = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                ((st as i64) as f64) * 1e-19
            };
            for i in 0..n {
                d[i] = if clustered && i % 4 == 1 {
                    d[i - 1]
                } else {
                    F::<N>::from_f64(next() * 2.0).unwrap()
                };
                if i + 1 < n {
                    e[i] = if clustered && i == n / 3 {
                        F::<N>::zero()
                    } else {
                        F::<N>::from_f64(next()).unwrap()
                    };
                }
            }
            let d0 = d.clone();
            let e0 = e.clone();
            let mut q = vec![F::<N>::zero(); n * n];
            dc::tridiagonal_dc_eig(&mut d, &mut e, &mut q, n).expect("DC should succeed");

            // Check ||T Q - Q diag(d)||_max / ||T||_max and ||Q^T Q - I||_max.
            let mut t_norm = F::<N>::zero();
            for i in 0..n {
                t_norm = t_norm.max(d0[i].abs());
                if i + 1 < n {
                    t_norm = t_norm.max(e0[i].abs());
                }
            }
            let mut max_res = F::<N>::zero();
            for j in 0..n {
                let lam = d[j];
                for i in 0..n {
                    let mut tv = d0[i] * q[i + j * n];
                    if i > 0 {
                        tv += e0[i - 1] * q[(i - 1) + j * n];
                    }
                    if i + 1 < n {
                        tv += e0[i] * q[(i + 1) + j * n];
                    }
                    let err = (tv - lam * q[i + j * n]).abs();
                    if err > max_res {
                        max_res = err;
                    }
                }
            }
            let mut max_orth = F::<N>::zero();
            for j in 0..n {
                for i in 0..=j {
                    let dot = F::<N>::dot_slices(&q[i * n..(i + 1) * n], &q[j * n..(j + 1) * n]);
                    let target = if i == j { F::<N>::one() } else { F::<N>::zero() };
                    let err = (dot - target).abs();
                    if err > max_orth {
                        max_orth = err;
                    }
                }
            }
            let tol = F::<N>::epsilon() * F::<N>::from_f64(512.0).unwrap();
            assert!(
                max_res <= tol * t_norm,
                "N={N} n={n} clustered={clustered}: residual {max_res:?} > tol"
            );
            assert!(
                max_orth <= tol,
                "N={N} n={n} clustered={clustered}: orth {max_orth:?} > tol"
            );
        }
        check::<4>(96, false);
        check::<4>(96, true);
        check::<8>(96, false);
        check::<8>(96, true);
    }

}
