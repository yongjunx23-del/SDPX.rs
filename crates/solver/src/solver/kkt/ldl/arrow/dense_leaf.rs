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

#[inline]
pub(super) fn run_on_pool<R: Send>(
    pool: Option<&rayon::ThreadPool>,
    f: impl FnOnce() -> R + Send,
) -> R {
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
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
pub(super) fn ldl_rec<T: FloatT>(
    l: &mut [T],
    ld: usize,
    n: usize,
    first: &[usize],
    sign: &(dyn Fn(usize) -> T + Sync),
    reg: Option<(T, T)>,
    regularize_count: &mut usize,
    ways: usize,
    dinv: &mut [T],
    world: Option<crate::mpi::World>,
    pool: Option<&rayon::ThreadPool>,
) -> Result<(), &'static str> {
    if n <= rec_base::<T>() {
        return run_on_pool(pool, || {
            ldl_dots(l, ld, n, first, sign, reg, regularize_count, ways > 1, dinv)
        });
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
        return run_on_pool(pool, || {
            let (left, right) = l.split_at_mut(c * ld);
            let (d1, d2) = dinv.split_at_mut(c);
            let tail: Vec<usize> = first[c..].iter().map(|&f| f - c).collect();
            let sign2 = |k: usize| sign(c + k);
            let mut count2 = 0;
            // Pass `None` for MPI inside concurrent `rayon::join` branches so two
            // threads never contend on the same communicator.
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
                    None,
                    None,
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
                    None,
                    None,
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
            r1.and(r2)
        });
    }
    let mpi_world = world.filter(|w| w.size() > 1 && n >= 512);
    if mpi_world.is_none() {
        if let Some(p) = pool {
            return p.install(|| {
                ldl_rec(l, ld, n, first, sign, reg, regularize_count, ways, dinv, None, None)
            });
        }
    }
    let (n1, n2) = (n / 2, n - n / 2);
    let (left, right) = l.split_at_mut(n1 * ld);
    let (d1, d2) = dinv.split_at_mut(n1);
    let left_res = ldl_rec(
        left,
        ld,
        n1,
        &first[..n1],
        sign,
        reg,
        regularize_count,
        ways,
        d1,
        mpi_world,
        pool,
    );
    if let Some(w_mpi) = mpi_world {
        if !w_mpi.all_true(left_res.is_ok()) {
            return left_res.and(Err("MPI peer border pivot rejected"));
        }
    } else {
        left_res?;
    }
    // Copy A21 into contiguous `w` and solve W21 = A21·L11⁻ᵀ. Under MPI with
    // `n >= 512`, each rank solves only its `n2 / P` rows (100% independent)
    // and gathers row-major `W21` across ranks on the MPI control thread.
    let low: Vec<usize> = first[n1..].iter().map(|&f| f.min(n1)).collect();
    let mut w = run_on_pool(pool, || zeros(n2 * n1, ways));
    if let Some(w_mpi) = mpi_world {
        let row_ranges = crate::mpi::ranges(n2, w_mpi.size());
        let (r0, rlen) = row_ranges[w_mpi.rank()];
        let mut my_rm = run_on_pool(pool, || zeros(rlen * n1, ways));
        if rlen > 0 {
            run_on_pool(pool, || {
                let mut my_w = zeros(rlen * n1, ways);
                for_columns(&mut my_w, rlen, n1, rlen, ways, |j, column| {
                    column.copy_from_slice(&left[n1 + r0 + j * ld..n1 + r0 + j * ld + rlen]);
                });
                solve_unit_lower_t(
                    rlen,
                    n1,
                    left,
                    ld,
                    &mut my_w,
                    rlen,
                    &low[r0..r0 + rlen],
                    ways,
                );
                let transpose_row = |(r, row_out): (usize, &mut [T])| {
                    for j in 0..n1 {
                        row_out[j] = my_w[r + j * rlen];
                    }
                };
                if ways > 1 && rlen >= 32 {
                    my_rm
                        .par_chunks_exact_mut(n1)
                        .enumerate()
                        .for_each(transpose_row);
                } else {
                    my_rm
                        .chunks_exact_mut(n1)
                        .enumerate()
                        .for_each(transpose_row);
                }
            });
        }
        let elem_ranges: Vec<(usize, usize)> =
            row_ranges.iter().map(|&(o, l)| (o * n1, l * n1)).collect();
        let mut all_rm = run_on_pool(pool, || zeros(n2 * n1, ways));
        w_mpi.gather_slice(&my_rm, &elem_ranges, &mut all_rm);
        drop(my_rm);
        run_on_pool(pool, || {
            for_columns(&mut w, n2, n1, n2, ways, |j, column| {
                for r in 0..n2 {
                    column[r] = all_rm[r * n1 + j];
                }
            });
        });
    } else {
        for_columns(&mut w, n2, n1, n2, ways, |j, column| {
            column.copy_from_slice(&left[n1 + j * ld..n1 + j * ld + n2])
        });
        solve_unit_lower_t(n2, n1, left, ld, &mut w, n2, &low, ways);
    }
    // W21 is now in `w`; write L21 = W21·D1⁻¹ into `left[n1..]`.
    run_on_pool(pool, || {
        for_columns(left, ld, n1, n2, ways, |j, column| {
            let dj = d1[j];
            for (dst, &wj) in column[n1..n1 + n2]
                .iter_mut()
                .zip(&w[j * n2..(j + 1) * n2])
            {
                *dst = wj * dj;
            }
        });
    });
    let l21 = &left[n1..];
    // When all pivots in `d1` share a sign (always true on positive-definite
    // leaves and on 3D Ising's all-negative ZeroCone border), scale `w` in
    // place by `sqrt(|d1[j]|)` so `W21 · D1⁻¹ · W21ᵀ = ± U · Uᵀ` uses a single
    // symmetric operand (half RNS encoding, zero strided `l21` compaction, and
    // column-sharded RNS SYRK under MPI).
    let all_pos = d1.iter().all(|d| *d > T::zero());
    let all_neg = !all_pos && d1.iter().all(|d| *d < T::zero());
    if let Some(w_mpi) = mpi_world {
        // Distributed O(n2² · n1) Schur complement update across all MPI ranks.
        // Fast path (`homogenous && n1 >= 64 && n2 >= 48`): partition upper-triangle
        // columns `b in 0..n2` by `(b + 1)` across ranks and invoke column-sharded
        // `xsyrk_rows_upper_packed_columns_exact` directly on transposed `wt` (`n1 × n2`).
        // This encodes `wt` ONCE per 256-row exponent window (vs 2× per strip across
        // up to 4 strips), has 0% strict-upper waste on trailing ranks, and allocates
        // only the rank's `(n2^2/2)/P` packed output slice.
        let homogenous = w_mpi.all_true(T::IS_MPFR && (all_pos || all_neg));
        if homogenous {
            let scales: Vec<T> = d1.iter().map(|d| d.abs().sqrt()).collect();
            run_on_pool(pool, || {
                for_columns(&mut w, n2, n1, n2, ways, |j, column| {
                    let sj = scales[j];
                    for v in column.iter_mut() {
                        *v *= sj;
                    }
                });
            });
        }
        let add_sign = homogenous && all_neg;
        let mut syrk_done = false;
        if homogenous && n1 >= 64 && n2 >= 48 {
            let col_costs: Vec<u64> = (0..n2).map(|b| (b + 1) as u64).collect();
            let col_ranges = crate::mpi::cost_ranges(&col_costs, w_mpi.size());
            let (b_lo, b_len) = col_ranges[w_mpi.rank()];
            let b_hi = b_lo + b_len;
            let tri = |k: usize| k * (k + 1) / 2;
            let mut tri_ranges = Vec::with_capacity(w_mpi.size());
            let mut off = 0usize;
            for &(lo, len) in &col_ranges {
                let tl = tri(lo + len) - tri(lo);
                tri_ranges.push((off, tl));
                off += tl;
            }
            let my_len = tri_ranges[w_mpi.rank()].1;
            let mut my_tri = run_on_pool(pool, || zeros(my_len, ways));
            let local_ok = run_on_pool(pool, || {
                if b_len == 0 {
                    return true;
                }
                // Column-major `w` (`n2 × n1`) is already row-major `Wᵀ` (`n1 × n2`),
                // so pass `&w` directly without an O(n1·n2) identity copy.
                crate::algebra::with_split_hint(ways, || {
                    T::xsyrk_rows_upper_packed_columns_exact(
                        n2,
                        n1,
                        b_lo..b_hi,
                        &w,
                        &mut my_tri,
                        None,
                    )
                })
            });
            if w_mpi.all_true(local_ok) {
                w = Vec::new();
                let mut all_tri = run_on_pool(pool, || zeros(off, ways));
                w_mpi.gather_slice(&my_tri, &tri_ranges, &mut all_tri);
                drop(my_tri);
                // Cache-blocked lower-triangle update of `right`: process 32 columns
                // of `right` at a time so `all_tri[tri(b) + a0..a1]` streams sequentially.
                const COL_TILE: usize = 32;
                run_on_pool(pool, || {
                    let update_tile = |(ti, cols_slice): (usize, &mut [T])| {
                        let a0 = ti * COL_TILE;
                        let width = (n2 - a0).min(COL_TILE);
                        for b in a0..n2 {
                            let row_base = b * (b + 1) / 2;
                            let end = width.min(b - a0 + 1);
                            let src = &all_tri[row_base + a0..row_base + a0 + end];
                            if add_sign {
                                for (da, &v) in src.iter().enumerate() {
                                    cols_slice[da * ld + n1 + b] += v;
                                }
                            } else {
                                for (da, &v) in src.iter().enumerate() {
                                    cols_slice[da * ld + n1 + b] -= v;
                                }
                            }
                        }
                    };
                    let needed = if n2 == 0 { 0 } else { (n2 - 1) * ld + n1 + n2 };
                    let total_slice = &mut right[..needed];
                    if ways > 1 && n2 >= 2 * COL_TILE {
                        total_slice
                            .par_chunks_mut(COL_TILE * ld)
                            .enumerate()
                            .for_each(update_tile);
                    } else {
                        total_slice
                            .chunks_mut(COL_TILE * ld)
                            .enumerate()
                            .for_each(update_tile);
                    }
                });
                drop(all_tri);
                syrk_done = true;
            }
        }
        if !syrk_done {
            let col_costs: Vec<u64> = (0..n2).map(|a| (n2 - a) as u64).collect();
            let col_ranges = crate::mpi::cost_ranges(&col_costs, w_mpi.size());
            let (a_lo, n_loc) = col_ranges[w_mpi.rank()];
            let tri_len = |lo: usize, len: usize| -> usize {
                if len == 0 {
                    0
                } else {
                    len * (2 * n2 - 2 * lo - len + 1) / 2
                }
            };
            let mut tri_ranges = Vec::with_capacity(w_mpi.size());
            let mut off = 0usize;
            for &(lo, len) in &col_ranges {
                let tl = tri_len(lo, len);
                tri_ranges.push((off, tl));
                off += tl;
            }
            let mut my_tri = Vec::with_capacity(tri_ranges[w_mpi.rank()].1);
            if n_loc > 0 {
                run_on_pool(pool, || {
                    let strip = if n_loc > 384 {
                        n_loc.div_ceil(4).max(256)
                    } else {
                        n_loc
                    };
                    let mut s_off = 0usize;
                    while s_off < n_loc {
                        let w_s = (n_loc - s_off).min(strip);
                        let s_lo = a_lo + s_off;
                        let m_s = n2 - s_lo;
                        let mut a_rows = zeros(m_s * n1, ways);
                        let mut b_cols = zeros(w_s * n1, ways);
                        if homogenous {
                            for_columns(&mut a_rows, m_s, n1, m_s, ways, |j, column| {
                                column.copy_from_slice(&w[s_lo + j * n2..n2 + j * n2]);
                            });
                            for_columns(&mut b_cols, w_s, n1, w_s, ways, |j, column| {
                                column.copy_from_slice(&w[s_lo + j * n2..s_lo + w_s + j * n2]);
                            });
                        } else {
                            for_columns(&mut a_rows, m_s, n1, m_s, ways, |j, column| {
                                column.copy_from_slice(&l21[s_lo + j * ld..n2 + j * ld]);
                            });
                            for_columns(&mut b_cols, w_s, n1, w_s, ways, |j, column| {
                                column.copy_from_slice(&w[s_lo + j * n2..s_lo + w_s + j * n2]);
                            });
                        }
                        let mut prod = zeros(m_s * w_s, ways);
                        exact_product(
                            (b'N', b'T'),
                            (m_s, w_s, n1),
                            (&a_rows, m_s),
                            (&b_cols, w_s),
                            &mut prod,
                            ways,
                        );
                        for da in 0..w_s {
                            let col_slice = &prod[da * m_s..(da + 1) * m_s];
                            my_tri.extend_from_slice(&col_slice[da..m_s]);
                        }
                        s_off += w_s;
                    }
                });
            }
            drop(w);
            let mut all_tri = run_on_pool(pool, || zeros(off, ways));
            w_mpi.gather_slice(&my_tri, &tri_ranges, &mut all_tri);
            drop(my_tri);
            run_on_pool(pool, || {
                for_columns(right, ld, n2, n2, ways, |a, column| {
                    let col_off = a * n2 - a * a.saturating_sub(1) / 2;
                    let src = &all_tri[col_off..col_off + (n2 - a)];
                    if add_sign {
                        for (dst, &v) in column[n1 + a..n1 + n2].iter_mut().zip(src) {
                            *dst += v;
                        }
                    } else {
                        for (dst, &v) in column[n1 + a..n1 + n2].iter_mut().zip(src) {
                            *dst -= v;
                        }
                    }
                });
            });
            drop(all_tri);
        }
    } else if T::IS_MPFR && (all_pos || all_neg) {
        let scales: Vec<T> = d1.iter().map(|d| d.abs().sqrt()).collect();
        for_columns(&mut w, n2, n1, n2, ways, |j, column| {
            let sj = scales[j];
            for v in column.iter_mut() {
                *v *= sj;
            }
        });
        let mut done = false;
        if n1 >= 64 && n2 >= 48 {
            let mut gram = zeros(n2 * n2, ways);
            if crate::algebra::with_split_hint(ways, || {
                T::xsyrk_rows_upper_exact(n2, n1, &w, &mut gram, None)
            }) {
                for_columns(right, ld, n2, n2, ways, |a, column| {
                    if all_pos {
                        for b in a..n2 {
                            column[n1 + b] -= gram[a + b * n2];
                        }
                    } else {
                        for b in a..n2 {
                            column[n1 + b] += gram[a + b * n2];
                        }
                    }
                });
                done = true;
            }
        }
        if !done {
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
                    &w,
                    n2,
                    &mut packed,
                    None,
                    None,
                )
            });
            if upper {
                for_columns(right, ld, n2, n2, ways, |a, column| {
                    if all_pos {
                        for b in a..n2 {
                            column[n1 + b] -= packed[b * (b + 1) / 2 + a];
                        }
                    } else {
                        for b in a..n2 {
                            column[n1 + b] += packed[b * (b + 1) / 2 + a];
                        }
                    }
                });
            } else {
                let mut s = zeros(n2 * n2, ways);
                exact_product((b'N', b'T'), (n2, n2, n1), (&w, n2), (&w, n2), &mut s, ways);
                for_columns(right, ld, n2, n2, ways, |a, column| {
                    if all_pos {
                        for b in a..n2 {
                            column[n1 + b] -= s[a + b * n2];
                        }
                    } else {
                        for b in a..n2 {
                            column[n1 + b] += s[a + b * n2];
                        }
                    }
                });
            }
        }
        drop(w);
    } else {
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
    }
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
        mpi_world,
        pool,
    )
}

/// X·Lᵀ = B for X (`m × n`, overwriting B with leading dimension `ldb`), L
/// unit lower of order `n` (its diagonal is not read): recursive halves of L
/// with one exact product update between them; up to `REC_BASE` columns,
/// rows of B solve independently by exact dots from their first nonzero
/// column (`low`, at most `n`: the skipped entries stay exact zeros).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_unit_lower_t<T: FloatT>(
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
pub(super) fn exact_product<T: FloatT>(
    (ta, tb): (u8, u8),
    (m, n, k): (usize, usize, usize),
    (a, lda): (&[T], usize),
    (b, ldb): (&[T], usize),
    c: &mut [T],
    ways: usize,
) {
    exact_product_beta((ta, tb), (m, n, k), (a, lda), (b, ldb), T::zero(), c, ways);
}

pub(super) fn exact_product_add<T: FloatT>(
    (ta, tb): (u8, u8),
    (m, n, k): (usize, usize, usize),
    (a, lda): (&[T], usize),
    (b, ldb): (&[T], usize),
    c: &mut [T],
    ways: usize,
) {
    exact_product_beta((ta, tb), (m, n, k), (a, lda), (b, ldb), T::one(), c, ways);
}

fn exact_product_beta<T: FloatT>(
    (ta, tb): (u8, u8),
    (m, n, k): (usize, usize, usize),
    (a, lda): (&[T], usize),
    (b, ldb): (&[T], usize),
    beta: T,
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
            beta,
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

    /// Construct a zero-allocation factor descriptor whose buffers are populated
    /// lazily by [`Self::ensure_storage`] only on the owning MPI rank.
    pub(super) fn empty(n: usize, back: usize) -> Self {
        Self {
            n,
            l: Vec::new(),
            dinv: Vec::new(),
            back,
            first: Vec::new(),
        }
    }

    pub(super) fn ensure_storage(&mut self, pool: Option<&rayon::ThreadPool>) {
        let len = self.n * self.n;
        if self.l.len() != len {
            self.l = pool
                .and_then(|p| crate::algebra::scratch::spread_vec(len, |_| T::zero(), p))
                .unwrap_or_else(|| vec![T::zero(); len]);
        }
        if self.dinv.len() != self.n {
            self.dinv.resize(self.n, T::zero());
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

    /// Finish L below a factored sub-panel. Each task owns a strip across
    /// all panel columns, so it needs no per-pivot barrier. Keep both the
    /// multiplication and the FMA order identical to the serial loop.
    fn solve_panel_tail(&mut self, start: usize, end: usize, pivots: &[f64]) {
        const ROWS: usize = 256;
        let n = self.n;
        let width = end - start;
        let mut strips: Vec<Vec<&mut [T]>> = (0..(n - end).div_ceil(ROWS))
            .map(|_| Vec::with_capacity(width))
            .collect();
        let mut upper = vec![T::zero(); width * width];
        for (k, col) in self.l[start * n..end * n].chunks_exact_mut(n).enumerate() {
            let dk = T::from_f64(pivots[k]).unwrap();
            for j in k + 1..width {
                upper[k * width + j] = col[start + j] * dk;
            }
            for (strip, rows) in strips.iter_mut().zip(col[end..].chunks_mut(ROWS)) {
                strip.push(rows);
            }
        }
        let inv = &self.dinv[start..end];
        strips.into_par_iter().for_each(|mut strip| {
            for k in 0..width {
                let (done, rest) = strip.split_at_mut(k + 1);
                let src = &mut done[k];
                for y in src.iter_mut() {
                    *y *= inv[k];
                }
                for (dst, &v) in rest.iter_mut().zip(&upper[k * width + k + 1..]) {
                    for (x, &y) in dst.iter_mut().zip(src.iter()) {
                        *x = crate::algebra::fast_fma(-y, v, *x);
                    }
                }
            }
        });
    }

    /// Binary64 BLAS-3 two-level panel LDLᵀ factorization: factors outer panels
    /// of `OUTER = 256` columns (for `n >= 4096`, else `64`) using `SUB = 32`
    /// inner sub-panels + parallel BLAS-3 intra-panel updates, then applies the
    /// trailing rank-`b` Schur update via fixed `SLAB = 128`-column slabs.
    /// Compared to a 64-wide single-level panel, `OUTER = 256` cuts DRAM passes
    /// over the trailing matrix by 4×, while native `blas::dgemm` delivers full
    /// AVX2/NEON throughput on large slabs and `gemm_f64_ab` avoids BLAS buffer
    /// lock contention on tiny trailing slabs (`≤ 64³`). Both serial and `split`
    /// modes execute the exact same slabs, preserving bitwise thread invariance.
    fn factor_panels_f64(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        if T::IS_MPFR {
            unreachable!("factor_panels_f64 is binary64-only");
        }
        debug_assert!(std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>());
        const SUB: usize = 32;
        let n = self.n;
        // Matrices < 4096 fit inside L3 cache (~128 MiB) and benefit from finer
        // 64-column slabs for 16-64 core parallelism; larger leaves (>= 4096)
        // exceed L3 and use 256-wide outer panels + 128-column slabs to cut DRAM
        // passes by 4×.
        let (outer_panel, slab_w) = if n >= 4096 { (256, 128) } else { (64, 64) };
        let run_gemm = |rows: usize,
                        cb: usize,
                        k: usize,
                        a: &[f64],
                        lda: usize,
                        b: &[f64],
                        ldb: usize,
                        c: &mut [f64],
                        ldc: usize| {
            // Native BLAS (`dgemm`) wins decisively on medium/large slabs;
            // only tiny trailing slabs (<= 64³) contend on OpenBLAS's lock.
            // Use the same arithmetic kernel in both scheduling modes.
            let use_micro = !cfg!(target_os = "macos")
                && (rows as u128) * (cb as u128) * (k as u128) <= (64u128 * 64 * 64);
            if use_micro {
                crate::algebra::gemm_f64_ab(
                    b'N', b'T', rows, cb, k, -1.0, a, lda, b, ldb, 1.0, c, ldc,
                );
            } else {
                unsafe {
                    blas::dgemm(
                        b'N',
                        b'T',
                        rows as i32,
                        cb as i32,
                        k as i32,
                        -1.0,
                        a,
                        lda as i32,
                        b,
                        ldb as i32,
                        1.0,
                        c,
                        ldc as i32,
                    );
                }
            }
        };
        let mut d = vec![0.0f64; n];
        crate::algebra::scratch::with_scratch(|(w, w_sub): &mut (Vec<f64>, Vec<f64>)| {
            let mut p = 0;
            while p < n {
                let pe = (p + outer_panel).min(n);
                // Factor columns [p..pe] in `SUB`-wide sub-panels with BLAS-3
                // intra-panel updates so large outer panels stay Level-3 bound.
                let mut q0 = p;
                while q0 < pe {
                    let q1 = (q0 + SUB).min(pe);
                    // Only the diagonal tile depends on the next pivot. The
                    // rows below it are independent triangular solves.
                    let last = if split && n - q1 > 1024 { q1 } else { n };
                    for k in q0..q1 {
                        let s = T::from_i8(signs[if signs.len() == 1 { 0 } else { k }]).unwrap();
                        let dk = Self::pivot(self.l[k + k * n], s, reg, regularize_count)?;
                        d[k] = dk.to_f64().unwrap();
                        self.dinv[k] = T::one() / dk;
                        self.l[k + k * n] = T::one();
                        for i in k + 1..last {
                            self.l[i + k * n] *= self.dinv[k];
                        }
                        for j in k + 1..q1 {
                            let v = self.l[j + k * n] * dk;
                            for i in j..last {
                                self.l[i + j * n] = crate::algebra::fast_fma(
                                    -self.l[i + k * n],
                                    v,
                                    self.l[i + j * n],
                                );
                            }
                        }
                    }
                    if last < n {
                        self.solve_panel_tail(q0, q1, &d[q0..q1]);
                    }
                    if q1 < pe {
                        let sb = q1 - q0;
                        let srem = pe - q1;
                        let rows = n - q1;
                        // SAFETY: checked `T == f64`.
                        let l_f64 = unsafe {
                            std::slice::from_raw_parts_mut(self.l.as_mut_ptr().cast::<f64>(), n * n)
                        };
                        let (l_head, l_rest) = l_f64.split_at_mut(q1 * n);
                        let sub_panel = &l_head[q0 * n..];
                        w_sub.resize(srem * sb, 0.0);
                        for q in 0..sb {
                            let dk = d[q0 + q];
                            let pcol = &sub_panel[q * n + q1..q * n + pe];
                            let wcol = &mut w_sub[q * srem..(q + 1) * srem];
                            for (dst, &src) in wcol.iter_mut().zip(pcol) {
                                *dst = src * dk;
                            }
                        }
                        let w_sub_ref = &w_sub[..srem * sb];
                        let update_sub = |(s, chunk): (usize, &mut [f64])| {
                            let c0 = s * SUB;
                            let j0 = q1 + c0;
                            let cb = chunk.len() / n;
                            let rows_c = n - j0;
                            run_gemm(
                                rows_c,
                                cb,
                                sb,
                                &sub_panel[j0..],
                                n,
                                &w_sub_ref[c0..],
                                srem,
                                &mut chunk[j0..],
                                n,
                            );
                        };
                        let panel_tail = &mut l_rest[..srem * n];
                        if split && srem > SUB && rows >= 512 {
                            panel_tail
                                .par_chunks_mut(SUB * n)
                                .enumerate()
                                .for_each(update_sub);
                        } else {
                            panel_tail
                                .chunks_mut(SUB * n)
                                .enumerate()
                                .for_each(update_sub);
                        }
                    }
                    q0 = q1;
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
                    let scale_w = |(q, wcol): (usize, &mut [f64])| {
                        let dk = d[p + q];
                        let pcol = &panel[q * n + pe..q * n + n];
                        for (dst, &src) in wcol.iter_mut().zip(pcol) {
                            *dst = src * dk;
                        }
                    };
                    if split && rem > 1024 {
                        w[..rem * b]
                            .par_chunks_mut(rem)
                            .enumerate()
                            .for_each(scale_w);
                    } else {
                        w[..rem * b].chunks_mut(rem).enumerate().for_each(scale_w);
                    }
                    let w_ref = &w[..rem * b];
                    let update_slab = |(s, slab): (usize, &mut [f64])| {
                        let j0 = pe + s * slab_w;
                        let cb = slab.len() / n;
                        let rows = n - j0;
                        run_gemm(
                            rows,
                            cb,
                            b,
                            &panel[j0..],
                            n,
                            &w_ref[j0 - pe..],
                            rem,
                            &mut slab[j0..],
                            n,
                        );
                    };
                    if split && rem > slab_w {
                        tail.par_chunks_mut(slab_w * n)
                            .enumerate()
                            .for_each(update_slab);
                    } else {
                        tail.chunks_mut(slab_w * n)
                            .enumerate()
                            .for_each(update_slab);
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
        self.factor_loaded_mpi(a, signs, reg, regularize_count, split, None, None, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn factor_loaded_mpi(
        &mut self,
        a: Option<&[T]>,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
        world: Option<crate::mpi::World>,
        pool: Option<&rayon::ThreadPool>,
        exact_dots_only: bool,
    ) -> Result<(), &'static str> {
        match pool {
            Some(p) => p.install(|| self.envelope(split)),
            None => self.envelope(split),
        }
        if T::IS_MPFR {
            let n = self.n;
            if !exact_dots_only && n >= rec_factor_min::<T>() {
                // One rounding per level can cancel a pivot to an exact zero
                // that exact dots keep nonzero (BFSS L13 t5 r2.368 max,
                // iteration 85: the trunk fell back to serial QDLDL). Such a
                // leaf refactors by exact dots.
                let diagonal: Vec<T> = match a {
                    Some(_) => Vec::new(),
                    None => self.l.iter().step_by(n + 1).copied().collect(),
                };
                let mut count = 0;
                let rec_ok = self
                    .factor_rec_mpi(signs, reg, &mut count, split, world, pool)
                    .is_ok();
                let rec_ok = match world {
                    Some(w) => w.all_true(rec_ok),
                    None => rec_ok,
                };
                if rec_ok {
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
            return match pool {
                Some(p) => p.install(|| self.factor_dots(signs, reg, regularize_count, split)),
                None => self.factor_dots(signs, reg, regularize_count, split),
            };
        }
        match pool {
            Some(p) => p.install(|| self.factor_signed_loaded(signs, reg, regularize_count, split)),
            None => self.factor_signed_loaded(signs, reg, regularize_count, split),
        }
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
    /// `world`: optional MPI world for distributed border factorization.
    #[cfg(test)]
    pub(super) fn factor_rec(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
    ) -> Result<(), &'static str> {
        self.factor_rec_mpi(signs, reg, regularize_count, split, None, None)
    }

    pub(super) fn factor_rec_mpi(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
        world: Option<crate::mpi::World>,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<(), &'static str> {
        let n = self.n;
        let sign = |k: usize| T::from_i8(signs[if signs.len() == 1 { 0 } else { k }]).unwrap();
        let ways = if split {
            pool.map_or_else(
                crate::algebra::active_pool_threads,
                |p| p.current_num_threads().max(1),
            )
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
            world,
            pool,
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
        // Binary64 large-leaf fast path: block=256 cuts Rayon barriers by 8–16×
        // and runs contiguous SIMD FMA AXPY over 256-row chunks (cols = 1 or 2).
        if !T::IS_MPFR
            && (cols == 1 || cols == 2)
            && n >= 512
            && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
        {
            // SAFETY: checked `T == f64`.
            let l_f64 = unsafe { std::slice::from_raw_parts(self.l.as_ptr().cast::<f64>(), n * n) };
            let x_f64 =
                unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<f64>(), n * cols) };
            const B: usize = 256;
            if cols == 1 {
                let mut r0 = 0;
                while r0 < n {
                    let r1 = (r0 + B).min(n);
                    for k in r0..r1 {
                        let neg_xk = -x_f64[k];
                        let l_col = &l_f64[k + 1 + k * n..r1 + k * n];
                        for (v, &lk) in x_f64[k + 1..r1].iter_mut().zip(l_col) {
                            *v = lk.mul_add(neg_xk, *v);
                        }
                    }
                    if r1 < n {
                        let (head, tail) = x_f64.split_at_mut(r1);
                        let done = &head[r0..r1];
                        tail.par_chunks_mut(B).enumerate().for_each(|(p, rows)| {
                            let i_start = r1 + p * B;
                            let nrows = rows.len();
                            let mut off = 0;
                            let len = done.len();
                            while off + 4 <= len {
                                let k = r0 + off;
                                let (x0, x1, x2, x3) =
                                    (-done[off], -done[off + 1], -done[off + 2], -done[off + 3]);
                                let l0 = &l_f64[i_start + k * n..i_start + nrows + k * n];
                                let l1 =
                                    &l_f64[i_start + (k + 1) * n..i_start + nrows + (k + 1) * n];
                                let l2 =
                                    &l_f64[i_start + (k + 2) * n..i_start + nrows + (k + 2) * n];
                                let l3 =
                                    &l_f64[i_start + (k + 3) * n..i_start + nrows + (k + 3) * n];
                                for i in 0..nrows {
                                    let mut v = rows[i];
                                    v = l0[i].mul_add(x0, v);
                                    v = l1[i].mul_add(x1, v);
                                    v = l2[i].mul_add(x2, v);
                                    v = l3[i].mul_add(x3, v);
                                    rows[i] = v;
                                }
                                off += 4;
                            }
                            while off < len {
                                let neg_xk = -done[off];
                                let k = r0 + off;
                                let l_col = &l_f64[i_start + k * n..i_start + nrows + k * n];
                                for (v, &lk) in rows.iter_mut().zip(l_col) {
                                    *v = lk.mul_add(neg_xk, *v);
                                }
                                off += 1;
                            }
                        });
                    }
                    r0 = r1;
                }
            } else {
                let mut r0 = 0;
                while r0 < n {
                    let r1 = (r0 + B).min(n);
                    for k in r0..r1 {
                        let (x0, x1) = (x_f64[2 * k], x_f64[2 * k + 1]);
                        let l_col = &l_f64[k + 1 + k * n..r1 + k * n];
                        for (row, &lk) in x_f64[2 * (k + 1)..2 * r1].chunks_exact_mut(2).zip(l_col) {
                            let nl = -lk;
                            row[0] = crate::algebra::fast_fma(nl, x0, row[0]);
                            row[1] = crate::algebra::fast_fma(nl, x1, row[1]);
                        }
                    }
                    if r1 < n {
                        let (head, tail) = x_f64.split_at_mut(2 * r1);
                        let done = &head[2 * r0..2 * r1];
                        tail.par_chunks_mut(2 * B).enumerate().for_each(|(p, rows)| {
                            let i_start = r1 + p * B;
                            let nrows = rows.len() / 2;
                            let len = r1 - r0;
                            let mut off = 0;
                            while off + 2 <= len {
                                let k = r0 + off;
                                let (a0, a1) = (done[2 * off], done[2 * off + 1]);
                                let (b0, b1) = (done[2 * off + 2], done[2 * off + 3]);
                                let l0 = &l_f64[i_start + k * n..i_start + nrows + k * n];
                                let l1 =
                                    &l_f64[i_start + (k + 1) * n..i_start + nrows + (k + 1) * n];
                                for i in 0..nrows {
                                    let (nl0, nl1) = (-l0[i], -l1[i]);
                                    rows[2 * i] = crate::algebra::fast_fma(
                                        nl1,
                                        b0,
                                        crate::algebra::fast_fma(nl0, a0, rows[2 * i]),
                                    );
                                    rows[2 * i + 1] = crate::algebra::fast_fma(
                                        nl1,
                                        b1,
                                        crate::algebra::fast_fma(nl0, a1, rows[2 * i + 1]),
                                    );
                                }
                                off += 2;
                            }
                            if off < len {
                                let k = r0 + off;
                                let (a0, a1) = (done[2 * off], done[2 * off + 1]);
                                let l0 = &l_f64[i_start + k * n..i_start + nrows + k * n];
                                for i in 0..nrows {
                                    let nl = -l0[i];
                                    rows[2 * i] = crate::algebra::fast_fma(nl, a0, rows[2 * i]);
                                    rows[2 * i + 1] =
                                        crate::algebra::fast_fma(nl, a1, rows[2 * i + 1]);
                                }
                            }
                        });
                    }
                    r0 = r1;
                }
            }
            return;
        }
        let block_mpfr = if T::IS_MPFR { block.max(64) } else { block };
        let mut r0 = 0;
        while r0 < n {
            let r1 = (r0 + block_mpfr).min(n);
            // Column-outer loop reads `self.l[i + k * n]` at unit stride while
            // updating every row `i` in the exact ascending `k` order (bitwise
            // identical to serial `forward` / `forward_many`).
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
            let rows_per = (block_mpfr / 2).max(1);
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
        // Unlike factorization, each split reuses the same factor across
        // an entire RHS panel. The narrower base pays on wide products.
        let base = if T::precision_bits() >= 1024 {
            32
        } else {
            rec_base::<T>()
        };
        if r1 - r0 <= base {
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
        // Binary64 large-leaf fast path: block=256 cuts Rayon barriers by 16×
        // (1,316 -> 82 on n=21k) and computes 4-way unrolled SIMD FMA dot
        // products over contiguous column-major slices of `self.l` (cols = 1 or 2).
        if !T::IS_MPFR
            && (cols == 1 || cols == 2)
            && n >= 512
            && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
        {
            // SAFETY: checked `T == f64`.
            let l_f64 = unsafe { std::slice::from_raw_parts(self.l.as_ptr().cast::<f64>(), n * n) };
            let x_f64 =
                unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<f64>(), n * cols) };
            const B: usize = 256;
            if cols == 1 {
                let mut r1 = n;
                while r1 > 0 {
                    let r0 = r1.saturating_sub(B);
                    for i in (r0..r1).rev() {
                        let mut sum = 0.0f64;
                        let col = &l_f64[i + 1 + i * n..r1 + i * n];
                        for (&lk, &xk) in col.iter().zip(&x_f64[i + 1..r1]) {
                            sum = lk.mul_add(xk, sum);
                        }
                        x_f64[i] -= sum;
                    }
                    if r0 > 0 {
                        let (head, tail) = x_f64.split_at_mut(r0);
                        let done = &tail[..r1 - r0];
                        head.par_chunks_mut(B).enumerate().for_each(|(p, rows)| {
                            let i_base = p * B;
                            let len = done.len();
                            let rem = (len / 4) * 4;
                            for (j, v) in rows.iter_mut().enumerate() {
                                let i = i_base + j;
                                let col = &l_f64[r0 + i * n..r1 + i * n];
                                let (mut s0, mut s1, mut s2, mut s3) =
                                    (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                                let mut t = 0;
                                while t < rem {
                                    s0 = col[t].mul_add(done[t], s0);
                                    s1 = col[t + 1].mul_add(done[t + 1], s1);
                                    s2 = col[t + 2].mul_add(done[t + 2], s2);
                                    s3 = col[t + 3].mul_add(done[t + 3], s3);
                                    t += 4;
                                }
                                let mut sum = (s0 + s1) + (s2 + s3);
                                while t < len {
                                    sum = col[t].mul_add(done[t], sum);
                                    t += 1;
                                }
                                *v -= sum;
                            }
                        });
                    }
                    r1 = r0;
                }
            } else {
                // Preserve exact `self.back` block boundaries and `fast_fma`
                // semantics so every row sums its terms identically to `backward_many`.
                let block = self.back;
                let rows_per = (block / 2).max(1);
                let mut r1 = n;
                while r1 > 0 {
                    let r0 = r1.saturating_sub(block);
                    for i in (r0..r1).rev() {
                        let (mut sum0, mut sum1) = (x_f64[2 * i], x_f64[2 * i + 1]);
                        let col = &l_f64[i + 1 + i * n..r1 + i * n];
                        for (&lk, xk) in col.iter().zip(x_f64[2 * (i + 1)..2 * r1].chunks_exact(2)) {
                            let nl = -lk;
                            sum0 = crate::algebra::fast_fma(nl, xk[0], sum0);
                            sum1 = crate::algebra::fast_fma(nl, xk[1], sum1);
                        }
                        x_f64[2 * i] = sum0;
                        x_f64[2 * i + 1] = sum1;
                    }
                    if r0 > 0 {
                        let (head, tail) = x_f64.split_at_mut(2 * r0);
                        let done = &tail[..2 * (r1 - r0)];
                        head.par_chunks_mut(2 * rows_per).enumerate().for_each(|(p, rows)| {
                            let i_base = p * rows_per;
                            let len = r1 - r0;
                            let rem = (len / 2) * 2;
                            for (j, row) in rows.chunks_exact_mut(2).enumerate() {
                                let i = i_base + j;
                                let col = &l_f64[r0 + i * n..r1 + i * n];
                                let (mut s0, mut s1) = (row[0], row[1]);
                                let mut t = 0;
                                while t < rem {
                                    let (nl0, nl1) = (-col[t], -col[t + 1]);
                                    s0 = crate::algebra::fast_fma(nl0, done[2 * t], s0);
                                    s1 = crate::algebra::fast_fma(nl0, done[2 * t + 1], s1);
                                    s0 = crate::algebra::fast_fma(nl1, done[2 * t + 2], s0);
                                    s1 = crate::algebra::fast_fma(nl1, done[2 * t + 3], s1);
                                    t += 2;
                                }
                                if t < len {
                                    let nl = -col[t];
                                    s0 = crate::algebra::fast_fma(nl, done[2 * t], s0);
                                    s1 = crate::algebra::fast_fma(nl, done[2 * t + 1], s1);
                                }
                                row[0] = s0;
                                row[1] = s1;
                            }
                        });
                    }
                    r1 = r0;
                }
            }
            return;
        }
        let block = self.back;
        let mut r1 = n;
        let mut done_cols: Vec<T> = Vec::new();
        while r1 > 0 {
            let r0 = r1.saturating_sub(block);
            if T::IS_MPFR {
                for i in (r0..r1).rev() {
                    if i + 1 < r1 {
                        let column = &self.l[i + 1 + i * n..r1 + i * n];
                        if cols == 1 {
                            x[i] -= T::dot_slices(column, &x[i + 1..r1]);
                        } else if cols == 2 {
                            let (d0, d1) = T::dot_fma_pair(
                                column.iter().enumerate().map(|(off, lk)| {
                                    let idx = (i + 1 + off) * 2;
                                    (lk, &x[idx], &x[idx + 1])
                                }),
                            );
                            x[2 * i] -= d0;
                            x[2 * i + 1] -= d1;
                        } else {
                            for c in 0..cols {
                                x[i * cols + c] -= T::dot_fma(
                                    column
                                        .iter()
                                        .enumerate()
                                        .map(|(off, lk)| (lk, &x[(i + 1 + off) * cols + c])),
                                );
                            }
                        }
                    }
                }
            } else {
                for i in (r0..r1).rev() {
                    for k in i + 1..r1 {
                        let l = -self.l[k + i * n];
                        for c in 0..cols {
                            x[i * cols + c] =
                                crate::algebra::fast_fma(l, x[k * cols + c], x[i * cols + c]);
                        }
                    }
                }
            }
            let (head, tail) = x.split_at_mut(r0 * cols);
            let blen = r1 - r0;
            let done = &tail[..blen * cols];
            let rows_per = (block / 2).max(1);
            if T::IS_MPFR {
                if cols == 2 {
                    head.par_chunks_mut(rows_per * 2)
                        .enumerate()
                        .for_each(|(p, rows)| {
                            for (j, row) in rows.chunks_exact_mut(2).enumerate() {
                                let i = p * rows_per + j;
                                let column = &self.l[r0 + i * n..r1 + i * n];
                                let (d0, d1) = T::dot_fma_pair(
                                    column.iter().zip(done.chunks_exact(2)).map(|(lk, xk)| {
                                        (lk, &xk[0], &xk[1])
                                    }),
                                );
                                row[0] -= d0;
                                row[1] -= d1;
                            }
                        });
                } else {
                    // Pack `done` into `cols` contiguous slices so each row update
                    // uses exact Karatsuba/ADX `dot_slices` instead of scalar FMAs.
                    if cols > 1 {
                        done_cols.resize(cols * blen, T::zero());
                        for k in 0..blen {
                            for c in 0..cols {
                                done_cols[c * blen + k] = done[k * cols + c];
                            }
                        }
                    }
                    let done_ref = if cols == 1 { done } else { &done_cols[..cols * blen] };
                    head.par_chunks_mut(rows_per * cols)
                        .enumerate()
                        .for_each(|(p, rows)| {
                            for (j, row) in rows.chunks_mut(cols).enumerate() {
                                let i = p * rows_per + j;
                                let column = &self.l[r0 + i * n..r1 + i * n];
                                for (c, v) in row.iter_mut().enumerate() {
                                    *v -= T::dot_slices(column, &done_ref[c * blen..(c + 1) * blen]);
                                }
                            }
                        });
                }
            } else {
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
            }
            r1 = r0;
        }
    }

    /// Backward sweep in the `back` order.
    pub(super) fn backward(&self, x: &mut [T]) {
        let n = self.n;
        if T::IS_MPFR {
            for i in (0..n).rev() {
                let mut r1 = n;
                while r1 > i + 1 {
                    let r0 = r1.saturating_sub(self.back);
                    let k0 = r0.max(i + 1);
                    x[i] -= T::dot_slices(&self.l[k0 + i * n..r1 + i * n], &x[k0..r1]);
                    r1 = r0;
                }
            }
            return;
        }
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
        if T::IS_MPFR {
            for i in (0..n).rev() {
                let mut r1 = n;
                while r1 > i + 1 {
                    let r0 = r1.saturating_sub(self.back);
                    let k0 = r0.max(i + 1);
                    let column = &self.l[k0 + i * n..r1 + i * n];
                    for c in 0..cols {
                        x[i * cols + c] -= T::dot_fma(
                            column
                                .iter()
                                .enumerate()
                                .map(|(off, lk)| (lk, &x[(k0 + off) * cols + c])),
                        );
                    }
                    r1 = r0;
                }
            }
            return;
        }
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
