//! Exact RNS congruence, diagonal congruence, and quadratic/bilinear forms.

use super::*;

// A sufficient exact two-index cover: the only nonzero diagonals select it.
// Verify the whole logical matrix, including symmetry, without reading padding.
pub(super) fn two_cover<const N: usize>(x: View<'_, N>) -> Option<[usize; 2]> {
    let mut cover = [0; 2];
    let mut count = 0;
    for i in 0..x.rows {
        if !x.data[i + i * x.ld].is_zero() {
            if count == 2 { return None; }
            cover[count] = i;
            count += 1;
        }
    }
    if count != 2 { return None; }
    for j in 0..x.cols {
        for i in 0..=j {
            let v = &x.data[i + j * x.ld];
            if *v != x.data[j + i * x.ld]
                || (!cover.contains(&i) && !cover.contains(&j) && !v.is_zero())
            {
                return None;
            }
        }
    }
    Some(cover)
}

// Balanced modular division by two, exact for odd p and integer |r| < p/2.
pub(super) fn half_residue(r: f64, p: f64) -> f64 {
    (if (r as i64) & 1 == 0 { r } else if r < 0.0 { r + p } else { r - p }) * 0.5
}

// X = E B + Bᵀ Eᵀ, with B's cover intersection halved modulo p.
// x holds the two selected raw residue rows as a 2 × m matrix.
// V = op(A) Bᵀ and W = U Vᵀ, U = op(A) E; C = W + Wᵀ.
// The caller guarantees m == k >= 8: B/U/V use 6m entries of the old
// m*min(m,16) panel, and W uses the old k*m intermediate. Both products
// and their paired output have <= k terms, within the original Plan bound.
#[allow(clippy::too_many_arguments)]
pub(super) fn two_cover_product(
    ta: u8, m: usize, a: &[f64], lda: usize, x: &[f64],
    cover: [usize; 2], p: f64, pinv: f64,
    w: &mut [f64], panel: &mut [f64], out: &mut [f64],
) {
    let (b, rest) = panel.split_at_mut(2 * m);
    let (u, rest) = rest.split_at_mut(2 * m);
    let v = &mut rest[..2 * m];
    for j in 0..m {
        for c in 0..2 {
            let r = x[c + j * 2];
            b[c + j * 2] = if cover.contains(&j) { half_residue(r, p) } else { r };
            u[j + c * m] = if ta.to_ascii_uppercase() == b'N' {
                a[j + cover[c] * lda]
            } else {
                a[cover[c] + j * lda]
            };
        }
    }
    int_gemm(ta, b'T', m, 2, m, a, lda, b, 2, v, m);
    reduce_slice(v, p, pinv);
    int_gemm(b'N', b'T', m, m, 2, u, m, v, m, w, m);
    let mut at = 0;
    for j in 0..m {
        for i in 0..=j {
            out[at] = w[i + j * m] + w[j + i * m];
            at += 1;
        }
    }
    reduce_slice(&mut out[..at], p, pinv);
}

/// Correctly rounded `op(A)·X·op(A)ᵀ` (`m × m`) for a `k × k` matrix `X`,
/// written as `out[i + j·m]`. The intermediate `X·op(A)ᵀ` stays exact in
/// residues, so every output is the exact congruence rounded once — never
/// less accurate than two rounded products. `upper_only` as in [`gemm`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn congruence<const N: usize>(
    ta: u8,
    m: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    x: &[F<N>],
    ldx: usize,
    upper_only: bool,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
    cache_a: Option<&mut ResidueCache>,
) -> bool {
    let ta_n = ta.to_ascii_uppercase() == b'N';
    let av = View {
        data: a,
        rows: if ta_n { m } else { k },
        cols: if ta_n { k } else { m },
        ld: lda,
    };
    let xv = View {
        data: x,
        rows: k,
        cols: k,
        ld: ldx,
    };
    let scan = split_plan(pool, (m * k * (m + k)) as u128 * STREAM_GROUP as u128);
    let (Some((lo_a, hi_a)), Some((lo_x, hi_x))) =
        (av.exponent_range_split(&scan), xv.exponent_range_split(&scan))
    else {
        return false;
    };
    if lo_a == i64::MAX || lo_x == i64::MAX {
        for j in 0..m {
            for i in 0..if upper_only { j + 1 } else { m } {
                out[i + j * m] = F::zero();
            }
        }
        return true;
    }
    let (da_raw, dx_raw) = (hi_a - lo_a, hi_x - lo_x);
    if da_raw > MAX_SPREAD || dx_raw > MAX_SPREAD {
        return false;
    }
    let drop_bits = rns_drop_bits::<N>();
    let (lo_a, lo_x) = (lo_a + drop_bits, lo_x + drop_bits);
    let (da, dx) = (da_raw - drop_bits, dx_raw - drop_bits);
    // |C| <= k²·2^(2(P+da))·2^(P+dx), with the same 4|C| CRT margin.
    let p_bits = F::<N>::PRECISION_BITS as f64;
    let log_k = (k.max(1) as f64).log2();
    let needed = 3.0 * p_bits + (2 * da + dx) as f64 + 2.0 * log_k + 3.0;
    let Some(plan) = Plan::new(k, needed) else {
        return false;
    };
    if plan.k_chunk < k {
        return false;
    }
    let (len_a, len_x) = (av.len(), xv.len());
    let outputs = if upper_only { m * (m + 1) / 2 } else { m * m };
    let tb = if ta_n { b'T' } else { b'N' };
    let work = (m * k * (m + k)) as u128 * plan.count() as u128;
    let split = if work < 8 * WAY_WORK {
        Split::Serial
    } else {
        split_plan(pool, work)
    };
    // Prime groups split across primes (not output columns), so smaller blocks
    // like m = 28 still parallelize across prime groups when enough primes exist.
    let prime_ways = split_ways(&split).min(plan.count() / 6).max(1);
    let use_prime_groups =
        prime_ways > 1 && plan.count() * m * m * 8 <= prime_ways * GROUP_SCRATCH_BYTES;
    let col_ways = split_ways(&split)
        .min(m / CONGRUENCE_MIN_COLS)
        .min(outputs / CRT_TILE)
        .min(plan.count() / 6)
        .max(1);
    let ways = if use_prime_groups { prime_ways } else { col_ways };
    let cover = if upper_only && m == k && k >= 8 && (ways <= 1 || use_prime_groups) {
        two_cover(xv)
    } else {
        None
    };
    let panel_cols = if m <= 32 { m } else { m.min(UPPER_PANEL) };
    // T = X·op(A)ᵀ (k × m), reduced; then C = op(A)·T.
    let prime = |q: usize, aq: &[f64], xq: &[f64], cq: &mut [f64], t: &mut Vec<f64>| {
        let (p, pinv) = (plan.p[q], plan.pinv[q]);
        ensure_scratch(t, k * m + if upper_only { m * panel_cols } else { 0 });
        let (t, panel) = t.split_at_mut(k * m);
        if let Some(cover) = cover {
            two_cover_product(ta, m, aq, lda, xq, cover, p, pinv, t, panel, cq);
            return;
        }
        int_gemm(b'N', tb, k, m, k, xq, ldx, aq, lda, t, k);
        reduce_slice(t, p, pinv);
        second_product(ta, m, 0, m, k, aq, lda, t, cq, panel, upper_only, p, pinv);
    };
    let ca = match cache_a {
        Some(cache) => cache.operand(av, lo_a, da, &plan, &split),
        None => Operand::Chunks(chunk_matrix(av, lo_a, da, &plan, &split)),
    };
    let cx = if let Some(cover) = cover {
        let mut selected = Vec::with_capacity(2 * k);
        for j in 0..k {
            for &i in &cover { selected.push(x[i + j * ldx]); }
        }
        CongruenceX::new(
            View { data: &selected, rows: 2, cols: k, ld: 2 }, lo_x, dx, &plan, &split,
        )
    } else {
        CongruenceX::new(xv, lo_x, dx, &plan, &split)
    };
    let serial_x_len = if cover.is_some() { 2 * k } else { len_x };
    // A granted split shares output columns rather than primes: no CRT
    // accumulator is merged, and one fork covers the whole product.
    if ways > 1 {
        let timer = crate::receipt::start();
        let shape = CongruenceShape {
            ta,
            ta_n,
            m,
            k,
            lda,
            ldx,
            len_a,
            len_x: serial_x_len,
            upper_only,
        };
        if use_prime_groups {
            let ok = congruence_prime_groups_with_cover(
                shape,
                cover,
                &plan,
                &ca,
                &cx,
                &split,
                ways,
                2 * lo_a + lo_x,
                out,
            );
            crate::receipt::finish("rns.congruence.prime_groups", timer);
            return ok;
        }
        let ok = congruence_columns(
            shape,
            &plan,
            &ca,
            &cx,
            &split,
            ways,
            2 * lo_a + lo_x,
            out,
        );
        crate::receipt::finish("rns.congruence.columns", timer);
        return ok;
    }
    let selected = selection(m, m, upper_only);
    let timer = (split_ways(&split) > 1)
        .then(crate::receipt::start)
        .flatten();
    // Every prime's products, then one output-tiled reconstruction.
    let count = plan.count();
    let mut prod = take_scratch(count * outputs);
    let mut s = Scratch::default();
    for q0 in (0..count).step_by(STREAM_GROUP) {
        let q1 = (q0 + STREAM_GROUP).min(count);
        ca.residues(&plan, q0, q1, &mut s.a);
        cx.residues(&plan, q0, q1, &mut s.b);
        let (a, b) = (&s.a, &s.b);
        let group = &mut prod[q0 * outputs..q1 * outputs];
        prime_products(&split, outputs, group, &mut s.t, |qi, prod, t| {
            prime(
                q0 + qi,
                &a[qi * len_a..(qi + 1) * len_a],
                &b[qi * serial_x_len..(qi + 1) * serial_x_len],
                prod,
                t,
            );
        });
    }
    let optr = SendValues(out.as_mut_ptr());
    let write = |i: usize, v: F<N>| {
        let o = if selected.is_empty() { i } else { selected[i] };
        // SAFETY: every output index is written by exactly one tile.
        unsafe { *optr.get().add(o) = v };
    };
    let scale = 2 * lo_a + lo_x;
    let ok = crt_tiled_split(&plan, &prod, outputs, &[], outputs, scale, &split, &write);
    release_buffer(prod);
    crate::receipt::finish("rns.congruence.shared_crt", timer);
    ok
}

/// Fewest output columns one way of a split congruence computes.
pub(super) const CONGRUENCE_MIN_COLS: usize = 16;

/// Column panel of an upper-only congruence's second product.
pub(super) const UPPER_PANEL: usize = 16;

/// Output columns `j0..j0 + n` of `C = op(A)·T` modulo `p`, for `T` stored
/// `k × n` and `C` stored `m × n`, or as packed upper columns when
/// `upper_only`. Each upper panel of
/// [`UPPER_PANEL`] columns stops at the last row its final column keeps, so
/// the product covers the upper block triangle only (about half the flops of
/// a square output). The bounded `panel` scratch is packed directly into
/// `c`; every kept entry is the same exact integer as in the full product.
#[allow(clippy::too_many_arguments)]
pub(super) fn second_product(
    ta: u8,
    m: usize,
    j0: usize,
    n: usize,
    k: usize,
    aq: &[f64],
    lda: usize,
    t: &[f64],
    c: &mut [f64],
    panel: &mut [f64],
    upper_only: bool,
    p: f64,
    pinv: f64,
) {
    let width = if upper_only && (n > 32 || panel.len() < m.saturating_mul(n)) {
        UPPER_PANEL
    } else {
        n.max(1)
    };
    let mut packed = 0;
    for c0 in (0..n).step_by(width) {
        let c1 = (c0 + width).min(n);
        let rows = if upper_only { (j0 + c1).min(m) } else { m };
        if upper_only {
            int_gemm(ta, b'N', rows, c1 - c0, k, aq, lda, &t[c0 * k..], k, panel, rows);
            let start = packed;
            for j in c0..c1 {
                let begin = (j - c0) * rows;
                let len = j0 + j + 1;
                c[packed..packed + len].copy_from_slice(&panel[begin..begin + len]);
                packed += len;
            }
            reduce_slice(&mut c[start..packed], p, pinv);
        } else {
            int_gemm(ta, b'N', rows, c1 - c0, k, aq, lda, &t[c0 * k..], k, &mut c[c0 * m..], m);
            reduce_slice(&mut c[c0 * m..c1 * m], p, pinv);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct CongruenceShape {
    pub(super) ta: u8,
    pub(super) ta_n: bool,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) lda: usize,
    pub(super) ldx: usize,
    pub(super) len_a: usize,
    pub(super) len_x: usize,
    pub(super) upper_only: bool,
}

/// `C = op(A)·X·op(A)ᵀ` split in two phases for products whose per-prime
/// outputs fit the ways' scratch: prime groups first (full-size per-prime
/// GEMMs, as in the unsplit product), then output columns for the tiled CRT
/// ([`crt_tiled`]). Narrow
/// column panels left the 53 x 53 GEMMs of a sampled Ising cone 3x slower
/// summed over 4 ways on EPYC. Each output's residues, CRT digits and rounding
/// are those of the unsplit product, so the result is bitwise identical.
/// Non-generic core of [`congruence_prime_groups`], compiled once across all
/// `MpFloat<N>` widths.
#[allow(clippy::too_many_arguments)]
fn congruence_prime_groups_raw(
    shape: CongruenceShape,
    cover: Option<[usize; 2]>,
    plan: &Plan,
    ca: &Operand,
    cx: &CongruenceX,
    split: &Split<'_>,
    ways: usize,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    let CongruenceShape {
        ta,
        ta_n,
        m,
        k,
        lda,
        ldx,
        len_a,
        len_x,
        upper_only,
    } = shape;
    let count = plan.count();
    let outputs = if upper_only { m * (m + 1) / 2 } else { m * m };
    let tb = if ta_n { b'T' } else { b'N' };
    let mut prod = take_scratch(count * outputs);
    let per = count.div_ceil(ways);
    let panel_cols = if m <= 32 { m } else { m.min(UPPER_PANEL) };
    let products = |(w, chunk): (usize, &mut [f64])| {
        let (q0, q1) = (w * per, (w * per + per).min(count));
        let (mut a, mut x, mut t) = (
            take_scratch((q1 - q0) * len_a),
            take_scratch((q1 - q0) * len_x),
            take_scratch(k * m + if upper_only { m * panel_cols } else { 0 }),
        );
        ca.residues(plan, q0, q1, &mut a);
        cx.residues(plan, q0, q1, &mut x);
        for q in q0..q1 {
            let (p, pinv) = (plan.p[q], plan.pinv[q]);
            let aq = &a[(q - q0) * len_a..(q - q0 + 1) * len_a];
            let xq = &x[(q - q0) * len_x..(q - q0 + 1) * len_x];
            let (t, panel) = t.split_at_mut(k * m);
            let cq = &mut chunk[(q - q0) * outputs..(q - q0 + 1) * outputs];
            if let Some(cover) = cover {
                two_cover_product(ta, m, aq, lda, xq, cover, p, pinv, t, panel, cq);
                continue;
            }
            int_gemm(b'N', tb, k, m, k, xq, ldx, aq, lda, t, k);
            reduce_slice(t, p, pinv);
            second_product(ta, m, 0, m, k, aq, lda, t, cq, panel, upper_only, p, pinv);
        }
        for v in [a, x, t] {
            release_buffer(v);
        }
    };
    ways_chunks(split, &mut prod, per * outputs, |w, chunk| {
        products((w, chunk))
    });
    // Contiguous column ranges; an upper triangle weights later columns more.
    let weight = |j: usize| if upper_only { j as u128 + 1 } else { m as u128 };
    let total: u128 = (0..m).map(weight).sum();
    let mut bounds = vec![0];
    let mut acc_w = 0u128;
    for j in 0..m {
        acc_w += weight(j);
        if acc_w * ways as u128 >= total * bounds.len() as u128 && bounds.len() < ways {
            bounds.push(j + 1);
        }
    }
    bounds.push(m);
    bounds.dedup();
    let failed = std::sync::atomic::AtomicBool::new(false);
    let products_ref = &prod;
    let part = |w: usize| {
        let (j0, j1) = (bounds[w], bounds[w + 1]);
        if upper_only {
            let selected: Vec<usize> = (j0..j1)
                .flat_map(|j| (0..=j).map(move |i| i + j * m))
                .collect();
            let range = j0 * (j0 + 1) / 2..j1 * (j1 + 1) / 2;
            let start = range.start;
            if !crt_tiled_raw(
                plan,
                products_ref.as_prod_slice(),
                outputs,
                &[],
                range,
                &|i, negative, mag| emit(selected[i - start], negative, mag),
            ) {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            let range = j0 * m..j1 * m;
            if !crt_tiled_raw(
                plan,
                products_ref.as_prod_slice(),
                outputs,
                &[],
                range,
                &|i, negative, mag| emit(i, negative, mag),
            ) {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    };
    run_ways(split, bounds.len() - 1, part);
    release_buffer(prod);
    !failed.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn congruence_prime_groups<const N: usize>(
    shape: CongruenceShape,
    plan: &Plan,
    ca: &Operand,
    cx: &CongruenceX,
    split: &Split<'_>,
    ways: usize,
    scale: i64,
    out: &mut [F<N>],
) -> bool {
    congruence_prime_groups_with_cover(shape, None, plan, ca, cx, split, ways, scale, out)
}

#[allow(clippy::too_many_arguments)]
fn congruence_prime_groups_with_cover<const N: usize>(
    shape: CongruenceShape,
    cover: Option<[usize; 2]>,
    plan: &Plan,
    ca: &Operand,
    cx: &CongruenceX,
    split: &Split<'_>,
    ways: usize,
    scale: i64,
    out: &mut [F<N>],
) -> bool {
    let optr = SendValues(out.as_mut_ptr());
    congruence_prime_groups_raw(
        shape,
        cover,
        plan,
        ca,
        cx,
        split,
        ways,
        &|idx, negative, mag| {
        let value = if mag.is_empty() {
            F::zero()
        } else {
            F::from_scaled_integer(negative, mag, scale)
        };
        // SAFETY: column ranges, hence output positions, are disjoint across ways.
        unsafe { *optr.get().add(idx) = value };
    })
}

/// Non-generic core of [`congruence_columns`], compiled once across all
/// `MpFloat<N>` widths.
#[allow(clippy::too_many_arguments)]
fn congruence_columns_raw(
    shape: CongruenceShape,
    plan: &Plan,
    ca: &Operand,
    cx: &CongruenceX,
    split: &Split<'_>,
    ways: usize,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    let CongruenceShape {
        ta,
        ta_n,
        m,
        k,
        lda,
        ldx,
        len_a,
        len_x,
        upper_only,
    } = shape;
    let count = plan.count();
    let mut ares = take_scratch(count * len_a);
    let mut xres = take_scratch(count * len_x);
    let per = count.div_ceil(ways);
    let mut fill = || {
        ares.par_chunks_mut(per * len_a)
            .zip(xres.par_chunks_mut(per * len_x))
            .enumerate()
            .for_each(|(w, (a, x))| {
                let (q0, q1) = (w * per, (w * per + per).min(count));
                let mut buf = take_scratch((q1 - q0) * len_a.max(len_x));
                ca.residues(plan, q0, q1, &mut buf);
                a.copy_from_slice(&buf[..(q1 - q0) * len_a]);
                cx.residues(plan, q0, q1, &mut buf);
                x.copy_from_slice(&buf[..(q1 - q0) * len_x]);
                release_buffer(buf);
            })
    };
    match split {
        Split::Pool(p) => p.install(fill),
        _ => fill(),
    }
    // Contiguous column ranges; an upper triangle weights later columns more.
    let weight = |j: usize| if upper_only { j as u128 + 1 } else { m as u128 };
    let total: u128 = (0..m).map(weight).sum();
    let mut bounds = vec![0];
    let mut acc_w = 0u128;
    for j in 0..m {
        acc_w += weight(j);
        if acc_w * ways as u128 >= total * bounds.len() as u128 && bounds.len() < ways {
            bounds.push(j + 1);
        }
    }
    bounds.push(m);
    bounds.dedup();
    let parts = bounds.len() - 1;
    let failed = std::sync::atomic::AtomicBool::new(false);
    let (ar, xr) = (&ares, &xres);
    let tb = if ta_n { b'T' } else { b'N' };
    let part = |w: usize| {
        let (j0, j1) = (bounds[w], bounds[w + 1]);
        let width = j1 - j0;
        let outputs = if upper_only {
            (j1 * (j1 + 1) - j0 * (j0 + 1)) / 2
        } else {
            m * width
        };
        let mut acc = CrtAccumulator::new(plan, outputs, &[]);
        // Rows j0.. of op(A) (A itself when ta = 'N', else its columns).
        let a_cols = if ta_n { j0 } else { j0 * lda };
        let group = stream_group_cap(m * width);
        let mut prod = take_scratch(group * outputs);
        let mut t = take_scratch(k * width + if upper_only { m * width.min(UPPER_PANEL) } else { 0 });
        for q0 in (0..count).step_by(group) {
            let q1 = (q0 + group).min(count);
            for q in q0..q1 {
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                let aq = &ar[q * len_a..(q + 1) * len_a];
                let xq = &xr[q * len_x..(q + 1) * len_x];
                let (t, panel) = t.split_at_mut(k * width);
                int_gemm(b'N', tb, k, width, k, xq, ldx, &aq[a_cols..], lda, t, k);
                reduce_slice(t, p, pinv);
                let cq = &mut prod[(q - q0) * outputs..(q - q0 + 1) * outputs];
                second_product(ta, m, j0, width, k, aq, lda, t, cq, panel, upper_only, p, pinv);
            }
            acc.add(plan, q0, q1, &mut prod, outputs, &Split::Serial);
        }
        release_buffer(prod);
        release_buffer(t);
        let map: Vec<usize> = (j0..j1)
            .flat_map(|j| (0..if upper_only { j + 1 } else { m }).map(move |i| i + j * m))
            .collect();
        if !acc.finish_raw(plan, &Split::Serial, &|src, negative, mag| {
            emit(map[src], negative, mag);
        }) {
            failed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    run_ways(split, parts, part);
    release_buffer(ares);
    release_buffer(xres);
    !failed.load(std::sync::atomic::Ordering::Relaxed)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn congruence_columns<const N: usize>(
    shape: CongruenceShape,
    plan: &Plan,
    ca: &Operand,
    cx: &CongruenceX,
    split: &Split<'_>,
    ways: usize,
    scale: i64,
    out: &mut [F<N>],
) -> bool {
    let optr = SendValues(out.as_mut_ptr());
    congruence_columns_raw(shape, plan, ca, cx, split, ways, &|idx, negative, mag| {
        let value = if mag.is_empty() {
            F::zero()
        } else {
            F::from_scaled_integer(negative, mag, scale)
        };
        // SAFETY: column ranges are disjoint across ways.
        unsafe { *optr.get().add(idx) = value };
    })
}

/// Correctly rounded `v[k] = Σ_{i≤j} c_ij·x_t·q_ik·q_jk` for `k < kmax`, where
/// `x` is an svec (`t = tri(j) + i`), `q` is `h × kmax` column-major, `c_ii = 1`
/// and `c_ij = sqrt2` (the working-precision constant). The whole weighted
/// quadratic form is one exact residue expression, rounded once: per prime
/// `M = 2^(-σ)·diag(x) + sqrt2_int·triu(x)`, `T = M·Q`, `v_k = Σ_i Q_ik·T_ik`,
/// with `sqrt2 = sqrt2_int·2^σ`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn svec_quadratic<const N: usize>(
    h: usize,
    kmax: usize,
    q: &[F<N>],
    abs_q: bool,
    x: &[F<N>],
    sqrt2: F<N>,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
    cache_q: Option<&mut ResidueCache>,
) -> bool {
    let trih = h * (h + 1) / 2;
    let qv = View {
        data: q,
        rows: h,
        cols: kmax,
        ld: h,
    };
    let xv = View {
        data: x,
        rows: trih,
        cols: 1,
        ld: trih,
    };
    let sv = View {
        data: std::slice::from_ref(&sqrt2),
        rows: 1,
        cols: 1,
        ld: 1,
    };
    let (Some((lo_q, hi_q)), Some((lo_x, hi_x)), Some((mut sigma, _))) = (
        qv.exponent_range(),
        xv.exponent_range(),
        sv.exponent_range(),
    ) else {
        return false;
    };
    // Sampled RHS quadratics use an exact off-diagonal multiplier of 2.
    // Encode that integer directly instead of carrying P-2 trailing zero
    // bits through every prime product and the CRT reconstruction.
    let integer_two = sqrt2 == F::<N>::from_u32(2).unwrap();
    if integer_two {
        sigma = 0;
    }
    if lo_q == i64::MAX || lo_x == i64::MAX {
        out[..kmax].iter_mut().for_each(|v| *v = F::zero());
        return true;
    }
    let (dq_raw, dx_raw) = (hi_q - lo_q, hi_x - lo_x);
    let p_bits = F::<N>::PRECISION_BITS as i64;
    // sqrt2 < 2^P·2^σ with σ = e - P <= 0, so 2^(-σ) is an integer weight.
    if dq_raw > MAX_SPREAD || dx_raw > MAX_SPREAD || sigma > 0 || -sigma > p_bits + 64 {
        return false;
    }
    let drop_bits = rns_drop_bits::<N>();
    let (lo_q, lo_x) = (lo_q + drop_bits, lo_x + drop_bits);
    let (dq, dx) = (dq_raw - drop_bits, dx_raw - drop_bits);
    let s_drop = if !integer_two && drop_bits > 0 && sigma + drop_bits <= 0 {
        drop_bits
    } else {
        0
    };
    sigma += s_drop;
    // |M| < 2^(P+dx)·2^max(multiplier_bits, -σ).
    // |v| <= h²·|M|·2^(2(P+dq)).
    let multiplier_bits = if integer_two { 2 } else { p_bits - s_drop };
    let m_bits = (p_bits + dx + multiplier_bits.max(-sigma)) as f64;
    let needed = m_bits + 2.0 * (p_bits + dq) as f64 + 2.0 * (h.max(1) as f64).log2() + 3.0;
    let Some(plan) = Plan::new(h, needed) else {
        return false;
    };
    if plan.k_chunk < h {
        return false;
    }
    let (len_q, len_x) = (qv.len(), xv.len());
    let prime = |qi: usize,
                 qq: &[f64],
                 xq: &[f64],
                 s: f64,
                 vq: &mut [f64],
                 temp: &mut Vec<f64>| {
        let (p, pinv, pu) = (plan.p[qi], plan.pinv[qi], plan.primes[qi]);
        let diag = symmetric(pow2_mod(-sigma as u64, pu), pu);
        ensure_scratch(temp, h * h + h * kmax);
        let (m, t) = temp.split_at_mut(h * h);
        for j in 0..h {
            for i in 0..j {
                m[i + j * h] = residue_product(s, xq[j * (j + 1) / 2 + i], p, pinv);
            }
            m[j + j * h] = residue_product(diag, xq[j * (j + 1) / 2 + j], p, pinv);
            m[j + 1 + j * h..(j + 1) * h].fill(0.0);
        }
        debug_assert!(
            (0..h).all(|j| (j + 1..h).all(|i| m[i + j * h] == 0.0)),
            "upper_tri_gemm expects zero strictly lower triangle in m"
        );
        upper_tri_gemm(h, kmax, m, h, qq, h, t, h);
        reduce_slice(t, p, pinv);
        for (k, v) in vq.iter_mut().enumerate() {
            let mut acc = 0.0;
            let qcol = &qq[k * h..(k + 1) * h];
            let tcol = &t[k * h..(k + 1) * h];
            for i in 0..h {
                acc += qcol[i] * tcol[i];
            }
            *v = reduce(acc, p, pinv);
        }
    };
    let scale = sigma + lo_x + 2 * lo_q;
    let split = split_plan(pool, (h * h * kmax) as u128 * plan.count() as u128);
    let cq = match cache_q {
        Some(cache) => cache.operand(qv, lo_q, dq, &plan, &split),
        None => Operand::Chunks(chunk_matrix(qv, lo_q, dq, &plan, &split)),
    };
    let cx = chunk_matrix(xv, lo_x, dx, &plan, &split);
    let cs = (!integer_two).then(|| chunk_matrix(sv, sigma, -s_drop, &plan, &split));
    // Balanced residues are odd (odd primes), so negating those of each
    // negative entry gives exactly the residues of |q|; q's cache serves both.
    let negative: Vec<usize> = if abs_q {
        (0..len_q).filter(|&e| q[e] < F::zero()).collect()
    } else {
        Vec::new()
    };
    let timer = (split_ways(&split) > 1)
        .then(crate::receipt::start)
        .flatten();
    let acc = stream_products(&plan, &split, kmax, &[], STREAM_GROUP, |acc, q0, q1, s, split| {
        cq.residues(&plan, q0, q1, &mut s.a);
        for g in 0..q1 - q0 {
            for &e in &negative {
                s.a[g * len_q + e] = -s.a[g * len_q + e];
            }
        }
        group_residues(cx.view(), &plan, q0, q1, &mut s.b);
        if let Some(cs) = &cs {
            group_residues(cs.view(), &plan, q0, q1, &mut s.c);
        } else {
            s.c.clear();
            s.c.resize(q1 - q0, 2.0);
        }
        ensure_scratch(&mut s.prod, (q1 - q0) * kmax);
        prime_products(split, kmax, &mut s.prod, &mut s.t, |g, prod, temp| {
            prime(
                q0 + g,
                &s.a[g * len_q..(g + 1) * len_q],
                &s.b[g * len_x..(g + 1) * len_x],
                s.c[g],
                prod,
                temp,
            );
        });
        acc.add(&plan, q0, q1, &mut s.prod, kmax, split);
    });
    crate::receipt::finish("rns.quadratic.shared_crt", timer);
    acc.finish(&plan, scale, out, &split)
}

/// Selected exact q_aᵀ X q_b forms. X is symmetric and packed without svec
/// factors; Q is column-major. Only requested forms are reconstructed in MPFR.
#[allow(clippy::too_many_arguments)]
pub(crate) fn symmetric_bilinear<const N: usize>(
    h: usize,
    columns: usize,
    q: &[F<N>],
    x: &[F<N>],
    pairs: &[(usize, usize)],
    out: &mut [F<N>],
    cache_q: &mut ResidueCache,
) -> bool {
    let Some(qlen) = h.checked_mul(columns) else {
        return false;
    };
    let Some(trih) = h
        .checked_add(1)
        .and_then(|v| h.checked_mul(v))
        .map(|v| v / 2)
    else {
        return false;
    };
    if h == 0
        || q.len() < qlen
        || x.len() < trih
        || out.len() < pairs.len()
        || pairs.iter().any(|&(a, b)| a >= columns || b >= columns)
    {
        return false;
    }
    let qv = View {
        data: q,
        rows: h,
        cols: columns,
        ld: h,
    };
    let xv = View {
        data: x,
        rows: trih,
        cols: 1,
        ld: trih,
    };
    let (Some((lo_q, hi_q)), Some((lo_x, hi_x))) = (qv.exponent_range(), xv.exponent_range())
    else {
        return false;
    };
    if lo_q == i64::MAX || lo_x == i64::MAX {
        out[..pairs.len()].iter_mut().for_each(|v| *v = F::zero());
        return true;
    }
    let (dq_raw, dx_raw) = (hi_q - lo_q, hi_x - lo_x);
    if dq_raw > MAX_SPREAD || dx_raw > MAX_SPREAD {
        return false;
    }
    let drop_bits = rns_drop_bits::<N>();
    let (lo_q, lo_x) = (lo_q + drop_bits, lo_x + drop_bits);
    let (dq, dx) = (dq_raw - drop_bits, dx_raw - drop_bits);
    // Each output has at most h² signed products of three integer mantissas.
    let bits = F::<N>::PRECISION_BITS as i64;
    let needed = (3 * bits + 2 * dq + dx) as f64 + 2.0 * (h.max(1) as f64).log2() + 3.0;
    let Some(plan) = Plan::new(h, needed) else {
        return false;
    };
    if plan.k_chunk < h {
        return false;
    }
    let split = split_plan(None, (h * h * columns) as u128 * plan.count() as u128);
    let cq = cache_q.operand(qv, lo_q, dq, &plan, &split);
    let cx = chunk_matrix(xv, lo_x, dx, &plan, &split);
    let (len_q, len_x, count) = (qv.len(), xv.len(), pairs.len());
    if count == 0 {
        return true;
    }
    let timer = (split_ways(&split) > 1)
        .then(crate::receipt::start)
        .flatten();
    let acc = stream_products(&plan, &split, count, &[], STREAM_GROUP, |acc, q0, q1, s, split| {
        cq.residues(&plan, q0, q1, &mut s.a);
        group_residues(cx.view(), &plan, q0, q1, &mut s.b);
        s.prod.clear();
        s.prod.resize((q1 - q0) * count, 0.0);
        prime_products(split, count, &mut s.prod, &mut s.t, |g, prod, temp| {
            let (p, pinv, pu) = (plan.p[q0 + g], plan.pinv[q0 + g], plan.primes[q0 + g]);
            let inv2 = symmetric((pu + 1) >> 1, pu);
            let qq = &s.a[g * len_q..(g + 1) * len_q];
            let xx = &s.b[g * len_x..(g + 1) * len_x];
            temp.resize(h * h + h * columns, 0.0);
            let (m, t) = temp.split_at_mut(h * h);
            // Decompose symmetric X ≡ U + Uᵀ (mod p) with U upper triangular
            // (diagonal halved via inv2 = (p+1)/2 mod p) so T = U·Q uses
            // `upper_tri_gemm` (50% fewer FLOPs) and Qᵀ·X·Q = Qᵀ·T + Tᵀ·Q.
            for j in 0..h {
                for i in 0..j {
                    m[i + j * h] = xx[j * (j + 1) / 2 + i];
                }
                m[j + j * h] = residue_product(inv2, xx[j * (j + 1) / 2 + j], p, pinv);
                m[j + 1 + j * h..(j + 1) * h].fill(0.0);
            }
            upper_tri_gemm(h, columns, m, h, qq, h, t, h);
            reduce_slice(t, p, pinv);
            for (k, &(a, b)) in pairs.iter().enumerate() {
                let qa = &qq[a * h..(a + 1) * h];
                let tb = &t[b * h..(b + 1) * h];
                let mut v1 = 0.0;
                for i in 0..h {
                    v1 += qa[i] * tb[i];
                }
                let r1 = reduce(v1, p, pinv);
                if a == b {
                    prod[k] = reduce(r1 + r1, p, pinv);
                } else {
                    let qb = &qq[b * h..(b + 1) * h];
                    let ta = &t[a * h..(a + 1) * h];
                    let mut v2 = 0.0;
                    for i in 0..h {
                        v2 += qb[i] * ta[i];
                    }
                    let r2 = reduce(v2, p, pinv);
                    prod[k] = reduce(r1 + r2, p, pinv);
                }
            }
        });
        acc.add(&plan, q0, q1, &mut s.prod, count, split);
    });
    crate::receipt::finish("rns.bilinear.shared_crt", timer);
    acc.finish(&plan, lo_x + 2 * lo_q, out, &split)
}

/// Rows per integer product in [`diag_congruence`]. Shorter blocks admit
/// wider primes (23 bits at 512 rows, 21 at 4096), so fewer primes cover the
/// same product, at one extra reduction per output and block. On the gravity
/// LP border (640 × 16,780) 512 rows cut the product time by 23–26% against
/// 4096; 128 rows (24 bits) were slower again.
pub(super) const DIAG_BLOCK_ROWS: usize = 512;

/// Correctly rounded `Aᵀ·diag(d)·A` (`m × m`) for a column-major `k × m`
/// operand `A` (leading dimension `k`), written as `out[i + j·m]`. Each
/// entry is the exact sum `Σ_r a_ri·d_r·a_rj` rounded once. `A` is meant to
/// be constant across calls: its residues come from `cache_a`, so only the
/// `k` scaling values are encoded per call. Reset `cache_a` when `A` changes.
/// `upper_only` as in [`gemm`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn diag_congruence<const N: usize>(
    m: usize,
    k: usize,
    a: &[F<N>],
    d: &[F<N>],
    upper_only: bool,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
    cache_a: &mut ResidueCache,
) -> bool {
    let av = View {
        data: a,
        rows: k,
        cols: m,
        ld: k,
    };
    let dv = View {
        data: d,
        rows: k,
        cols: 1,
        ld: k,
    };
    let range_a = cache_a
        .latest_exponent_range()
        .or_else(|| av.exponent_range());
    let (Some((lo_a, hi_a)), Some((lo_d, hi_d))) = (range_a, dv.exponent_range()) else {
        return false;
    };
    if lo_a == i64::MAX || lo_d == i64::MAX {
        for j in 0..m {
            for i in 0..if upper_only { j + 1 } else { m } {
                out[i + j * m] = F::zero();
            }
        }
        return true;
    }
    let (da_raw, dd_raw) = (hi_a - lo_a, hi_d - lo_d);
    if da_raw > MAX_SPREAD || dd_raw > MAX_SPREAD {
        return false;
    }
    let drop_bits = rns_drop_bits::<N>();
    let (lo_a, lo_d) = (lo_a + drop_bits, lo_d + drop_bits);
    let (da, dd) = (da_raw - drop_bits, dd_raw - drop_bits);
    // |C| <= k·2^(2(P+da))·2^(P+dd), with the 4|C| CRT margin.
    let p_bits = F::<N>::PRECISION_BITS as f64;
    let needed = 3.0 * p_bits + (2 * da + dd) as f64 + (k.max(1) as f64).log2() + 3.0;
    // Each integer product below sums at most one row block before its
    // reduction, so the primes are as wide as a block allows, not all of k.
    let Some(plan) = Plan::new(k.min(DIAG_BLOCK_ROWS), needed) else {
        return false;
    };
    let work = (m * m * k) as u128 * plan.count() as u128;
    let split = split_plan(pool, work);
    let count = plan.count();
    let elem_res_bytes: u128 = if plan.bits <= 24 { 3 } else { 4 };
    // Check budget against REQUIRED prime count first (not speculative +24 spare primes),
    // so constant matrices that actually fit inside 512 MiB are cached instead of re-encoded
    // every IPM iteration.
    let min_cache_bytes = (k as u128) * (m as u128) * (count as u128) * elem_res_bytes;
    let hit = cache_a.lookup_by_plan(plan.bits, lo_a, da, count);
    // Avoid allocating multi-gigabyte persistent or ephemeral residue tables
    // (e.g. 512-bit FixedRows or ArrowLDLSolver scalar leaves on large SOCPs):
    // when even the required primes would exceed 512 MiB, stream row tiles of <= 128 MiB
    // of residues instead so every entry of A is encoded once with bounded RAM.
    const DIAG_CACHE_MAX_BYTES: u128 = 512 << 20;
    const DIAG_TILE_RES_BYTES: u128 = 128 << 20;
    if hit.is_none() && min_cache_bytes > DIAG_CACHE_MAX_BYTES && plan.bits <= CACHE_MAX_BITS {
        let row_res_bytes = ((m as u128) * (count as u128) * elem_res_bytes).max(1);
        if row_res_bytes > DIAG_TILE_RES_BYTES {
            return false;
        }
        let mut dres = take_scratch(count * k);
        Operand::Chunks(chunk_matrix(dv, lo_d, dd, &plan, &split)).residues_split(
            &plan,
            0,
            count,
            &mut dres,
            &split,
        );
        let optr = SendValues(out.as_mut_ptr());
        let scale = 2 * lo_a + lo_d;
        let raw_tile = (DIAG_TILE_RES_BYTES / row_res_bytes) as usize;
        let k_tile = if raw_tile >= DIAG_BLOCK_ROWS {
            (raw_tile / DIAG_BLOCK_ROWS) * DIAG_BLOCK_ROWS
        } else {
            raw_tile
        }
        .min(k);
        let result = diag_congruence_streamed(
            m,
            k,
            k_tile,
            a,
            lo_a,
            da,
            upper_only,
            &plan,
            &dres,
            work,
            &split,
            &|o, negative, mag| {
                let value = if mag.is_empty() {
                    F::zero()
                } else {
                    F::from_scaled_integer(negative, mag, scale)
                };
                // SAFETY: every output index `o` is emitted once by one tile.
                unsafe { *optr.get().add(o) = value };
            },
        );
        release_buffer(dres);
        return result;
    }
    let entry = match hit {
        Some(entry) => entry,
        None => {
            let Operand::Cached(entry) = cache_a.operand(av, lo_a, da, &plan, &split) else {
                return false;
            };
            entry
        }
    };
    let mut dres = take_scratch(count * k);
    Operand::Chunks(chunk_matrix(dv, lo_d, dd, &plan, &split)).residues_split(
        &plan,
        0,
        count,
        &mut dres,
        &split,
    );
    let optr = SendValues(out.as_mut_ptr());
    let scale = 2 * lo_a + lo_d;
    let result = diag_congruence_raw(
        m,
        k,
        upper_only,
        &plan,
        &entry,
        &dres,
        work,
        &split,
        &|o, negative, mag| {
            let value = if mag.is_empty() {
                F::zero()
            } else {
                F::from_scaled_integer(negative, mag, scale)
            };
            // SAFETY: every output index `o` is emitted once by one tile.
            unsafe { *optr.get().add(o) = value };
        },
    );
    release_buffer(dres);
    result
}

/// Exact `T = M * Q` (`n × kmax`) for upper-triangular `M` (strictly lower
/// triangle is exact zero). Halving skips zero lower blocks while computing
/// the exact same integer sums below 2^53.
#[allow(clippy::too_many_arguments)]
fn upper_tri_gemm(
    n: usize,
    kmax: usize,
    m: &[f64],
    ldm: usize,
    q: &[f64],
    ldq: usize,
    t: &mut [f64],
    ldt: usize,
) {
    if n <= 32 {
        int_gemm(b'N', b'N', n, kmax, n, m, ldm, q, ldq, t, ldt);
        return;
    }
    let n1 = n / 2;
    let n2 = n - n1;
    upper_tri_gemm(n1, kmax, m, ldm, q, ldq, t, ldt);
    int_gemm_acc(b'N', b'N', n1, kmax, n2, &m[n1 * ldm..], ldm, &q[n1..], ldq, t, ldt);
    upper_tri_gemm(n2, kmax, &m[n1 + n1 * ldm..], ldm, &q[n1..], ldq, &mut t[n1..], ldt);
}

/// Non-generic core of [`diag_congruence`], compiled once across all
/// `MpFloat<N>` widths. Uses lock-free prime ownership when `count >= ways`,
/// coarse per-unit locking otherwise, and parallel tiled CRT reconstruction.
#[allow(clippy::too_many_arguments)]
fn diag_congruence_raw(
    m: usize,
    k: usize,
    upper_only: bool,
    plan: &Plan,
    entry: &CacheEntry,
    dres: &[f64],
    work: u128,
    split: &Split<'_>,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    let count = plan.count();
    let len = k * m;
    let outputs = if upper_only { m * (m + 1) / 2 } else { m * m };
    let nblocks = k.div_ceil(DIAG_BLOCK_ROWS);
    let rows_per = k.div_ceil(nblocks);
    let units = nblocks * count;
    let ways = split_ways(split)
        .min(units)
        .min((work / way_work()).min(usize::MAX as u128) as usize)
        .max(1);
    const DIAG_OUT_TILE: usize = 256;
    let mut tile_blocks = Vec::new();
    // Subdivide diagonal upper-triangle blocks to avoid computing ~50% wasted lower-triangle FLOPs.
    const DIAG_SUB_TILE: usize = 64;
    for c0 in (0..m).step_by(DIAG_OUT_TILE) {
        let c1 = (c0 + DIAG_OUT_TILE).min(m);
        let r_limit = if upper_only { c1 } else { m };
        for r0 in (0..r_limit).step_by(DIAG_OUT_TILE) {
            let r1 = (r0 + DIAG_OUT_TILE).min(r_limit);
            if upper_only && r0 == c0 && (c1 - c0) > DIAG_SUB_TILE {
                for sc0 in (c0..c1).step_by(DIAG_SUB_TILE) {
                    let sc1 = (sc0 + DIAG_SUB_TILE).min(c1);
                    for sr0 in (r0..sc1).step_by(DIAG_SUB_TILE) {
                        let sr1 = (sr0 + DIAG_SUB_TILE).min(sc1);
                        tile_blocks.push((sr0..sr1, sc0..sc1));
                    }
                }
            } else {
                tile_blocks.push((r0..r1, c0..c1));
            }
        }
    }
    let largest = tile_blocks
        .iter()
        .map(|(r, c)| r.len() * c.len())
        .max()
        .unwrap_or(0);
    let add_tile_i32 = |dst: &mut [i32], src: &[f64], p_i32: i32, half_p: i32, overwrite: bool| {
        if overwrite {
            for (d, &val) in dst.iter_mut().zip(src) {
                *d = val as i32;
            }
        } else {
            for (d, &val) in dst.iter_mut().zip(src) {
                let mut s = *d + (val as i32);
                if s > half_p {
                    s -= p_i32;
                } else if s < -half_p {
                    s += p_i32;
                }
                *d = s;
            }
        }
    };
    let total_i32: Vec<i32> = if count >= ways {
        // Each worker claims whole primes exclusively and accumulates balanced
        // residues directly into `i32` (`4 * count * outputs` bytes total, zero
        // per-worker `outputs`-sized `f64` buffers; per-worker tile `u <= 512 KiB`).
        let mut total = vec![0i32; count * outputs];
        let base = SendValues(total.as_mut_ptr());
        let next_q = std::sync::atomic::AtomicUsize::new(0);
        run_ways(split, ways.min(count), |_| {
            let (mut ab, mut cb) = (take_scratch(rows_per * m), take_scratch(rows_per * m));
            let mut u = take_scratch(largest);
            loop {
                let q = next_q.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if q >= count {
                    break;
                }
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                let p_i32 = p as i32;
                let half_p = p_i32 >> 1;
                // SAFETY: prime `q` is claimed by at most one worker; `total` is initialized.
                let dst_prime = unsafe {
                    std::slice::from_raw_parts_mut(base.get().add(q * outputs), outputs)
                };
                for b in 0..nblocks {
                    let (r0, rows) = (b * rows_per, rows_per.min(k - b * rows_per));
                    ab.clear();
                    for j in 0..m {
                        let at = q * len + j * k + r0;
                        entry.res.extend(at..at + rows, &mut ab);
                    }
                    let dq = &dres[q * k + r0..][..rows];
                    cb.resize(ab.len(), 0.0);
                    for (dst_col, src_col) in cb.chunks_exact_mut(rows).zip(ab.chunks_exact(rows)) {
                        residue_product_slice(dst_col, src_col, dq, p, pinv);
                    }
                    debug_assert!(rows <= plan.k_chunk);
                    for (r, c) in &tile_blocks {
                        let (height, cols) = (r.len(), c.len());
                        int_gemm(
                            b'T',
                            b'N',
                            height,
                            cols,
                            rows,
                            &ab[r.start * rows..],
                            rows,
                            &cb[c.start * rows..],
                            rows,
                            &mut u[..height * cols],
                            height,
                        );
                        reduce_slice(&mut u[..height * cols], p, pinv);
                        for (j, column) in c.clone().enumerate() {
                            let end = if upper_only {
                                r.end.min(column + 1)
                            } else {
                                r.end
                            };
                            if end <= r.start {
                                continue;
                            }
                            let offset = if upper_only {
                                column * (column + 1) / 2
                            } else {
                                column * m
                            };
                            let seg = end - r.start;
                            let src = &u[j * height..j * height + seg];
                            add_tile_i32(
                                &mut dst_prime[offset + r.start..offset + end],
                                src,
                                p_i32,
                                half_p,
                                b == 0,
                            );
                        }
                    }
                }
            }
            for v in [ab, cb, u] {
                release_buffer(v);
            }
        });
        total
    } else {
        // More workers than primes: accumulate directly into shared `i32` prime
        // slices (`4 * count * outputs` bytes, zero per-worker `outputs` buffers).
        let mut total_i32 = vec![0i32; count * outputs];
        let sums: Vec<Mutex<&mut [i32]>> = total_i32.chunks_mut(outputs).map(Mutex::new).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        run_ways(split, ways, |_| {
            let (mut ab, mut cb) = (take_scratch(rows_per * m), take_scratch(rows_per * m));
            let mut u = take_scratch(largest);
            loop {
                let unit = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if unit >= units {
                    break;
                }
                let (b, q) = (unit / count, unit % count);
                let (r0, rows) = (b * rows_per, rows_per.min(k - b * rows_per));
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                let p_i32 = p as i32;
                let half_p = p_i32 >> 1;
                ab.clear();
                for j in 0..m {
                    let at = q * len + j * k + r0;
                    entry.res.extend(at..at + rows, &mut ab);
                }
                let dq = &dres[q * k + r0..][..rows];
                cb.resize(ab.len(), 0.0);
                for (dst_col, src_col) in cb.chunks_exact_mut(rows).zip(ab.chunks_exact(rows)) {
                    residue_product_slice(dst_col, src_col, dq, p, pinv);
                }
                debug_assert!(rows <= plan.k_chunk);
                for (r, c) in &tile_blocks {
                    let (height, cols) = (r.len(), c.len());
                    int_gemm(
                        b'T',
                        b'N',
                        height,
                        cols,
                        rows,
                        &ab[r.start * rows..],
                        rows,
                        &cb[c.start * rows..],
                        rows,
                        &mut u[..height * cols],
                        height,
                    );
                    reduce_slice(&mut u[..height * cols], p, pinv);
                    let mut sum = sums[q].lock().unwrap();
                    for (j, column) in c.clone().enumerate() {
                        let end = if upper_only {
                            r.end.min(column + 1)
                        } else {
                            r.end
                        };
                        if end <= r.start {
                            continue;
                        }
                        let offset = if upper_only {
                            column * (column + 1) / 2
                        } else {
                            column * m
                        };
                        let seg = end - r.start;
                        let src = &u[j * height..j * height + seg];
                        add_tile_i32(
                            &mut sum[offset + r.start..offset + end],
                            src,
                            p_i32,
                            half_p,
                            false,
                        );
                    }
                }
            }
            for v in [ab, cb, u] {
                release_buffer(v);
            }
        });
        drop(sums);
        total_i32
    };
    let selected = if upper_only {
        selection(m, m, true)
    } else {
        Vec::new()
    };
    let result = crt_tiled_split_raw(
        plan,
        total_i32.as_prod_slice(),
        outputs,
        &[],
        outputs,
        split,
        &|i, negative, mag| {
            let o = if selected.is_empty() { i } else { selected[i] };
            emit(o, negative, mag);
        },
    );
    drop(total_i32);
    result
}

/// Row-tiled streaming variant of [`diag_congruence_raw`]: encodes `k_tile`
/// rows of `a` at a time into a bounded `CachedResidues` buffer, accumulates
/// each tile's prime products into `total`, and runs CRT once at the end.
#[allow(clippy::too_many_arguments)]
fn diag_congruence_streamed<const N: usize>(
    m: usize,
    k: usize,
    k_tile: usize,
    a: &[F<N>],
    lo_a: i64,
    da: i64,
    upper_only: bool,
    plan: &Plan,
    dres: &[f64],
    work: u128,
    split: &Split<'_>,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    let count = plan.count();
    let outputs = if upper_only { m * (m + 1) / 2 } else { m * m };
    const DIAG_OUT_TILE: usize = 256;
    let mut tile_blocks = Vec::new();
    // Subdivide diagonal upper-triangle blocks to avoid computing ~50% wasted lower-triangle FLOPs.
    const DIAG_SUB_TILE: usize = 64;
    for c0 in (0..m).step_by(DIAG_OUT_TILE) {
        let c1 = (c0 + DIAG_OUT_TILE).min(m);
        let r_limit = if upper_only { c1 } else { m };
        for r0 in (0..r_limit).step_by(DIAG_OUT_TILE) {
            let r1 = (r0 + DIAG_OUT_TILE).min(r_limit);
            if upper_only && r0 == c0 && (c1 - c0) > DIAG_SUB_TILE {
                for sc0 in (c0..c1).step_by(DIAG_SUB_TILE) {
                    let sc1 = (sc0 + DIAG_SUB_TILE).min(c1);
                    for sr0 in (r0..sc1).step_by(DIAG_SUB_TILE) {
                        let sr1 = (sr0 + DIAG_SUB_TILE).min(sc1);
                        tile_blocks.push((sr0..sr1, sc0..sc1));
                    }
                }
            } else {
                tile_blocks.push((r0..r1, c0..c1));
            }
        }
    }
    let largest = tile_blocks
        .iter()
        .map(|(r, c)| r.len() * c.len())
        .max()
        .unwrap_or(0);
    let mut total_i32 = vec![0i32; count * outputs];
    let mut reusable_res: Option<CachedResidues> = None;
    let mut compacted: Vec<F<N>> = Vec::new();
    let lo_win: Windows = lo_a.into();
    let ways_max = split_ways(split)
        .min((work / way_work()).min(usize::MAX as u128) as usize)
        .max(1);

    let mut r_base = 0usize;
    while r_base < k {
        let rows_tile = k_tile.min(k - r_base);
        let tile_view = View {
            data: &a[r_base..],
            rows: rows_tile,
            cols: m,
            ld: k,
        };
        let av = tile_view.compact_dense(&mut compacted, split);
        let av_len = av.len();
        let av_ld = av.ld;
        let reuse = reusable_res
            .take()
            .filter(|r| r.len() == av_len * count);
        let res = CachedResidues::from_view(av, &lo_win, da, plan, 0..count, split, reuse);
        let nblocks = rows_tile.div_ceil(DIAG_BLOCK_ROWS);
        let rows_per = rows_tile.div_ceil(nblocks);
        let first_tile = r_base == 0;
        let base = SendValues(total_i32.as_mut_ptr());
        let next_q = std::sync::atomic::AtomicUsize::new(0);
        let ways = ways_max.min(count).max(1);
        run_ways(split, ways, |_| {
            let (mut ab, mut cb) = (take_scratch(rows_per * m), take_scratch(rows_per * m));
            let mut u = take_scratch(largest);
            loop {
                let q = next_q.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if q >= count {
                    break;
                }
                // SAFETY: prime `q` is claimed by at most one worker; `total_i32` is initialized.
                let sum = unsafe {
                    std::slice::from_raw_parts_mut(base.get().add(q * outputs), outputs)
                };
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                let p_i32 = p as i32;
                let half_p = p_i32 >> 1;
                for b in 0..nblocks {
                    let (local_r0, rows) = (b * rows_per, rows_per.min(rows_tile - b * rows_per));
                    ab.clear();
                    for j in 0..m {
                        let at = q * av_len + j * av_ld + local_r0;
                        res.extend(at..at + rows, &mut ab);
                    }
                    let dq = &dres[q * k + r_base + local_r0..][..rows];
                    cb.resize(ab.len(), 0.0);
                    for (dst_col, src_col) in cb.chunks_exact_mut(rows).zip(ab.chunks_exact(rows)) {
                        residue_product_slice(dst_col, src_col, dq, p, pinv);
                    }
                    let overwrite = first_tile && b == 0;
                    for (r, c) in &tile_blocks {
                        let (height, cols) = (r.len(), c.len());
                        int_gemm(
                            b'T',
                            b'N',
                            height,
                            cols,
                            rows,
                            &ab[r.start * rows..],
                            rows,
                            &cb[c.start * rows..],
                            rows,
                            &mut u[..height * cols],
                            height,
                        );
                        reduce_slice(&mut u[..height * cols], p, pinv);
                        for (j, column) in c.clone().enumerate() {
                            let end = if upper_only {
                                r.end.min(column + 1)
                            } else {
                                r.end
                            };
                            if end <= r.start {
                                continue;
                            }
                            let offset = if upper_only {
                                column * (column + 1) / 2
                            } else {
                                column * m
                            };
                            let seg = end - r.start;
                            let src = &u[j * height..j * height + seg];
                            let dst = &mut sum[offset + r.start..offset + end];
                            if overwrite {
                                for (x, &val) in dst.iter_mut().zip(src) {
                                    *x = val as i32;
                                }
                            } else {
                                for (x, &val) in dst.iter_mut().zip(src) {
                                    let mut s = *x + (val as i32);
                                    if s > half_p {
                                        s -= p_i32;
                                    } else if s < -half_p {
                                        s += p_i32;
                                    }
                                    *x = s;
                                }
                            }
                        }
                    }
                }
            }
            for v in [ab, cb, u] {
                release_buffer(v);
            }
        });
        reusable_res = Some(res);
        r_base += rows_tile;
    }
    drop(reusable_res);
    let selected = if upper_only {
        selection(m, m, true)
    } else {
        Vec::new()
    };
    let result = crt_tiled_split_raw(
        plan,
        total_i32.as_prod_slice(),
        outputs,
        &[],
        outputs,
        split,
        &|i, negative, mag| {
            let o = if selected.is_empty() { i } else { selected[i] };
            emit(o, negative, mag);
        },
    );
    drop(total_i32);
    result
}

