//! Exact RNS GEMM, block-sparse symmetric products, and row-major SYRK.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SyrkAdmission {
    Rejected,
    Zero,
    Admitted,
}

/// Zero-allocation admission pre-check for SYRK `op(A)·op(A)ᵀ` so callers
/// avoid allocating a packed temporary triangle when `A` is identically zero
/// or when its exponent spread / non-finite entries will reject the residue plan.
pub(crate) fn syrk_admissible<const N: usize>(
    ta: u8,
    n: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    pool: Option<&rayon::ThreadPool>,
) -> SyrkAdmission {
    let ta_n = ta.to_ascii_uppercase() == b'N';
    let av = View {
        data: a,
        rows: if ta_n { n } else { k },
        cols: if ta_n { k } else { n },
        ld: lda,
    };
    let scan = split_plan(pool, (n * n * k) as u128 * STREAM_GROUP as u128);
    let Some((lo, hi)) = av.exponent_range_split(&scan) else {
        return SyrkAdmission::Rejected;
    };
    if lo == i64::MAX {
        return SyrkAdmission::Zero;
    }
    let da = hi - lo;
    if da > MAX_SPREAD {
        return SyrkAdmission::Rejected;
    }
    let da_eff = da - rns_drop_bits::<N>();
    let p_bits = F::<N>::PRECISION_BITS as f64;
    let needed = 2.0 * p_bits + (2 * da_eff) as f64 + (k.max(1) as f64).log2() + 3.0;
    if Plan::admits(k, needed) {
        SyrkAdmission::Admitted
    } else {
        SyrkAdmission::Rejected
    }
}

/// Correctly rounded `op(A)·op(B)` (`m × n`, inner `k`), written as
/// `out[i + j·m]`. With `upper_only`, only `i <= j` is produced (the rest is
/// left untouched); a square output of length n*(n+1)/2 is packed by column.
/// Returns `false` when the product does not admit an exact
/// plan (non-finite entry, extreme spread, too many primes); `out` is then
/// unwritten, except for a reconstruction-range failure the plan excludes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm<const N: usize>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    b: &[F<N>],
    ldb: usize,
    upper_only: bool,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
    cache_b: Option<&mut ResidueCache>,
) -> bool {
    gemm_impl(ta, tb, m, n, k, a, lda, b, ldb, upper_only, false, pool, out, cache_b)
}

/// Like [`gemm`], but adds `op(A)·op(B)` directly into `out` (`out += op(A)·op(B)`)
/// inside the CRT writeback, avoiding a separate full-output staging buffer and
/// scatter pass when accumulating multiple batches into one output slab.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_accum<const N: usize>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    b: &[F<N>],
    ldb: usize,
    upper_only: bool,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
    cache_b: Option<&mut ResidueCache>,
) -> bool {
    gemm_impl(ta, tb, m, n, k, a, lda, b, ldb, upper_only, true, pool, out, cache_b)
}

#[allow(clippy::too_many_arguments)]
fn gemm_impl<const N: usize>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    b: &[F<N>],
    ldb: usize,
    upper_only: bool,
    accumulate: bool,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
    cache_b: Option<&mut ResidueCache>,
) -> bool {
    let packed_output = upper_only && m == n && out.len() == n * (n + 1) / 2;
    let ta_n = ta.to_ascii_uppercase() == b'N';
    let tb_n = tb.to_ascii_uppercase() == b'N';
    let av = View {
        data: a,
        rows: if ta_n { m } else { k },
        cols: if ta_n { k } else { m },
        ld: lda,
    };
    let bv = View {
        data: b,
        rows: if tb_n { k } else { n },
        cols: if tb_n { n } else { k },
        ld: ldb,
    };
    let same_operand =
        a.as_ptr() == b.as_ptr() && av.rows == bv.rows && av.cols == bv.cols && av.ld == bv.ld;
    // Ways for the copies and scans before the plan fixes the prime count.
    let scan = split_plan(pool, (m * n * k) as u128 * STREAM_GROUP as u128);
    let (mut store_a, mut store_b) = (Vec::new(), Vec::new());
    let av = av.compact(&mut store_a, &scan);
    let bv = if same_operand {
        av
    } else {
        bv.compact(&mut store_b, &scan)
    };
    let gram = !same_operand || ta_n != tb_n;
    let drop_bits = rns_drop_bits::<N>();
    let balance_min = if drop_bits > 0 { 16 } else { BALANCE_MIN };
    let may_balance = cache_b.is_none() && gram && m.min(n).min(k) >= balance_min;
    let mut cached_exps_a = None;
    let mut cached_exps_b = None;
    let (range_a, range_b) = if may_balance {
        let ea = extract_exponents(&av, &scan);
        let ra = match ea {
            ExtractedExps::NonFinite => None,
            ExtractedExps::Fallback(r) => Some(r),
            ExtractedExps::Compact { lo, hi, exps, row_bounds, col_bounds } => {
                cached_exps_a = Some((exps, row_bounds, col_bounds));
                Some((lo, hi))
            }
        };
        let rb = if same_operand {
            ra
        } else {
            match extract_exponents(&bv, &scan) {
                ExtractedExps::NonFinite => None,
                ExtractedExps::Fallback(r) => Some(r),
                ExtractedExps::Compact { lo, hi, exps, row_bounds, col_bounds } => {
                    cached_exps_b = Some((exps, row_bounds, col_bounds));
                    Some((lo, hi))
                }
            }
        };
        (ra, rb)
    } else {
        let ra = av.exponent_range_split(&scan);
        let rb = if same_operand {
            ra
        } else {
            bv.exponent_range_split(&scan)
        };
        (ra, rb)
    };
    let (Some((lo_a, hi_a)), Some((lo_b, hi_b))) = (range_a, range_b) else {
        return false;
    };
    if lo_a == i64::MAX || lo_b == i64::MAX {
        // One operand is zero: the exact product is zero.
        for j in 0..n {
            let start = if packed_output {
                j * (j + 1) / 2
            } else {
                j * m
            };
            for i in 0..if upper_only { (j + 1).min(m) } else { m } {
                if accumulate {
                    // Add +0 so `-0.0 + 0.0 == +0.0`, matching CRT writeback.
                    out[start + i] += F::zero();
                } else {
                    out[start + i] = F::zero();
                }
            }
        }
        return true;
    }
    let (da_raw, db_raw) = (hi_a - lo_a, hi_b - lo_b);
    let (lo_a, lo_b) = (lo_a + drop_bits, lo_b + drop_bits);
    let (da, db) = (da_raw - drop_bits, db_raw - drop_bits);
    // |S| <= k·2^(P+da)·2^(P+db); a CRT modulus above 4|S| keeps the signed
    // lift's fractional estimate inside (-1/4, 1/4).
    let p_bits = F::<N>::PRECISION_BITS as f64;
    let needed = |da: i64, db: i64| 2.0 * p_bits + (da + db) as f64 + (k.max(1) as f64).log2() + 3.0;
    let raw_plan = if da_raw <= MAX_SPREAD && db_raw <= MAX_SPREAD {
        Plan::new(k, needed(da, db))
    } else {
        None
    };
    if raw_plan.is_none() && !may_balance {
        return false;
    }
    // Widely spread large operands: per-output windows may take fewer primes
    // (BFSS L13 t5 trunk products: 25 instead of 28) AND rescue matrices whose
    // raw global spread exceeds `MAX_SPREAD` due to row/column scale disparity.
    let mut balanced = None;
    let fewest = Plan::new(k, needed(-drop_bits, -drop_bits)).map_or(0, |p| p.count());
    let mut plan = raw_plan;
    if may_balance && plan.as_ref().map_or(true, |p| p.count() >= fewest + 2) {
        let mut b = match (&cached_exps_a, &cached_exps_b) {
            (Some((ea, ra_b, ca_b)), Some((eb, rb_b, cb_b))) => balance_from_exps(
                ea.as_i32_slice(),
                &av,
                ta_n,
                ra_b,
                ca_b,
                eb.as_i32_slice(),
                &bv,
                tb_n,
                rb_b,
                cb_b,
                &scan,
            ),
            (Some((ea, ra_b, ca_b)), None) if same_operand => balance_from_exps(
                ea.as_i32_slice(),
                &av,
                ta_n,
                ra_b,
                ca_b,
                ea.as_i32_slice(),
                &bv,
                tb_n,
                ra_b,
                ca_b,
                &scan,
            ),
            _ => balance(&av, ta_n, &bv, tb_n, &scan),
        };
        if b.spread.0 <= MAX_SPREAD && b.spread.1 <= MAX_SPREAD {
            if drop_bits > 0 {
                b.a.lo += drop_bits;
                b.b.lo += drop_bits;
                for r in &mut b.rows {
                    *r += drop_bits;
                }
                for c in &mut b.cols {
                    *c += drop_bits;
                }
                b.spread = (b.spread.0 - drop_bits, b.spread.1 - drop_bits);
            }
            if let Some(p) = Plan::new(k, needed(b.spread.0, b.spread.1))
                .filter(|p| plan.as_ref().map_or(true, |rp| p.count() < rp.count()))
            {
                (plan, balanced) = (Some(p), Some(b));
            }
        }
    }
    let Some(plan) = plan else {
        return false;
    };
    let reach = match (&cached_exps_b, &cached_exps_a) {
        (Some((eb, _, _)), _) => inner_reach_from_exps(eb.as_i32_slice(), bv.rows, tb_n, k, n),
        (None, Some((ea, _, _))) if same_operand => {
            inner_reach_from_exps(ea.as_i32_slice(), av.rows, tb_n, k, n)
        }
        _ => inner_reach(&bv, tb_n, k, n),
    };
    // Release compact i32 exponent buffers back into `LARGE_POOLS` BEFORE
    // allocating `prod` so they add zero peak RSS.
    drop(cached_exps_a);
    drop(cached_exps_b);
    let (len_a, len_b) = (av.len(), bv.len());
    let selected = if upper_only && !packed_output {
        selection(m, n, upper_only)
    } else {
        Vec::new()
    };
    let outputs = if packed_output {
        out.len()
    } else if upper_only {
        selected.len()
    } else {
        m * n
    };
    let shape = GemmShape {
        ta,
        tb,
        m,
        n,
        k,
        lda: av.ld,
        ldb: bv.ld,
    };
    let split = split_plan(pool, (m * n * k) as u128 * plan.count() as u128);
    let (wa, wb, spread, scales) = match balanced {
        Some(b) => (b.a, b.b, b.spread, Some((b.rows, b.cols))),
        None => (lo_a.into(), lo_b.into(), (da, db), None),
    };
    let timer = (split_ways(&split) > 1)
        .then(crate::receipt::start)
        .flatten();
    let count = plan.count();
    let optr = SendValues(out.as_mut_ptr());
    let write_raw = |i: usize, negative: bool, mag: &[u64]| {
        let o = if selected.is_empty() { i } else { selected[i] };
        let entry_scale = match &scales {
            Some((rows, cols)) => {
                let (r, c) = if packed_output { packed_entry(o) } else { (o % m, o / m) };
                rows[r] + cols[c]
            }
            None => lo_a + lo_b,
        };
        let val = scaled_float::<N>(negative, mag, entry_scale);
        // SAFETY: every output index is written by exactly one tile.
        unsafe {
            let slot = optr.get().add(o);
            if accumulate {
                *slot += val;
            } else {
                *slot = val;
            }
        }
    };
    let offset = |j: usize| shape.column_offset(j, upper_only);
    // One column block whose stored residues would exceed PACK_GROUP_BYTES
    // encodes them a prime group at a time into the same storage; each
    // residue is its own prime's, so the products and their CRT are
    // unchanged. Only the chunk fill repeats per group.
    let packs = |len: usize| plan.bits <= CACHE_MAX_BITS && len.saturating_mul(count) >= PACK_OPERAND_MIN;
    let residue_bytes = (len_a + if same_operand { 0 } else { len_b }) as u128
        * count as u128
        * if plan.bits <= 24 { 3 } else { 4 };
    // A tall column-major Gram `AᵀA` (`k >> m`) whose full residue table
    // exceeds `PACK_GROUP_BYTES` would otherwise split into dozens of tiny
    // prime groups and re-read/re-chunk `A` on every group. Stream bounded
    // row tiles into `syrk_panels` instead so every entry of `A` is read once.
    if !accumulate
        && cache_b.is_none()
        && scales.is_none()
        && same_operand
        && !ta_n
        && tb_n
        && upper_only
        && !packed_output
        && m == n
        && k >= 4 * m
        && residue_bytes > PACK_GROUP_BYTES as u128
    {
        let tile_rows = ((64usize << 20) / (m * std::mem::size_of::<F<N>>()).max(1))
            .clamp(256, k);
        let mut tile = vec![F::<N>::zero(); tile_rows * m];
        let streamed_ok = syrk_panels(m, 0..m, out, pool, 0, |push| {
            let mut r0 = 0usize;
            while r0 < k {
                let rows = tile_rows.min(k - r0);
                let dst = &mut tile[..rows * m];
                if let Some(p) = pool.filter(|p| p.current_num_threads() > 1) {
                    use rayon::prelude::*;
                    p.install(|| {
                        dst.par_chunks_exact_mut(m).enumerate().for_each(|(i, row)| {
                            let r = r0 + i;
                            for j in 0..m {
                                row[j] = av.data[j * av.ld + r];
                            }
                        });
                    });
                } else {
                    for (i, row) in dst.chunks_exact_mut(m).enumerate() {
                        let r = r0 + i;
                        for j in 0..m {
                            row[j] = av.data[j * av.ld + r];
                        }
                    }
                }
                if !push(dst) {
                    return false;
                }
                r0 += rows;
            }
            true
        });
        if streamed_ok {
            crate::receipt::finish("rns.gemm.shared_crt", timer);
            return true;
        }
    }
    if cache_b.is_none()
        && packs(len_a)
        && (same_operand || packs(len_b))
        && residue_bytes > PACK_GROUP_BYTES as u128
        && shape.column_blocks(count, upper_only).len() == 2
    {
        let group = count.div_ceil(residue_bytes.div_ceil(PACK_GROUP_BYTES as u128) as usize);
        let outputs = offset(n);
        let mut prod = take_prod_i32(count * outputs);
        let (mut ra, mut rb) = (
            take_cached_residues(plan.bits, len_a.saturating_mul(group)),
            (!same_operand)
                .then(|| take_cached_residues(plan.bits, len_b.saturating_mul(group)))
                .flatten(),
        );
        for q0 in (0..count).step_by(group) {
            let primes = q0..(q0 + group).min(count);
            let a = CachedResidues::from_view(av, &wa, spread.0, &plan, primes.clone(), &split, ra.take());
            let b = (!same_operand)
                .then(|| CachedResidues::from_view(bv, &wb, spread.1, &plan, primes.clone(), &split, rb.take()));
            let sb = (b.as_ref().unwrap_or(&a), len_b);
            let reach = reach.as_deref();
            shape.stored_products(&plan, (&a, len_a), sb, &mut prod, outputs, 0..n, primes, upper_only, reach, &split);
            (ra, rb) = (Some(a), b);
        }
        if let Some(a) = ra {
            release_cached_residues(a);
        }
        if let Some(b) = rb {
            release_cached_residues(b);
        }
        // SAFETY: every group's tasks wrote every entry of its primes.
        let prod_ref = unsafe { &*(&*prod as *const [MaybeUninit<i32>] as *const [i32]) };
        let ok = crt_tiled_split_raw(
            &plan,
            prod_ref.as_prod_slice(),
            outputs,
            &[],
            outputs,
            &split,
            &write_raw,
        );
        crate::receipt::finish("rns.gemm.shared_crt", timer);
        return ok;
    }
    let ca = packed_operand(av, wa, spread.0, &plan, &split);
    let cb = (!same_operand).then(|| match cache_b {
        Some(cache) => cache.operand(bv, lo_b, db, &plan, &split),
        None => packed_operand(bv, wb, spread.1, &plan, &split),
    });
    let stored_b = cb.as_ref().map_or_else(|| ca.stored(), Operand::stored);
    if let (Some(sa), Some(sb)) = (ca.stored(), stored_b) {
        // Column blocks of every prime's products, each reconstructed before
        // the next reuses the storage. Every task overwrites its outputs, so
        // nothing is cleared.
        let blocks = shape.column_blocks(count, upper_only);
        let largest = blocks.windows(2).map(|b| offset(b[1]) - offset(b[0])).max();
        // Reduced residues lie inside ±2^25 (primes below 2^26): i32 holds
        // them exactly at half the bytes of f64.
        let prod_len = count * largest.unwrap_or(0);
        let mut prod = take_prod_i32(prod_len);
        let ok = blocks.windows(2).all(|b| {
            let (first, outputs) = (offset(b[0]), offset(b[1]) - offset(b[0]));
            let prod = &mut prod[..count * outputs];
            let reach = reach.as_deref();
            shape.stored_products(&plan, sa, sb, prod, outputs, b[0]..b[1], 0..count, upper_only, reach, &split);
            // SAFETY: the block's tasks wrote every entry.
            let prod = unsafe { &*(prod as *const [MaybeUninit<i32>] as *const [i32]) };
            let emit = |i: usize, negative: bool, mag: &[u64]| write_raw(first + i, negative, mag);
            crt_tiled_split_raw(
                &plan,
                prod.as_prod_slice(),
                outputs,
                &[],
                outputs,
                &split,
                &emit,
            )
        });
        crate::receipt::finish("rns.gemm.shared_crt", timer);
        return ok;
    }
    // Every prime's products, then one output-tiled reconstruction.
    // Reduced residues lie inside ±2^25 (primes below 2^26): i32 holds them
    // at half the bytes of f64 with zero upfront memset.
    let mut prod = take_prod_i32(count * outputs);
    {
        // A chunk-matrix operand computes each group's residues once for all
        // its column panels.
        let mut s = Scratch::default();
        for q0 in (0..count).step_by(STREAM_GROUP) {
            let q1 = (q0 + STREAM_GROUP).min(count);
            ca.residues_split(&plan, q0, q1, &mut s.a, &split);
            if let Some(cb) = &cb {
                cb.residues_split(&plan, q0, q1, &mut s.b, &split);
            }
            let (sa, sb) = (&s.a, &s.b);
            let product = |qi: usize, prod: &mut [MaybeUninit<i32>], t: &mut Vec<f64>| {
                shape.prime_columns_i32(
                    &plan,
                    q0 + qi,
                    &sa[qi * len_a..(qi + 1) * len_a],
                    if same_operand {
                        &sa[qi * len_a..(qi + 1) * len_a]
                    } else {
                        &sb[qi * len_b..(qi + 1) * len_b]
                    },
                    prod,
                    t,
                    upper_only,
                    0..n,
                    reach.as_deref(),
                );
            };
            let group = &mut prod[q0 * outputs..q1 * outputs];
            let panels = column_panels(&shape, upper_only, q1 - q0, &split, reach.as_deref());
            if panels.len() > 2 {
                // Fewer primes than ways: each prime's columns are shared too.
                let parts = panels.len() - 1;
                let base = SendValues(group.as_mut_ptr());
                run_ways(&split, (q1 - q0) * parts, |item| {
                    let (qi, columns) = (item / parts, panels[item % parts]..panels[item % parts + 1]);
                    let (start, end) = (
                        shape.column_offset(columns.start, upper_only),
                        shape.column_offset(columns.end, upper_only),
                    );
                    // SAFETY: item (qi, panel) alone owns these outputs of prime qi.
                    let cq = unsafe {
                        std::slice::from_raw_parts_mut(
                            base.get().add(qi * outputs + start),
                            end - start,
                        )
                    };
                    let (aq, bq) = (
                        &sa[qi * len_a..(qi + 1) * len_a],
                        if same_operand {
                            &sa[qi * len_a..(qi + 1) * len_a]
                        } else {
                            &sb[qi * len_b..(qi + 1) * len_b]
                        },
                    );
                    let mut t = take_buffer(0);
                    let reach = reach.as_deref();
                    shape.prime_columns_i32(
                        &plan,
                        q0 + qi,
                        aq,
                        bq,
                        cq,
                        &mut t,
                        upper_only,
                        columns,
                        reach,
                    );
                    release_buffer(t);
                });
                continue;
            }
            prime_products(&split, outputs, group, &mut s.t, product);
        }
    }
    // SAFETY: every prime's `prime_columns_i32` wrote every entry of `prod`.
    let prod_ref = unsafe { &*(&*prod as *const [MaybeUninit<i32>] as *const [i32]) };
    let ok = crt_tiled_split_raw(
        &plan,
        prod_ref.as_prod_slice(),
        outputs,
        &[],
        outputs,
        &split,
        &write_raw,
    );
    crate::receipt::finish("rns.gemm.shared_crt", timer);
    ok
}

/// Fused exact RNS symmetric rank-2k upper triangle:
/// `out[j*(j+1)/2 + i] = round(op(A)[i,:]·op(B)[j,:]ᵀ + op(B)[i,:]·op(A)[j,:]ᵀ)`
/// for `0 <= i <= j < n`, rounded once per entry.
///
/// Computes `P_q = op(A_q)·op(B_q)ᵀ` in the residue domain, folds the symmetric
/// sum `(P_q[i,j] + P_q[j,i]) mod p_q` directly into the packed upper triangle
/// (`n*(n+1)/2` entries), and runs CRT on half as many outputs as a full GEMM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn syr2k_upper<const N: usize>(
    t: u8,
    n: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    b: &[F<N>],
    ldb: usize,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
) -> bool {
    let tri_len = n * (n + 1) / 2;
    debug_assert_eq!(out.len(), tri_len);
    if n == 0 {
        return true;
    }
    if k == 0 {
        out.fill(F::zero());
        return true;
    }
    let ta_n = t.to_ascii_uppercase() == b'N';
    let ta = if ta_n { b'N' } else { b'T' };
    let tb = if ta_n { b'T' } else { b'N' };
    let av = View {
        data: a,
        rows: if ta_n { n } else { k },
        cols: if ta_n { k } else { n },
        ld: lda,
    };
    let bv = View {
        data: b,
        rows: if ta_n { n } else { k },
        cols: if ta_n { k } else { n },
        ld: ldb,
    };
    let scan = split_plan(pool, (n * n * k) as u128 * STREAM_GROUP as u128);
    let (mut store_a, mut store_b) = (Vec::new(), Vec::new());
    let av = av.compact(&mut store_a, &scan);
    let bv = bv.compact(&mut store_b, &scan);
    let (Some((lo_a, hi_a)), Some((lo_b, hi_b))) = (
        av.exponent_range_split(&scan),
        bv.exponent_range_split(&scan),
    ) else {
        return false;
    };
    if lo_a == i64::MAX || lo_b == i64::MAX {
        out.fill(F::zero());
        return true;
    }
    let (da_raw, db_raw) = (hi_a - lo_a, hi_b - lo_b);
    if da_raw > MAX_SPREAD || db_raw > MAX_SPREAD {
        return false;
    }
    let drop_bits = rns_drop_bits::<N>();
    let (lo_a, lo_b) = (lo_a + drop_bits, lo_b + drop_bits);
    let (da, db) = (da_raw - drop_bits, db_raw - drop_bits);
    // |P_ij + P_ji| <= 2 * k * 2^(2P + da + db): +4.0 bits keeps 4|S| < M.
    let p_bits = F::<N>::PRECISION_BITS as f64;
    let needed = 2.0 * p_bits + (da + db) as f64 + (k.max(1) as f64).log2() + 4.0;
    let Some(plan) = Plan::new(k, needed) else {
        return false;
    };
    if k > plan.k_chunk {
        return false;
    }
    let pre_reduce = k.saturating_mul(2) > plan.k_chunk;
    let count = plan.count();
    let split = split_plan(pool, (n * n * k) as u128 * count as u128);
    let ca = packed_operand(av, lo_a.into(), da, &plan, &split);
    let cb = packed_operand(bv, lo_b.into(), db, &plan, &split);
    let (len_a, len_b) = (av.len(), bv.len());
    // Reduced residues lie inside ±2^25 (primes below 2^26): i32 holds them
    // at half the bytes of f64 with zero upfront memset.
    let mut prod = take_prod_i32(count * tri_len);
    {
        let mut s = Scratch::default();
        for q0 in (0..count).step_by(STREAM_GROUP) {
            let q1 = (q0 + STREAM_GROUP).min(count);
            ca.residues_split(&plan, q0, q1, &mut s.a, &split);
            cb.residues_split(&plan, q0, q1, &mut s.b, &split);
            let (sa, sb) = (&s.a, &s.b);
            let group = &mut prod[q0 * tri_len..q1 * tri_len];
            let product = |qi: usize, dst: &mut [MaybeUninit<i32>], tbuf: &mut Vec<f64>| {
                let q = q0 + qi;
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                ensure_scratch(tbuf, n * n);
                let aq = &sa[qi * len_a..(qi + 1) * len_a];
                let bq = &sb[qi * len_b..(qi + 1) * len_b];
                int_gemm(ta, tb, n, n, k, aq, av.ld, bq, bv.ld, &mut tbuf[..n * n], n);
                if pre_reduce {
                    reduce_slice(&mut tbuf[..n * n], p, pinv);
                }
                fold_sym_upper_to_i32(&tbuf[..n * n], n, dst, p, pinv, pre_reduce);
            };
            prime_products(&split, tri_len, group, &mut s.t, product);
        }
    }
    // SAFETY: every prime's `fold_sym_upper_to_i32` wrote every entry of `prod`.
    let prod_ref = unsafe { &*(&*prod as *const [MaybeUninit<i32>] as *const [i32]) };
    let optr = SendValues(out.as_mut_ptr());
    let write = |i: usize, v: F<N>| {
        // SAFETY: every packed upper-triangle index is written by exactly one tile.
        unsafe { *optr.get().add(i) = v };
    };
    crt_tiled_split(&plan, prod_ref, tri_len, &[], tri_len, lo_a + lo_b, &split, &write)
}

/// Fused symmetric fold `(P[i,j] + P[j,i]) mod p` directly into packed upper-triangle
/// `i32` storage. When `pre_reduced` is false (`2*k <= plan.k_chunk`), `P[i,j] + P[j,i]`
/// is exact in `f64` (< 2^53), avoiding a full `n × n` `reduce_slice` pass.
fn fold_sym_upper_to_i32(
    tbuf: &[f64],
    n: usize,
    dst: &mut [MaybeUninit<i32>],
    p: f64,
    pinv: f64,
    pre_reduced: bool,
) {
    #[inline(always)]
    fn reduce_sum<const FMA: bool>(sum: f64, p: f64, pinv: f64, half: f64, pre_reduced: bool) -> i32 {
        if pre_reduced {
            let s = if sum > half {
                sum - p
            } else if sum < -half {
                sum + p
            } else {
                sum
            };
            s as i32
        } else {
            reduce_with_fma::<FMA>(sum, p, pinv) as i32
        }
    }

    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() && n >= 16 {
        #[target_feature(enable = "avx512f")]
        unsafe fn wide512(
            tbuf: &[f64],
            n: usize,
            dst: &mut [MaybeUninit<i32>],
            p: f64,
            pinv: f64,
            pre_reduced: bool,
        ) {
            use std::arch::x86_64::{
                _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, __m256i,
                __m512d, _mm256_storeu_si256, _mm512_add_pd, _mm512_cmp_pd_mask,
                _mm512_cvttpd_epi32, _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_mask_add_pd,
                _mm512_mask_sub_pd, _mm512_mul_pd, _mm512_roundscale_pd, _mm512_set1_pd,
                _mm512_shuffle_f64x2, _mm512_unpackhi_pd, _mm512_unpacklo_pd,
            };

            let vp = _mm512_set1_pd(p);
            let vpinv = _mm512_set1_pd(pinv);
            let vhalf = _mm512_set1_pd(0.5 * p);
            let vnhalf = _mm512_set1_pd(-0.5 * p);
            let half = 0.5 * p;
            let tp = tbuf.as_ptr();
            let dp = dst.as_mut_ptr().cast::<i32>();

            #[inline(always)]
            unsafe fn store_reduced(
                sum: __m512d,
                vp: __m512d,
                vpinv: __m512d,
                vhalf: __m512d,
                vnhalf: __m512d,
                pre_reduced: bool,
                out: *mut i32,
            ) {
                let r = if pre_reduced {
                    let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(sum, vhalf);
                    let r = _mm512_mask_sub_pd(sum, gt, sum, vp);
                    let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, vnhalf);
                    _mm512_mask_add_pd(r, lt, r, vp)
                } else {
                    let q = _mm512_roundscale_pd::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm512_mul_pd(sum, vpinv));
                    let r = _mm512_fnmadd_pd(q, vp, sum);
                    let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(r, vhalf);
                    let r = _mm512_mask_sub_pd(r, gt, r, vp);
                    let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, vnhalf);
                    _mm512_mask_add_pd(r, lt, r, vp)
                };
                let iv = _mm512_cvttpd_epi32(r);
                _mm256_storeu_si256(out as *mut __m256i, iv);
            }

            let mut j0 = 0usize;
            while j0 + 8 <= n {
                let dst_cols = [
                    dp.add(j0 * (j0 + 1) / 2),
                    dp.add((j0 + 1) * (j0 + 2) / 2),
                    dp.add((j0 + 2) * (j0 + 3) / 2),
                    dp.add((j0 + 3) * (j0 + 4) / 2),
                    dp.add((j0 + 4) * (j0 + 5) / 2),
                    dp.add((j0 + 5) * (j0 + 6) / 2),
                    dp.add((j0 + 6) * (j0 + 7) / 2),
                    dp.add((j0 + 7) * (j0 + 8) / 2),
                ];
                let mut i0 = 0usize;
                while i0 < j0 {
                    // Load 8×8 lower-triangle block B = tbuf[j0..j0+8, i0..i0+8] contiguously
                    // and transpose in ZMM registers to match A = tbuf[i0..i0+8, j0..j0+8].
                    let r0 = _mm512_loadu_pd(tp.add(j0 + i0 * n));
                    let r1 = _mm512_loadu_pd(tp.add(j0 + (i0 + 1) * n));
                    let r2 = _mm512_loadu_pd(tp.add(j0 + (i0 + 2) * n));
                    let r3 = _mm512_loadu_pd(tp.add(j0 + (i0 + 3) * n));
                    let r4 = _mm512_loadu_pd(tp.add(j0 + (i0 + 4) * n));
                    let r5 = _mm512_loadu_pd(tp.add(j0 + (i0 + 5) * n));
                    let r6 = _mm512_loadu_pd(tp.add(j0 + (i0 + 6) * n));
                    let r7 = _mm512_loadu_pd(tp.add(j0 + (i0 + 7) * n));

                    let t0 = _mm512_unpacklo_pd(r0, r1);
                    let t1 = _mm512_unpackhi_pd(r0, r1);
                    let t2 = _mm512_unpacklo_pd(r2, r3);
                    let t3 = _mm512_unpackhi_pd(r2, r3);
                    let t4 = _mm512_unpacklo_pd(r4, r5);
                    let t5 = _mm512_unpackhi_pd(r4, r5);
                    let t6 = _mm512_unpacklo_pd(r6, r7);
                    let t7 = _mm512_unpackhi_pd(r6, r7);

                    let u0 = _mm512_shuffle_f64x2::<0x88>(t0, t2);
                    let u1 = _mm512_shuffle_f64x2::<0xDD>(t0, t2);
                    let u2 = _mm512_shuffle_f64x2::<0x88>(t1, t3);
                    let u3 = _mm512_shuffle_f64x2::<0xDD>(t1, t3);
                    let u4 = _mm512_shuffle_f64x2::<0x88>(t4, t6);
                    let u5 = _mm512_shuffle_f64x2::<0xDD>(t4, t6);
                    let u6 = _mm512_shuffle_f64x2::<0x88>(t5, t7);
                    let u7 = _mm512_shuffle_f64x2::<0xDD>(t5, t7);

                    let bt = [
                        _mm512_shuffle_f64x2::<0x88>(u0, u4),
                        _mm512_shuffle_f64x2::<0x88>(u2, u6),
                        _mm512_shuffle_f64x2::<0x88>(u1, u5),
                        _mm512_shuffle_f64x2::<0x88>(u3, u7),
                        _mm512_shuffle_f64x2::<0xDD>(u0, u4),
                        _mm512_shuffle_f64x2::<0xDD>(u2, u6),
                        _mm512_shuffle_f64x2::<0xDD>(u1, u5),
                        _mm512_shuffle_f64x2::<0xDD>(u3, u7),
                    ];
                    for c in 0..8 {
                        let a_col = _mm512_loadu_pd(tp.add(i0 + (j0 + c) * n));
                        let sum = _mm512_add_pd(a_col, bt[c]);
                        store_reduced(sum, vp, vpinv, vhalf, vnhalf, pre_reduced, dst_cols[c].add(i0));
                    }
                    i0 += 8;
                }
                // Diagonal 8×8 upper triangle.
                for c in 0..8 {
                    let j = j0 + c;
                    let col_j = j * n;
                    for r in 0..=c {
                        let i = j0 + r;
                        let sum = *tp.add(i + col_j) + *tp.add(j + i * n);
                        *dst_cols[c].add(i) = reduce_sum::<true>(sum, p, pinv, half, pre_reduced);
                    }
                }
                j0 += 8;
            }
            for j in j0..n {
                let col_j = j * n;
                let dst_col = dp.add(j * (j + 1) / 2);
                for i in 0..=j {
                    let sum = *tp.add(i + col_j) + *tp.add(j + i * n);
                    *dst_col.add(i) = reduce_sum::<true>(sum, p, pinv, half, pre_reduced);
                }
            }
        }
        // SAFETY: CPU supports AVX-512F and all indices are bounded by `n * n` and `n * (n + 1) / 2`.
        return unsafe { wide512(tbuf, n, dst, p, pinv, pre_reduced) };
    }

    #[cfg(target_arch = "x86_64")]
    if avx2() && crate::algebra::has_avx2_fma() && n >= 8 {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide256(
            tbuf: &[f64],
            n: usize,
            dst: &mut [MaybeUninit<i32>],
            p: f64,
            pinv: f64,
            pre_reduced: bool,
        ) {
            use std::arch::x86_64::{
                __m128i, __m256d, _CMP_GT_OQ, _CMP_LT_OQ, _mm_storeu_si128, _mm256_add_pd,
                _mm256_blendv_pd, _mm256_cmp_pd, _mm256_cvttpd_epi32, _mm256_fnmadd_pd,
                _mm256_loadu_pd, _mm256_mul_pd, _mm256_permute2f128_pd, _mm256_round_pd,
                _mm256_set1_pd, _mm256_sub_pd, _mm256_unpackhi_pd, _mm256_unpacklo_pd,
            };
            let vp = _mm256_set1_pd(p);
            let vpinv = _mm256_set1_pd(pinv);
            let vhalf = _mm256_set1_pd(0.5 * p);
            let vnhalf = _mm256_set1_pd(-0.5 * p);
            let half = 0.5 * p;
            let tp = tbuf.as_ptr();
            let dp = dst.as_mut_ptr().cast::<i32>();

            #[inline(always)]
            unsafe fn store_reduced(
                sum: __m256d,
                vp: __m256d,
                vpinv: __m256d,
                vhalf: __m256d,
                vnhalf: __m256d,
                pre_reduced: bool,
                out: *mut i32,
            ) {
                let r = if pre_reduced {
                    let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(sum, vhalf);
                    let r = _mm256_blendv_pd(sum, _mm256_sub_pd(sum, vp), gt);
                    let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(r, vnhalf);
                    _mm256_blendv_pd(r, _mm256_add_pd(r, vp), lt)
                } else {
                    let q = _mm256_round_pd::<8>(_mm256_mul_pd(sum, vpinv));
                    let r = _mm256_fnmadd_pd(q, vp, sum);
                    let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(r, vhalf);
                    let r = _mm256_blendv_pd(r, _mm256_sub_pd(r, vp), gt);
                    let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(r, vnhalf);
                    _mm256_blendv_pd(r, _mm256_add_pd(r, vp), lt)
                };
                _mm_storeu_si128(out as *mut __m128i, _mm256_cvttpd_epi32(r));
            }

            let mut j0 = 0usize;
            while j0 + 4 <= n {
                let dst_cols = [
                    dp.add(j0 * (j0 + 1) / 2),
                    dp.add((j0 + 1) * (j0 + 2) / 2),
                    dp.add((j0 + 2) * (j0 + 3) / 2),
                    dp.add((j0 + 3) * (j0 + 4) / 2),
                ];
                let mut i0 = 0usize;
                while i0 < j0 {
                    let r0 = _mm256_loadu_pd(tp.add(j0 + i0 * n));
                    let r1 = _mm256_loadu_pd(tp.add(j0 + (i0 + 1) * n));
                    let r2 = _mm256_loadu_pd(tp.add(j0 + (i0 + 2) * n));
                    let r3 = _mm256_loadu_pd(tp.add(j0 + (i0 + 3) * n));
                    let t0 = _mm256_unpacklo_pd(r0, r1);
                    let t1 = _mm256_unpackhi_pd(r0, r1);
                    let t2 = _mm256_unpacklo_pd(r2, r3);
                    let t3 = _mm256_unpackhi_pd(r2, r3);
                    let bt = [
                        _mm256_permute2f128_pd(t0, t2, 0x20),
                        _mm256_permute2f128_pd(t1, t3, 0x20),
                        _mm256_permute2f128_pd(t0, t2, 0x31),
                        _mm256_permute2f128_pd(t1, t3, 0x31),
                    ];
                    for c in 0..4 {
                        let a_col = _mm256_loadu_pd(tp.add(i0 + (j0 + c) * n));
                        let sum = _mm256_add_pd(a_col, bt[c]);
                        store_reduced(sum, vp, vpinv, vhalf, vnhalf, pre_reduced, dst_cols[c].add(i0));
                    }
                    i0 += 4;
                }
                for c in 0..4 {
                    let j = j0 + c;
                    let col_j = j * n;
                    for r in 0..=c {
                        let i = j0 + r;
                        let sum = *tp.add(i + col_j) + *tp.add(j + i * n);
                        *dst_cols[c].add(i) = reduce_sum::<true>(sum, p, pinv, half, pre_reduced);
                    }
                }
                j0 += 4;
            }
            for j in j0..n {
                let col_j = j * n;
                let dst_col = dp.add(j * (j + 1) / 2);
                for i in 0..=j {
                    let sum = *tp.add(i + col_j) + *tp.add(j + i * n);
                    *dst_col.add(i) = reduce_sum::<true>(sum, p, pinv, half, pre_reduced);
                }
            }
        }
        // SAFETY: CPU supports AVX2+FMA and all indices are in bounds.
        return unsafe { wide256(tbuf, n, dst, p, pinv, pre_reduced) };
    }

    let half = 0.5 * p;
    let mut idx = 0usize;
    for j in 0..n {
        let col_j = j * n;
        for i in 0..=j {
            let sum = tbuf[i + col_j] + tbuf[j + i * n];
            dst[idx].write(reduce_sum::<NATIVE_FMA>(sum, p, pinv, half, pre_reduced));
            idx += 1;
        }
    }
}

/// Smallest product dimension whose operands [`balance`] scans.
pub(super) const BALANCE_MIN: usize = 256;

/// Per-output windows of op(A)·op(B) (`m × k` times `k × n`): row i of
/// op(A) and column j of op(B) are encoded from their own least bits, after
/// inner index l moves 2^s_l from A to B (s_l halves the gap between the
/// row-normalized inner maxima of A and B). Every product term is kept, so
/// output (i, j) is the same exact sum times 2^(rows[i] + cols[j]), rounded
/// once: bitwise equal to one global window. Unlike the reverted global
/// rescaling (`18241a5`), the scans run over the split and each row keeps
/// its own least bit.
pub(super) struct Balanced {
    pub(super) a: Windows,
    pub(super) b: Windows,
    pub(super) spread: (i64, i64),
    pub(super) rows: Vec<i64>,
    pub(super) cols: Vec<i64>,
}

enum ExtractedExps {
    NonFinite,
    Fallback((i64, i64)),
    Compact {
        lo: i64,
        hi: i64,
        exps: ProdGuard,
        row_bounds: Vec<(i64, i64)>,
        col_bounds: Vec<(i64, i64)>,
    },
}

/// Single-pass extraction of global `(lo, hi)`, per-row and per-column bounds,
/// and a compact L3-resident `i32` exponent table (`i32::MIN` = zero sentinel)
/// for a dense operand `x`. Eliminates 3 redundant full-DRAM passes over
/// 112-byte `Bits768` operands during `exponent_range_split` + `balance`.
fn extract_exponents<const N: usize>(x: &View<'_, N>, split: &Split<'_>) -> ExtractedExps {
    const NONE: (i64, i64) = (i64::MAX, i64::MIN);
    let total = x.rows.saturating_mul(x.cols);
    if total == 0 {
        return ExtractedExps::Fallback(NONE);
    }
    let mut exps = take_prod_i32(total);
    let rows_m = Mutex::new(vec![NONE; x.rows]);
    let mut cols_b = vec![NONE; x.cols];
    let non_finite = std::sync::atomic::AtomicBool::new(false);
    let overflow = std::sync::atomic::AtomicBool::new(false);
    let ways = split_ways(split).min(total / SCAN_PER_WAY).max(1);
    let per = x.cols.div_ceil(ways).max(1);
    let base = SendValues(exps.as_mut_ptr());
    let scan = |w: usize, cols: &mut [(i64, i64)]| {
        let mut local = vec![NONE; x.rows];
        for (c, bound) in (w * per..).zip(cols.iter_mut()) {
            let column = &x.data[c * x.ld..c * x.ld + x.rows];
            // SAFETY: way `w` owns columns `w * per .. w * per + cols.len()`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(base.get().add(c * x.rows), x.rows)
            };
            for (r, ((row, value), out)) in
                local.iter_mut().zip(column).zip(dst.iter_mut()).enumerate()
            {
                let _ = r;
                let view = value.dyadic_view();
                match view.kind {
                    DyadicKind::Zero => {
                        out.write(i32::MIN);
                    }
                    DyadicKind::Finite { .. } => {
                        let e = view.exponent as i64 - F::<N>::PRECISION_BITS as i64;
                        if e <= i32::MIN as i64 || e > i32::MAX as i64 {
                            overflow.store(true, std::sync::atomic::Ordering::Relaxed);
                            out.write(i32::MIN);
                        } else {
                            out.write(e as i32);
                        }
                        *row = (row.0.min(e), row.1.max(e));
                        *bound = (bound.0.min(e), bound.1.max(e));
                    }
                    _ => {
                        non_finite.store(true, std::sync::atomic::Ordering::Relaxed);
                        out.write(i32::MIN);
                    }
                }
            }
        }
        let mut rows = rows_m.lock().unwrap();
        for (a, b) in rows.iter_mut().zip(&local) {
            *a = (a.0.min(b.0), a.1.max(b.1));
        }
    };
    if ways <= 1 {
        scan(0, &mut cols_b);
    } else {
        ways_chunks(split, &mut cols_b, per, scan);
    }
    if non_finite.load(std::sync::atomic::Ordering::Relaxed) {
        return ExtractedExps::NonFinite;
    }
    let (mut lo, mut hi) = NONE;
    for &(clo, chi) in &cols_b {
        lo = lo.min(clo);
        hi = hi.max(chi);
    }
    if overflow.load(std::sync::atomic::Ordering::Relaxed) {
        return ExtractedExps::Fallback((lo, hi));
    }
    ExtractedExps::Compact {
        lo,
        hi,
        exps,
        row_bounds: rows_m.into_inner().unwrap(),
        col_bounds: cols_b,
    }
}

/// Fast L3-resident equivalent of [`exponent_bounds`] operating on a compact
/// `i32` exponent table (`i32::MIN` = zero).
fn exponent_bounds_i32(
    exps: &[i32],
    rows_n: usize,
    cols_n: usize,
    row_off: &[i64],
    col_off: &[i64],
    split: &Split<'_>,
) -> [Vec<(i64, i64)>; 2] {
    const NONE: (i64, i64) = (i64::MAX, i64::MIN);
    let rows = Mutex::new(vec![NONE; rows_n]);
    let mut cols = vec![NONE; cols_n];
    let ways = split_ways(split).min(rows_n * cols_n / SCAN_PER_WAY).max(1);
    let per = cols_n.div_ceil(ways).max(1);
    let scan = |w: usize, cols: &mut [(i64, i64)]| {
        let mut local = vec![NONE; rows_n];
        for (c, bound) in (w * per..).zip(cols.iter_mut()) {
            let shift = col_off.get(c).copied().unwrap_or(0);
            let col = &exps[c * rows_n..(c + 1) * rows_n];
            if row_off.is_empty() {
                for (row, &raw) in local.iter_mut().zip(col) {
                    if raw != i32::MIN {
                        let e = raw as i64 - shift;
                        *row = (row.0.min(e), row.1.max(e));
                        *bound = (bound.0.min(e), bound.1.max(e));
                    }
                }
            } else {
                for ((row, &raw), &roff) in local.iter_mut().zip(col).zip(row_off) {
                    if raw != i32::MIN {
                        let e = raw as i64 - shift - roff;
                        *row = (row.0.min(e), row.1.max(e));
                        *bound = (bound.0.min(e), bound.1.max(e));
                    }
                }
            }
        }
        let mut rows = rows.lock().unwrap();
        for (a, b) in rows.iter_mut().zip(&local) {
            *a = (a.0.min(b.0), a.1.max(b.1));
        }
    };
    if ways <= 1 {
        scan(0, &mut cols);
    } else {
        ways_chunks(split, &mut cols, per, scan);
    }
    [rows.into_inner().unwrap(), cols]
}

/// Bit-exact equivalent of [`balance`] reusing the compact `i32` exponent tables
/// extracted during the initial range scan (zero extra `Bits768` DRAM reads).
#[allow(clippy::too_many_arguments)]
fn balance_from_exps<const N: usize>(
    exps_a: &[i32],
    a: &View<'_, N>,
    ta_n: bool,
    row_bounds_a: &[(i64, i64)],
    col_bounds_a: &[(i64, i64)],
    exps_b: &[i32],
    b: &View<'_, N>,
    tb_n: bool,
    row_bounds_b: &[(i64, i64)],
    col_bounds_b: &[(i64, i64)],
    split: &Split<'_>,
) -> Balanced {
    let bounds = |exps: &[i32], x: &View<'_, N>, outer_rows: bool, outer: &[i64], inner: &[i64]| {
        if outer_rows {
            let [rows, cols] = exponent_bounds_i32(exps, x.rows, x.cols, outer, inner, split);
            (rows, cols)
        } else {
            let [rows, cols] = exponent_bounds_i32(exps, x.rows, x.cols, inner, outer, split);
            (cols, rows)
        }
    };
    let (ra, rb) = (ta_n, !tb_n);
    let top = |v: &[(i64, i64)]| -> Vec<i64> {
        v.iter().map(|b| if b.1 == i64::MIN { 0 } else { b.1 }).collect()
    };
    let outer_a = if ra { row_bounds_a } else { col_bounds_a };
    let outer_b = if rb { row_bounds_b } else { col_bounds_b };
    let (_, inner_a) = bounds(exps_a, a, ra, &top(outer_a), &[]);
    let (_, inner_b) = bounds(exps_b, b, rb, &top(outer_b), &[]);
    let shift: Vec<i64> = std::iter::zip(&inner_a, &inner_b)
        .map(|(x, y)| {
            if x.1 == i64::MIN || y.1 == i64::MIN {
                0
            } else {
                (x.1 - y.1).div_euclid(2)
            }
        })
        .collect();
    let negated: Vec<i64> = shift.iter().map(|s| -s).collect();
    let (window_a, _) = bounds(exps_a, a, ra, &[], &shift);
    let (window_b, _) = bounds(exps_b, b, rb, &[], &negated);
    let least = |v: &[(i64, i64)]| -> Vec<i64> {
        v.iter().map(|b| if b.0 == i64::MAX { 0 } else { b.0 }).collect()
    };
    let widest = |v: &[(i64, i64)]| {
        let spreads = v.iter().filter(|b| b.0 != i64::MAX).map(|b| b.1 - b.0);
        spreads.max().unwrap_or(0)
    };
    let (rows, cols) = (least(&window_a), least(&window_b));
    let windows = |x: &View<'_, N>, outer_rows: bool, outer: &[i64], inner: Vec<i64>| {
        let (row, col) = if outer_rows {
            (outer.to_vec(), inner)
        } else {
            (inner, outer.to_vec())
        };
        Windows {
            lo: 0,
            row,
            col,
            ld: x.ld,
        }
    };
    Balanced {
        a: windows(a, ra, &rows, shift),
        b: windows(b, rb, &cols, negated),
        spread: (widest(&window_a), widest(&window_b)),
        rows,
        cols,
    }
}

/// Fast L3-resident equivalent of [`inner_reach`] using the extracted `i32`
/// exponent table (`i32::MIN` = zero).
fn inner_reach_from_exps(
    exps: &[i32],
    rows: usize,
    tb_n: bool,
    k: usize,
    n: usize,
) -> Option<Vec<(usize, usize)>> {
    let zero = |i: usize, j: usize| {
        let e = if tb_n { i + j * rows } else { j + i * rows };
        exps[e] == i32::MIN
    };
    let reach: Vec<(usize, usize)> = (0..n)
        .map(|j| {
            let lo = (0..k).find(|&i| !zero(i, j)).unwrap_or(k);
            let hi = (lo..k).rev().find(|&i| !zero(i, j)).map_or(lo, |i| i + 1);
            (lo, hi)
        })
        .collect();
    reach.iter().any(|&(lo, hi)| hi - lo < k).then_some(reach)
}

pub(super) fn balance<const N: usize>(
    a: &View<'_, N>,
    ta_n: bool,
    b: &View<'_, N>,
    tb_n: bool,
    split: &Split<'_>,
) -> Balanced {
    // An operand's outer index (rows of op(A), columns of op(B)) is its
    // stored row when `outer_rows`, else its stored column. Bounds come back
    // as (outer, inner).
    let bounds = |x: &View<'_, N>, outer_rows: bool, outer: &[i64], inner: &[i64]| {
        if outer_rows {
            let [rows, cols] = exponent_bounds(x, outer, inner, split);
            (rows, cols)
        } else {
            let [rows, cols] = exponent_bounds(x, inner, outer, split);
            (cols, rows)
        }
    };
    let (ra, rb) = (ta_n, !tb_n);
    let top = |v: &[(i64, i64)]| -> Vec<i64> {
        v.iter().map(|b| if b.1 == i64::MIN { 0 } else { b.1 }).collect()
    };
    let (outer_a, _) = bounds(a, ra, &[], &[]);
    let (outer_b, _) = bounds(b, rb, &[], &[]);
    let (_, inner_a) = bounds(a, ra, &top(&outer_a), &[]);
    let (_, inner_b) = bounds(b, rb, &top(&outer_b), &[]);
    let shift: Vec<i64> = std::iter::zip(&inner_a, &inner_b)
        .map(|(x, y)| {
            if x.1 == i64::MIN || y.1 == i64::MIN {
                0
            } else {
                (x.1 - y.1).div_euclid(2)
            }
        })
        .collect();
    let negated: Vec<i64> = shift.iter().map(|s| -s).collect();
    let (window_a, _) = bounds(a, ra, &[], &shift);
    let (window_b, _) = bounds(b, rb, &[], &negated);
    let least = |v: &[(i64, i64)]| -> Vec<i64> {
        v.iter().map(|b| if b.0 == i64::MAX { 0 } else { b.0 }).collect()
    };
    let widest = |v: &[(i64, i64)]| {
        let spreads = v.iter().filter(|b| b.0 != i64::MAX).map(|b| b.1 - b.0);
        spreads.max().unwrap_or(0)
    };
    let (rows, cols) = (least(&window_a), least(&window_b));
    // A's entry (i, l) starts at rows[i] + s_l, B's (l, j) at cols[j] − s_l.
    let windows = |x: &View<'_, N>, outer_rows: bool, outer: &[i64], inner: Vec<i64>| {
        let (row, col) = if outer_rows {
            (outer.to_vec(), inner)
        } else {
            (inner, outer.to_vec())
        };
        Windows {
            lo: 0,
            row,
            col,
            ld: x.ld,
        }
    };
    Balanced {
        a: windows(a, ra, &rows, shift),
        b: windows(b, rb, &cols, negated),
        spread: (widest(&window_a), widest(&window_b)),
        rows,
        cols,
    }
}

/// Least and greatest `exponent − P − row_off[r] − col_off[c]` over the
/// non-zero entries of each stored row `r` and column `c` of `x` (an empty
/// offset list adds nothing; `(MAX, MIN)` where there are none), by column
/// ranges over `split`'s ways.
pub(super) fn exponent_bounds<const N: usize>(
    x: &View<'_, N>,
    row_off: &[i64],
    col_off: &[i64],
    split: &Split<'_>,
) -> [Vec<(i64, i64)>; 2] {
    const NONE: (i64, i64) = (i64::MAX, i64::MIN);
    let rows = Mutex::new(vec![NONE; x.rows]);
    let mut cols = vec![NONE; x.cols];
    let ways = split_ways(split).min(x.rows * x.cols / SCAN_PER_WAY).max(1);
    let per = x.cols.div_ceil(ways).max(1);
    let scan = |w: usize, cols: &mut [(i64, i64)]| {
        let mut local = vec![NONE; x.rows];
        for (c, bound) in (w * per..).zip(cols.iter_mut()) {
            let shift = col_off.get(c).copied().unwrap_or(0);
            let column = &x.data[c * x.ld..c * x.ld + x.rows];
            for (r, (row, value)) in local.iter_mut().zip(column).enumerate() {
                let (mut lo, mut hi) = NONE;
                if scan_exponent(value, &mut lo, &mut hi) == Some(true) {
                    let e = hi - shift - row_off.get(r).copied().unwrap_or(0);
                    *row = (row.0.min(e), row.1.max(e));
                    *bound = (bound.0.min(e), bound.1.max(e));
                }
            }
        }
        let mut rows = rows.lock().unwrap();
        for (a, b) in rows.iter_mut().zip(&local) {
            *a = (a.0.min(b.0), a.1.max(b.1));
        }
    };
    if ways <= 1 {
        scan(0, &mut cols);
    } else {
        ways_chunks(split, &mut cols, per, scan);
    }
    [rows.into_inner().unwrap(), cols]
}

/// Inner range `[lo, hi)` of `op(B)` (`k × n`) outside which column `j` is
/// zero, as a triangular factor's columns are: residue terms there are exact
/// zeros. `None` when every column spans the whole inner dimension.
pub(super) fn inner_reach<const N: usize>(
    b: &View<'_, N>,
    tb_n: bool,
    k: usize,
    n: usize,
) -> Option<Vec<(usize, usize)>> {
    let zero = |i: usize, j: usize| {
        let e = if tb_n { i + j * b.ld } else { j + i * b.ld };
        matches!(b.data[e].dyadic_view().kind, DyadicKind::Zero)
    };
    let reach: Vec<(usize, usize)> = (0..n)
        .map(|j| {
            let lo = (0..k).find(|&i| !zero(i, j)).unwrap_or(k);
            let hi = (lo..k).rev().find(|&i| !zero(i, j)).map_or(lo, |i| i + 1);
            (lo, hi)
        })
        .collect();
    reach.iter().any(|&(lo, hi)| hi - lo < k).then_some(reach)
}

/// Union of the non-empty inner ranges of a tile's columns; `(0, 0)` when
/// every column is zero.
pub(super) fn tile_reach(columns: &[(usize, usize)]) -> (usize, usize) {
    columns
        .iter()
        .filter(|&&(lo, hi)| lo < hi)
        .fold(None, |r: Option<(usize, usize)>, &(lo, hi)| {
            Some(r.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))))
        })
        .unwrap_or((0, 0))
}

/// Column bounds sharing each prime of a `primes`-prime group over the
/// split's ways when the primes alone leave ways idle: as many panels per
/// prime as idle ways need, at least [`PANEL_COLS`] wide and carrying
/// [`WAY_WORK`] each, balanced by the triangle's column heights. `[0, n]`
/// keeps whole primes.
pub(super) fn column_panels(
    shape: &GemmShape,
    upper_only: bool,
    primes: usize,
    split: &Split<'_>,
    reach: Option<&[(usize, usize)]>,
) -> Vec<usize> {
    let (m, n, k) = (shape.m, shape.n, shape.k);
    let ways = split_threads(split);
    let inner = |j: usize| reach.map_or(k, |r| r[j].1 - r[j].0);
    let weight = |j: usize| (if upper_only { (j + 1).min(m) } else { m } * inner(j)) as u128;
    let total: u128 = (0..n).map(weight).sum();
    let parts = ways
        .div_ceil(primes.max(1))
        .min(n / PANEL_COLS)
        .min((total / WAY_WORK).min(usize::MAX as u128) as usize);
    if parts <= 1 {
        return vec![0, n];
    }
    let mut bounds = vec![0];
    let mut acc = 0u128;
    for j in 0..n {
        acc += weight(j);
        if acc * parts as u128 >= total * bounds.len() as u128 && bounds.len() < parts && j + 1 < n
        {
            bounds.push(j + 1);
        }
    }
    bounds.push(n);
    bounds
}

/// Narrowest column panel of a shared prime product.
pub(super) const PANEL_COLS: usize = 32;

/// Residue products (one per prime and output) of one column block of a
/// stored-operand product (512 MiB of i32): a block still holds about a thousand
/// tile tasks (BFSS L13 t5: a 13155² contribution held 13 GB, zeroed and
/// unmapped on the caller's thread).
pub(super) const STORED_BLOCK: usize = 1 << 27;

/// Residue sums per row block of a product tile (1 MiB).
pub(super) const TILE_BLOCK: usize = 1 << 17;

/// Output tile and inner slice of a stored-operand product task. Each task
/// decodes its own rows of A and columns of B, so no prime group waits for
/// its slowest column panel and no way repacks whole operand panels from
/// memory for a narrow column range (BFSS L13 t5 on 64 threads: one prime's
/// column panels at a time ran the kernel at 25% of its one-thread rate). A
/// task's decoded slices, the kernel's packing and its sums fit in a core's
/// share of L3.
pub(super) const TILE_ROWS: usize = 512;
pub(super) const TILE_COLS: usize = 256;
pub(super) const TILE_DEPTH: usize = 256;

/// Upper triangle of `Σ_b Z_bᵀ·Y_b` with `Z_b = diag(d_b)·Y_b` rounded
/// entrywise, summed exactly across every block and rounded once into
/// `out[i + j*m]`. Block `b` is `(y, d, columns)`: `y` is column-major `w × q`
/// over its sorted global columns (`q = columns.len()`, any width `w`) and
/// `d` holds the `w` row scales; `Z` is formed while encoding, never stored.
///
/// Blocks sharing a column list form a class; within a class, local rows
/// with equal supports share one product. Rows of one support may be summed
/// in any order, so they are sorted by exponent window and cut into groups
/// of at most 256 rows. Each group encodes against its own window and
/// reconstructs its exact integer with its own primes: a few rows carrying
/// cancellation residues no longer widen every group's encoding and prime
/// count. Group integers are added exactly at their offsets from the lowest
/// group base, then rounded once.
pub(crate) fn gemm_blocks_upper<const N: usize>(
    m: usize,
    blocks: &[(&[F<N>], &[F<N>], &[usize])],
    out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    let width = |block: &(&[F<N>], &[F<N>], &[usize])| block.1.len();
    let mut first_row = Vec::with_capacity(blocks.len() + 1);
    first_row.push(0);
    for block in blocks {
        debug_assert_eq!(block.0.len(), width(block) * block.2.len());
        first_row.push(first_row.last().unwrap() + width(block));
    }
    // Blocks sharing a column list form one class.
    let mut classes: Vec<(&[usize], Vec<usize>)> = Vec::new();
    let mut block_class = vec![0usize; blocks.len()];
    {
        let mut index: HashMap<&[usize], usize> = HashMap::new();
        for (b, block) in blocks.iter().enumerate() {
            let class = *index.entry(block.2).or_insert_with(|| {
                classes.push((block.2, Vec::new()));
                classes.len() - 1
            });
            classes[class].1.push(b);
            block_class[b] = class;
        }
    }
    let split = split_plan(pool, u128::MAX);
    // Per-row windows `[lo_a, hi_a, lo_b, hi_b]` and per-class supports of
    // each local row (positions within the class columns), scanned across the pool.
    let total_rows = *first_row.last().unwrap();
    let mut windows = vec![[0i64; 4]; total_rows];
    let nclasses = classes.len();
    let scan_chunk = |range: std::ops::Range<usize>, win_slice: &mut [[i64; 4]]| -> Option<(i64, i64, Vec<Vec<Vec<bool>>>)> {
        let (mut lo_a, mut lo_b) = (i64::MAX, i64::MAX);
        let mut local_supports: Vec<Vec<Vec<bool>>> = vec![Vec::new(); nclasses];
        let base_row = first_row[range.start];
        for bi in range {
            let (y, d, columns) = blocks[bi];
            let q = columns.len();
            let w = d.len();
            let cs = &mut local_supports[block_class[bi]];
            if cs.len() < w {
                cs.resize(w, vec![false; q]);
            }
            let row_off = first_row[bi] - base_row;
            for local in 0..w {
                let (mut lb, mut hb) = (i64::MAX, i64::MIN);
                for c in 0..q {
                    let active = scan_exponent(&y[local + c * w], &mut lb, &mut hb)?;
                    cs[local][c] |= active;
                }
                // A rounded product's exponent is e_y + e_d or e_y + e_d - 1.
                let view = d[local].dyadic_view();
                let (la, ha) = match view.kind {
                    DyadicKind::Finite { .. } if lb <= hb => {
                        let e = view.exponent as i64;
                        (lb + e - 1, hb + e)
                    }
                    DyadicKind::Finite { .. } | DyadicKind::Zero => (i64::MAX, i64::MIN),
                    _ => return None,
                };
                (lo_a, lo_b) = (lo_a.min(la), lo_b.min(lb));
                win_slice[row_off + local] = [la, ha, lb, hb];
            }
        }
        Some((lo_a, lo_b, local_supports))
    };
    let scan_ways = split_ways(&split).min(blocks.len().div_ceil(64)).max(1);
    let (lo_a, lo_b, supports) = if scan_ways <= 1 || blocks.is_empty() {
        let Some(res) = scan_chunk(0..blocks.len(), &mut windows) else {
            return false;
        };
        res
    } else {
        let per = blocks.len().div_ceil(scan_ways);
        let mut parts: Vec<(std::ops::Range<usize>, &mut [[i64; 4]])> = Vec::with_capacity(scan_ways);
        let mut rest = windows.as_mut_slice();
        let mut b0 = 0;
        while b0 < blocks.len() {
            let b1 = (b0 + per).min(blocks.len());
            let rlen = first_row[b1] - first_row[b0];
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(rlen);
            rest = tail;
            parts.push((b0..b1, head));
            b0 = b1;
        }
        let scanned: Option<Vec<_>> = match &split {
            Split::Pool(p) => p.install(|| {
                parts
                    .into_par_iter()
                    .map(|(r, w)| scan_chunk(r, w))
                    .collect()
            }),
            _ => parts
                .into_par_iter()
                .map(|(r, w)| scan_chunk(r, w))
                .collect(),
        };
        let Some(scanned) = scanned else {
            return false;
        };
        let (mut lo_a, mut lo_b) = (i64::MAX, i64::MAX);
        let mut merged: Vec<Vec<Vec<bool>>> = vec![Vec::new(); nclasses];
        for (la, lb, part_sup) in scanned {
            lo_a = lo_a.min(la);
            lo_b = lo_b.min(lb);
            for (dst, src) in merged.iter_mut().zip(part_sup) {
                if dst.len() < src.len() {
                    dst.resize(src.len(), Vec::new());
                }
                for (dr, sr) in dst.iter_mut().zip(src) {
                    if dr.is_empty() {
                        *dr = sr;
                    } else {
                        for (d, s) in dr.iter_mut().zip(sr) {
                            *d |= s;
                        }
                    }
                }
            }
        }
        (lo_a, lo_b, merged)
    };
    if lo_a == i64::MAX || lo_b == i64::MAX {
        for j in 0..m {
            out[j * m..j * m + j + 1].fill(F::zero());
        }
        return true;
    }
    let timer = crate::receipt::start();
    struct Group {
        /// Global output columns and their positions in the blocks' columns.
        columns: Vec<usize>,
        positions: Vec<usize>,
        /// `(block, local row)` pairs.
        rows: Vec<(usize, usize)>,
        lo: (i64, i64),
        spread: (i64, i64),
        plan: Plan,
        cost: f64,
    }
    let precision = F::<N>::PRECISION_BITS as f64;
    let drop_bits = rns_drop_bits::<N>();
    let mut groups = Vec::new();
    for ((columns, members), class_supports) in classes.iter().zip(supports) {
        // A row's common support includes both operands across the class.
        // Equal supports share one product.
        let mut supports: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        for (local, support) in class_supports.into_iter().enumerate() {
            let positions: Vec<_> = support.into_iter().enumerate()
                .filter_map(|(c, active)| active.then_some(c)).collect();
            if positions.is_empty() {
                continue;
            }
            if let Some(at) = supports.iter().position(|(p, _)| p == &positions) {
                supports[at].1.push(local);
            } else {
                supports.push((positions, vec![local]));
            }
        }
        for (positions, locals) in supports {
            let global: Vec<usize> = positions.iter().map(|&c| columns[c]).collect();
            // Rows with a zero side contribute nothing.
            let mut ids: Vec<(usize, usize)> = members
                .iter()
                .flat_map(|&b| {
                    let w = width(&blocks[b]);
                    locals.iter().filter(move |&&local| local < w).map(move |&local| (b, local))
                })
                .filter(|&(b, local)| {
                    let w = windows[first_row[b] + local];
                    w[0] <= w[1] && w[2] <= w[3]
                })
                .collect();
            ids.sort_unstable_by_key(|&(b, local)| {
                let w = windows[first_row[b] + local];
                (w[0] + w[2], b, local)
            });
            for chunk in ids.chunks(256) {
                let (mut la, mut ha, mut lb, mut hb, mut top) =
                    (i64::MAX, i64::MIN, i64::MAX, i64::MIN, i64::MIN);
                for &(b, local) in chunk {
                    let w = windows[first_row[b] + local];
                    (la, ha, lb, hb) = (la.min(w[0]), ha.max(w[1]), lb.min(w[2]), hb.max(w[3]));
                    top = top.max(w[1] + w[3]);
                }
                // |Σ a·b| < k·2^(2p + top - la - lb) over the group's rows.
                let (la_eff, lb_eff) = (la + drop_bits, lb + drop_bits);
                let k = chunk.len();
                let needed =
                    2.0 * precision + (top - la_eff - lb_eff) as f64 + (k as f64).log2() + 3.0;
                let Some(plan) = Plan::new(k, needed) else {
                    crate::receipt::finish("rns.block_gemm", timer);
                    return false;
                };
                let cols = global.len() as f64;
                let cost = plan.count() as f64
                    * k as f64
                    * cols
                    * ((2.0 * precision + ((ha - la_eff) + (hb - lb_eff)) as f64).max(1.0) / 28.0
                        + cols / 2.0);
                groups.push(Group {
                    columns: global.clone(),
                    positions: positions.clone(),
                    rows: chunk.to_vec(),
                    lo: (la_eff, lb_eff),
                    spread: (ha - la_eff, hb - lb_eff),
                    plan,
                    cost,
                });
            }
        }
    }
    // Heaviest groups first; ways pull the next group, and the exact sums
    // do not depend on which way adds which group.
    groups.sort_by(|x, y| y.cost.total_cmp(&x.cost));
    // Group windows make any exponent spread encodable; only the shared exact
    // accumulator grows with it. Past SLOT_BUDGET, exact dots are cheaper.
    let Some(slots) = ChunkedSlots::new(
        m,
        groups.iter().map(|g| {
            (
                g.lo.0 as i128 + g.lo.1 as i128,
                g.plan.count().saturating_mul(g.plan.bits as usize),
            )
        }),
        &split,
        SLOT_BUDGET,
    ) else {
        crate::receipt::finish("rns.block_gemm", timer);
        return false;
    };
    let ways = split_ways(&split).min(groups.len()).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let build = |worker_id: usize| {
        crate::algebra::scratch::with_scratch(|sc: &mut (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)| {
            let (ar, br, product, temp) = sc;
            loop {
                if failed.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(group) = groups.get(index) else {
                    break;
                };
                let (cols, kr, plan) = (group.columns.len(), group.rows.len(), &group.plan);
                let len = kr * cols;
                let mut ca = ChunkMatrix::new::<N>(len, group.spread.0, plan, &Split::Serial);
                let mut cb = ChunkMatrix::new::<N>(len, group.spread.1, plan, &Split::Serial);
                for (j, &position) in group.positions.iter().enumerate() {
                    for (i, &(b, local)) in group.rows.iter().enumerate() {
                        let (y, d, _) = blocks[b];
                        let at = local + position * width(&blocks[b]);
                        let (a0, b0) = (chunk_slot(j * kr + i, ca.chunks), chunk_slot(j * kr + i, cb.chunks));
                        let z = y[at] * d[local];
                        if !z.is_finite() {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        }
                        fill_chunk(&z, &mut ca.e[a0..], ca.chunks, group.lo.0, ca.width);
                        fill_chunk(&y[at], &mut cb.e[b0..], cb.chunks, group.lo.1, cb.width);
                    }
                }
                let shape = GemmShape {
                    ta: b'T', tb: b'N', m: cols, n: cols, k: kr, lda: kr, ldb: kr,
                };
                let n = cols * (cols + 1) / 2;
                let mut acc = CrtAccumulator::new(plan, n, &[]);
                let wa = weights(plan, ca.width, ca.chunks);
                let wb = weights(plan, cb.width, cb.chunks);
                for q0 in (0..plan.count()).step_by(STREAM_GROUP) {
                    let q1 = (q0 + STREAM_GROUP).min(plan.count());
                    group_residues_with_weights(ca.view(), plan, &wa, q0, q1, ar);
                    group_residues_with_weights(cb.view(), plan, &wb, q0, q1, br);
                    product.resize((q1 - q0) * n, 0.0);
                    for (qi, q) in (q0..q1).enumerate() {
                        shape.prime_product(
                            plan, q,
                            &ar[qi * len..(qi + 1) * len],
                            &br[qi * len..(qi + 1) * len],
                            &mut product[qi * n..(qi + 1) * n], temp, true,
                        );
                    }
                    acc.add(plan, q0, q1, product, n, &Split::Serial);
                }
                let exp128 = group.lo.0 as i128 + group.lo.1 as i128;
                if group.columns.len() == m {
                    slots.add_full(acc, plan, exp128, worker_id);
                } else {
                    slots.add_columns(acc, plan, exp128, &group.columns);
                }
            }
        });
    };
    run_ways(&split, ways, build);
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        crate::receipt::finish("rns.block_gemm", timer);
        return false;
    }
    slots.finish(out, &split);
    crate::receipt::finish("rns.block_gemm", timer);
    true
}

/// Upper triangle of `Bᵀ·B` (`m × m`) for a row-major `k × m` operand `B`,
/// summed exactly across every row and rounded once into `out[i + j*m]`.
///
/// Active rows are sorted by exponent window and cut into 256-row groups so
/// wide scale disparities across rows (e.g., active vs inactive cones) keep
/// tight per-group encodings and minimal prime counts. Unlike
/// [`gemm_blocks_upper`], only one operand is encoded per group and rectangular
/// [`upper_blocks`] cover the upper triangle directly via lock-free `int_gemm`.
pub(crate) fn syrk_rows_upper<const N: usize>(
    m: usize,
    k: usize,
    b: &[F<N>],
    out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    debug_assert_eq!(b.len(), k * m);
    if m == 0 {
        return true;
    }
    syrk_rows_bounded(m, b, out, pool, SLOT_BUDGET)
}

/// Upper triangle of `bᵀ·b` restricted to columns `columns` (`0..=j` for `j in columns`),
/// written directly in packed column-major upper-triangle order into `out` of length
/// `tri(columns.end) - tri(columns.start)`. Encodes `b` once per 256-row exponent window
/// with zero strict-lower waste — ideal for MPI column-sharded border Schur updates.
pub(crate) fn syrk_rows_upper_packed_columns<const N: usize>(
    m: usize,
    k: usize,
    columns: std::ops::Range<usize>,
    b: &[F<N>],
    out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    let expected = k
        .checked_mul(m)
        .expect("syrk_rows_upper_packed_columns dimensions overflow");
    assert_eq!(b.len(), expected);
    assert!(columns.start <= columns.end && columns.end <= m);
    let tri = |n: usize| n * (n + 1) / 2;
    let first_tri = tri(columns.start);
    let total_out = tri(columns.end) - first_tri;
    assert_eq!(out.len(), total_out);
    if columns.is_empty() {
        return true;
    }
    let (mut start, mut end) = (columns.start, columns.end);
    let mut capacity = total_out;
    while start < columns.end {
        let slab_off = tri(start) - first_tri;
        let slab_len = tri(end) - tri(start);
        match syrk_columns_packed(
            m,
            start..end,
            &mut out[slab_off..slab_off + slab_len],
            pool,
            SLOT_BUDGET,
            |push| push(b),
        ) {
            Ok(()) => start = end,
            Err(limit) if limit >= columns.end && limit < slab_len => capacity = limit,
            Err(_) => return false,
        }
        if start == columns.end {
            break;
        }
        let remaining = tri(columns.end) - tri(start);
        let target = remaining.div_ceil(remaining.div_ceil(capacity));
        end = start + 1;
        while end < columns.end && tri(end + 1) - tri(start) <= target {
            end += 1;
        }
    }
    true
}

fn syrk_columns_packed<const N: usize>(
    m: usize,
    columns: std::ops::Range<usize>,
    out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
    max_slots: usize,
    generate: impl FnOnce(&mut dyn FnMut(&[F<N>]) -> bool) -> bool,
) -> Result<(), usize> {
    let timer = crate::receipt::start();
    let mut acc = None;
    let mut limit = 0;
    let ok = generate(&mut |rows| {
        accumulate_rows(
            m,
            columns.clone(),
            rows,
            pool,
            &mut acc,
            max_slots,
            &mut limit,
        )
    });
    if ok {
        if let Some(slots) = acc {
            slots.finish_packed(out, &split_plan(pool, u128::MAX));
        } else {
            out.fill(F::zero());
        }
    }
    crate::receipt::finish("rns.syrk_rows", timer);
    ok.then_some(()).ok_or(limit)
}

/// A resident operand can be replayed. If the exact exponent window
/// exceeds the slot budget, split the output triangle into column slabs
/// of similar area. Each entry still sees every input row before rounding.
pub(super) fn syrk_rows_bounded<const N: usize>(
    m: usize,
    b: &[F<N>],
    out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
    budget: usize,
) -> bool {
    let tri = |n: usize| n * (n + 1) / 2;
    let (mut start, mut end) = (0, m);
    let mut capacity = tri(m);
    while start < m {
        match syrk_columns(m, start..end, out, pool, budget, |push| push(b)) {
            Ok(()) => start = end,
            // A column cannot be split. A non-budget failure has no
            // suggested capacity and goes directly to exact dots.
            Err(limit) if limit >= m && limit < tri(end) - tri(start) => capacity = limit,
            Err(_) => return false,
        }
        if start == m {
            break;
        }
        let remaining = tri(m) - tri(start);
        let target = remaining.div_ceil(remaining.div_ceil(capacity));
        end = start + 1;
        while end < m && tri(end + 1) - tri(start) <= target {
            end += 1;
        }
    }
    true
}

/// Feed consecutive row panels into one integer accumulator. A window
/// failure leaves the caller free to rebuild the unrounded full operand.
pub(crate) fn syrk_panels<const N: usize>(
    m: usize,
    columns: std::ops::Range<usize>,
    out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
    saved_bytes: usize,
    generate: impl FnOnce(&mut dyn FnMut(&[F<N>]) -> bool) -> bool,
) -> bool {
    assert!(columns.start <= columns.end && columns.end <= m);
    if columns.is_empty() {
        return true;
    }
    // A streamed operand can trade its saved bytes for a wider accumulator.
    let max_slots = SLOT_BUDGET.saturating_add(saved_bytes / std::mem::size_of::<i128>());
    syrk_columns(m, columns, out, pool, max_slots, generate).is_ok()
}

fn syrk_columns<const N: usize>(
    m: usize,
    columns: std::ops::Range<usize>,
    out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
    max_slots: usize,
    generate: impl FnOnce(&mut dyn FnMut(&[F<N>]) -> bool) -> bool,
) -> Result<(), usize> {
    let timer = crate::receipt::start();
    let mut acc = None;
    let mut limit = 0;
    let ok = generate(&mut |rows| {
        accumulate_rows(
            m,
            columns.clone(),
            rows,
            pool,
            &mut acc,
            max_slots,
            &mut limit,
        )
    });
    if ok {
        if let Some(slots) = acc {
            slots.finish(out, &split_plan(pool, u128::MAX));
        } else {
            for j in columns {
                out[j * m..j * m + j + 1].fill(F::zero());
            }
        }
    }
    crate::receipt::finish("rns.syrk_rows", timer);
    ok.then_some(()).ok_or(limit)
}

// Per-worker allowance measured in i32 entries.
const TILED_PROD_LIMIT: usize = 8 << 20;

struct RowGroup {
    rows: Vec<usize>,
    lo: i64,
    spread: i64,
    plan: Plan,
    cost: f64,
}

fn accumulate_rows<const N: usize>(
    m: usize,
    columns: std::ops::Range<usize>,
    b: &[F<N>],
    pool: Option<&rayon::ThreadPool>,
    acc: &mut Option<ChunkedSlots>,
    max_slots: usize,
    limit: &mut usize,
) -> bool {
    debug_assert!(m > 0 && b.len() % m == 0);
    let k = b.len() / m;
    let split = split_plan(pool, u128::MAX);
    let scan_row = |row: &[F<N>]| -> Option<[i64; 2]> {
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        for v in row {
            scan_exponent(v, &mut lo, &mut hi)?;
        }
        Some([lo, hi])
    };
    let windows: Option<Vec<[i64; 2]>> = match &split {
        Split::Serial => b.chunks_exact(m).map(scan_row).collect(),
        Split::Pool(p) => p.install(|| b.par_chunks_exact(m).map(scan_row).collect()),
        Split::Ways(_) => b.par_chunks_exact(m).map(scan_row).collect(),
    };
    let Some(windows) = windows else {
        return false;
    };
    let mut ids: Vec<usize> = (0..k).filter(|&r| windows[r][0] <= windows[r][1]).collect();
    if ids.is_empty() {
        return true;
    }
    ids.sort_unstable_by_key(|&r| (windows[r][0], r));
    let precision = F::<N>::PRECISION_BITS as f64;
    let drop_bits = rns_drop_bits::<N>();
    let eff_precision = (F::<N>::PRECISION_BITS as i64 - drop_bits).max(1) as f64;
    let cols_f = m as f64;
    let outputs = columns.end * (columns.end + 1) / 2 - columns.start * (columns.start + 1) / 2;
    let total_ways = split_ways(&split).max(1);
    // A wide pool should not have to choose between too few row groups
    // and small inner products. Share each cache-sized group among a few
    // workers, with independent groups in flight on the same pool.
    let est_primes = (2.0 * eff_precision / 27.0).ceil() as usize;
    let wide_pool = matches!(split, Split::Pool(_)) && (total_ways >= 16 || m >= 384);
    let partial = columns.len() != m;
    let by_prime =
        partial || (m >= 96 && total_ways >= 8 && (wide_pool || k < total_ways.saturating_mul(64)));
    let likely_shared =
        by_prime || (total_ways > 1 && est_primes.saturating_mul(outputs) > TILED_PROD_LIMIT);
    // Paired AVX2 products accumulate two signed i16 planes in i32.
    // Their exact dot-product bound allows deeper groups per CRT pass.
    #[cfg(target_arch = "x86_64")]
    let shared_depth = if by_prime && paired::supported() {
        paired::MAX_DEPTH
    } else {
        256
    };
    #[cfg(not(target_arch = "x86_64"))]
    let shared_depth = 256;
    let max_group_rows = if likely_shared {
        shared_depth
    } else {
        ids.len()
            .div_ceil(total_ways.saturating_mul(2))
            .clamp(64, 256)
    };
    // Price the whole exponent band, including residue reconstruction.
    // An extreme leading row must not set the prime count of all later rows.
    // Rows are sorted by the low exponent; track the other endpoint as the
    // candidate grows. Eight-row cuts retain contiguous microkernel strips;
    // an exponent jump may also end a group early.
    let nrows = ids.len();
    let mut best = vec![(u64::MAX, 0usize); nrows + 1];
    best[nrows] = (0, nrows);
    for pos in (0..nrows).rev() {
        let [lo, mut hi] = windows[ids[pos]];
        if pos % 8 != 0 {
            let [a, b] = windows[ids[pos - 1]];
            if lo - a < 32 && (hi - b).abs() < 32 {
                continue;
            }
        }
        for end in pos + 1..=nrows.min(pos + max_group_rows) {
            hi = hi.max(windows[ids[end - 1]][1]);
            if hi - lo > MAX_SPREAD {
                break;
            }
            if best[end].0 == u64::MAX {
                continue;
            }
            let depth = end - pos;
            let int_bits = (F::<N>::PRECISION_BITS as i64 - drop_bits + (hi - lo)).max(1) as u64;
            let bits = 2 * int_bits + ceil_log2(depth) as u64 + 3;
            let primes = bits.div_ceil(prime_bits(depth) as u64);
            // One k-deep product per prime, followed by a roughly square
            // prime-to-limb transform and the reduction of its digits.
            let cost = best[end].0 + primes * (depth as u64 + primes + 32);
            if cost <= best[pos].0 {
                best[pos] = (cost, end);
            }
        }
    }
    if best[0].0 == u64::MAX {
        return false;
    }
    let mut groups = Vec::with_capacity(nrows.div_ceil(max_group_rows));
    let mut pos = 0;
    while pos < nrows {
        let end = best[pos].1;
        let kr = end - pos;
        let lo_raw = windows[ids[pos]][0];
        let spread_raw = ids[pos..end].iter().map(|&r| windows[r][1]).max().unwrap() - lo_raw;
        let lo = lo_raw + drop_bits;
        let spread = spread_raw - drop_bits;
        let needed = 2.0 * (precision + spread as f64) + (kr as f64).log2() + 3.0;
        #[cfg(target_arch = "x86_64")]
        let narrow = by_prime.then(|| paired::try_plan(kr, needed)).flatten();
        #[cfg(not(target_arch = "x86_64"))]
        let narrow: Option<Plan> = None;
        let Some(plan) = narrow.or_else(|| Plan::new(kr, needed)) else {
            return false;
        };
        let chunk = &ids[pos..end];
        pos = end;
        let cost = plan.count() as f64
            * kr as f64
            * cols_f
            * ((precision + spread as f64).max(1.0) / 28.0 + cols_f / 2.0);
        groups.push(RowGroup {
            rows: chunk.to_vec(),
            lo,
            spread,
            plan,
            cost,
        });
    }
    groups.sort_by(|x, y| y.cost.total_cmp(&x.cost));
    let bounds = groups.iter().map(|g| {
        (
            2i128 * g.lo as i128,
            g.plan.count().saturating_mul(g.plan.bits as usize),
        )
    });
    if let Some(slots) = acc {
        if slots.widen(bounds, &split).is_none() {
            return false;
        }
    } else {
        *acc = ChunkedSlots::for_columns(m, columns.clone(), bounds.clone(), &split, max_slots);
        if acc.is_none() {
            *limit = ChunkedSlots::capacity(bounds, max_slots).unwrap_or(0);
        }
    }
    let Some(slots) = acc.as_ref() else {
        return false;
    };
    // Run upper-triangle SYRK tiles for prime `q` and pass each tile's `(rr, cc, tile_buf)`
    // to `store`. Shared between the tiled-`i32` and streamed-`f64` paths.
    fn run_upper_tiles(
        tiles: &[(std::ops::Range<usize>, std::ops::Range<usize>)],
        bq: &[f64],
        kr: usize,
        tile_buf: &mut [f64],
        mut store: impl FnMut(&std::ops::Range<usize>, &std::ops::Range<usize>, &mut [f64]),
    ) {
        for (rr, cc) in tiles {
            let (height, cols) = (rr.len(), cc.len());
            let buf = &mut tile_buf[..height * cols];
            int_gemm(
                b'T',
                b'N',
                height,
                cols,
                kr,
                &bq[rr.start * kr..],
                kr,
                &bq[cc.start * kr..],
                kr,
                buf,
                height,
            );
            store(rr, cc, buf);
        }
    }
    let max_count = groups.iter().map(|g| g.plan.count()).max().unwrap_or(0);
    let table = max_count.saturating_mul(outputs);
    if by_prime || (total_ways > 1 && table > TILED_PROD_LIMIT) {
        // Share the residue table, with at most the old private-table
        // budget over all teams. Nested board callers keep their grant.
        let teams = if matches!(split, Split::Pool(_)) {
            let budget = total_ways.saturating_mul(TILED_PROD_LIMIT);
            // A paired team holds the CRT table and up to half its
            // input planes. Charge both in i32 units and reserve half
            // the workspace for tiles and the rest of the solver.
            let team_limit = if shared_depth > 256 && by_prime {
                let planes = max_group_rows * m * max_count.div_ceil(2);
                (budget / 2) / table.saturating_add(planes).max(1)
            } else {
                budget / table.max(1)
            };
            // Keep several ways per table. More simultaneous groups
            // multiply both the high-water RSS and last-level cache traffic.
            (total_ways / 4)
                .min(groups.len())
                .min(team_limit)
                .max(1)
        } else {
            1
        };
        // Use the fewest live tables that still cover the groups in the
        // same number of rounds. Start big groups in stable scratch slots
        // so the largest table does not migrate between steps.
        let rounds = groups.len().div_ceil(teams);
        let teams = groups.len().div_ceil(rounds);
        let next = std::sync::atomic::AtomicUsize::new(teams);
        let share = groups.iter().map(|g| g.cost).sum::<f64>() / total_ways as f64;
        let tiles = row_group_tiles(columns);
        let run = |(i, buf): (usize, &mut RowBuffers)| {
            let rest = std::iter::from_fn(|| {
                let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (j < groups.len()).then_some(j)
            });
            for idx in std::iter::once(i).chain(rest) {
                let group = &groups[idx];
                // Expose more tiles to idle workers in a short last round.
                let active = teams.min(groups.len() - (idx / teams) * teams);
                // Even a heavy group stays within the caller's grant.
                let ways = total_ways
                    .div_ceil(active)
                    .max((group.cost / share).ceil() as usize)
                    .min(total_ways);
                let sub = Split::Ways(ways);
                let team = if teams == 1 { &split } else { &sub };
                row_product(m, b, group, &tiles, slots, team, buf);
            }
        };
        if let Split::Pool(p) = &split {
            // The caller owns the team scratch across windows and IPM
            // steps. Worker-local copies would eventually pin one large
            // table on every stealing worker.
            crate::algebra::scratch::with_scratch(|work: &mut Vec<RowBuffers>| {
                if work.len() < teams {
                    work.resize_with(teams, RowBuffers::default);
                }
                if teams == 1 {
                    run((0, &mut work[0]));
                } else {
                    p.install(|| work[..teams].par_iter_mut().enumerate().for_each(run));
                }
            });
        } else {
            run((0, &mut RowBuffers::default()));
        }
        return true;
    }
    let mut tiles = Vec::new();
    upper_blocks(0..columns.end, &mut tiles);
    debug_assert!(!partial, "partial column ranges take the by_prime path");
    let largest_tile = tiles
        .iter()
        .map(|(rr, cc)| rr.len() * cc.len())
        .max()
        .unwrap_or(0);
    let ways = total_ways.min(groups.len()).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let build = |worker_id: usize| {
        crate::algebra::scratch::with_scratch(
            |sc: &mut (Vec<f64>, Vec<f64>, Vec<i32>, Vec<i128>, Vec<f64>)| {
                let (br, product, prod_i32, delta, tile_buf) = sc;
                if tile_buf.len() < largest_tile {
                    tile_buf.resize(largest_tile, 0.0);
                }
                loop {
                    let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(group) = groups.get(index) else {
                        break;
                    };
                    let (kr, plan) = (group.rows.len(), &group.plan);
                    let len = kr * m;
                    let mut cb = ChunkMatrix::new::<N>(len, group.spread, plan, &Split::Serial);
                    // Tile `j0..j1` outer (64 columns) and `r in group.rows` middle
                    // with `j` inner so `b[r * m + j0..j1]` streams sequentially at
                    // unit stride (1 TLB entry per scattered row instead of 256+).
                    for j0 in (0..m).step_by(64) {
                        let j1 = (j0 + 64).min(m);
                        for (i, &r) in group.rows.iter().enumerate() {
                            let row = &b[r * m..r * m + j1];
                            for j in j0..j1 {
                                let b0 = chunk_slot(j * kr + i, cb.chunks);
                                fill_chunk(&row[j], &mut cb.e[b0..], cb.chunks, group.lo, cb.width);
                            }
                        }
                    }
                    debug_assert!(kr <= plan.k_chunk);
                    let wb = weights(plan, cb.width, cb.chunks);
                    let count = plan.count();
                    if count.saturating_mul(outputs) <= TILED_PROD_LIMIT {
                        if prod_i32.len() < count * outputs {
                            prod_i32.resize(count * outputs, 0);
                        }
                        for q0 in (0..count).step_by(STREAM_GROUP) {
                            let q1 = (q0 + STREAM_GROUP).min(count);
                            group_residues_with_weights(cb.view(), plan, &wb, q0, q1, br);
                            for (qi, q) in (q0..q1).enumerate() {
                                let bq = &br[qi * len..(qi + 1) * len];
                                let cq = &mut prod_i32[q * outputs..(q + 1) * outputs];
                                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                                run_upper_tiles(&tiles, bq, kr, tile_buf, |rr, cc, buf| {
                                    let height = rr.len();
                                    for (jc, col) in cc.clone().enumerate() {
                                        let end = rr.end.min(col + 1);
                                        let offset = col * (col + 1) / 2;
                                        reduce_to_i32(
                                            &mut cq[offset + rr.start..offset + end],
                                            &buf[jc * height..jc * height + (end - rr.start)],
                                            p,
                                            pinv,
                                            true,
                                        );
                                    }
                                });
                            }
                        }
                        slots.add_full_tiled(
                            plan,
                            &prod_i32[..count * outputs],
                            2i128 * group.lo as i128,
                            worker_id,
                            delta,
                        );
                    } else {
                        let mut acc = CrtAccumulator::new(plan, outputs, &[]);
                        for q0 in (0..count).step_by(STREAM_GROUP) {
                            let q1 = (q0 + STREAM_GROUP).min(count);
                            group_residues_with_weights(cb.view(), plan, &wb, q0, q1, br);
                            product.resize((q1 - q0) * outputs, 0.0);
                            for (qi, q) in (q0..q1).enumerate() {
                                let bq = &br[qi * len..(qi + 1) * len];
                                let cq = &mut product[qi * outputs..(qi + 1) * outputs];
                                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                                run_upper_tiles(&tiles, bq, kr, tile_buf, |rr, cc, buf| {
                                    let height = rr.len();
                                    if rr.end <= cc.start + 1 {
                                        reduce_slice(buf, p, pinv);
                                        for (jc, col) in cc.clone().enumerate() {
                                            let offset = col * (col + 1) / 2;
                                            cq[offset + rr.start..offset + rr.end].copy_from_slice(
                                                &buf[jc * height..jc * height + height],
                                            );
                                        }
                                    } else {
                                        for (jc, col) in cc.clone().enumerate() {
                                            let end = rr.end.min(col + 1);
                                            let offset = col * (col + 1) / 2;
                                            let src =
                                                &mut buf[jc * height..jc * height + (end - rr.start)];
                                            reduce_slice(src, p, pinv);
                                            cq[offset + rr.start..offset + end].copy_from_slice(src);
                                        }
                                    }
                                });
                            }
                            acc.add(plan, q0, q1, product, outputs, &Split::Serial);
                        }
                        slots.add_full(acc, plan, 2i128 * group.lo as i128, worker_id);
                    }
                }
            },
        );
    };
    run_ways(&split, ways, build);
    true
}

/// Tile the actual column range of this rank. Full rectangles are
/// multiples of the 12×4 FMA kernel. Only a narrow strip on the diagonal
/// computes any entries below it; the caller discards those entries.
pub(super) fn row_group_tiles(
    columns: std::ops::Range<usize>,
) -> Vec<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    const ROWS: usize = 144;
    const COLS: usize = 128;
    const DIAGONAL: usize = 32;
    let mut tiles = Vec::new();
    for j in columns.clone().step_by(COLS) {
        let end = (j + COLS).min(columns.end);
        for i in (0..j).step_by(ROWS) {
            tiles.push((i..(i + ROWS).min(j), j..end));
        }
        for k in (j..end).step_by(DIAGONAL) {
            let last = (k + DIAGONAL).min(end);
            tiles.push((j..last, k..last));
        }
    }
    // The leading tile also sets the size of each worker's scratch.
    tiles.sort_unstable_by_key(|(r, c)| std::cmp::Reverse(r.len() * c.len()));
    tiles
}

#[derive(Default)]
struct RowBuffers {
    digits: Vec<f64>,
    residues: Vec<f64>,
    product: Vec<i32>,
}

// Balance at least two passes to limit live residue planes. Subdivide
// wider operands to keep the buffer within 64 MiB (or one plane).
pub(super) fn paired_batch(count: usize, extent: usize) -> usize {
    let capacity = (8 * GROUP_SCRATCH_BYTES / (extent * std::mem::size_of::<f64>())).max(1);
    count.div_ceil(count.div_ceil(capacity).max(2))
}

/// A team owns one residue table, reused across row groups. Exact signed
/// CRT sums commute, so only the chunk updates need to synchronize.
fn row_product<const N: usize>(
    stride: usize,
    b: &[F<N>],
    group: &RowGroup,
    tiles: &[(std::ops::Range<usize>, std::ops::Range<usize>)],
    slots: &ChunkedSlots,
    split: &Split<'_>,
    buffers: &mut RowBuffers,
) {
    let total_ways = split_ways(split);
    let m = slots.columns.end;
    let first = slots.columns.start * (slots.columns.start + 1) / 2;
    let outputs = slots.outputs;
    let largest_tile = tiles[0].0.len() * tiles[0].1.len();
    let RowBuffers {
        digits,
        residues: br,
        product: prod_i32,
    } = buffers;
    let n_tiles = tiles.len();
    let (kr, plan) = (group.rows.len(), &group.plan);
    #[cfg(target_arch = "x86_64")]
    let narrow = paired::applies(plan);
    #[cfg(not(target_arch = "x86_64"))]
    let narrow = false;
    // Padding digits are zeroed with the whole panel below.
    let kr = if narrow { kr.next_multiple_of(8) } else { kr };
    let len = kr * m;
    let extent = if narrow { len / 2 } else { len };
    let (cb_chunks, cb_width) = ChunkMatrix::layout::<N>(group.spread, plan);
    if !narrow {
        let col_blocks = m.div_ceil(PANEL);
        let digit_len = len.next_multiple_of(PANEL) * cb_chunks;
        if digits.len() < digit_len {
            *digits = vec![0.0; digit_len];
        }
        let cb_ptr = SendValues(digits.as_mut_ptr());
        let fill_ways = total_ways.min(col_blocks).max(1);
        run_ways(split, fill_ways, |w| {
            let b0 = w * col_blocks / fill_ways;
            let b1 = (w + 1) * col_blocks / fill_ways;
            for blk in b0..b1 {
                let j0 = blk * PANEL;
                let j1 = (j0 + PANEL).min(m);
                let r0 = j0 * kr;
                let r1 = j1 * kr;
                let e_start = r0 * cb_chunks;
                let e_end = r1.div_ceil(PANEL) * PANEL * cb_chunks;
                // SAFETY: `j0` is a multiple of `PANEL` (hence `r0` is a multiple of `PANEL`),
                // and `j1` is either a multiple of `PANEL` or `m`, so each block `blk` owns
                // a strictly disjoint panel range `[e_start, e_end)` of `digits`.
                let blk_e = unsafe {
                    std::slice::from_raw_parts_mut(cb_ptr.get().add(e_start), e_end - e_start)
                };
                // Zero only the panel about to receive sparse digits.
                blk_e.fill(0.0);
                for (i, &r) in group.rows.iter().enumerate() {
                    let row = &b[r * stride..r * stride + j1];
                    for j in j0..j1 {
                        let b0_slot = chunk_slot(j * kr + i, cb_chunks);
                        fill_chunk(
                            &row[j],
                            &mut blk_e[b0_slot - e_start..],
                            cb_chunks,
                            group.lo,
                            cb_width,
                        );
                    }
                }
            }
        });
    }
    debug_assert!(kr <= plan.k_chunk);
    let wb = weights(plan, cb_width, cb_chunks);
    let count = plan.count();
    let prod_len = count * outputs;
    if prod_i32.len() < prod_len {
        *prod_i32 = vec![0; prod_len];
    }
    let prod_ptr = SendValues(prod_i32.as_mut_ptr());
    let res_ways = total_ways.min(len.div_ceil(PANEL)).max(1);
    let batch = if narrow {
        // Splitting the triangle already repeats the encoding of each
        // prefix. For a single team, keep all paired planes if they and
        // the product fit in the same half-budget used to size teams.
        let budget = total_ways.saturating_mul(TILED_PROD_LIMIT / 2);
        if slots.columns.len() < stride
            && matches!(split, Split::Pool(_))
            && len.saturating_add(outputs).saturating_mul(count) <= budget
        {
            count
        } else {
            paired_batch(count, extent)
        }
    } else {
        stream_group_cap(extent.div_ceil(total_ways.min(2)))
    };
    for q0 in (0..count).step_by(batch) {
        let q1 = (q0 + batch).min(count);
        let g_cnt = q1 - q0;
        if br.len() < g_cnt * extent {
            *br = vec![0.0; g_cnt * extent];
        }
        let br_ptr = SendValues(br.as_mut_ptr());
        run_ways(split, res_ways, |w| {
            let (r0, r1) = panel_rows(len, res_ways, w);
            if r0 >= r1 {
                return;
            }
            // Each worker owns the same disjoint panel interval of
            // every prime. Emit each residue once into its final slice.
            #[cfg(target_arch = "x86_64")]
            if narrow {
                // Reuse a small transposed panel instead of retaining all
                // digits alongside the two signed residue planes.
                let mut tmp = take_scratch(PANEL * cb_chunks);
                for r in (r0..r1).step_by(PANEL) {
                    let take = PANEL.min(r1 - r);
                    tmp.fill(0.0);
                    let c0 = r / kr;
                    let c1 = (r + take - 1) / kr;
                    if c0 < c1 {
                        // Multiple columns in this panel: iterate rows outer so
                        // `b[row_r * stride + col]` streams contiguously in L1.
                        for (row, &row_r) in group.rows.iter().enumerate() {
                            let brow = &b[row_r * stride..];
                            for col in c0..=c1 {
                                let pos = col * kr + row;
                                if pos >= r && pos < r + take {
                                    fill_chunk(
                                        &brow[col],
                                        &mut tmp[pos - r..],
                                        cb_chunks,
                                        group.lo,
                                        cb_width,
                                    );
                                }
                            }
                        }
                    } else {
                        let column = c0;
                        let row = r % kr;
                        let used = group.rows.len().saturating_sub(row).min(take);
                        for t in 0..used {
                            let j = group.rows[row + t] * stride + column;
                            fill_chunk(
                                &b[j],
                                &mut tmp[t..],
                                cb_chunks,
                                group.lo,
                                cb_width,
                            );
                        }
                    }
                    let stream = ChunkView {
                        e: &tmp,
                        len: take,
                        chunks: cb_chunks,
                        width: cb_width,
                    };
                    panel_residues_with_weights(stream, plan, &wb, q0, q1, |qi, start, values| {
                        // SAFETY: disjoint panels, prime planes and worker
                        // intervals. All strides and tails are 8-aligned.
                        unsafe {
                            paired::encode(
                                values,
                                br_ptr.get().add(qi * extent),
                                r + start,
                                len,
                                q0 + qi,
                            );
                        }
                    });
                }
                release_buffer(tmp);
                return;
            }
            let view = ChunkView {
                e: &digits[r0 * cb_chunks..r1.next_multiple_of(PANEL) * cb_chunks],
                len: r1 - r0,
                chunks: cb_chunks,
                width: cb_width,
            };
            panel_residues_with_weights(view, plan, &wb, q0, q1, |qi, offset, values| {
                debug_assert!(qi < g_cnt && offset + values.len() <= r1 - r0);
                // SAFETY: [r0, r1) is exclusive to this worker, and
                // values is a temporary independent of the output.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        values.as_ptr(),
                        br_ptr.get().add(qi * len + r0 + offset),
                        values.len(),
                    );
                }
            });
        });
        let total_jobs = g_cnt * n_tiles;
        let next_job = std::sync::atomic::AtomicUsize::new(0);
        let gemm_ways = total_ways.min(total_jobs).max(1);
        let br_ref: &[f64] = &br[..g_cnt * extent];
        run_ways(split, gemm_ways, |_| {
            let mut tile_buf = take_scratch(largest_tile);
            #[cfg(target_arch = "x86_64")]
            let mut strip = Vec::new();
            loop {
                let job = next_job.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if job >= total_jobs {
                    break;
                }
                let qi = job / n_tiles;
                let ti = job % n_tiles;
                let q = q0 + qi;
                let (rr, cc) = &tiles[ti];
                let height = rr.len();
                let cols = cc.len();
                let bq = &br_ref[qi * extent..(qi + 1) * extent];
                let buf = &mut tile_buf[..height * cols];
                if narrow {
                    #[cfg(target_arch = "x86_64")]
                    paired::multiply(bq, rr.start, cc.start, height, cols, kr, q, buf, &mut strip);
                } else {
                    int_gemm(
                        b'T',
                        b'N',
                        height,
                        cols,
                        kr,
                        &bq[rr.start * kr..],
                        kr,
                        &bq[cc.start * kr..],
                        kr,
                        buf,
                        height,
                    );
                }
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                let base_q = q * outputs;
                for (jc, col) in cc.clone().enumerate() {
                    let end = rr.end.min(col + 1);
                    let offset = base_q + col * (col + 1) / 2 - first;
                    // SAFETY: Each (prime, upper entry) belongs to one row-group tile.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            prod_ptr.get().add(offset + rr.start),
                            end - rr.start,
                        )
                    };
                    reduce_to_i32(
                        dst,
                        &buf[jc * height..jc * height + (end - rr.start)],
                        p,
                        pinv,
                        true,
                    );
                }
            }
            release_buffer(tile_buf);
        });
    }
    slots.add_full_tiled_split(plan, &prod_i32[..prod_len], 2i128 * group.lo as i128, split);
}

/// Widest diagonal leaf of [`upper_blocks`].
pub(super) const TRIANGLE_LEAF: usize = 64;

/// `(rows, columns)` rectangles covering the upper triangle of an `n × n`
/// product over `range`: each halving, cut at a multiple of 32 columns,
/// takes the off-diagonal rectangle whole, so most products are large, and
/// the diagonal leaves (at most [`TRIANGLE_LEAF`] wide) go in 32-column
/// tiles of the rows above them, with the multiplies of plain 32-column
/// tiles. Against those tiles at full height, four concurrent Accelerate
/// ways ran a 512-row block 1–7% faster for m = 101…320 and 8–13% for
/// m = 640…1024; square leaves and unaligned halves were 15% slower at
/// m ≤ 200.
pub(super) fn upper_blocks(
    range: std::ops::Range<usize>,
    out: &mut Vec<(std::ops::Range<usize>, std::ops::Range<usize>)>,
) {
    const TILE: usize = 32;
    if range.len() <= TRIANGLE_LEAF {
        for j0 in range.clone().step_by(TILE) {
            let j1 = (j0 + TILE).min(range.end);
            out.push((range.start..j1, j0..j1));
        }
        return;
    }
    let half = range.start + (range.len() / 2).next_multiple_of(TILE);
    upper_blocks(range.start..half, out);
    out.push((range.start..half, half..range.end));
    upper_blocks(half..range.end, out);
}

/// Shape of one per-prime product `op(A)·op(B)`.
#[derive(Clone, Copy)]
pub(super) struct GemmShape {
    pub(super) ta: u8,
    pub(super) tb: u8,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) lda: usize,
    pub(super) ldb: usize,
}

impl GemmShape {
    /// Exact residue product for prime `q` into `cq` (`m × n`), reduced; the
    /// inner dimension is chunked so every binary64 sum stays below 2^53.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prime_product(
        &self,
        plan: &Plan,
        q: usize,
        aq: &[f64],
        bq: &[f64],
        cq: &mut [f64],
        part: &mut Vec<f64>,
        upper_only: bool,
    ) {
        self.prime_columns(plan, q, aq, bq, cq, part, upper_only, 0..self.n, None);
    }

    /// Output offset of column `j` in the requested layout: column-major
    /// `m × n`, or the packed upper triangle.
    pub(super) fn column_offset(&self, j: usize, upper_only: bool) -> usize {
        let m = self.m;
        match upper_only {
            false => j * m,
            true if j < m => j * (j + 1) / 2,
            true => m * (m + 1) / 2 + (j - m) * m,
        }
    }

    /// Shared tile driver for [`Self::prime_columns`] and [`Self::prime_columns_i32`].
    #[allow(clippy::too_many_arguments)]
    fn for_prime_column_tiles<D>(
        &self,
        plan: &Plan,
        aq: &[f64],
        bq: &[f64],
        cq: &mut [D],
        part: &mut Vec<f64>,
        upper_only: bool,
        columns: std::ops::Range<usize>,
        reach: Option<&[(usize, usize)]>,
        mut zero_range: impl FnMut(&mut [D], usize, usize),
        mut commit_tile: impl FnMut(&mut [D], usize, usize, usize, usize, bool, &mut [f64]),
        mut finish_tile: impl FnMut(&mut [D], usize, usize, bool),
    ) {
        const TILE: usize = 32;
        let (ta_n, tb_n) = (
            self.ta.to_ascii_uppercase() == b'N',
            self.tb.to_ascii_uppercase() == b'N',
        );
        let (m, k) = (self.m, self.k);
        let (first, n) = (columns.start, columns.len());
        let tile = match reach {
            None => (m / (TILE * TILE)).clamp(1, 8) * TILE,
            Some(_) => TILE,
        };
        let block = TILE_BLOCK / tile;
        let base = self.column_offset(first, upper_only);
        ensure_scratch(part, block.min(m) * tile.min(n));
        for j0 in (first..columns.end).step_by(tile) {
            let cols = tile.min(columns.end - j0);
            let height = if upper_only { m.min(j0 + cols) } else { m };
            let (k_lo, k_hi) = match reach {
                None => (0, k),
                Some(r) => tile_reach(&r[j0..j0 + cols]),
            };
            let c0 = self.column_offset(j0, upper_only) - base;
            let c1 = self.column_offset(j0 + cols, upper_only) - base;
            if k_lo == k_hi {
                zero_range(cq, c0, c1);
                continue;
            }
            for i0 in (0..height).step_by(block) {
                let rows = block.min(height - i0);
                for k0 in (k_lo..k_hi).step_by(plan.k_chunk) {
                    let kc = plan.k_chunk.min(k_hi - k0);
                    let a_off = if ta_n {
                        i0 + k0 * self.lda
                    } else {
                        k0 + i0 * self.lda
                    };
                    let b_off = if tb_n {
                        k0 + j0 * self.ldb
                    } else {
                        j0 + k0 * self.ldb
                    };
                    int_gemm(
                        self.ta,
                        self.tb,
                        rows,
                        cols,
                        kc,
                        &aq[a_off..],
                        self.lda,
                        &bq[b_off..],
                        self.ldb,
                        &mut part[..rows * cols],
                        rows,
                    );
                    commit_tile(cq, j0, cols, i0, rows, k0 == k_lo, &mut part[..rows * cols]);
                }
            }
            finish_tile(cq, c0, c1, k_hi - k_lo > plan.k_chunk);
        }
    }

    /// [`Self::prime_product`] restricted to output `columns`, written to
    /// `cq` from the first column's offset.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prime_columns(
        &self,
        plan: &Plan,
        q: usize,
        aq: &[f64],
        bq: &[f64],
        cq: &mut [f64],
        part: &mut Vec<f64>,
        upper_only: bool,
        columns: std::ops::Range<usize>,
        reach: Option<&[(usize, usize)]>,
    ) {
        let base = self.column_offset(columns.start, upper_only);
        let (p, pinv) = (plan.p[q], plan.pinv[q]);
        self.for_prime_column_tiles(
            plan,
            aq,
            bq,
            cq,
            part,
            upper_only,
            columns,
            reach,
            |cq, c0, c1| cq[c0..c1].fill(0.0),
            |cq, j0, cols, i0, rows, overwrite, tile| {
                if !upper_only || i0 + rows <= j0 + 1 {
                    reduce_slice(tile, p, pinv);
                    for j in 0..cols {
                        let offset = self.column_offset(j0 + j, upper_only) - base;
                        let src = &tile[j * rows..(j + 1) * rows];
                        let dst = &mut cq[offset + i0..offset + i0 + rows];
                        if overwrite {
                            dst.copy_from_slice(src);
                        } else {
                            for (d, &s) in dst.iter_mut().zip(src) {
                                *d += s;
                            }
                        }
                    }
                } else {
                    for j in 0..cols {
                        let column = j0 + j;
                        let offset = self.column_offset(column, upper_only) - base;
                        let end = (i0 + rows).min(column + 1);
                        if end <= i0 {
                            continue;
                        }
                        let len = end - i0;
                        let src = &mut tile[j * rows..j * rows + len];
                        reduce_slice(src, p, pinv);
                        let dst = &mut cq[offset + i0..offset + end];
                        if overwrite {
                            dst.copy_from_slice(src);
                        } else {
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d += s;
                            }
                        }
                    }
                }
            },
            |cq, c0, c1, multi_chunk| {
                if multi_chunk {
                    reduce_slice(&mut cq[c0..c1], p, pinv);
                }
            },
        );
    }

    /// Like [`Self::prime_columns`], writing reduced `i32` residues directly
    /// into uninitialized `cq` via [`reduce_to_i32_raw`]. Every element of `cq`
    /// is initialized before return, avoiding upfront zeroing and halving
    /// residue-product bandwidth into CRT.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prime_columns_i32(
        &self,
        plan: &Plan,
        q: usize,
        aq: &[f64],
        bq: &[f64],
        cq: &mut [MaybeUninit<i32>],
        part: &mut Vec<f64>,
        upper_only: bool,
        columns: std::ops::Range<usize>,
        reach: Option<&[(usize, usize)]>,
    ) {
        let base = self.column_offset(columns.start, upper_only);
        let (m, p, pinv) = (self.m, plan.p[q], plan.pinv[q]);
        self.for_prime_column_tiles(
            plan,
            aq,
            bq,
            cq,
            part,
            upper_only,
            columns,
            reach,
            |cq, c0, c1| cq[c0..c1].fill(MaybeUninit::new(0)),
            |cq, j0, cols, i0, rows, overwrite, tile| {
                if !upper_only && rows == m {
                    let offset = self.column_offset(j0, false) - base;
                    let dst = &mut cq[offset..offset + rows * cols];
                    unsafe {
                        reduce_to_i32_raw(dst.as_mut_ptr().cast::<i32>(), tile, p, pinv, overwrite);
                    }
                } else if !upper_only || i0 + rows <= j0 + 1 {
                    for j in 0..cols {
                        let offset = self.column_offset(j0 + j, upper_only) - base;
                        let dst = &mut cq[offset + i0..offset + i0 + rows];
                        unsafe {
                            reduce_to_i32_raw(
                                dst.as_mut_ptr().cast::<i32>(),
                                &tile[j * rows..(j + 1) * rows],
                                p,
                                pinv,
                                overwrite,
                            );
                        }
                    }
                } else {
                    for j in 0..cols {
                        let column = j0 + j;
                        let offset = self.column_offset(column, upper_only) - base;
                        let end = (i0 + rows).min(column + 1);
                        if end <= i0 {
                            continue;
                        }
                        let len = end - i0;
                        let dst = &mut cq[offset + i0..offset + end];
                        unsafe {
                            reduce_to_i32_raw(
                                dst.as_mut_ptr().cast::<i32>(),
                                &tile[j * rows..j * rows + len],
                                p,
                                pinv,
                                overwrite,
                            );
                        }
                    }
                }
            },
            |_, _, _, _| {},
        );
    }

    /// Column bounds of blocks of whole tile columns holding at most
    /// [`STORED_BLOCK`] residue products of `primes` primes (one tile column
    /// at least).
    pub(super) fn column_blocks(&self, primes: usize, upper_only: bool) -> Vec<usize> {
        let mut bounds = vec![0];
        while let Some(&j0) = bounds.last().filter(|&&j| j < self.n) {
            let first = self.column_offset(j0, upper_only);
            let mut j1 = (j0 + TILE_COLS).min(self.n);
            while j1 < self.n {
                let next = (j1 + TILE_COLS).min(self.n);
                if primes * (self.column_offset(next, upper_only) - first) > STORED_BLOCK {
                    break;
                }
                j1 = next;
            }
            bounds.push(j1);
        }
        bounds
    }

    /// [`Self::prime_columns`] for every prime and the outputs of `columns`
    /// from the operands' compact residue stores (prime-major, each prime's
    /// entries in the views' layouts) into `prod` (`outputs` per prime, from
    /// the first column's offset). Every (output tile, prime) is one task
    /// taken in turn by the split's ways, largest tiles first, which decodes
    /// only its rows of A and columns of B, a depth slice at a time, and
    /// writes every output of its tile.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stored_products(
        &self,
        plan: &Plan,
        (ra, len_a): (&CachedResidues, usize),
        (rb, len_b): (&CachedResidues, usize),
        prod: &mut [MaybeUninit<i32>],
        outputs: usize,
        columns: std::ops::Range<usize>,
        primes: std::ops::Range<usize>,
        upper_only: bool,
        reach: Option<&[(usize, usize)]>,
        split: &Split<'_>,
    ) {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let (ta_n, tb_n) = (
            self.ta.to_ascii_uppercase() == b'N',
            self.tb.to_ascii_uppercase() == b'N',
        );
        let (m, n, k) = (self.m, self.n, self.k);
        let (count, first) = (primes.len(), self.column_offset(columns.start, upper_only));
        // Adapt output tile dimensions when `primes.len() * default_tiles` would
        // under-utilize the granted workers (e.g. deep 256×256 products with 31
        // primes in a prime group on 128 cores: 31 -> 124 concurrent tasks).
        let workers = split_threads(split);
        let mut tile_r = TILE_ROWS.min(m).max(1);
        let mut tile_c = TILE_COLS.min(columns.len()).max(1);
        while count
            .saturating_mul(m.div_ceil(tile_r))
            .saturating_mul(columns.len().div_ceil(tile_c))
            < workers
            && (tile_r > 64 || tile_c > 64)
        {
            if tile_r >= tile_c && tile_r > 64 {
                tile_r = (tile_r / 2).max(64);
            } else if tile_c > 64 {
                tile_c = (tile_c / 2).max(64);
            } else {
                break;
            }
        }
        // (first column, columns, first row, rows, inner range)
        let mut tiles = Vec::new();
        for j0 in columns.clone().step_by(tile_c) {
            let cols = tile_c.min(columns.end - j0);
            let height = if upper_only { m.min(j0 + cols) } else { m };
            let inner = reach.map_or((0, k), |r| tile_reach(&r[j0..j0 + cols]));
            for i0 in (0..height).step_by(tile_r) {
                let col_skip = if upper_only && i0 > j0 { i0 - j0 } else { 0 };
                if col_skip >= cols {
                    continue;
                }
                let j_tile = j0 + col_skip;
                let c_tile = cols - col_skip;
                let tile_inner = if col_skip > 0 {
                    reach.map_or((0, k), |r| tile_reach(&r[j_tile..j_tile + c_tile]))
                } else {
                    inner
                };
                tiles.push((j_tile, c_tile, i0, tile_r.min(height - i0), tile_inner));
            }
        }
        tiles.sort_by_key(|&(_, cols, _, rows, (lo, hi))| std::cmp::Reverse(rows * cols * (hi - lo)));
        let tasks = count * tiles.len();
        let (next, base) = (AtomicUsize::new(0), SendValues(prod.as_mut_ptr().cast::<i32>()));
        let (rows_max, cols_max, depth_max) = (tile_r.min(m), tile_c.min(n), TILE_DEPTH.min(k));
        #[cfg(target_arch = "x86_64")]
        let use_avx512 = crate::algebra::has_avx512f();
        #[cfg(target_arch = "x86_64")]
        let use_fused_cached = avx2()
            && crate::algebra::has_avx2_fma()
            && use_rust_int_gemm(rows_max, cols_max, depth_max);
        #[cfg(not(target_arch = "x86_64"))]
        let use_fused_cached = false;
        run_ways(split, split_threads(split).min(tasks), |_| {
            let mut part = take_scratch(rows_max * cols_max);
            let mut a = if use_fused_cached { Vec::new() } else { take_scratch(rows_max * depth_max) };
            let mut b = if use_fused_cached { Vec::new() } else { take_scratch(cols_max * depth_max) };
            loop {
                let task = next.fetch_add(1, Relaxed);
                if task >= tasks {
                    break;
                }
                // The stores hold primes `primes` from their start.
                let qi = task % count;
                let q = primes.start + qi;
                let (j0, cols, i0, rows, (k_lo, k_hi)) = tiles[task / count];
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                let out = |j: usize| q * outputs + self.column_offset(j0 + j, upper_only) - first;
                let end = |j: usize| {
                    if upper_only {
                        (i0 + rows).min(j0 + j + 1)
                    } else {
                        i0 + rows
                    }
                };
                if k_lo == k_hi {
                    for j in 0..cols {
                        for i in i0..end(j) {
                            // SAFETY: task (q, tile) alone writes these outputs of prime q.
                            unsafe { *base.get().add(out(j) + i) = 0 };
                        }
                    }
                    continue;
                }
                let part = &mut part[..rows * cols];
                for k0 in (k_lo..k_hi).step_by(plan.k_chunk) {
                    let kc = plan.k_chunk.min(k_hi - k0);
                    if use_fused_cached {
                        #[cfg(target_arch = "x86_64")]
                        {
                            let a_off = if ta_n {
                                qi * len_a + i0 + k0 * self.lda
                            } else {
                                qi * len_a + k0 + i0 * self.lda
                            };
                            let b_off = if tb_n {
                                qi * len_b + k0 + j0 * self.ldb
                            } else {
                                qi * len_b + j0 + k0 * self.ldb
                            };
                            microgemm::gemm_cached(
                                use_avx512,
                                self.ta,
                                self.tb,
                                rows,
                                cols,
                                kc,
                                ra,
                                a_off,
                                self.lda,
                                rb,
                                b_off,
                                self.ldb,
                                part,
                                rows,
                                false,
                                upper_only.then_some(j0 as isize - i0 as isize),
                            );
                        }
                    } else {
                        for d0 in (k0..k0 + kc).step_by(TILE_DEPTH) {
                            let d = TILE_DEPTH.min(k0 + kc - d0);
                            let (a, b) = (&mut a[..rows * d], &mut b[..cols * d]);
                            if ta_n {
                                for (t, a) in a.chunks_mut(rows).enumerate() {
                                    ra.decode_to(qi * len_a + i0 + (d0 + t) * self.lda, a);
                                }
                            } else {
                                for (i, a) in a.chunks_mut(d).enumerate() {
                                    ra.decode_to(qi * len_a + d0 + (i0 + i) * self.lda, a);
                                }
                            }
                            if tb_n {
                                for (j, b) in b.chunks_mut(d).enumerate() {
                                    rb.decode_to(qi * len_b + d0 + (j0 + j) * self.ldb, b);
                                }
                            } else {
                                for (t, b) in b.chunks_mut(cols).enumerate() {
                                    rb.decode_to(qi * len_b + j0 + (d0 + t) * self.ldb, b);
                                }
                            }
                            let (lda, ldb) = (if ta_n { rows } else { d }, if tb_n { d } else { cols });
                            // Only the packed upper triangle is read below. On its
                            // diagonal tiles skip whole 8×6 blocks below the diagonal.
                            #[cfg(target_arch = "x86_64")]
                            if upper_only
                                && !ta_n
                                && tb_n
                                && d0 == k0
                                && i0 <= j0
                                && use_rust_int_gemm(rows, cols, d)
                                && microgemm::try_gram_tile(rows, cols, d, a, b, part, j0 - i0)
                            {
                                continue;
                            }
                            let kernel = if d0 == k0 { int_gemm } else { int_gemm_acc };
                            kernel(self.ta, self.tb, rows, cols, d, a, lda, b, ldb, part, rows);
                        }
                    }
                    let overwrite = k0 == k_lo;
                    for j in 0..cols {
                        let j_end = end(j);
                        if j_end <= i0 {
                            continue;
                        }
                        let o = out(j);
                        let len = j_end - i0;
                        // SAFETY: task (q, tile) alone writes these outputs of prime
                        // q, and reads only what its earlier inner chunks wrote;
                        // `reduce_to_i32_raw` initializes `MaybeUninit<i32>` without
                        // creating a `&mut [i32]` over uninitialized storage.
                        unsafe {
                            reduce_to_i32_raw(
                                base.get().add(o + i0),
                                &part[j * rows..j * rows + len],
                                p,
                                pinv,
                                overwrite,
                            );
                        }
                    }
                }
            }
            release_buffer(part);
            if !use_fused_cached {
                release_buffer(a);
                release_buffer(b);
            }
        });
    }
}
