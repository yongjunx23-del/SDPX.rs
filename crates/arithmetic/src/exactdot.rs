//! Correctly rounded dot products by exact fixed-point accumulation.
//!
//! Every finite `MpFloat<N>` is `M · 2^(e - P)` with an `N`-limb mantissa `M`,
//! so a product of two values is the exact `2N`-limb integer `Ma · Mb` scaled by
//! `2^(ea + eb - 2P)`. Aligning all products to the smallest such scale and
//! summing their 64-bit limbs into 128-bit slots, with carries resolved once at
//! the end, gives the dot product exactly; one `mpfr_set_z_2exp` then rounds it
//! once, nearest-even, at the destination.
//!
//! This is the contract of the residue (RNS) path: exact accumulation, one
//! rounding. The result is never less accurate than the FMA chain it replaces
//! and does not depend on the term order. Wider exponent spreads use exact
//! products and MPFR summation; non-finite operands keep the caller's chain.
use crate::MpFloat;
use gmp_mpfr_sys::{gmp, mpfr};
use std::cell::RefCell;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

/// Accumulator bound per sign, in limbs (about 32k bits of exponent spread).
const MAX_ACC_LIMBS: usize = 512;
/// Widest supported mantissa, in limbs (2048-bit values).
pub(crate) const MAX_N: usize = 32;
/// Widest mantissa taking the inlined product; GMP's assembly wins above
/// (measured on Apple M4: 4 limbs 16.3 -> 11.9 ns/term, 8 limbs 30 -> 38).
pub(crate) const INLINE_N: usize = 4;
/// Widest mantissa multiplied by the inlined schoolbook; GMP's assembly
/// `mpn_mul_n` wins above (Apple M4: 8 limbs 30 -> 38 ns/term inline).
pub(crate) const SCHOOLBOOK_N: usize = 4;
/// Widest mantissa multiplied by [`mul_rows`] on aarch64. Apple M4, ns per
/// product against GMP's `mpn_mul_n`: 8 limbs 22.2 -> 12.7, 10 limbs
/// 29.6 -> 19.4, 12 limbs 42.9 -> 35.3; 16 limbs 88 -> 150 spills.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
const ROWS_N: usize = 12;

/// Per-thread scratch, retained across calls so a dot product allocates only
/// on first use. Operands are held by address for the duration of one call.
#[derive(Default)]
struct Scratch {
    terms: Vec<(usize, usize)>,
    pos: Vec<u128>,
    neg: Vec<u128>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Release this thread's idle exact-dot scratch vectors.
pub(crate) fn trim_scratch() {
    SCRATCH.with(|cell| {
        if let Ok(mut s) = cell.try_borrow_mut() {
            s.terms = Vec::new();
            s.pos = Vec::new();
            s.neg = Vec::new();
        }
    });
}

type Pair<'a, const N: usize> = (&'a MpFloat<N>, &'a MpFloat<N>);

/// Exact dot product rounded once. `chain` preserves the caller's handling
/// of non-finite operands.
pub(crate) fn dot<'a, const N: usize, I>(
    pairs: I,
    chain: impl Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
) -> MpFloat<N>
where
    I: IntoIterator<Item = Pair<'a, N>>,
    I::IntoIter: Clone,
{
    let pairs = pairs.into_iter();
    // One pass with the window kernel; a non-finite term or a span beyond
    // the accumulator bound reads the terms again through the scanned kernel.
    if window_first::<N>() {
        if let Some(v) = window_dot(pairs.clone()) {
            return v;
        }
    }
    dot_with(pairs, chain, N <= INLINE_N)
}

type Triple<'a, const N: usize> = (&'a MpFloat<N>, &'a MpFloat<N>, &'a MpFloat<N>);

/// Two exact dot products sharing the left factor `a`: `(Σ a_i * b0_i, Σ a_i * b1_i)`.
/// Bitwise identical to calling [`dot`] twice while reading each `a_i` once.
pub(crate) fn dot_pair<'a, const N: usize, I>(
    triples: I,
    chain: impl Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
) -> (MpFloat<N>, MpFloat<N>)
where
    I: IntoIterator<Item = Triple<'a, N>>,
    I::IntoIter: Clone,
{
    let triples = triples.into_iter();
    if window_first::<N>() {
        if let Some(v) = window_dot_pair(triples.clone()) {
            return v;
        }
    }
    let r0 = dot_repeatable(triples.clone().map(|(a, b0, _)| (a, b0)), &chain);
    let r1 = dot_repeatable(triples.map(|(a, _, b1)| (a, b1)), &chain);
    (r0, r1)
}

/// Whether [`window_dot`] is tried before the scanned slot kernel: at every
/// width with the BMI2/ADX terms, else up to 8 limbs, where one carry chain
/// per term still beats the slots' independent adds (Apple M4, ns per term,
/// slots -> window: 2 limbs 4.7 -> 3.1, 4 limbs 7.4 -> 7.1, 8 limbs 30.4 ->
/// 28.8, 12 limbs 45 -> 52, 16 limbs 98 -> 109; one-term dots 3-15% faster
/// through 8 limbs).
#[inline(always)]
fn window_first<const N: usize>() -> bool {
    #[cfg(target_arch = "x86_64")]
    if x86::fast() {
        return N <= MAX_N;
    }
    N <= 8
}

/// Exact dot product for pure, zero-allocation-clone repeatable iterators
/// (e.g. borrowed slice or CSC row scans): avoids collecting term pointers and
/// uses O(1) stack memory even on wide exponent spreads.
pub(crate) fn dot_repeatable<'a, const N: usize, I>(
    pairs: I,
    chain: impl Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
) -> MpFloat<N>
where
    I: IntoIterator<Item = Pair<'a, N>>,
    I::IntoIter: Clone,
{
    let pairs = pairs.into_iter();
    if window_first::<N>() && N <= MAX_N {
        if let Some(v) = window_dot(pairs.clone()) {
            return v;
        }
    }
    let mut visit = |emit: &mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool| {
        for (a, b) in pairs.clone() {
            if !emit(a, b) {
                break;
            }
        }
    };
    if let Some(v) = dot_repeatable_slow_dyn::<N>(&mut visit) {
        return v;
    }
    let mut iter = pairs;
    chain(&mut iter)
}

#[cold]
#[inline(never)]
fn dot_repeatable_slow_dyn<const N: usize>(
    visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> Option<MpFloat<N>> {
    let regular = |k: i32| k.abs() == mpfr::REGULAR_KIND;
    let zero = |k: i32| k.abs() == mpfr::ZERO_KIND;
    let (mut emin, mut emax, mut finite) = (i64::MAX, i64::MIN, true);
    visit(&mut |a, b| {
        if regular(a.kind) && regular(b.kind) {
            let e = a.exponent as i64 + b.exponent as i64;
            emin = emin.min(e);
            emax = emax.max(e);
        } else if !(zero(a.kind) && (zero(b.kind) || regular(b.kind))
            || zero(b.kind) && regular(a.kind))
        {
            finite = false;
            return false;
        }
        true
    });
    if !finite {
        return None;
    }
    if emin == i64::MAX {
        return Some(MpFloat::<N>::default());
    }
    if N > MAX_N {
        return Some(dot_wide_dyn::<N>(emax, visit));
    }
    let scratch =
        SCRATCH.try_with(|s| s.try_borrow_mut().ok().map(|mut s| std::mem::take(&mut *s)));
    let Ok(Some(mut scratch)) = scratch else {
        return Some(dot_wide_dyn::<N>(emax, visit));
    };
    let exact = accumulate_dyn::<N>(
        &mut scratch.pos,
        &mut scratch.neg,
        emin,
        emax,
        N <= INLINE_N,
        visit,
    );
    let _ = SCRATCH.try_with(|s| {
        if let Ok(mut slot) = s.try_borrow_mut() {
            *slot = scratch;
        }
    });
    Some(exact.unwrap_or_else(|| dot_wide_dyn::<N>(emax, visit)))
}

/// `dot` with the per-term kernel chosen explicitly: the inlined product or
/// GMP's `mpn` calls. Consumes `pairs` once into `scratch.terms` so arbitrary
/// user iterators (including stateful `from_fn` or owning `Vec::IntoIter`) are
/// never replayed or cloned, then runs exact accumulation or O(1)-stack-memory
/// `dot_wide_o1` over the borrowed term slice.
fn dot_with<'a, const N: usize>(
    pairs: impl IntoIterator<Item = Pair<'a, N>>,
    chain: impl Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
    inline: bool,
) -> MpFloat<N> {
    let pairs = pairs.into_iter();
    if N > MAX_N {
        let collected: Vec<_> = pairs.collect();
        return dot_mpfr(collected.iter().copied(), chain);
    }
    let scratch =
        SCRATCH.try_with(|s| s.try_borrow_mut().ok().map(|mut s| std::mem::take(&mut *s)));
    let Ok(Some(mut scratch)) = scratch else {
        let collected: Vec<_> = pairs.collect();
        return dot_mpfr(collected.iter().copied(), chain);
    };
    scratch.terms.clear();
    let (mut emin, mut emax, mut finite) = (i64::MAX, i64::MIN, true);
    for (a, b) in pairs {
        let regular = |k: i32| k.abs() == mpfr::REGULAR_KIND;
        let zero = |k: i32| k.abs() == mpfr::ZERO_KIND;
        if regular(a.kind) && regular(b.kind) {
            let e = a.exponent as i64 + b.exponent as i64;
            emin = emin.min(e);
            emax = emax.max(e);
        } else if (zero(a.kind) && (zero(b.kind) || regular(b.kind)))
            || (zero(b.kind) && regular(a.kind))
        {
            continue;
        } else {
            finite = false;
        }
        scratch
            .terms
            .push((a as *const _ as usize, b as *const _ as usize));
    }
    let out = dot_collected::<N>(&mut scratch, emin, emax, finite, inline, &chain);
    let _ = SCRATCH.try_with(|s| {
        if let Ok(mut slot) = s.try_borrow_mut() {
            *slot = scratch;
        }
    });
    out
}

#[inline(never)]
fn dot_collected<'a, const N: usize>(
    scratch: &mut Scratch,
    emin: i64,
    emax: i64,
    finite: bool,
    inline: bool,
    chain: &dyn Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
) -> MpFloat<N> {
    // SAFETY: the addresses were taken from references that outlive this call.
    let view = |&(a, b): &(usize, usize)| -> Pair<'a, N> {
        unsafe { (&*(a as *const MpFloat<N>), &*(b as *const MpFloat<N>)) }
    };
    if !finite {
        let mut iter = scratch.terms.iter().map(view);
        chain(&mut iter)
    } else if scratch.terms.is_empty() {
        MpFloat::<N>::default()
    } else {
        let Scratch { terms, pos, neg } = scratch;
        accumulate(pos, neg, emin, emax, inline, terms.iter().map(view)).unwrap_or_else(|| {
            let mut visit = |emit: &mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool| {
                for &(a, b) in terms.iter() {
                    let (a, b) = unsafe { (&*(a as *const MpFloat<N>), &*(b as *const MpFloat<N>)) };
                    if !emit(a, b) {
                        break;
                    }
                }
            };
            dot_wide_dyn::<N>(emax, &mut visit)
        })
    }
}

/// Slow exact path without storage proportional to the exponent spread or term
/// count. Works for ALL widths `N >= 1` via single-pass bounded sparse-block
/// accumulation (<= 16 MiB, pruning cancelled blocks in place) with O(N)-memory
/// top-down windowed fallback (`dot_wide_o1`).
fn dot_mpfr<'a, const N: usize, I>(
    pairs: I,
    chain: impl Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
) -> MpFloat<N>
where
    I: IntoIterator<Item = Pair<'a, N>>,
    I::IntoIter: Clone,
{
    let pairs = pairs.into_iter();
    let mut visit = |emit: &mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool| {
        for (a, b) in pairs.clone() {
            if !emit(a, b) {
                break;
            }
        }
    };
    if let Some(v) = dot_mpfr_dyn::<N>(&mut visit) {
        return v;
    }
    let mut iter = pairs;
    chain(&mut iter)
}

#[cold]
#[inline(never)]
fn dot_mpfr_dyn<const N: usize>(
    visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> Option<MpFloat<N>> {
    let finite = |x: &MpFloat<N>| matches!(x.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND);
    let mut emax = i64::MIN;
    let mut all_finite = true;
    visit(&mut |a, b| {
        if !finite(a) || !finite(b) {
            all_finite = false;
            return false;
        }
        if a.kind.abs() == mpfr::REGULAR_KIND && b.kind.abs() == mpfr::REGULAR_KIND {
            emax = emax.max(a.exponent as i64 + b.exponent as i64);
        }
        true
    });
    if !all_finite {
        return None;
    }
    if emax == i64::MIN {
        return Some(MpFloat::<N>::default());
    }
    Some(dot_wide_dyn::<N>(emax, visit))
}

/// Two-stage exact wide-spread dot product for ANY precision `N >= 1`:
/// 1. Single-pass sparse-block accumulator capped at `<= 16 MiB` (pruning
///    zero/cancelled blocks in place so wide cancelling streams finish in
///    `O(K log B)` instead of `O(K^2)`).
/// 2. O(N)-memory top-down windowed exact accumulator (`dot_wide_o1`) if more
///    than 16 MiB of distinct active blocks remain simultaneously live.
#[cold]
#[inline(never)]
fn dot_wide_dyn<const N: usize>(
    emax: i64,
    visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> MpFloat<N> {
    if let Some((v, _)) = dot_wide_sparse_dyn::<N>(false, visit) {
        return v;
    }
    dot_wide_o1_dyn::<N>(false, emax, visit).0
}

#[cold]
#[inline(never)]
fn from_scaled_shifted_parts<const N: usize>(
    neg: bool,
    mag: &[u64],
    scale: i64,
) -> (MpFloat<N>, i64) {
    let Some(tw) = (0..mag.len()).rev().find(|&i| mag[i] != 0) else {
        return (MpFloat::<N>::default(), 0);
    };
    let msb = tw * 64 + (63 - mag[tw].leading_zeros() as usize);
    let exp2 = i128::from(scale) + msb as i128;
    let emin = i128::from(unsafe { mpfr::get_emin() }) + 8;
    let emax = i128::from(unsafe { mpfr::get_emax() }) - 8;
    if exp2 >= emin && exp2 <= emax {
        let v = MpFloat::<N>::from_scaled_integer(neg, &mag[..=tw], scale);
        if matches!(v.kind.abs(), mpfr::REGULAR_KIND | mpfr::ZERO_KIND) {
            return (v, 0);
        }
    }
    let mut val = MpFloat::<N>::from_scaled_integer(neg, &mag[..=tw], -(msb as i64));
    let mut final_exp = exp2;
    if val.kind.abs() == mpfr::REGULAR_KIND && val.exponent != 1 {
        let extra = i128::from(val.exponent) - 1;
        val.exponent = 1;
        final_exp += extra;
    }
    (val, final_exp as i64)
}

/// Exact shifted dot product `sum_k a[k] * b[k] = val * 2^shift` for finite
/// `MpFloat<N>` slices, avoiding MPFR `emin`/`emax` overflow/underflow.
#[cold]
#[inline(never)]
pub(crate) fn dot_slices_shifted_parts<const N: usize>(
    a: &[MpFloat<N>],
    b: &[MpFloat<N>],
) -> (MpFloat<N>, i64) {
    debug_assert_eq!(a.len(), b.len());
    let finite = |x: &MpFloat<N>| matches!(x.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND);
    if !a.iter().all(finite) || !b.iter().all(finite) {
        let v = dot_slices(a, b, |terms| MpFloat::<N>::dot_fma_chain(terms));
        return (v, 0);
    }
    let mut visit = |emit: &mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool| {
        for (x, y) in a.iter().zip(b.iter()) {
            if !emit(x, y) {
                break;
            }
        }
    };
    if let Some(res) = dot_wide_sparse_dyn::<N>(true, &mut visit) {
        return res;
    }
    let mut emax = i64::MIN;
    for (x, y) in a.iter().zip(b.iter()) {
        if x.kind.abs() == mpfr::REGULAR_KIND && y.kind.abs() == mpfr::REGULAR_KIND {
            emax = emax.max(x.exponent as i64 + y.exponent as i64);
        }
    }
    if emax == i64::MIN {
        return (MpFloat::<N>::default(), 0);
    }
    dot_wide_o1_dyn::<N>(true, emax, &mut visit)
}

/// Exact shifted bilinear form `sum_{i,j} va[i] * u[i + j*n] * vc[j] = val * 2^shift`
/// for finite `MpFloat<N>` vectors and column-major `n × n` matrix `u`, rounded
/// once with zero intermediate rounding or exponent overflow/underflow.
#[cold]
#[inline(never)]
pub(crate) fn bilinear_shifted_parts<const N: usize>(
    va: &[MpFloat<N>],
    u: &[MpFloat<N>],
    vc: &[MpFloat<N>],
) -> (MpFloat<N>, i64) {
    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    let n = va.len();
    debug_assert_eq!(vc.len(), n);
    debug_assert_eq!(u.len(), n * n);
    let finite = |x: &MpFloat<N>| matches!(x.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND);
    if !va.iter().all(finite) || !vc.iter().all(finite) || !u.iter().all(finite) {
        return (MpFloat::<N>::output(|r| unsafe { mpfr::set_nan(r) }), 0);
    }

    const BLK: usize = 16;
    let mut blocks: BTreeMap<i64, ([u128; BLK], [u128; BLK])> = BTreeMap::new();
    let three_p = 3 * MpFloat::<N>::PRECISION_BITS as i64;
    let mut ab = vec![0u64; 2 * N];
    let mut abc = vec![0u64; 3 * N];

    for j in 0..n {
        let c = &vc[j];
        if c.kind.abs() != mpfr::REGULAR_KIND {
            continue;
        }
        let u_col = &u[j * n..(j + 1) * n];
        for i in 0..n {
            let a = &va[i];
            let b = &u_col[i];
            if a.kind.abs() != mpfr::REGULAR_KIND || b.kind.abs() != mpfr::REGULAR_KIND {
                continue;
            }
            let e = a.exponent as i64 + b.exponent as i64 + c.exponent as i64;
            let b_lo = e - three_p;
            let t_w_lo = b_lo.div_euclid(64);
            let sh = b_lo.rem_euclid(64) as u32;
            unsafe {
                gmp::mpn_mul(
                    ab.as_mut_ptr(),
                    a.limbs.as_ptr(),
                    N as _,
                    b.limbs.as_ptr(),
                    N as _,
                );
                gmp::mpn_mul(
                    abc.as_mut_ptr(),
                    ab.as_ptr(),
                    (2 * N) as _,
                    c.limbs.as_ptr(),
                    N as _,
                );
            }
            let is_neg = ((a.kind < 0) ^ (b.kind < 0)) ^ (c.kind < 0);
            let mut prev_hi = 0u64;
            for k in 0..=3 * N {
                let word = if k < 3 * N {
                    let v = abc[k];
                    if sh == 0 {
                        v
                    } else {
                        let w = (v << sh) | prev_hi;
                        prev_hi = v >> (64 - sh);
                        w
                    }
                } else if sh == 0 {
                    0
                } else {
                    prev_hi
                };
                if word == 0 {
                    continue;
                }
                let w = t_w_lo + k as i64;
                let blk = w.div_euclid(BLK as i64);
                let slot = w.rem_euclid(BLK as i64) as usize;
                let entry = blocks.entry(blk).or_insert(([0u128; BLK], [0u128; BLK]));
                if is_neg {
                    entry.1[slot] += word as u128;
                } else {
                    entry.0[slot] += word as u128;
                }
            }
        }
    }

    let add_block_u128 = |map: &mut BTreeMap<i64, [u64; BLK]>, mut blk: i64, src: &[u128; BLK]| {
        let mut carry = 0u128;
        let dst = map.entry(blk).or_insert([0u64; BLK]);
        for i in 0..BLK {
            let s = (dst[i] as u128) + src[i] + carry;
            dst[i] = s as u64;
            carry = s >> 64;
        }
        while carry != 0 {
            blk += 1;
            let dst = map.entry(blk).or_insert([0u64; BLK]);
            for slot in dst.iter_mut() {
                let s = (*slot as u128) + (carry & (u64::MAX as u128));
                *slot = s as u64;
                carry = (carry >> 64) + (s >> 64);
                if carry == 0 {
                    break;
                }
            }
        }
    };
    let mut pos_map: BTreeMap<i64, [u64; BLK]> = BTreeMap::new();
    let mut neg_map: BTreeMap<i64, [u64; BLK]> = BTreeMap::new();
    for (blk, (p, nv)) in blocks {
        if p.iter().any(|&v| v != 0) {
            add_block_u128(&mut pos_map, blk, &p);
        }
        if nv.iter().any(|&v| v != 0) {
            add_block_u128(&mut neg_map, blk, &nv);
        }
    }
    pos_map.retain(|_, arr| arr.iter().any(|&v| v != 0));
    neg_map.retain(|_, arr| arr.iter().any(|&v| v != 0));

    let compare_below = |a: &BTreeMap<i64, [u64; BLK]>,
                         b: &BTreeMap<i64, [u64; BLK]>,
                         limit_blk: i64|
     -> (Option<i64>, Ordering) {
        let mut ia = a.range(..limit_blk).rev().peekable();
        let mut ib = b.range(..limit_blk).rev().peekable();
        let zero = [0u64; BLK];
        loop {
            let ka = ia.peek().map(|(&k, _)| k);
            let kb = ib.peek().map(|(&k, _)| k);
            let (k, va, vb) = match (ka, kb) {
                (None, None) => return (None, Ordering::Equal),
                (Some(a_k), None) => (a_k, ia.next().unwrap().1, &zero),
                (None, Some(b_k)) => (b_k, &zero, ib.next().unwrap().1),
                (Some(a_k), Some(b_k)) => match a_k.cmp(&b_k) {
                    Ordering::Greater => (a_k, ia.next().unwrap().1, &zero),
                    Ordering::Less => (b_k, &zero, ib.next().unwrap().1),
                    Ordering::Equal => (a_k, ia.next().unwrap().1, ib.next().unwrap().1),
                },
            };
            for i in (0..BLK).rev() {
                if va[i] != vb[i] {
                    return (Some(k), va[i].cmp(&vb[i]));
                }
            }
        }
    };

    let (Some(mut top_b), ord) = compare_below(&pos_map, &neg_map, i64::MAX) else {
        return (MpFloat::<N>::default(), 0);
    };
    let r_neg = ord == Ordering::Less;
    let (big, small) = if r_neg {
        (&neg_map, &pos_map)
    } else {
        (&pos_map, &neg_map)
    };
    let min_b = big
        .keys()
        .next()
        .copied()
        .into_iter()
        .chain(small.keys().next().copied())
        .min()
        .unwrap_or(top_b);
    let win_blocks: i64 = (N.div_ceil(BLK) + 3) as i64;
    let mut low_b = (top_b - win_blocks + 1).max(min_b);
    let zero_blk = [0u64; BLK];
    let mut carry_above = 0u64; // 0 or 1 carried into block `top_b + 1` across empty windows
    loop {
        let nb = (top_b - low_b + 1) as usize;
        let nw = nb * BLK + 1;
        let mut diff = vec![0u64; nw];
        let tail_ord = compare_below(big, small, low_b).1;
        let mut borrow = match tail_ord {
            Ordering::Less => 1u128,
            _ => 0u128,
        };
        let tail_nz = tail_ord != Ordering::Equal;
        for bi in 0..nb {
            let b_idx = low_b + bi as i64;
            let ba = big.get(&b_idx).unwrap_or(&zero_blk);
            let sa = small.get(&b_idx).unwrap_or(&zero_blk);
            for slot in 0..BLK {
                let a = ba[slot] as u128;
                let s = (sa[slot] as u128) + borrow;
                if a >= s {
                    diff[bi * BLK + slot] = (a - s) as u64;
                    borrow = 0;
                } else {
                    diff[bi * BLK + slot] = ((1u128 << 64) + a - s) as u64;
                    borrow = 1;
                }
            }
        }
        diff[nb * BLK] = carry_above - (borrow as u64);
        let top_w = (0..nw).rev().find(|&i| diff[i] != 0);
        match top_w {
            None => match tail_ord {
                Ordering::Less => {
                    // Window cancelled to exactly `1 * 2^(low_b * 1024)` before
                    // the borrow from the negative tail: preserve `carry_above = 1`
                    // across any empty block(s) below `low_b`.
                    top_b = low_b - 1;
                    low_b = (top_b - win_blocks + 1).max(min_b);
                    carry_above = 1;
                }
                Ordering::Greater => {
                    let (Some(next_b), _) = compare_below(big, small, low_b) else {
                        return (MpFloat::<N>::default(), 0);
                    };
                    top_b = next_b;
                    low_b = (top_b - win_blocks + 1).max(min_b);
                    carry_above = 0;
                }
                Ordering::Equal => return (MpFloat::<N>::default(), 0),
            },
            Some(tw) if !tail_nz || tw >= N + 1 => {
                let scale = low_b * (BLK as i64) * 64;
                if !tail_nz {
                    return from_scaled_shifted_parts(r_neg, &diff[..=tw], scale);
                }
                let mut shifted = vec![0u64; tw + 2];
                let mut prev = 1u64;
                for i in 0..=tw {
                    shifted[i] = (diff[i] << 1) | prev;
                    prev = diff[i] >> 63;
                }
                let out_len = if prev != 0 {
                    shifted[tw + 1] = prev;
                    tw + 2
                } else {
                    tw + 1
                };
                return from_scaled_shifted_parts(r_neg, &shifted[..out_len], scale - 1);
            }
            Some(_) => {
                if low_b == min_b {
                    let scale = low_b * (BLK as i64) * 64;
                    return from_scaled_shifted_parts(r_neg, &diff, scale);
                }
                low_b = (low_b - win_blocks).max(min_b);
            }
        }
    }
}

#[cold]
#[inline(never)]
fn dot_wide_sparse_dyn<const N: usize>(
    shifted_out: bool,
    visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> Option<(MpFloat<N>, i64)> {
    use std::cmp::Ordering;
    use std::collections::BTreeMap;

    const BLK: usize = 16; // 1024 bits per block (~520 B per BTreeMap entry)
    // Cap at 4_096 active blocks so even if carry propagation temporarily
    // inserts an adjacent carry block for every spaced block at worst-case
    // 50%-filled BTreeMap density plus both carry vectors, peak auxiliary
    // memory stays strictly below the 16 MiB cap (<= ~8.5 MiB).
    const MAX_BLOCKS: usize = 4_096;
    // Bypass sparse accumulation for extreme generic widths where even a single
    // `2*N`-limb product buffer or block span would threaten the 16 MiB budget.
    if N > 1024 {
        return None;
    }

    let mut blocks: BTreeMap<i64, ([u128; BLK], [u128; BLK])> = BTreeMap::new();
    let two_p = 2 * MpFloat::<N>::PRECISION_BITS as i64;
    let mut prod = vec![0u64; 2 * N];

    let prune_blocks = |blocks: &mut BTreeMap<i64, ([u128; BLK], [u128; BLK])>| {
        // Resolve carries across slots and adjacent blocks first so cross-slot
        // or cross-block cancellations (e.g. pos[1]=1 vs neg[0]=2^64) normalize
        // to canonical [0, 2^64) limbs before cancelling and dropping empty blocks.
        let mut pos_carries: Vec<(i64, u128)> = Vec::new();
        let mut neg_carries: Vec<(i64, u128)> = Vec::new();
        for (&blk, (p, n)) in blocks.iter_mut() {
            let mut cp = 0u128;
            let mut cn = 0u128;
            for i in 0..BLK {
                let sp = p[i] + cp;
                p[i] = sp & (u64::MAX as u128);
                cp = sp >> 64;
                let sn = n[i] + cn;
                n[i] = sn & (u64::MAX as u128);
                cn = sn >> 64;
            }
            if cp != 0 {
                pos_carries.push((blk + 1, cp));
            }
            if cn != 0 {
                neg_carries.push((blk + 1, cn));
            }
        }
        let mut apply_carries = |carries: Vec<(i64, u128)>, is_neg: bool| {
            for (mut blk, mut carry) in carries {
                while carry != 0 {
                    let entry = blocks.entry(blk).or_insert(([0u128; BLK], [0u128; BLK]));
                    let arr = if is_neg { &mut entry.1 } else { &mut entry.0 };
                    for slot in arr.iter_mut() {
                        let s = *slot + (carry & (u64::MAX as u128));
                        *slot = s & (u64::MAX as u128);
                        carry = (carry >> 64) + (s >> 64);
                        if carry == 0 {
                            break;
                        }
                    }
                    blk += 1;
                }
            }
        };
        apply_carries(pos_carries, false);
        apply_carries(neg_carries, true);
        blocks.retain(|_, (p, n)| {
            let mut nz = false;
            for i in 0..BLK {
                if p[i] == n[i] {
                    p[i] = 0;
                    n[i] = 0;
                } else if p[i] > n[i] {
                    p[i] -= n[i];
                    n[i] = 0;
                    nz = true;
                } else {
                    n[i] -= p[i];
                    p[i] = 0;
                    nz = true;
                }
            }
            nz
        });
    };

    let mut overflowed = false;
    visit(&mut |a, b| {
        if a.kind.abs() != mpfr::REGULAR_KIND || b.kind.abs() != mpfr::REGULAR_KIND {
            return true;
        }
        let e = a.exponent as i64 + b.exponent as i64;
        let b_lo = e - two_p;
        let t_w_lo = b_lo.div_euclid(64);
        let sh = b_lo.rem_euclid(64) as u32;
        unsafe {
            gmp::mpn_mul(
                prod.as_mut_ptr(),
                a.limbs.as_ptr(),
                N as _,
                b.limbs.as_ptr(),
                N as _,
            );
        }
        let is_neg = (a.kind < 0) != (b.kind < 0);
        let mut prev_hi = 0u64;
        for k in 0..=2 * N {
            let word = if k < 2 * N {
                let v = prod[k];
                if sh == 0 {
                    v
                } else {
                    let w = (v << sh) | prev_hi;
                    prev_hi = v >> (64 - sh);
                    w
                }
            } else if sh == 0 {
                0
            } else {
                prev_hi
            };
            if word == 0 {
                continue;
            }
            let w = t_w_lo + k as i64;
            let blk = w.div_euclid(BLK as i64);
            let slot = w.rem_euclid(BLK as i64) as usize;
            if blocks.len() >= MAX_BLOCKS && !blocks.contains_key(&blk) {
                prune_blocks(&mut blocks);
                if blocks.len() >= MAX_BLOCKS {
                    overflowed = true;
                    return false;
                }
            }
            let entry = blocks.entry(blk).or_insert(([0u128; BLK], [0u128; BLK]));
            if is_neg {
                entry.1[slot] += word as u128;
            } else {
                entry.0[slot] += word as u128;
            }
            if entry.0[slot] == entry.1[slot] {
                entry.0[slot] = 0;
                entry.1[slot] = 0;
            }
        }
        true
    });
    if overflowed {
        return None;
    }

    // Resolve carries separately into exact non-zero `[u64; BLK]` maps for pos and neg.
    let add_block_u128 = |map: &mut BTreeMap<i64, [u64; BLK]>, mut blk: i64, src: &[u128; BLK]| {
        let mut carry = 0u128;
        let dst = map.entry(blk).or_insert([0u64; BLK]);
        for i in 0..BLK {
            let s = (dst[i] as u128) + src[i] + carry;
            dst[i] = s as u64;
            carry = s >> 64;
        }
        while carry != 0 {
            blk += 1;
            let dst = map.entry(blk).or_insert([0u64; BLK]);
            for i in 0..BLK {
                let s = (dst[i] as u128) + (carry & (u64::MAX as u128));
                dst[i] = s as u64;
                carry = (carry >> 64) + (s >> 64);
                if carry == 0 {
                    break;
                }
            }
        }
    };
    let mut pos_map: BTreeMap<i64, [u64; BLK]> = BTreeMap::new();
    let mut neg_map: BTreeMap<i64, [u64; BLK]> = BTreeMap::new();
    for (blk, (p, n)) in blocks {
        if p.iter().any(|&v| v != 0) {
            add_block_u128(&mut pos_map, blk, &p);
        }
        if n.iter().any(|&v| v != 0) {
            add_block_u128(&mut neg_map, blk, &n);
        }
    }
    pos_map.retain(|_, arr| arr.iter().any(|&v| v != 0));
    neg_map.retain(|_, arr| arr.iter().any(|&v| v != 0));

    // Compare `a` vs `b` strictly below `limit_blk` (or all blocks if `limit_blk == i64::MAX`),
    // returning `(highest_diff_blk, Ordering)` without touching empty gaps.
    let compare_below = |a: &BTreeMap<i64, [u64; BLK]>,
                         b: &BTreeMap<i64, [u64; BLK]>,
                         limit_blk: i64|
     -> (Option<i64>, Ordering) {
        let mut ia = a.range(..limit_blk).rev().peekable();
        let mut ib = b.range(..limit_blk).rev().peekable();
        let zero = [0u64; BLK];
        loop {
            let ka = ia.peek().map(|(&k, _)| k);
            let kb = ib.peek().map(|(&k, _)| k);
            let (k, va, vb) = match (ka, kb) {
                (None, None) => return (None, Ordering::Equal),
                (Some(a_k), None) => (a_k, ia.next().unwrap().1, &zero),
                (None, Some(b_k)) => (b_k, &zero, ib.next().unwrap().1),
                (Some(a_k), Some(b_k)) => match a_k.cmp(&b_k) {
                    Ordering::Greater => (a_k, ia.next().unwrap().1, &zero),
                    Ordering::Less => (b_k, &zero, ib.next().unwrap().1),
                    Ordering::Equal => (a_k, ia.next().unwrap().1, ib.next().unwrap().1),
                },
            };
            for i in (0..BLK).rev() {
                if va[i] != vb[i] {
                    return (Some(k), va[i].cmp(&vb[i]));
                }
            }
        }
    };

    let (Some(mut top_b), ord) = compare_below(&pos_map, &neg_map, i64::MAX) else {
        return Some((MpFloat::<N>::default(), 0));
    };
    let r_neg = ord == Ordering::Less;
    let (big, small) = if r_neg {
        (&neg_map, &pos_map)
    } else {
        (&pos_map, &neg_map)
    };

    // Walk downward from `top_b` over present blocks until the net top window
    // holds at least `N + 2` nonzero limbs above `bot_b`, then incorporate the
    // exact sign of the remaining tail `< bot_b` without materializing gaps.
    let zero_blk = [0u64; BLK];
    let min_blks = (N / BLK) + 3;
    let mut carry_above = 0u64; // 0 or 1 from block just above `top_b`
    loop {
        let bot_b = top_b - (min_blks as i64) + 1;
        let total_w = min_blks * BLK + 1;
        let mut diff = vec![0u64; total_w];
        let mut borrow = 0u128;
        for step in 0..min_blks {
            let b_idx = bot_b + step as i64;
            let bv = big.get(&b_idx).unwrap_or(&zero_blk);
            let sv = small.get(&b_idx).unwrap_or(&zero_blk);
            for i in 0..BLK {
                let a = bv[i] as u128;
                let s = (sv[i] as u128) + borrow;
                if a >= s {
                    diff[step * BLK + i] = (a - s) as u64;
                    borrow = 0;
                } else {
                    diff[step * BLK + i] = ((1u128 << 64) + a - s) as u64;
                    borrow = 1;
                }
            }
        }
        diff[min_blks * BLK] = carry_above - (borrow as u64);

        let (_, tail_ord) = compare_below(big, small, bot_b);
        let sticky_needed = match tail_ord {
            Ordering::Equal => false,
            Ordering::Greater => true,
            Ordering::Less => {
                // Borrow 1 from bit 0 of `diff`; remaining tail is strictly in (0, 2^(bot_b*1024)).
                let mut b1 = 1u128;
                for slot in &mut diff {
                    let cur = *slot as u128;
                    if cur >= b1 {
                        *slot = (cur - b1) as u64;
                        break;
                    } else {
                        *slot = ((1u128 << 64) + cur - b1) as u64;
                        b1 = 1;
                    }
                }
                true
            }
        };
        let top_w = (0..total_w).rev().find(|&i| diff[i] != 0);
        match top_w {
            None => match tail_ord {
                Ordering::Less => {
                    // `diff` was `1` before the borrow from negative tail: propagate
                    // `carry_above = 1` into `bot_b - 1`.
                    top_b = bot_b - 1;
                    carry_above = 1;
                }
                Ordering::Greater => {
                    let (Some(next_b), _) = compare_below(big, small, bot_b) else {
                        return Some((MpFloat::<N>::default(), 0));
                    };
                    top_b = next_b;
                    carry_above = 0;
                }
                Ordering::Equal => return Some((MpFloat::<N>::default(), 0)),
            },
            Some(tw) if tw >= N + 2 || tail_ord == Ordering::Equal => {
                let scale = bot_b * (BLK as i64) * 64;
                if !sticky_needed {
                    return Some(if shifted_out {
                        from_scaled_shifted_parts(r_neg, &diff[..=tw], scale)
                    } else {
                        (MpFloat::<N>::from_scaled_integer(r_neg, &diff[..=tw], scale), 0)
                    });
                }
                // Shift left by 1 bit and set bit 0 to represent exact positive sticky remainder.
                let mut shifted = vec![0u64; tw + 2];
                let mut prev = 1u64; // bit 0 sticky = 1
                for i in 0..=tw {
                    shifted[i] = (diff[i] << 1) | prev;
                    prev = diff[i] >> 63;
                }
                let out_len = if prev != 0 {
                    shifted[tw + 1] = prev;
                    tw + 2
                } else {
                    tw + 1
                };
                return Some(if shifted_out {
                    from_scaled_shifted_parts(r_neg, &shifted[..out_len], scale - 1)
                } else {
                    (
                        MpFloat::<N>::from_scaled_integer(r_neg, &shifted[..out_len], scale - 1),
                        0,
                    )
                });
            }
            Some(_) => {
                // Rare deep borrow chain leaving `< N + 2` limbs above a nonzero tail:
                // hand off to `dot_wide_o1`.
                return None;
            }
        }
    }
}

/// Exact single-rounded dot product over arbitrary finite exponent spreads in
/// O(N) memory for ANY precision `N >= 1`. Scans top-down in fixed windows of
/// `WIN = (8 * N).max(256)` words and certifies exact `RNDN` termination via
/// monotonicity of `[R - B, R + B]`, resolving exact-midpoint ties with an
/// O(N)-memory tail-sign pass.
#[cold]
#[inline(never)]
fn dot_wide_o1_dyn<const N: usize>(
    shifted_out: bool,
    emax: i64,
    visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> (MpFloat<N>, i64) {
    let win: usize = (8 * N).max(256);
    const HEAD: usize = 4;
    let slots: usize = win + HEAD;

    #[inline]
    fn mp_bits_eq<const N: usize>(a: &MpFloat<N>, b: &MpFloat<N>) -> bool {
        a.kind == b.kind && a.exponent == b.exponent && a.limbs == b.limbs
    }

    fn resolve_pos_neg(pos: &[u128], neg: &[u128]) -> (bool, Vec<u64>, usize) {
        let slots = pos.len();
        let mut pu = vec![0u64; slots];
        let mut nu = vec![0u64; slots];
        let mut c_p = 0u128;
        let mut c_n = 0u128;
        for i in 0..slots {
            let sp = pos[i] + c_p;
            pu[i] = sp as u64;
            c_p = sp >> 64;
            let sn = neg[i] + c_n;
            nu[i] = sn as u64;
            c_n = sn >> 64;
        }
        let mut top = slots;
        while top > 0 && pu[top - 1] == nu[top - 1] {
            top -= 1;
        }
        if top == 0 {
            return (false, vec![0u64; slots], 0);
        }
        let r_neg = nu[top - 1] > pu[top - 1];
        let (hi, lo) = if r_neg { (&nu, &pu) } else { (&pu, &nu) };
        let mut mag = vec![0u64; slots];
        let mut borrow = 0u128;
        for i in 0..top {
            let a = hi[i] as u128;
            let b = (lo[i] as u128) + borrow;
            if a >= b {
                mag[i] = (a - b) as u64;
                borrow = 0;
            } else {
                mag[i] = ((1u128 << 64) + a - b) as u64;
                borrow = 1;
            }
        }
        let mut len = top;
        while len > 0 && mag[len - 1] == 0 {
            len -= 1;
        }
        (r_neg, mag, len)
    }

    fn mag_gt_u128(mag: &[u64], len: usize, rhs: u128) -> bool {
        if len > 2 {
            return true;
        }
        let v = match len {
            0 => 0u128,
            1 => mag[0] as u128,
            _ => (mag[0] as u128) | ((mag[1] as u128) << 64),
        };
        v > rhs
    }

    fn add_sub_u128_signed(
        r_neg: bool,
        mag: &[u64],
        len: usize,
        delta: u128,
        add: bool,
    ) -> (bool, Vec<u64>, usize) {
        let slots = mag.len();
        let mut out = mag.to_vec();
        let same_sign = (!r_neg && add) || (r_neg && !add);
        if same_sign {
            let mut carry = delta;
            let mut i = 0;
            while carry != 0 && i < slots {
                let s = (out[i] as u128) + (carry & (u64::MAX as u128));
                out[i] = s as u64;
                carry = (carry >> 64) + (s >> 64);
                i += 1;
            }
            let mut out_len = len.max(i);
            while out_len > 0 && out[out_len - 1] == 0 {
                out_len -= 1;
            }
            return (r_neg, out, out_len);
        }
        let ge = len > 2
            || (len == 2 && (((mag[1] as u128) << 64) | (mag[0] as u128)) >= delta)
            || (len == 1 && (mag[0] as u128) >= delta)
            || (len == 0 && delta == 0);
        if ge {
            let mut borrow = delta;
            let mut i = 0;
            while borrow != 0 && i < len {
                let lo_b = borrow & (u64::MAX as u128);
                let hi_b = borrow >> 64;
                let cur = out[i] as u128;
                if cur >= lo_b {
                    out[i] = (cur - lo_b) as u64;
                    borrow = hi_b;
                } else {
                    out[i] = ((1u128 << 64) + cur - lo_b) as u64;
                    borrow = hi_b + 1;
                }
                i += 1;
            }
            let mut out_len = len;
            while out_len > 0 && out[out_len - 1] == 0 {
                out_len -= 1;
            }
            (if out_len == 0 { false } else { r_neg }, out, out_len)
        } else {
            let cur = match len {
                0 => 0u128,
                1 => mag[0] as u128,
                _ => (mag[0] as u128) | ((mag[1] as u128) << 64),
            };
            let diff = delta - cur;
            out.fill(0);
            out[0] = diff as u64;
            out[1] = (diff >> 64) as u64;
            let out_len = if out[1] != 0 {
                2
            } else if out[0] != 0 {
                1
            } else {
                0
            };
            (!r_neg, out, out_len)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_window<const N: usize>(
        visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
        slots: usize,
        w_lo: i64,
        prev_bound: i64,
        init_neg: bool,
        init_mag: &[u64],
        init_w_lo: i64,
        prod: &mut [u64],
    ) -> (bool, Vec<u64>, usize, u128, i64) {
        let mut pos = vec![0u128; slots];
        let mut neg = vec![0u128; slots];
        if !init_mag.is_empty() {
            let off = (init_w_lo - w_lo) as usize;
            let dst = if init_neg { &mut neg } else { &mut pos };
            for (k, &w) in init_mag.iter().enumerate() {
                dst[off + k] = w as u128;
            }
        }
        let mut rem_count = 0u128;
        let mut next_below_w = i64::MIN;
        let two_p = 2 * MpFloat::<N>::PRECISION_BITS as i64;
        visit(&mut |a, b| {
            if a.kind.abs() != mpfr::REGULAR_KIND || b.kind.abs() != mpfr::REGULAR_KIND {
                return true;
            }
            let e = a.exponent as i64 + b.exponent as i64;
            let b_lo = e - two_p;
            let b_hi = e - 1;
            let t_w_lo = b_lo.div_euclid(64);
            let t_w_hi = b_hi.div_euclid(64);
            if t_w_lo >= prev_bound {
                return true;
            }
            if t_w_hi < w_lo {
                rem_count += 1;
                next_below_w = next_below_w.max(t_w_hi);
                return true;
            }
            unsafe {
                gmp::mpn_mul(
                    prod.as_mut_ptr(),
                    a.limbs.as_ptr(),
                    N as _,
                    b.limbs.as_ptr(),
                    N as _,
                );
            }
            let sh = b_lo.rem_euclid(64) as u32;
            let dst = if (a.kind < 0) != (b.kind < 0) {
                &mut neg
            } else {
                &mut pos
            };
            let mut has_lower = false;
            let mut prev_hi = 0u64;
            for k in 0..=2 * N {
                let word = if k < 2 * N {
                    let v = prod[k];
                    if sh == 0 {
                        v
                    } else {
                        let w = (v << sh) | prev_hi;
                        prev_hi = v >> (64 - sh);
                        w
                    }
                } else if sh == 0 {
                    0
                } else {
                    prev_hi
                };
                if word == 0 {
                    continue;
                }
                let w = t_w_lo + k as i64;
                if w >= prev_bound {
                    continue;
                }
                if w >= w_lo {
                    dst[(w - w_lo) as usize] += word as u128;
                } else {
                    has_lower = true;
                }
            }
            if has_lower {
                rem_count += 1;
                next_below_w = next_below_w.max(w_lo - 1);
            }
            true
        });
        let (r_neg, r_mag, r_len) = resolve_pos_neg(&pos, &neg);
        (r_neg, r_mag, r_len, rem_count, next_below_w)
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_sign_below<const N: usize>(
        visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
        win: usize,
        slots: usize,
        mut prev_bound: i64,
        mut next_below_w: i64,
        mut init_neg: bool,
        mut init_mag: Vec<u64>,
        mut init_len: usize,
        mut init_w_lo: i64,
        prod: &mut [u64],
    ) -> i8 {
        loop {
            let w_lo = if init_len == 0 {
                (next_below_w + 1) - win as i64
            } else {
                let step = (win - init_len - 2) as i64;
                init_w_lo - step
            };
            let (r_neg, r_mag, r_len, rem_count, nbw) = eval_window(
                visit,
                slots,
                w_lo,
                prev_bound,
                init_neg,
                &init_mag[..init_len],
                init_w_lo,
                prod,
            );
            if rem_count == 0 {
                return if r_len == 0 {
                    0
                } else if r_neg {
                    -1
                } else {
                    1
                };
            }
            if mag_gt_u128(&r_mag, r_len, rem_count) {
                return if r_neg { -1 } else { 1 };
            }
            prev_bound = w_lo;
            next_below_w = nbw;
            init_neg = r_neg;
            init_mag = r_mag;
            init_len = r_len;
            init_w_lo = w_lo;
        }
    }

    let p_bits = MpFloat::<N>::PRECISION_BITS;
    let mut prev_bound = i64::MAX;
    let mut w_lo = ((emax - 1).div_euclid(64) + 1) - win as i64;
    let mut init_neg = false;
    let mut init_mag = vec![0u64; slots];
    let mut init_len = 0usize;
    let mut init_w_lo = w_lo;
    let mut prod = vec![0u64; 2 * N];

    let to_val = |neg: bool, mag: &[u64], len: usize, scale: i64| -> (MpFloat<N>, i64) {
        if len == 0 {
            (MpFloat::<N>::default(), 0)
        } else if shifted_out {
            from_scaled_shifted_parts(neg, &mag[..len], scale)
        } else {
            (MpFloat::<N>::from_scaled_integer(neg, &mag[..len], scale), 0)
        }
    };

    loop {
        let (r_neg, r_mag, r_len, rem_count, next_below_w) = eval_window(
            visit,
            slots,
            w_lo,
            prev_bound,
            init_neg,
            &init_mag[..init_len],
            init_w_lo,
            &mut prod,
        );
        if rem_count == 0 {
            return to_val(r_neg, &r_mag, r_len, w_lo * 64);
        }
        let (lo_neg, lo_mag, lo_len) = add_sub_u128_signed(r_neg, &r_mag, r_len, rem_count, false);
        let (hi_neg, hi_mag, hi_len) = add_sub_u128_signed(r_neg, &r_mag, r_len, rem_count, true);
        let (f_lo, sh_lo) = to_val(lo_neg, &lo_mag, lo_len, w_lo * 64);
        let (f_hi, sh_hi) = to_val(hi_neg, &hi_mag, hi_len, w_lo * 64);
        if sh_lo == sh_hi && mp_bits_eq(&f_lo, &f_hi) {
            return (f_lo, sh_lo);
        }
        if r_len == 0 {
            prev_bound = w_lo;
            w_lo = (next_below_w + 1) - win as i64;
            init_len = 0;
            init_w_lo = w_lo;
            continue;
        }
        let r_msb_local = (r_len - 1) * 64 + (63 - r_mag[r_len - 1].leading_zeros() as usize);
        if r_msb_local >= 128 + p_bits + 2 {
            let mid_bit = r_msb_local - p_bits - 1;
            let half_word = (mid_bit - 1) / 64;
            let half_shift = (mid_bit - 1) % 64;
            let round_up_mag = ((r_mag[half_word] >> half_shift) & 1) != 0;
            let mw = mid_bit / 64;
            let ms = mid_bit % 64;
            let low_mask = if ms == 0 { 0u64 } else { (1u64 << ms) - 1 };

            let mut m_mag = r_mag.clone();
            for slot in &mut m_mag[..mw] {
                *slot = 0;
            }
            m_mag[mw] &= !low_mask;

            let mut delta_mag = vec![0u64; slots];
            let delta_neg;
            if !round_up_mag {
                for i in 0..mw {
                    delta_mag[i] = r_mag[i];
                }
                delta_mag[mw] = r_mag[mw] & low_mask;
                delta_neg = r_neg;
            } else {
                let mut carry = 1u64 << ms;
                let mut i = mw;
                while carry != 0 && i < slots {
                    let s = (m_mag[i] as u128) + (carry as u128);
                    m_mag[i] = s as u64;
                    carry = (s >> 64) as u64;
                    i += 1;
                }
                let mut borrow = 0u128;
                for i in 0..mw {
                    let b = (r_mag[i] as u128) + borrow;
                    if b == 0 {
                        delta_mag[i] = 0;
                        borrow = 0;
                    } else {
                        delta_mag[i] = ((1u128 << 64) - b) as u64;
                        borrow = 1;
                    }
                }
                let target_w = 1u128 << ms;
                let sub_w = ((r_mag[mw] & low_mask) as u128) + borrow;
                delta_mag[mw] = (target_w - sub_w) as u64;
                delta_neg = !r_neg;
            }
            let mut m_len = slots;
            while m_len > 0 && m_mag[m_len - 1] == 0 {
                m_len -= 1;
            }
            let mut delta_len = mw + 1;
            while delta_len > 0 && delta_mag[delta_len - 1] == 0 {
                delta_len -= 1;
            }
            let s = exact_sign_below(
                visit,
                win,
                slots,
                w_lo,
                next_below_w,
                delta_neg,
                delta_mag,
                delta_len,
                w_lo,
                &mut prod,
            );
            return if s < 0 {
                (f_lo, sh_lo)
            } else if s > 0 {
                (f_hi, sh_hi)
            } else {
                to_val(r_neg, &m_mag, m_len, w_lo * 64)
            };
        }
        let step = (win - r_len - 2) as i64;
        prev_bound = w_lo;
        init_neg = r_neg;
        init_mag = r_mag;
        init_len = r_len;
        init_w_lo = w_lo;
        w_lo -= step;
    }
}

/// Exact dot over two equal-length slices: one exponent scan, one
/// accumulation pass, no collected term list. Same value as `dot`.
pub(crate) fn dot_slices<'a, const N: usize>(
    a: &'a [MpFloat<N>],
    b: &'a [MpFloat<N>],
    chain: impl Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
) -> MpFloat<N> {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return MpFloat::<N>::default();
    }
    if a.len() == 1
        && a[0].kind.abs() == mpfr::REGULAR_KIND
        && b[0].kind.abs() == mpfr::REGULAR_KIND
    {
        return a[0] * b[0];
    }
    if a.len() == 2 {
        return MpFloat::<N>::dot_fma2(&a[0], &b[0], &a[1], &b[1]);
    }
    if N > MAX_N {
        return dot_mpfr(a.iter().zip(b), chain);
    }
    if window_first::<N>() {
        if let Some(v) = window_dot(a.iter().zip(b)) {
            return v;
        }
    }
    let regular = |k: i32| k.abs() == mpfr::REGULAR_KIND;
    let zero = |k: i32| k.abs() == mpfr::ZERO_KIND;
    let (mut emin, mut emax, mut finite) = (i64::MAX, i64::MIN, true);
    for (x, y) in a.iter().zip(b) {
        if regular(x.kind) && regular(y.kind) {
            let e = x.exponent as i64 + y.exponent as i64;
            emin = emin.min(e);
            emax = emax.max(e);
        } else if !(zero(x.kind) && (zero(y.kind) || regular(y.kind))
            || zero(y.kind) && regular(x.kind))
        {
            finite = false;
        }
    }
    if !finite {
        return dot(a.iter().zip(b), chain);
    }
    if emin == i64::MAX {
        return MpFloat::<N>::default();
    }
    let scratch =
        SCRATCH.try_with(|s| s.try_borrow_mut().ok().map(|mut s| std::mem::take(&mut *s)));
    let Ok(Some(mut scratch)) = scratch else {
        return dot_mpfr(a.iter().zip(b), chain);
    };
    let terms = a
        .iter()
        .zip(b)
        .filter(|(x, y)| regular(x.kind) && regular(y.kind));
    let exact = accumulate(
        &mut scratch.pos,
        &mut scratch.neg,
        emin,
        emax,
        N <= INLINE_N,
        terms,
    );
    let _ = SCRATCH.try_with(|s| {
        if let Ok(mut slot) = s.try_borrow_mut() {
            *slot = scratch;
        }
    });
    exact.unwrap_or_else(|| dot_mpfr(a.iter().zip(b), chain))
}

/// Exponent-sum reach, in limbs, of [`window_dot`] on each side of a dot's
/// first nonzero term. BFSS arrow-leaf dots span under 16 limbs; a wider
/// dot continues in the slot kernel ([`widen`]).
const WINDOW: usize = 16;

/// Squared kind product of two regular factors, and the least one of two
/// finite factors. Kinds are 0 (NaN), ±1 (inf), ±2 (zero) and ±3 (regular),
/// signed by the value: the product of two kinds has the product's sign, and
/// its square is 81 for regular factors, 16 or 36 for an exact zero of finite
/// factors and below 16 when a factor is NaN or infinite (no sign to branch
/// on).
const BOTH: i32 = (mpfr::REGULAR_KIND * mpfr::REGULAR_KIND).pow(2);
const FINITE: i32 = (mpfr::ZERO_KIND * mpfr::ZERO_KIND).pow(2);

/// A dot over any term sequence (contiguous, strided or gathered operands)
/// in one pass, without the exponent scan: bit 0 of the limb accumulators
/// weighs 2^(e0 - 64·WINDOW - 2P) for the first nonzero term's exponent sum
/// e0, and each product adds by one carry chain. The sum is the same exact
/// integer at another alignment, so the value is that of the scanned path.
/// A term more than `WINDOW` limbs from e0 hands the partial sums and the
/// terms left to [`widen`]. `None` when a term is non-finite or the terms
/// span more than the accumulator bound.
struct IfmaBatch {
    #[cfg(target_arch = "x86_64")]
    a: [*const u64; 8],
    #[cfg(target_arch = "x86_64")]
    b: [*const u64; 8],
    #[cfg(target_arch = "x86_64")]
    dst: [*mut u64; 8],
    #[cfg(target_arch = "x86_64")]
    shift: [u64; 8],
    #[cfg(target_arch = "x86_64")]
    len: usize,
}

impl IfmaBatch {
    #[inline(always)]
    fn new() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            a: [std::ptr::null(); 8],
            #[cfg(target_arch = "x86_64")]
            b: [std::ptr::null(); 8],
            #[cfg(target_arch = "x86_64")]
            dst: [std::ptr::null_mut(); 8],
            #[cfg(target_arch = "x86_64")]
            shift: [0u64; 8],
            #[cfg(target_arch = "x86_64")]
            len: 0,
        }
    }

    #[inline(always)]
    unsafe fn push<const N: usize>(
        &mut self,
        _a: *const u64,
        _b: *const u64,
        _dst: *mut u64,
        _shift: u32,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            self.a[self.len] = _a;
            self.b[self.len] = _b;
            self.dst[self.len] = _dst;
            self.shift[self.len] = _shift as u64;
            self.len += 1;
            if self.len == 8 {
                x86::add_terms_ifma::<N>(&self.a, &self.b, &self.dst, &self.shift);
                self.len = 0;
            }
        }
    }

    #[inline(always)]
    unsafe fn flush<const N: usize>(&mut self, _fast: bool) {
        #[cfg(target_arch = "x86_64")]
        if self.len > 0 {
            x86::flush_terms::<N>(&self.a, &self.b, &self.dst, &self.shift, self.len, _fast);
            self.len = 0;
        }
    }
}

struct WindowLane {
    accs: [*mut u64; 2],
    base: i64,
    init: bool,
    low: u64,
    high: u64,
    signs: u8,
}

impl WindowLane {
    #[inline(always)]
    fn new(pos: *mut u64, neg: *mut u64, init: bool, base: i64) -> Self {
        Self {
            accs: [pos, neg],
            base,
            init,
            low: 64 * WINDOW as u64,
            high: 64 * WINDOW as u64,
            signs: 0,
        }
    }

    #[inline(always)]
    unsafe fn push_regular<const N: usize, const CHECK_INIT: bool>(
        &mut self,
        a: &MpFloat<N>,
        a_single: Option<bool>,
        y: &MpFloat<N>,
        batch: &mut IfmaBatch,
        fast: bool,
        use_ifma: bool,
    ) -> bool {
        let Some(e_sum) = (a.exponent as i64).checked_add(y.exponent as i64) else {
            return false;
        };
        if CHECK_INIT && !self.init {
            let Some(b0) = e_sum.checked_sub(64 * WINDOW as i64) else {
                return false;
            };
            self.base = b0;
            self.init = true;
        }
        let Some(diff) = e_sum.checked_sub(self.base) else {
            return false;
        };
        if !(0..=128 * WINDOW as i64).contains(&diff) {
            return false;
        }
        let offset = diff as u64;
        self.low = self.low.min(offset);
        self.high = self.high.max(offset);
        let neg_sign = ((a.kind ^ y.kind) < 0) as usize;
        self.signs |= 1u8 << neg_sign;
        let dst = self.accs[neg_sign].add((offset / 64) as usize);
        let shift = (offset % 64) as u32;
        if N >= 4 && is_single_limb(&y.limbs) {
            add_term_nx1::<N>(dst, &a.limbs, y.limbs[N - 1], shift, fast);
        } else if a_single.unwrap_or_else(|| N >= 4 && is_single_limb(&a.limbs)) {
            add_term_nx1::<N>(dst, &y.limbs, a.limbs[N - 1], shift, fast);
        } else if std::ptr::eq(a, y) && (N == 4 || N == 8 || N == 12 || N == 16) && fast {
            let mut prod = [0u64; 2 * MAX_N];
            let prod = &mut prod[..2 * N];
            sqr_limbs::<N>(&a.limbs, prod);
            #[cfg(target_arch = "x86_64")]
            x86::chain_limbs(dst, prod, shift);
            #[cfg(not(target_arch = "x86_64"))]
            add_chain(dst, prod, shift);
        } else if use_ifma {
            batch.push::<N>(a.limbs.as_ptr(), y.limbs.as_ptr(), dst, shift);
        } else if fast {
            #[cfg(target_arch = "x86_64")]
            x86::add_term::<N>(dst, &a.limbs, &y.limbs, shift);
        } else {
            let mut prod = [0u64; 2 * MAX_N];
            let prod = &mut prod[..2 * N];
            mul_limbs::<N>(&a.limbs, &y.limbs, prod);
            add_chain(dst, prod, shift);
        }
        true
    }

    #[inline(always)]
    fn dirty_range<const N: usize>(&self, len: usize) -> (usize, usize) {
        (
            (self.low / 64) as usize,
            ((self.high / 64) as usize + 2 * N + 3).min(len),
        )
    }

    #[inline(always)]
    fn finish<const N: usize>(
        &self,
        pos: &mut [u64],
        neg: &mut [u64],
        len: usize,
    ) -> Option<MpFloat<N>> {
        if !self.init {
            return Some(MpFloat::<N>::default());
        }
        let (l0, l1) = self.dirty_range::<N>(len);
        let emin = self.base + 64 * l0 as i64;
        if self.signs == 1 {
            let scale = emin - 2 * MpFloat::<N>::PRECISION_BITS as i64;
            return Some(MpFloat::<N>::from_scaled_integer(
                false,
                &pos[l0..l1],
                scale,
            ));
        }
        if self.signs == 2 {
            let scale = emin - 2 * MpFloat::<N>::PRECISION_BITS as i64;
            return Some(MpFloat::<N>::from_scaled_integer(true, &neg[l0..l1], scale));
        }
        round_acc(&mut pos[l0..l1], &mut neg[l0..l1], l1 - l0, emin)
    }
}

#[inline(always)]
fn window_dot<'a, const N: usize>(
    mut pairs: impl Iterator<Item = Pair<'a, N>> + Clone,
) -> Option<MpFloat<N>> {
    let (x, y) = loop {
        // Every product is an exact zero.
        let Some((x, y)) = pairs.next() else {
            return Some(MpFloat::<N>::default());
        };
        let k = (x.kind * y.kind).pow(2);
        if k == BOTH {
            break (x, y);
        }
        if k < FINITE {
            return None;
        }
    };
    let base = (x.exponent as i64)
        .checked_add(y.exponent as i64)?
        .checked_sub(64 * WINDOW as i64)?;
    // The farthest term ends at limb 2·WINDOW + 2N + 1; one limb more holds
    // the carries of up to 2^64 terms.
    let len = 2 * WINDOW + 2 * N + 3;
    #[cfg(target_arch = "x86_64")]
    let fast = x86::fast();
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;
    #[cfg(target_arch = "x86_64")]
    let use_ifma = matches!(N, 4 | 8 | 12 | 16) && x86::has_ifma();
    #[cfg(not(target_arch = "x86_64"))]
    let use_ifma = false;
    with_window_dirty::<N, _>(len, |pos, neg| {
        let mut lane = WindowLane::new(pos.as_mut_ptr(), neg.as_mut_ptr(), true, base);
        let mut batch = IfmaBatch::new();
        let mut term = (x, y);
        let result = loop {
            let (x, y) = term;
            let kind = x.kind * y.kind;
            if kind * kind == BOTH {
                // SAFETY: lane checks that offset/64 + 2N + 1 < len - 1.
                if !unsafe { lane.push_regular::<N, false>(x, None, y, &mut batch, fast, use_ifma) }
                {
                    unsafe { batch.flush::<N>(fast) };
                    if (x.exponent as i64).checked_add(y.exponent as i64).is_none() {
                        break None;
                    }
                    let mut visit_rest =
                        |emit: &mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool| {
                            for (a, b) in pairs.clone() {
                                if !emit(a, b) {
                                    break;
                                }
                            }
                        };
                    break widen_dyn::<N>(pos, neg, base, term, &mut visit_rest);
                }
            } else if kind * kind < FINITE {
                break None;
            }
            match pairs.next() {
                Some(next) => term = next,
                None => {
                    unsafe { batch.flush::<N>(fast) };
                    break lane.finish::<N>(pos, neg, len);
                }
            }
        };
        let (l0, l1) = lane.dirty_range::<N>(len);
        (result, lane.signs, l0, l1)
    })
}

/// The rest of a [`window_dot`] whose term `first` left the window: the
/// terms from `first` on are scanned and summed by the slot kernel, aligned
/// to hold the window's partial sums `pos - neg` (bit 0 weighing
/// 2^(base - 2P)) as well. The whole is the same exact integer, rounded
/// once. `None` for a non-finite term or a span beyond the accumulator bound.
#[cold]
#[inline(never)]
fn widen_dyn<const N: usize>(
    pos: &[u64],
    neg: &[u64],
    base: i64,
    first: Pair<'_, N>,
    visit_rest: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> Option<MpFloat<N>> {
    let (mut emin, mut emax) = (i64::MAX, i64::MIN);
    let mut ok_scan = true;
    let mut scan_pair = |x: &MpFloat<N>, y: &MpFloat<N>| -> bool {
        let k = (x.kind * y.kind).pow(2);
        if k == BOTH {
            let Some(e) = (x.exponent as i64).checked_add(y.exponent as i64) else {
                ok_scan = false;
                return false;
            };
            emin = emin.min(e);
            emax = emax.max(e);
        } else if k < FINITE {
            ok_scan = false;
            return false;
        }
        true
    };
    if !scan_pair(first.0, first.1) {
        return None;
    }
    visit_rest(&mut scan_pair);
    if !ok_scan {
        return None;
    }
    // The window's sums fill `pos.len()` limbs from bit `base - lo`.
    let lo = emin.min(base);
    let hi = emax.max(base.checked_add(64 * (pos.len() as i64 - 2 * N as i64 - 2))?);
    let len = acc_len::<N>(lo, hi)?;
    let mut scratch = SCRATCH
        .try_with(|s| s.try_borrow_mut().ok().map(|mut s| std::mem::take(&mut *s)))
        .ok()??;
    for acc in [&mut scratch.pos, &mut scratch.neg] {
        acc.clear();
        acc.resize(len, 0);
    }
    let delta = base.checked_sub(lo)?;
    let (limb, shift) = ((delta / 64) as usize, (delta % 64) as u32);
    // SAFETY: `len` holds the window's limbs from `limb` and one shift slot.
    unsafe {
        add_shifted(scratch.pos.as_mut_ptr().add(limb), pos, shift);
        add_shifted(scratch.neg.as_mut_ptr().add(limb), neg, shift);
    }
    let mut visit_all = |emit: &mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool| {
        if emit(first.0, first.1) {
            visit_rest(emit);
        }
    };
    let ok = add_terms_dyn::<N>(
        &mut scratch.pos,
        &mut scratch.neg,
        lo,
        hi,
        len,
        N <= INLINE_N,
        &mut visit_all,
    );
    let out = if ok {
        round_slots(&mut scratch.pos, &mut scratch.neg, lo)
    } else {
        None
    };
    let _ = SCRATCH.try_with(|s| {
        if let Ok(mut slot) = s.try_borrow_mut() {
            *slot = scratch;
        }
    });
    out
}

/// Pre-zeroed thread-local accumulator for [`window_dot`]; each call clears
/// only the dirty limb slice `[l0..l1]` of the signs it actually touched
/// (typically 64–96 bytes instead of zeroing 752–1,536 bytes on every dot).
const MAX_WINDOW_LEN: usize = 2 * WINDOW + 2 * MAX_N + 3;

thread_local! {
    /// Four reusable exact-dot window accumulators: slots `[0, 1]` serve
    /// single-column `window_dot`, and all four slots `[0..4]` serve dual-RHS
    /// `window_dot_pair`.
    static WINDOW_ACC: RefCell<[[u64; MAX_WINDOW_LEN]; 4]> =
        const { RefCell::new([[0u64; MAX_WINDOW_LEN]; 4]) };
}

struct PanicClear<'a, const K: usize> {
    bufs: [&'a mut [u64]; K],
    armed: bool,
}

impl<const K: usize> Drop for PanicClear<'_, K> {
    fn drop(&mut self) {
        if self.armed {
            for b in &mut self.bufs {
                b.fill(0);
            }
        }
    }
}

#[inline(always)]
fn with_window_dirty<const N: usize, R>(
    len: usize,
    f: impl FnOnce(&mut [u64], &mut [u64]) -> (R, u8, usize, usize),
) -> R {
    let mut f = Some(f);
    let tls = WINDOW_ACC.try_with(|cell| {
        let mut guard = cell.try_borrow_mut().ok()?;
        let [pos, neg, ..] = &mut *guard;
        let mut clear = PanicClear {
            bufs: [&mut pos[..len], &mut neg[..len]],
            armed: true,
        };
        let [pos, neg] = &mut clear.bufs;
        let (res, signs, l0, l1) = (f.take().unwrap())(pos, neg);
        clear.armed = false;
        if signs & 1 != 0 {
            clear.bufs[0][l0..l1].fill(0);
        }
        if signs & 2 != 0 {
            clear.bufs[1][l0..l1].fill(0);
        }
        Some(res)
    });
    if let Ok(Some(res)) = tls {
        return res;
    }
    let mut pos = [0u64; MAX_WINDOW_LEN];
    let mut neg = [0u64; MAX_WINDOW_LEN];
    (f.unwrap())(&mut pos[..len], &mut neg[..len]).0
}

#[inline(always)]
fn with_window_pair_dirty<const N: usize, R>(
    len: usize,
    f: impl FnOnce(
        &mut [u64],
        &mut [u64],
        &mut [u64],
        &mut [u64],
    ) -> (R, u8, usize, usize, u8, usize, usize),
) -> R {
    let mut f = Some(f);
    let tls = WINDOW_ACC.try_with(|cell| {
        let mut guard = cell.try_borrow_mut().ok()?;
        let [p0, n0, p1, n1] = &mut *guard;
        let mut clear = PanicClear {
            bufs: [&mut p0[..len], &mut n0[..len], &mut p1[..len], &mut n1[..len]],
            armed: true,
        };
        let [p0, n0, p1, n1] = &mut clear.bufs;
        let (res, s0, l0_0, l1_0, s1, l0_1, l1_1) = (f.take().unwrap())(p0, n0, p1, n1);
        clear.armed = false;
        if s0 & 1 != 0 {
            clear.bufs[0][l0_0..l1_0].fill(0);
        }
        if s0 & 2 != 0 {
            clear.bufs[1][l0_0..l1_0].fill(0);
        }
        if s1 & 1 != 0 {
            clear.bufs[2][l0_1..l1_1].fill(0);
        }
        if s1 & 2 != 0 {
            clear.bufs[3][l0_1..l1_1].fill(0);
        }
        Some(res)
    });
    if let Ok(Some(res)) = tls {
        return res;
    }
    let mut p0 = [0u64; MAX_WINDOW_LEN];
    let mut n0 = [0u64; MAX_WINDOW_LEN];
    let mut p1 = [0u64; MAX_WINDOW_LEN];
    let mut n1 = [0u64; MAX_WINDOW_LEN];
    (f.unwrap())(
        &mut p0[..len],
        &mut n0[..len],
        &mut p1[..len],
        &mut n1[..len],
    )
    .0
}

#[inline(always)]
fn window_dot_pair<'a, const N: usize>(
    triples: impl Iterator<Item = Triple<'a, N>>,
) -> Option<(MpFloat<N>, MpFloat<N>)> {
    let len = 2 * WINDOW + 2 * N + 3;
    #[cfg(target_arch = "x86_64")]
    let fast = x86::fast();
    #[cfg(not(target_arch = "x86_64"))]
    let fast = false;
    #[cfg(target_arch = "x86_64")]
    let use_ifma = matches!(N, 4 | 8 | 12 | 16) && x86::has_ifma();
    #[cfg(not(target_arch = "x86_64"))]
    let use_ifma = false;

    with_window_pair_dirty::<N, _>(len, |pos0, neg0, pos1, neg1| {
        let mut lane0 = WindowLane::new(pos0.as_mut_ptr(), neg0.as_mut_ptr(), false, 0);
        let mut lane1 = WindowLane::new(pos1.as_mut_ptr(), neg1.as_mut_ptr(), false, 0);
        let mut batch = IfmaBatch::new();
        let mut ok = true;

        for (a, y0, y1) in triples {
            let ak = a.kind.abs();
            if ak == mpfr::ZERO_KIND {
                if y0.kind.abs() < mpfr::ZERO_KIND || y1.kind.abs() < mpfr::ZERO_KIND {
                    ok = false;
                    break;
                }
                continue;
            }
            if ak != mpfr::REGULAR_KIND {
                ok = false;
                break;
            }
            let a_single = N >= 4 && is_single_limb(&a.limbs);

            let y0k = y0.kind.abs();
            if y0k == mpfr::REGULAR_KIND {
                if !unsafe {
                    lane0.push_regular::<N, true>(a, Some(a_single), y0, &mut batch, fast, use_ifma)
                } {
                    ok = false;
                    break;
                }
            } else if y0k < mpfr::ZERO_KIND {
                ok = false;
                break;
            }

            let y1k = y1.kind.abs();
            if y1k == mpfr::REGULAR_KIND {
                if !unsafe {
                    lane1.push_regular::<N, true>(a, Some(a_single), y1, &mut batch, fast, use_ifma)
                } {
                    ok = false;
                    break;
                }
            } else if y1k < mpfr::ZERO_KIND {
                ok = false;
                break;
            }
        }

        let (l0_0, l1_0) = lane0.dirty_range::<N>(len);
        let (l0_1, l1_1) = lane1.dirty_range::<N>(len);
        let result = if !ok {
            None
        } else {
            unsafe { batch.flush::<N>(fast) };
            lane0
                .finish::<N>(pos0, neg0, len)
                .zip(lane1.finish::<N>(pos1, neg1, len))
        };
        (result, lane0.signs, l0_0, l1_0, lane1.signs, l0_1, l1_1)
    })
}

/// True when all lower `N - 1` limbs are zero (e.g. any `f64`-originated
/// value, power of two, or small integer), so `a * b` reduces from `N × N`
/// to `N × 1` limbs placed at `dst[N - 1..]`.
#[inline(always)]
fn is_single_limb<const N: usize>(limbs: &[u64; N]) -> bool {
    if limbs[0] != 0 {
        return false;
    }
    let mut i = 1;
    while i + 1 < N {
        if limbs[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// `dst[0..] += (a * (b_top * 2^(64*(N-1)))) << shift` for `shift < 64`.
///
/// # Safety
/// `dst` addresses at least `2N + 2` limbs holding the carried sum.
#[inline(always)]
unsafe fn add_term_nx1<const N: usize>(
    dst: *mut u64,
    a: &[u64; N],
    b_top: u64,
    shift: u32,
    fast: bool,
) {
    let dst_hi = dst.add(N - 1);
    #[cfg(target_arch = "x86_64")]
    if fast && shift != 0 {
        x86::add_term_nx1_fused::<N>(dst_hi, a.as_ptr(), b_top, shift);
        return;
    }
    let mut prod = MaybeUninit::<[u64; MAX_N + 1]>::uninit();
    let ptr = prod.as_mut_ptr().cast::<u64>();
    let mut carry = 0u64;
    for i in 0..N {
        let t = a[i] as u128 * b_top as u128 + carry as u128;
        *ptr.add(i) = t as u64;
        carry = (t >> 64) as u64;
    }
    *ptr.add(N) = carry;
    let p = std::slice::from_raw_parts(ptr, N + 1);
    let _ = fast;
    add_chain(dst_hi, p, shift);
}

/// `dst[0..] += limbs << shift` for `shift < 64`: one carry chain over
/// `limbs.len() + 1` limbs, then the carry onward.
///
/// # Safety
/// `dst` addresses limbs that hold the carried sum.
#[inline(always)]
unsafe fn add_chain(dst: *mut u64, limbs: &[u64], shift: u32) {
    let (mut below, mut c) = (0u64, false);
    for (t, &l) in limbs.iter().enumerate() {
        let piece = (l << shift) | ((below >> 1) >> (63 - shift));
        (*dst.add(t), c) = adc(*dst.add(t), piece, c);
        below = l;
    }
    let mut t = limbs.len();
    (*dst.add(t), c) = adc(*dst.add(t), (below >> 1) >> (63 - shift), c);
    while c {
        t += 1;
        (*dst.add(t), c) = (*dst.add(t)).overflowing_add(1);
    }
}

/// [`window_dot`] terms with BMI2 and ADX (Zen 2 and later; Intel since
/// Broadwell): `mulx` runs at one per cycle on Zen 2 where `mul` takes 1.7,
/// two carry chains (`adcx`/`adox`) form the product, `shlx`/`shrx` shift it
/// (the compiler's `shld` is microcoded on Zen), and the shifted product
/// adds to memory as one `adc` chain; wider products add as 4x4 blocks.
/// EPYC 7742, dump2223 factor leaf, ns per term against the portable
/// two-pass kernel: 2 limbs 11.2 -> 6.9, 4 limbs 24.0 -> 13.9, 8 limbs
/// 59.4 -> 46.6, 12 limbs 106 -> 95, 16 limbs 169 -> 168.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::asm;

    #[inline(always)]
    pub(super) fn fast() -> bool {
        use std::sync::atomic::{AtomicU8, Ordering};
        static FAST: AtomicU8 = AtomicU8::new(0);
        match FAST.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok =
                    std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("adx");
                FAST.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    /// `dst[0..] += (a * b) << shift` for `shift < 64`.
    ///
    /// # Safety
    /// The CPU has BMI2 and ADX; `dst` addresses limbs that hold the
    /// carried sum.
    #[inline(always)]
    pub(super) unsafe fn add_term<const N: usize>(
        dst: *mut u64,
        a: &[u64; N],
        b: &[u64; N],
        shift: u32,
    ) {
        let (a, b) = (a.as_ptr(), b.as_ptr());
        if N == 2 {
            chain(dst, mul2(a, b), shift);
        } else if N == 4 {
            chain(dst, mul4(a, b), shift);
        } else if N == 8 {
            // Inline Karatsuba `mul8` (3× `mul4` = 48 `mulx` vs 64 in schoolbook)
            // + single BMI2 `chain_limbs` (16 limbs).
            let p = mul8(a, b);
            chain_limbs(dst, &p, shift);
        } else if N == 12 {
            // Inline 3-way Karatsuba `mul12` (6× `mul4`, zero C FFI overhead).
            let p = mul12(a, b);
            chain_limbs(dst, &p, shift);
        } else if N == 16 {
            // Inline 2-level Karatsuba `mul16` (3× `mul8` = 144 `mulx`, zero C FFI).
            let p = mul16(a, b);
            chain_limbs(dst, &p, shift);
        } else {
            let mut prod = std::mem::MaybeUninit::<[u64; 2 * super::MAX_N]>::uninit();
            let p = prod.as_mut_ptr().cast::<u64>();
            super::mpn_mul_n::<N>(p, a, b);
            chain_limbs(dst, std::slice::from_raw_parts(p, 2 * N), shift);
        }
    }

    /// `a * b` for 2-limb `a` and `b`.
    #[inline(always)]
    pub(super) unsafe fn mul2(a: *const u64, b: *const u64) -> [u64; 4] {
        let mut p = [0u64; 4];
        asm!(
            "mov rdx, [{a}]",
            "mulx {p1}, {p0}, [{b}]",
            "mulx {p2}, {t}, [{b} + 8]",
            "add {p1}, {t}",
            "adc {p2}, 0",
            "mov rdx, [{a} + 8]",
            "mulx {u}, {t}, [{b}]",
            "mulx {p3}, {a}, [{b} + 8]",
            "add {u}, {a}",
            "adc {p3}, 0",
            "add {p1}, {t}",
            "adc {p2}, {u}",
            "adc {p3}, 0",
            a = inout(reg) a => _,
            b = in(reg) b,
            p0 = out(reg) p[0], p1 = out(reg) p[1], p2 = out(reg) p[2], p3 = out(reg) p[3],
            t = out(reg) _,
            u = out(reg) _,
            out("rdx") _,
            options(pure, readonly, nostack),
        );
        p
    }

    /// `a * b` for 4-limb `a` and `b`: row 0 by one chain, rows 1-3 adding
    /// low halves by `adcx` and high halves by `adox`.
    #[inline(always)]
    pub(super) unsafe fn mul4(a: *const u64, b: *const u64) -> [u64; 8] {
        let mut r = [0u64; 8];
        asm!(
            "mov rdx, [{a}]",
            "mulx {r1}, {r0}, [{b}]",
            "mulx {r2}, {l}, [{b} + 8]",
            "add {r1}, {l}",
            "mulx {r3}, {l}, [{b} + 16]",
            "adc {r2}, {l}",
            "mulx {r4}, {l}, [{b} + 24]",
            "adc {r3}, {l}",
            "adc {r4}, 0",
            "mov rdx, [{a} + 8]",
            "xor {r5:e}, {r5:e}",
            "mulx {h}, {l}, [{b}]",
            "adcx {r1}, {l}",
            "adox {r2}, {h}",
            "mulx {h}, {l}, [{b} + 8]",
            "adcx {r2}, {l}",
            "adox {r3}, {h}",
            "mulx {h}, {l}, [{b} + 16]",
            "adcx {r3}, {l}",
            "adox {r4}, {h}",
            "mulx {h}, {l}, [{b} + 24]",
            "adcx {r4}, {l}",
            "adox {r5}, {h}",
            "adc {r5}, 0",
            "mov rdx, [{a} + 16]",
            "xor {r6:e}, {r6:e}",
            "mulx {h}, {l}, [{b}]",
            "adcx {r2}, {l}",
            "adox {r3}, {h}",
            "mulx {h}, {l}, [{b} + 8]",
            "adcx {r3}, {l}",
            "adox {r4}, {h}",
            "mulx {h}, {l}, [{b} + 16]",
            "adcx {r4}, {l}",
            "adox {r5}, {h}",
            "mulx {h}, {l}, [{b} + 24]",
            "adcx {r5}, {l}",
            "adox {r6}, {h}",
            "adc {r6}, 0",
            "mov rdx, [{a} + 24]",
            "xor {r7:e}, {r7:e}",
            "mulx {h}, {l}, [{b}]",
            "adcx {r3}, {l}",
            "adox {r4}, {h}",
            "mulx {h}, {l}, [{b} + 8]",
            "adcx {r4}, {l}",
            "adox {r5}, {h}",
            "mulx {h}, {l}, [{b} + 16]",
            "adcx {r5}, {l}",
            "adox {r6}, {h}",
            "mulx {h}, {l}, [{b} + 24]",
            "adcx {r6}, {l}",
            "adox {r7}, {h}",
            "adc {r7}, 0",
            a = in(reg) a,
            b = in(reg) b,
            r0 = out(reg) r[0], r1 = out(reg) r[1], r2 = out(reg) r[2], r3 = out(reg) r[3],
            r4 = out(reg) r[4], r5 = out(reg) r[5], r6 = out(reg) r[6], r7 = out(reg) r[7],
            l = out(reg) _,
            h = out(reg) _,
            out("rdx") _,
            options(pure, readonly, nostack),
        );
        r
    }

    /// `a^2` for 4-limb `a`: 6 off-diagonal `mulx` doubled + 4 diagonal `mulx`
    /// (10 `mulx` total vs 16 in `mul4`), 100% in-register.
    #[inline(always)]
    pub(super) unsafe fn sqr4(a: *const u64) -> [u64; 8] {
        let mut r = [0u64; 8];
        asm!(
            // Off-diagonal row a0 * (a1, a2, a3) -> r1..r4
            "mov rdx, [{a}]",
            "mulx {r2}, {r1}, [{a} + 8]",
            "mulx {r3}, {l}, [{a} + 16]",
            "add {r2}, {l}",
            "mulx {r4}, {l}, [{a} + 24]",
            "adc {r3}, {l}",
            "adc {r4}, 0",
            // Off-diagonal row a1 * (a2, a3) -> add into r3..r5
            "mov rdx, [{a} + 8]",
            "xor {r5:e}, {r5:e}",
            "mulx {h}, {l}, [{a} + 16]",
            "adcx {r3}, {l}",
            "adox {r4}, {h}",
            "mulx {h}, {l}, [{a} + 24]",
            "adcx {r4}, {l}",
            "adox {r5}, {h}",
            "mov {r6:e}, 0",
            "adcx {r5}, {r6}",
            "adox {r5}, {r6}",
            // Off-diagonal a2 * a3 -> add into r5..r6
            "mov rdx, [{a} + 16]",
            "mulx {r6}, {l}, [{a} + 24]",
            "add {r5}, {l}",
            "adc {r6}, 0",
            // Double off-diagonal sum r1..r6 -> r1..r7
            "xor {r7:e}, {r7:e}",
            "add {r1}, {r1}",
            "adc {r2}, {r2}",
            "adc {r3}, {r3}",
            "adc {r4}, {r4}",
            "adc {r5}, {r5}",
            "adc {r6}, {r6}",
            "adc {r7}, {r7}",
            // Add diagonal squares a0^2, a1^2, a2^2, a3^2
            "mov rdx, [{a}]",
            "mulx {h}, {r0}, rdx",
            "add {r1}, {h}",
            "mov rdx, [{a} + 8]",
            "mulx {h}, {l}, rdx",
            "adc {r2}, {l}",
            "adc {r3}, {h}",
            "mov rdx, [{a} + 16]",
            "mulx {h}, {l}, rdx",
            "adc {r4}, {l}",
            "adc {r5}, {h}",
            "mov rdx, [{a} + 24]",
            "mulx {h}, {l}, rdx",
            "adc {r6}, {l}",
            "adc {r7}, {h}",
            a = in(reg) a,
            r0 = out(reg) r[0], r1 = out(reg) r[1], r2 = out(reg) r[2], r3 = out(reg) r[3],
            r4 = out(reg) r[4], r5 = out(reg) r[5], r6 = out(reg) r[6], r7 = out(reg) r[7],
            l = out(reg) _,
            h = out(reg) _,
            out("rdx") _,
            options(pure, readonly, nostack),
        );
        r
    }

    /// `a^2` for 8-limb `a`: `a0^2 + 2*(a0*a1)*2^256 + a1^2*2^512` using
    /// `2*sqr4 + mul4` (36 `mulx` total vs 64 in 2×2 `mul4`).
    #[inline(always)]
    pub(super) unsafe fn sqr8(a: *const u64) -> [u64; 16] {
        let p0 = sqr4(a);
        let p1 = sqr4(a.add(4));
        let pm = mul4(a, a.add(4));
        let mut r = [0u64; 16];
        r[0] = p0[0];
        r[1] = p0[1];
        r[2] = p0[2];
        r[3] = p0[3];
        let mut c = 0u128;
        for i in 0..4 {
            let s = p0[4 + i] as u128 + ((pm[i] as u128) << 1) + c;
            r[4 + i] = s as u64;
            c = s >> 64;
        }
        for i in 0..4 {
            let s = p1[i] as u128 + ((pm[4 + i] as u128) << 1) + c;
            r[8 + i] = s as u64;
            c = s >> 64;
        }
        for i in 0..4 {
            let s = p1[4 + i] as u128 + c;
            r[12 + i] = s as u64;
            c = s >> 64;
        }
        r
    }

    /// `a * b` for 8-limb `a` and `b` via unsigned Karatsuba (`3*mul4` = 48 `mulx`
    /// vs 64 in 2×2 schoolbook).
    #[inline(always)]
    pub(super) unsafe fn mul8(a: *const u64, b: *const u64) -> [u64; 16] {
        let p0 = mul4(a, b);
        let p1 = mul4(a.add(4), b.add(4));

        // sa = a0 + a1 (4 limbs + 1-bit carry ca), sb = b0 + b1 (4 limbs + 1-bit carry cb).
        let mut sa = [0u64; 4];
        let mut ca = false;
        for i in 0..4 {
            let (v, c1) = (*a.add(i)).overflowing_add(*a.add(4 + i));
            let (v, c2) = v.overflowing_add(ca as u64);
            sa[i] = v;
            ca = c1 | c2;
        }
        let mut sb = [0u64; 4];
        let mut cb = false;
        for i in 0..4 {
            let (v, c1) = (*b.add(i)).overflowing_add(*b.add(4 + i));
            let (v, c2) = v.overflowing_add(cb as u64);
            sb[i] = v;
            cb = c1 | c2;
        }

        let mut pm = mul4(sa.as_ptr(), sb.as_ptr());
        let mut pm_hi = (ca && cb) as u64;
        // Branchless carry fixups eliminate ~44% misprediction rate on random limbs.
        let ma = 0u64.wrapping_sub(ca as u64);
        let mut c = false;
        for i in 0..4 {
            let (v, c1) = pm[4 + i].overflowing_add(sb[i] & ma);
            let (v, c2) = v.overflowing_add(c as u64);
            pm[4 + i] = v;
            c = c1 | c2;
        }
        pm_hi += c as u64;
        let mb = 0u64.wrapping_sub(cb as u64);
        let mut c = false;
        for i in 0..4 {
            let (v, c1) = pm[4 + i].overflowing_add(sa[i] & mb);
            let (v, c2) = v.overflowing_add(c as u64);
            pm[4 + i] = v;
            c = c1 | c2;
        }
        pm_hi += c as u64;

        // mid = (a0+a1)(b0+b1) - p0 - p1 >= 0 (guaranteed non-negative).
        let mut b0 = false;
        for i in 0..8 {
            let (v, br1) = pm[i].overflowing_sub(p0[i]);
            let (v, br2) = v.overflowing_sub(b0 as u64);
            pm[i] = v;
            b0 = br1 | br2;
        }
        pm_hi -= b0 as u64;
        let mut b1 = false;
        for i in 0..8 {
            let (v, br1) = pm[i].overflowing_sub(p1[i]);
            let (v, br2) = v.overflowing_sub(b1 as u64);
            pm[i] = v;
            b1 = br1 | br2;
        }
        pm_hi -= b1 as u64;

        let mut r = [0u64; 16];
        r[0] = p0[0];
        r[1] = p0[1];
        r[2] = p0[2];
        r[3] = p0[3];
        let mut c = false;
        for i in 0..4 {
            let (v, c1) = p0[4 + i].overflowing_add(pm[i]);
            let (v, c2) = v.overflowing_add(c as u64);
            r[4 + i] = v;
            c = c1 | c2;
        }
        for i in 0..4 {
            let (v, c1) = p1[i].overflowing_add(pm[4 + i]);
            let (v, c2) = v.overflowing_add(c as u64);
            r[8 + i] = v;
            c = c1 | c2;
        }
        let mut carry = pm_hi + c as u64;
        for i in 0..4 {
            let (v, ov) = p1[4 + i].overflowing_add(carry);
            r[12 + i] = v;
            carry = ov as u64;
        }
        r
    }

    /// Unsigned Karatsuba cross-term `x0*y1 + x1*y0 = (x0+x1)(y0+y1) - px0 - px1 >= 0`
    /// for 4-limb blocks, returning `(lo[8], hi)` with `hi <= 1`.
    #[inline(always)]
    unsafe fn karatsuba_mid4(
        x0: *const u64,
        x1: *const u64,
        y0: *const u64,
        y1: *const u64,
        px0: &[u64; 8],
        px1: &[u64; 8],
    ) -> ([u64; 8], u64) {
        let mut sx = [0u64; 4];
        let mut cx = false;
        for i in 0..4 {
            let (v, c1) = (*x0.add(i)).overflowing_add(*x1.add(i));
            let (v, c2) = v.overflowing_add(cx as u64);
            sx[i] = v;
            cx = c1 | c2;
        }
        let mut sy = [0u64; 4];
        let mut cy = false;
        for i in 0..4 {
            let (v, c1) = (*y0.add(i)).overflowing_add(*y1.add(i));
            let (v, c2) = v.overflowing_add(cy as u64);
            sy[i] = v;
            cy = c1 | c2;
        }
        let mut pm = mul4(sx.as_ptr(), sy.as_ptr());
        let mut pm_hi = (cx && cy) as u64;
        let mx = 0u64.wrapping_sub(cx as u64);
        let mut c = false;
        for i in 0..4 {
            let (v, c1) = pm[4 + i].overflowing_add(sy[i] & mx);
            let (v, c2) = v.overflowing_add(c as u64);
            pm[4 + i] = v;
            c = c1 | c2;
        }
        pm_hi += c as u64;
        let my = 0u64.wrapping_sub(cy as u64);
        let mut c = false;
        for i in 0..4 {
            let (v, c1) = pm[4 + i].overflowing_add(sx[i] & my);
            let (v, c2) = v.overflowing_add(c as u64);
            pm[4 + i] = v;
            c = c1 | c2;
        }
        pm_hi += c as u64;
        let mut b0 = false;
        for i in 0..8 {
            let (v, br1) = pm[i].overflowing_sub(px0[i]);
            let (v, br2) = v.overflowing_sub(b0 as u64);
            pm[i] = v;
            b0 = br1 | br2;
        }
        pm_hi -= b0 as u64;
        let mut b1 = false;
        for i in 0..8 {
            let (v, br1) = pm[i].overflowing_sub(px1[i]);
            let (v, br2) = v.overflowing_sub(b1 as u64);
            pm[i] = v;
            b1 = br1 | br2;
        }
        pm_hi -= b1 as u64;
        (pm, pm_hi)
    }

    /// `a * b` for 12-limb `a` and `b` via 3-block unsigned Karatsuba
    /// (`6*mul4` = 96 `mulx` vs 144 in schoolbook).
    #[inline]
    pub(super) unsafe fn mul12(a: *const u64, b: *const u64) -> [u64; 24] {
        let p0 = mul4(a, b);
        let p1 = mul4(a.add(4), b.add(4));
        let p2 = mul4(a.add(8), b.add(8));
        let (m01, h01) = karatsuba_mid4(a, a.add(4), b, b.add(4), &p0, &p1);
        let (m02, h02) = karatsuba_mid4(a, a.add(8), b, b.add(8), &p0, &p2);
        let (m12, h12) = karatsuba_mid4(a.add(4), a.add(8), b.add(4), b.add(8), &p1, &p2);

        let mut r = [0u64; 24];
        r[0..8].copy_from_slice(&p0);
        r[8..16].copy_from_slice(&p1);
        r[16..24].copy_from_slice(&p2);

        #[inline(always)]
        fn add_at(r: &mut [u64; 24], off: usize, m: &[u64; 8], hi: u64) {
            let mut c = false;
            for i in 0..8 {
                let (v, c1) = r[off + i].overflowing_add(m[i]);
                let (v, c2) = v.overflowing_add(c as u64);
                r[off + i] = v;
                c = c1 | c2;
            }
            let mut carry = hi + c as u64;
            let mut idx = off + 8;
            while carry != 0 && idx < 24 {
                let (v, ov) = r[idx].overflowing_add(carry);
                r[idx] = v;
                carry = ov as u64;
                idx += 1;
            }
        }
        add_at(&mut r, 4, &m01, h01);
        add_at(&mut r, 8, &m02, h02);
        add_at(&mut r, 12, &m12, h12);
        r
    }

    /// `a^2` for 12-limb `a`: `a0^2 + a1^2*B^2 + a2^2*B^4 + 2*(a0*a1*B + a0*a2*B^2 + a1*a2*B^3)`
    /// using `3*sqr4 + 3*mul4` (78 `mulx` total, branchless).
    #[inline]
    pub(super) unsafe fn sqr12(a: *const u64) -> [u64; 24] {
        let p0 = sqr4(a);
        let p1 = sqr4(a.add(4));
        let p2 = sqr4(a.add(8));
        let m01 = mul4(a, a.add(4));
        let m02 = mul4(a, a.add(8));
        let m12 = mul4(a.add(4), a.add(8));

        let mut r = [0u64; 24];
        r[0..8].copy_from_slice(&p0);
        r[8..16].copy_from_slice(&p1);
        r[16..24].copy_from_slice(&p2);

        #[inline(always)]
        fn add_twice_at(r: &mut [u64; 24], off: usize, m: &[u64; 8]) {
            let mut c = 0u128;
            for i in 0..8 {
                let s = r[off + i] as u128 + ((m[i] as u128) << 1) + c;
                r[off + i] = s as u64;
                c = s >> 64;
            }
            let mut idx = off + 8;
            while c != 0 && idx < 24 {
                let s = r[idx] as u128 + c;
                r[idx] = s as u64;
                c = s >> 64;
                idx += 1;
            }
        }
        add_twice_at(&mut r, 4, &m01);
        add_twice_at(&mut r, 8, &m02);
        add_twice_at(&mut r, 12, &m12);
        r
    }

    /// `a * b` for 16-limb `a` and `b` via 2-level unsigned Karatsuba
    /// (`3*mul8` = 144 `mulx` vs 256 in schoolbook).
    #[inline]
    pub(super) unsafe fn mul16(a: *const u64, b: *const u64) -> [u64; 32] {
        let p0 = mul8(a, b);
        let p1 = mul8(a.add(8), b.add(8));

        let mut sa = [0u64; 8];
        let mut ca = false;
        for i in 0..8 {
            let (v, c1) = (*a.add(i)).overflowing_add(*a.add(8 + i));
            let (v, c2) = v.overflowing_add(ca as u64);
            sa[i] = v;
            ca = c1 | c2;
        }
        let mut sb = [0u64; 8];
        let mut cb = false;
        for i in 0..8 {
            let (v, c1) = (*b.add(i)).overflowing_add(*b.add(8 + i));
            let (v, c2) = v.overflowing_add(cb as u64);
            sb[i] = v;
            cb = c1 | c2;
        }

        let mut pm = mul8(sa.as_ptr(), sb.as_ptr());
        let mut pm_hi = (ca && cb) as u64;
        // Branchless carry fixups eliminate ~44% misprediction rate on random limbs.
        let ma = 0u64.wrapping_sub(ca as u64);
        let mut c = false;
        for i in 0..8 {
            let (v, c1) = pm[8 + i].overflowing_add(sb[i] & ma);
            let (v, c2) = v.overflowing_add(c as u64);
            pm[8 + i] = v;
            c = c1 | c2;
        }
        pm_hi += c as u64;
        let mb = 0u64.wrapping_sub(cb as u64);
        let mut c = false;
        for i in 0..8 {
            let (v, c1) = pm[8 + i].overflowing_add(sa[i] & mb);
            let (v, c2) = v.overflowing_add(c as u64);
            pm[8 + i] = v;
            c = c1 | c2;
        }
        pm_hi += c as u64;

        let mut b0 = false;
        for i in 0..16 {
            let (v, br1) = pm[i].overflowing_sub(p0[i]);
            let (v, br2) = v.overflowing_sub(b0 as u64);
            pm[i] = v;
            b0 = br1 | br2;
        }
        pm_hi -= b0 as u64;
        let mut b1 = false;
        for i in 0..16 {
            let (v, br1) = pm[i].overflowing_sub(p1[i]);
            let (v, br2) = v.overflowing_sub(b1 as u64);
            pm[i] = v;
            b1 = br1 | br2;
        }
        pm_hi -= b1 as u64;

        let mut r = [0u64; 32];
        r[0..8].copy_from_slice(&p0[0..8]);
        let mut c = false;
        for i in 0..8 {
            let (v, c1) = p0[8 + i].overflowing_add(pm[i]);
            let (v, c2) = v.overflowing_add(c as u64);
            r[8 + i] = v;
            c = c1 | c2;
        }
        for i in 0..8 {
            let (v, c1) = p1[i].overflowing_add(pm[8 + i]);
            let (v, c2) = v.overflowing_add(c as u64);
            r[16 + i] = v;
            c = c1 | c2;
        }
        let mut carry = pm_hi + c as u64;
        for i in 0..8 {
            let (v, ov) = p1[8 + i].overflowing_add(carry);
            r[24 + i] = v;
            carry = ov as u64;
        }
        r
    }

    /// `a^2` for 16-limb `a`: `a0^2 + 2*(a0*a1)*2^512 + a1^2*2^1024` using
    /// `2*sqr8 + mul8` (120 `mulx` total, branchless).
    #[inline]
    pub(super) unsafe fn sqr16(a: *const u64) -> [u64; 32] {
        let p0 = sqr8(a);
        let p1 = sqr8(a.add(8));
        let pm = mul8(a, a.add(8));
        let mut r = [0u64; 32];
        r[0..8].copy_from_slice(&p0[0..8]);
        let mut c = 0u128;
        for i in 0..8 {
            let s = p0[8 + i] as u128 + ((pm[i] as u128) << 1) + c;
            r[8 + i] = s as u64;
            c = s >> 64;
        }
        for i in 0..8 {
            let s = p1[i] as u128 + ((pm[8 + i] as u128) << 1) + c;
            r[16 + i] = s as u64;
            c = s >> 64;
        }
        for i in 0..8 {
            let s = p1[8 + i] as u128 + c;
            r[24 + i] = s as u64;
            c = s >> 64;
        }
        r
    }

    /// Unrolled even-limb `np[0..2K] -= d[0..2K] * q`, returning borrow-out.
    /// Uses `A - P = ~(~A + P) mod B` so `mulx` + `not` + `adcx` + `adox`
    /// run two independent carry chains with zero branches.
    macro_rules! def_submul_1_adx {
        ($name:ident, $(($off_even:literal, $off_odd:literal)),+ $(,)?) => {
            #[target_feature(enable = "bmi2,adx")]
            #[inline]
            unsafe fn $name(np: *mut u64, d: *const u64, q: u64) -> u64 {
                let borrow: u64;
                asm!(
                    "xor {carry:e}, {carry:e}",
                    $(
                        concat!(
                            "mulx {hi}, {lo}, [{d} + ", $off_even, "]\n",
                            "mov {t}, [{np} + ", $off_even, "]\n",
                            "not {t}\n",
                            "adcx {t}, {lo}\n",
                            "adox {t}, {carry}\n",
                            "not {t}\n",
                            "mov [{np} + ", $off_even, "], {t}\n",
                            "mulx {carry}, {lo}, [{d} + ", $off_odd, "]\n",
                            "mov {t}, [{np} + ", $off_odd, "]\n",
                            "not {t}\n",
                            "adcx {t}, {lo}\n",
                            "adox {t}, {hi}\n",
                            "not {t}\n",
                            "mov [{np} + ", $off_odd, "], {t}",
                        ),
                    )+
                    "mov {t:e}, 0",
                    "adcx {carry}, {t}",
                    "adox {carry}, {t}",
                    np = in(reg) np,
                    d = in(reg) d,
                    in("rdx") q,
                    carry = out(reg) borrow,
                    hi = out(reg) _,
                    lo = out(reg) _,
                    t = out(reg) _,
                    options(nostack),
                );
                borrow
            }
        };
    }

    def_submul_1_adx!(submul_1_adx_6, (0, 8), (16, 24), (32, 40));
    def_submul_1_adx!(submul_1_adx_10, (0, 8), (16, 24), (32, 40), (48, 56), (64, 72));
    def_submul_1_adx!(
        submul_1_adx_14,
        (0, 8),
        (16, 24),
        (32, 40),
        (48, 56),
        (64, 72),
        (80, 88),
        (96, 104),
    );

    /// 2×-unrolled general-length `np[0..len] -= d[0..len] * q`, returning borrow-out.
    /// Uses `lea rcx, [rcx - 1]` + `jrcxz` so neither CF nor OF is clobbered.
    #[target_feature(enable = "bmi2,adx")]
    #[inline]
    unsafe fn submul_1_adx_loop(np: *mut u64, d: *const u64, len: usize, q: u64) -> u64 {
        if len == 0 {
            return 0;
        }
        let pairs = len / 2;
        let odd = len & 1;
        let borrow: u64;
        if pairs == 0 {
            asm!(
                "xor {carry:e}, {carry:e}",
                "mulx {hi}, {lo}, [{d}]",
                "mov {t}, [{np}]",
                "not {t}",
                "adcx {t}, {lo}",
                "not {t}",
                "mov [{np}], {t}",
                "adcx {hi}, {carry}",
                np = in(reg) np,
                d = in(reg) d,
                in("rdx") q,
                carry = out(reg) _,
                hi = out(reg) borrow,
                lo = out(reg) _,
                t = out(reg) _,
                options(nostack),
            );
            return borrow;
        }
        if odd == 0 {
            asm!(
                "xor {carry:e}, {carry:e}",
                "2:",
                "mulx {hi}, {lo}, [{d}]",
                "mov {t}, [{np}]",
                "not {t}",
                "adcx {t}, {lo}",
                "adox {t}, {carry}",
                "not {t}",
                "mov [{np}], {t}",
                "mulx {carry}, {lo}, [{d} + 8]",
                "mov {t}, [{np} + 8]",
                "not {t}",
                "adcx {t}, {lo}",
                "adox {t}, {hi}",
                "not {t}",
                "mov [{np} + 8], {t}",
                "lea {d}, [{d} + 16]",
                "lea {np}, [{np} + 16]",
                "lea rcx, [rcx - 1]",
                "jrcxz 3f",
                "jmp 2b",
                "3:",
                "mov {t:e}, 0",
                "adcx {carry}, {t}",
                "adox {carry}, {t}",
                np = inout(reg) np => _,
                d = inout(reg) d => _,
                inout("rcx") pairs => _,
                in("rdx") q,
                carry = out(reg) borrow,
                hi = out(reg) _,
                lo = out(reg) _,
                t = out(reg) _,
                options(nostack),
            );
        } else {
            asm!(
                "xor {carry:e}, {carry:e}",
                "2:",
                "mulx {hi}, {lo}, [{d}]",
                "mov {t}, [{np}]",
                "not {t}",
                "adcx {t}, {lo}",
                "adox {t}, {carry}",
                "not {t}",
                "mov [{np}], {t}",
                "mulx {carry}, {lo}, [{d} + 8]",
                "mov {t}, [{np} + 8]",
                "not {t}",
                "adcx {t}, {lo}",
                "adox {t}, {hi}",
                "not {t}",
                "mov [{np} + 8], {t}",
                "lea {d}, [{d} + 16]",
                "lea {np}, [{np} + 16]",
                "lea rcx, [rcx - 1]",
                "jrcxz 3f",
                "jmp 2b",
                "3:",
                "mulx {hi}, {lo}, [{d}]",
                "mov {t}, [{np}]",
                "not {t}",
                "adcx {t}, {lo}",
                "adox {t}, {carry}",
                "not {t}",
                "mov [{np}], {t}",
                "mov {carry}, {hi}",
                "mov {t:e}, 0",
                "adcx {carry}, {t}",
                "adox {carry}, {t}",
                np = inout(reg) np => _,
                d = inout(reg) d => _,
                inout("rcx") pairs => _,
                in("rdx") q,
                carry = out(reg) borrow,
                hi = out(reg) _,
                lo = out(reg) _,
                t = out(reg) _,
                options(nostack),
            );
        }
        borrow
    }

    /// BMI2+ADX schoolbook `mpn_sbpi1_div_qr` for `N > 4` over a `2N`-limb
    /// numerator `np` and normalized `N`-limb divisor `d`, writing `N`-limb
    /// quotient `q` and `N`-limb remainder into `np[..N]`.
    #[target_feature(enable = "bmi2,adx")]
    pub(super) unsafe fn div_qr_bmi2<const N: usize>(
        np: &mut [u64],
        d: &[u64; N],
        q: &mut [u64; N],
    ) {
        let (d1, d0) = (d[N - 1], d[N - 2]);
        let dinv = crate::inverse_3by2(d1, d0);
        let mut n1 = np[2 * N - 1];
        for k in 0..N {
            let j = 2 * N - 3 - k;
            let lo = j + 2 - N;
            let qq = if n1 == d1 && np[j + 1] == d0 {
                submul_1_adx_loop(np[lo..].as_mut_ptr(), d.as_ptr(), N, u64::MAX);
                n1 = np[j + 1];
                u64::MAX
            } else {
                let (mut qq, r1, r0) = crate::div_3by2(n1, np[j + 1], np[j], d1, d0, dinv);
                let cy = if N == 8 {
                    submul_1_adx_6(np[lo..].as_mut_ptr(), d.as_ptr(), qq)
                } else if N == 12 {
                    submul_1_adx_10(np[lo..].as_mut_ptr(), d.as_ptr(), qq)
                } else if N == 16 {
                    submul_1_adx_14(np[lo..].as_mut_ptr(), d.as_ptr(), qq)
                } else {
                    submul_1_adx_loop(np[lo..].as_mut_ptr(), d.as_ptr(), N - 2, qq)
                };
                let cy1 = (r0 < cy) as u64;
                np[j] = r0.wrapping_sub(cy);
                let borrow = r1 < cy1;
                n1 = r1.wrapping_sub(cy1);
                if borrow {
                    let mut carry = false;
                    for i in 0..N - 1 {
                        let (v, c1) = np[lo + i].overflowing_add(d[i]);
                        let (v, c2) = v.overflowing_add(carry as u64);
                        np[lo + i] = v;
                        carry = c1 | c2;
                    }
                    n1 = n1.wrapping_add(d1).wrapping_add(carry as u64);
                    qq = qq.wrapping_sub(1);
                }
                qq
            };
            q[N - 1 - k] = qq;
        }
        np[N - 1] = n1;
    }

    /// `dst[0..] += p << shift` for a 4- or 8-limb product held in
    /// registers: flagless shifts (`lea` joins the pieces) feed one `adc`
    /// chain over `M + 2` limbs, then the rare carry onward. A zero shift
    /// (one term in 64) takes the portable chain.
    #[inline(always)]
    unsafe fn chain<const M: usize>(dst: *mut u64, p: [u64; M], shift: u32) {
        debug_assert!(M == 4 || M == 8);
        if shift == 0 {
            return super::add_chain(dst, &p, 0);
        }
        let (s, r) = (shift as u64, 64 - shift as u64);
        if M == 4 {
            asm!(
                "shrx {t}, {p0}, {r}",
                "shlx {p0}, {p0}, {s}",
                "add [{d}], {p0}",
                "shrx {u}, {p1}, {r}",
                "shlx {p1}, {p1}, {s}",
                "lea {p1}, [{p1} + {t}]",
                "adc [{d} + 8], {p1}",
                "shrx {t}, {p2}, {r}",
                "shlx {p2}, {p2}, {s}",
                "lea {p2}, [{p2} + {u}]",
                "adc [{d} + 16], {p2}",
                "shrx {u}, {p3}, {r}",
                "shlx {p3}, {p3}, {s}",
                "lea {p3}, [{p3} + {t}]",
                "adc [{d} + 24], {p3}",
                "adc [{d} + 32], {u}",
                "adc qword ptr [{d} + 40], 0",
                "jnc 3f",
                "2:",
                "lea {d}, [{d} + 8]",
                "adc qword ptr [{d} + 40], 0",
                "jc 2b",
                "3:",
                d = inout(reg) dst => _,
                p0 = inout(reg) p[0] => _, p1 = inout(reg) p[1] => _,
                p2 = inout(reg) p[2] => _, p3 = inout(reg) p[3] => _,
                s = in(reg) s,
                r = in(reg) r,
                t = out(reg) _,
                u = out(reg) _,
                options(nostack),
            );
        } else {
            asm!(
                "shrx {t}, {p0}, {r}",
                "shlx {p0}, {p0}, {s}",
                "add [{d}], {p0}",
                "shrx {u}, {p1}, {r}",
                "shlx {p1}, {p1}, {s}",
                "lea {p1}, [{p1} + {t}]",
                "adc [{d} + 8], {p1}",
                "shrx {t}, {p2}, {r}",
                "shlx {p2}, {p2}, {s}",
                "lea {p2}, [{p2} + {u}]",
                "adc [{d} + 16], {p2}",
                "shrx {u}, {p3}, {r}",
                "shlx {p3}, {p3}, {s}",
                "lea {p3}, [{p3} + {t}]",
                "adc [{d} + 24], {p3}",
                "shrx {t}, {p4}, {r}",
                "shlx {p4}, {p4}, {s}",
                "lea {p4}, [{p4} + {u}]",
                "adc [{d} + 32], {p4}",
                "shrx {u}, {p5}, {r}",
                "shlx {p5}, {p5}, {s}",
                "lea {p5}, [{p5} + {t}]",
                "adc [{d} + 40], {p5}",
                "shrx {t}, {p6}, {r}",
                "shlx {p6}, {p6}, {s}",
                "lea {p6}, [{p6} + {u}]",
                "adc [{d} + 48], {p6}",
                "shrx {u}, {p7}, {r}",
                "shlx {p7}, {p7}, {s}",
                "lea {p7}, [{p7} + {t}]",
                "adc [{d} + 56], {p7}",
                "adc [{d} + 64], {u}",
                "adc qword ptr [{d} + 72], 0",
                "jnc 3f",
                "2:",
                "lea {d}, [{d} + 8]",
                "adc qword ptr [{d} + 72], 0",
                "jc 2b",
                "3:",
                d = inout(reg) dst => _,
                p0 = inout(reg) p[0] => _, p1 = inout(reg) p[1] => _,
                p2 = inout(reg) p[2] => _, p3 = inout(reg) p[3] => _,
                p4 = inout(reg) p[4] => _, p5 = inout(reg) p[5] => _,
                p6 = inout(reg) p[6] => _, p7 = inout(reg) p[7] => _,
                s = in(reg) s,
                r = in(reg) r,
                t = out(reg) _,
                u = out(reg) _,
                options(nostack),
            );
        }
    }

    /// `dst[0..] += p << shift` for any length: per limb one flagless shift
    /// pair and one `adc` to memory (`lea` and `dec` keep the carry).
    #[inline(always)]
    pub(super) unsafe fn chain_limbs(dst: *mut u64, p: &[u64], shift: u32) {
        if shift == 0 {
            return super::add_chain(dst, p, 0);
        }
        let (s, r) = (shift as u64, 64 - shift as u64);
        asm!(
            "xor {below:e}, {below:e}",
            "2:",
            "mov {x}, [{p}]",
            "shrx {hi}, {x}, {r}",
            "shlx {x}, {x}, {s}",
            "lea {x}, [{x} + {below}]",
            "mov {below}, {hi}",
            "adc [{d}], {x}",
            "lea {p}, [{p} + 8]",
            "lea {d}, [{d} + 8]",
            "dec {n}",
            "jnz 2b",
            "adc [{d}], {below}",
            "3:",
            "lea {d}, [{d} + 8]",
            "adc qword ptr [{d}], 0",
            "jc 3b",
            d = inout(reg) dst => _,
            p = inout(reg) p.as_ptr() => _,
            n = inout(reg) p.len() => _,
            s = in(reg) s,
            r = in(reg) r,
            x = out(reg) _,
            hi = out(reg) _,
            below = out(reg) _,
            options(nostack),
        );
    }

    /// Single-pass fused `dst[0..] += (a[0..N] * b_top) << shift` (`shift != 0`)
    /// using BMI2+ADX: `adcx` (CF) carries the `a * b_top` product while `adox` (OF)
    /// carries the shifted accumulation into `dst`, with zero stack spill.
    /// Straight-line for `N == 4` and 4× unrolled for `N % 4 == 0`.
    #[inline(always)]
    pub(super) unsafe fn add_term_nx1_fused<const N: usize>(
        dst: *mut u64,
        a: *const u64,
        b_top: u64,
        shift: u32,
    ) {
        let (s, r) = (shift as u64, 64 - shift as u64);
        if N == 4 {
            asm!(
                "xor {prev_hi:e}, {prev_hi:e}", // clears CF and OF
                "xor {below:e}, {below:e}",
                // Limb 0
                "mulx {hi}, {lo}, [{a}]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d}]",
                "mov [{d}], {lo}",
                // Limb 1
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d} + 8]",
                "mov [{d} + 8], {lo}",
                // Limb 2
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d} + 16]",
                "mov [{d} + 16], {lo}",
                // Limb 3
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d} + 24]",
                "mov [{d} + 24], {lo}",
                // Final product limb = prev_hi + CF
                "mov {lo:e}, 0",
                "adcx {prev_hi}, {lo}",
                "shrx {hi}, {prev_hi}, {r}",
                "shlx {prev_hi}, {prev_hi}, {s}",
                "lea {prev_hi}, [{prev_hi} + {below}]",
                "adox {prev_hi}, [{d} + 32]",
                "mov [{d} + 32], {prev_hi}",
                "adox {hi}, [{d} + 40]",
                "mov [{d} + 40], {hi}",
                "jno 4f",
                "lea {d}, [{d} + 40]",
                "3:",
                "lea {d}, [{d} + 8]",
                "add qword ptr [{d}], 1",
                "jc 3b",
                "4:",
                d = inout(reg) dst => _,
                a = in(reg) a,
                in("rdx") b_top,
                s = in(reg) s,
                r = in(reg) r,
                lo = out(reg) _,
                hi = out(reg) _,
                prev_hi = out(reg) _,
                below = out(reg) _,
                options(nostack),
            );
        } else if N % 4 == 0 {
            asm!(
                "xor {prev_hi:e}, {prev_hi:e}", // clears CF and OF
                "xor {below:e}, {below:e}",
                "2:",
                // Limb 0
                "mulx {hi}, {lo}, [{a}]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d}]",
                "mov [{d}], {lo}",
                // Limb 1
                "mulx {hi}, {lo}, [{a} + 8]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d} + 8]",
                "mov [{d} + 8], {lo}",
                // Limb 2
                "mulx {hi}, {lo}, [{a} + 16]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d} + 16]",
                "mov [{d} + 16], {lo}",
                // Limb 3
                "mulx {hi}, {lo}, [{a} + 24]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d} + 24]",
                "mov [{d} + 24], {lo}",
                "lea {a}, [{a} + 32]",
                "lea {d}, [{d} + 32]",
                "lea rcx, [rcx - 1]",
                "jrcxz 5f",
                "jmp 2b",
                "5:",
                // Final product limb = prev_hi + CF
                "mov {lo:e}, 0",
                "adcx {prev_hi}, {lo}",
                "shrx {hi}, {prev_hi}, {r}",
                "shlx {prev_hi}, {prev_hi}, {s}",
                "lea {prev_hi}, [{prev_hi} + {below}]",
                "adox {prev_hi}, [{d}]",
                "mov [{d}], {prev_hi}",
                "adox {hi}, [{d} + 8]",
                "mov [{d} + 8], {hi}",
                "jno 4f",
                "3:",
                "lea {d}, [{d} + 8]",
                "add qword ptr [{d} + 8], 1",
                "jc 3b",
                "4:",
                d = inout(reg) dst => _,
                a = inout(reg) a => _,
                inout("rcx") N / 4 => _,
                in("rdx") b_top,
                s = in(reg) s,
                r = in(reg) r,
                lo = out(reg) _,
                hi = out(reg) _,
                prev_hi = out(reg) _,
                below = out(reg) _,
                options(nostack),
            );
        } else {
            asm!(
                "xor {prev_hi:e}, {prev_hi:e}", // clears CF and OF
                "xor {below:e}, {below:e}",
                "2:",
                "mulx {hi}, {lo}, [{a}]",
                "adcx {lo}, {prev_hi}",
                "mov {prev_hi}, {hi}",
                "shrx {hi}, {lo}, {r}",
                "shlx {lo}, {lo}, {s}",
                "lea {lo}, [{lo} + {below}]",
                "mov {below}, {hi}",
                "adox {lo}, [{d}]",
                "mov [{d}], {lo}",
                "lea {a}, [{a} + 8]",
                "lea {d}, [{d} + 8]",
                "lea rcx, [rcx - 1]",
                "jrcxz 5f",
                "jmp 2b",
                "5:",
                "mov {lo:e}, 0",
                "adcx {prev_hi}, {lo}",
                "shrx {hi}, {prev_hi}, {r}",
                "shlx {prev_hi}, {prev_hi}, {s}",
                "lea {prev_hi}, [{prev_hi} + {below}]",
                "adox {prev_hi}, [{d}]",
                "mov [{d}], {prev_hi}",
                "adox {hi}, [{d} + 8]",
                "mov [{d} + 8], {hi}",
                "jno 4f",
                "3:",
                "lea {d}, [{d} + 8]",
                "add qword ptr [{d} + 8], 1",
                "jc 3b",
                "4:",
                d = inout(reg) dst => _,
                a = inout(reg) a => _,
                inout("rcx") N => _,
                in("rdx") b_top,
                s = in(reg) s,
                r = in(reg) r,
                lo = out(reg) _,
                hi = out(reg) _,
                prev_hi = out(reg) _,
                below = out(reg) _,
                options(nostack),
            );
        }
    }

    #[inline(always)]
    pub(super) fn has_ifma() -> bool {
        use std::sync::atomic::{AtomicU8, Ordering};
        static IFMA: AtomicU8 = AtomicU8::new(0);
        match IFMA.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => {
                let ok = std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512ifma");
                IFMA.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
                ok
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn flush_terms<const N: usize>(
        a: &[*const u64; 8],
        b: &[*const u64; 8],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
        len: usize,
        fast: bool,
    ) {
        for i in 0..len {
            let ap = &*(a[i] as *const [u64; N]);
            let bp = &*(b[i] as *const [u64; N]);
            if fast {
                add_term::<N>(dst[i], ap, bp, shift[i] as u32);
            } else {
                let mut prod = [0u64; 2 * super::MAX_N];
                let prod = &mut prod[..2 * N];
                super::mul_limbs::<N>(ap, bp, prod);
                super::add_chain(dst[i], prod, shift[i] as u32);
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn add_terms_ifma<const N: usize>(
        a: &[*const u64; 8],
        b: &[*const u64; 8],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
    ) {
        match N {
            4 => add_terms_ifma_4(a, b, dst, shift),
            8 => add_terms_ifma_8(a, b, dst, shift),
            12 => add_terms_ifma_12(a, b, dst, shift),
            16 => add_terms_ifma_16(a, b, dst, shift),
            _ => unreachable!(),
        }
    }

    /// `dst[0..] += p[0..8*CHUNKS]` + `top` at `dst[8*CHUNKS]`, with carry
    /// propagation onward. Uses a single hardware `adc` chain unrolled by 8
    /// limbs (no shifts, no `setc`, no zero-shift branch).
    #[inline(always)]
    unsafe fn add_preshifted_8x<const CHUNKS: usize>(dst: *mut u64, p: *const u64, top: u64) {
        asm!(
            "clc",
            "2:",
            "mov {t0}, [{p}]",
            "mov {t1}, [{p} + 8]",
            "mov {t2}, [{p} + 16]",
            "mov {t3}, [{p} + 24]",
            "adc [{d}], {t0}",
            "adc [{d} + 8], {t1}",
            "adc [{d} + 16], {t2}",
            "adc [{d} + 24], {t3}",
            "mov {t0}, [{p} + 32]",
            "mov {t1}, [{p} + 40]",
            "mov {t2}, [{p} + 48]",
            "mov {t3}, [{p} + 56]",
            "adc [{d} + 32], {t0}",
            "adc [{d} + 40], {t1}",
            "adc [{d} + 48], {t2}",
            "adc [{d} + 56], {t3}",
            "lea {p}, [{p} + 64]",
            "lea {d}, [{d} + 64]",
            "dec {n}",
            "jnz 2b",
            "adc [{d}], {top}",
            "jnc 4f",
            "3:",
            "lea {d}, [{d} + 8]",
            "adc qword ptr [{d}], 0",
            "jc 3b",
            "4:",
            d = inout(reg) dst => _,
            p = inout(reg) p => _,
            n = inout(reg) CHUNKS => _,
            top = in(reg) top,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            options(nostack),
        );
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn transpose_8x8(r: [std::arch::x86_64::__m512i; 8]) -> [std::arch::x86_64::__m512i; 8] {
        use std::arch::x86_64::*;
        let t0 = _mm512_unpacklo_epi64(r[0], r[1]);
        let t1 = _mm512_unpackhi_epi64(r[0], r[1]);
        let t2 = _mm512_unpacklo_epi64(r[2], r[3]);
        let t3 = _mm512_unpackhi_epi64(r[2], r[3]);
        let t4 = _mm512_unpacklo_epi64(r[4], r[5]);
        let t5 = _mm512_unpackhi_epi64(r[4], r[5]);
        let t6 = _mm512_unpacklo_epi64(r[6], r[7]);
        let t7 = _mm512_unpackhi_epi64(r[6], r[7]);

        let s0 = _mm512_shuffle_i64x2::<0x88>(t0, t2);
        let s1 = _mm512_shuffle_i64x2::<0xDD>(t0, t2);
        let s2 = _mm512_shuffle_i64x2::<0x88>(t1, t3);
        let s3 = _mm512_shuffle_i64x2::<0xDD>(t1, t3);
        let s4 = _mm512_shuffle_i64x2::<0x88>(t4, t6);
        let s5 = _mm512_shuffle_i64x2::<0xDD>(t4, t6);
        let s6 = _mm512_shuffle_i64x2::<0x88>(t5, t7);
        let s7 = _mm512_shuffle_i64x2::<0xDD>(t5, t7);

        [
            _mm512_shuffle_i64x2::<0x88>(s0, s4),
            _mm512_shuffle_i64x2::<0x88>(s2, s6),
            _mm512_shuffle_i64x2::<0x88>(s1, s5),
            _mm512_shuffle_i64x2::<0x88>(s3, s7),
            _mm512_shuffle_i64x2::<0xDD>(s0, s4),
            _mm512_shuffle_i64x2::<0xDD>(s2, s6),
            _mm512_shuffle_i64x2::<0xDD>(s1, s5),
            _mm512_shuffle_i64x2::<0xDD>(s3, s7),
        ]
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load_transpose_8x4(
        p: &[*const u64; 8],
        offset: usize,
    ) -> [std::arch::x86_64::__m512i; 4] {
        use std::arch::x86_64::*;
        let pair = |i: usize, j: usize| {
            let lo = _mm256_loadu_si256(p[i].add(offset).cast());
            let hi = _mm256_loadu_si256(p[j].add(offset).cast());
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        };
        let r0 = pair(0, 2);
        let r1 = pair(1, 3);
        let r2 = pair(4, 6);
        let r3 = pair(5, 7);

        let t0 = _mm512_unpacklo_epi64(r0, r1);
        let t1 = _mm512_unpackhi_epi64(r0, r1);
        let t2 = _mm512_unpacklo_epi64(r2, r3);
        let t3 = _mm512_unpackhi_epi64(r2, r3);

        [
            _mm512_shuffle_i64x2::<0x88>(t0, t2),
            _mm512_shuffle_i64x2::<0x88>(t1, t3),
            _mm512_shuffle_i64x2::<0xDD>(t0, t2),
            _mm512_shuffle_i64x2::<0xDD>(t1, t3),
        ]
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn load_transpose_8x8(
        p: &[*const u64; 8],
        offset: usize,
    ) -> [std::arch::x86_64::__m512i; 8] {
        use std::arch::x86_64::*;
        let r = [
            _mm512_loadu_si512(p[0].add(offset).cast()),
            _mm512_loadu_si512(p[1].add(offset).cast()),
            _mm512_loadu_si512(p[2].add(offset).cast()),
            _mm512_loadu_si512(p[3].add(offset).cast()),
            _mm512_loadu_si512(p[4].add(offset).cast()),
            _mm512_loadu_si512(p[5].add(offset).cast()),
            _mm512_loadu_si512(p[6].add(offset).cast()),
            _mm512_loadu_si512(p[7].add(offset).cast()),
        ];
        transpose_8x8(r)
    }

    /// Immediate right shift for compile-time constant shift counts in `{4, 8, ..., 60}`
    /// (every shift occurring in 64 <-> 52 bit packing is a multiple of 4).
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn srli4(v: std::arch::x86_64::__m512i, s: u32) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::_mm512_srli_epi64;
        match s {
            4 => _mm512_srli_epi64::<4>(v),
            8 => _mm512_srli_epi64::<8>(v),
            12 => _mm512_srli_epi64::<12>(v),
            16 => _mm512_srli_epi64::<16>(v),
            20 => _mm512_srli_epi64::<20>(v),
            24 => _mm512_srli_epi64::<24>(v),
            28 => _mm512_srli_epi64::<28>(v),
            32 => _mm512_srli_epi64::<32>(v),
            36 => _mm512_srli_epi64::<36>(v),
            40 => _mm512_srli_epi64::<40>(v),
            44 => _mm512_srli_epi64::<44>(v),
            48 => _mm512_srli_epi64::<48>(v),
            52 => _mm512_srli_epi64::<52>(v),
            56 => _mm512_srli_epi64::<56>(v),
            60 => _mm512_srli_epi64::<60>(v),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn slli4(v: std::arch::x86_64::__m512i, s: u32) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::_mm512_slli_epi64;
        match s {
            4 => _mm512_slli_epi64::<4>(v),
            8 => _mm512_slli_epi64::<8>(v),
            12 => _mm512_slli_epi64::<12>(v),
            16 => _mm512_slli_epi64::<16>(v),
            20 => _mm512_slli_epi64::<20>(v),
            24 => _mm512_slli_epi64::<24>(v),
            28 => _mm512_slli_epi64::<28>(v),
            32 => _mm512_slli_epi64::<32>(v),
            36 => _mm512_slli_epi64::<36>(v),
            40 => _mm512_slli_epi64::<40>(v),
            44 => _mm512_slli_epi64::<44>(v),
            48 => _mm512_slli_epi64::<48>(v),
            52 => _mm512_slli_epi64::<52>(v),
            56 => _mm512_slli_epi64::<56>(v),
            60 => _mm512_slli_epi64::<60>(v),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn unpack_64_to_52<const N: usize, const L: usize>(
        w: &[std::arch::x86_64::__m512i; N],
    ) -> [std::arch::x86_64::__m512i; L] {
        use std::arch::x86_64::*;
        let m52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let mut u = [_mm512_setzero_si512(); L];
        for k in 0..L {
            let bit = k * 52;
            let wi = bit / 64;
            let bo = (bit % 64) as u32;
            if bo == 0 {
                u[k] = _mm512_and_si512(w[wi], m52);
            } else if bo <= 12 {
                u[k] = _mm512_and_si512(srli4(w[wi], bo), m52);
            } else {
                let lo = srli4(w[wi], bo);
                if wi + 1 < N {
                    let hi = slli4(w[wi + 1], 64 - bo);
                    u[k] = _mm512_and_si512(_mm512_or_si512(lo, hi), m52);
                } else {
                    u[k] = lo;
                }
            }
        }
        u
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn pack_52_to_64<const R: usize, const M: usize>(
        r: &[std::arch::x86_64::__m512i; R],
    ) -> [std::arch::x86_64::__m512i; M] {
        use std::arch::x86_64::*;
        let mut out = [_mm512_setzero_si512(); M];
        for j in 0..M {
            let bit = j * 64;
            let ki = bit / 52;
            let ko = (bit % 52) as u32;
            let mut v = if ko == 0 { r[ki] } else { srli4(r[ki], ko) };
            let take = 52 - ko;
            if ki + 1 < R {
                v = _mm512_or_si512(v, slli4(r[ki + 1], take));
            }
            if take < 12 && ki + 2 < R {
                v = _mm512_or_si512(v, slli4(r[ki + 2], take + 52));
            }
            out[j] = v;
        }
        out
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn mul_52_schoolbook<const L: usize, const R: usize>(
        a: &[std::arch::x86_64::__m512i; L],
        b: &[std::arch::x86_64::__m512i; L],
    ) -> [std::arch::x86_64::__m512i; R] {
        use std::arch::x86_64::*;
        let mut acc = [_mm512_setzero_si512(); R];
        for i in 0..L {
            let ai = a[i];
            for j in 0..L {
                let k = i + j;
                acc[k] = _mm512_madd52lo_epu64(acc[k], ai, b[j]);
                if k + 1 < R {
                    acc[k + 1] = _mm512_madd52hi_epu64(acc[k + 1], ai, b[j]);
                }
            }
        }
        let m52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        for k in 0..(R - 1) {
            let carry = _mm512_srli_epi64::<52>(acc[k]);
            acc[k] = _mm512_and_si512(acc[k], m52);
            acc[k + 1] = _mm512_add_epi64(acc[k + 1], carry);
        }
        acc
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn shift_and_accumulate_8x<const M: usize, const CHUNKS: usize>(
        p: [std::arch::x86_64::__m512i; M],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
    ) {
        use std::arch::x86_64::*;
        let vs = _mm512_loadu_si512(shift.as_ptr().cast());
        let vr = _mm512_sub_epi64(_mm512_set1_epi64(64), vs);
        let mut s = [_mm512_setzero_si512(); M];
        let mut prev = _mm512_setzero_si512();
        for j in 0..M {
            let lo = _mm512_sllv_epi64(p[j], vs);
            let hi = _mm512_srlv_epi64(p[j], vr);
            s[j] = _mm512_or_si512(lo, prev);
            prev = hi;
        }
        let mut out = std::mem::MaybeUninit::<[[u64; M]; 8]>::uninit();
        let mut top = std::mem::MaybeUninit::<[u64; 8]>::uninit();
        let out_ptr = out.as_mut_ptr().cast::<[u64; M]>();
        let top_ptr = top.as_mut_ptr().cast::<u64>();
        _mm512_storeu_si512(top_ptr.cast(), prev);
        let mut blk = 0;
        while blk < M {
            let t = transpose_8x8([
                s[blk],
                s[blk + 1],
                s[blk + 2],
                s[blk + 3],
                s[blk + 4],
                s[blk + 5],
                s[blk + 6],
                s[blk + 7],
            ]);
            for lane in 0..8 {
                _mm512_storeu_si512((*out_ptr.add(lane)).as_mut_ptr().add(blk).cast(), t[lane]);
            }
            blk += 8;
        }
        for i in 0..8 {
            add_preshifted_8x::<CHUNKS>(dst[i], (*out_ptr.add(i)).as_ptr(), *top_ptr.add(i));
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    unsafe fn load_transpose_ifma<const N: usize>(
        ptrs: &[*const u64; 8],
    ) -> [std::arch::x86_64::__m512i; N] {
        use std::arch::x86_64::_mm512_setzero_si512;
        let mut out = [_mm512_setzero_si512(); N];
        let mut off = 0;
        while off + 8 <= N {
            out[off..off + 8].copy_from_slice(&load_transpose_8x8(ptrs, off));
            off += 8;
        }
        if off + 4 <= N {
            out[off..off + 4].copy_from_slice(&load_transpose_8x4(ptrs, off));
        }
        out
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add_terms_ifma_impl<
        const N: usize,
        const L52: usize,
        const L52_2: usize,
        const P64: usize,
        const CHUNKS: usize,
    >(
        a: &[*const u64; 8],
        b: &[*const u64; 8],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
    ) {
        let wa = load_transpose_ifma::<N>(a);
        let wb = load_transpose_ifma::<N>(b);
        let ua = unpack_64_to_52::<N, L52>(&wa);
        let ub = unpack_64_to_52::<N, L52>(&wb);
        let acc = mul_52_schoolbook::<L52, L52_2>(&ua, &ub);
        let p = pack_52_to_64::<L52_2, P64>(&acc);
        shift_and_accumulate_8x::<P64, CHUNKS>(p, dst, shift);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add_terms_ifma_4(
        a: &[*const u64; 8],
        b: &[*const u64; 8],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
    ) {
        add_terms_ifma_impl::<4, 5, 10, 8, 1>(a, b, dst, shift);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add_terms_ifma_8(
        a: &[*const u64; 8],
        b: &[*const u64; 8],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
    ) {
        add_terms_ifma_impl::<8, 10, 20, 16, 2>(a, b, dst, shift);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add_terms_ifma_12(
        a: &[*const u64; 8],
        b: &[*const u64; 8],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
    ) {
        add_terms_ifma_impl::<12, 15, 30, 24, 3>(a, b, dst, shift);
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    unsafe fn add_terms_ifma_16(
        a: &[*const u64; 8],
        b: &[*const u64; 8],
        dst: &[*mut u64; 8],
        shift: &[u64; 8],
    ) {
        add_terms_ifma_impl::<16, 20, 40, 32, 4>(a, b, dst, shift);
    }
}

/// Accumulator limbs for exponent sums in `[emin, emax]`, if supported.
/// Bit 0 of the accumulator weighs 2^(emin - 2P). A term with exponent sum
/// e lands at bit offset e - emin; its 2N-limb product plus one shift limb
/// ends at or below limb (emax - emin)/64 + 2N + 1. One further limb absorbs
/// the carry growth of up to 2^64 terms.
/// [`dot_slices`] over `chunks` contiguous pieces whose exact partial sums
/// `par_for(chunks, f)` may compute concurrently (calling `f(k)` once for
/// every `k < chunks`). The partial sums share one alignment and add exactly,
/// so the value is the same as `dot_slices`.
pub(crate) fn dot_slices_chunked<'a, const N: usize>(
    a: &'a [MpFloat<N>],
    b: &'a [MpFloat<N>],
    chunks: usize,
    par_for: &dyn Fn(usize, &(dyn Fn(usize) + Sync)),
    chain: impl Fn(&mut dyn Iterator<Item = Pair<'a, N>>) -> MpFloat<N>,
) -> MpFloat<N> {
    assert_eq!(a.len(), b.len());
    let chunks = chunks.min(a.len()).max(1);
    if chunks < 2 || N > MAX_N {
        return dot_slices(a, b, chain);
    }
    let size = a.len().div_ceil(chunks);
    let chunks = a.len().div_ceil(size);
    let regular = |k: i32| k.abs() == mpfr::REGULAR_KIND;
    let zero = |k: i32| k.abs() == mpfr::ZERO_KIND;
    let scans = std::sync::Mutex::new(vec![None; chunks]);
    par_for(chunks, &|k| {
        let (mut emin, mut emax, mut finite) = (i64::MAX, i64::MIN, true);
        let r = k * size..((k + 1) * size).min(a.len());
        for (x, y) in a[r.clone()].iter().zip(&b[r]) {
            if regular(x.kind) && regular(y.kind) {
                match (x.exponent as i64).checked_add(y.exponent as i64) {
                    Some(e) => {
                        emin = emin.min(e);
                        emax = emax.max(e);
                    }
                    None => finite = false,
                }
            } else if !(zero(x.kind) && (zero(y.kind) || regular(y.kind))
                || zero(y.kind) && regular(x.kind))
            {
                finite = false;
            }
        }
        scans.lock().unwrap()[k] = Some((emin, emax, finite));
    });
    let (emin, emax, finite) = scans.into_inner().unwrap().into_iter().fold(
        (i64::MAX, i64::MIN, true),
        |(a, b, c), scan| {
            let (x, y, z) = scan.expect("chunk scheduler skipped exponent scan");
            (a.min(x), b.max(y), c && z)
        },
    );
    let len = match (finite, emin == i64::MAX) {
        (_, true) if finite => return MpFloat::<N>::default(),
        (true, false) => acc_len::<N>(emin, emax),
        _ => None,
    };
    let Some(len) = len else {
        return dot_slices(a, b, chain);
    };
    // Worker accumulator pool: allocate one (pos, neg) per concurrent worker
    // rather than per chunk.
    let pool = std::sync::Mutex::new(Vec::<(Vec<u128>, Vec<u128>)>::new());
    let done = std::sync::atomic::AtomicUsize::new(0);
    par_for(chunks, &|k| {
        let (mut pos, mut neg) = pool
            .lock()
            .unwrap()
            .pop()
            .unwrap_or_else(|| (vec![0u128; len], vec![0u128; len]));
        let r = k * size..((k + 1) * size).min(a.len());
        let terms = a[r.clone()].iter().zip(&b[r]);
        let ok = add_terms(&mut pos, &mut neg, emin, emax, len, N <= INLINE_N, terms);
        debug_assert!(ok);
        pool.lock().unwrap().push((pos, neg));
        done.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    assert_eq!(
        done.into_inner(),
        chunks,
        "chunk scheduler skipped accumulation"
    );
    let mut parts = pool.into_inner().unwrap().into_iter();
    let (mut pos, mut neg) = parts.next().unwrap();
    for (p, n) in parts {
        add_slots(&mut pos, &p);
        add_slots(&mut neg, &n);
    }
    round_slots(&mut pos, &mut neg, emin).unwrap_or_else(|| dot_slices(a, b, chain))
}

fn acc_len<const N: usize>(emin: i64, emax: i64) -> Option<usize> {
    let span = emax.checked_sub(emin)?;
    let len = usize::try_from(span).ok()? / 64 + 2 * N + 3;
    (len <= MAX_ACC_LIMBS).then_some(len)
}

#[inline(never)]
fn accumulate_dyn<const N: usize>(
    pos: &mut Vec<u128>,
    neg: &mut Vec<u128>,
    emin: i64,
    emax: i64,
    inline: bool,
    visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> Option<MpFloat<N>> {
    let len = acc_len::<N>(emin, emax)?;
    for acc in [&mut *pos, &mut *neg] {
        acc.clear();
        acc.resize(len, 0);
    }
    if !add_terms_dyn::<N>(pos, neg, emin, emax, len, inline, visit) {
        return None;
    }
    round_slots(pos, neg, emin)
}

#[inline(never)]
fn add_terms_dyn<const N: usize>(
    pos: &mut [u128],
    neg: &mut [u128],
    emin: i64,
    emax: i64,
    len: usize,
    inline: bool,
    visit: &mut dyn FnMut(&mut dyn FnMut(&MpFloat<N>, &MpFloat<N>) -> bool),
) -> bool {
    if pos.len() < len || neg.len() < len {
        return false;
    }
    let accs = [pos.as_mut_ptr(), neg.as_mut_ptr()];
    let mut scratch = [0u64; 2 * MAX_N];
    let mut ok = true;
    visit(&mut |a, b| {
        let ak = a.kind.abs();
        let bk = b.kind.abs();
        if ak == mpfr::REGULAR_KIND && bk == mpfr::REGULAR_KIND {
            let Some(e) = (a.exponent as i64).checked_add(b.exponent as i64) else {
                ok = false;
                return false;
            };
            if e < emin || e > emax {
                ok = false;
                return false;
            }
            let Some(diff) = e.checked_sub(emin) else {
                ok = false;
                return false;
            };
            if diff < 0 {
                ok = false;
                return false;
            }
            let limb = (diff as usize) / 64;
            if limb.checked_add(2 * N).is_none_or(|end| end >= len) {
                ok = false;
                return false;
            }
            unsafe { add_term::<N>(accs, emin, len, inline, (a, b), &mut scratch) };
        } else if !((ak == mpfr::ZERO_KIND
            && (bk == mpfr::ZERO_KIND || bk == mpfr::REGULAR_KIND))
            || (bk == mpfr::ZERO_KIND && ak == mpfr::REGULAR_KIND))
        {
            ok = false;
            return false;
        }
        true
    });
    ok
}

fn accumulate<'a, const N: usize>(
    pos: &mut Vec<u128>,
    neg: &mut Vec<u128>,
    emin: i64,
    emax: i64,
    inline: bool,
    terms: impl Iterator<Item = Pair<'a, N>> + Clone,
) -> Option<MpFloat<N>> {
    let len = acc_len::<N>(emin, emax)?;
    for acc in [&mut *pos, &mut *neg] {
        acc.clear();
        acc.resize(len, 0);
    }
    if !add_terms(pos, neg, emin, emax, len, inline, terms) {
        return None;
    }
    round_slots(pos, neg, emin)
}

/// Add every term's exact product into the `len`-slot accumulators.
///
/// Enforces runtime bounds (`emin <= e <= emax` and `limb + 2*N < len`) and
/// finiteness before unsafe pointer arithmetic so even a stateful `Clone`
/// iterator whose second pass disagrees with the first pass can neither write
/// out of bounds nor exhaust carry headroom in release builds.
fn add_terms<'a, const N: usize>(
    pos: &mut [u128],
    neg: &mut [u128],
    emin: i64,
    emax: i64,
    len: usize,
    inline: bool,
    terms: impl Iterator<Item = Pair<'a, N>> + Clone,
) -> bool {
    if pos.len() < len || neg.len() < len {
        return false;
    }
    let accs = [pos.as_mut_ptr(), neg.as_mut_ptr()];
    // One product buffer per dot; every term overwrites its limbs.
    let mut scratch = [0u64; 2 * MAX_N];
    for (a, b) in terms {
        let ak = a.kind.abs();
        let bk = b.kind.abs();
        if ak == mpfr::REGULAR_KIND && bk == mpfr::REGULAR_KIND {
            let Some(e) = (a.exponent as i64).checked_add(b.exponent as i64) else {
                return false;
            };
            if e < emin || e > emax {
                return false;
            }
            let Some(diff) = e.checked_sub(emin) else {
                return false;
            };
            if diff < 0 {
                return false;
            }
            let limb = (diff as usize) / 64;
            if limb.checked_add(2 * N).is_none_or(|end| end >= len) {
                return false;
            }
            // SAFETY: both accumulators hold `len` distinct slots and
            // `emin <= e <= emax` with `limb + 2 * N < len` was just verified.
            unsafe { add_term::<N>(accs, emin, len, inline, (a, b), &mut scratch) };
        } else if !((ak == mpfr::ZERO_KIND
            && (bk == mpfr::ZERO_KIND || bk == mpfr::REGULAR_KIND))
            || (bk == mpfr::ZERO_KIND && ak == mpfr::REGULAR_KIND))
        {
            return false;
        }
    }
    true
}

/// Add one regular term's exact product into `accs[0]` (positive) or
/// `accs[1]` (negative), by the product's sign.
///
/// # Safety
/// Both pointers address distinct accumulators of `len` slots whose bit 0
/// weighs 2^(emin - 2P), with `len` from [`acc_len`] over a range holding
/// this term's exponent sum.
#[inline(always)]
unsafe fn add_term<const N: usize>(
    accs: [*mut u128; 2],
    emin: i64,
    len: usize,
    inline: bool,
    (a, b): Pair<'_, N>,
    scratch: &mut [u64; 2 * MAX_N],
) {
    let offset = (a.exponent as i64 + b.exponent as i64 - emin) as usize;
    // The accumulator is picked by the product's sign bit, not a branch:
    // signs of consecutive terms are data-dependent and mispredict.
    let negative = ((a.kind < 0) != (b.kind < 0)) as usize;
    let (limb, shift) = (offset / 64, (offset % 64) as u32);
    debug_assert!(limb + 2 * N < len);
    // SAFETY: `limb < len`; the bound on `len` covers the shifted product.
    let dst = accs[negative].add(limb);
    if N >= 4 && is_single_limb(&b.limbs) {
        let mut prod = [0u64; MAX_N + 1];
        let top = b.limbs[N - 1] as u128;
        let mut carry = 0u128;
        for i in 0..N {
            let p = a.limbs[i] as u128 * top + carry;
            prod[i] = p as u64;
            carry = p >> 64;
        }
        prod[N] = carry as u64;
        add_shifted(dst.add(N - 1), &prod[..=N], shift);
        return;
    }
    if N >= 4 && is_single_limb(&a.limbs) {
        let mut prod = [0u64; MAX_N + 1];
        let top = a.limbs[N - 1] as u128;
        let mut carry = 0u128;
        for i in 0..N {
            let p = b.limbs[i] as u128 * top + carry;
            prod[i] = p as u64;
            carry = p >> 64;
        }
        prod[N] = carry as u64;
        add_shifted(dst.add(N - 1), &prod[..=N], shift);
        return;
    }
    if inline && N <= INLINE_N {
        // A local product buffer stays in registers.
        let mut prod = [0u64; 2 * INLINE_N];
        if std::ptr::eq(a, b) {
            sqr_limbs::<N>(&a.limbs, &mut prod[..2 * N]);
        } else {
            mul_limbs::<N>(&a.limbs, &b.limbs, &mut prod[..2 * N]);
        }
        add_shifted(dst, &prod[..2 * N], shift);
        return;
    }
    if std::ptr::eq(a, b) {
        sqr_limbs::<N>(&a.limbs, &mut scratch[..2 * N]);
    } else {
        mul_limbs::<N>(&a.limbs, &b.limbs, &mut scratch[..2 * N]);
    }
    add_shifted(dst, &scratch[..2 * N], shift);
}

/// `dst[0..=n] += limbs << shift` for `n` limbs and `shift < 64`, one 64-bit
/// piece per 128-bit slot: no carry chain, so consecutive terms overlap.
/// A slot absorbs 2^64 pieces before it could overflow.
///
/// # Safety
/// `dst` addresses `limbs.len() + 1` slots.
#[inline(always)]
unsafe fn add_shifted(dst: *mut u128, limbs: &[u64], shift: u32) {
    // `(x >> 1) >> (63 - shift)` is `x >> (64 - shift)`, and 0 at shift 0.
    let mut below = 0u64;
    for (t, &l) in limbs.iter().enumerate() {
        *dst.add(t) += ((l << shift) | ((below >> 1) >> (63 - shift))) as u128;
        below = l;
    }
    *dst.add(limbs.len()) += ((below >> 1) >> (63 - shift)) as u128;
}

/// `acc += other`, slot by slot. Each slot stays below 2^128: it sums at most
/// one 64-bit piece per term.
fn add_slots(acc: &mut [u128], other: &[u128]) {
    for (x, &y) in acc.iter_mut().zip(other) {
        *x += y;
    }
}

/// Resolve the carries of `slots` into its exact little-endian 64-bit limbs,
/// written in place over the first `slots.len()` limbs of the same memory.
fn fold_slots(slots: &mut [u128]) -> &mut [u64] {
    let len = slots.len();
    let src = slots.as_mut_ptr();
    let limbs = src.cast::<u64>();
    let mut carry = 0u128;
    for t in 0..len {
        // SAFETY: slot t is read before limb t is written; limb t occupies
        // bytes [8t, 8t + 8) of slot t/2 <= t, which was read already.
        unsafe {
            let x = src.add(t).read() + carry;
            limbs.add(t).write(x as u64);
            carry = x >> 64;
        }
    }
    // The bound on the accumulator length keeps the total inside it.
    debug_assert_eq!(carry, 0);
    // SAFETY: the `len` limbs lie inside the slots' storage and were written.
    unsafe { std::slice::from_raw_parts_mut(limbs, len) }
}

/// [`round_acc`] of `pos - neg` held in slots of equal length.
fn round_slots<const N: usize>(
    pos: &mut [u128],
    neg: &mut [u128],
    emin: i64,
) -> Option<MpFloat<N>> {
    let len = pos.len();
    debug_assert_eq!(neg.len(), len);
    round_acc(fold_slots(pos), fold_slots(neg), len, emin)
}

/// Exact sums of `outputs` dot products whose terms `terms(c)` yields as
/// `(output, a, b)` for chunks `c < chunks`; `par_for(chunks, f)` may run
/// the chunks concurrently (calling `f(c)` once for every `c`). An output's
/// partial sums share one alignment and add exactly, so each value is `dot`
/// over that output's terms in any order. Non-finite outputs remain `None`;
/// finite outputs outside the limb window use the MPFR sum path.
///
/// `bounds[k]`, when given, is a range holding the exponent sum of every
/// finite nonzero term of output k (empty when it has none). The terms are
/// then read once, without an exponent scan; a term outside its range, or a
/// non-finite one, makes the call scan after all. The alignment never
/// changes a value, so the result is the same either way.
pub(crate) fn dot_outputs_chunked<'a, const N: usize, I>(
    outputs: usize,
    chunks: usize,
    bounds: Option<&[(i64, i64)]>,
    terms: &(dyn Fn(usize) -> I + Sync),
    par_for: &dyn Fn(usize, &(dyn Fn(usize) + Sync)),
) -> Vec<Option<MpFloat<N>>>
where
    I: Iterator<Item = (usize, &'a MpFloat<N>, &'a MpFloat<N>)>,
{
    let chunks = chunks.max(1);
    if N > MAX_N {
        return mpfr_outputs(vec![None; outputs], chunks, terms);
    }
    if let Some(bounds) = bounds {
        assert_eq!(bounds.len(), outputs);
        let range: Vec<_> = bounds.iter().map(|&(lo, hi)| (lo, hi, true)).collect();
        if let Some(out) = sum_outputs::<N, I, true>(&range, chunks, terms, par_for) {
            return out;
        }
    }
    let regular = |k: i32| k.abs() == mpfr::REGULAR_KIND;
    let scans = std::sync::Mutex::new(vec![None; chunks]);
    par_for(chunks, &|c| {
        let mut scan = vec![(i64::MAX, i64::MIN, true); outputs];
        for (k, x, y) in terms(c) {
            let (emin, emax, finite) = &mut scan[k];
            if regular(x.kind) && regular(y.kind) {
                let e = x.exponent as i64 + y.exponent as i64;
                *emin = (*emin).min(e);
                *emax = (*emax).max(e);
            } else if !zero_product(x, y) {
                *finite = false;
            }
        }
        scans.lock().unwrap()[c] = Some(scan);
    });
    let mut range = vec![(i64::MAX, i64::MIN, true); outputs];
    for scan in scans.into_inner().unwrap() {
        let scan = scan.expect("chunk scheduler skipped exponent scan");
        for (r, s) in range.iter_mut().zip(scan) {
            *r = (r.0.min(s.0), r.1.max(s.1), r.2 && s.2);
        }
    }
    let Some(out) = sum_outputs::<N, I, false>(&range, chunks, terms, par_for) else {
        // Non-repeatable callback changed exponents or finiteness between the
        // scan and accumulation pass: fall back to a single-pass safe path.
        return mpfr_outputs(vec![None; outputs], chunks, terms);
    };
    if out.iter().zip(&range).any(|(v, r)| v.is_none() && r.2) {
        mpfr_outputs(out, chunks, terms)
    } else {
        out
    }
}

/// Fill declined finite outputs together, reading the chunk streams once.
fn mpfr_outputs<'a, const N: usize, I>(
    mut out: Vec<Option<MpFloat<N>>>,
    chunks: usize,
    terms: &(dyn Fn(usize) -> I + Sync),
) -> Vec<Option<MpFloat<N>>>
where
    I: Iterator<Item = (usize, &'a MpFloat<N>, &'a MpFloat<N>)>,
{
    let mut pending: Vec<_> = out.iter().map(|v| v.is_none().then(Vec::new)).collect();
    for c in 0..chunks {
        for (k, a, b) in terms(c) {
            if let Some(pairs) = &mut pending[k] {
                pairs.push((a, b));
            }
        }
    }
    let finite = |x: &MpFloat<N>| matches!(x.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND);
    for (value, pairs) in out.iter_mut().zip(pending) {
        if let Some(pairs) = pairs {
            if pairs.iter().all(|(a, b)| finite(a) && finite(b)) {
                *value = Some(dot_mpfr(pairs.iter().copied(), |_| {
                    unreachable!("finite output")
                }));
            }
        }
    }
    out
}

/// Whether `a·b` is an exact zero of finite factors, which adds nothing
/// (the sign of a zero result is not significant to the solver).
#[inline(always)]
fn zero_product<const N: usize>(a: &MpFloat<N>, b: &MpFloat<N>) -> bool {
    let regular = |k: i32| k.abs() == mpfr::REGULAR_KIND;
    let zero = |k: i32| k.abs() == mpfr::ZERO_KIND;
    zero(a.kind) && (zero(b.kind) || regular(b.kind)) || zero(b.kind) && regular(a.kind)
}

/// The accumulation pass of [`dot_outputs_chunked`] over per-output
/// exponent-sum ranges `(emin, emax, finite)`. `GUARD` checks every term
/// against its range and returns `None` on a miss; without it the ranges
/// come from a scan of these very terms.
fn sum_outputs<'a, const N: usize, I, const GUARD: bool>(
    range: &[(i64, i64, bool)],
    chunks: usize,
    terms: &(dyn Fn(usize) -> I + Sync),
    par_for: &dyn Fn(usize, &(dyn Fn(usize) + Sync)),
) -> Option<Vec<Option<MpFloat<N>>>>
where
    I: Iterator<Item = (usize, &'a MpFloat<N>, &'a MpFloat<N>)>,
{
    let regular = |k: i32| k.abs() == mpfr::REGULAR_KIND;
    let mut out = vec![None; range.len()];
    // Output k accumulates in `len` slots from `start` at bit 0 weighing
    // 2^(emin - 2P); none when it declines or holds no nonzero product.
    let mut total = 0;
    let mut slots = Vec::with_capacity(range.len());
    for (k, &(emin, emax, finite)) in range.iter().enumerate() {
        let len = match (finite, emin > emax) {
            (true, true) => {
                out[k] = Some(MpFloat::<N>::default());
                0
            }
            (true, false) => match acc_len::<N>(emin, emax) {
                Some(len) => len,
                // Too wide a bound: the scan may find a narrower range.
                None if GUARD => return None,
                None => 0,
            },
            _ => 0,
        };
        total += len;
        slots.push((total - len, len, emin, emax));
    }
    if total == 0 && !GUARD {
        return Some(out);
    }
    let missed = std::sync::atomic::AtomicBool::new(false);
    let ran: Vec<std::sync::atomic::AtomicBool> = (0..chunks)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    // Reuse one (pos, neg) accumulator per concurrent worker rather than
    // allocating a fresh pair per chunk (4x less memory and zeroing on 64 cores).
    let pool: std::sync::Mutex<Vec<(Vec<u128>, Vec<u128>)>> = std::sync::Mutex::new(Vec::new());
    par_for(chunks, &|c| {
        assert!(
            c < chunks,
            "chunk scheduler passed out-of-range chunk index"
        );
        assert!(
            !ran[c].swap(true, std::sync::atomic::Ordering::AcqRel),
            "chunk scheduler ran duplicate accumulation chunk"
        );
        let (mut pos, mut neg) = pool
            .lock()
            .unwrap()
            .pop()
            .unwrap_or_else(|| (vec![0u128; total], vec![0u128; total]));
        let mut scratch = [0u64; 2 * MAX_N];
        let mut miss = false;
        for (k, x, y) in terms(c) {
            let (s, len, emin, emax) = slots[k];
            if !(regular(x.kind) && regular(y.kind)) {
                if !zero_product(x, y) && (GUARD || len > 0) {
                    miss = true;
                }
                continue;
            }
            let Some(e) = (x.exponent as i64).checked_add(y.exponent as i64) else {
                if GUARD || len > 0 {
                    miss = true;
                }
                continue;
            };
            if !GUARD && len == 0 {
                continue;
            }
            if e < emin || e > emax {
                miss = true;
                continue;
            }
            let Some(diff) = e.checked_sub(emin) else {
                miss = true;
                continue;
            };
            if diff < 0 || (diff as usize) / 64 + 2 * N >= len {
                miss = true;
                continue;
            }
            // SAFETY: output k owns `len` slots at `s` in both accumulators,
            // and `0 <= diff` with `diff/64 + 2*N < len` was just verified at runtime.
            unsafe {
                let accs = [pos.as_mut_ptr().add(s), neg.as_mut_ptr().add(s)];
                add_term::<N>(accs, emin, len, N <= INLINE_N, (x, y), &mut scratch);
            }
        }
        if miss {
            missed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        pool.lock().unwrap().push((pos, neg));
    });
    assert!(
        ran.into_iter().all(|f| f.into_inner()),
        "chunk scheduler skipped accumulation"
    );
    if missed.into_inner() {
        return None;
    }
    let partials = pool.into_inner().unwrap();
    if partials.is_empty() {
        return Some(out);
    }
    let active_outputs: Vec<usize> = slots
        .iter()
        .enumerate()
        .filter_map(|(k, &(_, len, _, _))| (len > 0).then_some(k))
        .collect();
    if active_outputs.is_empty() {
        return Some(out);
    }
    let reduce_ways = chunks.min(active_outputs.len()).max(1);
    if reduce_ways > 1 && total >= 256 {
        struct OutPtr<T>(*mut T);
        // SAFETY: each active output index `k` is unique across all tasks.
        unsafe impl<T: Send> Sync for OutPtr<T> {}
        let out_ptr = OutPtr(out.as_mut_ptr());
        let per = active_outputs.len().div_ceil(reduce_ways);
        let tasks = active_outputs.len().div_ceil(per);
        let claimed: Vec<std::sync::atomic::AtomicBool> = (0..tasks)
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
        par_for(tasks, &|t| {
            assert!(t < tasks, "chunk scheduler passed out-of-range task index");
            assert!(
                !claimed[t].swap(true, std::sync::atomic::Ordering::AcqRel),
                "chunk scheduler ran duplicate reduction task"
            );
            let mut pos_buf = Vec::new();
            let mut neg_buf = Vec::new();
            let end = ((t + 1) * per).min(active_outputs.len());
            let base = &out_ptr;
            for &k in &active_outputs[t * per..end] {
                let (s, len, emin, _) = slots[k];
                pos_buf.clear();
                pos_buf.extend_from_slice(&partials[0].0[s..s + len]);
                neg_buf.clear();
                neg_buf.extend_from_slice(&partials[0].1[s..s + len]);
                for (p, n) in &partials[1..] {
                    add_slots(&mut pos_buf, &p[s..s + len]);
                    add_slots(&mut neg_buf, &n[s..s + len]);
                }
                let val = round_slots(&mut pos_buf, &mut neg_buf, emin);
                // SAFETY: each task `t` is claimed at most once (enforced by
                // `claimed[t]`) and owns disjoint indices `active_outputs[t*per..end]`.
                unsafe { *base.0.add(k) = val };
            }
        });
        assert!(
            claimed.into_iter().all(|f| f.into_inner()),
            "chunk scheduler skipped output reduction"
        );
    } else {
        let mut iter = partials.into_iter();
        let (mut pos, mut neg) = iter.next().unwrap();
        for (p, n) in iter {
            add_slots(&mut pos, &p);
            add_slots(&mut neg, &n);
        }
        for &k in &active_outputs {
            let (s, len, emin, _) = slots[k];
            out[k] = round_slots(&mut pos[s..s + len], &mut neg[s..s + len], emin);
        }
    }
    Some(out)
}

/// Round `pos - neg` (bit 0 weighing 2^(emin - 2P)) once, nearest-even.
fn round_acc<const N: usize>(
    pos: &mut [u64],
    neg: &mut [u64],
    len: usize,
    emin: i64,
) -> Option<MpFloat<N>> {
    let (negative, mag): (bool, &[u64]) = if len <= 16 {
        let mut ord = std::cmp::Ordering::Equal;
        for i in (0..len).rev() {
            let c = pos[i].cmp(&neg[i]);
            if c != std::cmp::Ordering::Equal {
                ord = c;
                break;
            }
        }
        match ord {
            std::cmp::Ordering::Equal => return Some(MpFloat::<N>::default()),
            std::cmp::Ordering::Greater => {
                let mut borrow = false;
                for i in 0..len {
                    let (v, b1) = pos[i].overflowing_sub(neg[i]);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    pos[i] = v;
                    borrow = b1 | b2;
                }
                (false, &pos[..len])
            }
            std::cmp::Ordering::Less => {
                let mut borrow = false;
                for i in 0..len {
                    let (v, b1) = neg[i].overflowing_sub(pos[i]);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    neg[i] = v;
                    borrow = b1 | b2;
                }
                (true, &neg[..len])
            }
        }
    } else {
        // SAFETY: both accumulators hold `len` limbs; the difference is written in
        // place into the larger one.
        unsafe {
            match gmp::mpn_cmp(pos.as_ptr(), neg.as_ptr(), len as _) {
                0 => return Some(MpFloat::<N>::default()),
                c if c > 0 => {
                    let p = pos.as_mut_ptr();
                    gmp::mpn_sub_n(p, p, neg.as_ptr(), len as _);
                    (false, &pos[..len])
                }
                _ => {
                    let n = neg.as_mut_ptr();
                    gmp::mpn_sub_n(n, n, pos.as_ptr(), len as _);
                    (true, &neg[..len])
                }
            }
        }
    };
    let used = mag.iter().rposition(|&l| l != 0)? + 1;
    let scale = emin - 2 * MpFloat::<N>::PRECISION_BITS as i64;
    Some(MpFloat::<N>::from_scaled_integer(
        negative,
        &mag[..used],
        scale,
    ))
}

/// `rp[..2N] = up * vp` for `N` limbs. GMP's fat x86_64 build gives every
/// Zen part Zen 1's `MUL_TOOM22_THRESHOLD` of 16, so 1024-bit (16-limb)
/// products went through Toom-22 (EPYC 7742 at 1024 bits: `toom22`, `add_n`
/// and `sub_n` 12% of cycles); GMP's own Zen 2 tuning keeps the basecase
/// through 18 limbs. On aarch64, GMP's `addmul_1` rows (one call per limb
/// of `up`) run at about half the multiplier throughput; [`mul_rows`] takes
/// those widths. The product is exact either way.
///
/// # Safety
/// `rp` holds `2N` limbs and does not overlap the `N`-limb inputs.
#[inline(always)]
pub(crate) unsafe fn mpn_mul_n<const N: usize>(rp: *mut u64, up: *const u64, vp: *const u64) {
    #[cfg(target_arch = "aarch64")]
    if N <= ROWS_N {
        return mul_rows::<N>(rp, up, vp);
    }
    #[cfg(target_arch = "x86_64")]
    if N < 19 {
        extern "C" {
            fn __gmpn_mul_basecase(
                rp: *mut u64,
                up: *const u64,
                un: gmp::size_t,
                vp: *const u64,
                vn: gmp::size_t,
            );
        }
        return __gmpn_mul_basecase(rp, up, N as _, vp, N as _);
    }
    gmp::mpn_mul_n(rp, up, vp, N as _);
}

/// `a + b + c` and its carry.
#[inline(always)]
fn adc(a: u64, b: u64, c: bool) -> (u64, bool) {
    let (s, o1) = a.overflowing_add(b);
    let (s, o2) = s.overflowing_add(c as u64);
    (s, o1 | o2)
}

/// `rp[..2N] = up * vp` for `N <= ROWS_N` limbs, unrolled for constant `N`:
/// each row's `N` products are formed first, then their low and high halves
/// go in by two separate carry chains, so the multiplies of a row overlap
/// instead of waiting on one chain as in GMP's `addmul_1`.
///
/// # Safety
/// As [`mpn_mul_n`].
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[inline(always)]
unsafe fn mul_rows<const N: usize>(rp: *mut u64, up: *const u64, vp: *const u64) {
    debug_assert!(N <= ROWS_N);
    let (a, b) = (&*(up as *const [u64; N]), &*(vp as *const [u64; N]));
    let mut r = [0u64; 2 * ROWS_N];
    for i in 0..N {
        let (mut lo, mut hi) = ([0u64; N], [0u64; N]);
        for j in 0..N {
            let p = a[i] as u128 * b[j] as u128;
            (lo[j], hi[j]) = (p as u64, (p >> 64) as u64);
        }
        // Rows 0..i fill limbs 0..i+N, so limb i+N takes the low carry and
        // the high chain ends without one.
        let mut c = false;
        for j in 0..N {
            (r[i + j], c) = adc(r[i + j], lo[j], c);
        }
        r[i + N] = c as u64;
        let mut c = false;
        for j in 0..N {
            (r[i + 1 + j], c) = adc(r[i + 1 + j], hi[j], c);
        }
        debug_assert!(!c);
    }
    std::ptr::copy_nonoverlapping(r.as_ptr(), rp, 2 * N);
}

/// `out[..2N] = a * b` for `N`-limb little-endian mantissas: an inlined
/// schoolbook up to `SCHOOLBOOK_N` limbs (row 0 writes, later rows
/// accumulate, so `out` needs no zeroing), GMP's assembly `mpn_mul_n` above.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn x86_fast() -> bool {
    x86::fast()
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_mul4(a: *const u64, b: *const u64) -> [u64; 8] {
    x86::mul4(a, b)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_mul8(a: *const u64, b: *const u64) -> [u64; 16] {
    x86::mul8(a, b)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_sqr4(a: *const u64) -> [u64; 8] {
    x86::sqr4(a)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_sqr8(a: *const u64) -> [u64; 16] {
    x86::sqr8(a)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_mul12(a: *const u64, b: *const u64) -> [u64; 24] {
    x86::mul12(a, b)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_sqr12(a: *const u64) -> [u64; 24] {
    x86::sqr12(a)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_mul16(a: *const u64, b: *const u64) -> [u64; 32] {
    x86::mul16(a, b)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_sqr16(a: *const u64) -> [u64; 32] {
    x86::sqr16(a)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn x86_div_qr<const N: usize>(np: &mut [u64], d: &[u64; N], q: &mut [u64; N]) {
    x86::div_qr_bmi2::<N>(np, d, q);
}

/// `out[..2N] = a * a` using dedicated BMI2+ADX squaring for `N == 4` and `N == 8`,
/// falling back to `mul_limbs` for other sizes.
#[inline(always)]
pub(crate) fn sqr_limbs<const N: usize>(a: &[u64; N], out: &mut [u64]) {
    debug_assert!(out.len() >= 2 * N);
    #[cfg(target_arch = "x86_64")]
    if (N == 4 || N == 8 || N == 12 || N == 16) && x86::fast() {
        // SAFETY: `x86::fast()` verified BMI2+ADX; `out` has at least `2*N` limbs.
        unsafe {
            if N == 4 {
                let p = x86::sqr4(a.as_ptr());
                out[..8].copy_from_slice(&p);
                return;
            }
            if N == 8 {
                let p = x86::sqr8(a.as_ptr());
                out[..16].copy_from_slice(&p);
                return;
            }
            if N == 12 {
                let p = x86::sqr12(a.as_ptr());
                out[..24].copy_from_slice(&p);
                return;
            }
            let p = x86::sqr16(a.as_ptr());
            out[..32].copy_from_slice(&p);
            return;
        }
    }
    mul_limbs::<N>(a, a, out);
}

#[inline(always)]
pub(crate) fn mul_limbs<const N: usize>(a: &[u64; N], b: &[u64; N], out: &mut [u64]) {
    debug_assert!(out.len() >= 2 * N);
    #[cfg(target_arch = "x86_64")]
    if (N == 2 || N == 4 || N == 8 || N == 12 || N == 16) && x86::fast() {
        // SAFETY: `x86::fast()` verified BMI2+ADX; `out` has at least `2*N` limbs.
        unsafe {
            if N == 2 {
                let p = x86::mul2(a.as_ptr(), b.as_ptr());
                out[..4].copy_from_slice(&p);
                return;
            }
            if N == 4 {
                let p = x86::mul4(a.as_ptr(), b.as_ptr());
                out[..8].copy_from_slice(&p);
                return;
            }
            if N == 8 {
                let p = x86::mul8(a.as_ptr(), b.as_ptr());
                out[..16].copy_from_slice(&p);
                return;
            }
            if N == 12 {
                let p = x86::mul12(a.as_ptr(), b.as_ptr());
                out[..24].copy_from_slice(&p);
                return;
            }
            let p = x86::mul16(a.as_ptr(), b.as_ptr());
            out[..32].copy_from_slice(&p);
            return;
        }
    }
    if N > SCHOOLBOOK_N {
        // SAFETY: `out` holds 2N limbs and does not overlap the inputs.
        unsafe { mpn_mul_n::<N>(out.as_mut_ptr(), a.as_ptr(), b.as_ptr()) };
        return;
    }
    let mut carry = 0u64;
    for j in 0..N {
        let t = a[0] as u128 * b[j] as u128 + carry as u128;
        out[j] = t as u64;
        carry = (t >> 64) as u64;
    }
    out[N] = carry;
    for i in 1..N {
        let mut carry = 0u64;
        for j in 0..N {
            let t = a[i] as u128 * b[j] as u128 + out[i + j] as u128 + carry as u128;
            out[i + j] = t as u64;
            carry = (t >> 64) as u64;
        }
        out[i + N] = carry;
    }
}

/// Run `f` on a zeroed scratch of at least `2N + 2` limbs sized to `N`, so
/// narrow types do not clear a buffer sized for the widest.
#[inline(always)]
pub(crate) fn with_limbs<const N: usize, R>(f: impl FnOnce(&mut [u64]) -> R) -> R {
    if N <= 4 {
        f(&mut [0u64; 10])
    } else if N <= 8 {
        f(&mut [0u64; 18])
    } else if N <= 16 {
        f(&mut [0u64; 34])
    } else {
        f(&mut [0u64; 2 * MAX_N + 2])
    }
}

impl<const N: usize> MpFloat<N> {
    /// The value `(-1)^negative · mag · 2^scale` rounded once, nearest-even.
    /// `mag` holds little-endian 64-bit limbs of an exact integer. Used by
    /// residue products that reconstruct the exact sum before rounding.
    pub fn from_scaled_integer(negative: bool, mag: &[u64], scale: i64) -> Self {
        let mut n = mag.len();
        while n > 0 && mag[n - 1] == 0 {
            n -= 1;
        }
        if n == 0 {
            return Self::default();
        }
        let mag = &mag[..n];
        let bits = n * 64 - mag[n - 1].leading_zeros() as usize;
        let p = Self::PRECISION_BITS;
        // Nearest-even rounding of the top `p` bits, done on the limbs. The
        // mantissa is `M·2^(e-p)` with `2^(p-1) <= M < 2^p` (see `dyadic`).
        let (mut limbs, mut shift) = ([0u64; N], bits as i64 - p as i64);
        if shift >= 0 {
            let s = shift as usize;
            let (base, off) = (s / 64, (s % 64) as u32);
            if off == 0 {
                limbs.copy_from_slice(&mag[base..base + N]);
            } else {
                let lshift = 64 - off;
                for l in 0..N {
                    limbs[l] = (mag[base + l] >> off) | (mag[base + l + 1] << lshift);
                }
            }
        } else {
            let s = (-shift) as usize;
            let (wshift, bshift) = (s / 64, (s % 64) as u32);
            if bshift == 0 {
                limbs[wshift..wshift + n].copy_from_slice(mag);
            } else {
                let rshift = 64 - bshift;
                let mut carry = 0u64;
                for i in 0..n {
                    let w = mag[i];
                    limbs[wshift + i] = (w << bshift) | carry;
                    carry = w >> rshift;
                }
                debug_assert_eq!(carry, 0);
            }
        }
        if shift > 0 {
            let rb = (shift - 1) as usize;
            let round = (mag[rb / 64] >> (rb % 64)) & 1 == 1;
            // Any set bit strictly below the round bit.
            let (full, rem) = (rb / 64, rb % 64);
            let sticky = mag[..full].iter().any(|&w| w != 0)
                || (rem > 0 && mag[full] & ((1u64 << rem) - 1) != 0);
            if round && (sticky || limbs[0] & 1 == 1) {
                let mut carry = true;
                for limb in limbs.iter_mut() {
                    let (v, o) = limb.overflowing_add(carry as u64);
                    *limb = v;
                    carry = o;
                    if !carry {
                        break;
                    }
                }
                if carry {
                    limbs[N - 1] = 1u64 << 63;
                    shift += 1;
                }
            }
        }
        let exponent = scale
            .checked_add(shift)
            .and_then(|e| e.checked_add(p as i64));
        let Some(exponent) = exponent.filter(|&e| Self::exponent_in_range(e)) else {
            // Overflow or underflow: MPFR's own rounding and range handling.
            #[allow(irrefutable_let_patterns)]
            if let Ok(exp_t) = mpfr::exp_t::try_from(scale) {
                let z = gmp::mpz_t {
                    alloc: n as _,
                    size: if negative { -(n as i32) } else { n as i32 },
                    d: NonNull::new(mag.as_ptr() as *mut gmp::limb_t).expect("non-empty"),
                };
                return MpFloat::<N>::output(|r| unsafe {
                    mpfr::set_z_2exp(r, &z, exp_t, mpfr::rnd_t::RNDN);
                });
            }
            let sign = if negative { -1 } else { 1 };
            return MpFloat::<N>::output(|r| unsafe {
                if scale > 0 {
                    mpfr::set_inf(r, sign);
                } else {
                    mpfr::set_zero(r, sign);
                }
            });
        };
        let kind = if negative {
            -mpfr::REGULAR_KIND
        } else {
            mpfr::REGULAR_KIND
        };
        Self::exact_decode(kind, exponent, limbs)
    }
}

#[cfg(test)]
mod tests {
    use crate::integer::exact_product;
    use crate::MpFloat;
    use gmp_mpfr_sys::mpfr;
    use num_traits::{FromPrimitive, One, Zero};

    // `mul_rows` against GMP over all-ones, one-hot and xorshift operands.
    fn mul_rows_case<const N: usize>(seed: u64) {
        let mut s = seed | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for case in 0..200 {
            let (mut a, mut b) = ([0u64; N], [0u64; N]);
            for j in 0..N {
                (a[j], b[j]) = match case {
                    0 => (u64::MAX, u64::MAX),
                    1 => (u64::MAX, (j == N - 1) as u64),
                    2 => ((j == 0) as u64 * u64::MAX, u64::MAX),
                    _ => (next(), next()),
                };
            }
            let (mut got, mut want) = ([0u64; 2 * super::MAX_N], [0u64; 2 * super::MAX_N]);
            unsafe {
                super::mul_rows::<N>(got.as_mut_ptr(), a.as_ptr(), b.as_ptr());
                gmp_mpfr_sys::gmp::mpn_mul_n(want.as_mut_ptr(), a.as_ptr(), b.as_ptr(), N as _);
            }
            assert_eq!(got[..2 * N], want[..2 * N], "N={N} case={case}");
        }
    }

    #[test]
    fn mul_rows_matches_gmp() {
        mul_rows_case::<1>(1);
        mul_rows_case::<2>(2);
        mul_rows_case::<3>(3);
        mul_rows_case::<4>(4);
        mul_rows_case::<5>(5);
        mul_rows_case::<6>(6);
        mul_rows_case::<7>(7);
        mul_rows_case::<8>(8);
        mul_rows_case::<9>(9);
        mul_rows_case::<10>(10);
        mul_rows_case::<11>(11);
        mul_rows_case::<12>(12);
    }

    // Deterministic xorshift values with a controllable exponent spread and
    // sign mix, including exact cancellation between terms.
    fn values<const N: usize>(seed: u64, k: usize, spread: i32) -> Vec<MpFloat<N>> {
        let mut s = seed | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        (0..k)
            .map(|_| {
                let m = MpFloat::<N>::from_f64(next() as f64 / u64::MAX as f64 - 0.5).unwrap();
                let third =
                    MpFloat::<N>::one() / MpFloat::<N>::from_u32(3 + (next() % 5) as u32).unwrap();
                let e = if spread == 0 {
                    0
                } else {
                    (next() % (2 * spread as u64 + 1)) as i32 - spread
                };
                (m + third).scale_pow2(e as i64)
            })
            .collect()
    }

    fn check<const N: usize>() {
        for (seed, k, spread) in [
            (1, 1, 0),
            (2, 2, 0),
            (3, 7, 3),
            (4, 64, 40),
            (5, 33, 300),
            (6, 128, 900),
        ] {
            let a = values::<N>(seed, k, spread);
            let mut b = values::<N>(seed * 7919, k, spread);
            // Force a near-total cancellation in the middle of the sum.
            if k > 3 {
                b[k / 2] = -(a[0] * b[0]) / a[k / 2];
            }
            let expected = exact_product(&a, &b).unwrap().to_mpfloat::<N>();
            assert_eq!(
                MpFloat::<N>::dot_fma(a.iter().zip(&b)),
                expected,
                "N={N} k={k} spread={spread}"
            );
            assert_eq!(
                super::dot_slices(&a, &b, |t| MpFloat::<N>::dot_fma_chain(t)),
                expected,
                "slices N={N} k={k} spread={spread}"
            );
            // Order independence: reversing the terms gives the same bits.
            assert_eq!(
                MpFloat::<N>::dot_fma(a.iter().rev().zip(b.iter().rev())),
                expected
            );
        }
        // Exact cancellation yields zero; empty and all-zero sums are zero.
        let x = values::<N>(9, 4, 10);
        let neg: Vec<_> = x.iter().map(|v| -*v).collect();
        let both: Vec<_> = x.iter().chain(&neg).copied().collect();
        let ones = vec![MpFloat::<N>::one(); both.len()];
        assert!(MpFloat::<N>::dot_fma(both.iter().zip(&ones)).is_zero());
        let z = [MpFloat::<N>::zero(); 3];
        assert!(MpFloat::<N>::dot_fma(z.iter().zip(&x[..3])).is_zero());
        assert!(super::dot_slices(&z, &x[..3], |t| MpFloat::<N>::dot_fma_chain(t)).is_zero());
        assert!(super::dot_slices(&both, &ones, |t| MpFloat::<N>::dot_fma_chain(t)).is_zero());
        // The exact slow path also preserves a negligible low term.
        let wide = [
            MpFloat::<N>::one(),
            MpFloat::<N>::one().scale_pow2(-100_000),
        ];
        let ones = [MpFloat::<N>::one(); 2];
        assert_eq!(
            MpFloat::<N>::dot_fma(wide.iter().zip(&ones)),
            MpFloat::<N>::dot_fma_chain(wide.iter().zip(&ones))
        );
    }

    fn wide_dot<const N: usize>() {
        use crate::Scalar;
        let one = MpFloat::<N>::one();
        let huge = one.scale_pow2(40_000);
        let p = MpFloat::<N>::PRECISION_BITS as i64;
        let run = |a: &[MpFloat<N>], b: &[MpFloat<N>], expected| {
            let chain = |_: &mut dyn Iterator<Item = super::Pair<'_, N>>| {
                panic!("finite wide dot used the rounded chain")
            };
            assert_eq!(super::dot(a.iter().zip(b), chain), expected, "N={N}");
            assert_eq!(
                super::dot(a.iter().rev().zip(b.iter().rev()), chain),
                expected
            );
            assert_eq!(super::dot_slices(a, b, chain), expected);
            let par_for = |n: usize, f: &(dyn Fn(usize) + Sync)| (0..n).for_each(f);
            assert_eq!(
                <MpFloat<N> as Scalar>::dot_slices_chunked(a, b, 2, &par_for),
                expected
            );
            let terms = |c| {
                a.iter()
                    .zip(b)
                    .enumerate()
                    .filter(move |(i, _)| i % 2 == c)
                    .map(|(_, (a, b))| (0, a, b))
            };
            let sum = <MpFloat<N> as Scalar>::dot_outputs_chunked(1, 2, None, &terms, &par_for)[0]
                .expect("finite output outside the limb window");
            assert_eq!(sum, expected);
        };
        run(&[huge, one, -huge], &[one; 3], one);
        let three_halves = one + one.scale_pow2(-1);
        run(
            &[huge, three_halves, -huge],
            &[one, three_halves, one],
            one.scale_pow2(1) + one.scale_pow2(-2),
        );
        // Ties round to even; a lower sticky bit takes the next value.
        let half = one.scale_pow2(-p);
        run(&[huge, one, half, -huge], &[one; 4], one);
        run(
            &[huge, one, half, half.scale_pow2(-1), -huge],
            &[one; 5],
            one + one.scale_pow2(1 - p),
        );
        // The product itself must remain exact before cancellation.
        let eps = one.scale_pow2(1 - p);
        run(
            &[huge, one + eps, -one, -huge],
            &[one, one - eps, one, one],
            -one.scale_pow2(2 - 2 * p),
        );
        // Product exponents outside the active MPFR range must survive until
        // cancellation or combination, without changing that thread's range.
        let (emin, emax) = unsafe { (mpfr::get_emin(), mpfr::get_emax()) };
        let large = one.scale_pow2(emax as i64 - 2);
        let four = one.scale_pow2(2);
        run(&[large, one, -large], &[four, one, four], one);
        let tiny = one.scale_pow2(emin as i64 - 1);
        let half = one.scale_pow2(-1);
        run(&[huge, tiny, tiny, -huge], &[one, half, half, one], tiny);
        run(
            &[huge, tiny, -huge],
            &[one, half, one],
            MpFloat::<N>::zero(),
        );
        run(
            &[huge, tiny, -huge],
            &[one, half + half.scale_pow2(-1), one],
            tiny,
        );
        assert_eq!(
            unsafe { (mpfr::get_emin(), mpfr::get_emax()) },
            (emin, emax)
        );
    }

    #[test]
    fn wide_exponent_dot_keeps_exact_cancellation_and_rounding() {
        macro_rules! widths {
            ($($n:literal),*) => { $(wide_dot::<$n>();)* };
        }
        widths!(
            2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
            26, 27, 28, 29, 30, 31, 32
        );
    }

    // The inlined kernel accumulates the same exact integer as GMP's mpn
    // calls: identical bits on spread, cancelling and carry-heavy inputs.
    fn inline_matches_gmp<const N: usize>() {
        let run = |a: &[MpFloat<N>], b: &[MpFloat<N>], inline| {
            super::dot_with(a.iter().zip(b), |t| MpFloat::<N>::dot_fma_chain(t), inline)
        };
        for (seed, k, spread) in [(11, 5, 0), (12, 97, 20), (13, 400, 63), (14, 257, 700)] {
            let a = values::<N>(seed, k, spread);
            let b = values::<N>(seed * 31, k, spread);
            assert_eq!(
                run(&a, &b, true),
                run(&a, &b, false),
                "N={N} k={k} spread={spread}"
            );
        }
        // All-ones mantissas: every limb add carries, and staggered shifts
        // push carries through the accumulator.
        let p = MpFloat::<N>::PRECISION_BITS as i64;
        let top = MpFloat::<N>::one() - MpFloat::<N>::one().scale_pow2(-p);
        for shifts in [1usize, 3, 64, 130] {
            let a: Vec<_> = (0..300)
                .map(|i| top.scale_pow2(-((i % shifts) as i64)))
                .collect();
            let b = vec![top; a.len()];
            let slices = |a: &[MpFloat<N>], b: &[MpFloat<N>]| {
                super::dot_slices(a, b, |t| MpFloat::<N>::dot_fma_chain(t))
            };
            assert_eq!(
                run(&a, &b, true),
                run(&a, &b, false),
                "N={N} carry {shifts}"
            );
            assert_eq!(slices(&a, &b), run(&a, &b, false), "N={N} slices {shifts}");
            let neg: Vec<_> = b.iter().map(|v| -*v).collect();
            let mixed: Vec<_> = b
                .iter()
                .zip(&neg)
                .enumerate()
                .map(|(i, (x, y))| if i % 2 == 0 { *x } else { *y })
                .collect();
            assert_eq!(
                run(&a, &mixed, true),
                run(&a, &mixed, false),
                "N={N} mixed {shifts}"
            );
            assert_eq!(
                slices(&a, &mixed),
                run(&a, &mixed, false),
                "N={N} mixed {shifts}"
            );
        }
    }

    #[test]
    fn inline_kernel_matches_gmp_kernel() {
        inline_matches_gmp::<1>();
        inline_matches_gmp::<2>();
        inline_matches_gmp::<3>();
        inline_matches_gmp::<4>();
        inline_matches_gmp::<8>();
        inline_matches_gmp::<16>();
    }

    #[test]
    fn exact_dot_matches_integer_oracle_all_precisions() {
        check::<2>();
        check::<4>();
        check::<8>();
        check::<12>();
        check::<16>();
        check::<32>();
    }
    #[test]
    fn single_limb_dot_matches_integer_oracle() {
        fn check_1limb<const N: usize>() {
            let a = values::<N>(123, 97, 250);
            let b: Vec<MpFloat<N>> = (0..97)
                .map(|i| {
                    let v = if i % 7 == 0 {
                        1.0
                    } else {
                        ((i as f64 + 1.0) * 1.4142135623730951).cos()
                    };
                    MpFloat::<N>::from_f64(v)
                        .unwrap()
                        .scale_pow2((i % 25) as i64 - 12)
                })
                .collect();
            let want = exact_product(&a, &b).unwrap().to_mpfloat::<N>();
            assert_eq!(MpFloat::<N>::dot_fma(a.iter().zip(&b)), want, "N={N} a*b");
            assert_eq!(MpFloat::<N>::dot_fma(b.iter().zip(&a)), want, "N={N} b*a");
            assert_eq!(
                super::dot_slices(&a, &b, |t| MpFloat::<N>::dot_fma_chain(t)),
                want,
                "N={N} slices"
            );
        }
        check_1limb::<4>();
        check_1limb::<8>();
        check_1limb::<12>();
        check_1limb::<16>();
    }

    #[test]
    fn dot_pair_matches_single_dot_bitwise() {
        fn check_pair<const N: usize>() {
            let a = values::<N>(17, 113, 250);
            let b0 = values::<N>(29, 113, 250);
            let b1: Vec<MpFloat<N>> = (0..113)
                .map(|i| {
                    if i % 11 == 0 {
                        MpFloat::<N>::default()
                    } else {
                        let v = ((i as f64 + 1.0) * 0.7320508075688772).sin();
                        MpFloat::<N>::from_f64(v)
                            .unwrap()
                            .scale_pow2((i % 21) as i64 - 10)
                    }
                })
                .collect();
            let w0 = MpFloat::<N>::dot_fma(a.iter().zip(&b0));
            let w1 = MpFloat::<N>::dot_fma(a.iter().zip(&b1));
            let (p0, p1) = MpFloat::<N>::dot_fma_pair(
                a.iter().zip(&b0).zip(&b1).map(|((x, y0), y1)| (x, y0, y1)),
            );
            assert_eq!(p0, w0, "N={N} col0");
            assert_eq!(p1, w1, "N={N} col1");

            // Also test wide exponent spread (triggers fallback)
            let mut a_wide = a.clone();
            a_wide[50] = a_wide[50].scale_pow2(2000);
            let w0w = MpFloat::<N>::dot_fma(a_wide.iter().zip(&b0));
            let w1w = MpFloat::<N>::dot_fma(a_wide.iter().zip(&b1));
            let (p0w, p1w) = MpFloat::<N>::dot_fma_pair(
                a_wide
                    .iter()
                    .zip(&b0)
                    .zip(&b1)
                    .map(|((x, y0), y1)| (x, y0, y1)),
            );
            assert_eq!(p0w, w0w, "N={N} wide col0");
            assert_eq!(p1w, w1w, "N={N} wide col1");
        }
        check_pair::<4>();
        check_pair::<8>();
        check_pair::<12>();
        check_pair::<16>();
    }
}
