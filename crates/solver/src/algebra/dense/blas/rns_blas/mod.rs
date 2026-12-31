//! Exact fixed-precision matrix products on double-precision BLAS.
//!
//! This is the model of SDPB's `bigint_syrk` (after FLINT's `mul_blas`):
//! each operand is aligned to one binary exponent, so every entry is an exact
//! integer; the integers are reduced modulo word-sized primes; each prime's
//! product is one `dgemm` that is exact in binary64; the Chinese remainder
//! theorem rebuilds every exact dot product; and each output is rounded once,
//! nearest-even. The result therefore equals the correctly rounded exact dot
//! product, the same value `MpFloat::dot_fma` (exactdot) returns.
//!
//! Both residue encoding and CRT reconstruction are also posed as `dgemm`:
//! entries are split into short bit chunks and multiplied against tables of
//! `2^(c·j) mod p` (encode) or chunks of `M/p` (decode). Every f64 product
//! and sum is an integer below 2^53, so no step rounds.
//!
//! A top-level call splits across primes (encode, product) and outputs
//! (decode); calls already running as pool tasks stay serial (see `split_plan`)
//! and stream primes in small groups with an incremental CRT, so a call's
//! working set fits a core's share of cache. Constant operands can keep their
//! residues in a [`ResidueCache`]. General products check fingerprints;
//! constant diagonal operands rely on their owner to invalidate the cache.
use num_traits::{FromPrimitive, Zero};
use rayon::prelude::*;
use sdpx_arithmetic::inner_parallel::board;
use sdpx_arithmetic::{DyadicKind, MpFloat, Scalar};
use std::cell::Cell;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// Active reduced RNS bit budget for adaptive search-direction precision
/// (`0` = exact full working precision). Protected by a process-wide RwLock
/// so concurrent full-precision solvers run in parallel without ever seeing
/// another solver's reduced bit budget, while Rayon workers inherit it cleanly.
static RNS_TARGET_BITS: AtomicUsize = AtomicUsize::new(0);
static RNS_BITS_LOCK: RwLock<()> = RwLock::new(());
thread_local! {
    static RNS_SCOPE_DEPTH: Cell<usize> = const { Cell::new(0) };
    // 0 = unlocked, 1 = read-locked (full-precision only), 2 = write-locked (exclusive)
    static RNS_SCOPE_KIND: Cell<u8> = const { Cell::new(0) };
}

#[inline]
pub(crate) fn active_rns_bits() -> Option<usize> {
    let b = RNS_TARGET_BITS.load(AtomicOrdering::Acquire);
    if b == 0 { None } else { Some(b) }
}

/// Low-order mantissa bits dropped per operand when adaptive reduced-precision
/// RNS is active (`0` in exact full precision).
///
/// Raising an operand's alignment origin `lo` by `drop = P - keep` (with
/// `keep = max(active_rns_bits, 96)`) leaves every nonzero entry—including the
/// smallest entry in a widely-spread operand—with at least `keep` full
/// significant bits, while shrinking `P + spread` to `keep + spread` and
/// cutting RNS primes and chunks proportionally.
#[inline]
pub(super) fn rns_drop_bits<const N: usize>() -> i64 {
    match active_rns_bits() {
        Some(b) if b < F::<N>::PRECISION_BITS => (F::<N>::PRECISION_BITS - b.max(96)) as i64,
        _ => 0,
    }
}

/// Execute `f` with an optional reduced RNS bit budget (`None` enforces exact
/// full-precision RNS). Panic-safe via RAII guard and isolated across concurrent
/// solvers via `RNS_BITS_LOCK`.
pub(crate) fn with_rns_bits<R>(bits: Option<usize>, f: impl FnOnce() -> R) -> R {
    let (depth, kind) = RNS_SCOPE_DEPTH.with(|d| {
        let cur = d.get();
        d.set(cur + 1);
        let k = RNS_SCOPE_KIND.with(Cell::get);
        (cur, k)
    });
    struct DepthGuard {
        clear_kind: bool,
    }
    impl Drop for DepthGuard {
        fn drop(&mut self) {
            RNS_SCOPE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
            if self.clear_kind {
                RNS_SCOPE_KIND.with(|k| k.set(0));
            }
        }
    }
    let _depth_guard = DepthGuard {
        clear_kind: depth == 0,
    };

    if depth == 0 {
        if let Some(b) = bits {
            let _wlock = RNS_BITS_LOCK.write().unwrap_or_else(|e| e.into_inner());
            RNS_SCOPE_KIND.with(|k| k.set(2));
            struct ResetGuard(usize);
            impl Drop for ResetGuard {
                fn drop(&mut self) {
                    RNS_TARGET_BITS.store(self.0, AtomicOrdering::Release);
                }
            }
            let prev = RNS_TARGET_BITS.swap(b, AtomicOrdering::AcqRel);
            let _reset = ResetGuard(prev);
            return f();
        } else {
            let _rlock = RNS_BITS_LOCK.read().unwrap_or_else(|e| e.into_inner());
            RNS_SCOPE_KIND.with(|k| k.set(1));
            return f();
        }
    }
    // Nested scope on the same thread: only mutate `RNS_TARGET_BITS` if this
    // thread already owns the exclusive write lock (`kind == 2`). Under a shared
    // read lock (`kind == 1`), `RNS_TARGET_BITS` is guaranteed `0` (full precision)
    // and must never be mutated concurrently with other readers.
    if kind == 2 {
        struct ResetGuard(usize);
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                RNS_TARGET_BITS.store(self.0, AtomicOrdering::Release);
            }
        }
        let prev = RNS_TARGET_BITS.swap(bits.unwrap_or(0), AtomicOrdering::AcqRel);
        let _reset = ResetGuard(prev);
        f()
    } else {
        f()
    }
}

type F<const N: usize> = MpFloat<N>;

/// Exactness budget of a binary64 integer accumulation.
const EXACT_BITS: f64 = 53.0;
const MIN_PRIME_BITS: u32 = 18;
const MAX_PRIME_BITS: u32 = 26;
/// Primes available per width; bounds the reconstructable dynamic range
/// (about 24k bits at 24-bit primes).
const MAX_PRIMES: usize = 1024;
/// Largest admitted per-operand exponent spread (bits).
const MAX_SPREAD: i64 = 4096;
/// i128 slots of all ways of one exact block product (256 MiB).
const SLOT_BUDGET: usize = 16 << 20;

/// Retained plan tables are capped at 64 MiB per table family. Eviction
/// releases only the cache's references; active kernels keep their Arc.
trait CacheBytes {
    fn cache_bytes(&self) -> usize;
}
impl CacheBytes for Vec<f64> {
    fn cache_bytes(&self) -> usize {
        self.capacity() * 8
    }
}
fn cached<K: std::hash::Hash + Eq, V: CacheBytes>(
    cache: &'static OnceLock<RwLock<HashMap<K, Arc<V>>>>,
    key: K,
    build: impl FnOnce() -> V,
) -> Arc<V> {
    const LIMIT: usize = 64 << 20;
    let map = cache.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(v) = map.read().unwrap().get(&key) {
        return v.clone();
    }
    let v = Arc::new(build());
    let mut map = map.write().unwrap();
    if let Some(existing) = map.get(&key) {
        return existing.clone();
    }
    let bytes = v.cache_bytes();
    if bytes > LIMIT {
        return v;
    }
    if map.values().map(|v| v.cache_bytes()).sum::<usize>() + bytes > LIMIT {
        map.clear();
    }
    map.insert(key, v.clone());
    v
}

fn is_prime(n: u64) -> bool {
    if n < 2 || n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// Descending primes below `2^bits`, computed once per width.
fn primes(bits: u32) -> Arc<Vec<u64>> {
    static CACHE: OnceLock<RwLock<Vec<Option<Arc<Vec<u64>>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(vec![None; MAX_PRIME_BITS as usize + 1]));
    if let Some(existing) = &cache.read().unwrap()[bits as usize] {
        return existing.clone();
    }
    let mut guard = cache.write().unwrap();
    guard[bits as usize]
        .get_or_insert_with(|| {
            let mut out = Vec::with_capacity(MAX_PRIMES);
            let mut n = (1u64 << bits) - 1;
            while out.len() < MAX_PRIMES {
                if is_prime(n) {
                    out.push(n);
                }
                n -= 2;
            }
            Arc::new(out)
        })
        .clone()
}

fn mulmod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % p as u128) as u64
}

fn inverse(a: u64, p: u64) -> u64 {
    let (mut t, mut nt) = (0i128, 1i128);
    let (mut r, mut nr) = (p as i128, (a % p) as i128);
    while nr != 0 {
        let q = r / nr;
        (t, nt) = (nt, t - q * nt);
        (r, nr) = (nr, r - q * nr);
    }
    (if t < 0 { t + p as i128 } else { t }) as u64
}

fn symmetric(r: u64, p: u64) -> f64 {
    if r > p / 2 {
        r as f64 - p as f64
    } else {
        r as f64
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn avx2_fma() -> bool {
    crate::algebra::has_avx2_fma()
}

/// Pure IEEE-754 ties-to-even integer rounding for `|x| < 2^50` using two
/// additions (exact on baseline x86-64 SSE2 without external `libm rint()`).
const ROUND_SHIFT: f64 = 6755399441055744.0; // 3.0 * 2^51

/// Compile-time check: native hardware round-to-even + FMA available in plain functions.
const NATIVE_FMA: bool = cfg!(any(target_arch = "aarch64", target_feature = "fma"));

/// Nearest integer for a CRT fractional sum `|x| < 2^50` far from half-integers
/// (CRT margin keeps `|x - round(x)| < 0.25`), avoiding `libm round()`.
#[inline(always)]
fn fast_round_int(x: f64) -> f64 {
    if NATIVE_FMA {
        x.round_ties_even()
    } else {
        (x + ROUND_SHIFT) - ROUND_SHIFT
    }
}

/// Symmetric residue of an exact integer-valued `v` with `|v| < 2^53 - 2^28`
/// (`q * p` is an exact binary64 integer for all primes `p < 2^26` and all
/// `Plan`-bounded `v`).
#[inline(always)]
fn reduce_with_fma<const FMA: bool>(v: f64, p: f64, pinv: f64) -> f64 {
    let (q, r) = if FMA {
        let q = (v * pinv).round_ties_even();
        (q, (-q).mul_add(p, v))
    } else {
        let q = (v * pinv + ROUND_SHIFT) - ROUND_SHIFT;
        (q, v - q * p)
    };
    let _ = q;
    let half = 0.5 * p;
    let r = if r > half { r - p } else { r };
    if r < -half { r + p } else { r }
}

/// Symmetric residue of an exact integer-valued `v` with `|v| < 2^53`.
#[inline(always)]
fn reduce(v: f64, p: f64, pinv: f64) -> f64 {
    reduce_with_fma::<NATIVE_FMA>(v, p, pinv)
}

/// In-place [`reduce`] over a contiguous slice, using AVX2+FMA on x86_64 when available.
fn reduce_slice(values: &mut [f64], p: f64, pinv: f64) {
    #[inline(always)]
    fn body<const FMA: bool>(values: &mut [f64], p: f64, pinv: f64) {
        for v in values.iter_mut() {
            *v = reduce_with_fma::<FMA>(*v, p, pinv);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        #[target_feature(enable = "avx512f")]
        unsafe fn wide512(values: &mut [f64], p: f64, pinv: f64) {
            use std::arch::x86_64::{
                _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
                _mm512_cmp_pd_mask, _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_mask_add_pd,
                _mm512_mask_sub_pd, _mm512_mul_pd, _mm512_roundscale_pd, _mm512_set1_pd,
                _mm512_storeu_pd,
            };
            let vp = _mm512_set1_pd(p);
            let vpinv = _mm512_set1_pd(pinv);
            let vhalf = _mm512_set1_pd(0.5 * p);
            let vnhalf = _mm512_set1_pd(-0.5 * p);
            let mut ptr = values.as_mut_ptr();
            let mut rem = values.len();
            while rem >= 8 {
                let v = unsafe { _mm512_loadu_pd(ptr) };
                let q = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm512_mul_pd(v, vpinv),
                );
                let r = _mm512_fnmadd_pd(q, vp, v);
                let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(r, vhalf);
                let r = _mm512_mask_sub_pd(r, gt, r, vp);
                let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, vnhalf);
                let r = _mm512_mask_add_pd(r, lt, r, vp);
                unsafe { _mm512_storeu_pd(ptr, r) };
                ptr = unsafe { ptr.add(8) };
                rem -= 8;
            }
            for i in 0..rem {
                unsafe {
                    let v = ptr.add(i);
                    *v = reduce_with_fma::<true>(*v, p, pinv);
                }
            }
        }
        // SAFETY: CPU supports AVX-512F.
        return unsafe { wide512(values, p, pinv) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(values: &mut [f64], p: f64, pinv: f64) {
            use std::arch::x86_64::{
                _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
                _mm256_add_pd, _mm256_and_pd, _mm256_cmp_pd, _mm256_fnmadd_pd, _mm256_loadu_pd,
                _mm256_mul_pd, _mm256_round_pd, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
            };
            let vp = _mm256_set1_pd(p);
            let vpinv = _mm256_set1_pd(pinv);
            let vhalf = _mm256_set1_pd(0.5 * p);
            let vnhalf = _mm256_set1_pd(-0.5 * p);
            let mut ptr = values.as_mut_ptr();
            let mut rem = values.len();
            while rem >= 4 {
                let v = unsafe { _mm256_loadu_pd(ptr) };
                let q = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_pd(v, vpinv),
                );
                let r = _mm256_fnmadd_pd(q, vp, v);
                let gt = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(r, vhalf), vp);
                let lt = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(r, vnhalf), vp);
                let r = _mm256_add_pd(_mm256_sub_pd(r, gt), lt);
                unsafe { _mm256_storeu_pd(ptr, r) };
                ptr = unsafe { ptr.add(4) };
                rem -= 4;
            }
            for i in 0..rem {
                unsafe {
                    let v = ptr.add(i);
                    *v = reduce_with_fma::<true>(*v, p, pinv);
                }
            }
        }
        // SAFETY: CPU supports AVX2 and FMA.
        return unsafe { wide(values, p, pinv) };
    }
    body::<NATIVE_FMA>(values, p, pinv);
}

/// Vectorized `dst[i] = residue_product(a[i], b[i], p, pinv)`.
fn residue_product_slice(dst: &mut [f64], a: &[f64], b: &[f64], p: f64, pinv: f64) {
    #[inline(always)]
    fn body<const FMA: bool>(dst: &mut [f64], a: &[f64], b: &[f64], p: f64, pinv: f64) {
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            *d = residue_product_with_fma::<FMA>(x, y, p, pinv);
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        #[target_feature(enable = "avx512f")]
        unsafe fn wide512(dst: &mut [f64], a: &[f64], b: &[f64], p: f64, pinv: f64) {
            use std::arch::x86_64::{
                _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm512_fnmadd_pd, _mm512_loadu_pd,
                _mm512_mul_pd, _mm512_roundscale_pd, _mm512_set1_pd, _mm512_storeu_pd,
            };
            let n = dst.len().min(a.len()).min(b.len());
            let vp = _mm512_set1_pd(p);
            let vpinv = _mm512_set1_pd(pinv);
            let mut dp = dst.as_mut_ptr();
            let mut ap = a.as_ptr();
            let mut bp = b.as_ptr();
            let mut rem = n;
            while rem >= 8 {
                let vx = unsafe { _mm512_loadu_pd(ap) };
                let vy = unsafe { _mm512_loadu_pd(bp) };
                let v = _mm512_mul_pd(vx, vy);
                let q = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm512_mul_pd(v, vpinv),
                );
                let r = _mm512_fnmadd_pd(q, vp, v);
                unsafe { _mm512_storeu_pd(dp, r) };
                dp = unsafe { dp.add(8) };
                ap = unsafe { ap.add(8) };
                bp = unsafe { bp.add(8) };
                rem -= 8;
            }
            for i in 0..rem {
                unsafe {
                    *dp.add(i) = residue_product_with_fma::<true>(*ap.add(i), *bp.add(i), p, pinv);
                }
            }
        }
        // SAFETY: CPU supports AVX-512F.
        return unsafe { wide512(dst, a, b, p, pinv) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(dst: &mut [f64], a: &[f64], b: &[f64], p: f64, pinv: f64) {
            use std::arch::x86_64::{
                _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm256_fnmadd_pd, _mm256_loadu_pd,
                _mm256_mul_pd, _mm256_round_pd, _mm256_set1_pd, _mm256_storeu_pd,
            };
            let n = dst.len().min(a.len()).min(b.len());
            let vp = _mm256_set1_pd(p);
            let vpinv = _mm256_set1_pd(pinv);
            let mut dp = dst.as_mut_ptr();
            let mut ap = a.as_ptr();
            let mut bp = b.as_ptr();
            let mut rem = n;
            while rem >= 4 {
                let vx = unsafe { _mm256_loadu_pd(ap) };
                let vy = unsafe { _mm256_loadu_pd(bp) };
                let v = _mm256_mul_pd(vx, vy);
                let q = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_pd(v, vpinv),
                );
                let r = _mm256_fnmadd_pd(q, vp, v);
                unsafe { _mm256_storeu_pd(dp, r) };
                dp = unsafe { dp.add(4) };
                ap = unsafe { ap.add(4) };
                bp = unsafe { bp.add(4) };
                rem -= 4;
            }
            for i in 0..rem {
                unsafe {
                    *dp.add(i) = residue_product_with_fma::<true>(*ap.add(i), *bp.add(i), p, pinv);
                }
            }
        }
        // SAFETY: CPU supports AVX2 and FMA.
        return unsafe { wide(dst, a, b, p, pinv) };
    }
    body::<NATIVE_FMA>(dst, a, b, p, pinv);
}

/// Vectorized reduction of `src[..len]` into `dst[..len]` (`overwrite` or accumulate mod `p`).
fn reduce_to_i32(dst: &mut [i32], src: &[f64], p: f64, pinv: f64, overwrite: bool) {
    let n = dst.len().min(src.len());
    // SAFETY: `dst` has at least `n` initialized `i32` elements.
    unsafe { reduce_to_i32_raw(dst.as_mut_ptr(), &src[..n], p, pinv, overwrite) };
}

/// Raw-pointer vectorized reduction of `src` into `dst` (`overwrite` or accumulate mod `p`).
///
/// # Safety
/// `dst` must be valid for writes of `src.len()` `i32` elements; if `!overwrite`,
/// those elements must already be initialized.
unsafe fn reduce_to_i32_raw(dst: *mut i32, src: &[f64], p: f64, pinv: f64, overwrite: bool) {
    #[inline(always)]
    unsafe fn body<const FMA: bool>(dst: *mut i32, src: &[f64], p: f64, pinv: f64, overwrite: bool) {
        if overwrite {
            for (i, &v) in src.iter().enumerate() {
                unsafe { *dst.add(i) = reduce_with_fma::<FMA>(v, p, pinv) as i32 };
            }
        } else {
            let half = 0.5 * p;
            for (i, &v) in src.iter().enumerate() {
                let rv = reduce_with_fma::<FMA>(v, p, pinv);
                // Both `*dst.add(i)` and `rv` lie in `[-p/2, p/2]`, so their sum lies in `[-p, p]`.
                unsafe {
                    let s = *dst.add(i) as f64 + rv;
                    let s = if s > half { s - p } else { s };
                    let s = if s < -half { s + p } else { s };
                    *dst.add(i) = s as i32;
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        #[target_feature(enable = "avx512f")]
        unsafe fn wide512(dst: *mut i32, src: &[f64], p: f64, pinv: f64, overwrite: bool) {
            use std::arch::x86_64::{
                _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, __m256i,
                _mm256_loadu_si256, _mm256_storeu_si256, _mm512_add_pd, _mm512_cmp_pd_mask,
                _mm512_cvtepi32_pd, _mm512_cvttpd_epi32, _mm512_fnmadd_pd, _mm512_loadu_pd,
                _mm512_mask_add_pd, _mm512_mask_sub_pd, _mm512_mul_pd, _mm512_roundscale_pd,
                _mm512_set1_pd,
            };
            let vp = _mm512_set1_pd(p);
            let vpinv = _mm512_set1_pd(pinv);
            let vhalf = _mm512_set1_pd(0.5 * p);
            let vnhalf = _mm512_set1_pd(-0.5 * p);
            let mut dp = dst;
            let mut sp = src.as_ptr();
            let mut rem = src.len();
            if overwrite {
                while rem >= 8 {
                    let v = unsafe { _mm512_loadu_pd(sp) };
                    let q = _mm512_roundscale_pd::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm512_mul_pd(v, vpinv));
                    let r = _mm512_fnmadd_pd(q, vp, v);
                    let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(r, vhalf);
                    let r = _mm512_mask_sub_pd(r, gt, r, vp);
                    let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, vnhalf);
                    let r = _mm512_mask_add_pd(r, lt, r, vp);
                    let iv = _mm512_cvttpd_epi32(r);
                    unsafe { _mm256_storeu_si256(dp as *mut __m256i, iv) };
                    sp = unsafe { sp.add(8) };
                    dp = unsafe { dp.add(8) };
                    rem -= 8;
                }
                for i in 0..rem {
                    unsafe {
                        *dp.add(i) = reduce_with_fma::<true>(*sp.add(i), p, pinv) as i32;
                    }
                }
            } else {
                let half = 0.5 * p;
                while rem >= 8 {
                    let v = unsafe { _mm512_loadu_pd(sp) };
                    let q = _mm512_roundscale_pd::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm512_mul_pd(v, vpinv));
                    let r = _mm512_fnmadd_pd(q, vp, v);
                    let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(r, vhalf);
                    let r = _mm512_mask_sub_pd(r, gt, r, vp);
                    let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, vnhalf);
                    let r = _mm512_mask_add_pd(r, lt, r, vp);
                    let cur = _mm512_cvtepi32_pd(unsafe { _mm256_loadu_si256(dp as *const __m256i) });
                    let s = _mm512_add_pd(cur, r);
                    let sgt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(s, vhalf);
                    let s = _mm512_mask_sub_pd(s, sgt, s, vp);
                    let slt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(s, vnhalf);
                    let s = _mm512_mask_add_pd(s, slt, s, vp);
                    let iv = _mm512_cvttpd_epi32(s);
                    unsafe { _mm256_storeu_si256(dp as *mut __m256i, iv) };
                    sp = unsafe { sp.add(8) };
                    dp = unsafe { dp.add(8) };
                    rem -= 8;
                }
                for i in 0..rem {
                    unsafe {
                        let rv = reduce_with_fma::<true>(*sp.add(i), p, pinv);
                        let s = *dp.add(i) as f64 + rv;
                        let s = if s > half { s - p } else { s };
                        let s = if s < -half { s + p } else { s };
                        *dp.add(i) = s as i32;
                    }
                }
            }
        }
        // SAFETY: CPU supports AVX-512F and caller guarantees `dst` validity.
        return unsafe { wide512(dst, src, p, pinv, overwrite) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(dst: *mut i32, src: &[f64], p: f64, pinv: f64, overwrite: bool) {
            use std::arch::x86_64::*;
            let vp = _mm256_set1_pd(p);
            let vi = _mm256_set1_pd(pinv);
            let hi = _mm256_set1_pd(0.5 * p);
            let lo = _mm256_set1_pd(-0.5 * p);
            let mut i = 0;
            while i + 4 <= src.len() {
                // SAFETY: four source and destination entries remain. The
                // caller initialized the destination only for accumulation.
                let v = unsafe { _mm256_loadu_pd(src.as_ptr().add(i)) };
                let q = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_pd(v, vi),
                );
                let r = _mm256_fnmadd_pd(q, vp, v);
                let sub = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(r, hi), vp);
                let add = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(r, lo), vp);
                let mut s = _mm256_add_pd(_mm256_sub_pd(r, sub), add);
                let out = unsafe { dst.add(i).cast() };
                if !overwrite {
                    let old = _mm256_cvtepi32_pd(unsafe { _mm_loadu_si128(out) });
                    s = _mm256_add_pd(s, old);
                    let sub = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(s, hi), vp);
                    let add = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(s, lo), vp);
                    s = _mm256_add_pd(_mm256_sub_pd(s, sub), add);
                }
                unsafe { _mm_storeu_si128(out, _mm256_cvttpd_epi32(s)) };
                i += 4;
            }
            if i < src.len() {
                unsafe { body::<true>(dst.add(i), &src[i..], p, pinv, overwrite) };
            }
        }
        // SAFETY: CPU supports AVX2 and FMA and caller guarantees `dst` validity.
        return unsafe { wide(dst, src, p, pinv, overwrite) };
    }
    unsafe { body::<NATIVE_FMA>(dst, src, p, pinv, overwrite) };
}

/// Bits `[start, start + width)` of the little-endian integer `limbs`;
/// positions below zero read as zero bits.
#[inline]
fn bits_at(limbs: &[u64], start: i64, width: u32) -> u64 {
    if start + width as i64 <= 0 {
        return 0;
    }
    let pad = if start < 0 { (-start) as u32 } else { 0 };
    let s = start.max(0) as usize;
    let (li, off) = (s / 64, s % 64);
    let lo = limbs.get(li).copied().unwrap_or(0) as u128;
    let hi = limbs.get(li + 1).copied().unwrap_or(0) as u128;
    let x = (((hi << 64) | lo) >> off) as u64;
    let w = width - pad;
    (x & ((1u64 << w) - 1)) << pad
}

/// Balanced operands have |x*y/p| < p/4 < 2^24. Reciprocal/product
/// error is < 2^-28, below the 1/(2p) distance to a half-integer for odd p.
/// The rounded quotient is exact, so no re-centering is needed.
#[inline(always)]
fn residue_product_with_fma<const FMA: bool>(x: f64, y: f64, p: f64, pinv: f64) -> f64 {
    let v = x * y;
    if FMA {
        let q = (v * pinv).round_ties_even();
        (-q).mul_add(p, v)
    } else {
        let q = (v * pinv + ROUND_SHIFT) - ROUND_SHIFT;
        v - q * p
    }
}

#[inline(always)]
fn residue_product(x: f64, y: f64, p: f64, pinv: f64) -> f64 {
    residue_product_with_fma::<NATIVE_FMA>(x, y, p, pinv)
}

fn ceil_log2(x: usize) -> u32 {
    usize::BITS - x.saturating_sub(1).leading_zeros()
}

fn prime_bits(k: usize) -> u32 {
    // |residue| < 2^(bits-1); k·2^(2bits-2) must stay below 2^53.
    let bits = ((EXACT_BITS + 2.0 - ceil_log2(k.max(1)) as f64) / 2.0).floor() as u32;
    bits.clamp(MIN_PRIME_BITS, MAX_PRIME_BITS)
}

thread_local! {
    static SPLIT_HINT: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
    static BUFFERS: std::cell::RefCell<BufferPool> = const { std::cell::RefCell::new(BufferPool(Vec::new())) };
}

/// Buffers kept per thread (enough for one call's operands, scratch and
/// accumulator) and their per-thread entry cap. Bounded inversely with the
/// active thread count so 128-core MPI ranks stay under ~1 GiB total instead
/// of pinning 32 MiB × 128 = 4 GiB per rank.
const POOLED_BUFFERS: usize = 24;
const POOLED_ENTRIES_MAX: usize = 4 << 20;
const POOLED_ENTRIES_MIN: usize = 512 << 10;
const POOLED_PROCESS_ENTRIES: usize = 256 << 20;
/// Buffers above this size are not pooled: the very tall operands of
/// Schur-style products would otherwise pin hundreds of MiB per thread.
const POOLED_MAX_ENTRIES: usize = 4 << 20;

#[inline]
fn pooled_entries_cap() -> usize {
    let threads = crate::algebra::utils::active_pool_threads();
    (POOLED_PROCESS_ENTRIES / threads).clamp(POOLED_ENTRIES_MIN, POOLED_ENTRIES_MAX)
}
struct BufferPool(Vec<Vec<f64>>);

pub(super) const LARGE_POOL_MIN_BYTES: usize = 256 << 10;
pub(super) const LARGE_POOL_MAX_SINGLE_BYTES: usize = 1536 << 20;
/// Combined byte budget across BOTH large `prod` and `CachedResidues` scratch pools.
const LARGE_POOL_MAX_TOTAL_BYTES: usize = 3072 << 20;
const LARGE_PROD_MAX_SLOTS: usize = 16;
const LARGE_RESIDUE_MAX_SLOTS: usize = 32;

#[derive(Default)]
struct LargePools {
    prods: Vec<Vec<MaybeUninit<i32>>>,
    residues: Vec<CachedResidues>,
    total_bytes: usize,
}

impl LargePools {
    fn evict_smallest_any(&mut self) -> bool {
        let min_prod = self
            .prods
            .iter()
            .enumerate()
            .map(|(i, b)| (i, b.capacity().saturating_mul(std::mem::size_of::<i32>())))
            .min_by_key(|&(_, b)| b);
        let min_res = self
            .residues
            .iter()
            .enumerate()
            .map(|(i, r)| (i, r.capacity_bytes()))
            .min_by_key(|&(_, b)| b);
        match (min_prod, min_res) {
            (Some((pi, pb)), Some((ri, rb))) => {
                if pb <= rb {
                    self.prods.swap_remove(pi);
                    self.total_bytes = self.total_bytes.saturating_sub(pb);
                } else {
                    self.residues.swap_remove(ri);
                    self.total_bytes = self.total_bytes.saturating_sub(rb);
                }
                true
            }
            (Some((pi, pb)), None) => {
                self.prods.swap_remove(pi);
                self.total_bytes = self.total_bytes.saturating_sub(pb);
                true
            }
            (None, Some((ri, rb))) => {
                self.residues.swap_remove(ri);
                self.total_bytes = self.total_bytes.saturating_sub(rb);
                true
            }
            (None, None) => false,
        }
    }

    fn ensure_budget(&mut self, incoming_bytes: usize) -> bool {
        while self.total_bytes.saturating_add(incoming_bytes) > LARGE_POOL_MAX_TOTAL_BYTES {
            if !self.evict_smallest_any() {
                break;
            }
        }
        self.total_bytes.saturating_add(incoming_bytes) <= LARGE_POOL_MAX_TOTAL_BYTES
    }
}

static LARGE_POOL_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LARGE_POOLS: Mutex<LargePools> = Mutex::new(LargePools {
    prods: Vec::new(),
    residues: Vec::new(),
    total_bytes: 0,
});

/// RAII wrapper around a pooled `Vec<MaybeUninit<i32>>` product buffer.
struct ProdGuard(Vec<MaybeUninit<i32>>);

impl ProdGuard {
    /// View initialized entries as `&[i32]` after every slot has been written.
    #[inline]
    fn as_i32_slice(&self) -> &[i32] {
        // SAFETY: callers only invoke after writing all `self.0.len()` slots.
        unsafe { &*(self.0.as_slice() as *const [MaybeUninit<i32>] as *const [i32]) }
    }
}

impl std::ops::Deref for ProdGuard {
    type Target = [MaybeUninit<i32>];
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ProdGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ProdGuard {
    fn drop(&mut self) {
        release_prod_i32(std::mem::take(&mut self.0));
    }
}

/// Borrow or allocate an uninitialized `i32` product buffer of `len` entries,
/// reusing large (`>= 256 KiB`) buffers across sequential `gemm` calls to
/// eliminate hundreds of GiB/iter of `mmap`/page-fault/`munmap` churn.
fn take_prod_i32(len: usize) -> ProdGuard {
    let bytes = len.saturating_mul(std::mem::size_of::<i32>());
    let mut v = if bytes >= LARGE_POOL_MIN_BYTES {
        let mut pools = LARGE_POOLS.lock().unwrap();
        let best = pools
            .prods
            .iter()
            .enumerate()
            .filter(|(_, buf)| buf.capacity() >= len)
            .min_by_key(|(_, buf)| buf.capacity())
            .map(|(i, _)| i);
        match best {
            Some(i) => {
                let buf = pools.prods.swap_remove(i);
                let b = buf.capacity().saturating_mul(std::mem::size_of::<i32>());
                pools.total_bytes = pools.total_bytes.saturating_sub(b);
                LARGE_POOL_BYTES.store(pools.total_bytes, std::sync::atomic::Ordering::Relaxed);
                buf
            }
            None => {
                let cap = if bytes >= (32 << 20) && bytes <= LARGE_POOL_MAX_SINGLE_BYTES {
                    let max_entries = LARGE_POOL_MAX_SINGLE_BYTES / std::mem::size_of::<i32>();
                    len.saturating_add(len / 8).min(max_entries)
                } else {
                    len
                };
                Vec::with_capacity(cap)
            }
        }
    } else {
        Vec::with_capacity(len)
    };
    // SAFETY: `MaybeUninit<i32>` requires no initialization; capacity >= len.
    unsafe { v.set_len(len) };
    ProdGuard(v)
}

fn release_prod_i32(mut v: Vec<MaybeUninit<i32>>) {
    v.clear();
    let bytes = v.capacity().saturating_mul(std::mem::size_of::<i32>());
    if bytes < LARGE_POOL_MIN_BYTES || bytes > LARGE_POOL_MAX_SINGLE_BYTES {
        return;
    }
    let mut pools = LARGE_POOLS.lock().unwrap();
    if pools.prods.len() >= LARGE_PROD_MAX_SLOTS {
        if let Some((min_i, min_cap)) = pools
            .prods
            .iter()
            .enumerate()
            .map(|(i, b)| (i, b.capacity()))
            .min_by_key(|&(_, c)| c)
        {
            if v.capacity() <= min_cap {
                return;
            }
            let evicted = pools.prods.swap_remove(min_i);
            let eb = evicted.capacity().saturating_mul(std::mem::size_of::<i32>());
            pools.total_bytes = pools.total_bytes.saturating_sub(eb);
        }
    }
    if pools.ensure_budget(bytes) {
        pools.prods.push(v);
        pools.total_bytes = pools.total_bytes.saturating_add(bytes);
    }
    LARGE_POOL_BYTES.store(pools.total_bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Borrow a pooled [`CachedResidues`] buffer matching `bits <= 24` with at
/// least `len` entries of capacity, or `None` if no large pooled buffer fits.
fn take_cached_residues(bits: u32, len: usize) -> Option<CachedResidues> {
    let unit = if bits <= 24 { 3usize } else { 4usize };
    if len.saturating_mul(unit) < LARGE_POOL_MIN_BYTES {
        return None;
    }
    let want_narrow = bits <= 24;
    let mut pools = LARGE_POOLS.lock().unwrap();
    let best = pools
        .residues
        .iter()
        .enumerate()
        .filter(|(_, r)| r.is_narrow() == want_narrow && r.capacity_entries() >= len)
        .min_by_key(|(_, r)| r.capacity_entries())
        .map(|(i, _)| i)?;
    let res = pools.residues.swap_remove(best);
    let b = res.capacity_bytes();
    pools.total_bytes = pools.total_bytes.saturating_sub(b);
    LARGE_POOL_BYTES.store(pools.total_bytes, std::sync::atomic::Ordering::Relaxed);
    Some(res)
}

/// Return a transient [`CachedResidues`] buffer to the combined large-buffer
/// pool for reuse by subsequent RNS GEMM calls in the same iteration.
fn release_cached_residues(mut res: CachedResidues) {
    res.clear_for_reuse();
    let bytes = res.capacity_bytes();
    if bytes < LARGE_POOL_MIN_BYTES || bytes > LARGE_POOL_MAX_SINGLE_BYTES {
        return;
    }
    let mut pools = LARGE_POOLS.lock().unwrap();
    if pools.residues.len() >= LARGE_RESIDUE_MAX_SLOTS {
        if let Some((min_i, min_b)) = pools
            .residues
            .iter()
            .enumerate()
            .map(|(i, r)| (i, r.capacity_bytes()))
            .min_by_key(|&(_, b)| b)
        {
            if bytes <= min_b {
                return;
            }
            let evicted = pools.residues.swap_remove(min_i);
            let eb = evicted.capacity_bytes();
            pools.total_bytes = pools.total_bytes.saturating_sub(eb);
        }
    }
    if pools.ensure_budget(bytes) {
        pools.residues.push(res);
        pools.total_bytes = pools.total_bytes.saturating_add(bytes);
    }
    LARGE_POOL_BYTES.store(pools.total_bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Release all thread-local RNS buffers on the calling thread, plus the
/// combined large-GEMM scratch pool when non-empty.
pub(crate) fn trim_buffers() {
    BUFFERS.with(|b| {
        if let Ok(mut pool) = b.try_borrow_mut() {
            pool.0.clear();
            pool.0.shrink_to_fit();
        }
    });
    microgemm::trim_pack_buf();
    if LARGE_POOL_BYTES.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        let mut pools = LARGE_POOLS.lock().unwrap_or_else(|e| e.into_inner());
        pools.prods.clear();
        pools.residues.clear();
        pools.total_bytes = 0;
        LARGE_POOL_BYTES.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Ensure `v` has length `len`, pulling a pooled buffer on growth instead of
/// hitting the system allocator with a cold `Vec::new().resize(...)`.
#[inline]
fn ensure_scratch(v: &mut Vec<f64>, len: usize) {
    if v.capacity() < len {
        let old = std::mem::replace(v, take_scratch(len));
        release_buffer(old);
    } else {
        v.resize(len, 0.0);
    }
}

/// A zeroed buffer of `len` entries, reusing one this thread released.
/// Kernel calls repeat with the same shapes every iteration; reuse avoids
/// fresh large allocations (page faults, `mmap`/`munmap`) that stop a
/// block's kernels scaling across threads. Contents never carry over.
fn take_buffer(len: usize) -> Vec<f64> {
    let mut v = pooled_buffer(len);
    if v.capacity() < len {
        // A fresh zeroed allocation: large ones map zero pages instead of
        // being filled on this thread.
        return vec![0.0; len];
    }
    v.clear();
    v.resize(len, 0.0);
    v
}

/// [`take_buffer`] for scratch whose every entry is written before it is
/// read: a reused buffer keeps its old entries instead of being zeroed again.
fn take_scratch(len: usize) -> Vec<f64> {
    let mut v = pooled_buffer(len);
    if v.capacity() < len {
        // Growth would copy the stale entries (see `take_buffer`).
        return vec![0.0; len];
    }
    v.resize(len, 0.0);
    v
}

/// [`take_buffer`] zeroed over `split`'s ways: the fill (or a fresh
/// buffer's first touch, or glibc's clearing of reused heap) is otherwise
/// a serial pass of the caller. A `scratch` caller writes every entry
/// before reading it, so a reused buffer that fits keeps its entries
/// ([`take_scratch`]).
fn take_zeroed(len: usize, split: &Split<'_>, scratch: bool) -> Vec<f64> {
    let ways = split_ways(split).min(len / ZERO_PER_WAY);
    if ways <= 1 {
        return if scratch { take_scratch(len) } else { take_buffer(len) };
    }
    let mut v = pooled_buffer(len);
    if v.capacity() < len {
        v = Vec::with_capacity(len);
    } else if scratch {
        v.resize(len, 0.0);
        return v;
    }
    let base = SendValues(v.as_mut_ptr());
    run_ways(split, ways, |w| {
        let (a, b) = (w * len / ways, (w + 1) * len / ways);
        // SAFETY: way w alone writes entries a..b of the capacity.
        unsafe { std::ptr::write_bytes(base.get().add(a), 0, b - a) };
    });
    // SAFETY: every entry was zeroed above.
    unsafe { v.set_len(len) };
    v
}

/// Entries one way zeroes, at least.
const ZERO_PER_WAY: usize = 1 << 17;

fn pooled_buffer(len: usize) -> Vec<f64> {
    if len == 0 {
        return Vec::new();
    }
    BUFFERS
        .with(|b| {
            let mut pool = b.borrow_mut();
            let b = &mut pool.0;
            // Smallest buffer that fits; never evict smaller reusable buffers.
            let i = b
                .iter()
                .enumerate()
                .filter(|(_, v)| v.capacity() >= len)
                .min_by_key(|(_, v)| v.capacity())
                .map(|(i, _)| i)?;
            Some(b.swap_remove(i))
        })
        .unwrap_or_default()
}

fn release_buffer(v: Vec<f64>) {
    let cap = v.capacity();
    let limit = pooled_entries_cap();
    if cap == 0 || cap > POOLED_MAX_ENTRIES || cap > limit {
        return;
    }
    BUFFERS.with(|b| {
        let mut pool = b.borrow_mut();
        let b = &mut pool.0;
        let mut held: usize = b.iter().map(Vec::capacity).sum();
        if b.len() >= POOLED_BUFFERS {
            // Never let tiny buffers permanently starve larger working buffers.
            if let Some((min_i, min_cap)) = b
                .iter()
                .enumerate()
                .map(|(i, buf)| (i, buf.capacity()))
                .min_by_key(|&(_, c)| c)
            {
                if cap <= min_cap {
                    return;
                }
                held -= min_cap;
                b.swap_remove(min_i);
            }
        }
        while held + cap > limit {
            let Some((min_i, min_cap)) = b
                .iter()
                .enumerate()
                .map(|(i, buf)| (i, buf.capacity()))
                .min_by_key(|&(_, c)| c)
            else {
                break;
            };
            if min_cap >= cap {
                return;
            }
            held -= min_cap;
            b.swap_remove(min_i);
        }
        if b.len() < POOLED_BUFFERS && held + cap <= limit {
            b.push(v);
        }
    });
}

/// Ways granted to a block of measured `cost` when the pool's fair share is
/// `share` (SDPB-style measured load balancing).
pub(crate) fn measured_ways(cost: f64, share: f64) -> usize {
    ((cost / share).floor() as usize).clamp(1, MAX_WAYS)
}

/// Most ways one block's residue products are split into.
pub(crate) const MAX_WAYS: usize = 32;

/// Work each extra way adds to its block (joins, thinner panels, per-way CRT).
const WAY_OVERHEAD: f64 = 0.03;

/// Ways per block for one parallel phase of `costs` on `workers`: every
/// block splits into pieces no larger than a common grain, the grain chosen
/// among `total / (workers·k)`, k = 1..=[`MAX_WAYS`], by the
/// longest-processing-time makespan of the pieces, each extra way charged
/// [`WAY_OVERHEAD`] of its block. Granting ways only above the fair share
/// ([`measured_ways`]) kept 72 equal cones on 64 workers at one way each:
/// two waves, the second with 8 cones and 56 idle workers. Planned cone-lane
/// ways cut Λ35-rs's cone W-product phases (combined RHS 0.115 → 0.075 s,
/// step lengths 0.095 → 0.085 s at 64 threads; 2.940 → 2.867 s/it, ABBA
/// 2026-10-11, mixed unchanged); the condensed
/// KKT's own phases measured slower with them and keep `measured_ways`.
/// Splits are exact (residue products round once), so the plan changes
/// timing only.
pub(crate) fn planned_ways(costs: &[f64], workers: usize) -> Vec<usize> {
    let ones = vec![1; costs.len()];
    let total: f64 = costs.iter().sum();
    if workers <= 1 || !(total > 0.0) || !total.is_finite() || costs.iter().any(|c| *c < 0.0) {
        return ones;
    }
    let pieces = |ways: &[usize]| -> f64 {
        let mut all: Vec<f64> = Vec::with_capacity(ways.iter().sum());
        for (&c, &w) in costs.iter().zip(ways) {
            let piece = c / w as f64 * (1.0 + WAY_OVERHEAD * (w - 1) as f64);
            all.extend(std::iter::repeat(piece).take(w));
        }
        lpt_makespan_f64(&mut all, workers)
    };
    let mut best = (pieces(&ones), ones);
    for k in 1..=8 {
        let grain = total / (workers * k) as f64;
        let ways: Vec<usize> = costs
            .iter()
            .map(|&c| ((c / grain).ceil() as usize).clamp(1, MAX_WAYS))
            .collect();
        let makespan = pieces(&ways);
        if makespan < best.0 {
            best = (makespan, ways);
        }
    }
    best.1
}

/// Longest-processing-time makespan of `loads` on `workers` identical
/// workers (sorts `loads`).
fn lpt_makespan_f64(loads: &mut [f64], workers: usize) -> f64 {
    loads.sort_unstable_by(|a, b| b.total_cmp(a));
    let workers = workers.max(1);
    if loads.len() <= workers {
        return loads.first().copied().unwrap_or(0.0);
    }
    // Min-heap of worker loads, as ordered bits of the nonnegative values.
    let mut busy: std::collections::BinaryHeap<std::cmp::Reverse<u64>> =
        (0..workers).map(|_| std::cmp::Reverse(0f64.to_bits())).collect();
    let mut makespan = 0f64;
    for &load in loads.iter() {
        let std::cmp::Reverse(bits) = busy.pop().unwrap();
        let next = f64::from_bits(bits) + load;
        makespan = makespan.max(next);
        busy.push(std::cmp::Reverse(next.to_bits()));
    }
    makespan
}

/// Run `f` with this thread's residue products split into `ways`
/// on the ambient pool. Callers give extra ways only to blocks whose
/// measured cost exceeds a worker's fair share (SDPB-style worst-fit), so
/// light blocks stay serial and cache use stays bounded.
pub(crate) fn with_split_hint<R>(ways: usize, f: impl FnOnce() -> R) -> R {
    struct Guard(usize);
    impl Drop for Guard {
        fn drop(&mut self) {
            SPLIT_HINT.with(|c| c.set(self.0));
        }
    }
    let _guard = Guard(SPLIT_HINT.with(|c| c.replace(ways.max(1))));
    f()
}

/// Ways granted to this thread's current block ([`with_split_hint`]).
pub(crate) fn split_hint() -> usize {
    SPLIT_HINT.with(|c| c.get())
}

/// How one product is split. A top-level call (not on a rayon worker) with a
/// pool splits across all primes. A call already running as a pool task is
/// one of many concurrent block tasks: it stays serial unless its caller
/// granted it extra ways (`with_split_hint`), splitting across primes for
/// every call interleaves unrelated products and was measured to slow wide
/// pools.
enum Split<'a> {
    Pool(&'a rayon::ThreadPool),
    Ways(usize),
    Serial,
}

/// Granted ways are capped so that each prime group carries at least
/// `WAY_WORK` residue multiply-adds (`work` counts them over all primes):
/// splitting a small product only adds CRT accumulators to merge.
fn split_plan(pool: Option<&rayon::ThreadPool>, work: u128) -> Split<'_> {
    if let Some(p) =
        pool.filter(|p| p.current_num_threads() > 1 && rayon::current_thread_index().is_none())
    {
        return Split::Pool(p);
    }
    let ways = SPLIT_HINT.with(|c| c.get()).min((work / way_work()).min(usize::MAX as u128) as usize);
    if ways > 1 && rayon::current_thread_index().is_some() {
        Split::Ways(ways)
    } else {
        Split::Serial
    }
}

/// Residue multiply-adds one extra way must carry.
const WAY_WORK: u128 = 1 << 18;

fn way_work() -> u128 {
    WAY_WORK
}

/// Exact product of integer-valued f64 matrices whose partial sums stay below
/// 2^53 (every caller checks that bound): `c = op(a)·op(b)` with `ldc`. Any
/// summation order gives the same integers, so any GEMM kernel is exact here.
#[allow(clippy::too_many_arguments)]
fn int_gemm(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    local_gemm(ta, tb, m, n, k, a, lda, b, ldb, c, ldc, false);
}

/// `c += op(a)·op(b)` under the same exactness bound as [`int_gemm`].
#[allow(clippy::too_many_arguments)]
fn int_gemm_acc(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    local_gemm(ta, tb, m, n, k, a, lda, b, ldb, c, ldc, true);
}

/// Residue products go through the lock-free pure-Rust SIMD microkernel on
/// Linux/OpenBLAS (where concurrent single-threaded `dgemm` calls contend on
/// OpenBLAS's global buffer lock) and for small shapes on macOS/Accelerate.
/// `SDPX_INT_GEMM=blas|rust` overrides the choice.
fn use_rust_int_gemm(m: usize, n: usize, k: usize) -> bool {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    if let Some(choice) = *OVERRIDE.get_or_init(|| match std::env::var("SDPX_INT_GEMM").as_deref() {
        Ok("rust") => Some(true),
        Ok("blas") => Some(false),
        _ => None,
    }) {
        return choice;
    }
    if !cfg!(target_os = "macos") {
        true
    } else {
        m.saturating_mul(n).saturating_mul(k) <= 64 * 64 * 64
    }
}

/// Column-major `c = op(a)·op(b)` (or `c +=` when `accumulate`) on the
/// calling thread. Every product and partial sum is an exact integer below
/// 2^53, so the result does not depend on the kernel's summation order.
#[allow(clippy::too_many_arguments)]
fn local_gemm(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    accumulate: bool,
) {
    let (ta, tb) = (ta.to_ascii_uppercase(), tb.to_ascii_uppercase());
    assert!(matches!(ta, b'N' | b'T') && matches!(tb, b'N' | b'T'));
    assert!(lda >= if ta == b'N' { m } else { k });
    assert!(ldb >= if tb == b'N' { k } else { n });
    assert!(ldc >= m);
    let a_end = if ta == b'N' {
        (m - 1) + (k.max(1) - 1) * lda
    } else {
        (k.max(1) - 1) + (m - 1) * lda
    };
    let b_end = if tb == b'N' {
        (k.max(1) - 1) + (n - 1) * ldb
    } else {
        (n - 1) + (k.max(1) - 1) * ldb
    };
    assert!(k == 0 || (a_end < a.len() && b_end < b.len()));
    assert!((m - 1) + (n - 1) * ldc < c.len());
    if k == 0 {
        if !accumulate {
            for col in c.chunks_mut(ldc.max(1)).take(n) {
                col[..m].fill(0.0);
            }
        }
        return;
    }
    if use_rust_int_gemm(m, n, k) {
        microgemm::gemm_f64(ta, tb, m, n, k, a, lda, b, ldb, c, ldc, accumulate);
        return;
    }
    // Linked BLAS (Accelerate, OpenBLAS, MKL): every per-prime product is an
    // exact integer GEMM, so provider summation order cannot change the bits.
    // SAFETY: the asserts bound every strided access of the three operands.
    unsafe {
        blas::dgemm(
            ta,
            tb,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a,
            lda as i32,
            b,
            ldb as i32,
            if accumulate { 1.0 } else { 0.0 },
            c,
            ldc as i32,
        );
    }
}

fn split_ways(split: &Split<'_>) -> usize {
    match split {
        Split::Serial => 1,
        Split::Ways(w) => *w,
        Split::Pool(p) => p.current_num_threads(),
    }
}

/// Threads that run `split`'s ways (a hinted split may grant more ways).
fn split_threads(split: &Split<'_>) -> usize {
    match split {
        Split::Pool(p) => p.current_num_threads(),
        Split::Ways(w) => (*w).min(rayon::current_num_threads()),
        Split::Serial => 1,
    }
}

#[inline(never)]
fn run_ways_dyn(split: &Split<'_>, ways: usize, f: &(dyn Fn(usize) + Sync + Send)) {
    if ways <= 1 {
        (0..ways.max(1)).for_each(f);
        return;
    }
    match split {
        Split::Pool(p) => p.install(|| (0..ways).into_par_iter().for_each(f)),
        Split::Ways(_) if board::offered() => board::run(ways, f),
        _ => (0..ways).into_par_iter().for_each(f),
    }
}

/// Run `f(0..ways)` on the calling thread, the current pool (`Ways`) or the
/// given pool (`Pool`).
#[inline(always)]
fn run_ways(split: &Split<'_>, ways: usize, f: impl Fn(usize) + Sync + Send) {
    run_ways_dyn(split, ways, &f);
}

/// `f(i, chunk)` over the `len`-element chunks of `out` (the last may be
/// shorter), as [`run_ways`] runs ways: a granted split under a board offer
/// posts its chunks, since a cone queue's idle helpers take board items but
/// never steal a Rayon split. Who runs a chunk never changes it.
#[inline(always)]
fn ways_chunks<E: Send>(
    split: &Split<'_>,
    out: &mut [E],
    len: usize,
    f: impl Fn(usize, &mut [E]) + Sync + Send,
) {
    struct Base<E>(*mut E);
    // SAFETY: items write disjoint chunks of `out`.
    unsafe impl<E: Send> Sync for Base<E> {}
    unsafe impl<E: Send> Send for Base<E> {}
    let total = out.len();
    let count = total.div_ceil(len);
    if count == 0 {
        return;
    }
    let base = Base(out.as_mut_ptr());
    run_ways_dyn(split, count, &|i| {
        let (start, base) = (i * len, &base);
        let end = (start + len).min(total);
        // SAFETY: chunk i is [start, end), owned by item i alone.
        f(i, unsafe {
            std::slice::from_raw_parts_mut(base.0.add(start), end - start)
        });
    });
}

fn pow2_mod(e: u64, p: u64) -> u64 {
    let (mut base, mut e, mut acc) = (2 % p, e, 1 % p);
    while e > 0 {
        if e & 1 == 1 {
            acc = mulmod(acc, base, p);
        }
        base = mulmod(base, base, p);
        e >>= 1;
    }
    acc
}

/// Explicit column-major upper indices; full output uses the identity mapping.
fn selection(m: usize, n: usize, upper_only: bool) -> Vec<usize> {
    if upper_only {
        (0..n)
            .flat_map(|j| (0..(j + 1).min(m)).map(move |i| i + j * m))
            .collect()
    } else {
        Vec::new()
    }
}

#[derive(Clone, Copy)]
struct SendValues<T>(*mut T);
unsafe impl<T> Send for SendValues<T> {}
unsafe impl<T> Sync for SendValues<T> {}
impl<T> SendValues<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

mod congruence;
mod crt;
mod encode;
mod gemm;
pub(super) mod microgemm;
#[cfg(target_arch = "x86_64")]
mod paired;
mod panel;
pub(crate) mod tile_chol;

pub use encode::ResidueCache;
pub(super) use congruence::{congruence, diag_congruence, svec_quadratic, symmetric_bilinear};
pub(super) use gemm::{
    gemm, gemm_accum, gemm_blocks_upper, syr2k_upper, syrk_admissible, syrk_panels, syrk_rows_upper,
    syrk_rows_upper_packed_columns, SyrkAdmission,
};
pub(super) use panel::PanelResidues;

#[allow(unused_imports)]
use congruence::*;
#[allow(unused_imports)]
use crt::*;
#[allow(unused_imports)]
use encode::*;
#[allow(unused_imports)]
use gemm::*;

