//! Fixed precision, independently owned floating point values.

//!
//! MPFR descriptors exist only during calls. A value contains no pointers, so
//! Rust copies, moves and vector reallocations preserve independent ownership.
//! Arithmetic always specifies nearest, ties-to-even rounding. MPFR's exponent
//! range is used without changing its process/thread configuration.
#[cfg(feature = "serde")]
mod serialization;
use gmp_mpfr_sys::{gmp, mpfr};
use num_traits::{FloatConst, FromPrimitive, Num, NumAssign, One, ToPrimitive, Zero};
use std::{
    cmp::Ordering,
    ffi::{CStr, CString},
    fmt,
    mem::MaybeUninit,
    ops::*,
    str::FromStr,
};

mod precisions;
pub use precisions::FRONTEND_PRECISION_HELP;

mod dyadic;
pub use dyadic::{DyadicKind, DyadicView};
mod exact;
mod exactdot;

/// Release thread-local exact-dot scratch buffers on the calling thread.
pub fn trim_exactdot_scratch() {
    exactdot::trim_scratch();
}
/// Exact-integer reference conversions. Test-only oracle for the residue
/// kernels (see the module docs): not part of the production arithmetic.
#[cfg(test)]
mod integer;
pub use exact::Exact;
pub mod sampled_cert;
pub mod sdpxb;
pub mod sys;
mod wire;

/// Operations required by the solver, without Float's 64-bit integer_decode.
pub trait Scalar:
    'static
    + Send
    + Sync
    + Copy
    + Default
    + PartialOrd
    + NumAssign
    + Neg<Output = Self>
    + FromPrimitive
    + ToPrimitive
    + FloatConst
    + fmt::Display
    + fmt::LowerExp
    + fmt::Debug
{
    /// Exact value for bounded structural presolve; unsupported types retain rows.
    fn exact(&self) -> Option<Exact> {
        None
    }
    /// Image of the exact value in F_(2^31 - 1), for presolve rank proofs.
    fn mersenne31(&self) -> Option<u32> {
        self.exact().and_then(|v| v.modulo_mersenne31())
    }
    /// Decimal text matching Display without formatting flags. Backends may
    /// avoid the extra formatted String allocation when producing JSON strings.
    fn decimal_string(&self) -> String {
        self.to_string()
    }
    /// Write decimal text matching `decimal_string()` directly to `out`,
    /// avoiding intermediate `String` and MPFR heap allocations.
    fn write_decimal<W: std::io::Write + ?Sized>(&self, out: &mut W) -> std::io::Result<()> {
        out.write_all(self.decimal_string().as_bytes())
    }
    /// Compile-time precision in significant binary digits.
    const PRECISION_BITS: usize;
    /// MPFR storage at any width (64 bits included); `f64` is the only
    /// hardware type. Selects exact accumulation and MPFR kernels over
    /// binary64 BLAS paths.
    const IS_MPFR: bool = true;
    /// Number of significant binary digits in arithmetic.
    #[inline(always)]
    fn precision_bits() -> usize {
        Self::PRECISION_BITS
    }
    fn epsilon() -> Self;
    fn max_value() -> Self;
    fn min_value() -> Self;
    fn min_positive_value() -> Self;
    fn infinity() -> Self;
    fn neg_infinity() -> Self;
    fn nan() -> Self;
    /// Fixed-size canonical payload used by optional MPI state exchange.
    /// Unsupported scalar implementations return `None`/`0`/`false`.
    #[doc(hidden)]
    fn wire_size() -> Option<usize> {
        None
    }
    #[doc(hidden)]
    fn wire_tag() -> u64 {
        0
    }
    #[doc(hidden)]
    fn write_wire(self, _out: &mut [u8]) -> bool {
        false
    }
    #[doc(hidden)]
    fn read_wire(_bytes: &[u8]) -> Option<Self> {
        None
    }
    /// Decompose a finite scalar into exact binary dyadic form
    /// `(negative, limbs_le, exp2)` representing `± (Σ limbs[i] · 2^{64i}) · 2^{exp2}`
    /// (with `limbs` empty for zero). Returns `None` for non-finite values.
    #[doc(hidden)]
    fn into_dyadic(self) -> Option<(bool, Vec<u64>, i64)> {
        None
    }
    /// Reconstruct a scalar from exact binary dyadic form `(negative, limbs_le, exp2)`
    /// with a single round-to-nearest-even at `Self`'s precision (bit-exact on widening).
    /// Returns `None` if the rounded result overflows to non-finite.
    #[doc(hidden)]
    fn from_dyadic(_negative: bool, _limbs: &[u64], _exp2: i64) -> Option<Self> {
        None
    }
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn cbrt(self) -> Self;
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// Accumulate products in iterator order, rounding each FMA at this precision.
    /// The default folds `mul_add`; exactly accumulated types return the exact
    /// sum rounded once and may read the (cloneable) terms twice.
    fn dot_fma<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        pairs
            .into_iter()
            .fold(Self::zero(), |acc, (x, y)| x.mul_add(*y, acc))
    }
    /// Exact single-rounded triple product `a * b * c` (used on boundary fallbacks).
    fn exact_mul3(a: Self, b: Self, c: Self) -> Self {
        (a * b) * c
    }
    /// Exact single-rounded four-factor product `a * b * c * d * 2^shift`.
    fn exact_mul4_shifted(a: Self, b: Self, c: Self, d: Self, shift: i64) -> Self {
        ((a * b) * (c * d)).scale_pow2(shift)
    }
    /// Exact single-rounded `0.5 * (wp * wq * (a1 * b1 + a2 * b2)) * 2^shift`.
    fn exact_half_sum_mul4_shifted(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        a2: Self,
        b2: Self,
        shift: i64,
    ) -> Self {
        Self::exact_half_sum_mul4_shifted2(wp, wq, a1, b1, shift, a2, b2, shift)
    }
    /// Exact single-rounded `0.5 * (wp * wq * a1 * b1 * 2^s1 + wp * wq * a2 * b2 * 2^s2)`.
    fn exact_half_sum_mul4_shifted2(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        s1: i64,
        a2: Self,
        b2: Self,
        s2: i64,
    ) -> Self {
        let t1 = Self::exact_mul4_shifted(wp, wq, a1, b1, s1);
        let t2 = Self::exact_mul4_shifted(wp, wq, a2, b2, s2);
        (t1 + t2).scale_pow2(-1)
    }
    /// Exact shifted dot product `sum_k a[k] * b[k] = val * 2^shift`, avoiding
    /// intermediate or final exponent overflow/underflow.
    fn dot_slices_shifted_parts(a: &[Self], b: &[Self]) -> (Self, i64) {
        (Self::dot_slices(a, b), 0)
    }
    /// Exact shifted bilinear form `sum_{i,j} va[i] * u[i + j*n] * vc[j] = val * 2^shift`,
    /// rounded once with zero intermediate rounding or exponent overflow/underflow.
    fn exact_bilinear_shifted_parts(va: &[Self], u: &[Self], vc: &[Self]) -> (Self, i64) {
        let n = va.len();
        let mut acc = Self::zero();
        for j in 0..n {
            for i in 0..n {
                acc = va[i].mul_add(u[i + j * n] * vc[j], acc);
            }
        }
        (acc, 0)
    }
    /// (e.g. borrowed slice/range scans). Exactly accumulated types stream
    /// directly in O(1) auxiliary memory even across wide exponent spreads.
    fn dot_fma_repeatable<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        Self::dot_fma(pairs)
    }
    /// Accumulate two dot products sharing the left factor `a`:
    /// `(Σ a_i * b0_i, Σ a_i * b1_i)`. Bitwise identical to calling `dot_fma`
    /// twice, while reading each `a_i` once.
    fn dot_fma_pair<'a, I>(triples: I) -> (Self, Self)
    where
        I: IntoIterator<Item = (&'a Self, &'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        let it = triples.into_iter();
        let r0 = Self::dot_fma(it.clone().map(|(a, b0, _)| (a, b0)));
        let r1 = Self::dot_fma(it.map(|(a, _, b1)| (a, b1)));
        (r0, r1)
    }
    /// `dot_fma` over two equal-length slices. Same value; high-precision
    /// types can scan contiguous operands without collecting the terms.
    fn dot_slices(a: &[Self], b: &[Self]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        Self::dot_fma(a.iter().zip(b))
    }
    /// `dot_slices` whose exactly accumulated types may split the work into
    /// `chunks` pieces run by `par_for(chunks, f)` (which calls `f(k)` once
    /// for every `k < chunks`, possibly concurrently). Same value.
    /// Panics if `par_for` omits a chunk.
    fn dot_slices_chunked(
        a: &[Self],
        b: &[Self],
        _chunks: usize,
        _par_for: &dyn Fn(usize, &(dyn Fn(usize) + Sync)),
    ) -> Self {
        Self::dot_slices(a, b)
    }
    /// Binary exponent of a finite nonzero value, in the units of the
    /// `bounds` of [`Scalar::dot_outputs_chunked`]; `None` for zero,
    /// non-finite values and types without exactly accumulated products.
    #[doc(hidden)]
    fn product_exponent(&self) -> Option<i64> {
        None
    }
    /// Sums of `outputs` dot products whose terms arrive in chunks:
    /// `terms(c)` yields `(output, a, b)` for chunk `c < chunks`, and
    /// `par_for(chunks, f)` may run the chunks concurrently. Exactly
    /// accumulated types return each output's exact sum rounded once, the
    /// value of `dot_fma` over its terms in any order. `None` marks an output
    /// left to the caller: always here, and where the exact path declines.
    /// `bounds[k]`, if given, is a range holding `a.product_exponent() +
    /// b.product_exponent()` for every finite nonzero term of output k; it
    /// spares exactly accumulated types a pass over the terms. A term outside
    /// it costs that pass again, never the value.
    fn dot_outputs_chunked<'a, I>(
        outputs: usize,
        _chunks: usize,
        _bounds: Option<&[(i64, i64)]>,
        _terms: &(dyn Fn(usize) -> I + Sync),
        _par_for: &dyn Fn(usize, &(dyn Fn(usize) + Sync)),
    ) -> Vec<Option<Self>>
    where
        Self: 'a,
        I: Iterator<Item = (usize, &'a Self, &'a Self)>,
    {
        vec![None; outputs]
    }
    fn ln(self) -> Self;
    fn exp(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, other: Self) -> Self;
    fn acos(self) -> Self {
        let one = Self::one();
        let x = self.max(-one).min(one);
        ((one - x) * (one + x)).sqrt().atan2(x)
    }
    fn powi(self, n: i32) -> Self;
    fn powf(self, n: Self) -> Self;
    fn recip(self) -> Self {
        Self::one() / self
    }
    fn signum(self) -> Self;
    fn is_nan(self) -> bool;
    fn is_infinite(self) -> bool;
    fn is_finite(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    /// Exact multiplication by `2^shift` (exponent adjustment only).
    fn scale_pow2(self, shift: i64) -> Self;
    /// Decompose a finite value into `(m, e)` with `self ≈ m * 2^e` to 53-bit
    /// `f64` precision (`|m| ∈ [0.5, 1.0)` or `(0.0, 0)` for zero), without
    /// overflowing or underflowing `f64` at extreme exponents.
    fn frexp_f64(self) -> Option<(f64, i64)>;
}
/// Reconstruct a nonzero dyadic value `(-1)^negative * limbs * 2^exp2` into a
/// temporary MPFR accumulator with at least `min_prec` bits of precision, apply
/// `extract`, and clear the accumulator before returning.
fn with_dyadic_mpfr<R>(
    negative: bool,
    limbs: &[u64],
    exp2: i64,
    min_prec: usize,
    extract: impl FnOnce(&mpfr::mpfr_t) -> R,
) -> R {
    let prec = (limbs.len().saturating_mul(64)).max(min_prec);
    unsafe {
        let mut tmp = MaybeUninit::uninit();
        mpfr::init2(tmp.as_mut_ptr(), prec as _);
        let mut tmp = tmp.assume_init();
        mpfr::set_ui(&mut tmp, 0, ROUND);
        for &word in limbs.iter().rev() {
            mpfr::mul_2ui(&mut tmp, &tmp, 32, ROUND);
            mpfr::add_ui(&mut tmp, &tmp, (word >> 32) as _, ROUND);
            mpfr::mul_2ui(&mut tmp, &tmp, 32, ROUND);
            mpfr::add_ui(&mut tmp, &tmp, (word & 0xffff_ffff) as _, ROUND);
        }
        if negative {
            mpfr::neg(&mut tmp, &tmp, ROUND);
        }
        // Apply `exp2` in safe signed chunks without premature clamping so
        // values near MPFR's `emin` / `emax` reconstruct with exact exponents.
        let mut rem = exp2;
        let chunk: i64 = 1i64 << 29;
        while rem != 0 {
            let step = rem.clamp(-chunk, chunk);
            mpfr::mul_2si(&mut tmp, &tmp, step as _, ROUND);
            rem -= step;
            if mpfr::regular_p(&tmp) == 0 {
                break;
            }
        }
        let res = extract(&tmp);
        mpfr::clear(&mut tmp);
        res
    }
}

/// Round an exact unsigned multi-limb integer `(-1)^neg * limbs * 2^exp_sum`
/// once to IEEE-754 binary64 (round-to-nearest-even).
fn round_limbs_to_f64_i128(neg: bool, limbs: &[u64], exp_sum: i128) -> f64 {
    let Some(top_w) = (0..limbs.len()).rev().find(|&w| limbs[w] != 0) else {
        return if neg { -0.0 } else { 0.0 };
    };
    let msb = top_w * 64 + (63 - limbs[top_w].leading_zeros() as usize);
    let mut exp2 = exp_sum + msb as i128;
    if exp2 > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if exp2 < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }
    let lsb: i128 = if exp2 >= -1022 {
        msb as i128 - 52
    } else {
        -1074 - exp_sum
    };
    let mut sig: u64 = if lsb <= 0 {
        debug_assert!(msb < 53 && (-lsb) < 64);
        limbs[0] << ((-lsb) as u32)
    } else {
        let bit_idx = lsb as usize;
        let w = bit_idx / 64;
        let sh = bit_idx % 64;
        let lo = if w < limbs.len() { limbs[w] >> sh } else { 0 };
        let hi = if sh > 0 && w + 1 < limbs.len() {
            limbs[w + 1] << (64 - sh)
        } else {
            0
        };
        let mut s = (lo | hi) & ((1u64 << 53) - 1);
        let g_idx = bit_idx - 1;
        let gw = g_idx / 64;
        let gsh = g_idx % 64;
        let guard = gw < limbs.len() && ((limbs[gw] >> gsh) & 1) != 0;
        let mut sticky = false;
        for &word in &limbs[..gw.min(limbs.len())] {
            if word != 0 {
                sticky = true;
                break;
            }
        }
        if !sticky && gw < limbs.len() && gsh > 0 && (limbs[gw] & ((1u64 << gsh) - 1)) != 0 {
            sticky = true;
        }
        if guard && (sticky || (s & 1) != 0) {
            s += 1;
        }
        s
    };
    let bits = if exp2 >= -1022 {
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp2 += 1;
            if exp2 > 1023 {
                return if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }
        let raw_e = (exp2 + 1023) as u64;
        ((neg as u64) << 63) | (raw_e << 52) | (sig & ((1u64 << 52) - 1))
    } else {
        ((neg as u64) << 63) | sig
    };
    f64::from_bits(bits)
}

/// Exact product of up to 4 finite nonzero `f64` factors as `(neg, [u64; 4], exp_sum)`.
fn mul_f64_parts(factors: &[f64]) -> (bool, [u64; 4], i128) {
    let mut neg = false;
    let mut prod = [1u64, 0, 0, 0];
    let mut exp_sum: i128 = 0;
    for &v in factors {
        if v.is_sign_negative() {
            neg = !neg;
        }
        let bits = v.to_bits();
        let raw_e = ((bits >> 52) & 0x7ff) as i128;
        let frac = bits & ((1u64 << 52) - 1);
        let (m, e) = if raw_e == 0 {
            (frac, -1074)
        } else {
            ((1u64 << 52) | frac, raw_e - 1075)
        };
        exp_sum += e;
        let mut carry = 0u128;
        for limb in &mut prod {
            let p = (*limb as u128) * (m as u128) + carry;
            *limb = p as u64;
            carry = p >> 64;
        }
        debug_assert_eq!(carry, 0);
    }
    (neg, prod, exp_sum)
}

/// Correctly rounded (single IEEE-754 RNDN) product of up to 4 finite `f64`
/// factors scaled by `2^extra_shift`.
fn mul_f64_exact_shifted_i128(factors: &[f64], extra_shift: i128) -> f64 {
    let mut neg = false;
    let mut any_zero = false;
    for &v in factors {
        if !v.is_finite() {
            return factors.iter().copied().product();
        }
        if v.is_sign_negative() {
            neg = !neg;
        }
        if v == 0.0 {
            any_zero = true;
        }
    }
    if any_zero {
        return if neg { -0.0 } else { 0.0 };
    }
    let (neg, prod, exp_sum) = mul_f64_parts(factors);
    round_limbs_to_f64_i128(neg, &prod, exp_sum + extra_shift)
}

/// Correctly rounded (single IEEE-754 RNDN)
/// `0.5 * (wp * wq * a1 * b1 * 2^s1 + wp * wq * a2 * b2 * 2^s2)`.
#[allow(clippy::too_many_arguments)]
fn half_sum_mul4_f64_exact_shifted2(
    wp: f64,
    wq: f64,
    a1: f64,
    b1: f64,
    s1: i64,
    a2: f64,
    b2: f64,
    s2: i64,
) -> f64 {
    if ![wp, wq, a1, b1, a2, b2].iter().all(|v| v.is_finite()) {
        return ((wp * wq) * ((a1 * b1).scale_pow2(s1) + (a2 * b2).scale_pow2(s2))) * 0.5;
    }
    let z1 = wp == 0.0 || wq == 0.0 || a1 == 0.0 || b1 == 0.0;
    let z2 = wp == 0.0 || wq == 0.0 || a2 == 0.0 || b2 == 0.0;
    if z1 && z2 {
        return 0.0;
    }
    if z1 {
        return mul_f64_exact_shifted_i128(&[wp, wq, a2, b2], i128::from(s2) - 1);
    }
    if z2 {
        return mul_f64_exact_shifted_i128(&[wp, wq, a1, b1], i128::from(s1) - 1);
    }
    let (n1, p1, raw_e1) = mul_f64_parts(&[wp, wq, a1, b1]);
    let (n2, p2, raw_e2) = mul_f64_parts(&[wp, wq, a2, b2]);
    let e1 = raw_e1 + i128::from(s1) - 1;
    let e2 = raw_e2 + i128::from(s2) - 1;
    let msb_of = |p: &[u64; 4]| -> i128 {
        let tw = (0..4).rev().find(|&w| p[w] != 0).unwrap();
        (tw * 64 + (63 - p[tw].leading_zeros() as usize)) as i128
    };
    let (m1, m2) = (e1 + msb_of(&p1), e2 + msb_of(&p2));
    let ((hn, hp, he, hm), (ln, lp, le, lm)) = if m1 >= m2 {
        ((n1, p1, e1, m1), (n2, p2, e2, m2))
    } else {
        ((n2, p2, e2, m2), (n1, p1, e1, m1))
    };
    let gap = hm - lm;
    if gap >= 300 {
        // Shift `hp` left so its MSB sits at >= bit 56 (strictly above the
        // 53-bit binary64 significand + guard bit even for 1-bit subnormal
        // products like `h^4`), then place the lower term's sticky bit at bit 0.
        let hp_msb = msb_of(&hp) as usize;
        let pad = 56usize.saturating_sub(hp_msb).max(2);
        let mut wide = [0u64; 5];
        let mut prev = 0u64;
        for i in 0..4 {
            wide[i] = (hp[i] << pad) | prev;
            prev = hp[i] >> (64 - pad);
        }
        wide[4] = prev;
        if hn == ln {
            wide[0] |= 1;
        } else {
            let mut borrow = 1u128;
            for slot in &mut wide {
                let cur = *slot as u128;
                if cur >= borrow {
                    *slot = (cur - borrow) as u64;
                    break;
                } else {
                    *slot = ((1u128 << 64) + cur - borrow) as u64;
                    borrow = 1;
                }
            }
        }
        return round_limbs_to_f64_i128(hn, &wide, he - pad as i128);
    }
    let base_e = he.min(le);
    let place = |p: &[u64; 4], sh_bits: usize| -> [u64; 13] {
        let mut out = [0u64; 13];
        let w = sh_bits / 64;
        let s = sh_bits % 64;
        let mut prev = 0u64;
        for i in 0..4 {
            if s == 0 {
                out[w + i] = p[i];
            } else {
                out[w + i] = (p[i] << s) | prev;
                prev = p[i] >> (64 - s);
            }
        }
        if s != 0 && prev != 0 {
            out[w + 4] = prev;
        }
        out
    };
    let a = place(&hp, (he - base_e) as usize);
    let b = place(&lp, (le - base_e) as usize);
    let mut res = [0u64; 13];
    let res_neg = if hn == ln {
        let mut carry = 0u128;
        for i in 0..13 {
            let s = (a[i] as u128) + (b[i] as u128) + carry;
            res[i] = s as u64;
            carry = s >> 64;
        }
        hn
    } else {
        let mut cmp = std::cmp::Ordering::Equal;
        for i in (0..13).rev() {
            if a[i] != b[i] {
                cmp = a[i].cmp(&b[i]);
                break;
            }
        }
        if cmp == std::cmp::Ordering::Equal {
            return 0.0;
        }
        let (big, small, neg) = if cmp == std::cmp::Ordering::Greater {
            (&a, &b, hn)
        } else {
            (&b, &a, ln)
        };
        let mut borrow = 0u128;
        for i in 0..13 {
            let bv = (small[i] as u128) + borrow;
            let av = big[i] as u128;
            if av >= bv {
                res[i] = (av - bv) as u64;
                borrow = 0;
            } else {
                res[i] = ((1u128 << 64) + av - bv) as u64;
                borrow = 1;
            }
        }
        neg
    };
    round_limbs_to_f64_i128(res_neg, &res, base_e)
}

/// Exact Kulisch dot product `sum_k a_k * b_k` over an iterator of finite
/// binary64 pairs, returned as `(val, shift)` when `allow_shift` is `true`
/// (returning `(exact_f64, 0)` when representable as a finite normal binary64,
/// or `(±1.0..±2.0, shift)` when overflowing or falling into subnormal range),
/// or single-rounded directly to binary64 when `allow_shift` is `false`.
fn exact_dot_f64_core<'a, I>(pairs: I, allow_shift: bool) -> (f64, i64)
where
    I: Iterator<Item = (&'a f64, &'a f64)> + Clone,
{
    const OFFSET_BITS: i32 = 2176; // 34 * 64, strictly above 2 * 1074 = 2148
    const WORDS: usize = 70; // 4480 bits covers [-2176, 2303] with headroom
    let mut pos = [0u128; WORDS];
    let mut neg = [0u128; WORDS];
    for (&x, &y) in pairs.clone() {
        if !x.is_finite() || !y.is_finite() {
            let fallback = pairs.fold(0.0f64, |acc, (&u, &v)| u.mul_add(v, acc));
            return (fallback, 0);
        }
        if x == 0.0 || y == 0.0 {
            continue;
        }
        let xb = x.to_bits();
        let yb = y.to_bits();
        let xe = ((xb >> 52) & 0x7ff) as i32;
        let ye = ((yb >> 52) & 0x7ff) as i32;
        let xf = xb & ((1u64 << 52) - 1);
        let yf = yb & ((1u64 << 52) - 1);
        let (xm, xexp) = if xe == 0 {
            (xf, -1074)
        } else {
            ((1u64 << 52) | xf, xe - 1075)
        };
        let (ym, yexp) = if ye == 0 {
            (yf, -1074)
        } else {
            ((1u64 << 52) | yf, ye - 1075)
        };
        let prod = (xm as u128) * (ym as u128);
        let bit_idx = (xexp + yexp + OFFSET_BITS) as usize;
        let w = bit_idx / 64;
        let sh = (bit_idx % 64) as u32;
        let dst = if x.is_sign_negative() != y.is_sign_negative() {
            &mut neg
        } else {
            &mut pos
        };
        if sh == 0 {
            dst[w] += prod & (u64::MAX as u128);
            dst[w + 1] += prod >> 64;
        } else {
            let lo = prod << sh;
            let hi = prod >> (128 - sh);
            dst[w] += lo & (u64::MAX as u128);
            dst[w + 1] += lo >> 64;
            dst[w + 2] += hi;
        }
    }
    let mut p = [0u64; WORDS];
    let mut n = [0u64; WORDS];
    let mut cp = 0u128;
    let mut cn = 0u128;
    for i in 0..WORDS {
        let sp = pos[i] + cp;
        p[i] = sp as u64;
        cp = sp >> 64;
        let sn = neg[i] + cn;
        n[i] = sn as u64;
        cn = sn >> 64;
    }
    let mut cmp = std::cmp::Ordering::Equal;
    for i in (0..WORDS).rev() {
        if p[i] != n[i] {
            cmp = p[i].cmp(&n[i]);
            break;
        }
    }
    if cmp == std::cmp::Ordering::Equal {
        return (0.0, 0);
    }
    let (big, small, is_neg) = if cmp == std::cmp::Ordering::Greater {
        (&p, &n, false)
    } else {
        (&n, &p, true)
    };
    let mut mag = [0u64; WORDS];
    let mut borrow = 0u128;
    for i in 0..WORDS {
        let bv = (small[i] as u128) + borrow;
        let av = big[i] as u128;
        if av >= bv {
            mag[i] = (av - bv) as u64;
            borrow = 0;
        } else {
            mag[i] = ((1u128 << 64) + av - bv) as u64;
            borrow = 1;
        }
    }
    let Some(top_w) = (0..WORDS).rev().find(|&w| mag[w] != 0) else {
        return (0.0, 0);
    };
    if !allow_shift {
        return (
            round_limbs_to_f64_i128(is_neg, &mag[..=top_w], -(OFFSET_BITS as i128)),
            0,
        );
    }
    let msb = top_w * 64 + (63 - mag[top_w].leading_zeros() as usize);
    let exp2 = (msb as i64) - (OFFSET_BITS as i64);
    if (-1022..=1023).contains(&exp2) {
        let val = round_limbs_to_f64_i128(is_neg, &mag[..=top_w], -(OFFSET_BITS as i128));
        if val.is_finite() {
            (val, 0)
        } else {
            // Rounded up from `2^1024 - eps` to `2^1024`: return exact shifted value.
            (if is_neg { -1.0 } else { 1.0 }, 1024)
        }
    } else {
        (
            round_limbs_to_f64_i128(
                is_neg,
                &mag[..=top_w],
                -(OFFSET_BITS as i128) - i128::from(exp2),
            ),
            exp2,
        )
    }
}

/// Exact Kulisch dot product `sum_k a[k] * b[k]` for finite binary64 vectors,
/// returned as `(val, shift)` representing `val * 2^shift` with zero
/// intermediate overflow, underflow, or cancellation loss.
///
/// When the rounded sum is a finite normal binary64 (`[-1022, 1023]`), returns
/// `(exact_f64, 0)`. When it overflows (including rounding up to `2^1024`) or
/// falls into subnormal/underflow range, returns `(mantissa ∈ [±1.0, ±2.0], shift)`
/// preserving full 53-bit precision.
pub fn exact_dot_f64_shifted_parts(a: &[f64], b: &[f64]) -> (f64, i64) {
    debug_assert_eq!(a.len(), b.len());
    exact_dot_f64_core(a.iter().zip(b.iter()), true)
}

/// Exact Kulisch bilinear form `sum_{i,j} va[i] * u[i + j*n] * vc[j]` for
/// finite binary64 vectors and column-major `n × n` matrix `u`, returned as
/// `(val, shift)` with zero intermediate rounding, overflow, or underflow.
pub fn exact_bilinear_f64_shifted_parts(va: &[f64], u: &[f64], vc: &[f64]) -> (f64, i64) {
    let n = va.len();
    debug_assert_eq!(vc.len(), n);
    debug_assert_eq!(u.len(), n * n);
    // Every finite triple product `va[i] * u[i,j] * vc[j]` is an exact 159-bit
    // integer at binary exponent in `[-3222, +2913]`, with top bit in `[-3222, +3101]`.
    const OFFSET_BITS: i64 = 3264; // 51 * 64 > 3222
    const WORDS: usize = 108; // 6912 bits covers [-3264, +3647]
    let mut pos = [0u128; WORDS];
    let mut neg = [0u128; WORDS];
    let decode = |v: f64| -> (u64, i64) {
        let b = v.to_bits();
        let e = ((b >> 52) & 0x7ff) as i64;
        let f = b & ((1u64 << 52) - 1);
        if e == 0 {
            (f, -1074)
        } else {
            ((1u64 << 52) | f, e - 1075)
        }
    };
    for j in 0..n {
        let c = vc[j];
        if !c.is_finite() {
            return (f64::NAN, 0);
        }
        if c == 0.0 {
            continue;
        }
        let (cm, ce) = decode(c);
        let c_neg = c.is_sign_negative();
        let u_col = &u[j * n..(j + 1) * n];
        for i in 0..n {
            let a = va[i];
            let b = u_col[i];
            if !a.is_finite() || !b.is_finite() {
                return (f64::NAN, 0);
            }
            if a == 0.0 || b == 0.0 {
                continue;
            }
            let (am, ae) = decode(a);
            let (bm, be) = decode(b);
            let ab = (am as u128) * (bm as u128);
            let ab_lo = ab & (u64::MAX as u128);
            let ab_hi = ab >> 64;
            let p0 = ab_lo * (cm as u128);
            let p1 = ab_hi * (cm as u128) + (p0 >> 64);
            let w0 = p0 as u64;
            let w1 = p1 as u64;
            let w2 = (p1 >> 64) as u64;
            let bit_u = (ae + be + ce + OFFSET_BITS) as usize;
            let w = bit_u / 64;
            let sh = (bit_u % 64) as u32;
            let dst = if (a.is_sign_negative() ^ b.is_sign_negative()) ^ c_neg {
                &mut neg
            } else {
                &mut pos
            };
            if sh == 0 {
                dst[w] += w0 as u128;
                dst[w + 1] += w1 as u128;
                dst[w + 2] += w2 as u128;
            } else {
                let inv = 64 - sh;
                dst[w] += (w0 << sh) as u128;
                dst[w + 1] += ((w1 << sh) | (w0 >> inv)) as u128;
                dst[w + 2] += ((w2 << sh) | (w1 >> inv)) as u128;
                dst[w + 3] += (w2 >> inv) as u128;
            }
        }
    }
    let mut p = [0u64; WORDS];
    let mut nv = [0u64; WORDS];
    let mut cp = 0u128;
    let mut cn = 0u128;
    for i in 0..WORDS {
        let sp = pos[i] + cp;
        p[i] = sp as u64;
        cp = sp >> 64;
        let sn = neg[i] + cn;
        nv[i] = sn as u64;
        cn = sn >> 64;
    }
    let mut cmp = std::cmp::Ordering::Equal;
    for i in (0..WORDS).rev() {
        if p[i] != nv[i] {
            cmp = p[i].cmp(&nv[i]);
            break;
        }
    }
    if cmp == std::cmp::Ordering::Equal {
        return (0.0, 0);
    }
    let (big, small, is_neg) = if cmp == std::cmp::Ordering::Greater {
        (&p, &nv, false)
    } else {
        (&nv, &p, true)
    };
    let mut mag = [0u64; WORDS];
    let mut borrow = 0u128;
    for i in 0..WORDS {
        let bv = (small[i] as u128) + borrow;
        let av = big[i] as u128;
        if av >= bv {
            mag[i] = (av - bv) as u64;
            borrow = 0;
        } else {
            mag[i] = ((1u128 << 64) + av - bv) as u64;
            borrow = 1;
        }
    }
    let Some(top_w) = (0..WORDS).rev().find(|&w| mag[w] != 0) else {
        return (0.0, 0);
    };
    let msb = top_w * 64 + (63 - mag[top_w].leading_zeros() as usize);
    let exp2 = (msb as i64) - OFFSET_BITS;
    if (-1022..=1023).contains(&exp2) {
        let val = round_limbs_to_f64_i128(is_neg, &mag[..=top_w], -(OFFSET_BITS as i128));
        if val.is_finite() {
            (val, 0)
        } else {
            (if is_neg { -1.0 } else { 1.0 }, 1024)
        }
    } else {
        (
            round_limbs_to_f64_i128(
                is_neg,
                &mag[..=top_w],
                -(OFFSET_BITS as i128) - i128::from(exp2),
            ),
            exp2,
        )
    }
}

impl Scalar for f64 {
    fn dot_slices_shifted_parts(a: &[Self], b: &[Self]) -> (Self, i64) {
        exact_dot_f64_shifted_parts(a, b)
    }
    fn exact_bilinear_shifted_parts(va: &[Self], u: &[Self], vc: &[Self]) -> (Self, i64) {
        exact_bilinear_f64_shifted_parts(va, u, vc)
    }
    fn dot_fma_repeatable<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        exact_dot_f64_core(pairs.into_iter(), false).0
    }
    fn exact_mul3(a: Self, b: Self, c: Self) -> Self {
        mul_f64_exact_shifted_i128(&[a, b, c], 0)
    }
    fn exact_mul4_shifted(a: Self, b: Self, c: Self, d: Self, shift: i64) -> Self {
        mul_f64_exact_shifted_i128(&[a, b, c, d], i128::from(shift))
    }
    fn exact_half_sum_mul4_shifted(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        a2: Self,
        b2: Self,
        shift: i64,
    ) -> Self {
        half_sum_mul4_f64_exact_shifted2(wp, wq, a1, b1, shift, a2, b2, shift)
    }
    fn exact_half_sum_mul4_shifted2(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        s1: i64,
        a2: Self,
        b2: Self,
        s2: i64,
    ) -> Self {
        half_sum_mul4_f64_exact_shifted2(wp, wq, a1, b1, s1, a2, b2, s2)
    }
    fn exact(&self) -> Option<Exact> {
        self.is_finite().then(|| Exact::from_f64(*self))
    }
    fn mersenne31(&self) -> Option<u32> {
        let v = *self;
        if !v.is_finite() {
            return None;
        }
        let bits = v.to_bits();
        let (e, m) = (((bits >> 52) & 0x7ff) as i64, bits & ((1 << 52) - 1));
        let (mantissa, exponent) = if e == 0 {
            (m, -1074)
        } else {
            (m | 1 << 52, e - 1075)
        };
        Some(exact::mersenne31_dyadic(v < 0.0, &[mantissa], exponent))
    }
    fn wire_size() -> Option<usize> {
        Some(8)
    }
    fn wire_tag() -> u64 {
        crate::wire::primitive_tag(8)
    }
    fn write_wire(self, out: &mut [u8]) -> bool {
        if out.len() != 8 {
            return false;
        }
        out.copy_from_slice(&self.to_bits().to_le_bytes());
        true
    }
    fn read_wire(bytes: &[u8]) -> Option<Self> {
        let bytes: [u8; 8] = bytes.try_into().ok()?;
        Some(f64::from_bits(u64::from_le_bytes(bytes)))
    }
    fn into_dyadic(self) -> Option<(bool, Vec<u64>, i64)> {
        if !self.is_finite() {
            return None;
        }
        let neg = self.is_sign_negative();
        if self == 0.0 {
            return Some((neg, Vec::new(), 0));
        }
        let bits = self.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i64;
        let m = bits & ((1u64 << 52) - 1);
        let (mantissa, exp2) = if e == 0 {
            (m, -1074)
        } else {
            (m | (1u64 << 52), e - 1075)
        };
        Some((neg, vec![mantissa], exp2))
    }
    fn from_dyadic(negative: bool, limbs: &[u64], exp2: i64) -> Option<Self> {
        if limbs.is_empty() || limbs.iter().all(|&w| w == 0) {
            return Some(if negative { -0.0 } else { 0.0 });
        }
        let val = with_dyadic_mpfr(negative, limbs, exp2, 64, |tmp| unsafe {
            mpfr::get_d(tmp, ROUND)
        });
        val.is_finite().then_some(val)
    }
    const PRECISION_BITS: usize = Self::MANTISSA_DIGITS as usize;
    const IS_MPFR: bool = false;
    #[inline]
    fn epsilon() -> Self {
        Self::EPSILON
    }
    #[inline]
    fn max_value() -> Self {
        Self::MAX
    }
    #[inline]
    fn min_value() -> Self {
        Self::MIN
    }
    #[inline]
    fn min_positive_value() -> Self {
        Self::MIN_POSITIVE
    }
    #[inline]
    fn infinity() -> Self {
        Self::INFINITY
    }
    #[inline]
    fn neg_infinity() -> Self {
        Self::NEG_INFINITY
    }
    #[inline]
    fn nan() -> Self {
        Self::NAN
    }
    #[inline]
    fn abs(self) -> Self {
        self.abs()
    }
    #[inline]
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    #[inline]
    fn cbrt(self) -> Self {
        self.cbrt()
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self.mul_add(a, b)
    }
    #[inline]
    fn ln(self) -> Self {
        self.ln()
    }
    #[inline]
    fn exp(self) -> Self {
        self.exp()
    }
    #[inline]
    fn sin(self) -> Self {
        self.sin()
    }
    #[inline]
    fn cos(self) -> Self {
        self.cos()
    }
    #[inline]
    fn atan(self) -> Self {
        self.atan()
    }
    #[inline]
    fn atan2(self, other: Self) -> Self {
        self.atan2(other)
    }
    #[inline]
    fn acos(self) -> Self {
        self.acos()
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        self.powi(n)
    }
    #[inline]
    fn powf(self, n: Self) -> Self {
        self.powf(n)
    }
    #[inline]
    fn scale_pow2(self, shift: i64) -> Self {
        self * 2.0f64.powi(shift.clamp(-2048, 2048) as i32)
    }
    #[inline]
    fn frexp_f64(self) -> Option<(f64, i64)> {
        if !self.is_finite() {
            return None;
        }
        if self == 0.0 {
            return Some((0.0, 0));
        }
        let bits = self.to_bits();
        let sign = bits & (1u64 << 63);
        let exp = ((bits >> 52) & 0x7ff) as i64;
        if exp == 0 {
            // Subnormal: normalize by 2^54.
            let vn = self * (1u64 << 54) as f64;
            let nb = vn.to_bits();
            let ne = ((nb >> 52) & 0x7ff) as i64 - 1022 - 54;
            let m = f64::from_bits(sign | (1022u64 << 52) | (nb & ((1u64 << 52) - 1)));
            Some((m, ne))
        } else {
            let m = f64::from_bits(sign | (1022u64 << 52) | (bits & ((1u64 << 52) - 1)));
            Some((m, exp - 1022))
        }
    }
    #[inline]
    fn signum(self) -> Self {
        self.signum()
    }
    #[inline]
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    #[inline]
    fn is_infinite(self) -> bool {
        self.is_infinite()
    }
    #[inline]
    fn is_finite(self) -> bool {
        self.is_finite()
    }
    #[inline]
    fn is_sign_negative(self) -> bool {
        self.is_sign_negative()
    }
    #[inline]
    fn min(self, b: Self) -> Self {
        self.min(b)
    }
    #[inline]
    fn max(self, b: Self) -> Self {
        self.max(b)
    }
    #[inline]
    fn dot_slices(a: &[Self], b: &[Self]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        #[cfg(target_arch = "x86_64")]
        if f64_has_fma() {
            // SAFETY: `f64_has_fma()` checked CPU FMA support.
            return unsafe { f64_dot_slices_fma(0.0, a, b) };
        }
        let mut acc = 0.0;
        for (&x, &y) in a.iter().zip(b) {
            acc = x.mul_add(y, acc);
        }
        acc
    }
    #[inline]
    fn dot_fma<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        #[cfg(target_arch = "x86_64")]
        if f64_has_fma() {
            let mut acc = 0.0;
            let mut xs = [0.0f64; 32];
            let mut ys = [0.0f64; 32];
            let mut n = 0usize;
            for (&x, &y) in pairs {
                xs[n] = x;
                ys[n] = y;
                n += 1;
                if n == 32 {
                    // SAFETY: `f64_has_fma()` checked CPU FMA support.
                    acc = unsafe { f64_dot_slices_fma(acc, &xs, &ys) };
                    n = 0;
                }
            }
            if n > 0 {
                // SAFETY: `f64_has_fma()` checked CPU FMA support.
                acc = unsafe { f64_dot_slices_fma(acc, &xs[..n], &ys[..n]) };
            }
            return acc;
        }
        pairs
            .into_iter()
            .fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
    }
}
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn f64_has_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static FMA: AtomicU8 = AtomicU8::new(0);
    match FMA.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let has = std::is_x86_feature_detected!("fma");
            FMA.store(if has { 2 } else { 1 }, Ordering::Relaxed);
            has
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn f64_dot_slices_fma(mut acc: f64, a: &[f64], b: &[f64]) -> f64 {
    for (&x, &y) in a.iter().zip(b) {
        acc = x.mul_add(y, acc);
    }
    acc
}

const ROUND: mpfr::rnd_t = mpfr::rnd_t::RNDN;
// The inline representation is deliberately limited to 64-bit GMP builds.
const _: () = assert!(gmp::NUMB_BITS == 64 && std::mem::size_of::<gmp::limb_t>() == 8);

// The solver's homogeneous MPI exchange uses this padding-free layout.
// External files and C ABI payloads always use the canonical wire codec.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MpFloat<const N: usize> {
    pub(crate) limbs: [u64; N],
    pub(crate) kind: i32,
    /// MPFR exponent of a regular value (0 otherwise). MPFR's default range
    /// ±(2^30 - 1), which nothing here widens, fits `i32`, so a value takes
    /// 8N + 8 bytes (24 instead of 32 at 128 bits).
    pub(crate) exponent: i32,
}
pub type Bits128 = MpFloat<2>;
const _: () = assert!(std::mem::size_of::<Bits128>() == 24);
pub type Bits256 = MpFloat<4>;
pub type Bits512 = MpFloat<8>;
pub type Bits768 = MpFloat<12>;
pub type Bits1024 = MpFloat<16>;
pub type Bits1216 = MpFloat<19>;
pub type Bits2048 = MpFloat<32>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub precision_bits: usize,
    pub message: &'static str,
}
impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}-bit arithmetic)",
            self.message, self.precision_bits
        )
    }
}
impl std::error::Error for ParseError {}

impl<const N: usize> Default for MpFloat<N> {
    fn default() -> Self {
        Self {
            limbs: [0; N],
            kind: mpfr::ZERO_KIND,
            exponent: 0,
        }
    }
}
/// Smallest limb count whose division skips MPFR: at one limb `mpfr_div_1`
/// is as fast (Apple M4: 10.3 vs 10.5 ns; 2 limbs 20 vs 42 ns).
const DIV_MIN_N: usize = 2;
/// GMP's `invert_pi1`: floor((β³ − 1)/(d1·β + d0)) − β for a normalized
/// two-limb divisor (top bit of `d1` set).
#[inline(always)]
fn inverse_3by2(d1: u64, d0: u64) -> u64 {
    debug_assert!(d1 >= (1u64 << 63));
    #[cfg(target_arch = "x86_64")]
    let (mut v, mut p) = {
        let (q, rem): (u64, u64);
        // SAFETY: `d1 >= 2^63` implies `!d1 = 2^64 - 1 - d1 < d1`, so
        // `(!d1 * 2^64 + u64::MAX) / d1` fits in `u64` with no `#DE` overflow.
        // Moreover `rem = (2^128 - 1) - (2^64 + q) * d1`, so `d1 * q == !rem (mod 2^64)`.
        unsafe {
            core::arch::asm!(
                "div {d1}",
                d1 = in(reg) d1,
                inout("rdx") !d1 => rem,
                inout("rax") u64::MAX => q,
                options(pure, nomem, nostack),
            );
        }
        (q, (!rem).wrapping_add(d0))
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (mut v, mut p) = {
        let v = (u128::MAX / d1 as u128 - (1u128 << 64)) as u64;
        (v, d1.wrapping_mul(v).wrapping_add(d0))
    };
    if p < d0 {
        v = v.wrapping_sub(1);
        let mask = if p >= d1 { u64::MAX } else { 0 };
        p = p.wrapping_sub(d1);
        v = v.wrapping_add(mask);
        p = p.wrapping_sub(mask & d1);
    }
    let t = d0 as u128 * v as u128;
    let (t1, t0) = ((t >> 64) as u64, t as u64);
    let (p2, over) = p.overflowing_add(t1);
    if over {
        v = v.wrapping_sub(1);
        if p2 >= d1 && (p2 > d1 || t0 >= d0) {
            v = v.wrapping_sub(1);
        }
    }
    v
}
/// GMP's `udiv_qr_3by2`: quotient and two-limb remainder of
/// (n2, n1, n0) / (d1, d0), given n2:n1 < d1:d0 and `dinv` from
/// [`inverse_3by2`].
#[inline(always)]
fn div_3by2(n2: u64, n1: u64, n0: u64, d1: u64, d0: u64, dinv: u64) -> (u64, u64, u64) {
    let t = n2 as u128 * dinv as u128 + (((n2 as u128) << 64) | n1 as u128);
    let (mut q, q0) = ((t >> 64) as u64, t as u64);
    let r1 = n1.wrapping_sub(d1.wrapping_mul(q));
    let mut r = (((r1 as u128) << 64) | n0 as u128)
        .wrapping_sub(((d1 as u128) << 64) | d0 as u128)
        .wrapping_sub(d0 as u128 * q as u128);
    q = q.wrapping_add(1);
    if (r >> 64) as u64 >= q0 {
        q = q.wrapping_sub(1);
        r = r.wrapping_add(((d1 as u128) << 64) | d0 as u128);
    }
    let dd = ((d1 as u128) << 64) | d0 as u128;
    if r >= dd {
        q = q.wrapping_add(1);
        r -= dd;
    }
    (q, (r >> 64) as u64, r as u64)
}

/// Register-resident 2-limb quotient and remainder of `(r1, r0, 0, 0) / (d1, d0)`
/// given `r1:r0 < d1:d0` and normalized `d1 >= 2^63`. Zero stack buffer traffic.
#[inline(always)]
fn div_qr_2(mut r1: u64, mut r0: u64, d: &[u64]) -> ([u64; 2], [u64; 2]) {
    let (d1, d0) = (d[1], d[0]);
    let dinv = inverse_3by2(d1, d0);
    let (q1, t1, t0) = div_3by2(r1, r0, 0, d1, d0, dinv);
    r1 = t1;
    r0 = t0;
    let (q0, t1, t0) = div_3by2(r1, r0, 0, d1, d0, dinv);
    ([q0, q1], [t0, t1])
}

/// Register-resident 4-limb quotient and remainder of `(r3, r2, r1, r0, 0, 0, 0, 0) / d[0..4]`
/// given `r < d` and normalized `d[3] >= 2^63`. Keeps the entire active window in GPRs.
#[inline(always)]
fn div_qr_4(mut r3: u64, mut r2: u64, mut r1: u64, mut r0: u64, d: &[u64]) -> ([u64; 4], [u64; 4]) {
    let (d3, d2, d1, d0) = (d[3], d[2], d[1], d[0]);
    let dinv = inverse_3by2(d3, d2);
    let mut q = [0u64; 4];
    for k in (0..4).rev() {
        let qq = if r3 == d3 && r2 == d2 {
            // (r3, r2, r1, r0, 0) - (2^64 - 1) * (d3, d2, d1, d0)
            // = (0, 0, r1, r0, 0) - (0, 0, d1, d0, 0) + (0, d3, d2, d1, d0)
            let nr0 = d0;
            let (t1, b0) = r0.overflowing_sub(d0);
            let (nr1, c1) = t1.overflowing_add(d1);
            let (t2, b1a) = r1.overflowing_sub(d1);
            let (t2, b1b) = t2.overflowing_sub(b0 as u64);
            let b1 = b1a | b1b;
            let (nr2, c2a) = t2.overflowing_add(d2);
            let (nr2, c2b) = nr2.overflowing_add(c1 as u64);
            let c2 = c2a | c2b;
            let nr3 = d3.wrapping_add(c2 as u64).wrapping_sub(b1 as u64);
            (r3, r2, r1, r0) = (nr3, nr2, nr1, nr0);
            u64::MAX
        } else {
            let (mut qq, t1, t0) = div_3by2(r3, r2, r1, d3, d2, dinv);
            let p0 = d0 as u128 * qq as u128;
            let (p0_lo, p0_hi) = (p0 as u64, (p0 >> 64) as u64);
            let nr0 = p0_lo.wrapping_neg();
            let b0 = (p0_lo != 0) as u64;
            let p1 = d1 as u128 * qq as u128 + (p0_hi + b0) as u128;
            let (p1_lo, p1_hi) = (p1 as u64, (p1 >> 64) as u64);
            let (nr1, b1) = r0.overflowing_sub(p1_lo);
            let cy = p1_hi + b1 as u64;
            let (nr2, b2) = t0.overflowing_sub(cy);
            let (mut nr3, borrow) = t1.overflowing_sub(b2 as u64);
            let (mut nr2, mut nr1, mut nr0) = (nr2, nr1, nr0);
            if borrow {
                let (v0, c0) = nr0.overflowing_add(d0);
                let (v1, c1a) = nr1.overflowing_add(d1);
                let (v1, c1b) = v1.overflowing_add(c0 as u64);
                let (v2, c2a) = nr2.overflowing_add(d2);
                let (v2, c2b) = v2.overflowing_add((c1a | c1b) as u64);
                nr0 = v0;
                nr1 = v1;
                nr2 = v2;
                nr3 = nr3.wrapping_add(d3).wrapping_add((c2a | c2b) as u64);
                qq = qq.wrapping_sub(1);
            }
            (r3, r2, r1, r0) = (nr3, nr2, nr1, nr0);
            qq
        };
        q[k] = qq;
    }
    (q, [r0, r1, r2, r3])
}

/// Stack-resident `2*N`-limb zeroed scratch buffer for `div_regular` and
/// `recip_regular` (`N <= 16`), avoiding TLS `RefCell` borrow/zero traffic.
#[inline(always)]
fn with_div_buf<const N: usize, R>(f: impl FnOnce(&mut [u64]) -> R) -> R {
    if N <= 8 {
        let mut buf = [0u64; 16];
        f(&mut buf[..2 * N])
    } else {
        let mut buf = [0u64; 32];
        f(&mut buf[..2 * N])
    }
}

#[inline(always)]
fn cmp_limbs_rev(a: &[u64], b: &[u64]) -> Ordering {
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    Ordering::Equal
}

#[inline(always)]
fn sub_limbs_signed<const M: usize>(a: &[u64], b: &[u64]) -> (bool, [u64; M]) {
    let neg = cmp_limbs_rev(&a[..M], &b[..M]) == Ordering::Less;
    let (hi, lo) = if neg { (b, a) } else { (a, b) };
    let mut out = [0u64; M];
    let mut borrow = false;
    for i in 0..M {
        let (v, b1) = hi[i].overflowing_sub(lo[i]);
        let (v, b2) = v.overflowing_sub(borrow as u64);
        out[i] = v;
        borrow = b1 | b2;
    }
    (neg, out)
}

#[inline(always)]
fn sqrt_finish<const N: usize>(a: &[u64], s: [u64; N]) -> [u64; N] {
    let mut sq = [0u64; 32];
    let sq = &mut sq[..2 * N];
    exactdot::sqr_limbs::<N>(&s, sq);
    sqrt_finish_with_sq::<N>(a, s, sq)
}

#[inline(always)]
fn sqrt_finish_with_sq<const N: usize>(a: &[u64], mut s: [u64; N], sq: &mut [u64]) -> [u64; N] {
    // If s^2 > a, decrement s and update sq = (s-1)^2 = sq - (2*s_new + 1).
    while cmp_limbs_rev(sq, a) == Ordering::Greater {
        let mut borrow = true;
        for limb in s.iter_mut() {
            let (v, b) = limb.overflowing_sub(borrow as u64);
            *limb = v;
            borrow = b;
            if !borrow {
                break;
            }
        }
        let mut sub_borrow = false;
        let mut carry_bit = 1u64;
        for i in 0..N {
            let term = (s[i] << 1) | carry_bit;
            carry_bit = s[i] >> 63;
            let (v, b1) = sq[i].overflowing_sub(term);
            let (v, b2) = v.overflowing_sub(sub_borrow as u64);
            sq[i] = v;
            sub_borrow = b1 | b2;
        }
        let (v, b1) = sq[N].overflowing_sub(carry_bit);
        let (v, b2) = v.overflowing_sub(sub_borrow as u64);
        sq[N] = v;
        sub_borrow = b1 | b2;
        let mut idx = N + 1;
        while sub_borrow && idx < 2 * N {
            let (v, b) = sq[idx].overflowing_sub(1);
            sq[idx] = v;
            sub_borrow = b;
            idx += 1;
        }
    }

    // Remainder r = a - sq >= 0.
    let mut r = [0u64; 32];
    let r = &mut r[..2 * N];
    let mut borrow = false;
    for i in 0..2 * N {
        let (v, b1) = a[i].overflowing_sub(sq[i]);
        let (v, b2) = v.overflowing_sub(borrow as u64);
        r[i] = v;
        borrow = b1 | b2;
    }

    // If r >= 2*s + 1, increment s and subtract 2*s + 1 from r.
    // Since s >= 2^(P-1), 2*s + 1 > 2^P, so r[N..] == 0 exits immediately.
    loop {
        if r[N] == 0 && r[N + 1..].iter().all(|&v| v == 0) {
            break;
        }
        let mut two_s_p1 = [0u64; 17];
        two_s_p1[0] = (s[0] << 1) | 1;
        for i in 1..N {
            two_s_p1[i] = (s[i] << 1) | (s[i - 1] >> 63);
        }
        two_s_p1[N] = s[N - 1] >> 63;

        let ge = r[N + 1..].iter().any(|&v| v != 0)
            || cmp_limbs_rev(&r[..=N], &two_s_p1[..=N]) != Ordering::Less;
        if !ge {
            break;
        }
        let mut sub_borrow = false;
        for i in 0..=N {
            let (v, b1) = r[i].overflowing_sub(two_s_p1[i]);
            let (v, b2) = v.overflowing_sub(sub_borrow as u64);
            r[i] = v;
            sub_borrow = b1 | b2;
        }
        let mut idx = N + 1;
        while sub_borrow && idx < 2 * N {
            let (v, b) = r[idx].overflowing_sub(1);
            r[idx] = v;
            sub_borrow = b;
            idx += 1;
        }
        let mut carry = true;
        for limb in s.iter_mut() {
            let (v, c) = limb.overflowing_add(carry as u64);
            *limb = v;
            carry = c;
            if !carry {
                break;
            }
        }
    }

    // Nearest-even rounding: since A is an integer, sqrt(A) is never an exact
    // half-integer; round up iff R > S (and S + 1 never overflows N limbs).
    if r[N] != 0 || cmp_limbs_rev(&r[..N], &s) == Ordering::Greater {
        let mut carry = true;
        for limb in s.iter_mut() {
            let (v, c) = limb.overflowing_add(carry as u64);
            *limb = v;
            carry = c;
            if !carry {
                break;
            }
        }
    }
    s
}

#[inline]
fn sqrt_inline_2(a: &[u64; 4]) -> [u64; 2] {
    const TWO64: f64 = 18446744073709551616.0;
    const TWO_M64: f64 = f64::from_bits((1023u64 - 64) << 52);

    let a_f64 = (a[3] as f64) * TWO_M64;
    let s0_f64 = a_f64.sqrt();
    let y0_f64 = 0.5 / s0_f64;
    let s0_u64 = if s0_f64 >= 1.0 {
        u64::MAX
    } else {
        (s0_f64 * TWO64) as u64
    };
    let y0_u64 = if y0_f64 >= 1.0 {
        u64::MAX
    } else {
        (y0_f64 * TWO64) as u64
    };

    // 53 -> ~104 bits in u128.
    let a_top2 = ((a[3] as u128) << 64) | (a[2] as u128);
    let diff0 = a_top2.wrapping_sub((s0_u64 as u128) * (s0_u64 as u128)) as i128;
    let delta0 = ((diff0 >> 16) * (y0_u64 as i128)) >> 48;
    let s1_u128 = if delta0 >= 0 {
        ((s0_u64 as u128) << 64).saturating_add(delta0 as u128)
    } else {
        ((s0_u64 as u128) << 64).saturating_sub(delta0.unsigned_abs())
    };
    let s1 = [s1_u128 as u64, (s1_u128 >> 64) as u64];

    // 104 -> 128+ bits via mul2 + f64 correction.
    let mut sq1 = [0u64; 4];
    exactdot::mul_limbs::<2>(&s1, &s1, &mut sq1);
    let (neg1, mag1) = sub_limbs_signed::<4>(a, &sq1);
    let d1 = (((mag1[2] as f64) + (mag1[1] as f64) * TWO_M64) * y0_f64 + 0.5) as u64;
    let s2_u128 = if neg1 {
        s1_u128.saturating_sub(d1 as u128)
    } else {
        s1_u128.saturating_add(d1 as u128)
    };
    sqrt_finish::<2>(a, [s2_u128 as u64, (s2_u128 >> 64) as u64])
}

#[inline]
fn sqrt_inline_4(a: &[u64; 8]) -> [u64; 4] {
    const TWO64: f64 = 18446744073709551616.0;
    const TWO_M64: f64 = f64::from_bits((1023u64 - 64) << 52);

    let a_f64 = (a[7] as f64) * TWO_M64;
    let s0_f64 = a_f64.sqrt();
    let y0_f64 = 0.5 / s0_f64;
    let s0_u64 = if s0_f64 >= 1.0 {
        u64::MAX
    } else {
        (s0_f64 * TWO64) as u64
    };
    let y0_u64 = if y0_f64 >= 1.0 {
        u64::MAX
    } else {
        (y0_f64 * TWO64) as u64
    };

    // 53 -> ~104 bits for s1 and y1 ≈ 1 / (2 * s1) in u128.
    let a_top2 = ((a[7] as u128) << 64) | (a[6] as u128);
    let diff0 = a_top2.wrapping_sub((s0_u64 as u128) * (s0_u64 as u128)) as i128;
    let delta0 = ((diff0 >> 16) * (y0_u64 as i128)) >> 48;
    let s1_u128 = if delta0 >= 0 {
        ((s0_u64 as u128) << 64).saturating_add(delta0 as u128)
    } else {
        ((s0_u64 as u128) << 64).saturating_sub(delta0.unsigned_abs())
    };
    let s1 = [s1_u128 as u64, (s1_u128 >> 64) as u64];

    let p_lo = (s1[0] as u128) * (y0_u64 as u128);
    let p_hi = (s1[1] as u128) * (y0_u64 as u128) + (p_lo >> 64);
    let err_y = (1u128 << 127).wrapping_sub(p_hi) as i128;
    let delta_y = ((err_y >> 16) * (y0_u64 as i128)) >> 47;
    let y1_u128 = if delta_y >= 0 {
        ((y0_u64 as u128) << 64).saturating_add(delta_y as u128)
    } else {
        ((y0_u64 as u128) << 64).saturating_sub(delta_y.unsigned_abs())
    };
    let y1 = [y1_u128 as u64, (y1_u128 >> 64) as u64];

    // 104 -> ~205 bits using only mul2 (no mul4 yet).
    let mut sq1 = [0u64; 4];
    exactdot::mul_limbs::<2>(&s1, &s1, &mut sq1);
    let (neg1, mag1) = sub_limbs_signed::<4>(&a[4..8], &sq1);
    let m_hi = [
        (mag1[1] << 32) | (mag1[0] >> 32),
        (mag1[2] << 32) | (mag1[1] >> 32),
    ];
    let mut prod1 = [0u64; 4];
    exactdot::mul_limbs::<2>(&m_hi, &y1, &mut prod1);
    let d_limbs = [
        (prod1[1] >> 32) | (prod1[2] << 32),
        (prod1[2] >> 32) | (prod1[3] << 32),
        prod1[3] >> 32,
        0u64,
    ];
    let mut s2 = [0u64, 0u64, s1[0], s1[1]];
    if neg1 {
        let mut borrow = false;
        for i in 0..4 {
            let (v, b1) = s2[i].overflowing_sub(d_limbs[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            s2[i] = v;
            borrow = b1 | b2;
        }
        if borrow {
            s2 = [0, 0, 0, 1 << 63];
        }
    } else {
        let mut carry = false;
        for i in 0..4 {
            let (v, c1) = s2[i].overflowing_add(d_limbs[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            s2[i] = v;
            carry = c1 | c2;
        }
        if carry {
            s2 = [u64::MAX; 4];
        }
    }

    // 205 -> 256+ bits via mul4 + f64 correction.
    let mut sq2 = [0u64; 8];
    exactdot::sqr_limbs::<4>(&s2, &mut sq2);
    let (neg2, mag2) = sub_limbs_signed::<8>(a, &sq2);
    let d2 = (((mag2[4] as f64) + (mag2[3] as f64) * TWO_M64) * y0_f64 + 0.5) as u64;
    let mut s3 = s2;
    if neg2 {
        let (v, mut borrow) = s3[0].overflowing_sub(d2);
        s3[0] = v;
        let mut i = 1;
        while borrow && i < 4 {
            let (v, b) = s3[i].overflowing_sub(1);
            s3[i] = v;
            borrow = b;
            i += 1;
        }
        if borrow {
            s3 = [0, 0, 0, 1 << 63];
        }
    } else {
        let (v, mut carry) = s3[0].overflowing_add(d2);
        s3[0] = v;
        let mut i = 1;
        while carry && i < 4 {
            let (v, c) = s3[i].overflowing_add(1);
            s3[i] = v;
            carry = c;
            i += 1;
        }
        if carry {
            s3 = [u64::MAX; 4];
        }
    }
    sqrt_finish::<4>(a, s3)
}

/// Compute ~408-bit `s3 ≈ sqrt(a_hi16)`, ~205-bit `y2 ≈ 1/(2*s2)`, and
/// ~104-bit `y1 ≈ 1/(2*s1)` from the top 16 limbs of a normalized radicand.
#[inline(always)]
fn sqrt_seed_s3(a: &[u64; 16]) -> ([u64; 8], [u64; 4], [u64; 2]) {
    const TWO64: f64 = 18446744073709551616.0;
    const TWO_M64: f64 = f64::from_bits((1023u64 - 64) << 52);

    let a_f64 = (a[15] as f64) * TWO_M64;
    let s0_f64 = a_f64.sqrt();
    let y0_f64 = 0.5 / s0_f64;
    let s0_u64 = if s0_f64 >= 1.0 {
        u64::MAX
    } else {
        (s0_f64 * TWO64) as u64
    };
    let y0_u64 = if y0_f64 >= 1.0 {
        u64::MAX
    } else {
        (y0_f64 * TWO64) as u64
    };

    // 53 -> ~104 bits for s1 and y1 ≈ 1 / (2 * s1) in u128.
    let a_top2 = ((a[15] as u128) << 64) | (a[14] as u128);
    let diff0 = a_top2.wrapping_sub((s0_u64 as u128) * (s0_u64 as u128)) as i128;
    let delta0 = ((diff0 >> 16) * (y0_u64 as i128)) >> 48;
    let s1_u128 = if delta0 >= 0 {
        ((s0_u64 as u128) << 64).saturating_add(delta0 as u128)
    } else {
        ((s0_u64 as u128) << 64).saturating_sub(delta0.unsigned_abs())
    };
    let s1 = [s1_u128 as u64, (s1_u128 >> 64) as u64];

    let p_lo = (s1[0] as u128) * (y0_u64 as u128);
    let p_hi = (s1[1] as u128) * (y0_u64 as u128) + (p_lo >> 64);
    let err_y = (1u128 << 127).wrapping_sub(p_hi) as i128;
    let delta_y = ((err_y >> 16) * (y0_u64 as i128)) >> 47;
    let y1_u128 = if delta_y >= 0 {
        ((y0_u64 as u128) << 64).saturating_add(delta_y as u128)
    } else {
        ((y0_u64 as u128) << 64).saturating_sub(delta_y.unsigned_abs())
    };
    let y1 = [y1_u128 as u64, (y1_u128 >> 64) as u64];

    // 104 -> ~205 bits for s2 using mul2.
    let mut sq1 = [0u64; 4];
    exactdot::mul_limbs::<2>(&s1, &s1, &mut sq1);
    let (neg1, mag1) = sub_limbs_signed::<4>(&a[12..16], &sq1);
    let m1_hi = [
        (mag1[1] << 32) | (mag1[0] >> 32),
        (mag1[2] << 32) | (mag1[1] >> 32),
    ];
    let mut prod1 = [0u64; 4];
    exactdot::mul_limbs::<2>(&m1_hi, &y1, &mut prod1);
    let d1_limbs = [
        (prod1[1] >> 32) | (prod1[2] << 32),
        (prod1[2] >> 32) | (prod1[3] << 32),
        prod1[3] >> 32,
        0u64,
    ];
    let mut s2 = [0u64, 0u64, s1[0], s1[1]];
    if neg1 {
        let mut borrow = false;
        for i in 0..4 {
            let (v, b1) = s2[i].overflowing_sub(d1_limbs[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            s2[i] = v;
            borrow = b1 | b2;
        }
        if borrow {
            s2 = [0, 0, 0, 1 << 63];
        }
    } else {
        let mut carry = false;
        for i in 0..4 {
            let (v, c1) = s2[i].overflowing_add(d1_limbs[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            s2[i] = v;
            carry = c1 | c2;
        }
        if carry {
            s2 = [u64::MAX; 4];
        }
    }

    // 104 -> ~205 bits for y2 ≈ 1 / (2 * s2) using 3x mul2.
    let mut sy_lo = [0u64; 4];
    let mut sy_hi = [0u64; 4];
    exactdot::mul_limbs::<2>(&[s2[0], s2[1]], &y1, &mut sy_lo);
    exactdot::mul_limbs::<2>(&[s2[2], s2[3]], &y1, &mut sy_hi);
    let (v0, c0) = sy_hi[0].overflowing_add(sy_lo[2]);
    let (v1, c1a) = sy_hi[1].overflowing_add(sy_lo[3]);
    let (v1, c1b) = v1.overflowing_add(c0 as u64);
    let (v2, c2) = sy_hi[2].overflowing_add((c1a | c1b) as u64);
    let v3 = sy_hi[3].wrapping_add(c2 as u64);
    let p_top4 = [v0, v1, v2, v3];
    let (neg_y, mag_y) = sub_limbs_signed::<4>(&[0, 0, 0, 1 << 63], &p_top4);
    let my_hi = [
        (mag_y[1] << 32) | (mag_y[0] >> 32),
        (mag_y[2] << 32) | (mag_y[1] >> 32),
    ];
    let mut py = [0u64; 4];
    exactdot::mul_limbs::<2>(&my_hi, &y1, &mut py);
    let dy_limbs = [
        (py[1] >> 31) | (py[2] << 33),
        (py[2] >> 31) | (py[3] << 33),
        py[3] >> 31,
        0u64,
    ];
    let mut y2 = [0u64, 0u64, y1[0], y1[1]];
    if neg_y {
        let mut borrow = false;
        for i in 0..4 {
            let (v, b1) = y2[i].overflowing_sub(dy_limbs[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            y2[i] = v;
            borrow = b1 | b2;
        }
        if borrow {
            y2 = [0, 0, 0, 1 << 63];
        }
    } else {
        let mut carry = false;
        for i in 0..4 {
            let (v, c1) = y2[i].overflowing_add(dy_limbs[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            y2[i] = v;
            carry = c1 | c2;
        }
        if carry {
            y2 = [u64::MAX; 4];
        }
    }

    // 205 -> ~408 bits for s3 using 2x mul4.
    let mut sq2 = [0u64; 8];
    exactdot::sqr_limbs::<4>(&s2, &mut sq2);
    let (neg2, mag2) = sub_limbs_signed::<8>(&a[8..16], &sq2);
    let m2_hi = [
        (mag2[0] >> 56) | (mag2[1] << 8),
        (mag2[1] >> 56) | (mag2[2] << 8),
        (mag2[2] >> 56) | (mag2[3] << 8),
        (mag2[3] >> 56) | (mag2[4] << 8),
    ];
    let mut prod2 = [0u64; 8];
    exactdot::mul_limbs::<4>(&m2_hi, &y2, &mut prod2);
    let d2_limbs = [
        (prod2[3] >> 8) | (prod2[4] << 56),
        (prod2[4] >> 8) | (prod2[5] << 56),
        (prod2[5] >> 8) | (prod2[6] << 56),
        (prod2[6] >> 8) | (prod2[7] << 56),
        prod2[7] >> 8,
        0,
        0,
        0,
    ];
    let mut s3 = [0, 0, 0, 0, s2[0], s2[1], s2[2], s2[3]];
    if neg2 {
        let mut borrow = false;
        for i in 0..8 {
            let (v, b1) = s3[i].overflowing_sub(d2_limbs[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            s3[i] = v;
            borrow = b1 | b2;
        }
        if borrow {
            s3 = [0, 0, 0, 0, 0, 0, 0, 1 << 63];
        }
    } else {
        let mut carry = false;
        for i in 0..8 {
            let (v, c1) = s3[i].overflowing_add(d2_limbs[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            s3[i] = v;
            carry = c1 | c2;
        }
        if carry {
            s3 = [u64::MAX; 8];
        }
    }

    (s3, y2, y1)
}

#[inline]
fn sqrt_inline_8(a: &[u64; 16]) -> [u64; 8] {
    let (s3, _y2, y1) = sqrt_seed_s3(a);

    // 408 -> 512+ bits for s4 using sqr8 + mul2.
    let mut sq3 = [0u64; 16];
    exactdot::sqr_limbs::<8>(&s3, &mut sq3);
    let (neg3, mag3) = sub_limbs_signed::<16>(a, &sq3);
    let m3_hi = [
        (mag3[7] >> 48) | (mag3[8] << 16),
        (mag3[8] >> 48) | (mag3[9] << 16),
    ];
    let mut prod3 = [0u64; 4];
    exactdot::mul_limbs::<2>(&m3_hi, &y1, &mut prod3);
    let d3_0 = (prod3[2] >> 16) | (prod3[3] << 48);
    let d3_1 = prod3[3] >> 16;
    let mut s4 = s3;
    if neg3 {
        let (v0, b0) = s4[0].overflowing_sub(d3_0);
        s4[0] = v0;
        let (v1, b1a) = s4[1].overflowing_sub(d3_1);
        let (v1, b1b) = v1.overflowing_sub(b0 as u64);
        s4[1] = v1;
        let mut borrow = b1a | b1b;
        let mut i = 2;
        while borrow && i < 8 {
            let (v, b) = s4[i].overflowing_sub(1);
            s4[i] = v;
            borrow = b;
            i += 1;
        }
        if borrow {
            s4 = [0, 0, 0, 0, 0, 0, 0, 1 << 63];
        }
    } else {
        let (v0, c0) = s4[0].overflowing_add(d3_0);
        s4[0] = v0;
        let (v1, c1a) = s4[1].overflowing_add(d3_1);
        let (v1, c1b) = v1.overflowing_add(c0 as u64);
        s4[1] = v1;
        let mut carry = c1a | c1b;
        let mut i = 2;
        while carry && i < 8 {
            let (v, c) = s4[i].overflowing_add(1);
            s4[i] = v;
            carry = c;
            i += 1;
        }
        if carry {
            s4 = [u64::MAX; 8];
        }
    }
    sqrt_finish::<8>(a, s4)
}

/// Lift ~408-bit `s3` and ~205-bit `y2` to ~814-bit `s_16` (16 limbs) and
/// ~408-bit `y3 ≈ 1/(2*s3)` (8 limbs) using 3× `mul4` + 1× `sqr8` + 1× `mul8`.
#[inline(always)]
fn sqrt_refine_s3_to_16(a_hi16: &[u64; 16]) -> ([u64; 16], [u64; 8]) {
    let (s3, y2, _y1) = sqrt_seed_s3(a_hi16);

    // 205 -> ~408 bits for y3 ≈ 1 / (2 * s3) using 3x mul4.
    let mut sy_lo = [0u64; 8];
    let mut sy_hi = [0u64; 8];
    exactdot::mul_limbs::<4>(&[s3[0], s3[1], s3[2], s3[3]], &y2, &mut sy_lo);
    exactdot::mul_limbs::<4>(&[s3[4], s3[5], s3[6], s3[7]], &y2, &mut sy_hi);
    let mut p_top8 = sy_hi;
    let mut carry = false;
    for i in 0..4 {
        let (v, c1) = p_top8[i].overflowing_add(sy_lo[4 + i]);
        let (v, c2) = v.overflowing_add(carry as u64);
        p_top8[i] = v;
        carry = c1 | c2;
    }
    let mut idx = 4;
    while carry && idx < 8 {
        let (v, c) = p_top8[idx].overflowing_add(1);
        p_top8[idx] = v;
        carry = c;
        idx += 1;
    }
    let (neg_y, mag_y) = sub_limbs_signed::<8>(&[0, 0, 0, 0, 0, 0, 0, 1 << 63], &p_top8);
    let my_hi = [
        (mag_y[0] >> 56) | (mag_y[1] << 8),
        (mag_y[1] >> 56) | (mag_y[2] << 8),
        (mag_y[2] >> 56) | (mag_y[3] << 8),
        (mag_y[3] >> 56) | (mag_y[4] << 8),
    ];
    let mut py = [0u64; 8];
    exactdot::mul_limbs::<4>(&my_hi, &y2, &mut py);
    let dy_limbs = [
        (py[3] >> 7) | (py[4] << 57),
        (py[4] >> 7) | (py[5] << 57),
        (py[5] >> 7) | (py[6] << 57),
        (py[6] >> 7) | (py[7] << 57),
        py[7] >> 7,
        0,
        0,
        0,
    ];
    let mut y3 = [0, 0, 0, 0, y2[0], y2[1], y2[2], y2[3]];
    if neg_y {
        let mut borrow = false;
        for i in 0..8 {
            let (v, b1) = y3[i].overflowing_sub(dy_limbs[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            y3[i] = v;
            borrow = b1 | b2;
        }
        if borrow {
            y3 = [0, 0, 0, 0, 0, 0, 0, 1 << 63];
        }
    } else {
        let mut carry = false;
        for i in 0..8 {
            let (v, c1) = y3[i].overflowing_add(dy_limbs[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            y3[i] = v;
            carry = c1 | c2;
        }
        if carry {
            y3 = [u64::MAX; 8];
        }
    }

    // 408 -> ~814 bits for s_16 using sqr8 + mul8.
    let mut sq3 = [0u64; 16];
    exactdot::sqr_limbs::<8>(&s3, &mut sq3);
    let (neg3, mag3) = sub_limbs_signed::<16>(a_hi16, &sq3);
    let mut m3_hi = [0u64; 8];
    for i in 0..8 {
        m3_hi[i] = (mag3[1 + i] >> 48) | (mag3[2 + i] << 16);
    }
    let mut prod3 = [0u64; 16];
    exactdot::mul_limbs::<8>(&m3_hi, &y3, &mut prod3);
    let mut d3 = [0u64; 16];
    for i in 0..9 {
        d3[i] = (prod3[6 + i] >> 16) | (prod3[7 + i] << 48);
    }
    d3[9] = prod3[15] >> 16;

    let mut s_16 = [
        0, 0, 0, 0, 0, 0, 0, 0, s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], s3[6], s3[7],
    ];
    if neg3 {
        let mut borrow = false;
        for i in 0..16 {
            let (v, b1) = s_16[i].overflowing_sub(d3[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            s_16[i] = v;
            borrow = b1 | b2;
        }
        if borrow {
            s_16 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 << 63];
        }
    } else {
        let mut carry = false;
        for i in 0..16 {
            let (v, c1) = s_16[i].overflowing_add(d3[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            s_16[i] = v;
            carry = c1 | c2;
        }
        if carry {
            s_16 = [u64::MAX; 16];
        }
    }
    (s_16, y3)
}

#[inline]
fn sqrt_inline_12(a: &[u64; 24]) -> [u64; 12] {
    let a_hi16: &[u64; 16] = a[8..24].try_into().unwrap();
    let (s_16, _y3) = sqrt_refine_s3_to_16(a_hi16);
    let s_12: [u64; 12] = s_16[4..16].try_into().unwrap();
    sqrt_finish::<12>(a, s_12)
}

#[inline]
fn sqrt_inline_16(a: &[u64; 32]) -> [u64; 16] {
    let a_hi16: &[u64; 16] = a[16..32].try_into().unwrap();
    let (mut s5, y3) = sqrt_refine_s3_to_16(a_hi16);

    // 814 -> 1024+ bits for s5 using sqr16 + mul4 (with top 4 limbs of y3, ~256 bits).
    let mut sq4 = [0u64; 32];
    exactdot::sqr_limbs::<16>(&s5, &mut sq4);
    let (neg4, mag4) = sub_limbs_signed::<32>(a, &sq4);
    let mut m4_hi = [0u64; 4];
    for i in 0..4 {
        m4_hi[i] = (mag4[15 + i] >> 32) | (mag4[16 + i] << 32);
    }
    let y3_hi = [y3[4], y3[5], y3[6], y3[7]];
    let mut prod4 = [0u64; 8];
    exactdot::mul_limbs::<4>(&m4_hi, &y3_hi, &mut prod4);
    let d4 = [
        (prod4[4] >> 32) | (prod4[5] << 32),
        (prod4[5] >> 32) | (prod4[6] << 32),
        (prod4[6] >> 32) | (prod4[7] << 32),
        prod4[7] >> 32,
    ];
    let s_old = s5;
    let clamped;
    if neg4 {
        let mut borrow = false;
        for i in 0..4 {
            let (v, b1) = s5[i].overflowing_sub(d4[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            s5[i] = v;
            borrow = b1 | b2;
        }
        let mut i = 4;
        while borrow && i < 16 {
            let (v, b) = s5[i].overflowing_sub(1);
            s5[i] = v;
            borrow = b;
            i += 1;
        }
        clamped = borrow;
        if borrow {
            s5 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 << 63];
        }
    } else {
        let mut carry = false;
        for i in 0..4 {
            let (v, c1) = s5[i].overflowing_add(d4[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            s5[i] = v;
            carry = c1 | c2;
        }
        let mut i = 4;
        while carry && i < 16 {
            let (v, c) = s5[i].overflowing_add(1);
            s5[i] = v;
            carry = c;
            i += 1;
        }
        clamped = carry;
        if carry {
            s5 = [u64::MAX; 16];
        }
    }
    if clamped {
        return sqrt_finish::<16>(a, s5);
    }

    // Reuse sq4 = s_old^2 via exact identity: s5^2 = (sq4 + d4^2) ± 2 * s_old * d4,
    // replacing a second 16×16 squaring (120 mulx) with 4× mul4 + 1× sqr4 (74 mulx).
    let mut d4_sq = [0u64; 8];
    exactdot::sqr_limbs::<4>(&d4, &mut d4_sq);
    let mut carry = false;
    for i in 0..8 {
        let (v, c1) = sq4[i].overflowing_add(d4_sq[i]);
        let (v, c2) = v.overflowing_add(carry as u64);
        sq4[i] = v;
        carry = c1 | c2;
    }
    let mut idx = 8;
    while carry && idx < 32 {
        let (v, c) = sq4[idx].overflowing_add(1);
        sq4[idx] = v;
        carry = c;
        idx += 1;
    }

    let mut t0 = [0u64; 8];
    let mut t1 = [0u64; 8];
    let mut t2 = [0u64; 8];
    let mut t3 = [0u64; 8];
    exactdot::mul_limbs::<4>(&[s_old[0], s_old[1], s_old[2], s_old[3]], &d4, &mut t0);
    exactdot::mul_limbs::<4>(&[s_old[4], s_old[5], s_old[6], s_old[7]], &d4, &mut t1);
    exactdot::mul_limbs::<4>(&[s_old[8], s_old[9], s_old[10], s_old[11]], &d4, &mut t2);
    exactdot::mul_limbs::<4>(&[s_old[12], s_old[13], s_old[14], s_old[15]], &d4, &mut t3);

    let mut p = [0u64; 20];
    p[0..4].copy_from_slice(&t0[0..4]);
    let mut pc = false;
    for i in 0..4 {
        let (v, c1) = t0[4 + i].overflowing_add(t1[i]);
        let (v, c2) = v.overflowing_add(pc as u64);
        p[4 + i] = v;
        pc = c1 | c2;
    }
    for i in 0..4 {
        let (v, c1) = t1[4 + i].overflowing_add(t2[i]);
        let (v, c2) = v.overflowing_add(pc as u64);
        p[8 + i] = v;
        pc = c1 | c2;
    }
    for i in 0..4 {
        let (v, c1) = t2[4 + i].overflowing_add(t3[i]);
        let (v, c2) = v.overflowing_add(pc as u64);
        p[12 + i] = v;
        pc = c1 | c2;
    }
    for i in 0..4 {
        let (v, c) = t3[4 + i].overflowing_add(pc as u64);
        p[16 + i] = v;
        pc = c;
    }

    let mut two_p = [0u64; 21];
    two_p[0] = p[0] << 1;
    for i in 1..20 {
        two_p[i] = (p[i] << 1) | (p[i - 1] >> 63);
    }
    two_p[20] = p[19] >> 63;

    if neg4 {
        let mut borrow = false;
        for i in 0..21 {
            let (v, b1) = sq4[i].overflowing_sub(two_p[i]);
            let (v, b2) = v.overflowing_sub(borrow as u64);
            sq4[i] = v;
            borrow = b1 | b2;
        }
        let mut idx = 21;
        while borrow && idx < 32 {
            let (v, b) = sq4[idx].overflowing_sub(1);
            sq4[idx] = v;
            borrow = b;
            idx += 1;
        }
    } else {
        let mut carry = false;
        for i in 0..21 {
            let (v, c1) = sq4[i].overflowing_add(two_p[i]);
            let (v, c2) = v.overflowing_add(carry as u64);
            sq4[i] = v;
            carry = c1 | c2;
        }
        let mut idx = 21;
        while carry && idx < 32 {
            let (v, c) = sq4[idx].overflowing_add(1);
            sq4[idx] = v;
            carry = c;
            idx += 1;
        }
    }

    sqrt_finish_with_sq::<16>(a, s5, &mut sq4)
}

impl<const N: usize> MpFloat<N> {
    pub const PRECISION_BITS: usize = N * 64;
    fn check_precision() {
        assert!(
            N > 0 && N <= (mpfr::PREC_MAX as usize) / 64,
            "invalid MPFR precision"
        );
    }
    // These descriptors must never escape the call that borrows their owner.
    fn descriptor(&self) -> mpfr::mpfr_t {
        Self::check_precision();
        unsafe {
            let mut d = MaybeUninit::uninit();
            mpfr::custom_init_set(
                d.as_mut_ptr(),
                self.kind,
                self.exponent as mpfr::exp_t,
                Self::PRECISION_BITS as _,
                self.limbs.as_ptr().cast_mut().cast(),
            );
            d.assume_init()
        }
    }
    fn output(f: impl FnOnce(*mut mpfr::mpfr_t)) -> Self {
        Self::try_output(f).expect("MPFR exponent range wider than i32")
    }
    fn try_output(f: impl FnOnce(*mut mpfr::mpfr_t)) -> Option<Self> {
        let mut result = Self::default();
        // Construct from the mutable borrow, never write through a shared reference.
        Self::check_precision();
        unsafe {
            let mut d = MaybeUninit::uninit();
            mpfr::custom_init(result.limbs.as_mut_ptr().cast(), Self::PRECISION_BITS as _);
            mpfr::custom_init_set(
                d.as_mut_ptr(),
                result.kind,
                0,
                Self::PRECISION_BITS as _,
                result.limbs.as_mut_ptr().cast(),
            );
            let mut d = d.assume_init();
            f(&mut d);
            result.kind = mpfr::custom_get_kind(&d);
            if result.kind.abs() == mpfr::REGULAR_KIND {
                result.exponent = i32::try_from(mpfr::custom_get_exp(&d)).ok()?;
            }
        }
        Some(result)
    }
    /// Adopt the value held by a native descriptor at this precision.
    ///
    /// Rounded to this precision; exact when the source is representable.
    ///
    /// # Panics
    /// If the source or rounded result has an exponent outside the compact i32 range.
    ///
    /// # Safety
    /// `desc` must be an initialized MPFR value with valid limb storage that
    /// remains readable and is not mutated for the duration of this call.
    pub unsafe fn from_mpfr_descriptor(desc: &mpfr::mpfr_t) -> Self {
        unsafe { Self::try_from_mpfr_descriptor(desc) }.expect("MPFR exponent range wider than i32")
    }

    /// Import a native value with the same rounding as [`Self::from_mpfr_descriptor`].
    /// Returns `None` when the source or rounded result has an exponent outside the i32 range.
    ///
    /// # Safety
    /// `desc` must be an initialized MPFR value with valid limb storage that
    /// remains readable and is not mutated for the duration of this call.
    pub unsafe fn try_from_mpfr_descriptor(desc: &mpfr::mpfr_t) -> Option<Self> {
        unsafe {
            if mpfr::regular_p(desc) != 0 && i32::try_from(mpfr::custom_get_exp(desc)).is_err() {
                return None;
            }
            Self::try_output(|r| {
                mpfr::set(r, desc, ROUND);
            })
        }
    }

    /// Lossless encoding: `(kind, exponent, limbs)`. Round-trips
    /// every representable state — finite values, ±0, ±inf, NaN — without
    /// text or f64 intermediates. Only the three public fields are exposed;
    /// no MPFR descriptor pointers are serialized.
    pub fn exact_encode(&self) -> (i32, i64, &[u64; N]) {
        (self.kind, self.exponent as i64, &self.limbs)
    }
    /// Inverse of [`Self::exact_encode`]. The caller must supply a triple produced
    /// at the same precision.
    ///
    /// # Panics
    /// If the exponent is outside the compact i32 range.
    pub fn exact_decode(kind: i32, exponent: i64, limbs: [u64; N]) -> Self {
        Self::try_exact_decode(kind, exponent, limbs).expect("MPFR exponent range wider than i32")
    }

    /// Decode a triple produced at this precision. Rejects exponents outside
    /// the compact i32 range, including those from older wide-exponent builds.
    pub fn try_exact_decode(kind: i32, exponent: i64, limbs: [u64; N]) -> Option<Self> {
        Self::check_precision();
        Some(Self {
            limbs,
            kind,
            exponent: i32::try_from(exponent).ok()?,
        })
    }

    /// Dot product accumulated exactly and rounded once at this precision
    /// (see `exactdot`). Non-finite operands keep [`Self::dot_fma_chain`].
    #[inline]
    pub fn dot_fma<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        exactdot::dot(pairs, |terms| Self::dot_fma_chain(terms))
    }

    /// Exact single-rounded triple product `a * b * c` for finite `MpFloat<N>`.
    pub fn exact_mul3(a: Self, b: Self, c: Self) -> Self {
        if ![a, b, c]
            .iter()
            .all(|v| matches!(v.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND))
        {
            return (a * b) * c;
        }
        if [a, b, c].iter().any(|v| v.kind.abs() == mpfr::ZERO_KIND) {
            return Self::default();
        }
        let neg = ((a.kind < 0) ^ (b.kind < 0)) ^ (c.kind < 0);
        let mut ab = vec![0u64; 2 * N];
        let mut abc = vec![0u64; 3 * N];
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
        let scale = i128::from(a.exponent)
            + i128::from(b.exponent)
            + i128::from(c.exponent)
            - 3 * (Self::PRECISION_BITS as i128);
        Self::from_scaled_i128(neg, &abc, scale)
    }

    fn from_scaled_i128(neg: bool, mag: &[u64], scale: i128) -> Self {
        let Some(top) = (0..mag.len()).rev().find(|&i| mag[i] != 0) else {
            return Self::default();
        };
        if scale > (i64::MAX / 2) as i128 {
            return Self::output(|r| unsafe {
                mpfr::set_inf(r, if neg { -1 } else { 1 });
            });
        }
        if scale < (i64::MIN / 2) as i128 {
            return Self::output(|r| unsafe {
                mpfr::set_zero(r, if neg { -1 } else { 1 });
            });
        }
        Self::from_scaled_integer(neg, &mag[..=top], scale as i64)
    }

    fn mul4_parts(a: Self, b: Self, c: Self, d: Self) -> (bool, Vec<u64>, i128) {
        let neg = ((a.kind < 0) ^ (b.kind < 0)) ^ ((c.kind < 0) ^ (d.kind < 0));
        let mut ab = vec![0u64; 2 * N];
        let mut cd = vec![0u64; 2 * N];
        let mut abcd = vec![0u64; 4 * N];
        unsafe {
            gmp::mpn_mul(
                ab.as_mut_ptr(),
                a.limbs.as_ptr(),
                N as _,
                b.limbs.as_ptr(),
                N as _,
            );
            gmp::mpn_mul(
                cd.as_mut_ptr(),
                c.limbs.as_ptr(),
                N as _,
                d.limbs.as_ptr(),
                N as _,
            );
            gmp::mpn_mul(
                abcd.as_mut_ptr(),
                ab.as_ptr(),
                (2 * N) as _,
                cd.as_ptr(),
                (2 * N) as _,
            );
        }
        let scale = i128::from(a.exponent)
            + i128::from(b.exponent)
            + i128::from(c.exponent)
            + i128::from(d.exponent)
            - 4 * (Self::PRECISION_BITS as i128);
        (neg, abcd, scale)
    }

    fn exact_mul4_shifted_i128(a: Self, b: Self, c: Self, d: Self, shift: i128) -> Self {
        if ![a, b, c, d]
            .iter()
            .all(|v| matches!(v.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND))
        {
            let sh = shift.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            return ((a * b) * (c * d)).scale_pow2(sh);
        }
        if [a, b, c, d].iter().any(|v| v.kind.abs() == mpfr::ZERO_KIND) {
            return Self::default();
        }
        let (neg, abcd, scale) = Self::mul4_parts(a, b, c, d);
        Self::from_scaled_i128(neg, &abcd, scale + shift)
    }

    /// Exact single-rounded four-factor product `a * b * c * d * 2^shift`.
    pub fn exact_mul4_shifted(a: Self, b: Self, c: Self, d: Self, shift: i64) -> Self {
        Self::exact_mul4_shifted_i128(a, b, c, d, i128::from(shift))
    }

    /// Exact single-rounded `0.5 * (wp * wq * (a1 * b1 + a2 * b2)) * 2^shift`.
    pub fn exact_half_sum_mul4_shifted(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        a2: Self,
        b2: Self,
        shift: i64,
    ) -> Self {
        Self::exact_half_sum_mul4_shifted2(wp, wq, a1, b1, shift, a2, b2, shift)
    }

    /// Exact single-rounded `0.5 * (wp * wq * a1 * b1 * 2^s1 + wp * wq * a2 * b2 * 2^s2)`.
    #[allow(clippy::too_many_arguments)]
    pub fn exact_half_sum_mul4_shifted2(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        s1: i64,
        a2: Self,
        b2: Self,
        s2: i64,
    ) -> Self {
        if ![wp, wq, a1, b1, a2, b2]
            .iter()
            .all(|v| matches!(v.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND))
        {
            return ((wp * wq) * ((a1 * b1).scale_pow2(s1) + (a2 * b2).scale_pow2(s2)))
                .scale_pow2(-1);
        }
        let is_zero = |v: Self| v.kind.abs() == mpfr::ZERO_KIND;
        let z1 = is_zero(wp) || is_zero(wq) || is_zero(a1) || is_zero(b1);
        let z2 = is_zero(wp) || is_zero(wq) || is_zero(a2) || is_zero(b2);
        if z1 && z2 {
            return Self::default();
        }
        if z1 {
            return Self::exact_mul4_shifted_i128(wp, wq, a2, b2, i128::from(s2) - 1);
        }
        if z2 {
            return Self::exact_mul4_shifted_i128(wp, wq, a1, b1, i128::from(s1) - 1);
        }
        let (n1, p1, raw_e1) = Self::mul4_parts(wp, wq, a1, b1);
        let (n2, p2, raw_e2) = Self::mul4_parts(wp, wq, a2, b2);
        let e1 = raw_e1 + i128::from(s1) - 1;
        let e2 = raw_e2 + i128::from(s2) - 1;
        let msb_of = |p: &[u64]| -> i128 {
            let tw = (0..p.len()).rev().find(|&w| p[w] != 0).unwrap();
            (tw * 64 + (63 - p[tw].leading_zeros() as usize)) as i128
        };
        let (m1, m2) = (e1 + msb_of(&p1), e2 + msb_of(&p2));
        let ((hn, hp, he, hm), (ln, lp, le, lm)) = if m1 >= m2 {
            ((n1, p1, e1, m1), (n2, p2, e2, m2))
        } else {
            ((n2, p2, e2, m2), (n1, p1, e1, m1))
        };
        let gap = hm - lm;
        let sticky_cut = (4 * Self::PRECISION_BITS + 64) as i128;
        if gap >= sticky_cut {
            let mut wide = vec![0u64; 4 * N + 1];
            let mut prev = 0u64;
            for i in 0..4 * N {
                wide[i] = (hp[i] << 2) | prev;
                prev = hp[i] >> 62;
            }
            wide[4 * N] = prev;
            if hn == ln {
                wide[0] |= 1;
            } else {
                let mut borrow = 1u128;
                for slot in &mut wide {
                    let cur = *slot as u128;
                    if cur >= borrow {
                        *slot = (cur - borrow) as u64;
                        break;
                    } else {
                        *slot = ((1u128 << 64) + cur - borrow) as u64;
                        borrow = 1;
                    }
                }
            }
            return Self::from_scaled_i128(hn, &wide, he - 2);
        }
        let base_e = he.min(le);
        let total_limbs = ((hm - base_e) as usize / 64) + 2;
        let place = |p: &[u64], sh_bits: usize| -> Vec<u64> {
            let mut out = vec![0u64; total_limbs];
            let w = sh_bits / 64;
            let s = sh_bits % 64;
            let mut prev = 0u64;
            for (idx, &val) in p.iter().enumerate() {
                if s == 0 {
                    if val != 0 {
                        out[w + idx] = val;
                    }
                } else {
                    let word = (val << s) | prev;
                    prev = val >> (64 - s);
                    if word != 0 {
                        out[w + idx] = word;
                    }
                }
            }
            if s != 0 && prev != 0 {
                out[w + p.len()] = prev;
            }
            out
        };
        let a = place(&hp, (he - base_e) as usize);
        let b = place(&lp, (le - base_e) as usize);
        let mut res = vec![0u64; total_limbs];
        let res_neg = if hn == ln {
            let mut carry = 0u128;
            for i in 0..total_limbs {
                let s = (a[i] as u128) + (b[i] as u128) + carry;
                res[i] = s as u64;
                carry = s >> 64;
            }
            hn
        } else {
            let mut cmp = std::cmp::Ordering::Equal;
            for i in (0..total_limbs).rev() {
                if a[i] != b[i] {
                    cmp = a[i].cmp(&b[i]);
                    break;
                }
            }
            if cmp == std::cmp::Ordering::Equal {
                return Self::default();
            }
            let (big, small, neg) = if cmp == std::cmp::Ordering::Greater {
                (&a, &b, hn)
            } else {
                (&b, &a, ln)
            };
            let mut borrow = 0u128;
            for i in 0..total_limbs {
                let bv = (small[i] as u128) + borrow;
                let av = big[i] as u128;
                if av >= bv {
                    res[i] = (av - bv) as u64;
                    borrow = 0;
                } else {
                    res[i] = ((1u128 << 64) + av - bv) as u64;
                    borrow = 1;
                }
            }
            neg
        };
        Self::from_scaled_i128(res_neg, &res, base_e)
    }

    /// Exact dot product for pure, zero-allocation-clone repeatable iterators
    /// (streams directly in O(1) auxiliary memory even across wide spreads).
    #[inline]
    pub fn dot_fma_repeatable<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        exactdot::dot_repeatable(pairs, |terms| Self::dot_fma_chain(terms))
    }

    /// Two exact dot products sharing the left factor `a`, rounded once each.
    #[inline]
    pub fn dot_fma_pair<'a, I>(triples: I) -> (Self, Self)
    where
        I: IntoIterator<Item = (&'a Self, &'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        exactdot::dot_pair(triples, |terms| Self::dot_fma_chain(terms))
    }

    /// Correctly rounded sum of exactly two products. MPFR evaluates the
    /// unrounded products together, avoiding the general dot accumulator.
    #[inline]
    pub fn dot_fma2(a: &Self, b: &Self, c: &Self, d: &Self) -> Self {
        if [a, b, c, d]
            .iter()
            .any(|v| !matches!(v.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND))
        {
            return Self::dot_fma_chain([(a, b), (c, d)]);
        }
        let ab_reg = a.kind.abs() == mpfr::REGULAR_KIND && b.kind.abs() == mpfr::REGULAR_KIND;
        let cd_reg = c.kind.abs() == mpfr::REGULAR_KIND && d.kind.abs() == mpfr::REGULAR_KIND;
        if !ab_reg && cd_reg {
            return *c * *d;
        }
        if ab_reg && !cd_reg {
            return *a * *b;
        }
        let fmma = || {
            let (a, b, c, d) = (
                a.descriptor(),
                b.descriptor(),
                c.descriptor(),
                d.descriptor(),
            );
            Self::output(|r| unsafe {
                let inex = mpfr::fmma(r, &a, &b, &c, &d, ROUND);
                // Guard against MPFR returning an unclamped exponent on underflow.
                mpfr::check_range(r, inex, ROUND);
            })
        };
        // The narrow exact kernel declines to fmma, preserving one rounding.
        // Zero operands use MPFR so the sign of an all-zero sum is retained.
        if N <= exactdot::INLINE_N && ab_reg && cd_reg {
            Self::fmma_regular(a, b, c, d)
                .unwrap_or_else(|| exactdot::dot([(a, b), (c, d)], |_| fmma()))
        } else {
            fmma()
        }
    }

    /// Accumulate products in iterator order, rounding each FMA at this precision.
    /// The accumulator owns its storage and never aliases an input operand.
    pub fn dot_fma_chain<'a>(pairs: impl IntoIterator<Item = (&'a Self, &'a Self)>) -> Self {
        Self::output(|r| {
            for (a, b) in pairs {
                let x = a.descriptor();
                let y = b.descriptor();
                // MPFR permits the destination to alias an input. Here only the
                // previous accumulator is reused; input limb arrays stay read-only.
                unsafe {
                    mpfr::fma(r, &x, &y, r, ROUND);
                }
            }
        })
    }

    /// Correctly rounded Euclidean norm, without squaring at the input scale.
    pub fn hypot(self, other: Self) -> Self {
        self.binary(other, mpfr::hypot)
    }

    /// Exact scaling by `2^shift` in one MPFR step.
    ///
    /// `mpfr_mul_2si` is exact while the result stays in the exponent range,
    /// so no rounding is introduced beyond the destination precision already
    /// in force; out-of-range results round once to infinity or zero. Where
    /// `c_long` is narrower than `i64`, two exact half-steps cover the full
    /// `shift` range with the same semantics.
    #[inline]
    pub fn scale_pow2(self, shift: i64) -> Self {
        if shift == 0 || self.kind.abs() != mpfr::REGULAR_KIND {
            return self;
        }
        if let Some(e) = (self.exponent as i64).checked_add(shift) {
            if Self::exponent_in_range(e) {
                return Self {
                    exponent: e as i32,
                    ..self
                };
            }
        }
        match std::os::raw::c_long::try_from(shift) {
            Ok(n) => {
                let d = self.descriptor();
                Self::output(|r| unsafe {
                    mpfr::mul_2si(r, &d, n, ROUND);
                })
            }
            Err(_) => self.scale_pow2(shift / 2).scale_pow2(shift - shift / 2),
        }
    }

    fn unary(
        self,
        f: unsafe extern "C" fn(*mut mpfr::mpfr_t, *const mpfr::mpfr_t, mpfr::rnd_t) -> i32,
    ) -> Self {
        let a = self.descriptor();
        Self::output(|r| unsafe {
            f(r, &a, ROUND);
        })
    }
    /// Correctly rounded (nearest-even) product of two regular values,
    /// rounded inline after the limb product. Round-to-nearest
    /// has one answer, so this equals `mpfr_mul` bit for bit; `None` (zero,
    /// infinity, NaN, wider mantissas, exponents near the MPFR range limits)
    /// leaves the product to MPFR.
    #[inline]
    fn mul_regular(&self, b: &Self) -> Option<Self> {
        // Inline rounding wins through 19 limbs on Apple M4 (512 bits: 35 vs
        // 46 ns, 1216 bits: 142 vs 152 ns); MPFR is faster at 32 limbs.
        if N > 20 || self.kind.abs() != mpfr::REGULAR_KIND || b.kind.abs() != mpfr::REGULAR_KIND {
            return None;
        }
        // Bound inline exponent arithmetic; current MPFR limits are checked
        // after rounding.
        const SAFE: i64 = 1 << 29;
        let e = self.exponent as i64 + b.exponent as i64;
        if !(-SAFE..=SAFE).contains(&e) {
            return None;
        }
        let a_single = self.limbs[0] == 0 && self.limbs[..N - 1].iter().all(|&l| l == 0);
        let b_single = b.limbs[0] == 0 && b.limbs[..N - 1].iter().all(|&l| l == 0);
        let other = if a_single && self.limbs[N - 1] == 1 << 63 {
            Some(b)
        } else if b_single && b.limbs[N - 1] == 1 << 63 {
            Some(self)
        } else {
            None
        };
        if let Some(other) = other {
            let exponent = e - 1;
            if !Self::exponent_in_range(exponent) {
                return None;
            }
            let negative = (self.kind < 0) != (b.kind < 0);
            return Some(Self {
                kind: if negative {
                    -mpfr::REGULAR_KIND
                } else {
                    mpfr::REGULAR_KIND
                },
                exponent: exponent as i32,
                ..*other
            });
        }
        if N >= 4 && (a_single || b_single) {
            let negative = (self.kind < 0) != (b.kind < 0);
            return if b_single {
                Self::mul_nx1_round(&self.limbs, b.limbs[N - 1], e, negative)
            } else {
                Self::mul_nx1_round(&b.limbs, self.limbs[N - 1], e, negative)
            };
        }
        #[cfg(target_arch = "x86_64")]
        if (N == 4 || N == 8 || N == 12 || N == 16) && exactdot::x86_fast() {
            if N == 4 {
                let prod = if std::ptr::eq(self, b) {
                    unsafe { exactdot::x86_sqr4(self.limbs.as_ptr()) }
                } else {
                    unsafe { exactdot::x86_mul4(self.limbs.as_ptr(), b.limbs.as_ptr()) }
                };
                return self.round_product(b, &prod, e);
            } else if N == 8 {
                let prod = if std::ptr::eq(self, b) {
                    unsafe { exactdot::x86_sqr8(self.limbs.as_ptr()) }
                } else {
                    unsafe { exactdot::x86_mul8(self.limbs.as_ptr(), b.limbs.as_ptr()) }
                };
                return self.round_product(b, &prod, e);
            } else if N == 12 {
                let prod = if std::ptr::eq(self, b) {
                    unsafe { exactdot::x86_sqr12(self.limbs.as_ptr()) }
                } else {
                    unsafe { exactdot::x86_mul12(self.limbs.as_ptr(), b.limbs.as_ptr()) }
                };
                return self.round_product(b, &prod, e);
            } else {
                let prod = if std::ptr::eq(self, b) {
                    unsafe { exactdot::x86_sqr16(self.limbs.as_ptr()) }
                } else {
                    unsafe { exactdot::x86_mul16(self.limbs.as_ptr(), b.limbs.as_ptr()) }
                };
                return self.round_product(b, &prod, e);
            }
        }
        if N > exactdot::SCHOOLBOOK_N {
            // GMP writes all 2N product limbs: no buffer clearing.
            let mut buf = MaybeUninit::<[u64; 2 * exactdot::MAX_N]>::uninit();
            let ptr = buf.as_mut_ptr().cast::<u64>();
            // SAFETY: the buffer holds 2N <= 2*MAX_N limbs and does not overlap
            // the operands; mpn_mul_n initializes exactly those 2N limbs, and
            // only they are referenced afterwards.
            let prod = unsafe {
                exactdot::mpn_mul_n::<N>(ptr, self.limbs.as_ptr(), b.limbs.as_ptr());
                std::slice::from_raw_parts(ptr, 2 * N)
            };
            return self.round_product(b, prod, e);
        }
        // `mul_limbs` writes all `2 * N` limbs without reading prior values.
        let mut prod = [0u64; 2 * exactdot::SCHOOLBOOK_N];
        let prod = &mut prod[..2 * N];
        exactdot::mul_limbs::<N>(&self.limbs, &b.limbs, prod);
        self.round_product(b, prod, e)
    }
    /// Whether `e` lies in MPFR's exponent range. Nothing in this workspace
    /// narrows the default range ±(2^30 - 1), which holds every result of
    /// the inline kernels; checked once per thread to stay faithful to MPFR's
    /// thread-local emin/emax.
    #[inline]
    fn exponent_in_range(e: i64) -> bool {
        const DEFAULT: i64 = (1 << 30) - 1;
        std::thread_local! {
            static RANGE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
        }
        if (-DEFAULT..=DEFAULT).contains(&e) {
            let cached = RANGE.with(|c| c.get());
            match cached {
                1 => return true,
                0 => {
                    let default = unsafe {
                        mpfr::get_emin() as i64 <= -DEFAULT && mpfr::get_emax() as i64 >= DEFAULT
                    };
                    RANGE.with(|c| c.set(if default { 1 } else { 2 }));
                    if default {
                        return true;
                    }
                }
                _ => {}
            }
        }
        // A stored exponent is an i32 (see `MpFloat`).
        i32::try_from(e).is_ok()
            && unsafe { mpfr::get_emin() as i64 <= e && e <= mpfr::get_emax() as i64 }
    }
    /// Exact square `self * self` rounded once to nearest-even, dispatching
    /// directly to dedicated BMI2+ADX squaring kernels (`x86_sqr4/8/12/16`).
    #[inline]
    pub fn sqr(&self) -> Self {
        self.mul_regular(self).unwrap_or_else(|| *self * *self)
    }
    /// Exact `N × 1` product (`a * scalar`, where `scalar` sits at the top limb
    /// of a single-limb operand such as any `f64` or small integer) rounded once
    /// to nearest-even. Uses `N` 64×64 multiplies instead of `N^2` and avoids
    /// scanning the `N - 1` identically zero low limbs.
    #[inline]
    fn mul_nx1_round(a: &[u64; N], scalar: u64, mut e: i64, negative: bool) -> Option<Self> {
        let mut p = [0u64; 21];
        let mut carry = 0u64;
        for i in 0..N {
            let prod = a[i] as u128 * scalar as u128 + carry as u128;
            p[i] = prod as u64;
            carry = (prod >> 64) as u64;
        }
        p[N] = carry;
        let mut limbs = [0u64; N];
        let (round, sticky);
        if p[N] >> 63 == 0 {
            for i in 0..N {
                limbs[i] = (p[i + 1] << 1) | (p[i] >> 63);
            }
            round = ((p[0] >> 62) & 1) != 0;
            sticky = (p[0] << 2) != 0;
            e -= 1;
        } else {
            limbs.copy_from_slice(&p[1..=N]);
            round = (p[0] >> 63) != 0;
            sticky = (p[0] << 1) != 0;
        }
        if round && (sticky || limbs[0] & 1 == 1) {
            let mut c = true;
            for limb in limbs.iter_mut() {
                let (v, ov) = limb.overflowing_add(c as u64);
                *limb = v;
                c = ov;
                if !c {
                    break;
                }
            }
            if c {
                limbs[N - 1] = 1 << 63;
                e += 1;
            }
        }
        if !Self::exponent_in_range(e) {
            return None;
        }
        Some(Self {
            limbs,
            kind: if negative {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            },
            exponent: e as i32,
        })
    }
    /// Normalize and round an exact `2N`-limb product to nearest-even.
    #[inline(always)]
    fn round_product(&self, b: &Self, prod: &[u64], mut e: i64) -> Option<Self> {
        // 0.Ma * 0.Mb lies in [1/4, 1): normalize by at most one bit without
        // mutating `prod` or shifting the lower N-1 sticky limbs.
        let prod = &prod[..2 * N];
        let mut limbs = [0u64; N];
        let (round, sticky);
        if prod[2 * N - 1] >> 63 == 0 {
            for i in 0..N {
                limbs[i] = (prod[N + i] << 1) | (prod[N + i - 1] >> 63);
            }
            round = ((prod[N - 1] >> 62) & 1) != 0;
            sticky = (prod[N - 1] << 2) != 0 || prod[..N - 1].iter().any(|&l| l != 0);
            e -= 1;
        } else {
            limbs.copy_from_slice(&prod[N..]);
            round = (prod[N - 1] >> 63) != 0;
            sticky = (prod[N - 1] << 1) != 0 || prod[..N - 1].iter().any(|&l| l != 0);
        }
        if round && (sticky || limbs[0] & 1 == 1) {
            let mut carry = true;
            for limb in limbs.iter_mut() {
                let (v, c) = limb.overflowing_add(carry as u64);
                *limb = v;
                carry = c;
                if !carry {
                    break;
                }
            }
            if carry {
                // Rounded up to 1.0: the mantissa becomes 0.1000... one binade up.
                limbs[N - 1] = 1 << 63;
                e += 1;
            }
        }
        if !Self::exponent_in_range(e) {
            return None;
        }
        let negative = (self.kind < 0) != (b.kind < 0);
        Some(Self {
            limbs,
            kind: if negative {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            },
            exponent: e as i32,
        })
    }
    /// One exact product plus an exact addend in a bounded limb window.
    #[inline]
    fn fma_regular(&self, a: &Self, b: &Self) -> Option<Self> {
        let sk = self.kind.abs();
        let ak = a.kind.abs();
        let bk = b.kind.abs();
        if bk == mpfr::ZERO_KIND {
            if sk == mpfr::REGULAR_KIND && ak == mpfr::REGULAR_KIND {
                return if N <= 16 { self.mul_regular(a) } else { None };
            }
            if (sk == mpfr::ZERO_KIND || sk == mpfr::REGULAR_KIND)
                && (ak == mpfr::ZERO_KIND || ak == mpfr::REGULAR_KIND)
            {
                let prod_neg = (self.kind < 0) != (a.kind < 0);
                let neg = prod_neg && (b.kind < 0);
                return Some(Self {
                    limbs: [0; N],
                    kind: if neg {
                        -mpfr::ZERO_KIND
                    } else {
                        mpfr::ZERO_KIND
                    },
                    exponent: 0,
                });
            }
            return None;
        }
        if sk == mpfr::ZERO_KIND || ak == mpfr::ZERO_KIND {
            if bk == mpfr::REGULAR_KIND
                && (sk == mpfr::ZERO_KIND || sk == mpfr::REGULAR_KIND)
                && (ak == mpfr::ZERO_KIND || ak == mpfr::REGULAR_KIND)
            {
                return Some(*b);
            }
            return None;
        }
        // The lean window below beats `mpfr_fma` through 16 limbs.
        if N > 16
            || sk != mpfr::REGULAR_KIND
            || ak != mpfr::REGULAR_KIND
            || bk != mpfr::REGULAR_KIND
        {
            return None;
        }
        const SAFE: i64 = 1 << 29;
        if !(-SAFE..=SAFE).contains(&(self.exponent as i64))
            || !(-SAFE..=SAFE).contains(&(a.exponent as i64))
            || !(-SAFE..=SAFE).contains(&(b.exponent as i64))
        {
            return None;
        }
        let p = Self::PRECISION_BITS as i64;
        let ep = self.exponent as i64 + a.exponent as i64;
        let d = ep - b.exponent as i64;
        // When |self * a| < 2^ep <= 2^(b.exp - p - 2), the product is strictly
        // below half of the smaller ULP around `b`, so nearest-even is `*b`.
        if d <= -(p + 2) {
            return Some(*b);
        }
        let sx = (self.kind < 0) != (a.kind < 0);
        let sy = b.kind < 0;
        if d <= -64 {
            return Self::fma_b_dominant(
                &self.limbs,
                &a.limbs,
                &b.limbs,
                sx,
                sy,
                d,
                b.exponent as i64,
            );
        }
        if d <= p {
            let sp = ep - 2 * p;
            return Self::fma_low(&self.limbs, &a.limbs, &b.limbs, sx, sy, d, sp);
        }
        Self::fma_prod_dominant(&self.limbs, &a.limbs, &b.limbs, sx, sy, d, ep)
    }
    /// `fma_regular` when `-(p + 1) <= d <= -64`: the addend strictly dominates
    /// the product by at least 63 bits, so `z` stays fixed in `buf[1..N+1]` and
    /// only the top `<= N` limbs of `prod >> rshift` are combined with an exact
    /// sticky bit. Zero TLS access and at most 1 bit of carry/borrow.
    #[inline]
    fn fma_b_dominant(
        x: &[u64; N],
        y: &[u64; N],
        z: &[u64; N],
        sx: bool,
        sy: bool,
        d: i64,
        b_exp: i64,
    ) -> Option<Self> {
        let mut prod_storage = MaybeUninit::<[u64; 32]>::uninit();
        let prod = unsafe {
            let ptr = prod_storage.as_mut_ptr().cast::<u64>();
            let slice = std::slice::from_raw_parts_mut(ptr, 2 * N);
            if std::ptr::eq(x, y) {
                exactdot::sqr_limbs::<N>(x, slice);
            } else {
                exactdot::mul_limbs::<N>(x, y, slice);
            }
            &*slice
        };
        let p = 64 * N as i64;
        let rshift = (p - 64 - d) as usize;
        let q = rshift / 64; // in [N, 2*N - 1]
        let r = (rshift % 64) as u32;
        let len = 2 * N - q; // in [1, N]

        let mut sticky = prod[..q].iter().any(|&v| v != 0);
        if r != 0 && (prod[q] & ((1u64 << r) - 1)) != 0 {
            sticky = true;
        }

        let mut buf_storage = MaybeUninit::<[u64; 18]>::uninit();
        let buf = unsafe {
            let ptr = buf_storage.as_mut_ptr().cast::<u64>();
            *ptr = 0;
            std::ptr::copy_nonoverlapping(z.as_ptr(), ptr.add(1), N);
            *ptr.add(N + 1) = 0;
            std::slice::from_raw_parts_mut(ptr, N + 2)
        };

        if sx == sy {
            let mut carry = false;
            if r == 0 {
                for i in 0..len {
                    let (v, c1) = buf[i].overflowing_add(prod[q + i]);
                    let (v, c2) = v.overflowing_add(carry as u64);
                    buf[i] = v;
                    carry = c1 | c2;
                }
            } else {
                let inv_r = 64 - r;
                for i in 0..len - 1 {
                    let qi = (prod[q + i] >> r) | (prod[q + i + 1] << inv_r);
                    let (v, c1) = buf[i].overflowing_add(qi);
                    let (v, c2) = v.overflowing_add(carry as u64);
                    buf[i] = v;
                    carry = c1 | c2;
                }
                {
                    let qi = prod[2 * N - 1] >> r;
                    let (v, c1) = buf[len - 1].overflowing_add(qi);
                    let (v, c2) = v.overflowing_add(carry as u64);
                    buf[len - 1] = v;
                    carry = c1 | c2;
                }
            }
            let mut i = len;
            while carry {
                let (v, o) = buf[i].overflowing_add(1);
                buf[i] = v;
                carry = o;
                i += 1;
            }
        } else {
            let mut borrow = sticky;
            if r == 0 {
                for i in 0..len {
                    let (v, b1) = buf[i].overflowing_sub(prod[q + i]);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    buf[i] = v;
                    borrow = b1 | b2;
                }
            } else {
                let inv_r = 64 - r;
                for i in 0..len - 1 {
                    let qi = (prod[q + i] >> r) | (prod[q + i + 1] << inv_r);
                    let (v, b1) = buf[i].overflowing_sub(qi);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    buf[i] = v;
                    borrow = b1 | b2;
                }
                {
                    let qi = prod[2 * N - 1] >> r;
                    let (v, b1) = buf[len - 1].overflowing_sub(qi);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    buf[len - 1] = v;
                    borrow = b1 | b2;
                }
            }
            let mut i = len;
            while borrow {
                let (v, o) = buf[i].overflowing_sub(1);
                buf[i] = v;
                borrow = o;
                i += 1;
            }
        }

        let mut limbs = [0u64; N];
        let (mut exp_delta, round_bit, low_sticky) = if buf[N + 1] != 0 {
            for l in 0..N {
                limbs[l] = (buf[1 + l] >> 1) | (buf[2 + l] << 63);
            }
            (1i64, (buf[1] & 1) != 0, buf[0] != 0)
        } else if (buf[N] >> 63) != 0 {
            limbs.copy_from_slice(&buf[1..=N]);
            (
                0i64,
                (buf[0] >> 63) != 0,
                (buf[0] & ((1u64 << 63) - 1)) != 0,
            )
        } else {
            for l in 0..N {
                limbs[l] = (buf[1 + l] << 1) | (buf[l] >> 63);
            }
            (
                -1i64,
                ((buf[0] >> 62) & 1) != 0,
                (buf[0] & ((1u64 << 62) - 1)) != 0,
            )
        };

        if round_bit && ((limbs[0] & 1) != 0 || low_sticky || sticky) {
            let (v, mut carry) = limbs[0].overflowing_add(1);
            limbs[0] = v;
            if carry {
                for limb in &mut limbs[1..] {
                    let (v, o) = limb.overflowing_add(1);
                    *limb = v;
                    carry = o;
                    if !carry {
                        break;
                    }
                }
                if carry {
                    limbs[N - 1] = 1u64 << 63;
                    exp_delta += 1;
                }
            }
        }

        let exponent = b_exp + exp_delta;
        if !Self::exponent_in_range(exponent) {
            return None;
        }
        Some(Self {
            limbs,
            kind: if sy {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            },
            exponent: exponent as i32,
        })
    }
    /// `fma_regular` when `d > p`: the product strictly dominates the addend by
    /// at least `p - 1` bits, so `prod` stays in place in 2N stack limbs and
    /// `z >> (d - p)` is added/subtracted into the low limbs with an exact
    /// sticky bit. Never carries out of 2N limbs; MSB has 0, 1, or 2 leading
    /// zeros.
    #[inline]
    fn fma_prod_dominant(
        x: &[u64; N],
        y: &[u64; N],
        z: &[u64; N],
        sx: bool,
        sy: bool,
        d: i64,
        ep: i64,
    ) -> Option<Self> {
        let mut prod_storage = MaybeUninit::<[u64; 32]>::uninit();
        let prod = unsafe {
            let ptr = prod_storage.as_mut_ptr().cast::<u64>();
            let slice = std::slice::from_raw_parts_mut(ptr, 2 * N);
            if std::ptr::eq(x, y) {
                exactdot::sqr_limbs::<N>(x, slice);
            } else {
                exactdot::mul_limbs::<N>(x, y, slice);
            }
            slice
        };
        let p = 64 * N as i64;
        let rshift = (d - p) as u64;
        let sticky = if rshift >= p as u64 {
            if sx != sy {
                for limb in prod.iter_mut() {
                    let (v, o) = limb.overflowing_sub(1);
                    *limb = v;
                    if !o {
                        break;
                    }
                }
            }
            true
        } else {
            let rshift = rshift as usize;
            let q = rshift / 64; // in [0, N - 1]
            let r = (rshift % 64) as u32;
            let len = N - q; // in [1, N]
            let mut s = z[..q].iter().any(|&v| v != 0);
            if r != 0 && (z[q] & ((1u64 << r) - 1)) != 0 {
                s = true;
            }
            if sx == sy {
                let mut carry = false;
                if r == 0 {
                    for i in 0..len {
                        let (v, c1) = prod[i].overflowing_add(z[q + i]);
                        let (v, c2) = v.overflowing_add(carry as u64);
                        prod[i] = v;
                        carry = c1 | c2;
                    }
                } else {
                    let inv_r = 64 - r;
                    for i in 0..len - 1 {
                        let qi = (z[q + i] >> r) | (z[q + i + 1] << inv_r);
                        let (v, c1) = prod[i].overflowing_add(qi);
                        let (v, c2) = v.overflowing_add(carry as u64);
                        prod[i] = v;
                        carry = c1 | c2;
                    }
                    {
                        let qi = z[N - 1] >> r;
                        let (v, c1) = prod[len - 1].overflowing_add(qi);
                        let (v, c2) = v.overflowing_add(carry as u64);
                        prod[len - 1] = v;
                        carry = c1 | c2;
                    }
                }
                let mut i = len;
                while carry {
                    let (v, o) = prod[i].overflowing_add(1);
                    prod[i] = v;
                    carry = o;
                    i += 1;
                }
            } else {
                let mut borrow = s;
                if r == 0 {
                    for i in 0..len {
                        let (v, b1) = prod[i].overflowing_sub(z[q + i]);
                        let (v, b2) = v.overflowing_sub(borrow as u64);
                        prod[i] = v;
                        borrow = b1 | b2;
                    }
                } else {
                    let inv_r = 64 - r;
                    for i in 0..len - 1 {
                        let qi = (z[q + i] >> r) | (z[q + i + 1] << inv_r);
                        let (v, b1) = prod[i].overflowing_sub(qi);
                        let (v, b2) = v.overflowing_sub(borrow as u64);
                        prod[i] = v;
                        borrow = b1 | b2;
                    }
                    {
                        let qi = z[N - 1] >> r;
                        let (v, b1) = prod[len - 1].overflowing_sub(qi);
                        let (v, b2) = v.overflowing_sub(borrow as u64);
                        prod[len - 1] = v;
                        borrow = b1 | b2;
                    }
                }
                let mut i = len;
                while borrow {
                    let (v, o) = prod[i].overflowing_sub(1);
                    prod[i] = v;
                    borrow = o;
                    i += 1;
                }
            }
            s
        };

        let lz = prod[2 * N - 1].leading_zeros();
        let mut limbs = [0u64; N];
        let (round_bit, low_sticky) = if lz == 0 {
            limbs.copy_from_slice(&prod[N..2 * N]);
            (
                (prod[N - 1] >> 63) != 0,
                (prod[N - 1] & ((1u64 << 63) - 1)) != 0 || prod[..N - 1].iter().any(|&v| v != 0),
            )
        } else {
            let rshift_prev = 64 - lz;
            for l in 0..N {
                limbs[l] = (prod[N + l] << lz) | (prod[N + l - 1] >> rshift_prev);
            }
            let rb = 63 - lz;
            (
                ((prod[N - 1] >> rb) & 1) != 0,
                (prod[N - 1] & ((1u64 << rb) - 1)) != 0 || prod[..N - 1].iter().any(|&v| v != 0),
            )
        };

        let mut exponent = ep - lz as i64;
        if round_bit && ((limbs[0] & 1) != 0 || low_sticky || sticky) {
            let (v, mut carry) = limbs[0].overflowing_add(1);
            limbs[0] = v;
            if carry {
                for limb in &mut limbs[1..] {
                    let (v, o) = limb.overflowing_add(1);
                    *limb = v;
                    carry = o;
                    if !carry {
                        break;
                    }
                }
                if carry {
                    limbs[N - 1] = 1u64 << 63;
                    exponent += 1;
                }
            }
        }

        if !Self::exponent_in_range(exponent) {
            return None;
        }
        Some(Self {
            limbs,
            kind: if sx {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            },
            exponent: exponent as i32,
        })
    }
    /// `fma_regular` when the product's low end sets the scale (`d <= p`).
    /// The full product stays in place and only the N+1 limbs that the
    /// shifted addend touches are added, so the product is never shifted.
    /// One nearest-even rounding reads the top limbs and a sticky scan;
    /// results outside MPFR's exponent range return `None` for MPFR.
    #[inline]
    fn fma_low(
        x: &[u64; N],
        y: &[u64; N],
        z: &[u64; N],
        sx: bool,
        sy: bool,
        d: i64,
        scale: i64,
    ) -> Option<Self> {
        let w = 2 * N + 2;
        let mut storage = MaybeUninit::<[u64; 34]>::uninit();
        let buf = unsafe {
            let ptr = storage.as_mut_ptr().cast::<u64>();
            let slice = std::slice::from_raw_parts_mut(ptr, 2 * N);
            if std::ptr::eq(x, y) {
                exactdot::sqr_limbs::<N>(x, slice);
            } else {
                exactdot::mul_limbs::<N>(x, y, slice);
            }
            *ptr.add(2 * N) = 0;
            *ptr.add(2 * N + 1) = 0;
            std::slice::from_raw_parts_mut(ptr, w)
        };
        {
            // The addend is z·2^s with s = p - d in [0, p+63]: limbs q..=q+N.
            let s = (64 * N as i64 - d) as usize;
            let (q, r) = (s / 64, (s % 64) as u32);
            // The sum is below 2^(128N+128), so carries and borrows stay
            // inside the 2N+2 limbs.
            let negative = if sx == sy {
                let (top, carry) = if r == 0 {
                    let mut carry = false;
                    for i in 0..N {
                        let (v, c1) = buf[q + i].overflowing_add(z[i]);
                        let (v, c2) = v.overflowing_add(carry as u64);
                        buf[q + i] = v;
                        carry = c1 | c2;
                    }
                    (0u64, carry)
                } else {
                    let inv_r = 64 - r;
                    let (v, mut carry) = buf[q].overflowing_add(z[0] << r);
                    buf[q] = v;
                    for i in 1..N {
                        let zi = (z[i] << r) | (z[i - 1] >> inv_r);
                        let (v, c1) = buf[q + i].overflowing_add(zi);
                        let (v, c2) = v.overflowing_add(carry as u64);
                        buf[q + i] = v;
                        carry = c1 | c2;
                    }
                    (z[N - 1] >> inv_r, carry)
                };
                let (mut i, mut carry) = (q + N, top + carry as u64);
                while carry != 0 {
                    let (v, o) = buf[i].overflowing_add(carry);
                    buf[i] = v;
                    carry = o as u64;
                    i += 1;
                }
                sx
            } else {
                let (top, borrow) = if r == 0 {
                    let mut borrow = false;
                    for i in 0..N {
                        let (v, b1) = buf[q + i].overflowing_sub(z[i]);
                        let (v, b2) = v.overflowing_sub(borrow as u64);
                        buf[q + i] = v;
                        borrow = b1 | b2;
                    }
                    (0u64, borrow)
                } else {
                    let inv_r = 64 - r;
                    let (v, mut borrow) = buf[q].overflowing_sub(z[0] << r);
                    buf[q] = v;
                    for i in 1..N {
                        let zi = (z[i] << r) | (z[i - 1] >> inv_r);
                        let (v, b1) = buf[q + i].overflowing_sub(zi);
                        let (v, b2) = v.overflowing_sub(borrow as u64);
                        buf[q + i] = v;
                        borrow = b1 | b2;
                    }
                    (z[N - 1] >> inv_r, borrow)
                };
                let (mut i, mut borrow) = (q + N, top + borrow as u64);
                while borrow != 0 && i < w {
                    let (v, o) = buf[i].overflowing_sub(borrow);
                    buf[i] = v;
                    borrow = o as u64;
                    i += 1;
                }
                if borrow != 0 {
                    // The addend dominates: two's-complement negation.
                    let mut carry = 1u64;
                    for limb in buf.iter_mut() {
                        let (v, o) = (!*limb).overflowing_add(carry);
                        *limb = v;
                        carry = o as u64;
                    }
                    sy
                } else {
                    sx
                }
            };
            let Some(t) = buf.iter().rposition(|&l| l != 0) else {
                return Some(Self::default());
            };
            let p = 64 * N as i64;
            let bits = 64 * t as i64 + 64 - buf[t].leading_zeros() as i64;
            let mut shift = bits - p;
            let mut limbs = [0u64; N];
            if shift <= 0 {
                let k = (-shift) as usize;
                let (kq, kr) = (k / 64, (k % 64) as u32);
                if kr == 0 {
                    limbs[kq..N].copy_from_slice(&buf[..N - kq]);
                } else {
                    let inv_kr = 64 - kr;
                    limbs[kq] = buf[0] << kr;
                    for i in kq + 1..N {
                        let src = i - kq;
                        limbs[i] = (buf[src] << kr) | (buf[src - 1] >> inv_kr);
                    }
                }
            } else {
                let (sq, sr) = ((shift / 64) as usize, (shift % 64) as u32);
                if sr == 0 {
                    limbs.copy_from_slice(&buf[sq..sq + N]);
                } else {
                    let inv_sr = 64 - sr;
                    for l in 0..N - 1 {
                        limbs[l] = (buf[sq + l] >> sr) | (buf[sq + l + 1] << inv_sr);
                    }
                    let hi = if sq + N < w { buf[sq + N] << inv_sr } else { 0 };
                    limbs[N - 1] = (buf[sq + N - 1] >> sr) | hi;
                }
                let rb = (shift - 1) as usize;
                let (rq, rr) = (rb / 64, rb % 64);
                if (buf[rq] >> rr) & 1 == 1
                    && (limbs[0] & 1 == 1
                        || buf[rq] & ((1u64 << rr) - 1) != 0
                        || buf[..rq].iter().any(|&v| v != 0))
                {
                    let (v, mut carry) = limbs[0].overflowing_add(1);
                    limbs[0] = v;
                    if carry {
                        for limb in &mut limbs[1..] {
                            let (v, o) = limb.overflowing_add(1);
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
            }
            let exponent = scale + shift + p;
            if !Self::exponent_in_range(exponent) {
                return None;
            }
            let kind = if negative {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            };
            Some(Self::exact_decode(kind, exponent, limbs))
        }
    }
    /// Correctly rounded (nearest-even) `self / b` for regular operands:
    /// an N-limb schoolbook quotient of Ma·2^P by Mb on GMP's `submul_1`,
    /// with the round and sticky bits from the remainder. Equal to
    /// `mpfr_div` bit for bit; `None` defers to MPFR.
    fn div_regular(&self, b: &Self) -> Option<Self> {
        // Measured through 16 limbs (1024 bits −9% per division).
        const SAFE: i64 = 1 << 29;
        let sk = self.kind.abs();
        let bk = b.kind.abs();
        if sk != mpfr::REGULAR_KIND || bk != mpfr::REGULAR_KIND {
            if sk == mpfr::ZERO_KIND && bk == mpfr::REGULAR_KIND {
                let neg = (self.kind < 0) != (b.kind < 0);
                return Some(Self {
                    limbs: [0; N],
                    kind: if neg {
                        -mpfr::ZERO_KIND
                    } else {
                        mpfr::ZERO_KIND
                    },
                    exponent: 0,
                });
            }
            return None;
        }
        if N < DIV_MIN_N
            || N > 16
            || !(-SAFE..=SAFE).contains(&(self.exponent as i64))
            || !(-SAFE..=SAFE).contains(&(b.exponent as i64))
        {
            return None;
        }
        b.quotient_regular(Some(self))
    }

    /// The reciprocal needs only the top numerator bit and no quotient shift.
    #[inline]
    fn recip_regular(&self) -> Option<Self> {
        const SAFE: i64 = 1 << 29;
        if N < DIV_MIN_N
            || N > 16
            || self.kind.abs() != mpfr::REGULAR_KIND
            || !(-SAFE..=SAFE).contains(&(self.exponent as i64))
        {
            return None;
        }
        self.quotient_regular(None)
    }

    /// Compute `numerator / self` for checked regular operands. `None` is
    /// an implicit numerator of one. Inline to specialize both call sites
    /// while keeping a single remainder, correction and rounding routine.
    #[inline(always)]
    fn quotient_regular(&self, numerator: Option<&Self>) -> Option<Self> {
        let d = &self.limbs;
        let exponent = numerator.map_or(1, |a| a.exponent as i64) - self.exponent as i64;
        let kind = if numerator.is_some_and(|a| a.kind < 0) {
            -self.kind
        } else {
            self.kind
        };
        if d[N - 1] == 1 << 63 && d[..N - 1].iter().all(|&l| l == 0) {
            let exponent = exponent + 1;
            if !Self::exponent_in_range(exponent) {
                return None;
            }
            return Some(Self {
                kind,
                exponent: exponent as i32,
                limbs: numerator.unwrap_or(self).limbs,
            });
        }
        // Mantissas have ratio in (1/2, 2). For an implicit one, the
        // normalized numerator is strictly below this non-power-of-two d.
        let qh =
            numerator.is_some_and(|a| a.limbs.iter().rev().cmp(d.iter().rev()) != Ordering::Less);
        let init = |high: &mut [u64]| {
            let Some(a) = numerator else {
                high[N - 1] = 1 << 63;
                return;
            };
            high.copy_from_slice(&a.limbs);
            if qh {
                let mut borrow = false;
                for (n, &v) in high.iter_mut().zip(d) {
                    let (x, b1) = n.overflowing_sub(v);
                    let (x, b2) = x.overflowing_sub(borrow as u64);
                    *n = x;
                    borrow = b1 | b2;
                }
            }
        };
        let finish = |q: [u64; N], r: &[u64]| {
            let mut limbs = [0u64; N];
            let (round, sticky) = if qh {
                // q = 2^P + {q}: the mantissa drops the round bit q_0.
                for (i, limb) in limbs.iter_mut().enumerate() {
                    let hi = if i + 1 < N {
                        q[i + 1] << 63
                    } else {
                        1u64 << 63
                    };
                    *limb = (q[i] >> 1) | hi;
                }
                (q[0] & 1 == 1, r.iter().any(|&l| l != 0))
            } else {
                limbs = q;
                // Round bit: 2r >= Mb; sticky: 2r != Mb.
                if r[N - 1] >> 63 == 1 {
                    (true, true)
                } else {
                    let twice = |i: usize| (r[i] << 1) | if i > 0 { r[i - 1] >> 63 } else { 0 };
                    match (0..N)
                        .rev()
                        .map(|i| twice(i).cmp(&d[i]))
                        .find(|o| o.is_ne())
                    {
                        Some(Ordering::Greater) => (true, true),
                        None => (true, false),
                        _ => (false, true),
                    }
                }
            };
            let mut exponent = exponent + qh as i64;
            if round && (sticky || limbs[0] & 1 == 1) {
                let mut carry = true;
                for limb in limbs.iter_mut() {
                    let (v, o) = limb.overflowing_add(1);
                    *limb = v;
                    carry = o;
                    if !carry {
                        break;
                    }
                }
                if carry {
                    limbs[N - 1] = 1u64 << 63;
                    exponent += 1;
                }
            }
            if !Self::exponent_in_range(exponent) {
                return None;
            }
            Some(Self::exact_decode(kind, exponent, limbs))
        };
        if N == 2 || N == 4 {
            let mut a = [0u64; N];
            init(&mut a);
            let mut q = [0u64; N];
            let mut r = [0u64; N];
            if N == 2 {
                let (q2, r2) = div_qr_2(a[1], a[0], d);
                q[..2].copy_from_slice(&q2);
                r[..2].copy_from_slice(&r2);
            } else {
                let (q4, r4) = div_qr_4(a[3], a[2], a[1], a[0], d);
                q[..4].copy_from_slice(&q4);
                r[..4].copy_from_slice(&r4);
            }
            return finish(q, &r);
        }
        with_div_buf::<N, _>(|np| {
            init(&mut np[N..]);
            let mut q = [0u64; N];
            #[cfg(target_arch = "x86_64")]
            let used_x86 = if N > 4 && exactdot::x86_fast() {
                // SAFETY: `x86_fast()` verified BMI2+ADX; `np` has length `2 * N`.
                unsafe { exactdot::x86_div_qr::<N>(np, d, &mut q) };
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let used_x86 = false;
            if !used_x86 {
                // GMP's mpn_sbpi1_div_qr over the 2N-limb numerator.
                let (d1, d0) = (d[N - 1], d[N - 2]);
                let dinv = inverse_3by2(d1, d0);
                let mut n1 = np[2 * N - 1];
                for k in 0..N {
                    let j = 2 * N - 3 - k;
                    let lo = j + 2 - N;
                    let qq = if n1 == d1 && np[j + 1] == d0 {
                        if N <= 4 {
                            let mut borrow = 0u64;
                            for i in 0..N {
                                let p = d[i] as u128 * u64::MAX as u128 + borrow as u128;
                                let (pl, ph) = (p as u64, (p >> 64) as u64);
                                let (v, o) = np[lo + i].overflowing_sub(pl);
                                np[lo + i] = v;
                                borrow = ph + o as u64;
                            }
                        } else {
                            // SAFETY: np[lo..lo+N] and d are disjoint N-limb ranges.
                            unsafe {
                                gmp::mpn_submul_1(
                                    np[lo..].as_mut_ptr(),
                                    d.as_ptr(),
                                    N as _,
                                    u64::MAX,
                                )
                            };
                        }
                        n1 = np[j + 1];
                        u64::MAX
                    } else {
                        let (mut qq, r1, r0) = div_3by2(n1, np[j + 1], np[j], d1, d0, dinv);
                        let cy = if N <= 4 {
                            let mut borrow = 0u64;
                            for i in 0..N - 2 {
                                let p = d[i] as u128 * qq as u128 + borrow as u128;
                                let (pl, ph) = (p as u64, (p >> 64) as u64);
                                let (v, o) = np[lo + i].overflowing_sub(pl);
                                np[lo + i] = v;
                                borrow = ph + o as u64;
                            }
                            borrow
                        } else {
                            // SAFETY: np[lo..j] and d[..N-2] are disjoint.
                            unsafe {
                                gmp::mpn_submul_1(
                                    np[lo..].as_mut_ptr(),
                                    d.as_ptr(),
                                    (N - 2) as _,
                                    qq,
                                )
                            }
                        };
                        let cy1 = (r0 < cy) as u64;
                        np[j] = r0.wrapping_sub(cy);
                        let borrow = r1 < cy1;
                        n1 = r1.wrapping_sub(cy1);
                        if borrow {
                            let c = if N <= 4 {
                                let mut carry = false;
                                for i in 0..N - 1 {
                                    let (v, c1) = np[lo + i].overflowing_add(d[i]);
                                    let (v, c2) = v.overflowing_add(carry as u64);
                                    np[lo + i] = v;
                                    carry = c1 | c2;
                                }
                                carry as u64
                            } else {
                                // SAFETY: np[lo..=j] and d[..N-1] are disjoint.
                                unsafe {
                                    let at = np[lo..].as_mut_ptr();
                                    gmp::mpn_add_n(at, at, d.as_ptr(), (N - 1) as _)
                                }
                            };
                            n1 = n1.wrapping_add(d1).wrapping_add(c);
                            qq = qq.wrapping_sub(1);
                        }
                        qq
                    };
                    q[N - 1 - k] = qq;
                }
                np[N - 1] = n1;
            }
            finish(q, &np[..N])
        })
    }
    /// Correctly rounded (nearest-even) `sqrt(self)` for positive regular
    /// operands, bit-for-bit identical to `mpfr_sqrt`. Uses inline `f64` +
    /// Newton-Karp-Markstein + exact remainder certification for
    /// `N = 2, 4, 8, 12, 16` and in-place `gmp::mpn_sqrtrem` for other `N <= 8`.
    #[inline]
    fn sqrt_regular(&self) -> Option<Self> {
        const SAFE: i64 = 1 << 29;
        if (N > 8 && N != 12 && N != 16)
            || self.kind != mpfr::REGULAR_KIND
            || !(-SAFE..=SAFE).contains(&(self.exponent as i64))
        {
            return None;
        }
        let e = self.exponent as i64;
        let even = (e & 1) == 0;
        let out_exp = if even { e >> 1 } else { (e + 1) >> 1 };
        if !Self::exponent_in_range(out_exp) {
            return None;
        }

        if N == 2 {
            let mut a = [0u64; 4];
            if even {
                a[2] = self.limbs[0];
                a[3] = self.limbs[1];
            } else {
                a[1] = self.limbs[0] << 63;
                a[2] = (self.limbs[0] >> 1) | (self.limbs[1] << 63);
                a[3] = self.limbs[1] >> 1;
            }
            let s = sqrt_inline_2(&a);
            let mut limbs = [0u64; N];
            limbs[0] = s[0];
            limbs[1] = s[1];
            return Some(Self {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: out_exp as i32,
            });
        }
        if N == 4 {
            let mut a = [0u64; 8];
            if even {
                a[4..8].copy_from_slice(&self.limbs);
            } else {
                a[3] = self.limbs[0] << 63;
                a[4] = (self.limbs[0] >> 1) | (self.limbs[1] << 63);
                a[5] = (self.limbs[1] >> 1) | (self.limbs[2] << 63);
                a[6] = (self.limbs[2] >> 1) | (self.limbs[3] << 63);
                a[7] = self.limbs[3] >> 1;
            }
            let s = sqrt_inline_4(&a);
            let mut limbs = [0u64; N];
            limbs.copy_from_slice(&s);
            return Some(Self {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: out_exp as i32,
            });
        }
        if N == 8 {
            let mut a = [0u64; 16];
            if even {
                a[8..16].copy_from_slice(&self.limbs);
            } else {
                a[7] = self.limbs[0] << 63;
                for i in 0..7 {
                    a[8 + i] = (self.limbs[i] >> 1) | (self.limbs[i + 1] << 63);
                }
                a[15] = self.limbs[7] >> 1;
            }
            let s = sqrt_inline_8(&a);
            let mut limbs = [0u64; N];
            limbs.copy_from_slice(&s);
            return Some(Self {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: out_exp as i32,
            });
        }
        if N == 12 {
            let mut a = [0u64; 24];
            if even {
                a[12..24].copy_from_slice(&self.limbs);
            } else {
                a[11] = self.limbs[0] << 63;
                for i in 0..11 {
                    a[12 + i] = (self.limbs[i] >> 1) | (self.limbs[i + 1] << 63);
                }
                a[23] = self.limbs[11] >> 1;
            }
            let s = sqrt_inline_12(&a);
            let mut limbs = [0u64; N];
            limbs.copy_from_slice(&s);
            return Some(Self {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: out_exp as i32,
            });
        }
        if N == 16 {
            let mut a = [0u64; 32];
            if even {
                a[16..32].copy_from_slice(&self.limbs);
            } else {
                a[15] = self.limbs[0] << 63;
                for i in 0..15 {
                    a[16 + i] = (self.limbs[i] >> 1) | (self.limbs[i + 1] << 63);
                }
                a[31] = self.limbs[15] >> 1;
            }
            let s = sqrt_inline_16(&a);
            let mut limbs = [0u64; N];
            limbs.copy_from_slice(&s);
            return Some(Self {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: out_exp as i32,
            });
        }

        // General N <= 32: in-place gmp::mpn_sqrtrem with zero MPFR overhead.
        let mut a = [0u64; 64];
        let a = &mut a[..2 * N];
        if even {
            a[N..].copy_from_slice(&self.limbs);
        } else {
            a[N - 1] = self.limbs[0] << 63;
            for i in 0..N - 1 {
                a[N + i] = (self.limbs[i] >> 1) | (self.limbs[i + 1] << 63);
            }
            a[2 * N - 1] = self.limbs[N - 1] >> 1;
        }
        let mut limbs = [0u64; N];
        // SAFETY: `limbs` (N limbs) and `a` (2N limbs) are disjoint, `a[2N-1] != 0`,
        // and GMP allows `r2p == sp` for in-place remainder.
        let rn = unsafe {
            gmp::mpn_sqrtrem(limbs.as_mut_ptr(), a.as_mut_ptr(), a.as_ptr(), (2 * N) as _)
        } as usize;
        let round_up = if rn > N {
            true
        } else if rn < N {
            false
        } else {
            cmp_limbs_rev(&a[..N], &limbs) == Ordering::Greater
        };
        if round_up {
            let mut carry = true;
            for limb in limbs.iter_mut() {
                let (v, c) = limb.overflowing_add(carry as u64);
                *limb = v;
                carry = c;
                if !carry {
                    break;
                }
            }
        }
        Some(Self {
            limbs,
            kind: mpfr::REGULAR_KIND,
            exponent: out_exp as i32,
        })
    }
    #[inline(always)]
    fn shift_exact_limbs(limbs: &mut [u64], shift: usize) {
        if shift != 0 {
            let (q, r) = (shift / 64, shift % 64);
            for i in (0..limbs.len()).rev() {
                let lo = if i >= q { limbs[i - q] } else { 0 };
                let hi = if i > q { limbs[i - q - 1] } else { 0 };
                limbs[i] = if r == 0 {
                    lo
                } else {
                    (lo << r) | (hi >> (64 - r))
                };
            }
        }
    }
    #[inline(always)]
    fn add_exact_limbs(xb: &mut [u64], sx: bool, yb: &[u64], sy: bool, scale: i64) -> Self {
        let w = xb.len();
        let negative;
        if sx == sy {
            let mut carry = false;
            for (x, &y) in xb.iter_mut().zip(yb.iter()) {
                let (v, c1) = x.overflowing_add(y);
                let (v, c2) = v.overflowing_add(carry as u64);
                *x = v;
                carry = c1 | c2;
            }
            debug_assert!(!carry);
            negative = sx;
        } else {
            let x_ge = xb.iter().rev().cmp(yb.iter().rev()) != Ordering::Less;
            let mut borrow = false;
            for i in 0..w {
                let (big, small) = if x_ge { (xb[i], yb[i]) } else { (yb[i], xb[i]) };
                let (v, b1) = big.overflowing_sub(small);
                let (v, b2) = v.overflowing_sub(borrow as u64);
                xb[i] = v;
                borrow = b1 | b2;
            }
            debug_assert!(!borrow);
            negative = if x_ge { sx } else { sy };
        }
        Self::from_scaled_integer(negative, xb, scale)
    }
    /// Two unrounded products in the same bounded exact window as scalar FMA.
    #[inline]
    fn fmma_regular(a: &Self, b: &Self, c: &Self, d: &Self) -> Option<Self> {
        debug_assert!(N <= exactdot::INLINE_N);
        const SAFE: i64 = 1 << 29;
        if [a, b, c, d]
            .iter()
            .any(|v| !(-SAFE..=SAFE).contains(&(v.exponent as i64)))
        {
            return None;
        }
        let ep = a.exponent as i64 + b.exponent as i64;
        let eq = c.exponent as i64 + d.exponent as i64;
        let delta = ep - eq;
        // Each product needs 2P bits; 127 shift bits leave one bit for carry.
        if !(-127..=127).contains(&delta) {
            return None;
        }
        let scale = ep.min(eq) - 2 * Self::PRECISION_BITS as i64;
        let sx = (a.kind < 0) != (b.kind < 0);
        let sy = (c.kind < 0) != (d.kind < 0);
        Some(exactdot::with_limbs::<N, _>(|xb| {
            exactdot::with_limbs::<N, _>(|yb| {
                let w = 2 * N + 2;
                let (xb, yb) = (&mut xb[..w], &mut yb[..w]);
                exactdot::mul_limbs::<N>(&a.limbs, &b.limbs, &mut xb[..2 * N]);
                exactdot::mul_limbs::<N>(&c.limbs, &d.limbs, &mut yb[..2 * N]);
                if delta >= 0 {
                    Self::shift_exact_limbs(xb, delta as usize);
                } else {
                    Self::shift_exact_limbs(yb, (-delta) as usize);
                }
                Self::add_exact_limbs(xb, sx, yb, sy, scale)
            })
        }))
    }
    /// Correctly rounded (nearest-even) `self + b` (or `self - b` when
    /// `negate_b`) for regular operands. Exact in a 2N+2-limb buffer, then one rounding: equal to
    /// `mpfr_add`/`mpfr_sub` bit for bit. `None` defers to MPFR.
    #[inline]
    fn add_regular(&self, b: &Self, negate_b: bool) -> Option<Self> {
        let sk = self.kind.abs();
        let bk = b.kind.abs();
        if sk != mpfr::REGULAR_KIND || bk != mpfr::REGULAR_KIND {
            let sb_neg = (b.kind < 0) != negate_b;
            if sk == mpfr::ZERO_KIND {
                if bk == mpfr::REGULAR_KIND {
                    return Some(Self {
                        kind: if sb_neg {
                            -mpfr::REGULAR_KIND
                        } else {
                            mpfr::REGULAR_KIND
                        },
                        ..*b
                    });
                }
                if bk == mpfr::ZERO_KIND {
                    let neg = (self.kind < 0) && sb_neg;
                    return Some(Self {
                        limbs: [0; N],
                        kind: if neg {
                            -mpfr::ZERO_KIND
                        } else {
                            mpfr::ZERO_KIND
                        },
                        exponent: 0,
                    });
                }
                return None;
            }
            if bk == mpfr::ZERO_KIND && sk == mpfr::REGULAR_KIND {
                return Some(*self);
            }
            return None;
        }
        if N > 16 {
            return None;
        }
        const SAFE: i64 = 1 << 29;
        let (ea, eb) = (self.exponent as i64, b.exponent as i64);
        if !(-SAFE..=SAFE).contains(&ea) || !(-SAFE..=SAFE).contains(&eb) {
            return None;
        }
        let sa = self.kind < 0;
        let sb = (b.kind < 0) != negate_b;
        // x is the operand with the larger exponent (ties: either).
        let (x, sx, ex, y, sy, ey) = if ea >= eb {
            (self, sa, ea, b, sb, eb)
        } else {
            (b, sb, eb, self, sa, ea)
        };
        let p = Self::PRECISION_BITS as i64;
        let d = ex - ey;
        let regular = |negative: bool| {
            if negative {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            }
        };
        if d >= p + 2 {
            // |y| < 2^(ex-P-2): below half an ulp of x on either side, even
            // when x is a power of two. Nearest-even returns x.
            if !Self::exponent_in_range(ex) {
                return None;
            }
            return Some(Self {
                kind: regular(sx),
                ..*x
            });
        }
        if N == 2 {
            // Pure-register 128-bit add/sub: avoids stack buffers and loops.
            let xv = ((x.limbs[1] as u128) << 64) | (x.limbs[0] as u128);
            let yv = ((y.limbs[1] as u128) << 64) | (y.limbs[0] as u128);
            let (y_hi, y_lo, y_below) = if d == 0 {
                (yv, 0u128, false)
            } else if d < 128 {
                (yv >> d, yv << (128 - d), false)
            } else if d == 128 {
                (0u128, yv, false)
            } else {
                // d == 129
                (0u128, yv >> 1, (yv & 1) != 0)
            };
            let (mut mant, mut e, round, sticky, negative);
            if sx == sy {
                let (hi, carry) = xv.overflowing_add(y_hi);
                negative = sx;
                if carry {
                    mant = (1u128 << 127) | (hi >> 1);
                    round = (hi & 1) != 0;
                    sticky = y_lo != 0 || y_below;
                    e = ex + 1;
                } else {
                    mant = hi;
                    round = (y_lo >> 127) != 0;
                    sticky = (y_lo << 1) != 0 || y_below;
                    e = ex;
                }
            } else if d == 0 {
                let (diff, neg) = if xv >= y_hi {
                    (xv - y_hi, sx)
                } else {
                    (y_hi - xv, sy)
                };
                if diff == 0 {
                    return Some(Self::default());
                }
                let lz = diff.leading_zeros();
                mant = diff << lz;
                e = ex - lz as i64;
                round = false;
                sticky = false;
                negative = neg;
            } else {
                // d >= 1 implies |X| > |Y| strictly.
                let (lo, borrow_hi, res_below) = if y_below {
                    (!y_lo, 1u128, true)
                } else {
                    let (lo, b) = 0u128.overflowing_sub(y_lo);
                    (lo, b as u128, false)
                };
                let hi = xv - y_hi - borrow_hi;
                negative = sx;
                if hi != 0 {
                    let lz = hi.leading_zeros();
                    if lz == 0 {
                        mant = hi;
                        round = (lo >> 127) != 0;
                        sticky = (lo << 1) != 0 || res_below;
                        e = ex;
                    } else {
                        mant = (hi << lz) | (lo >> (128 - lz));
                        let rem = lo << lz;
                        round = (rem >> 127) != 0;
                        sticky = (rem << 1) != 0 || res_below;
                        e = ex - lz as i64;
                    }
                } else {
                    let lz = lo.leading_zeros();
                    mant = lo << lz;
                    round = false;
                    sticky = false;
                    e = ex - 128 - lz as i64;
                }
            }
            if round && (sticky || (mant & 1) != 0) {
                let (v, ov) = mant.overflowing_add(1);
                if ov {
                    mant = 1u128 << 127;
                    e += 1;
                } else {
                    mant = v;
                }
            }
            if !Self::exponent_in_range(e) {
                return None;
            }
            let mut limbs = [0u64; N];
            limbs[0] = mant as u64;
            limbs[1] = (mant >> 64) as u64;
            return Some(Self {
                limbs,
                kind: regular(negative),
                exponent: e as i32,
            });
        }
        Self::add_aligned_fast(x, sx, ex, y, sy, d)
    }

    /// Zero-buffer `O(N)` correctly rounded addition/subtraction for `N >= 3`
    /// with `0 <= d <= 64*N + 1` (`ex >= ey`). Bitwise identical to `mpfr_add`/`mpfr_sub`.
    #[inline(always)]
    fn add_aligned_fast(x: &Self, sx: bool, ex: i64, y: &Self, sy: bool, d: i64) -> Option<Self> {
        let regular = |negative: bool| {
            if negative {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            }
        };
        let mut limbs = [0u64; N];
        let (mut e, negative, round, sticky);

        if d == 0 {
            if sx == sy {
                // Both x and y have MSB bit 63 set, so x + y always overflows 64*N bits.
                let mut carry = false;
                for i in 0..N {
                    let (v, c1) = x.limbs[i].overflowing_add(y.limbs[i]);
                    let (v, c2) = v.overflowing_add(carry as u64);
                    limbs[i] = v;
                    carry = c1 | c2;
                }
                debug_assert!(carry);
                round = (limbs[0] & 1) != 0;
                sticky = false;
                for i in 0..N - 1 {
                    limbs[i] = (limbs[i] >> 1) | (limbs[i + 1] << 63);
                }
                limbs[N - 1] = (limbs[N - 1] >> 1) | (1 << 63);
                e = ex + 1;
                negative = sx;
            } else {
                let mut cmp = 0i8;
                for i in (0..N).rev() {
                    if x.limbs[i] != y.limbs[i] {
                        cmp = if x.limbs[i] > y.limbs[i] { 1 } else { -1 };
                        break;
                    }
                }
                if cmp == 0 {
                    return Some(Self::default());
                }
                let (big, small) = if cmp > 0 {
                    (&x.limbs, &y.limbs)
                } else {
                    (&y.limbs, &x.limbs)
                };
                negative = if cmp > 0 { sx } else { sy };
                let mut borrow = false;
                for i in 0..N {
                    let (v, b1) = big[i].overflowing_sub(small[i]);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    limbs[i] = v;
                    borrow = b1 | b2;
                }
                let mut top = N - 1;
                while limbs[top] == 0 {
                    top -= 1;
                }
                let lz = limbs[top].leading_zeros() as usize;
                let limb_sh = N - 1 - top;
                let bit_sh = lz as u32;
                if limb_sh == 0 {
                    if bit_sh > 0 {
                        let inv = 64 - bit_sh;
                        for i in (1..N).rev() {
                            limbs[i] = (limbs[i] << bit_sh) | (limbs[i - 1] >> inv);
                        }
                        limbs[0] <<= bit_sh;
                    }
                } else if bit_sh == 0 {
                    for i in (0..=top).rev() {
                        limbs[i + limb_sh] = limbs[i];
                    }
                    for l in &mut limbs[..limb_sh] {
                        *l = 0;
                    }
                } else {
                    let inv = 64 - bit_sh;
                    for i in (1..=top).rev() {
                        limbs[i + limb_sh] = (limbs[i] << bit_sh) | (limbs[i - 1] >> inv);
                    }
                    limbs[limb_sh] = limbs[0] << bit_sh;
                    for l in &mut limbs[..limb_sh] {
                        *l = 0;
                    }
                }
                e = ex - (limb_sh * 64 + lz) as i64;
                if !Self::exponent_in_range(e) {
                    return None;
                }
                return Some(Self {
                    limbs,
                    kind: regular(negative),
                    exponent: e as i32,
                });
            }
        } else if sx != sy && d == 1 {
            let y_lo_bit = y.limbs[0] & 1;
            let mut borrow = y_lo_bit != 0;
            for i in 0..N - 1 {
                let yi = (y.limbs[i] >> 1) | (y.limbs[i + 1] << 63);
                let (v, b1) = x.limbs[i].overflowing_sub(yi);
                let (v, b2) = v.overflowing_sub(borrow as u64);
                limbs[i] = v;
                borrow = b1 | b2;
            }
            {
                let yi = y.limbs[N - 1] >> 1;
                let (v, b1) = x.limbs[N - 1].overflowing_sub(yi);
                let (v, b2) = v.overflowing_sub(borrow as u64);
                limbs[N - 1] = v;
                let _ = b1 | b2;
            }
            negative = sx;
            if limbs[N - 1] >> 63 != 0 {
                round = y_lo_bit != 0;
                sticky = false;
                e = ex;
            } else {
                let mut top = N;
                for i in (0..N).rev() {
                    if limbs[i] != 0 {
                        top = i;
                        break;
                    }
                }
                if top == N {
                    limbs[N - 1] = 1 << 63;
                    e = ex - Self::PRECISION_BITS as i64;
                    if !Self::exponent_in_range(e) {
                        return None;
                    }
                    return Some(Self {
                        limbs,
                        kind: regular(negative),
                        exponent: e as i32,
                    });
                }
                let lz = limbs[top].leading_zeros() as usize;
                let limb_sh = N - 1 - top;
                let bit_sh = lz as u32;
                let total_sh = limb_sh * 64 + lz;
                if limb_sh == 0 {
                    let inv = 64 - bit_sh;
                    for i in (1..N).rev() {
                        limbs[i] = (limbs[i] << bit_sh) | (limbs[i - 1] >> inv);
                    }
                    limbs[0] = (limbs[0] << bit_sh) | (y_lo_bit << (bit_sh - 1));
                } else if bit_sh == 0 {
                    for i in (0..=top).rev() {
                        limbs[i + limb_sh] = limbs[i];
                    }
                    for l in &mut limbs[..limb_sh] {
                        *l = 0;
                    }
                    if y_lo_bit != 0 {
                        limbs[limb_sh - 1] = 1 << 63;
                    }
                } else {
                    let inv = 64 - bit_sh;
                    for i in (1..=top).rev() {
                        limbs[i + limb_sh] = (limbs[i] << bit_sh) | (limbs[i - 1] >> inv);
                    }
                    limbs[limb_sh] = (limbs[0] << bit_sh) | (y_lo_bit << (bit_sh - 1));
                    for l in &mut limbs[..limb_sh] {
                        *l = 0;
                    }
                }
                e = ex - total_sh as i64;
                if !Self::exponent_in_range(e) {
                    return None;
                }
                return Some(Self {
                    limbs,
                    kind: regular(negative),
                    exponent: e as i32,
                });
            }
        } else if d < 64 {
            // Common fast path: 1 <= d <= 63 (and d >= 2 when sx != sy).
            // Zero stack array, zero dynamic limb indexing; shrd fuses directly with add/sub.
            let r = d as u32;
            let inv_r = 64 - r;
            let y_lo = y.limbs[0] << inv_r;
            negative = sx;
            if sx == sy {
                let mut carry = false;
                for i in 0..N - 1 {
                    let yi = (y.limbs[i] >> r) | (y.limbs[i + 1] << inv_r);
                    let (v, c1) = x.limbs[i].overflowing_add(yi);
                    let (v, c2) = v.overflowing_add(carry as u64);
                    limbs[i] = v;
                    carry = c1 | c2;
                }
                {
                    let yi = y.limbs[N - 1] >> r;
                    let (v, c1) = x.limbs[N - 1].overflowing_add(yi);
                    let (v, c2) = v.overflowing_add(carry as u64);
                    limbs[N - 1] = v;
                    carry = c1 | c2;
                }
                if carry {
                    round = (limbs[0] & 1) != 0;
                    sticky = y_lo != 0;
                    for i in 0..N - 1 {
                        limbs[i] = (limbs[i] >> 1) | (limbs[i + 1] << 63);
                    }
                    limbs[N - 1] = (limbs[N - 1] >> 1) | (1 << 63);
                    e = ex + 1;
                } else {
                    round = (y_lo >> 63) != 0;
                    sticky = (y_lo << 1) != 0;
                    e = ex;
                }
            } else {
                let (res_lo, borrow_hi) = 0u64.overflowing_sub(y_lo);
                let mut borrow = borrow_hi;
                for i in 0..N - 1 {
                    let yi = (y.limbs[i] >> r) | (y.limbs[i + 1] << inv_r);
                    let (v, b1) = x.limbs[i].overflowing_sub(yi);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    limbs[i] = v;
                    borrow = b1 | b2;
                }
                {
                    let yi = y.limbs[N - 1] >> r;
                    let (v, b1) = x.limbs[N - 1].overflowing_sub(yi);
                    let (v, b2) = v.overflowing_sub(borrow as u64);
                    limbs[N - 1] = v;
                    let _ = b1 | b2;
                }
                if limbs[N - 1] >> 63 != 0 {
                    round = (res_lo >> 63) != 0;
                    sticky = (res_lo << 1) != 0;
                    e = ex;
                } else {
                    for i in (1..N).rev() {
                        limbs[i] = (limbs[i] << 1) | (limbs[i - 1] >> 63);
                    }
                    limbs[0] = (limbs[0] << 1) | (res_lo >> 63);
                    round = ((res_lo >> 62) & 1) != 0;
                    sticky = (res_lo << 2) != 0;
                    e = ex - 1;
                }
            }
        } else {
            // General path: 64 <= d <= 64*N + 1 (1 <= q <= N).
            let q = (d / 64) as usize;
            let r = (d % 64) as u32;
            let m = N.saturating_sub(q);
            let (y_lo, y_sticky);
            if r == 0 {
                y_lo = y.limbs[q - 1];
                y_sticky = q > 1 && y.limbs[..q - 1].iter().any(|&l| l != 0);
            } else {
                let inv_r = 64 - r;
                let hi_part = if q < N { y.limbs[q] << inv_r } else { 0 };
                let lo_part = y.limbs[q - 1] >> r;
                y_lo = hi_part | lo_part;
                let rem = (y.limbs[q - 1] << inv_r) != 0;
                y_sticky = rem || (q > 1 && y.limbs[..q - 1].iter().any(|&l| l != 0));
            }
            negative = sx;
            if sx == sy {
                let mut carry = false;
                if m > 0 {
                    if r == 0 {
                        for i in 0..m {
                            let (v, c1) = x.limbs[i].overflowing_add(y.limbs[i + q]);
                            let (v, c2) = v.overflowing_add(carry as u64);
                            limbs[i] = v;
                            carry = c1 | c2;
                        }
                    } else {
                        let inv_r = 64 - r;
                        for i in 0..m - 1 {
                            let yi = (y.limbs[i + q] >> r) | (y.limbs[i + q + 1] << inv_r);
                            let (v, c1) = x.limbs[i].overflowing_add(yi);
                            let (v, c2) = v.overflowing_add(carry as u64);
                            limbs[i] = v;
                            carry = c1 | c2;
                        }
                        {
                            let yi = y.limbs[N - 1] >> r;
                            let (v, c1) = x.limbs[m - 1].overflowing_add(yi);
                            let (v, c2) = v.overflowing_add(carry as u64);
                            limbs[m - 1] = v;
                            carry = c1 | c2;
                        }
                    }
                }
                for i in m..N {
                    let (v, c) = x.limbs[i].overflowing_add(carry as u64);
                    limbs[i] = v;
                    carry = c;
                }
                if carry {
                    round = (limbs[0] & 1) != 0;
                    sticky = y_lo != 0 || y_sticky;
                    for i in 0..N - 1 {
                        limbs[i] = (limbs[i] >> 1) | (limbs[i + 1] << 63);
                    }
                    limbs[N - 1] = (limbs[N - 1] >> 1) | (1 << 63);
                    e = ex + 1;
                } else {
                    round = (y_lo >> 63) != 0;
                    sticky = (y_lo << 1) != 0 || y_sticky;
                    e = ex;
                }
            } else {
                let (res_lo, borrow_hi, res_sticky) = if y_sticky {
                    (!y_lo, true, true)
                } else {
                    let (lo, b) = 0u64.overflowing_sub(y_lo);
                    (lo, b, false)
                };
                let mut borrow = borrow_hi;
                if m > 0 {
                    if r == 0 {
                        for i in 0..m {
                            let (v, b1) = x.limbs[i].overflowing_sub(y.limbs[i + q]);
                            let (v, b2) = v.overflowing_sub(borrow as u64);
                            limbs[i] = v;
                            borrow = b1 | b2;
                        }
                    } else {
                        let inv_r = 64 - r;
                        for i in 0..m - 1 {
                            let yi = (y.limbs[i + q] >> r) | (y.limbs[i + q + 1] << inv_r);
                            let (v, b1) = x.limbs[i].overflowing_sub(yi);
                            let (v, b2) = v.overflowing_sub(borrow as u64);
                            limbs[i] = v;
                            borrow = b1 | b2;
                        }
                        {
                            let yi = y.limbs[N - 1] >> r;
                            let (v, b1) = x.limbs[m - 1].overflowing_sub(yi);
                            let (v, b2) = v.overflowing_sub(borrow as u64);
                            limbs[m - 1] = v;
                            borrow = b1 | b2;
                        }
                    }
                }
                for i in m..N {
                    let (v, b) = x.limbs[i].overflowing_sub(borrow as u64);
                    limbs[i] = v;
                    borrow = b;
                }
                if limbs[N - 1] >> 63 != 0 {
                    round = (res_lo >> 63) != 0;
                    sticky = (res_lo << 1) != 0 || res_sticky;
                    e = ex;
                } else {
                    for i in (1..N).rev() {
                        limbs[i] = (limbs[i] << 1) | (limbs[i - 1] >> 63);
                    }
                    limbs[0] = (limbs[0] << 1) | (res_lo >> 63);
                    round = ((res_lo >> 62) & 1) != 0;
                    sticky = (res_lo << 2) != 0 || res_sticky;
                    e = ex - 1;
                }
            }
        }

        if round && (sticky || (limbs[0] & 1) != 0) {
            let (v, mut carry) = limbs[0].overflowing_add(1);
            limbs[0] = v;
            if carry {
                for limb in &mut limbs[1..] {
                    let (v, c) = limb.overflowing_add(1);
                    *limb = v;
                    carry = c;
                    if !carry {
                        break;
                    }
                }
                if carry {
                    limbs[N - 1] = 1 << 63;
                    e += 1;
                }
            }
        }
        if !Self::exponent_in_range(e) {
            return None;
        }
        Some(Self {
            limbs,
            kind: regular(negative),
            exponent: e as i32,
        })
    }
    fn binary(
        self,
        b: Self,
        f: unsafe extern "C" fn(
            *mut mpfr::mpfr_t,
            *const mpfr::mpfr_t,
            *const mpfr::mpfr_t,
            mpfr::rnd_t,
        ) -> i32,
    ) -> Self {
        let a = self.descriptor();
        let b = b.descriptor();
        Self::output(|r| unsafe {
            f(r, &a, &b, ROUND);
        })
    }
    fn parse_radix(s: &str, radix: u32) -> Result<Self, ParseError> {
        let error = |message| ParseError {
            precision_bits: Self::PRECISION_BITS,
            message,
        };
        if !(2..=36).contains(&radix) {
            return Err(error("unsupported radix"));
        }
        if s.is_empty() || s.trim() != s {
            return Err(error("invalid number"));
        }
        let bytes = s.as_bytes();
        let mut status = 0;
        let value = if bytes.len() < 1024 {
            if bytes.contains(&0) {
                return Err(error("embedded NUL in number"));
            }
            let mut buf = [0u8; 1024];
            buf[..bytes.len()].copy_from_slice(bytes);
            buf[bytes.len()] = 0;
            Self::try_output(|r| unsafe {
                status = mpfr::set_str(r, buf.as_ptr().cast(), radix as _, ROUND);
            })
        } else {
            let cs = CString::new(s).map_err(|_| error("embedded NUL in number"))?;
            Self::try_output(|r| unsafe {
                status = mpfr::set_str(r, cs.as_ptr(), radix as _, ROUND);
            })
        };
        if status != 0 {
            Err(error("invalid number"))
        } else {
            value.ok_or_else(|| error("exponent outside the i32 range"))
        }
    }
    /// Write decimal scientific notation directly to `out` without heap
    /// allocations (for precision <= 2048 bits). Absent digit count guarantees
    /// exact binary round-trip and matches `to_decimal(None)` byte-for-byte.
    pub fn write_decimal_digits<W: std::io::Write + ?Sized>(
        self,
        digits: Option<usize>,
        out: &mut W,
    ) -> std::io::Result<()> {
        if self.is_nan() {
            return out.write_all(b"NaN");
        }
        if self.is_infinite() {
            return out.write_all(if self.is_sign_negative() {
                b"-inf"
            } else {
                b"inf"
            });
        }
        if self.is_zero() {
            return out.write_all(if self.is_sign_negative() { b"-0" } else { b"0" });
        }
        let d = self.descriptor();
        let mut exponent: mpfr::exp_t = 0;
        let req_digits = digits.map(|n| n.max(1)).unwrap_or(0);
        let ndigits = if req_digits > 0 {
            req_digits
        } else {
            unsafe { mpfr::get_str_ndigits(10, Self::PRECISION_BITS as _) }
        };
        let needed = ndigits.max(5) + 3;
        let write_formatted =
            |raw: &[u8], exp: mpfr::exp_t, out: &mut W| -> std::io::Result<()> {
                let (neg, m) = if let Some(rest) = raw.strip_prefix(b"-") {
                    (true, rest)
                } else {
                    (false, raw)
                };
                if neg {
                    out.write_all(b"-")?;
                }
                if m.len() <= 1 {
                    out.write_all(m)?;
                } else {
                    out.write_all(&m[..1])?;
                    out.write_all(b".")?;
                    out.write_all(&m[1..])?;
                }
                let mut ebuf = [0u8; 32];
                let e = (exp as i64) - 1;
                let mut idx = ebuf.len();
                let mut mag = e.unsigned_abs();
                if mag == 0 {
                    idx -= 1;
                    ebuf[idx] = b'0';
                } else {
                    while mag > 0 {
                        idx -= 1;
                        ebuf[idx] = b'0' + (mag % 10) as u8;
                        mag /= 10;
                    }
                }
                if e < 0 {
                    idx -= 1;
                    ebuf[idx] = b'-';
                }
                idx -= 1;
                ebuf[idx] = b'e';
                out.write_all(&ebuf[idx..])
            };
        if needed <= 1024 {
            let mut stack = [0u8; 1024];
            let ptr = unsafe {
                mpfr::get_str(
                    stack.as_mut_ptr().cast(),
                    &mut exponent,
                    10,
                    req_digits,
                    &d,
                    ROUND,
                )
            };
            assert!(!ptr.is_null(), "MPFR decimal formatting failed");
            let raw = unsafe { CStr::from_ptr(ptr).to_bytes() };
            write_formatted(raw, exponent, out)
        } else {
            let mut heap = vec![0u8; needed];
            let ptr = unsafe {
                mpfr::get_str(
                    heap.as_mut_ptr().cast(),
                    &mut exponent,
                    10,
                    req_digits,
                    &d,
                    ROUND,
                )
            };
            assert!(!ptr.is_null(), "MPFR decimal formatting failed");
            let raw = unsafe { CStr::from_ptr(ptr).to_bytes() };
            write_formatted(raw, exponent, out)
        }
    }
    /// Decimal scientific notation; absent digit count guarantees binary round-trip.
    pub fn to_decimal(self, digits: Option<usize>) -> String {
        let cap = digits.unwrap_or((Self::PRECISION_BITS * 302) / 1000 + 24);
        let mut buf = Vec::with_capacity(cap);
        self.write_decimal_digits(digits, &mut buf)
            .expect("Vec write cannot fail");
        // SAFETY: `write_decimal_digits` emits only ASCII digits, '-', '.', 'e', "NaN", "inf".
        unsafe { String::from_utf8_unchecked(buf) }
    }
}
impl<const N: usize> FromStr for MpFloat<N> {
    type Err = ParseError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_radix(s, 10)
    }
}
impl<const N: usize> fmt::Display for MpFloat<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = self.to_decimal(f.precision().map(|p| p.saturating_add(1)));
        let positive = !text.starts_with('-');
        f.pad_integral(positive, "", text.strip_prefix('-').unwrap_or(&text))
    }
}
impl<const N: usize> fmt::LowerExp for MpFloat<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
impl<const N: usize> fmt::Debug for MpFloat<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MpFloat<{}>({})", Self::PRECISION_BITS, self)
    }
}
impl<const N: usize> PartialEq for MpFloat<N> {
    #[inline]
    fn eq(&self, b: &Self) -> bool {
        Self::check_precision();
        if self.kind == mpfr::NAN_KIND || b.kind == mpfr::NAN_KIND {
            return false;
        }
        if self.is_zero() && b.is_zero() {
            return true;
        }
        // Regular significands are normalized; special values may carry stale
        // exponent/limb storage, which is not part of their numerical value.
        self.kind == b.kind
            && (self.kind.abs() != mpfr::REGULAR_KIND
                || (self.exponent == b.exponent && self.limbs == b.limbs))
    }
}
impl<const N: usize> PartialOrd for MpFloat<N> {
    #[inline]
    fn partial_cmp(&self, b: &Self) -> Option<Ordering> {
        Self::check_precision();
        if self.kind.abs() == mpfr::REGULAR_KIND && b.kind.abs() == mpfr::REGULAR_KIND {
            if self.kind != b.kind {
                return Some(self.kind.cmp(&b.kind));
            }
            let magnitude = self
                .exponent
                .cmp(&b.exponent)
                .then_with(|| self.limbs.iter().rev().cmp(b.limbs.iter().rev()));
            return Some(if self.kind < 0 {
                magnitude.reverse()
            } else {
                magnitude
            });
        }
        if self.is_nan() || b.is_nan() {
            None
        } else {
            Some(unsafe { mpfr::cmp(&self.descriptor(), &b.descriptor()) }.cmp(&0))
        }
    }
}
macro_rules! binary_op {
    ($trait:ident,$method:ident,$assign:ident,$assign_method:ident,$mp:ident) => {
        impl<const N: usize> $trait for MpFloat<N> {
            type Output = Self;
            fn $method(self, b: Self) -> Self {
                self.binary(b, mpfr::$mp)
            }
        }
        impl<const N: usize> $assign for MpFloat<N> {
            fn $assign_method(&mut self, b: Self) {
                *self = (*self).$method(b);
            }
        }
    };
}
impl<const N: usize> Add for MpFloat<N> {
    type Output = Self;
    #[inline]
    fn add(self, b: Self) -> Self {
        self.add_regular(&b, false)
            .unwrap_or_else(|| self.binary(b, mpfr::add))
    }
}
impl<const N: usize> AddAssign for MpFloat<N> {
    fn add_assign(&mut self, b: Self) {
        *self = *self + b;
    }
}
impl<const N: usize> Sub for MpFloat<N> {
    type Output = Self;
    #[inline]
    fn sub(self, b: Self) -> Self {
        self.add_regular(&b, true)
            .unwrap_or_else(|| self.binary(b, mpfr::sub))
    }
}
impl<const N: usize> SubAssign for MpFloat<N> {
    fn sub_assign(&mut self, b: Self) {
        *self = *self - b;
    }
}
impl<const N: usize> Mul for MpFloat<N> {
    type Output = Self;
    #[inline]
    fn mul(self, b: Self) -> Self {
        self.mul_regular(&b).unwrap_or_else(|| {
            let sk = self.kind.abs();
            let bk = b.kind.abs();
            if (sk == mpfr::ZERO_KIND && (bk == mpfr::REGULAR_KIND || bk == mpfr::ZERO_KIND))
                || (bk == mpfr::ZERO_KIND && sk == mpfr::REGULAR_KIND)
            {
                let neg = (self.kind < 0) != (b.kind < 0);
                return Self {
                    limbs: [0; N],
                    kind: if neg {
                        -mpfr::ZERO_KIND
                    } else {
                        mpfr::ZERO_KIND
                    },
                    exponent: 0,
                };
            }
            self.binary(b, mpfr::mul)
        })
    }
}
impl<const N: usize> MulAssign for MpFloat<N> {
    fn mul_assign(&mut self, b: Self) {
        *self = *self * b;
    }
}
impl<const N: usize> Div for MpFloat<N> {
    type Output = Self;
    #[inline]
    fn div(self, b: Self) -> Self {
        self.div_regular(&b)
            .unwrap_or_else(|| self.binary(b, mpfr::div))
    }
}
impl<const N: usize> DivAssign for MpFloat<N> {
    fn div_assign(&mut self, b: Self) {
        *self = *self / b;
    }
}
binary_op!(Rem, rem, RemAssign, rem_assign, fmod);
impl<const N: usize> Neg for MpFloat<N> {
    type Output = Self;
    fn neg(mut self) -> Self {
        self.kind = -self.kind;
        self
    }
}
impl<const N: usize> Zero for MpFloat<N> {
    fn zero() -> Self {
        Self::default()
    }
    fn is_zero(&self) -> bool {
        self.kind.abs() == mpfr::ZERO_KIND
    }
}
impl<const N: usize> One for MpFloat<N> {
    fn one() -> Self {
        Self::check_precision();
        // GMP limbs are least-significant first; MPFR stores 1 as 0.5 * 2^1.
        let mut limbs = [0; N];
        limbs[N - 1] = 1 << 63;
        Self {
            limbs,
            kind: mpfr::REGULAR_KIND,
            exponent: 1,
        }
    }
}
impl<const N: usize> Num for MpFloat<N> {
    type FromStrRadixErr = ParseError;
    fn from_str_radix(s: &str, r: u32) -> Result<Self, ParseError> {
        Self::parse_radix(s, r)
    }
}
impl<const N: usize> FromPrimitive for MpFloat<N> {
    #[inline]
    fn from_i64(n: i64) -> Option<Self> {
        Self::check_precision();
        if n == 0 {
            return Some(Self::default());
        }
        let mag = n.unsigned_abs();
        let lz = mag.leading_zeros();
        let exp = 64 - lz as i64;
        if Self::exponent_in_range(exp) {
            let mut limbs = [0u64; N];
            limbs[N - 1] = mag << lz;
            return Some(Self {
                limbs,
                kind: if n < 0 {
                    -mpfr::REGULAR_KIND
                } else {
                    mpfr::REGULAR_KIND
                },
                exponent: exp as i32,
            });
        }
        Some(Self::output(|r| unsafe {
            mpfr::set_sj(r, n, ROUND);
        }))
    }
    #[inline]
    fn from_u64(n: u64) -> Option<Self> {
        Self::check_precision();
        if n == 0 {
            return Some(Self::default());
        }
        let lz = n.leading_zeros();
        let exp = 64 - lz as i64;
        if Self::exponent_in_range(exp) {
            let mut limbs = [0u64; N];
            limbs[N - 1] = n << lz;
            return Some(Self {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: exp as i32,
            });
        }
        Some(Self::output(|r| unsafe {
            mpfr::set_uj(r, n, ROUND);
        }))
    }
    fn from_i128(n: i128) -> Option<Self> {
        n.to_string().parse().ok()
    }
    fn from_u128(n: u128) -> Option<Self> {
        n.to_string().parse().ok()
    }
    #[inline]
    fn from_f64(n: f64) -> Option<Self> {
        Self::check_precision();
        let bits = n.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1u64 << 52) - 1);
        if exp_bits == 0x7ff {
            let kind = if frac != 0 {
                mpfr::NAN_KIND
            } else if neg {
                -mpfr::INF_KIND
            } else {
                mpfr::INF_KIND
            };
            return Some(Self {
                kind,
                ..Self::default()
            });
        }
        if exp_bits == 0 && frac == 0 {
            return Some(Self {
                kind: if neg {
                    -mpfr::ZERO_KIND
                } else {
                    mpfr::ZERO_KIND
                },
                ..Self::default()
            });
        }
        let (mant, exp) = if exp_bits != 0 {
            (((1u64 << 52) | frac) << 11, exp_bits - 1022)
        } else {
            let lz = frac.leading_zeros();
            (frac << lz, -1010 - lz as i64)
        };
        if Self::exponent_in_range(exp) {
            let mut limbs = [0u64; N];
            limbs[N - 1] = mant;
            return Some(Self {
                limbs,
                kind: if neg {
                    -mpfr::REGULAR_KIND
                } else {
                    mpfr::REGULAR_KIND
                },
                exponent: exp as i32,
            });
        }
        Some(Self::output(|r| unsafe {
            mpfr::set_d(r, n, ROUND);
        }))
    }
}
impl<const N: usize> ToPrimitive for MpFloat<N> {
    fn to_i64(&self) -> Option<i64> {
        let d = self.descriptor();
        unsafe {
            if mpfr::fits_intmax_p(&d, mpfr::rnd_t::RNDZ) != 0 {
                Some(mpfr::get_sj(&d, mpfr::rnd_t::RNDZ) as i64)
            } else {
                None
            }
        }
    }
    fn to_u64(&self) -> Option<u64> {
        let d = self.descriptor();
        unsafe {
            if mpfr::fits_uintmax_p(&d, mpfr::rnd_t::RNDZ) != 0 {
                Some(mpfr::get_uj(&d, mpfr::rnd_t::RNDZ) as u64)
            } else {
                None
            }
        }
    }
    #[inline]
    fn to_f64(&self) -> Option<f64> {
        let neg = (self.kind < 0) as u64;
        match self.kind.abs() {
            mpfr::ZERO_KIND => return Some(f64::from_bits(neg << 63)),
            mpfr::INF_KIND => {
                return Some(if neg != 0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                })
            }
            mpfr::NAN_KIND => return Some(f64::NAN),
            mpfr::REGULAR_KIND => {
                let mut exp = self.exponent as i64;
                if (-1021..=1024).contains(&exp) {
                    let top = self.limbs[N - 1];
                    let mut sig = top >> 11;
                    let round = (top >> 10) & 1 != 0;
                    let sticky = (top & ((1u64 << 10) - 1)) != 0
                        || self.limbs[..N - 1].iter().any(|&w| w != 0);
                    if round && (sticky || (sig & 1) != 0) {
                        sig += 1;
                        if sig == (1u64 << 53) {
                            sig >>= 1;
                            exp += 1;
                        }
                    }
                    if exp > 1024 {
                        return Some(if neg != 0 {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        });
                    }
                    let bits =
                        (neg << 63) | (((exp + 1022) as u64) << 52) | (sig & ((1u64 << 52) - 1));
                    return Some(f64::from_bits(bits));
                }
            }
            _ => {}
        }
        Some(unsafe { mpfr::get_d(&self.descriptor(), ROUND) })
    }
}
impl<const N: usize> Scalar for MpFloat<N> {
    const PRECISION_BITS: usize = 64 * N;

    fn decimal_string(&self) -> String {
        self.to_decimal(None)
    }

    fn write_decimal<W: std::io::Write + ?Sized>(&self, out: &mut W) -> std::io::Result<()> {
        self.write_decimal_digits(None, out)
    }

    fn mersenne31(&self) -> Option<u32> {
        let view = self.dyadic_view();
        match view.kind {
            DyadicKind::Zero => Some(0),
            DyadicKind::Finite { negative } => Some(exact::mersenne31_dyadic(
                negative,
                &self.limbs,
                view.exponent as i64 - Self::PRECISION_BITS as i64,
            )),
            _ => None,
        }
    }

    fn exact(&self) -> Option<Exact> {
        if *self == Self::zero() {
            return Some(Exact::default());
        }
        if !self.is_finite() || self.exponent.unsigned_abs() > 8192 || N * 64 > 8192 {
            return None;
        }
        let mut value = Exact::default();
        unsafe {
            mpfr::get_q(&mut value.raw, &self.descriptor());
        }
        Some(value)
    }
    fn wire_size() -> Option<usize> {
        crate::wire::mp_size::<N>()
    }
    fn wire_tag() -> u64 {
        crate::wire::mp_tag(Self::PRECISION_BITS)
    }
    fn write_wire(self, out: &mut [u8]) -> bool {
        crate::wire::write_mp(self.kind, self.exponent as mpfr::exp_t, &self.limbs, out)
    }
    fn read_wire(bytes: &[u8]) -> Option<Self> {
        let (kind, exponent, limbs) = crate::wire::read_mp::<N>(bytes)?;
        Some(Self::exact_decode(kind, exponent, limbs))
    }
    fn into_dyadic(self) -> Option<(bool, Vec<u64>, i64)> {
        if !self.is_finite() {
            return None;
        }
        if self.kind.abs() == mpfr::ZERO_KIND {
            return Some((self.kind < 0, Vec::new(), 0));
        }
        Some((
            self.kind < 0,
            self.limbs.to_vec(),
            i64::from(self.exponent) - Self::PRECISION_BITS as i64,
        ))
    }
    fn from_dyadic(negative: bool, limbs: &[u64], exp2: i64) -> Option<Self> {
        if limbs.is_empty() || limbs.iter().all(|&w| w == 0) {
            return Some(if negative { -Self::zero() } else { Self::zero() });
        }
        let out = with_dyadic_mpfr(negative, limbs, exp2, Self::PRECISION_BITS, |tmp| unsafe {
            Self::try_from_mpfr_descriptor(tmp)
        })?;
        out.is_finite().then_some(out)
    }
    #[inline]
    fn epsilon() -> Self {
        Self::check_precision();
        let exp = 2 - Self::PRECISION_BITS as i64;
        if Self::exponent_in_range(exp) {
            let mut limbs = [0u64; N];
            limbs[N - 1] = 1u64 << 63;
            return Self {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: exp as i32,
            };
        }
        Self::output(|r| unsafe {
            mpfr::set_ui_2exp(r, 1, 1 - Self::PRECISION_BITS as mpfr::exp_t, ROUND);
        })
    }
    fn max_value() -> Self {
        Self::output(|r| unsafe {
            mpfr::set_inf(r, 1);
            mpfr::nextbelow(r);
        })
    }
    fn min_value() -> Self {
        -Self::max_value()
    }
    fn min_positive_value() -> Self {
        Self::output(|r| unsafe {
            mpfr::set_ui_2exp(r, 1, mpfr::get_emin() - 1, ROUND);
        })
    }
    fn infinity() -> Self {
        Self {
            kind: mpfr::INF_KIND,
            ..Self::default()
        }
    }
    fn neg_infinity() -> Self {
        -Self::infinity()
    }
    fn nan() -> Self {
        Self {
            kind: mpfr::NAN_KIND,
            ..Self::default()
        }
    }
    fn abs(mut self) -> Self {
        self.kind = self.kind.abs();
        self
    }
    #[inline]
    fn recip(self) -> Self {
        if let Some(value) = self.recip_regular() {
            return value;
        }
        Self::one() / self
    }
    fn sqrt(self) -> Self {
        if let Some(value) = self.sqrt_regular() {
            return value;
        }
        self.unary(mpfr::sqrt)
    }
    fn cbrt(self) -> Self {
        self.unary(mpfr::cbrt)
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        if let Some(value) = self.fma_regular(&a, &b) {
            return value;
        }
        let x = self.descriptor();
        let y = a.descriptor();
        let z = b.descriptor();
        Self::output(|r| unsafe {
            mpfr::fma(r, &x, &y, &z, ROUND);
        })
    }
    fn dot_fma<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        MpFloat::dot_fma(pairs)
    }
    fn exact_mul3(a: Self, b: Self, c: Self) -> Self {
        MpFloat::exact_mul3(a, b, c)
    }
    fn exact_mul4_shifted(a: Self, b: Self, c: Self, d: Self, shift: i64) -> Self {
        MpFloat::exact_mul4_shifted(a, b, c, d, shift)
    }
    fn exact_half_sum_mul4_shifted(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        a2: Self,
        b2: Self,
        shift: i64,
    ) -> Self {
        MpFloat::exact_half_sum_mul4_shifted(wp, wq, a1, b1, a2, b2, shift)
    }
    fn exact_half_sum_mul4_shifted2(
        wp: Self,
        wq: Self,
        a1: Self,
        b1: Self,
        s1: i64,
        a2: Self,
        b2: Self,
        s2: i64,
    ) -> Self {
        MpFloat::exact_half_sum_mul4_shifted2(wp, wq, a1, b1, s1, a2, b2, s2)
    }
    fn dot_fma_repeatable<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        MpFloat::dot_fma_repeatable(pairs)
    }
    fn dot_fma_pair<'a, I>(triples: I) -> (Self, Self)
    where
        I: IntoIterator<Item = (&'a Self, &'a Self, &'a Self)>,
        I::IntoIter: Clone,
    {
        MpFloat::dot_fma_pair(triples)
    }
    fn dot_slices(a: &[Self], b: &[Self]) -> Self {
        exactdot::dot_slices(a, b, |terms| Self::dot_fma_chain(terms))
    }
    fn dot_slices_shifted_parts(a: &[Self], b: &[Self]) -> (Self, i64) {
        exactdot::dot_slices_shifted_parts(a, b)
    }
    fn exact_bilinear_shifted_parts(va: &[Self], u: &[Self], vc: &[Self]) -> (Self, i64) {
        exactdot::bilinear_shifted_parts(va, u, vc)
    }
    fn dot_slices_chunked(
        a: &[Self],
        b: &[Self],
        chunks: usize,
        par_for: &dyn Fn(usize, &(dyn Fn(usize) + Sync)),
    ) -> Self {
        exactdot::dot_slices_chunked(a, b, chunks, par_for, |terms| Self::dot_fma_chain(terms))
    }
    fn product_exponent(&self) -> Option<i64> {
        (self.kind.abs() == mpfr::REGULAR_KIND).then_some(self.exponent as i64)
    }
    fn dot_outputs_chunked<'a, I>(
        outputs: usize,
        chunks: usize,
        bounds: Option<&[(i64, i64)]>,
        terms: &(dyn Fn(usize) -> I + Sync),
        par_for: &dyn Fn(usize, &(dyn Fn(usize) + Sync)),
    ) -> Vec<Option<Self>>
    where
        I: Iterator<Item = (usize, &'a Self, &'a Self)>,
    {
        exactdot::dot_outputs_chunked(outputs, chunks, bounds, terms, par_for)
    }
    fn ln(self) -> Self {
        self.unary(mpfr::log)
    }
    fn exp(self) -> Self {
        self.unary(mpfr::exp)
    }
    fn sin(self) -> Self {
        self.unary(mpfr::sin)
    }
    fn cos(self) -> Self {
        self.unary(mpfr::cos)
    }
    fn atan(self) -> Self {
        self.unary(mpfr::atan)
    }
    fn atan2(self, other: Self) -> Self {
        self.binary(other, mpfr::atan2)
    }
    fn acos(self) -> Self {
        self.unary(mpfr::acos)
    }
    fn powi(self, n: i32) -> Self {
        let d = self.descriptor();
        Self::output(|r| unsafe {
            mpfr::pow_si(r, &d, n as _, ROUND);
        })
    }
    fn powf(self, n: Self) -> Self {
        self.binary(n, mpfr::pow)
    }
    fn signum(self) -> Self {
        if self.is_nan() {
            self
        } else if self.is_sign_negative() {
            -Self::one()
        } else {
            Self::one()
        }
    }
    fn is_nan(self) -> bool {
        self.kind == mpfr::NAN_KIND
    }
    fn is_infinite(self) -> bool {
        self.kind.abs() == mpfr::INF_KIND
    }
    fn is_finite(self) -> bool {
        self.kind.abs() >= mpfr::ZERO_KIND
    }
    #[inline]
    fn scale_pow2(self, shift: i64) -> Self {
        MpFloat::<N>::scale_pow2(self, shift)
    }
    #[inline]
    fn frexp_f64(self) -> Option<(f64, i64)> {
        let k = self.kind.abs();
        if k == mpfr::ZERO_KIND {
            return Some((0.0, 0));
        }
        if k != mpfr::REGULAR_KIND {
            return None;
        }
        let e = self.exponent as i64;
        // Zeroing the exponent puts the value strictly inside (-1, -0.5] U [0.5, 1).
        let unit = Self {
            exponent: 0,
            ..self
        };
        Some((num_traits::ToPrimitive::to_f64(&unit)?, e))
    }
    fn is_sign_negative(self) -> bool {
        self.kind < 0
    }
    fn min(self, b: Self) -> Self {
        if b.is_nan() || self < b || (self.is_zero() && b.is_zero() && self.is_sign_negative()) {
            self
        } else {
            b
        }
    }
    fn max(self, b: Self) -> Self {
        if b.is_nan() || self > b || (self.is_zero() && b.is_zero() && !self.is_sign_negative()) {
            self
        } else {
            b
        }
    }
}

// MPFR constants evaluated as enclosing intervals. Increase working precision
// until both endpoints round to the same destination value (Ziv strategy).
// No global/default precision is read or modified.
struct Temp(mpfr::mpfr_t);
impl Temp {
    fn new(bits: usize) -> Self {
        unsafe {
            let mut x = MaybeUninit::uninit();
            mpfr::init2(x.as_mut_ptr(), bits as _);
            Self(x.assume_init())
        }
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        unsafe {
            mpfr::clear(&mut self.0);
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Constant {
    Pi,
    E,
    Sqrt2,
    Ln2,
    Ln10,
    Log2E,
    Log10E,
    Frac1Pi,
    Frac2Pi,
    Frac2SqrtPi,
    Frac1Sqrt2,
    FracPi2,
    FracPi3,
    FracPi4,
    FracPi6,
    FracPi8,
}
// Lock-free static cache for supported precisions (N <= 32, 16 constants):
// one relaxed atomic read and an inline copy of N limbs, avoiding RefCell,
// HashMap hashing, and heap allocation on every constant access.
static CONSTANT_CACHE: [[std::sync::OnceLock<(i32, i64, [u64; 32])>; 16]; 33] = {
    const EMPTY: std::sync::OnceLock<(i32, i64, [u64; 32])> = std::sync::OnceLock::new();
    const ROW: [std::sync::OnceLock<(i32, i64, [u64; 32])>; 16] = [EMPTY; 16];
    [ROW; 33]
};
impl<const N: usize> MpFloat<N> {
    #[inline]
    fn constant(c: Constant) -> Self {
        if N <= 32 {
            let &(kind, exponent, ref data) = CONSTANT_CACHE[N][c as usize].get_or_init(|| {
                let value = Self::constant_uncached(c);
                let mut padded = [0u64; 32];
                padded[..N].copy_from_slice(&value.limbs);
                (value.kind, value.exponent as i64, padded)
            });
            let mut limbs = [0u64; N];
            limbs.copy_from_slice(&data[..N]);
            return Self::exact_decode(kind, exponent, limbs);
        }
        Self::constant_uncached(c)
    }

    fn constant_uncached(c: Constant) -> Self {
        let mut bits = Self::PRECISION_BITS + 32;
        loop {
            let mut lo = Temp::new(bits);
            let mut hi = Temp::new(bits);
            for (x, rnd) in [
                (&mut lo.0, mpfr::rnd_t::RNDD),
                (&mut hi.0, mpfr::rnd_t::RNDU),
            ] {
                unsafe {
                    use Constant::*;
                    let inverse = matches!(
                        c,
                        Log2E | Log10E | Frac1Pi | Frac2Pi | Frac2SqrtPi | Frac1Sqrt2
                    );
                    let base_rnd = if inverse {
                        if matches!(rnd, mpfr::rnd_t::RNDD) {
                            mpfr::rnd_t::RNDU
                        } else {
                            mpfr::rnd_t::RNDD
                        }
                    } else {
                        rnd
                    };
                    match c {
                        E => {
                            mpfr::set_ui(x, 1, base_rnd);
                            mpfr::exp(x, x, base_rnd);
                        }
                        Sqrt2 | Frac1Sqrt2 => {
                            mpfr::set_ui(x, 2, base_rnd);
                            mpfr::sqrt(x, x, base_rnd);
                        }
                        Ln2 | Log2E => {
                            mpfr::const_log2(x, base_rnd);
                        }
                        Ln10 | Log10E => {
                            mpfr::set_ui(x, 10, base_rnd);
                            mpfr::log(x, x, base_rnd);
                        }
                        _ => {
                            mpfr::const_pi(x, base_rnd);
                        }
                    }
                    if matches!(c, Frac2SqrtPi) {
                        mpfr::sqrt(x, x, base_rnd);
                    }
                    if inverse {
                        mpfr::ui_div(
                            x,
                            if matches!(c, Frac2Pi | Frac2SqrtPi) {
                                2
                            } else {
                                1
                            },
                            x,
                            rnd,
                        );
                    }
                    let divisor = match c {
                        FracPi2 => 2,
                        FracPi3 => 3,
                        FracPi4 => 4,
                        FracPi6 => 6,
                        FracPi8 => 8,
                        _ => 1,
                    };
                    if divisor != 1 {
                        mpfr::div_ui(x, x, divisor, rnd);
                    }
                }
            }
            let a = Self::output(|r| unsafe {
                mpfr::set(r, &lo.0, ROUND);
            });
            let b = Self::output(|r| unsafe {
                mpfr::set(r, &hi.0, ROUND);
            });
            if a == b {
                return a;
            }
            bits = bits.checked_mul(2).expect("constant precision overflow");
        }
    }
}
#[allow(non_snake_case)]
impl<const N: usize> FloatConst for MpFloat<N> {
    fn E() -> Self {
        Self::constant(Constant::E)
    }
    fn FRAC_1_PI() -> Self {
        Self::constant(Constant::Frac1Pi)
    }
    fn FRAC_1_SQRT_2() -> Self {
        Self::constant(Constant::Frac1Sqrt2)
    }
    fn FRAC_2_PI() -> Self {
        Self::constant(Constant::Frac2Pi)
    }
    fn FRAC_2_SQRT_PI() -> Self {
        Self::constant(Constant::Frac2SqrtPi)
    }
    fn FRAC_PI_2() -> Self {
        Self::constant(Constant::FracPi2)
    }
    fn FRAC_PI_3() -> Self {
        Self::constant(Constant::FracPi3)
    }
    fn FRAC_PI_4() -> Self {
        Self::constant(Constant::FracPi4)
    }
    fn FRAC_PI_6() -> Self {
        Self::constant(Constant::FracPi6)
    }
    fn FRAC_PI_8() -> Self {
        Self::constant(Constant::FracPi8)
    }
    fn LN_10() -> Self {
        Self::constant(Constant::Ln10)
    }
    fn LN_2() -> Self {
        Self::constant(Constant::Ln2)
    }
    fn LOG10_E() -> Self {
        Self::constant(Constant::Log10E)
    }
    fn LOG2_E() -> Self {
        Self::constant(Constant::Log2E)
    }
    fn PI() -> Self {
        Self::constant(Constant::Pi)
    }
    fn SQRT_2() -> Self {
        Self::constant(Constant::Sqrt2)
    }
}

// Inner-operator parallelism gate. Solver-pool lanes set this flag so heavy
// kernels (e.g. the MPFR SVD) may re-offer independent inner work to the
// ambient Rayon pool. It lives here because the BLAS sources are `include!`d
// into standalone test crates where solver-internal paths do not resolve.
#[doc(hidden)]
pub mod inner_parallel {
    use std::cell::Cell;

    std::thread_local! {
        static ENABLED: Cell<bool> = const { Cell::new(false) };
        static PAIRED: Cell<bool> = const { Cell::new(false) };
    }

    /// True while this thread is running a lane on the solver pool and the
    /// pool has enough spare workers for multi-way inner splits.
    #[inline]
    pub fn active() -> bool {
        ENABLED.with(Cell::get)
    }

    /// True while any spare worker exists beyond the cone lanes: a paired
    /// `rayon::join` of two independent operations pays off with a single
    /// stealer, so it needs far less headroom than column-level splits.
    #[inline]
    pub fn paired() -> bool {
        PAIRED.with(Cell::get)
    }

    /// Work, in 64-bit limb products, that one extra pool task must carry
    /// before an inner region is split. Short spectral panels still need
    /// several independent tasks when a cone leaves many workers idle.
    pub const GRAIN: u128 = 1 << 12;

    /// The inner-split grain ([`GRAIN`]).
    #[inline]
    pub fn grain() -> u128 {
        GRAIN
    }

    /// Limb-product weight of one multiply-add at `bits` of precision.
    #[inline]
    pub fn weight(bits: usize) -> u128 {
        let limbs = bits.div_ceil(64).max(1) as u128;
        limbs * limbs
    }

    /// Tasks worth creating for `work` limb products spread over `items`
    /// independent pieces when `enabled`: at least one grain per task, at
    /// most one task per piece. One means stay serial.
    #[inline]
    pub fn tasks_if(enabled: bool, work: u128, items: usize) -> usize {
        if !enabled || items < 2 {
            return 1;
        }
        (work / grain().max(1)).min(items as u128).max(1) as usize
    }

    /// [`tasks_if`] under the inner-parallel gate ([`active`]).
    #[inline]
    pub fn tasks(work: u128, items: usize) -> usize {
        tasks_if(active(), work, items)
    }

    /// RAII guard enabling [`active`]/[`paired`] until dropped.
    pub struct Guard(bool, bool);

    impl Guard {
        /// Enable both levels (heavy inner splits and pairing).
        pub fn enter() -> Self {
            Self::enter_levels(true, true)
        }

        /// Enable each level independently.
        pub fn enter_levels(inner: bool, paired: bool) -> Self {
            Self(
                ENABLED.with(|c| c.replace(inner)),
                PAIRED.with(|c| c.replace(paired)),
            )
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            ENABLED.with(|c| c.set(self.0));
            PAIRED.with(|c| c.set(self.1));
        }
    }

    /// Independent items a running kernel posts for idle workers of the
    /// same phase. Unlike a Rayon split, the poster never blocks in a join
    /// (where it could steal and start an unrelated heavy task), and helpers
    /// go to the post with the most unclaimed items, so the longest-running
    /// kernel is helped first. Items must be independent; who runs an item
    /// never changes its result.
    pub mod board {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, RwLock};

        #[repr(align(64))]
        struct CachePadded(AtomicUsize);

        struct Post {
            next: CachePadded,
            active: CachePadded,
            panicked: AtomicBool,
            items: usize,
            // Valid while the post is listed or `active > 0` (see `run`).
            job: *const (dyn Fn(usize) + Sync),
        }
        // SAFETY: `job` is `Sync` and outlives every access (see `run`).
        unsafe impl Send for Post {}
        unsafe impl Sync for Post {}

        static BOARD: RwLock<Vec<Arc<Post>>> = RwLock::new(Vec::new());
        // Number of currently listed posts with potentially unclaimed work,
        // checked lock-free by helpers without per-item atomic contention.
        static ACTIVE_POSTS: CachePadded = CachePadded(AtomicUsize::new(0));

        struct PostGuard(Arc<Post>);
        impl Drop for PostGuard {
            fn drop(&mut self) {
                {
                    let mut board = BOARD.write().unwrap();
                    board.retain(|p| !Arc::ptr_eq(p, &self.0));
                    ACTIVE_POSTS.0.store(board.len(), Ordering::Release);
                }
                while self.0.active.0.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                }
            }
        }

        struct Active<'a> {
            post: &'a Post,
            finished: bool,
        }
        impl Drop for Active<'_> {
            fn drop(&mut self) {
                if !self.finished {
                    self.post.panicked.store(true, Ordering::Release);
                }
                self.post.active.0.fetch_sub(1, Ordering::Release);
            }
        }

        std::thread_local! {
            static OFFER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        /// Run `job(0..items)`, posting the items for [`help`] while this
        /// thread runs under [`Offer`]; returns once every item ran.
        pub fn run(items: usize, job: &(dyn Fn(usize) + Sync)) {
            if items < 2 || !OFFER.with(|c| c.get()) {
                (0..items).for_each(job);
                return;
            }
            // SAFETY: PostGuard delists and waits for every helper, including
            // on unwind, so the erased lifetime is never exceeded.
            let job: &'static (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(job) };
            let post = Arc::new(Post {
                next: CachePadded(AtomicUsize::new(0)),
                active: CachePadded(AtomicUsize::new(0)),
                panicked: AtomicBool::new(false),
                items,
                job,
            });
            {
                let mut board = BOARD.write().unwrap();
                board.push(post.clone());
                ACTIVE_POSTS.0.store(board.len(), Ordering::Release);
            }
            let posted = PostGuard(post.clone());
            loop {
                let i = post.next.0.fetch_add(1, Ordering::Relaxed);
                if i >= items {
                    break;
                }
                job(i);
            }
            drop(posted);
            if post.panicked.load(Ordering::Acquire) {
                panic!("board helper panicked while running posted job");
            }
        }

        /// Whether [`run`] posts this thread's items (an [`Offer`] is active).
        pub fn offered() -> bool {
            OFFER.with(|c| c.get())
        }

        /// Run one batch of items from the post with the most unclaimed
        /// items; `false` when nothing is posted.
        pub fn help() -> bool {
            if ACTIVE_POSTS.0.load(Ordering::Acquire) == 0 {
                return false;
            }
            let post = {
                let board = BOARD.read().unwrap();
                let Some(post) = board
                    .iter()
                    .max_by_key(|p| p.items.saturating_sub(p.next.0.load(Ordering::Relaxed)))
                    .filter(|p| p.next.0.load(Ordering::Relaxed) < p.items)
                    .cloned()
                else {
                    return false;
                };
                post.active.0.fetch_add(1, Ordering::Acquire);
                post
            };
            let mut active = Active {
                post: &post,
                finished: false,
            };
            // SAFETY: counted in `active` while listed; the poster waits.
            let job = unsafe { &*post.job };
            loop {
                let i = post.next.0.fetch_add(1, Ordering::Relaxed);
                if i >= post.items {
                    break;
                }
                job(i);
            }
            active.finished = true;
            true
        }

        /// Marks this thread's kernels as runnable with board helpers.
        pub struct Offer(bool);
        impl Offer {
            pub fn enter() -> Self {
                Self(OFFER.with(|c| c.replace(true)))
            }
        }
        impl Drop for Offer {
            fn drop(&mut self) {
                OFFER.with(|c| c.set(self.0));
            }
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn panicking_jobs_release_posts_and_helpers() {
                let _offer = Offer::enter();
                assert!(std::panic::catch_unwind(|| run(2, &|_| panic!("poster"))).is_err());
                assert!(BOARD.read().unwrap().is_empty());
                assert_eq!(ACTIVE_POSTS.0.load(Ordering::Acquire), 0);

                assert!(std::panic::catch_unwind(|| {
                    run(2, &|i| {
                        if i == 0 {
                            assert!(std::panic::catch_unwind(help).is_err());
                        } else {
                            panic!("helper");
                        }
                    });
                })
                .is_err());
                assert!(BOARD.read().unwrap().is_empty());
                assert_eq!(ACTIVE_POSTS.0.load(Ordering::Acquire), 0);
                assert!(!help());
            }
        }
    }
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
