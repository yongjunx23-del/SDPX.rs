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
/// Exact-integer reference conversions. Test-only oracle for the residue
/// kernels (see the module docs): not part of the production arithmetic.
#[cfg(test)]
mod integer;
pub use exact::Exact;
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
}
macro_rules! primitive_scalar {
    ($t:ty) => {
        impl Scalar for $t {
            fn exact(&self) -> Option<Exact> {
                self.is_finite().then(|| Exact::from_f64(*self as f64))
            }
            fn mersenne31(&self) -> Option<u32> {
                let v = *self as f64;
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
                Some(std::mem::size_of::<$t>())
            }
            fn wire_tag() -> u64 {
                crate::wire::primitive_tag(std::mem::size_of::<$t>())
            }
            fn write_wire(self, out: &mut [u8]) -> bool {
                if out.len() != std::mem::size_of::<$t>() {
                    return false;
                }
                out.copy_from_slice(&self.to_bits().to_le_bytes());
                true
            }
            fn read_wire(bytes: &[u8]) -> Option<Self> {
                let bytes: [u8; std::mem::size_of::<$t>()] = bytes.try_into().ok()?;
                let mut word = [0u8; 8];
                word[..bytes.len()].copy_from_slice(&bytes);
                Some(Self::from_bits(u64::from_le_bytes(word) as _))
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
            fn powi(self, n: i32) -> Self {
                self.powi(n)
            }
            #[inline]
            fn powf(self, n: Self) -> Self {
                self.powf(n)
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
    };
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
primitive_scalar!(f64);

const ROUND: mpfr::rnd_t = mpfr::rnd_t::RNDN;
// The inline representation is deliberately limited to 64-bit GMP builds.
const _: () = assert!(gmp::NUMB_BITS == 64 && std::mem::size_of::<gmp::limb_t>() == 8);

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
    let mut v = (u128::MAX / d1 as u128 - (1u128 << 64)) as u64;
    let mut p = d1.wrapping_mul(v).wrapping_add(d0);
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

    /// Apply `[c s; -s c]` to adjacent entries of independent strided rows.
    /// Each destination is the correctly rounded sum of two products, exactly
    /// as in two calls to `dot_fma2`. Coefficient descriptors are reused across
    /// rows; descriptors never outlive the owned values they borrow.
    pub fn rotate_adjacent_rows(rows: &mut [Self], stride: usize, p: usize, c: &Self, s: &Self) {
        assert!(stride > 0 && p + 1 < stride && rows.len() % stride == 0);
        let negative_s = -*s;
        let (cd, sd, nsd) = (c.descriptor(), s.descriptor(), negative_s.descriptor());
        for row in rows.chunks_exact_mut(stride) {
            if N <= exactdot::INLINE_N {
                let (x, y) = (row[p], row[p + 1]);
                row[p] = Self::dot_fma2(c, &x, s, &y);
                row[p + 1] = Self::dot_fma2(&negative_s, &x, c, &y);
                continue;
            }
            if [c, s, &row[p], &row[p + 1]]
                .iter()
                .any(|v| !matches!(v.kind.abs(), mpfr::ZERO_KIND | mpfr::REGULAR_KIND))
            {
                let (x, y) = (row[p], row[p + 1]);
                row[p] = Self::dot_fma2(c, &x, s, &y);
                row[p + 1] = Self::dot_fma2(&negative_s, &x, c, &y);
                continue;
            }
            let (x, y) = (row[p].descriptor(), row[p + 1].descriptor());
            let first = Self::output(|r| unsafe {
                mpfr::fmma(r, &cd, &x, &sd, &y, ROUND);
            });
            let second = Self::output(|r| unsafe {
                mpfr::fmma(r, &nsd, &x, &cd, &y, ROUND);
            });
            row[p] = first;
            row[p + 1] = second;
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
        let power =
            |a: &Self| a.limbs[N - 1] == 1 << 63 && a.limbs[..N - 1].iter().all(|&l| l == 0);
        let other = if power(self) {
            Some(b)
        } else if power(b) {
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
        if N > exactdot::SCHOOLBOOK_N {
            // GMP writes all 2N product limbs: no buffer clearing.
            let mut buf = MaybeUninit::<[u64; 2 * exactdot::MAX_N]>::uninit();
            let ptr = buf.as_mut_ptr().cast::<u64>();
            // SAFETY: the buffer holds 2N <= 2*MAX_N limbs and does not overlap
            // the operands; mpn_mul_n initializes exactly those 2N limbs, and
            // only they are referenced afterwards.
            let prod = unsafe {
                exactdot::mpn_mul_n::<N>(ptr, self.limbs.as_ptr(), b.limbs.as_ptr());
                std::slice::from_raw_parts_mut(ptr, 2 * N)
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
    /// Normalize and round an exact `2N`-limb product to nearest-even.
    #[inline(always)]
    fn round_product(&self, b: &Self, prod: &mut [u64], mut e: i64) -> Option<Self> {
        // 0.Ma * 0.Mb lies in [1/4, 1): normalize by at most one bit.
        if prod[2 * N - 1] >> 63 == 0 {
            let mut carry = 0;
            for limb in prod.iter_mut() {
                let next = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next;
            }
            e -= 1;
        }
        let round = prod[N - 1] >> 63 == 1;
        let sticky = prod[N - 1] << 1 != 0 || prod[..N - 1].iter().any(|&l| l != 0);
        let mut limbs = [0u64; N];
        limbs.copy_from_slice(&prod[N..]);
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
        // The lean window below beats `mpfr_fma` through 16 limbs on Apple M4
        // (512 bits 13%, 768 bits 11%, 1024 bits 2% per FMA).
        if N > 16
            || [self, a, b]
                .iter()
                .any(|v| v.kind.abs() != mpfr::REGULAR_KIND)
        {
            return None;
        }
        const SAFE: i64 = 1 << 29;
        if [self, a, b]
            .iter()
            .any(|v| !(-SAFE..=SAFE).contains(&(v.exponent as i64)))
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
        // 2N+2 limbs hold the full product, shifted addend, and one carry bit.
        if !(-127..=p + 127).contains(&d) {
            return None;
        }
        let sp = ep - 2 * p;
        let sb = b.exponent as i64 - p;
        let scale = sp.min(sb);
        let sx = (self.kind < 0) != (a.kind < 0);
        let sy = b.kind < 0;
        if d <= p {
            return Self::fma_low(&self.limbs, &a.limbs, &b.limbs, sx, sy, d, sp);
        }
        if N > exactdot::SCHOOLBOOK_N {
            // Shifting the full product loses to MPFR above the inlined product.
            return None;
        }
        Some(exactdot::with_limbs::<N, _>(|xb| {
            exactdot::with_limbs::<N, _>(|yb| {
                let w = 2 * N + 2;
                let xb = &mut xb[..w];
                let yb = &mut yb[..w];
                exactdot::mul_limbs::<N>(&self.limbs, &a.limbs, &mut xb[..2 * N]);
                let shift = (sp - scale) as usize;
                Self::shift_exact_limbs(xb, shift);
                let shift = (sb - scale) as usize;
                let (q, r) = (shift / 64, shift % 64);
                for (i, &limb) in b.limbs.iter().enumerate() {
                    yb[q + i] |= limb << r;
                    if r != 0 {
                        yb[q + i + 1] |= limb >> (64 - r);
                    }
                }
                Self::add_exact_limbs(xb, sx, yb, sy, scale)
            })
        }))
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
        exactdot::with_limbs::<N, _>(|buf| {
            let w = 2 * N + 2;
            let buf = &mut buf[..w];
            exactdot::mul_limbs::<N>(x, y, &mut buf[..2 * N]);
            // The addend is z·2^s with s = p - d in [0, p+127]: limbs q..=q+N.
            let s = (64 * N as i64 - d) as usize;
            let (q, r) = (s / 64, (s % 64) as u32);
            // The sum is below 2^(128N+128), so carries and borrows stay
            // inside the 2N+2 limbs.
            let mut lane = *z;
            let top = if r == 0 {
                0
            } else if N <= 4 {
                let top = z[N - 1] >> (64 - r);
                for i in (1..N).rev() {
                    lane[i] = (z[i] << r) | (z[i - 1] >> (64 - r));
                }
                lane[0] = z[0] << r;
                top
            } else {
                // SAFETY: `lane` and `z` are distinct N-limb arrays and 0 < r < 64.
                unsafe { gmp::mpn_lshift(lane.as_mut_ptr(), z.as_ptr(), N as _, r) }
            };
            let negative = if sx == sy {
                let c = if N <= 4 {
                    let mut carry = false;
                    for i in 0..N {
                        let (v, c1) = buf[q + i].overflowing_add(lane[i]);
                        let (v, c2) = v.overflowing_add(carry as u64);
                        buf[q + i] = v;
                        carry = c1 | c2;
                    }
                    carry as u64
                } else {
                    // SAFETY: q <= N + 1, so limbs q..q+N lie inside `buf`.
                    let at = unsafe { buf.as_mut_ptr().add(q) };
                    unsafe { gmp::mpn_add_n(at, at, lane.as_ptr(), N as _) }
                };
                let (mut i, mut carry) = (q + N, top + c);
                while carry != 0 {
                    let (v, o) = buf[i].overflowing_add(carry);
                    buf[i] = v;
                    carry = o as u64;
                    i += 1;
                }
                sx
            } else {
                let b = if N <= 4 {
                    let mut borrow = false;
                    for i in 0..N {
                        let (v, b1) = buf[q + i].overflowing_sub(lane[i]);
                        let (v, b2) = v.overflowing_sub(borrow as u64);
                        buf[q + i] = v;
                        borrow = b1 | b2;
                    }
                    borrow as u64
                } else {
                    // SAFETY: q <= N + 1, so limbs q..q+N lie inside `buf`.
                    let at = unsafe { buf.as_mut_ptr().add(q) };
                    unsafe { gmp::mpn_sub_n(at, at, lane.as_ptr(), N as _) }
                };
                let (mut i, mut borrow) = (q + N, top + b);
                while borrow != 0 && i < w {
                    let (v, o) = buf[i].overflowing_sub(borrow);
                    buf[i] = v;
                    borrow = o as u64;
                    i += 1;
                }
                if borrow != 0 {
                    // The addend dominates: two's-complement negation.
                    if N <= 4 {
                        let mut carry = 1u64;
                        for limb in buf.iter_mut() {
                            let (v, o) = (!*limb).overflowing_add(carry);
                            *limb = v;
                            carry = o as u64;
                        }
                    } else {
                        let ptr = buf.as_mut_ptr();
                        unsafe { gmp::mpn_neg(ptr, ptr, w as _) };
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
                for i in kq..N {
                    let src = i - kq;
                    let hi = if kr != 0 && src > 0 {
                        buf[src - 1] >> (64 - kr)
                    } else {
                        0
                    };
                    limbs[i] = (buf[src] << kr) | hi;
                }
            } else {
                let (sq, sr) = ((shift / 64) as usize, (shift % 64) as u32);
                for (l, limb) in limbs.iter_mut().enumerate() {
                    let hi = if sr != 0 && sq + l + 1 < w {
                        buf[sq + l + 1] << (64 - sr)
                    } else {
                        0
                    };
                    *limb = (buf[sq + l] >> sr) | hi;
                }
                let rb = (shift - 1) as usize;
                let (rq, rr) = (rb / 64, rb % 64);
                if (buf[rq] >> rr) & 1 == 1
                    && (limbs[0] & 1 == 1
                        || buf[rq] & ((1u64 << rr) - 1) != 0
                        || buf[..rq].iter().any(|&v| v != 0))
                {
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
        })
    }
    /// Correctly rounded (nearest-even) `self / b` for regular operands:
    /// an N-limb schoolbook quotient of Ma·2^P by Mb on GMP's `submul_1`,
    /// with the round and sticky bits from the remainder. Equal to
    /// `mpfr_div` bit for bit; `None` defers to MPFR.
    fn div_regular(&self, b: &Self) -> Option<Self> {
        // Measured through 16 limbs (1024 bits −9% per division).
        const SAFE: i64 = 1 << 29;
        if N < DIV_MIN_N
            || N > 16
            || self.kind.abs() != mpfr::REGULAR_KIND
            || b.kind.abs() != mpfr::REGULAR_KIND
            || !(-SAFE..=SAFE).contains(&(self.exponent as i64))
            || !(-SAFE..=SAFE).contains(&(b.exponent as i64))
        {
            return None;
        }
        let d = &b.limbs;
        exactdot::with_limbs::<N, _>(|np| {
            let np = &mut np[..2 * N];
            np[N..].copy_from_slice(&self.limbs);
            let mut q = [0u64; N];
            // Ma/Mb is in (1/2, 2): the top quotient bit qh is Ma >= Mb.
            let qh = self.limbs.iter().rev().cmp(d.iter().rev()) != Ordering::Less;
            if qh {
                let mut borrow = false;
                for (n, &v) in np[N..].iter_mut().zip(d) {
                    let (x, b1) = n.overflowing_sub(v);
                    let (x, b2) = x.overflowing_sub(borrow as u64);
                    *n = x;
                    borrow = b1 | b2;
                }
            }
            if N == 2 {
                let (d1, d0) = (d[1], d[0]);
                let dinv = inverse_3by2(d1, d0);
                let (mut n2, mut n1) = (np[3], np[2]);
                for k in (0..2).rev() {
                    let (qq, r1, r0) = div_3by2(n2, n1, np[k], d1, d0, dinv);
                    q[k] = qq;
                    (n2, n1) = (r1, r0);
                }
                (np[1], np[0]) = (n2, n1);
            } else {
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
            let r = &np[..N];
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
            let mut exponent = self.exponent as i64 - b.exponent as i64 + qh as i64;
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
            let kind = if (self.kind < 0) != (b.kind < 0) {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            };
            Some(Self::exact_decode(kind, exponent, limbs))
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
        // Inline wins through 8 limbs on Apple M4 (512 bits: 18 vs 19 ns);
        // MPFR's O(N) assembly is faster from 12 limbs.
        if N > 8 || self.kind.abs() != mpfr::REGULAR_KIND || b.kind.abs() != mpfr::REGULAR_KIND {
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
        // X = Mx * 2^(64(N+1)), Y = My * 2^(64(N+1) - d), both exact in W limbs
        // (top limb spare for the carry); value = (X +- Y) * 2^(ex - P - 64(N+1)).
        exactdot::with_limbs::<N, _>(|xb| {
            exactdot::with_limbs::<N, _>(|yb| Self::add_aligned(x, sx, ex, y, sy, d, xb, yb))
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn add_aligned(
        x: &Self,
        sx: bool,
        ex: i64,
        y: &Self,
        sy: bool,
        d: i64,
        xb: &mut [u64],
        yb: &mut [u64],
    ) -> Option<Self> {
        let p = Self::PRECISION_BITS as i64;
        let regular = |negative: bool| {
            if negative {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            }
        };
        let w = 2 * N + 2;
        xb[N + 1..2 * N + 1].copy_from_slice(&x.limbs);
        {
            let (q, r) = ((d / 64) as usize, (d % 64) as u32);
            // y placed at limbs N+1.., shifted right by d bits.
            for (i, &l) in y.limbs.iter().enumerate() {
                let at = N + 1 + i - q;
                if r == 0 {
                    yb[at] |= l;
                } else {
                    yb[at] |= l >> r;
                    yb[at - 1] |= l << (64 - r);
                }
            }
        }
        let xb = &mut xb[..w];
        let yb = &yb[..w];
        let negative;
        if sx == sy {
            let mut carry = false;
            for (a, &c) in xb.iter_mut().zip(yb) {
                let (v, c1) = a.overflowing_add(c);
                let (v, c2) = v.overflowing_add(carry as u64);
                *a = v;
                carry = c1 | c2;
            }
            debug_assert!(!carry);
            negative = sx;
        } else {
            // |X| vs |Y|: subtract the smaller magnitude from the larger.
            let x_ge = xb
                .iter()
                .rev()
                .zip(yb.iter().rev())
                .find(|(a, c)| a != c)
                .map_or(true, |(a, c)| a > c);
            // In place: each limb of X is read once before it is written.
            let mut borrow = false;
            for i in 0..w {
                let (big, small) = if x_ge { (xb[i], yb[i]) } else { (yb[i], xb[i]) };
                let (v, b1) = big.overflowing_sub(small);
                let (v, b2) = v.overflowing_sub(borrow as u64);
                xb[i] = v;
                borrow = b1 | b2;
            }
            negative = if x_ge { sx } else { sy };
        }
        let Some(top) = xb.iter().rposition(|&l| l != 0) else {
            // Exact cancellation: +0 under nearest-even.
            return Some(Self::default());
        };
        // Highest set bit h; mantissa = bits [h-P+1, h].
        let h = top as i64 * 64 + 63 - xb[top].leading_zeros() as i64;
        let mut e = h + ex - p - 64 * (N as i64 + 1) + 1;
        let shift = h + 1 - p; // right shift of X giving the mantissa (may be <= 0)
        let mut limbs = [0u64; N];
        let bit = |i: i64| -> u64 {
            if i < 0 || i >= 64 * w as i64 {
                0
            } else {
                (xb[(i / 64) as usize] >> (i % 64)) & 1
            }
        };
        let (round, sticky) = if shift > 0 {
            let (q, r) = ((shift / 64) as usize, (shift % 64) as u32);
            for (k, limb) in limbs.iter_mut().enumerate() {
                let lo = xb.get(q + k).copied().unwrap_or(0);
                let hi = xb.get(q + k + 1).copied().unwrap_or(0);
                *limb = if r == 0 {
                    lo
                } else {
                    (lo >> r) | (hi << (64 - r))
                };
            }
            let round = bit(shift - 1) == 1;
            let rb = shift - 1;
            let sticky = (0..(rb / 64) as usize).any(|i| xb[i] != 0)
                || (rb % 64 != 0 && xb[(rb / 64) as usize] & ((1u64 << (rb % 64)) - 1) != 0);
            (round, sticky)
        } else {
            // Fewer than P significant bits: exact, shift left.
            let left = -shift;
            let (q, r) = ((left / 64) as usize, (left % 64) as u32);
            for k in 0..N {
                let src = k as i64 - q as i64;
                let lo = if src >= 0 { xb[src as usize] } else { 0 };
                let below = if src >= 1 { xb[src as usize - 1] } else { 0 };
                limbs[k] = if r == 0 {
                    lo
                } else {
                    (lo << r) | (below >> (64 - r))
                };
            }
            (false, false)
        };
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
                limbs[N - 1] = 1 << 63;
                e += 1;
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
        let s = CString::new(s).map_err(|_| error("embedded NUL in number"))?;
        let mut status = 0;
        let value = Self::try_output(|r| unsafe {
            status = mpfr::set_str(r, s.as_ptr(), radix as _, ROUND);
        });
        if status != 0 {
            Err(error("invalid number"))
        } else {
            value.ok_or_else(|| error("exponent outside the i32 range"))
        }
    }
    /// Decimal scientific notation; absent digit count guarantees binary round-trip.
    pub fn to_decimal(self, digits: Option<usize>) -> String {
        if self.is_nan() {
            return "NaN".into();
        }
        if self.is_infinite() {
            return if self.is_sign_negative() {
                "-inf"
            } else {
                "inf"
            }
            .into();
        }
        if self.is_zero() {
            return if self.is_sign_negative() { "-0" } else { "0" }.into();
        }
        let d = self.descriptor();
        let mut exponent = 0;
        unsafe {
            let ptr = mpfr::get_str(
                std::ptr::null_mut(),
                &mut exponent,
                10,
                digits.map(|n| n.max(1)).unwrap_or(0),
                &d,
                ROUND,
            );
            assert!(!ptr.is_null(), "MPFR decimal formatting failed");
            let mantissa = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            mpfr::free_str(ptr);
            let (sign, m) = if let Some(m) = mantissa.strip_prefix('-') {
                ("-", m)
            } else {
                ("", mantissa.as_str())
            };
            if m.len() == 1 {
                format!("{}{}e{}", sign, m, exponent - 1)
            } else {
                format!("{}{}.{}e{}", sign, &m[..1], &m[1..], exponent - 1)
            }
        }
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
        self.mul_regular(&b)
            .unwrap_or_else(|| self.binary(b, mpfr::mul))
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
    fn sqrt(self) -> Self {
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
    fn dot_slices(a: &[Self], b: &[Self]) -> Self {
        exactdot::dot_slices(a, b, |terms| Self::dot_fma_chain(terms))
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
    /// before an inner region is split.
    pub const GRAIN: u128 = 1 << 15;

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
        // Remaining unclaimed items across listed posts, read lock-free by helpers.
        static UNCLAIMED: CachePadded = CachePadded(AtomicUsize::new(0));

        struct PostGuard(Arc<Post>);
        impl Drop for PostGuard {
            fn drop(&mut self) {
                BOARD.write().unwrap().retain(|p| !Arc::ptr_eq(p, &self.0));
                while self.0.active.0.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                }
                let claimed = self.0.next.0.load(Ordering::Acquire).min(self.0.items);
                let remaining = self.0.items - claimed;
                if remaining > 0 {
                    UNCLAIMED.0.fetch_sub(remaining, Ordering::Release);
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
                UNCLAIMED.0.fetch_add(items, Ordering::Release);
                board.push(post.clone());
            }
            let posted = PostGuard(post.clone());
            loop {
                let i = post.next.0.fetch_add(1, Ordering::Relaxed);
                if i >= items {
                    break;
                }
                UNCLAIMED.0.fetch_sub(1, Ordering::Release);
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
            if UNCLAIMED.0.load(Ordering::Acquire) == 0 {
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
                UNCLAIMED.0.fetch_sub(1, Ordering::Release);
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
                assert_eq!(UNCLAIMED.0.load(Ordering::Acquire), 0);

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
                assert_eq!(UNCLAIMED.0.load(Ordering::Acquire), 0);
                assert!(!help());
            }
        }
    }
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
