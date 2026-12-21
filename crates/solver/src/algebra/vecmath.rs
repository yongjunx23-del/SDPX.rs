use super::{FloatT, ScalarMath, VectorMath};
use rayon::prelude::*;
use std::borrow::Borrow;
use std::cell::RefCell;
use std::iter::zip;
use std::sync::Arc;

// Long vector operations on the solver's main thread run in its worker pool
// (a longer threshold for native floats). Only elementwise operations and order-free reductions
// (max, all) are split, so results are bitwise identical to the serial
// loops. Calls from pool workers stay serial.
thread_local! {
    static VECTOR_POOL: RefCell<Option<Arc<rayon::ThreadPool>>> = const { RefCell::new(None) };
}
const VECTOR_CHUNK: usize = 2048;
/// Minimum length worth a pool dispatch: MPFR elementwise operations cost
/// tens of ns each, binary64/32 about one, so native floats need ~16x more.
const VECTOR_MIN_LEN: usize = 4096;
const VECTOR_MIN_LEN_NATIVE: usize = 1 << 16;

/// Registers a pool for this thread's long vector operations until dropped.
pub(crate) struct VectorPoolGuard(Option<Arc<rayon::ThreadPool>>);

impl VectorPoolGuard {
    pub(crate) fn install(pool: Option<Arc<rayon::ThreadPool>>) -> Self {
        let pool = pool.filter(|p| p.current_num_threads() > 1);
        Self(VECTOR_POOL.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), pool)))
    }
}

impl Drop for VectorPoolGuard {
    fn drop(&mut self) {
        let previous = self.0.take();
        VECTOR_POOL.with(|slot| *slot.borrow_mut() = previous);
    }
}

/// The slice as `f64` when `T` is `f64`, for branch-free lane scans.
#[inline(always)]
fn as_f64<T: FloatT>(v: &[T]) -> Option<&[f64]> {
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>())
        // SAFETY: `T` is exactly `f64`, so the layout and length are identical.
        .then(|| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<f64>(), v.len()) })
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn as_f64_mut<T: FloatT>(v: &mut [T]) -> Option<&mut [f64]> {
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>())
        // SAFETY: `T` is exactly `f64`, so the layout and length are identical.
        .then(|| unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<f64>(), v.len()) })
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn x86_avx2_fma() -> bool {
    crate::algebra::has_avx2_fma()
}

/// All entries finite: `x·0` is ±0 for finite `x` and NaN for ±inf or NaN,
/// so an 8-lane sum is finite exactly when every entry is.
fn f64_finite(v: &[f64]) -> bool {
    #[inline(always)]
    fn body(v: &[f64]) -> bool {
        let mut lanes = [0.0f64; 8];
        let chunks = v.chunks_exact(8);
        let tail = chunks.remainder();
        for c in chunks {
            for k in 0..8 {
                lanes[k] += c[k] * 0.0;
            }
        }
        let tail = tail.iter().fold(0.0, |a, &x| a + x * 0.0);
        (lanes.iter().sum::<f64>() + tail).is_finite()
    }
    #[cfg(target_arch = "x86_64")]
    if x86_avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(v: &[f64]) -> bool {
            body(v)
        }
        return unsafe { wide(v) };
    }
    body(v)
}

/// `max |x|` with NaN propagated as in the scalar scan (any NaN gives NaN);
/// a max is exact, so the lane split does not change the value.
fn f64_norm_inf(v: &[f64]) -> f64 {
    #[inline(always)]
    fn body(v: &[f64]) -> f64 {
        let (mut lanes, mut nan) = ([0.0f64; 8], [false; 8]);
        let chunks = v.chunks_exact(8);
        let tail = chunks.remainder();
        for c in chunks {
            for k in 0..8 {
                lanes[k] = lanes[k].max(c[k].abs());
                nan[k] |= c[k].is_nan();
            }
        }
        let mut out = lanes.iter().fold(0.0f64, |a, &b| a.max(b));
        let mut any_nan = nan.iter().any(|&b| b);
        for &x in tail {
            out = out.max(x.abs());
            any_nan |= x.is_nan();
        }
        if any_nan {
            f64::NAN
        } else {
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    if x86_avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(v: &[f64]) -> f64 {
            body(v)
        }
        return unsafe { wide(v) };
    }
    body(v)
}

fn vector_pool<T: FloatT>(len: usize) -> Option<Arc<rayon::ThreadPool>> {
    let min = if T::IS_MPFR {
        VECTOR_MIN_LEN
    } else {
        VECTOR_MIN_LEN_NATIVE
    };
    if len < min || rayon::current_thread_index().is_some() {
        return None;
    }
    VECTOR_POOL.with(|slot| slot.borrow().clone())
}

fn par_update<T: FloatT>(v: &mut [T], f: impl Fn(&mut T) + Sync + Send) -> bool {
    let Some(pool) = vector_pool::<T>(v.len()) else {
        return false;
    };
    pool.install(|| {
        v.par_chunks_mut(VECTOR_CHUNK)
            .for_each(|chunk| chunk.iter_mut().for_each(&f))
    });
    true
}

fn par_update_with<T: FloatT>(v: &mut [T], x: &[T], f: impl Fn(&mut T, T) + Sync + Send) -> bool {
    let Some(pool) = vector_pool::<T>(v.len()) else {
        return false;
    };
    pool.install(|| {
        v.par_chunks_mut(VECTOR_CHUNK)
            .zip(x.par_chunks(VECTOR_CHUNK))
            .for_each(|(chunk, x)| zip(chunk, x).for_each(|(v, &x)| f(v, x)))
    });
    true
}

/// Multiply-add `a * b + c` using hardware FMA on targets that compile native
/// FMA instructions for binary64, and `a * b + c` otherwise.
///
/// On portable x86-64 builds (baseline SSE2 without compile-time `+fma`),
/// `f64::mul_add` lowers to an external C `libm fma()` call per element and
/// inhibits auto-vectorization. On `MpFloat<N>`, callers of `fast_fma` only
/// need ordinary working-precision multiply-add (exact dots use `dot_fma`).
#[inline(always)]
pub(crate) fn fast_fma<T: FloatT>(a: T, b: T, c: T) -> T {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) && !T::IS_MPFR {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `y[i] += x[i]`, pooled like the elementwise `VectorMath` operations.
pub(crate) fn add_assign<T: FloatT>(y: &mut [T], x: &[T]) {
    assert_eq!(y.len(), x.len());
    if !par_update_with(y, x, |y, x| *y += x) {
        zip(y, x).for_each(|(y, &x)| *y += x);
    }
}

impl<T: FloatT> VectorMath<T> for [T] {
    fn copy_from(&mut self, src: &[T]) -> &mut Self {
        assert_eq!(self.len(), src.len());
        if T::IS_MPFR {
            if let Some(pool) = vector_pool::<T>(self.len()) {
                pool.install(|| {
                    self.par_chunks_mut(VECTOR_CHUNK)
                        .zip(src.par_chunks(VECTOR_CHUNK))
                        .for_each(|(d, s)| d.copy_from_slice(s));
                });
                return self;
            }
        }
        self.copy_from_slice(src);
        self
    }

    fn select(&self, index: &[bool]) -> Vec<T> {
        assert_eq!(self.len(), index.len());
        zip(self, index)
            .filter(|(_x, &b)| b)
            .map(|(&x, _b)| x)
            .collect()
    }

    fn scalarop(&mut self, op: impl Fn(T) -> T) -> &mut Self {
        for x in &mut *self {
            *x = op(*x);
        }
        self
    }

    fn scalarop_from(&mut self, op: impl Fn(T) -> T, v: &[T]) -> &mut Self {
        for (x, v) in zip(&mut *self, v) {
            *x = op(*v);
        }
        self
    }

    fn translate(&mut self, c: T) -> &mut Self {
        //NB: translate is a scalar shift of all variables and is
        //used only in the NN cone to force vectors into R^n_+
        if par_update(self, |x| *x = *x + c) {
            return self;
        }
        self.scalarop(|x| x + c)
    }

    fn set(&mut self, c: T) -> &mut Self {
        if T::IS_MPFR {
            if let Some(pool) = vector_pool::<T>(self.len()) {
                pool.install(|| {
                    self.par_chunks_mut(VECTOR_CHUNK)
                        .for_each(|chunk| chunk.fill(c));
                });
                return self;
            }
        }
        self.fill(c);
        self
    }

    fn scale(&mut self, c: T) -> &mut Self {
        if par_update(self, |x| *x = *x * c) {
            return self;
        }
        #[cfg(target_arch = "x86_64")]
        if x86_avx2_fma() {
            if let Some(v) = as_f64_mut(self) {
                let cf = unsafe { *(&c as *const T as *const f64) };
                #[target_feature(enable = "avx2")]
                unsafe fn wide(v: &mut [f64], c: f64) {
                    for x in v.iter_mut() {
                        *x *= c;
                    }
                }
                unsafe { wide(v, cf) };
                return self;
            }
        }
        self.scalarop(|x| x * c)
    }

    fn recip(&mut self) -> &mut Self {
        if par_update(self, |x| *x = T::recip(*x)) {
            return self;
        }
        self.scalarop(T::recip)
    }

    fn sqrt(&mut self) -> &mut Self {
        if par_update(self, |x| *x = T::sqrt(*x)) {
            return self;
        }
        self.scalarop(T::sqrt)
    }

    fn rsqrt(&mut self) -> &mut Self {
        if par_update(self, |x| *x = T::recip(T::sqrt(*x))) {
            return self;
        }
        self.scalarop(|x| T::recip(T::sqrt(x)))
    }

    fn negate(&mut self) -> &mut Self {
        if par_update(self, |x| *x = -*x) {
            return self;
        }
        self.scalarop(|x| -x)
    }

    fn hadamard(&mut self, y: &[T]) -> &mut Self {
        assert_eq!(self.len(), y.len());
        if par_update_with(self, y, |x, y| *x *= y) {
            return self;
        }
        #[cfg(target_arch = "x86_64")]
        if x86_avx2_fma() {
            if let Some(b) = as_f64(y) {
                if let Some(a) = as_f64_mut(self) {
                    #[target_feature(enable = "avx2")]
                    unsafe fn wide(a: &mut [f64], b: &[f64]) {
                        for (x, &y) in a.iter_mut().zip(b) {
                            *x *= y;
                        }
                    }
                    unsafe { wide(a, b) };
                    return self;
                }
            }
        }
        zip(&mut *self, y).for_each(|(x, y)| *x *= *y);
        self
    }

    fn clip(&mut self, min_thresh: T, max_thresh: T) -> &mut Self {
        if par_update(self, |x| *x = x.clip(min_thresh, max_thresh)) {
            return self;
        }
        self.scalarop(|x| x.clip(min_thresh, max_thresh))
    }

    fn dot(&self, y: &[T]) -> T {
        assert_eq!(self.len(), y.len());
        if self.is_empty() {
            return T::zero();
        }
        if let (Some(a), Some(b)) = (as_f64(self), as_f64(y)) {
            if a.len() < 32 {
                #[inline(always)]
                fn short_dot<const FMA: bool>(a: &[f64], b: &[f64]) -> f64 {
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    let mut i = 0;
                    while i + 4 <= a.len() {
                        if FMA {
                            s0 = a[i].mul_add(b[i], s0);
                            s1 = a[i + 1].mul_add(b[i + 1], s1);
                            s2 = a[i + 2].mul_add(b[i + 2], s2);
                            s3 = a[i + 3].mul_add(b[i + 3], s3);
                        } else {
                            s0 += a[i] * b[i];
                            s1 += a[i + 1] * b[i + 1];
                            s2 += a[i + 2] * b[i + 2];
                            s3 += a[i + 3] * b[i + 3];
                        }
                        i += 4;
                    }
                    let mut sum = (s0 + s1) + (s2 + s3);
                    while i < a.len() {
                        sum = if FMA {
                            a[i].mul_add(b[i], sum)
                        } else {
                            sum + a[i] * b[i]
                        };
                        i += 1;
                    }
                    sum
                }
                #[cfg(target_arch = "x86_64")]
                let sum = if x86_avx2_fma() {
                    #[target_feature(enable = "avx2,fma")]
                    unsafe fn wide(a: &[f64], b: &[f64]) -> f64 {
                        short_dot::<true>(a, b)
                    }
                    unsafe { wide(a, b) }
                } else {
                    short_dot::<false>(a, b)
                };
                #[cfg(not(target_arch = "x86_64"))]
                let sum = short_dot::<{ cfg!(any(target_arch = "aarch64", target_feature = "fma")) }>(
                    a, b,
                );
                return T::from_f64(sum).unwrap();
            }
            if a.len() <= i32::MAX as usize {
                let d = unsafe { blas::ddot(a.len() as i32, a, 1, b, 1) };
                return T::from_f64(d).unwrap();
            }
        }
        if T::IS_MPFR {
            if let Some(pool) = vector_pool::<T>(self.len()) {
                let chunks =
                    (pool.current_num_threads() * 2).min(self.len().div_ceil(VECTOR_CHUNK));
                if chunks > 1 {
                    return T::dot_slices_chunked(self, y, chunks, &|n, f| {
                        pool.install(|| (0..n).into_par_iter().for_each(f))
                    });
                }
            }
            return T::dot_slices(self, y);
        }
        zip(self, y).fold(T::zero(), |acc, (&x, &y)| fast_fma(x, y, acc))
    }

    fn dist(&self, y: &Self) -> T {
        let dist2 = zip(self, y).fold(T::zero(), |acc, (&x, &y)| acc + T::powi(x - y, 2));
        T::sqrt(dist2)
    }

    fn sum(&self) -> T {
        self.iter().fold(T::zero(), |acc, &x| acc + x)
    }

    fn sumsq(&self) -> T {
        self.dot(self)
    }

    // 2-norm
    fn norm(&self) -> T {
        if self.is_empty() {
            return T::zero();
        }
        if let Some(v) = as_f64(self) {
            let n = f64_norm2_blue(v);
            if n.is_finite() {
                return T::from_f64(n).unwrap();
            }
            return stable_norm(self.iter());
        }
        if T::IS_MPFR {
            let sumsq = self.dot(self);
            if sumsq.is_finite() {
                if sumsq > T::zero() {
                    return sumsq.sqrt();
                }
                if sumsq.is_zero() && self.iter().all(|x| x.is_zero()) {
                    return T::zero();
                }
            }
            return stable_norm(self.iter());
        }
        stable_norm(self.iter())
    }

    //2-norm of elementwise product self.*v
    fn norm_scaled(&self, v: &[T]) -> T {
        assert_eq!(self.len(), v.len());
        stable_norm(izip!(self, v).map(|(&yi, &vi)| yi * vi))
    }

    // 2-norm of (self + α.dz)
    fn norm_shifted(&self, dz: &[T], α: T) -> T {
        stable_norm(izip!(self, dz).map(|(&zi, &dzi)| zi + α * dzi))
    }

    // Returns infinity norm
    fn norm_inf(&self) -> T {
        if let Some(v) = as_f64(self) {
            return T::from_f64(f64_norm_inf(v)).unwrap();
        }
        fn serial<T: FloatT>(v: &[T]) -> T {
            let mut out = T::zero();
            for &v in v {
                if v.is_nan() {
                    return T::nan();
                }
                out = T::max(out, v.abs());
            }
            out
        }
        // A max is exact, so chunk maxima combine to the serial result; any
        // NaN chunk makes the whole result NaN, as in the serial scan.
        if let Some(pool) = vector_pool::<T>(self.len()) {
            let parts: Vec<T> =
                pool.install(|| self.par_chunks(VECTOR_CHUNK).map(serial).collect());
            if parts.iter().any(|v| v.is_nan()) {
                return T::nan();
            }
            return parts.into_iter().fold(T::zero(), T::max);
        }
        serial(self)
    }

    // Returns one norm
    fn norm_one(&self) -> T {
        self.iter().fold(T::zero(), |acc, v| acc + v.abs())
    }

    //inf-norm of elementwise product self.*v
    fn norm_inf_scaled(&self, v: &Self) -> T {
        assert_eq!(self.len(), v.len());
        if T::IS_MPFR {
            if let Some(pool) = vector_pool::<T>(self.len()) {
                return pool.install(|| {
                    self.par_chunks(VECTOR_CHUNK)
                        .zip(v.par_chunks(VECTOR_CHUNK))
                        .map(|(xs, ys)| {
                            xs.iter()
                                .zip(ys)
                                .fold(T::zero(), |acc, (&x, &y)| T::max(acc, T::abs(x * y)))
                        })
                        .reduce(T::zero, T::max)
                });
            }
        }
        zip(self, v).fold(T::zero(), |acc, (&x, &y)| T::max(acc, T::abs(x * y)))
    }

    //

    // max absolute difference (used for unit testing)
    fn norm_inf_diff(&self, b: &[T]) -> T {
        zip(self, b).fold(T::zero(), |acc, (x, y)| T::max(acc, T::abs(*x - *y)))
    }

    fn minimum(&self) -> T {
        self.iter().fold(T::infinity(), |r, &s| T::min(r, s))
    }

    fn maximum(&self) -> T {
        self.iter().fold(-T::infinity(), |r, &s| T::max(r, s))
    }

    fn mean(&self) -> T {
        let mean = if self.is_empty() {
            T::zero()
        } else {
            let num = self.iter().fold(T::zero(), |r, &s| r + s);
            let den = T::from_usize(self.len()).unwrap();
            num / den
        };
        mean
    }

    fn is_finite(&self) -> bool {
        if let Some(v) = as_f64(self) {
            return f64_finite(v);
        }
        if let Some(pool) = vector_pool::<T>(self.len()) {
            return pool.install(|| {
                self.par_chunks(VECTOR_CHUNK)
                    .all(|chunk| chunk.iter().all(|&x| T::is_finite(x)))
            });
        }
        self.iter().all(|&x| T::is_finite(x))
    }

    fn axpby(&mut self, a: T, x: &[T], b: T) -> &mut Self {
        assert_eq!(self.len(), x.len());
        let (zero, one, neg_one) = (T::zero(), T::one(), -T::one());
        if b == zero {
            if a == zero {
                self.fill(zero);
                return self;
            }
            if a == one {
                self.copy_from_slice(x);
                return self;
            }
        } else if a == zero {
            if b == neg_one {
                self.negate();
            } else if b != one {
                self.scale(b);
            }
            return self;
        }
        #[derive(Clone, Copy)]
        enum Kind<T> {
            NegX,
            ScaleX(T),
            AddX,
            SubX,
            FmaPos(T),
            SubFromX,
            NegBoth,
            FmaNeg(T),
            General(T, T),
        }
        let kind = if b == zero {
            if a == neg_one {
                Kind::NegX
            } else {
                Kind::ScaleX(a)
            }
        } else if b == one {
            if a == one {
                Kind::AddX
            } else if a == neg_one {
                Kind::SubX
            } else {
                Kind::FmaPos(a)
            }
        } else if b == neg_one {
            if a == one {
                Kind::SubFromX
            } else if a == neg_one {
                Kind::NegBoth
            } else {
                Kind::FmaNeg(a)
            }
        } else {
            Kind::General(a, b)
        };
        let apply_chunk = |dst: &mut [T], src: &[T]| match kind {
            Kind::NegX => zip(dst, src).for_each(|(y, &x)| *y = -x),
            Kind::ScaleX(a) => zip(dst, src).for_each(|(y, &x)| *y = a * x),
            Kind::AddX => zip(dst, src).for_each(|(y, &x)| *y += x),
            Kind::SubX => zip(dst, src).for_each(|(y, &x)| *y -= x),
            Kind::FmaPos(a) => zip(dst, src).for_each(|(y, &x)| *y = fast_fma(a, x, *y)),
            Kind::SubFromX => zip(dst, src).for_each(|(y, &x)| *y = x - *y),
            Kind::NegBoth => zip(dst, src).for_each(|(y, &x)| *y = -x - *y),
            Kind::FmaNeg(a) => zip(dst, src).for_each(|(y, &x)| *y = fast_fma(a, x, -*y)),
            Kind::General(a, b) => zip(dst, src).for_each(|(y, &x)| *y = a * x + b * (*y)),
        };
        if let Some(pool) = vector_pool::<T>(self.len()) {
            pool.install(|| {
                self.par_chunks_mut(VECTOR_CHUNK)
                    .zip(x.par_chunks(VECTOR_CHUNK))
                    .for_each(|(dst, src)| apply_chunk(dst, src));
            });
        } else {
            apply_chunk(self, x);
        }
        self
    }

    fn waxpby(&mut self, a: T, x: &[T], b: T, y: &[T]) -> &mut Self {
        assert_eq!(self.len(), x.len());
        assert_eq!(self.len(), y.len());
        let (zero, one, neg_one) = (T::zero(), T::one(), -T::one());
        if a == zero {
            return self.axpby(b, y, zero);
        }
        if b == zero {
            return self.axpby(a, x, zero);
        }
        #[derive(Clone, Copy)]
        enum Kind<T> {
            Add,
            Sub,
            RevSub,
            XPlusBy(T),
            AxPlusY(T),
            ByMinusX(T),
            AxMinusY(T),
            General(T, T),
        }
        let kind = if a == one && b == one {
            Kind::Add
        } else if a == one && b == neg_one {
            Kind::Sub
        } else if a == neg_one && b == one {
            Kind::RevSub
        } else if a == one {
            Kind::XPlusBy(b)
        } else if b == one {
            Kind::AxPlusY(a)
        } else if a == neg_one {
            Kind::ByMinusX(b)
        } else if b == neg_one {
            Kind::AxMinusY(a)
        } else {
            Kind::General(a, b)
        };
        let apply_chunk = |w: &mut [T], x: &[T], y: &[T]| match kind {
            Kind::Add => zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = x + y),
            Kind::Sub => zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = x - y),
            Kind::RevSub => zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = y - x),
            Kind::XPlusBy(b) => zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = fast_fma(b, y, x)),
            Kind::AxPlusY(a) => zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = fast_fma(a, x, y)),
            Kind::ByMinusX(b) => {
                zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = fast_fma(b, y, -x))
            }
            Kind::AxMinusY(a) => {
                zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = fast_fma(a, x, -y))
            }
            Kind::General(a, b) => zip(w, zip(x, y)).for_each(|(w, (&x, &y))| *w = a * x + b * y),
        };
        if let Some(pool) = vector_pool::<T>(self.len()) {
            pool.install(|| {
                self.par_chunks_mut(VECTOR_CHUNK)
                    .zip(x.par_chunks(VECTOR_CHUNK))
                    .zip(y.par_chunks(VECTOR_CHUNK))
                    .for_each(|((w, x), y)| apply_chunk(w, x, y));
            });
        } else {
            apply_chunk(self, x, y);
        }
        self
    }
}

/// Owned scaled sum of squares. Serial construction preserves the vector norm's
/// historical operation order; merging partitions may round differently.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaledNorm<T> {
    scale: T,
    sumsq: T,
}

impl<T: FloatT> ScaledNorm<T> {
    pub(crate) fn from_norm(norm: T) -> Self {
        Self {
            scale: norm,
            sumsq: T::one(),
        }
    }

    /// Norm from an already-accumulated exact sum of squares, rounded once,
    /// then one square root. For high-precision types whose exponent range
    /// makes the overflow-guarding scaled recurrence unnecessary.
    pub(crate) fn from_exact_sumsq(sumsq: T) -> Self {
        if sumsq.is_nan() {
            // Same poison form as the scaled recurrence.
            return Self {
                scale: T::zero(),
                sumsq: T::nan(),
            };
        }
        Self::from_norm(sumsq.sqrt())
    }

    pub(crate) fn from_iter<I, B>(x: I) -> Self
    where
        I: Iterator<Item = B>,
        B: Borrow<T>,
    {
        let (scale, sumsq) = x.filter(|b| *b.borrow() != T::zero()).fold(
            (T::zero(), T::one()),
            |(scale, sumsq), b| {
                let xi = *b.borrow();
                let absxi = xi.abs();
                if scale < absxi {
                    let r = scale / absxi;
                    (absxi, T::one() + sumsq * r * r)
                } else {
                    let r = absxi / scale;
                    (scale, sumsq + r * r)
                }
            },
        );
        Self { scale, sumsq }
    }

    pub(crate) fn norm(&self) -> T {
        self.scale * self.sumsq.sqrt()
    }
}

/// Blue's 3-bucket zero-division Euclidean 2-norm for binary64 (overflow and
/// underflow safe across the full IEEE-754 exponent range, ~10× faster than
/// per-element divisions).
fn f64_norm2_blue(v: &[f64]) -> f64 {
    // IEEE-754 binary64 Blue constants:
    // tsml = 2^ceil((emin-1)/2) = 2^-511, tbig = 2^floor((emax-digits+1)/2) = 2^486
    // ssml = 2^537 (safe subnormal scale without overflow), sbig = 2^-ceil((emax+digits-1)/2) = 2^-538
    const TSML: f64 = f64::from_bits(((1023 - 511) as u64) << 52); // 2^-511
    const TBIG: f64 = f64::from_bits(((1023 + 486) as u64) << 52); // 2^486
    const SSML: f64 = f64::from_bits(((1023 + 537) as u64) << 52); // 2^537
    const SBIG: f64 = f64::from_bits(((1023 - 538) as u64) << 52); // 2^-538
                                                                   // Fast branchless 8-lane unscaled sum-of-squares for normal-range vectors:
                                                                   // if `1e-135 <= max|x| <= TBIG`, any entry `< TSML = 2^-511` has square
                                                                   // >90 bits below `(max|x|)^2` and cannot change the 53-bit result.
    #[inline(always)]
    fn fast_sumsq<const FMA: bool>(v: &[f64]) -> Option<f64> {
        let mut s = [0.0f64; 8];
        let mut max_a = [0.0f64; 8];
        let chunks = v.chunks_exact(8);
        let tail = chunks.remainder();
        for c in chunks {
            for k in 0..8 {
                let x = c[k];
                s[k] = if FMA {
                    x.mul_add(x, s[k])
                } else {
                    s[k] + x * x
                };
                max_a[k] = max_a[k].max(x.abs());
            }
        }
        let mut sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        let mut hi = max_a.iter().fold(0.0f64, |a, &b| a.max(b));
        for &x in tail {
            sum = if FMA { x.mul_add(x, sum) } else { sum + x * x };
            hi = hi.max(x.abs());
        }
        if sum.is_finite() && (hi == 0.0 || (hi >= 1e-135 && hi <= TBIG)) {
            Some(sum.sqrt())
        } else {
            None
        }
    }
    #[cfg(target_arch = "x86_64")]
    if v.len() >= 16 && x86_avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn wide(v: &[f64]) -> Option<f64> {
            fast_sumsq::<true>(v)
        }
        if let Some(n) = unsafe { wide(v) } {
            return n;
        }
    } else if v.len() >= 16 {
        if let Some(n) = fast_sumsq::<false>(v) {
            return n;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    if v.len() >= 16 {
        if let Some(n) =
            fast_sumsq::<{ cfg!(any(target_arch = "aarch64", target_feature = "fma")) }>(v)
        {
            return n;
        }
    }
    let (mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64);
    let mut notbig = true;
    for &x in v {
        let ax = x.abs();
        if ax.is_nan() {
            return f64::NAN;
        }
        if ax > TBIG {
            let t = ax * SBIG;
            s1 += t * t;
            notbig = false;
        } else if ax < TSML {
            if notbig {
                let t = ax * SSML;
                s3 += t * t;
            }
        } else {
            s2 += ax * ax;
        }
    }
    if s1 > 0.0 {
        (s1 + (s2 * SBIG) * SBIG).sqrt() / SBIG
    } else if s2 > 0.0 {
        if s2 >= 1.0 {
            (s2 + (s3 * (1.0 / SSML)) * (1.0 / SSML)).sqrt()
        } else {
            let t = s2.sqrt();
            let u = s3.sqrt() / SSML;
            t.hypot(u)
        }
    } else {
        s3.sqrt() / SSML
    }
}

// Numerically stable 2-norm without changing serial evaluation order.
fn stable_norm<T, I, B>(x: I) -> T
where
    T: FloatT,
    I: Iterator<Item = B>,
    B: Borrow<T>,
{
    ScaledNorm::from_iter(x).norm()
}

#[cfg(test)]
#[path = "scaled_norm_tests.rs"]
mod scaled_norm_tests;
