// Adapted from SDPB 3.1.0, src/pmp/convert. See provenance/SDPB-LICENSE.
use crate::{decimal, numbers, require, Result};
use sdpx_arithmetic::Scalar;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Prefactor {
    pub constant: String,
    pub base: String,
    pub poles: Vec<String>,
}

pub(crate) struct Damped<T> {
    pub constant: T,
    pub base: T,
    pub poles: Vec<T>,
}
impl<T: Scalar + FromStr> Damped<T> {
    pub fn read(input: Option<&Prefactor>, degree: usize) -> Result<Self> {
        let value = match input {
            Some(p) => Self {
                constant: decimal(&p.constant)?,
                base: decimal(&p.base)?,
                poles: numbers(&p.poles)?,
            },
            None => Self {
                constant: T::one(),
                base: if degree == 0 {
                    T::one()
                } else {
                    (-T::one()).exp()
                },
                poles: vec![],
            },
        };
        require(
            value.constant > T::zero() && value.base > T::zero(),
            "prefactor constant and base must be positive",
        )?;
        require(
            value.poles.iter().all(|&p| p <= T::zero()),
            "prefactor poles must be nonpositive",
        )?;
        Ok(value)
    }
    pub fn scalings(&self, points: &[T]) -> Result<Vec<T>> {
        let floor = decimal::<T>("1e-16")?;
        let mut out = Vec::with_capacity(points.len());
        let is_unit_base = self.base == T::one();
        let ln_base = if !points.is_empty() && !is_unit_base {
            Some(self.base.ln())
        } else {
            None
        };
        for &x in points {
            let denominator = self
                .poles
                .iter()
                .fold(T::one(), |d, &p| d * (x - p).max(floor));
            let base_pow = if is_unit_base || x.is_zero() {
                T::one()
            } else {
                (x * ln_base.unwrap()).exp()
            };
            let value = self.constant * base_pow / denominator;
            require(
                value.is_finite() && value > T::zero(),
                "prefactor scaling overflow or underflow",
            )?;
            out.push(value);
        }
        Ok(out)
    }
    pub fn metadata(&self) -> Prefactor {
        Prefactor {
            constant: self.constant.to_string(),
            base: self.base.to_string(),
            poles: self.poles.iter().map(ToString::to_string).collect(),
        }
    }
}
fn number<T: Scalar>(n: usize) -> T {
    T::from_usize(n).unwrap()
}
fn acos<T: Scalar>(x: T) -> T {
    x.max(-T::one()).min(T::one()).acos()
}
// Bisect a tight verified bracket `[lo, hi]` around a Newton iterate down to
// neighboring representable values (at most ~24 steps for a `<= 65536ε` span).
// Uses value-only `f_val` so bisection skips derivative/slope work.
fn polish_bracket<T: Scalar>(
    mut lo: T,
    mut hi: T,
    mut x: T,
    val: T,
    f_val: &impl Fn(T) -> T,
) -> Result<T> {
    let two = number::<T>(2);
    let mut radius = number::<T>(8) * T::epsilon() * x.abs().max(T::one());
    let mut bracketed = false;
    for _ in 0..5 {
        if val < T::zero() {
            let b = hi.min(x + radius);
            let fb = f_val(b);
            if fb.is_finite() && fb >= T::zero() {
                lo = x;
                hi = b;
                bracketed = true;
                break;
            }
            if fb.is_finite() && fb < T::zero() {
                lo = b;
                x = b;
            }
        } else {
            let a = lo.max(x - radius);
            let fa = f_val(a);
            if fa.is_finite() && fa <= T::zero() {
                lo = a;
                hi = x;
                bracketed = true;
                break;
            }
            if fa.is_finite() && fa > T::zero() {
                hi = a;
                x = a;
            }
        }
        radius = radius * number::<T>(8);
    }
    if !bracketed {
        return Ok(x);
    }
    for _ in 0..64 {
        let mid = (lo + hi) / two;
        if mid == lo || mid == hi {
            return Ok(mid);
        }
        let v = f_val(mid);
        require(v.is_finite(), "non-finite sampling density")?;
        if v == T::zero() {
            return Ok(mid);
        }
        if v < T::zero() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((lo + hi) / two)
}

// Safeguarded Newton iteration followed by representable-neighbor bisection.
// No relative-tolerance exit: keep the original full-precision stopping rule.
fn root<T: Scalar>(lo: T, hi: T, f: impl Fn(T) -> (T, T)) -> Result<T> {
    root_with_seed(lo, hi, None, |z| f(z).0, &f)
}

fn root_with_seed<T: Scalar>(
    mut lo: T,
    mut hi: T,
    seed: Option<T>,
    f_val: impl Fn(T) -> T,
    f: impl Fn(T) -> (T, T),
) -> Result<T> {
    let two = number::<T>(2);
    // Fast path: start directly from an f64 seed without paying 2 extra
    // full-precision endpoint evaluations unless Newton steps outside `(lo, hi)`.
    if let Some(mut x) = seed.filter(|&s| s.is_finite() && s > lo && s < hi) {
        let mut prev_step = hi - lo;
        for _ in 0..24 {
            let (value, derivative) = f(x);
            if !value.is_finite() {
                break;
            }
            if value == T::zero() {
                return Ok(x);
            }
            if value < T::zero() {
                lo = x;
            } else {
                hi = x;
            }
            if !(derivative.is_finite() && derivative > T::zero()) {
                break;
            }
            let step = value / derivative;
            let next = x - step;
            let radius = number::<T>(8) * T::epsilon() * x.abs().max(T::one());
            if next == x || step.abs() <= radius {
                return polish_bracket(lo, hi, x, value, &f_val);
            }
            if next.is_finite()
                && next > lo
                && next < hi
                && step.abs() < prev_step * number::<T>(3) / number::<T>(4)
            {
                prev_step = step.abs();
                x = next;
                continue;
            }
            break;
        }
    }
    let (left, right) = (f_val(lo), f_val(hi));
    require(
        left.is_finite() && right.is_finite() && left <= T::zero() && right >= T::zero(),
        "sampling root is not bracketed",
    )?;
    let mut x = (lo + hi) / two;
    let mut previous_step = hi - lo;
    for _ in 0..(T::precision_bits() * 4 + 64) {
        if x == lo || x == hi {
            return Ok(x);
        }
        let (value, derivative) = f(x);
        require(value.is_finite(), "non-finite sampling density")?;
        if value == T::zero() {
            return Ok(x);
        }
        if value < T::zero() {
            lo = x;
        } else {
            hi = x;
        }
        if derivative.is_finite() && derivative > T::zero() {
            let step = value / derivative;
            let next = x - step;
            let radius = number::<T>(8) * T::epsilon() * x.abs().max(T::one());
            if next == x || step.abs() <= radius {
                return polish_bracket(lo, hi, x, value, &f_val);
            }
            if next.is_finite()
                && next > lo
                && next < hi
                && step.abs() < previous_step * number::<T>(3) / number::<T>(4)
            {
                previous_step = step.abs();
                x = next;
                continue;
            }
        }
        previous_step = (hi - lo) / two;
        x = (lo + hi) / two;
    }
    Err("sampling root did not converge at the requested precision".into())
}

// Compute 52-bit f64 initial seeds for `points()` in microseconds so high-precision
// Newton converges in ~5 iterations instead of 20-1000+.
fn points_seeds_f64(
    n: usize,
    small: usize,
    threshold: f64,
    b: f64,
    log: f64,
    pole_terms: &[(f64, f64, f64)],
) -> Option<Vec<f64>> {
    if !(b.is_finite() && b > threshold && log.is_finite() && log < 0.0) {
        return None;
    }
    let pi = std::f64::consts::PI;
    let density_scale = -log / pi;
    let half_b = 0.5 * b;
    let mut seeds = vec![0.0; n];
    let mut lower = threshold;
    for (i, slot) in seeds.iter_mut().enumerate().skip(small) {
        let target = i as f64 + 0.5;
        let eval = |z: f64| -> (f64, f64) {
            let angle = (1.0 - 2.0 * z / b).clamp(-1.0, 1.0).acos();
            let mut density = density_scale * (((b - z) * z).max(0.0).sqrt() + half_b * angle);
            let mut slope = -log;
            for &(pole, distance, ratio) in pole_terms {
                let arg = (1.0 - 2.0 * z * distance / (b * (z - pole))).clamp(-1.0, 1.0);
                density += (arg.acos() - ratio * angle) / pi;
                slope += ratio / (z - pole);
            }
            let deriv = ((b - z) / z).max(0.0).sqrt() / pi * slope;
            (density - target, deriv)
        };
        let (mut lo, mut hi) = (lower, b);
        let mut x = 0.5 * (lo + hi);
        for _ in 0..80 {
            let (v, dv) = eval(x);
            if !v.is_finite() {
                return None;
            }
            if v == 0.0 || (hi - lo) <= 1e-13 * (x.abs() + 1.0) {
                break;
            }
            if v < 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            if dv.is_finite() && dv > 0.0 {
                let next = x - v / dv;
                if next > lo && next < hi {
                    x = next;
                    continue;
                }
            }
            x = 0.5 * (lo + hi);
        }
        *slot = x;
        lower = x;
    }
    Some(seeds)
}
pub(crate) fn points<T: Scalar + FromStr>(n: usize, p: &Damped<T>) -> Result<Vec<T>> {
    require(n > 0, "sample count must be positive")?;
    if n == 1 {
        return Ok(vec![T::zero()]);
    }
    require(
        p.base < T::one(),
        "automatic sampling requires 0 < prefactor base < 1",
    )?;
    let threshold = decimal::<T>("1e-10")?;
    let two = number::<T>(2);
    let sample_count = number::<T>(n);
    let log = p.base.ln();
    // A small outward rounding margin keeps the analytic upper bound
    // bracketed even when multiplication by log(base) rounds downward.
    let upper = -(two * sample_count / log) * (T::one() + number::<T>(16) * T::epsilon());
    let b = root(threshold, upper, |b| {
        let mut value = -b * log / two - sample_count;
        let mut derivative = -log / two;
        for &pole in &p.poles {
            let distance = b - pole;
            let ratio = (-pole / distance).sqrt();
            value = value + T::one() - ratio;
            derivative += ratio / (two * distance);
        }
        (value, derivative)
    })?;
    let small = p
        .poles
        .iter()
        .filter(|&&v| v.abs() <= threshold)
        .count()
        .min(n);
    let mut out = vec![T::zero(); n];
    let mut lower = threshold;
    // These full-precision constants are identical for every density
    // evaluation. Hoist `1/pi` and `2/b` outside the pole loop.
    let pi = T::PI();
    let inv_pi = T::one() / pi;
    let density_scale = -log * inv_pi;
    let half_b = b / two;
    let half = T::one() / two;
    let two_over_b = two / b;
    let pole_terms: Vec<_> = p
        .poles
        .iter()
        .map(|&pole| {
            let distance = b - pole;
            let ratio = (-pole / distance).sqrt();
            (pole, distance, ratio, two_over_b * distance)
        })
        .collect();
    let seeds_f64 = (|| -> Option<Vec<f64>> {
        let poles_f: Vec<(f64, f64, f64)> = pole_terms
            .iter()
            .map(|&(p, d, r, _)| Some((p.to_f64()?, d.to_f64()?, r.to_f64()?)))
            .collect::<Option<Vec<_>>>()?;
        if !poles_f
            .iter()
            .all(|&(p, d, r)| p.is_finite() && d.is_finite() && d > 0.0 && r.is_finite())
        {
            return None;
        }
        points_seeds_f64(n, small, 1e-10, b.to_f64()?, log.to_f64()?, &poles_f)
    })();
    for (i, slot) in out.iter_mut().enumerate().skip(small) {
        let target = number::<T>(i) + half;
        let seed = seeds_f64.as_ref().and_then(|s| T::from_f64(s[i]));
        let density_only = |z: T| {
            let angle = acos(T::one() - z * two_over_b);
            let mut density = density_scale * (((b - z) * z).sqrt() + half_b * angle);
            let mut pole_sum = T::zero();
            for &(pole, _, ratio, two_dist_over_b) in &pole_terms {
                pole_sum += acos(T::one() - z * two_dist_over_b / (z - pole)) - ratio * angle;
            }
            density += pole_sum * inv_pi;
            density - target
        };
        let density_and_deriv = |z: T| {
            let angle = acos(T::one() - z * two_over_b);
            let mut density = density_scale * (((b - z) * z).sqrt() + half_b * angle);
            let mut pole_sum = T::zero();
            let mut slope = -log;
            for &(pole, _, ratio, two_dist_over_b) in &pole_terms {
                let inv_zp = T::one() / (z - pole);
                pole_sum += acos(T::one() - z * two_dist_over_b * inv_zp) - ratio * angle;
                slope += ratio * inv_zp;
            }
            density += pole_sum * inv_pi;
            let derivative = ((b - z) / z).sqrt() * inv_pi * slope;
            (density - target, derivative)
        };
        *slot = root_with_seed(lower, b, seed, density_only, density_and_deriv)?;
        lower = *slot;
    }
    let end = if small == n { b } else { out[small] };
    for (i, slot) in out.iter_mut().enumerate().take(small) {
        *slot = end * number::<T>(i) / number::<T>(small);
    }
    Ok(out)
}

pub(crate) fn evaluate<T: Scalar>(coeff: &[T], x: T) -> T {
    // Separate multiplication/addition matches upstream Horner evaluation.
    coeff
        .iter()
        .rev()
        .copied()
        .reduce(|y, c| y * x + c)
        .unwrap_or_else(T::zero)
}
pub(crate) fn basis<T: Scalar>(points: &[T], scales: &[T]) -> Result<[Vec<Vec<T>>; 2]> {
    let degree = points.len() - 1;
    if degree == 0 {
        return Ok([vec![vec![T::one()]], vec![]]);
    }
    let mut moments = vec![T::zero(); degree + 1];
    for (&x, &s) in points.iter().zip(scales) {
        let mut power = T::one();
        for moment in &mut moments {
            *moment += power * s;
            power *= x;
        }
    }
    let mut result = [Vec::new(), Vec::new()];
    for parity in 0..2 {
        let n = if parity == 0 {
            degree / 2 + 1
        } else {
            (degree + 1) / 2
        };
        // Upper Cholesky of the Hankel moment matrix, then U^{-1}.
        let mut u: Vec<_> = (0..n).map(|i| vec![T::zero(); n - i]).collect();
        for j in 0..n {
            for i in 0..=j {
                let mut value = moments[i + j + parity];
                for (r, row) in u.iter().take(i).enumerate() {
                    value -= row[i - r] * row[j - r];
                }
                if i == j {
                    require(value > T::zero() && value.is_finite(), "bilinear moment matrix is not positive definite; increase precision or provide a basis")?;
                    u[i][j - i] = value.sqrt();
                } else {
                    u[i][j - i] = value / u[i][0];
                }
            }
        }
        for j in 0..n {
            let mut poly = vec![T::zero(); j + 1];
            for i in (0..=j).rev() {
                let mut v = if i == j { T::one() } else { T::zero() };
                for k in i + 1..=j {
                    v -= u[i][k - i] * poly[k];
                }
                poly[i] = v / u[i][0];
            }
            result[parity].push(poly);
        }
    }
    Ok(result)
}
