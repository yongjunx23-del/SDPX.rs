// Adapted from SDPB 3.1.0 & experimental-cpu (Dec 2026), src/pmp/convert.
// See provenance/SDPB-LICENSE.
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

    /// Read a prefactor on a closed interval `[a, b]`: requires `constant > 0`,
    /// `base > 0`, no poles inside `[a, b]`, and an even number of poles `> b`
    /// so the prefactor keeps a constant positive sign on `[a, b]`.
    pub fn read_interval(input: &Prefactor, a: T, b: T) -> Result<Self> {
        let value = Self {
            constant: decimal(&input.constant)?,
            base: decimal(&input.base)?,
            poles: numbers(&input.poles)?,
        };
        require(
            value.constant > T::zero() && value.base > T::zero(),
            "interval prefactor constant and base must be positive",
        )?;
        let mut above = 0usize;
        for &p in &value.poles {
            require(
                p < a || p > b,
                "interval prefactor poles must lie strictly outside [a, b]",
            )?;
            if p > b {
                above += 1;
            }
        }
        require(
            above % 2 == 0,
            "interval prefactor must have an even number of poles above b",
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

    /// Evaluate the prefactor strictly on a closed interval `[a, b]` where all
    /// poles lie outside `[a, b]` and an even number lie above `b`.
    pub fn scalings_interval(&self, points: &[T]) -> Result<Vec<T>> {
        let mut out = Vec::with_capacity(points.len());
        let is_unit_base = self.base == T::one();
        let ln_base = if !points.is_empty() && !is_unit_base {
            Some(self.base.ln())
        } else {
            None
        };
        for &x in points {
            let denominator = self.poles.iter().fold(T::one(), |d, &p| d * (x - p));
            let base_pow = if is_unit_base || x.is_zero() {
                T::one()
            } else {
                (x * ln_base.unwrap()).exp()
            };
            let value = self.constant * base_pow / denominator;
            require(
                value.is_finite() && value > T::zero(),
                "interval prefactor scaling must be finite and positive",
            )?;
            out.push(value);
        }
        Ok(out)
    }
}

pub(crate) fn number<T: Scalar>(n: usize) -> T {
    T::from_usize(n).unwrap()
}

/// Cancellation-free `acos(1 - 2 * x / (x + y)) = 2 * atan2(sqrt(x), sqrt(y))`
/// for `x >= 0, y >= 0`. Eliminates the half-mantissa precision loss of `acos`
/// near `t -> 0` or `t -> 1` (zero poles, small poles, and bracket endpoints).
#[inline]
fn acos_1_minus_2t<T: Scalar>(x: T, y: T) -> T {
    let two = number::<T>(2);
    let sx = x.max(T::zero()).sqrt();
    let sy = y.max(T::zero()).sqrt();
    two * sx.atan2(sy)
}

#[inline]
fn acos_1_minus_2t_f64(x: f64, y: f64) -> f64 {
    2.0 * x.max(0.0).sqrt().atan2(y.max(0.0).sqrt())
}

/// Bisect a verified bracket `[lo, hi]` around a Newton iterate down to
/// neighboring representable values using pure relative radius `8 * eps * |x|`.
fn polish_bracket<T: Scalar>(
    mut lo: T,
    mut hi: T,
    mut x: T,
    val: T,
    f_val: &impl Fn(T) -> T,
) -> Result<T> {
    let two = number::<T>(2);
    let base_scale = if x.is_zero() {
        (hi - lo).abs().max(T::min_positive_value())
    } else {
        x.abs()
    };
    let mut radius = number::<T>(8) * T::epsilon() * base_scale;
    let mut bracketed = false;
    for _ in 0..8 {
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
    let max_bisect = T::precision_bits().saturating_add(64);
    for _ in 0..max_bisect {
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

/// Safeguarded Newton iteration followed by representable-neighbor bisection
/// with pure relative stopping tolerance (`8 * eps * |x|`).
fn root_with_seed<T: Scalar>(
    mut lo: T,
    mut hi: T,
    seed: Option<T>,
    fallback_guess: T,
    f_val: impl Fn(T) -> T,
    f: impl Fn(T) -> (T, T),
) -> Result<T> {
    let two = number::<T>(2);
    if let Some(mut x) = seed.filter(|&s| s.is_finite() && s > lo && s < hi) {
        let mut prev_step = hi - lo;
        for _ in 0..32 {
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
            let radius = number::<T>(8) * T::epsilon() * x.abs();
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
    if left == T::zero() {
        return Ok(lo);
    }
    if right == T::zero() {
        return Ok(hi);
    }
    let mut x = if fallback_guess.is_finite() && fallback_guess > lo && fallback_guess < hi {
        fallback_guess
    } else {
        (lo + hi) / two
    };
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
            let radius = number::<T>(8) * T::epsilon() * x.abs();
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

// Compute 52-bit f64 initial seeds for `points()` using cancellation-free
// `acos_1_minus_2t_f64` and `lower = 0.0`.
fn points_seeds_f64(
    n: usize,
    small: usize,
    b: f64,
    log: f64,
    pole_terms: &[(f64, f64, f64)],
) -> Option<Vec<f64>> {
    if !(b.is_finite() && b > 0.0 && log.is_finite() && log < 0.0) {
        return None;
    }
    let pi = std::f64::consts::PI;
    let density_scale = -log / pi;
    let half_b = 0.5 * b;
    let mut seeds = vec![0.0; n];
    let mut lower = 0.0_f64;
    for (i, slot) in seeds.iter_mut().enumerate().skip(small) {
        let target = i as f64 + 0.5;
        let eval = |z: f64| -> (f64, f64) {
            let bz = (b - z).max(0.0);
            let angle = acos_1_minus_2t_f64(z, bz);
            let mut density = density_scale * ((bz * z).max(0.0).sqrt() + half_b * angle);
            let mut slope = -log;
            for &(pole, distance, ratio) in pole_terms {
                let term = if pole == 0.0 {
                    pi
                } else {
                    acos_1_minus_2t_f64(z * distance, (-pole) * bz)
                };
                density += (term - ratio * angle) / pi;
                slope += ratio / (z - pole);
            }
            let deriv = if z > 0.0 {
                (bz / z).max(0.0).sqrt() / pi * slope
            } else {
                f64::INFINITY
            };
            (density - target, deriv)
        };
        let (mut lo, mut hi) = (lower, b);
        let mut x = lo + (hi - lo) / ((n - i + 1) as f64);
        for _ in 0..96 {
            let (v, dv) = eval(x);
            if !v.is_finite() {
                return None;
            }
            if v == 0.0 || (hi - lo) <= 1e-13 * x.abs() {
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
    let root_max = -(two * sample_count / log);
    require(
        root_max.is_finite() && root_max >= threshold,
        "prefactor base too small for sampling",
    )?;
    // Exact analytic root when there are no poles; avoids boundary loss at `upper`.
    let b = if p.poles.is_empty() {
        root_max
    } else {
        let upper = two * root_max;
        let eval_b = |bv: T| {
            let mut value = -bv * log / two - sample_count;
            let mut derivative = -log / two;
            for &pole in &p.poles {
                let distance = bv - pole;
                let ratio = (-pole / distance).sqrt();
                value = value + T::one() - ratio;
                derivative += ratio / (two * distance);
            }
            (value, derivative)
        };
        root_with_seed(
            threshold,
            upper,
            Some(root_max),
            root_max,
            |bv| eval_b(bv).0,
            eval_b,
        )?
    };
    let small = p
        .poles
        .iter()
        .filter(|&&v| v.abs() <= threshold)
        .count()
        .min(n);
    let mut out = vec![T::zero(); n];
    // Start bracket at 0 (not `threshold`) so poles slightly above 1e-10 whose
    // first Bohr-Sommerfeld node lies below 1e-10 are found accurately.
    let mut lower = T::zero();
    let pi = T::PI();
    let density_scale = -log / pi;
    let half_b = b / two;
    let half = T::one() / two;
    let pole_terms: Vec<_> = p
        .poles
        .iter()
        .map(|&pole| (pole, b - pole, (-pole / (b - pole)).sqrt()))
        .collect();
    let seeds_f64 = (|| -> Option<Vec<f64>> {
        let poles_f: Vec<(f64, f64, f64)> = pole_terms
            .iter()
            .map(|&(pole, d, r)| Some((pole.to_f64()?, d.to_f64()?, r.to_f64()?)))
            .collect::<Option<Vec<_>>>()?;
        if !poles_f
            .iter()
            .all(|&(pole, d, r)| pole.is_finite() && d.is_finite() && d > 0.0 && r.is_finite())
        {
            return None;
        }
        points_seeds_f64(n, small, b.to_f64()?, log.to_f64()?, &poles_f)
    })();
    for (i, slot) in out.iter_mut().enumerate().skip(small) {
        let index = number::<T>(i);
        let seed = seeds_f64.as_ref().and_then(|s| T::from_f64(s[i]));
        let fallback_guess = lower + (b - lower) / number::<T>(n - i + 1);
        let density_only = |z: T| {
            let bz = b - z;
            let angle = acos_1_minus_2t(z, bz);
            let mut density = density_scale * ((bz * z).max(T::zero()).sqrt() + half_b * angle);
            let mut pole_sum = T::zero();
            for &(pole, distance, ratio) in &pole_terms {
                let term = if pole.is_zero() {
                    pi
                } else {
                    acos_1_minus_2t(z * distance, (-pole) * bz)
                };
                pole_sum += term - ratio * angle;
            }
            density += pole_sum / pi;
            density - index - half
        };
        let density_and_deriv = |z: T| {
            let bz = b - z;
            let angle = acos_1_minus_2t(z, bz);
            let mut density = density_scale * ((bz * z).max(T::zero()).sqrt() + half_b * angle);
            let mut pole_sum = T::zero();
            let mut slope = -log;
            for &(pole, distance, ratio) in &pole_terms {
                let zp = z - pole;
                let term = if pole.is_zero() {
                    pi
                } else {
                    acos_1_minus_2t(z * distance, (-pole) * bz)
                };
                pole_sum += term - ratio * angle;
                slope += ratio / zp;
            }
            density += pole_sum / pi;
            let derivative = (bz / z).max(T::zero()).sqrt() / pi * slope;
            (density - index - half, derivative)
        };
        *slot = root_with_seed(
            lower,
            b,
            seed,
            fallback_guess,
            density_only,
            density_and_deriv,
        )?;
        lower = *slot;
    }
    let end = if small == n { b } else { out[small] };
    require(end > T::zero(), "nonpositive first nonzero sample point")?;
    for (i, slot) in out.iter_mut().enumerate().take(small) {
        *slot = end * number::<T>(i) / number::<T>(small);
    }
    require(
        out.windows(2).all(|w| w[0] < w[1]),
        "computed sample points are not strictly increasing",
    )?;
    Ok(out)
}

/// Evaluate monomial polynomial `sum_i coeff[i] * x^i` by Horner's rule.
pub(crate) fn evaluate<T: Scalar>(coeff: &[T], x: T) -> T {
    coeff
        .iter()
        .rev()
        .copied()
        .reduce(|y, c| y * x + c)
        .unwrap_or_else(T::zero)
}

/// Upper bound `sum_i |coeff[i]| * |x|^i` for cancellation checks.
pub(crate) fn evaluate_monomial_abs_bound<T: Scalar>(coeff: &[T], x: T) -> T {
    let ax = x.abs();
    coeff
        .iter()
        .rev()
        .copied()
        .map(Scalar::abs)
        .reduce(|y, c| y * ax + c)
        .unwrap_or_else(T::zero)
}

/// Symmetric coordinate map from closed interval `[a, b]` to `[-1, 1]`.
#[inline]
pub(crate) fn interval_map_u<T: Scalar>(x: T, a: T, b: T) -> T {
    ((x - a) - (b - x)) / (b - a)
}

/// Default Chebyshev roots of `T_K` mapped onto `[a, b]` in strictly increasing order.
pub(crate) fn chebyshev_interval_points<T: Scalar>(k: usize, a: T, b: T) -> Result<Vec<T>> {
    require(k > 0, "sample count must be positive")?;
    require(a < b, "closed interval requires a < b")?;
    let two = number::<T>(2);
    let denom = number::<T>(2 * k);
    let span = b - a;
    let pi = T::PI();
    let mut out = Vec::with_capacity(k);
    for j in 0..k {
        let theta = number::<T>(2 * j + 1) * pi / denom;
        let t = (T::one() - theta.cos()) / two;
        out.push(a + span * t);
    }
    Ok(out)
}

/// Evaluate Chebyshev series `sum_i coeff[i] * T_i(u)` (full constant weight
/// `T_0 = 1`) via Clenshaw's recurrence.
pub(crate) fn evaluate_chebyshev<T: Scalar>(coeff: &[T], u: T) -> T {
    if coeff.is_empty() {
        return T::zero();
    }
    if coeff.len() == 1 {
        return coeff[0];
    }
    let two_u = number::<T>(2) * u;
    let mut next = T::zero();
    let mut after_next = T::zero();
    for &c in coeff[1..].iter().rev() {
        let cur = c + two_u * next - after_next;
        after_next = next;
        next = cur;
    }
    coeff[0] + u * next - after_next
}

/// Triangle-inequality magnitude bound on Clenshaw evaluation of a Chebyshev series.
pub(crate) fn evaluate_chebyshev_abs_bound<T: Scalar>(coeff: &[T], u: T) -> T {
    if coeff.is_empty() {
        return T::zero();
    }
    if coeff.len() == 1 {
        return coeff[0].abs();
    }
    let au = u.abs();
    let two_au = number::<T>(2) * au;
    let mut next = T::zero();
    let mut after_next = T::zero();
    for &c in coeff[1..].iter().rev() {
        let cur = c.abs() + two_au * next + after_next;
        after_next = next;
        next = cur;
    }
    coeff[0].abs() + au * next + after_next
}

/// Markov-Lukacs SOS weights `(w^{(0)}(x), w^{(1)}(x))` on closed interval `[a, b]`:
/// even degree `D`: `(1, (x-a)(b-x))`; odd degree `D`: `(x-a, b-x)`.
pub(crate) fn interval_sos_weights<T: Scalar>(
    points: &[T],
    scales: &[T],
    a: T,
    b: T,
) -> [Vec<T>; 2] {
    let degree = points.len().saturating_sub(1);
    let mut mu0 = Vec::with_capacity(points.len());
    let mut mu1 = Vec::with_capacity(points.len());
    for (&x, &s) in points.iter().zip(scales) {
        let xa = (x - a).max(T::zero());
        let bx = (b - x).max(T::zero());
        if degree % 2 == 0 {
            mu0.push(s);
            mu1.push(s * xa * bx);
        } else {
            mu0.push(s * xa);
            mu1.push(s * bx);
        }
    }
    [mu0, mu1]
}

/// Build orthonormal sampled bilinear bases `[V_0, V_1]` directly on grid
/// coordinates `coords` with nonnegative discrete measures `measures[parity]`
/// using 2-pass Modified Gram-Schmidt (MGS).
///
/// Output layout matches `SamplingGrid.bases`: column-major `sizes[parity] × count`
/// (i.e. for each point `k`, `sizes[parity]` consecutive basis values `sqrt(mu_k) * q_m(coord_k)`).
/// Avoids monomial Hankel moment overflow on wide `poleQuadrature` grids and closed intervals.
pub(crate) fn sample_orthonormal_basis_mgs<T: Scalar>(
    coords: &[T],
    measures: &[Vec<T>; 2],
    sizes: [usize; 2],
) -> Result<[Vec<T>; 2]> {
    let count = coords.len();
    let mut out = [Vec::new(), Vec::new()];
    for parity in 0..2 {
        let n = sizes[parity];
        if n == 0 {
            continue;
        }
        let mu = &measures[parity];
        require(mu.len() == count, "measure length mismatch")?;
        let mut rows: Vec<Vec<T>> = Vec::with_capacity(n);
        let mut v0: Vec<T> = mu
            .iter()
            .map(|&m| {
                require(m.is_finite() && m >= T::zero(), "negative MGS measure")?;
                Ok(m.sqrt())
            })
            .collect::<Result<Vec<_>>>()?;
        let norm0 = T::dot_slices(&v0, &v0).sqrt();
        require(
            norm0.is_finite() && norm0 > T::zero(),
            "zero measure norm in orthonormal bilinear basis",
        )?;
        for entry in &mut v0 {
            *entry = *entry / norm0;
        }
        rows.push(v0);
        for m in 0..(n - 1) {
            let mut next: Vec<T> = rows[m]
                .iter()
                .zip(coords)
                .map(|(&v, &c)| v * c)
                .collect();
            // Two-pass Modified Gram-Schmidt for full working-precision orthogonality.
            for _pass in 0..2 {
                for row in &rows {
                    let proj = T::dot_slices(row, &next);
                    for (dst, &src) in next.iter_mut().zip(row) {
                        *dst -= proj * src;
                    }
                }
            }
            let norm = T::dot_slices(&next, &next).sqrt();
            require(
                norm.is_finite() && norm > T::zero(),
                "rank-deficient orthonormal bilinear basis; increase precision",
            )?;
            for entry in &mut next {
                *entry = *entry / norm;
            }
            rows.push(next);
        }
        let mut col_major = Vec::with_capacity(n * count);
        for k in 0..count {
            for row in &rows {
                require(row[k].is_finite(), "sampled MGS basis overflow")?;
                col_major.push(row[k]);
            }
        }
        out[parity] = col_major;
    }
    Ok(out)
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
