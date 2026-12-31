//! In-memory counterpart to the streaming SDPB writer. All coefficients,
//! nodes and weighted bases stay in the caller's scalar type.
use crate::{
    require,
    sampling::{self, evaluate, Damped},
    Result,
};
use sdpx_arithmetic::Scalar;
use std::str::FromStr;

/// Eliminates the normalization coordinate once, before sampling.
#[derive(Clone, Debug)]
pub struct Normalization<T> {
    pub constant: T,
    pub rhs: Vec<T>,
    pub pivot: usize,
    pub norm: Vec<T>,
}

impl<T: Scalar> Normalization<T> {
    pub fn new(objective: &[T], norm: Vec<T>, fixed: Option<usize>) -> Result<Self> {
        require(
            !objective.is_empty() && norm.len() == objective.len(),
            "normalization and objective lengths differ",
        )?;
        require(
            norm.iter().all(|x| x.is_finite()),
            "nonfinite normalization",
        )?;
        let pivot = fixed.unwrap_or_else(|| {
            (1..norm.len()).fold(0, |k, i| if norm[i].abs() > norm[k].abs() { i } else { k })
        });
        require(
            pivot < norm.len() && !norm[pivot].is_zero(),
            "normalization must be nonzero",
        )?;
        let constant = objective[pivot] / norm[pivot];
        let rhs: Vec<_> = objective
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != pivot)
            .map(|(i, &v)| v - norm[i] * constant)
            .collect();
        require(
            constant.is_finite() && rhs.iter().all(|x| x.is_finite()),
            "normalized objective overflow",
        )?;
        Ok(Self {
            constant,
            rhs,
            pivot,
            norm,
        })
    }

    /// Lift the equality dual (in conic sign convention) to the physical
    /// functional a, with norm·a=1. No tangent of the pivot choice is needed.
    pub fn functional(&self, z: &[T]) -> Result<Vec<T>> {
        require(z.len() >= self.rhs.len(), "equality dual is too short")?;
        let mut a = Vec::with_capacity(self.norm.len());
        let mut p = T::one();
        for (i, &n) in self.norm.iter().enumerate() {
            if i == self.pivot {
                a.push(T::zero());
                continue;
            }
            let zi = z[if i < self.pivot { i } else { i - 1 }];
            p += zi * n;
            a.push(-zi);
        }
        a[self.pivot] = p / self.norm[self.pivot];
        Ok(a)
    }
}

/// One numeric SDPB block. B rows are sparse, in ascending index order.
/// The sample varies fastest within the packed upper triangle.
#[derive(Clone, Debug)]
pub struct SampledColumns<T> {
    pub dim: usize,
    pub points: usize,
    pub width: usize,
    pub c: Vec<T>,
    pub b: Vec<Vec<(usize, T)>>,
    /// Even and odd Gram factors, each column-major.
    pub bases: [Vec<T>; 2],
}

/// A reusable sampling rule for a fixed degree and damped rational prefactor
/// (or closed-interval Markov-Lukacs positivity rule).
#[derive(Clone, Debug)]
pub struct SamplingGrid<T> {
    pub(crate) points: Vec<T>,
    max_len: usize,
    pub(crate) scales: Vec<T>,
    pub(crate) reduced_scales: Option<Vec<T>>,
    pub(crate) bases: [Vec<T>; 2],
    /// When `Some((a, b))`, `eval_scaled` evaluates Chebyshev polynomials in
    /// `u(x) = ((x - a) - (b - x)) / (b - a)` instead of monomials in `x`.
    chebyshev_interval: Option<(T, T)>,
    /// Precomputed scaled Vandermonde/Chebyshev rows (`count × max_len`), where
    /// row `k` holds `[scales[k] * phi_0(x_k), scales[k] * phi_1(x_k), ...]`.
    vandermonde: Vec<T>,
}
impl<T: Scalar + FromStr> SamplingGrid<T> {
    pub fn new(count: usize, constant: T, base: T, poles: Vec<T>) -> Result<Self> {
        Ok(Self::with_polynomials(count, constant, base, poles)?.0)
    }

    /// Retain the two polynomial bases for exporters that need coefficients
    /// instead of just their weighted values at the sample points.
    pub fn with_polynomials(
        count: usize,
        constant: T,
        base: T,
        poles: Vec<T>,
    ) -> Result<(Self, [Vec<Vec<T>>; 2])> {
        require(count > 0, "empty sampling rule")?;
        require(
            constant.is_finite()
                && base.is_finite()
                && constant > T::zero()
                && base > T::zero()
                && poles.iter().all(|&p| p.is_finite() && p <= T::zero()),
            "invalid damped rational prefactor",
        )?;
        let pref = Damped {
            constant,
            base,
            poles,
        };
        let points = sampling::points(count, &pref)?;
        let scales = pref.scalings(&points)?;
        let polys = sampling::basis(&points, &scales)?;
        Ok((Self::from_rule(points, scales, None, &polys, count)?, polys))
    }
    pub(crate) fn from_rule(
        points: Vec<T>,
        scales: Vec<T>,
        reduced: Option<Vec<T>>,
        polys: &[Vec<Vec<T>>; 2],
        max_len: usize,
    ) -> Result<Self> {
        let count = points.len();
        let mut bases = [Vec::new(), Vec::new()];
        for (parity, dst) in bases.iter_mut().enumerate() {
            dst.reserve(count * polys[parity].len());
            for (&x, &s) in points.iter().zip(reduced.as_ref().unwrap_or(&scales)) {
                let scale = if parity == 0 { s } else { s * x }.sqrt();
                for poly in &polys[parity] {
                    let v = scale * evaluate(poly, x);
                    require(v.is_finite(), "sampled basis overflow")?;
                    dst.push(v);
                }
            }
        }
        let vandermonde = if T::IS_MPFR
            && max_len >= 3
            && count.saturating_mul(max_len) <= 131_072
        {
            let mut table = Vec::with_capacity(count * max_len);
            let mut ok = true;
            for (&x, &s) in points.iter().zip(&scales) {
                let mut cur = s;
                table.push(cur);
                for _ in 1..max_len {
                    cur = cur * x;
                    if !cur.is_finite() || (!x.is_zero() && cur.is_zero()) {
                        ok = false;
                        break;
                    }
                    table.push(cur);
                }
                if !ok {
                    break;
                }
            }
            if ok { table } else { Vec::new() }
        } else {
            Vec::new()
        };
        Ok(Self {
            points,
            scales,
            reduced_scales: reduced,
            bases,
            max_len,
            chebyshev_interval: None,
            vandermonde,
        })
    }

    /// Build a `SamplingGrid` from pre-sampled orthonormal bilinear bases
    /// (e.g. from 2-pass MGS on a closed interval or `poleQuadrature` grid).
    pub(crate) fn from_sampled_bases(
        points: Vec<T>,
        scales: Vec<T>,
        reduced_scales: Option<Vec<T>>,
        bases: [Vec<T>; 2],
        max_len: usize,
        chebyshev_interval: Option<(T, T)>,
    ) -> Result<Self> {
        let count = points.len();
        let vandermonde = if T::IS_MPFR
            && max_len >= 3
            && count.saturating_mul(max_len) <= 131_072
        {
            let mut table = Vec::with_capacity(count * max_len);
            let mut ok = true;
            if let Some((a, b)) = chebyshev_interval {
                let two = sampling::number::<T>(2);
                for (&x, &s) in points.iter().zip(&scales) {
                    let u = sampling::interval_map_u(x, a, b);
                    let mut t_prev = T::one();
                    let mut t_cur = u;
                    table.push(s);
                    if max_len > 1 {
                        table.push(s * t_cur);
                    }
                    for _ in 2..max_len {
                        let t_next = two * u * t_cur - t_prev;
                        let val = s * t_next;
                        if !val.is_finite() {
                            ok = false;
                            break;
                        }
                        table.push(val);
                        t_prev = t_cur;
                        t_cur = t_next;
                    }
                    if !ok {
                        break;
                    }
                }
            } else {
                for (&x, &s) in points.iter().zip(&scales) {
                    let mut cur = s;
                    table.push(cur);
                    for _ in 1..max_len {
                        cur = cur * x;
                        if !cur.is_finite() || (!x.is_zero() && cur.is_zero()) {
                            ok = false;
                            break;
                        }
                        table.push(cur);
                    }
                    if !ok {
                        break;
                    }
                }
            }
            if ok { table } else { Vec::new() }
        } else {
            Vec::new()
        };
        Ok(Self {
            points,
            max_len,
            scales,
            reduced_scales,
            bases,
            chebyshev_interval,
            vandermonde,
        })
    }

    pub fn points_slice(&self) -> &[T] {
        &self.points
    }

    pub fn scales_slice(&self) -> &[T] {
        &self.scales
    }

    pub fn reduced_scales_slice(&self) -> &[T] {
        self.reduced_scales.as_deref().unwrap_or(&self.scales)
    }

    /// Evaluate `scales[k] * p(points[k])` using exact dot-product against the
    /// precomputed scaled Vandermonde/Chebyshev row on MPFR types (fallback to
    /// Horner or Clenshaw recurrence).
    #[inline]
    pub(crate) fn eval_scaled(&self, k: usize, coeff: &[T]) -> T {
        if coeff.is_empty() {
            return T::zero();
        }
        if coeff.len() == 1 {
            return self.scales[k] * coeff[0];
        }
        if !self.vandermonde.is_empty() && coeff.len() <= self.max_len {
            let row = &self.vandermonde[k * self.max_len..k * self.max_len + coeff.len()];
            return T::dot_slices(row, coeff);
        }
        if let Some((a, b)) = self.chebyshev_interval {
            let u = sampling::interval_map_u(self.points[k], a, b);
            return self.scales[k] * sampling::evaluate_chebyshev(coeff, u);
        }
        self.scales[k] * evaluate(coeff, self.points[k])
    }
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = (T, T)> + '_ {
        self.points.iter().copied().zip(self.scales.iter().copied())
    }

    /// Sample [row][column][component][ascending power]. The callback
    /// supplies just the upper triangle and need not clone any polynomials.
    pub fn sample<'a>(
        &self,
        dim: usize,
        objective: &Normalization<T>,
        coeff: impl Fn(usize, usize, usize) -> &'a [T],
    ) -> Result<SampledColumns<T>>
    where
        T: 'a,
    {
        require(dim > 0, "empty polynomial matrix")?;
        let count = self.points.len();
        let n = dim * (dim + 1) / 2 * count;
        let pivot = objective.pivot;
        let inverse = T::one() / objective.norm[pivot];
        let mut c = Vec::with_capacity(n);
        let mut b: Vec<Vec<(usize, T)>> = (0..n).map(|_| Vec::new()).collect();
        let mut adjusted = Vec::with_capacity(count);
        for col in 0..dim {
            for row in 0..=col {
                let cp: Vec<T> = coeff(row, col, pivot)
                    .iter()
                    .map(|&x| x * inverse)
                    .collect();
                require(cp.len() <= self.max_len, "sampling grid too short")?;
                let start = c.len();
                for k in 0..count {
                    let v = self.eval_scaled(k, &cp);
                    require(v.is_finite(), "constraint constant overflow")?;
                    c.push(v);
                }
                for (i, &norm) in objective.norm.iter().enumerate() {
                    if i == pivot {
                        continue;
                    }
                    let raw = coeff(row, col, i);
                    require(raw.len() <= self.max_len, "sampling grid too short")?;
                    adjusted.clear();
                    adjusted.extend_from_slice(raw);
                    if !norm.is_zero() {
                        adjusted.resize(adjusted.len().max(cp.len()), T::zero());
                        for (v, &w) in adjusted.iter_mut().zip(&cp) {
                            *v -= norm * w;
                        }
                    }
                    if adjusted.iter().all(|x| x.is_zero()) {
                        continue;
                    }
                    let j = if i < pivot { i } else { i - 1 };
                    for k in 0..count {
                        let v = -self.eval_scaled(k, &adjusted);
                        require(v.is_finite(), "constraint coefficient overflow")?;
                        if !v.is_zero() {
                            b[start + k].push((j, v));
                        }
                    }
                }
            }
        }
        Ok(SampledColumns {
            dim,
            points: count,
            width: objective.rhs.len(),
            c,
            b,
            bases: self.bases.clone(),
        })
    }

    /// Sample directly from pre-evaluated `sampledValues[row][col][component][k]`
    /// (empty slice = identically zero component) without polynomial evaluation.
    pub fn sample_values<'a>(
        &self,
        dim: usize,
        objective: &Normalization<T>,
        values: impl Fn(usize, usize, usize) -> &'a [T],
    ) -> Result<SampledColumns<T>>
    where
        T: 'a,
    {
        require(dim > 0, "empty polynomial matrix")?;
        let count = self.points.len();
        let n = dim * (dim + 1) / 2 * count;
        let pivot = objective.pivot;
        let inverse = T::one() / objective.norm[pivot];
        let mut c = Vec::with_capacity(n);
        let mut b: Vec<Vec<(usize, T)>> = (0..n).map(|_| Vec::new()).collect();
        let mut cp = vec![T::zero(); count];
        for col in 0..dim {
            for row in 0..=col {
                let raw_p = values(row, col, pivot);
                let cp_empty = raw_p.is_empty();
                if cp_empty {
                    cp.fill(T::zero());
                } else {
                    require(raw_p.len() == count, "sampledValues length mismatch")?;
                    for k in 0..count {
                        cp[k] = raw_p[k] * inverse;
                    }
                }
                let start = c.len();
                for k in 0..count {
                    let v = if cp_empty {
                        T::zero()
                    } else {
                        self.scales[k] * cp[k]
                    };
                    require(v.is_finite(), "constraint constant overflow")?;
                    c.push(v);
                }
                for (i, &norm) in objective.norm.iter().enumerate() {
                    if i == pivot {
                        continue;
                    }
                    let raw = values(row, col, i);
                    if raw.is_empty() && (cp_empty || norm.is_zero()) {
                        continue;
                    }
                    if !raw.is_empty() {
                        require(raw.len() == count, "sampledValues length mismatch")?;
                    }
                    let j = if i < pivot { i } else { i - 1 };
                    for k in 0..count {
                        let vik = if raw.is_empty() { T::zero() } else { raw[k] };
                        let val = vik - norm * cp[k];
                        let scaled = -(self.scales[k] * val);
                        require(scaled.is_finite(), "constraint coefficient overflow")?;
                        if !scaled.is_zero() {
                            b[start + k].push((j, scaled));
                        }
                    }
                }
            }
        }
        Ok(SampledColumns {
            dim,
            points: count,
            width: objective.rhs.len(),
            c,
            b,
            bases: self.bases.clone(),
        })
    }
}
