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
#[derive(Debug)]
pub struct SampledColumns<T> {
    pub dim: usize,
    pub points: usize,
    pub width: usize,
    pub c: Vec<T>,
    pub b: Vec<Vec<(usize, T)>>,
    /// Even and odd Gram factors, each column-major.
    pub bases: [Vec<T>; 2],
}

/// A reusable sampling rule for a fixed degree and damped rational prefactor.
#[derive(Clone, Debug)]
pub struct SamplingGrid<T> {
    pub(crate) points: Vec<T>,
    max_len: usize,
    pub(crate) scales: Vec<T>,
    pub(crate) bases: [Vec<T>; 2],
    /// Precomputed scaled Vandermonde rows (`count × max_len`), where row `k`
    /// holds `[scales[k] * x_k^0, scales[k] * x_k^1, ...]`. Used on MPFR types
    /// to evaluate polynomials via `Scalar::dot_slices` (exact fixed-point
    /// accumulation rounded once) identically in both `sample()` and `convert()`.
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
            bases,
            max_len,
            vandermonde,
        })
    }
    /// Evaluate `scales[k] * p(points[k])` using exact dot-product against the
    /// precomputed scaled Vandermonde row on MPFR types (fallback to Horner).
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
}
