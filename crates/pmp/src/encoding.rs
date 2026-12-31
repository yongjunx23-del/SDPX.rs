//! Two-set encoding (`poleQuadrature`) adapted from SDPB `experimental-cpu` (Dec 2026).
//!
//! Keeps polynomials defined at their original sample points while rewriting
//! each half-line SDP block onto quadrature nodes determined by the poles of
//! its reduced prefactor, with exact barycentric Lagrange interpolation and
//! 2-pass Modified Gram-Schmidt orthonormal bilinear bases.
use crate::{
    require,
    sampling::{number, sample_orthonormal_basis_mgs},
    Result, SampledColumns,
};
use sdpx_arithmetic::Scalar;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Encoding-point rule used to represent half-line PMP blocks as SDP constraints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum EncodingRule {
    /// Use the block's original sample points (default, v1.0 behavior).
    #[default]
    SamplePoints,
    /// Re-encode half-line blocks onto quadrature nodes built from the reduced
    /// prefactor's pole measure (SDPB `experimental-cpu` `--encodingPoints poleQuadrature`).
    PoleQuadrature,
}

impl EncodingRule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SamplePoints => "samplePoints",
            Self::PoleQuadrature => "poleQuadrature",
        }
    }
}

impl FromStr for EncodingRule {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "samplePoints" | "sample-points" | "standard" => Ok(Self::SamplePoints),
            "poleQuadrature" | "pole-quadrature" => Ok(Self::PoleQuadrature),
            _ => Err(format!(
                "unknown encoding points rule '{s}' (expected samplePoints or poleQuadrature)"
            )),
        }
    }
}

/// Choose the pole-quadrature scale `a`: median pole magnitude `-p_i` (or `10`
/// if there are no poles). Rejects zero median pole.
pub fn encoding_points_scale<T: Scalar>(poles: &[T]) -> Result<T> {
    if poles.is_empty() {
        return Ok(number::<T>(10));
    }
    let mut mags: Vec<T> = Vec::with_capacity(poles.len());
    for &p in poles {
        require(
            p.is_finite() && p <= T::zero(),
            "poleQuadrature requires nonpositive poles",
        )?;
        mags.push(-p);
    }
    mags.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let a = mags[mags.len() / 2];
    require(
        a.is_finite() && a > T::zero(),
        "poleQuadrature median pole magnitude must be positive",
    )?;
    Ok(a)
}

/// Compute `K` quadrature nodes `y_k > 0` and weights `w_k > 0` satisfying
/// `sum_k w_k p(y_k) = integral_0^infty p(x) / (sqrt(x) * g(x)) dx` for all
/// `deg(p) <= K - 1`, where `g(x) = (x + a)^e * prod_{q_i > 0} (x + q_i)`.
pub fn pole_quadrature_encoding_points<T: Scalar>(
    k_count: usize,
    poles: &[T],
) -> Result<(Vec<T>, Vec<T>)> {
    require(k_count >= 2, "poleQuadrature requires at least 2 sample points")?;
    let a = encoding_points_scale(poles)?;
    let mut q: Vec<T> = poles
        .iter()
        .copied()
        .filter(|&p| p < T::zero())
        .map(|p| -p)
        .collect();
    q.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    require(
        k_count >= q.len(),
        "poleQuadrature requires sample count >= number of negative poles",
    )?;
    let e = k_count - q.len();
    let e_t = number::<T>(e);
    let e_f = e as f64;
    let sqrt_a = a.sqrt();
    let sqrt_q: Vec<T> = q.iter().map(|&qi| qi.sqrt()).collect();
    let ln_a_f = a.ln().to_f64().unwrap_or(0.0);
    let ln_q_f: Vec<f64> = q
        .iter()
        .map(|&qi| qi.ln().to_f64().unwrap_or(0.0))
        .collect();

    let pi = T::PI();
    let two = number::<T>(2);
    let half = T::one() / two;
    let two_over_pi = two / pi;
    let k_t = number::<T>(k_count);
    let prec_bits = T::precision_bits();
    let tol_shift = -((prec_bits.saturating_sub(8)) as i64);
    let rel_tol = T::one().scale_pow2(tol_shift);
    let res_tol = k_t.scale_pow2(tol_shift);

    let mut nodes = Vec::with_capacity(k_count);
    let mut weights = Vec::with_capacity(k_count);

    for k in 0..k_count {
        let target_f = k as f64 + 0.5;
        let target = number::<T>(k) + half;

        // Dynamic log-bisection bracket widening so extreme poles (e.g., 1e-2000) are always bracketed.
        let two_over_pi_f = 2.0 / std::f64::consts::PI;
        let eval_ng_f = |u: f64| -> f64 {
            let mut val = if e > 0 {
                e_f * (0.5 * (u - ln_a_f)).exp().atan()
            } else {
                0.0
            };
            for &lq in &ln_q_f {
                val += (0.5 * (u - lq)).exp().atan();
            }
            two_over_pi_f * val
        };
        let mut u_lo = -1400.0_f64;
        let mut u_hi = 1400.0_f64;
        for &lq in &ln_q_f {
            u_lo = u_lo.min(lq - 64.0);
            u_hi = u_hi.max(lq + 64.0);
        }
        if e > 0 {
            u_lo = u_lo.min(ln_a_f - 64.0);
            u_hi = u_hi.max(ln_a_f + 64.0);
        }
        while eval_ng_f(u_lo) >= target_f && u_lo > -1e7 {
            u_lo *= 2.0;
        }
        while eval_ng_f(u_hi) <= target_f && u_hi < 1e7 {
            u_hi *= 2.0;
        }
        for _ in 0..200 {
            let u = 0.5 * (u_lo + u_hi);
            if eval_ng_f(u) < target_f {
                u_lo = u;
            } else {
                u_hi = u;
            }
        }
        let u_mid = 0.5 * (u_lo + u_hi);
        let mut x = T::from_f64(u_mid)
            .ok_or("failed to convert poleQuadrature seed")?
            .exp();
        require(x.is_finite() && x > T::zero(), "nonpositive poleQuadrature seed")?;

        // High-precision Newton refinement with mandatory convergence verification.
        let mut converged = false;
        for _ in 0..128 {
            let sqrt_x = x.sqrt();
            let mut sum_atan = if e > 0 {
                e_t * (sqrt_x / sqrt_a).atan()
            } else {
                T::zero()
            };
            let mut sum_term = if e > 0 {
                e_t * sqrt_a / (x + a)
            } else {
                T::zero()
            };
            for (&qi, &sq) in q.iter().zip(&sqrt_q) {
                sum_atan += (sqrt_x / sq).atan();
                sum_term += sq / (x + qi);
            }
            let ng = two_over_pi * sum_atan;
            let resid = ng - target;
            if resid.abs() <= res_tol {
                converged = true;
                break;
            }
            let ng_deriv = sum_term / (pi * sqrt_x);
            require(
                ng_deriv.is_finite() && ng_deriv > T::zero(),
                "nonpositive poleQuadrature derivative",
            )?;
            let step = resid / ng_deriv;
            let next = x - step;
            if next > T::zero() && next.is_finite() {
                x = next;
                if step.abs() <= x * rel_tol {
                    converged = true;
                    break;
                }
            } else {
                // Damped fallback if Newton overshoots 0.
                x = x * half;
            }
        }
        require(
            converged,
            "poleQuadrature Newton refinement failed to converge to requested precision",
        )?;

        // Compute quadrature weight w_k = 1 / P_g(x).
        let mut g = T::one();
        if e > 0 {
            let xa = x + a;
            let mut pow = T::one();
            let mut base = xa;
            let mut rem = e;
            while rem > 0 {
                if rem & 1 == 1 {
                    pow *= base;
                }
                rem >>= 1;
                if rem > 0 {
                    base = base * base;
                }
            }
            g *= pow;
        }
        for &qi in &q {
            g *= x + qi;
        }
        let mut sum_term = if e > 0 {
            e_t * sqrt_a / (x + a)
        } else {
            T::zero()
        };
        for (&qi, &sq) in q.iter().zip(&sqrt_q) {
            sum_term += sq / (x + qi);
        }
        let pg = g * sum_term / pi;
        require(
            pg.is_finite() && pg > T::zero(),
            "invalid poleQuadrature weight denominator",
        )?;
        let w = T::one() / pg;
        require(
            x.is_finite() && x > T::zero() && w.is_finite() && w > T::zero(),
            "nonpositive poleQuadrature node or weight",
        )?;
        nodes.push(x);
        weights.push(w);
    }

    require(
        nodes.windows(2).all(|w| w[0] < w[1]),
        "poleQuadrature nodes are not strictly increasing",
    )?;
    Ok((nodes, weights))
}

/// Build the `K × K` barycentric Lagrange interpolation matrix `L` mapping
/// values at `sample_points` (`x_k`) to `encoding_points` (`y_j`).
/// Stored row-major: `L[j * k_count + k]`.
pub fn lagrange_matrix<T: Scalar>(sample_points: &[T], encoding_points: &[T]) -> Result<Vec<T>> {
    let k_count = sample_points.len();
    require(
        k_count > 0 && encoding_points.len() == k_count,
        "Lagrange interpolation dimension mismatch",
    )?;
    if k_count == 1 {
        return Ok(vec![T::one()]);
    }
    // Rescale coordinates by exact power-of-2 span shift so intermediate products
    // never underflow or overflow even for extreme coordinate scales.
    let mut max_span = T::zero();
    for i in 0..k_count {
        for j in (i + 1)..k_count {
            let d = (sample_points[i] - sample_points[j]).abs();
            if d > max_span {
                max_span = d;
            }
        }
    }
    require(max_span > T::zero() && max_span.is_finite(), "degenerate Lagrange nodes")?;
    let coord_shift = match max_span.frexp_f64() {
        Some((_, e)) => -(e as i64),
        None => 0,
    };
    let xs: Vec<T> = sample_points.iter().map(|&v| v.scale_pow2(coord_shift)).collect();
    let ys: Vec<T> = encoding_points.iter().map(|&v| v.scale_pow2(coord_shift)).collect();

    let mut bary = Vec::with_capacity(k_count);
    for k in 0..k_count {
        let mut denom = T::one();
        for i in 0..k_count {
            if i != k {
                let diff = xs[k] - xs[i];
                require(!diff.is_zero(), "duplicate sample points in Lagrange matrix")?;
                denom *= diff;
            }
        }
        let w = T::one() / denom;
        require(w.is_finite(), "Lagrange barycentric weight overflow")?;
        bary.push(w);
    }

    let mut mat = vec![T::zero(); k_count * k_count];
    let unity_tol = T::one().scale_pow2(-20);
    for j in 0..k_count {
        let y = ys[j];
        if let Some(exact) = xs.iter().position(|&x| x == y) {
            mat[j * k_count + exact] = T::one();
            continue;
        }
        // Second barycentric form avoids computing `prod_i (y - x_i)` explicitly:
        //   L_{j,k} = (bary[k] / (y - xs[k])) / sum_i (bary[i] / (y - xs[i])).
        let mut terms = Vec::with_capacity(k_count);
        for k in 0..k_count {
            let t = bary[k] / (y - xs[k]);
            require(t.is_finite(), "Lagrange barycentric term overflow")?;
            terms.push(t);
        }
        let ones = vec![T::one(); k_count];
        let denom_sum = T::dot_slices(&terms, &ones);
        require(
            denom_sum.is_finite() && !denom_sum.is_zero(),
            "Lagrange barycentric denominator vanished",
        )?;
        let mut row_sum = T::zero();
        for k in 0..k_count {
            let entry = terms[k] / denom_sum;
            require(entry.is_finite(), "Lagrange interpolation entry overflow")?;
            mat[j * k_count + k] = entry;
            row_sum += entry;
        }
        require(
            (row_sum - T::one()).abs() <= unity_tol,
            "Lagrange matrix failed partition-of-unity check",
        )?;
    }
    Ok(mat)
}

#[inline]
fn log2_abs<T: Scalar>(x: T) -> Option<f64> {
    if x.is_zero() || !x.is_finite() {
        return None;
    }
    let (m, e) = x.frexp_f64()?;
    let am = m.abs();
    if am > 0.0 {
        Some(am.log2() + e as f64)
    } else {
        None
    }
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

fn block_col_and_basis_scale<T: Scalar>(block: &SampledColumns<T>) -> (Vec<Option<f64>>, f64) {
    let mut col_max: Vec<Option<f64>> = vec![None; block.width + 1];
    for &c_val in &block.c {
        if let Some(l) = log2_abs(c_val) {
            col_max[0] = Some(col_max[0].map_or(l, |cur| cur.max(l)));
        }
    }
    for row in &block.b {
        for &(j, v) in row {
            if let Some(l) = log2_abs(v) {
                let slot = &mut col_max[j + 1];
                *slot = Some(slot.map_or(l, |cur| cur.max(l)));
            }
        }
    }
    let basis0 = &block.bases[0];
    let n0 = if block.points > 0 {
        basis0.len() / block.points
    } else {
        0
    };
    let mut basis_logs = Vec::with_capacity(block.points);
    for k in 0..block.points {
        let col = &basis0[k * n0..(k + 1) * n0];
        let sq = T::dot_slices(col, col);
        if let Some(l) = log2_abs(sq) {
            basis_logs.push(l);
        }
    }
    (col_max, median_f64(basis_logs))
}

/// Compute SDPB's `initial_scale_log2` comparing block scale before and after re-encoding.
pub fn compute_initial_scale_log2<T: Scalar>(
    before: &SampledColumns<T>,
    after: &SampledColumns<T>,
) -> i64 {
    let (before_cols, before_basis) = block_col_and_basis_scale(before);
    let (after_cols, after_basis) = block_col_and_basis_scale(after);
    let mut diffs = Vec::new();
    for (b, a) in before_cols.iter().zip(&after_cols) {
        if let (Some(bl), Some(al)) = (*b, *a) {
            diffs.push(bl - al);
        }
    }
    let med = median_f64(diffs);
    (med + (after_basis - before_basis)).round() as i64
}

/// Re-encode a sampled half-line block from `(sample_points, reduced_scales)` onto
/// `(encoding_points, encoding_weights)`, verifying cancellation against `extra_bits`,
/// rebuilding orthonormal bilinear bases via 2-pass MGS, and returning
/// `(reencoded_block, digits_lost, initial_scale_log2)`.
pub fn interpolate_to_encoding_points<T: Scalar>(
    block: &SampledColumns<T>,
    sample_points: &[T],
    reduced_scales: &[T],
    encoding_points: &[T],
    encoding_weights: &[T],
    extra_bits: usize,
) -> Result<(SampledColumns<T>, f64, i64)> {
    let k_count = block.points;
    require(
        sample_points.len() == k_count
            && reduced_scales.len() == k_count
            && encoding_points.len() == k_count
            && encoding_weights.len() == k_count,
        "encoding interpolation length mismatch",
    )?;
    if k_count < 2 {
        return Ok((block.clone(), 0.0, 0));
    }

    let l_mat = lagrange_matrix(sample_points, encoding_points)?;
    let l_abs: Vec<T> = l_mat.iter().map(|&v| v.abs()).collect();
    let inv_rscales: Vec<T> = reduced_scales
        .iter()
        .map(|&s| {
            require(s > T::zero() && s.is_finite(), "nonpositive reduced scaling")?;
            Ok(T::one() / s)
        })
        .collect::<Result<Vec<_>>>()?;

    let num_pairs = block.dim * (block.dim + 1) / 2;
    let total_rows = num_pairs * k_count;
    let mut new_c = vec![T::zero(); total_rows];
    let mut new_b: Vec<Vec<(usize, T)>> = (0..total_rows).map(|_| Vec::new()).collect();
    let mut max_bits_lost = 0.0_f64;

    let mut v_buf = vec![T::zero(); k_count];
    let mut v_abs = vec![T::zero(); k_count];
    let mut w_buf = vec![T::zero(); k_count];
    let mut abs_buf = vec![T::zero(); k_count];
    let mut active_cols: Vec<usize> = Vec::new();
    let mut col_map: Vec<usize> = vec![usize::MAX; block.width];

    for pair in 0..num_pairs {
        let base = pair * k_count;
        active_cols.clear();
        for k in 0..k_count {
            for &(j, _) in &block.b[base + k] {
                if col_map[j] == usize::MAX {
                    col_map[j] = active_cols.len();
                    active_cols.push(j);
                }
            }
        }
        active_cols.sort_unstable();
        for (pos, &j) in active_cols.iter().enumerate() {
            col_map[j] = pos;
        }

        let record_loss = |ab: T, wv: T, max_bits: &mut f64| -> Result<()> {
            require(ab.is_finite() && wv.is_finite(), "non-finite interpolation bound")?;
            if !ab.is_zero() {
                if wv.is_zero() {
                    if extra_bits > 0 {
                        *max_bits = max_bits.max(T::precision_bits() as f64);
                    }
                } else if let (Some(la), Some(lv)) = (log2_abs(ab), log2_abs(wv)) {
                    let lost = (la - lv).max(0.0);
                    if lost > *max_bits {
                        *max_bits = lost;
                    }
                }
            }
            Ok(())
        };

        // 1. Re-encode `c` column (per-component, per-point cancellation check).
        for k in 0..k_count {
            let v = block.c[base + k] * inv_rscales[k];
            v_buf[k] = v;
            v_abs[k] = v.abs();
        }
        for j in 0..k_count {
            let l_row = &l_mat[j * k_count..(j + 1) * k_count];
            let la_row = &l_abs[j * k_count..(j + 1) * k_count];
            let wv = T::dot_slices(l_row, &v_buf);
            let ab = T::dot_slices(la_row, &v_abs);
            record_loss(ab, wv, &mut max_bits_lost)?;
            let scaled = encoding_weights[j] * wv;
            require(scaled.is_finite(), "weighted re-encoded c overflow")?;
            new_c[base + j] = scaled;
        }

        // 2. Re-encode each active column of `B` in ascending column order.
        let mut dense_b = vec![T::zero(); active_cols.len() * k_count];
        for k in 0..k_count {
            for &(j, val) in &block.b[base + k] {
                let pos = col_map[j];
                dense_b[pos * k_count + k] = val * inv_rscales[k];
            }
        }
        for (pos, &orig_j) in active_cols.iter().enumerate() {
            let src = &dense_b[pos * k_count..(pos + 1) * k_count];
            for k in 0..k_count {
                v_abs[k] = src[k].abs();
            }
            for j in 0..k_count {
                let l_row = &l_mat[j * k_count..(j + 1) * k_count];
                let la_row = &l_abs[j * k_count..(j + 1) * k_count];
                w_buf[j] = T::dot_slices(l_row, src);
                abs_buf[j] = T::dot_slices(la_row, &v_abs);
                record_loss(abs_buf[j], w_buf[j], &mut max_bits_lost)?;
                let scaled = encoding_weights[j] * w_buf[j];
                require(scaled.is_finite(), "weighted re-encoded B overflow")?;
                if !scaled.is_zero() {
                    new_b[base + j].push((orig_j, scaled));
                }
            }
        }

        for &j in &active_cols {
            col_map[j] = usize::MAX;
        }
    }

    let log10_2 = std::f64::consts::LOG10_2;
    let digits_lost = max_bits_lost * log10_2;
    if extra_bits > 0 {
        let allowed_bits = extra_bits.saturating_sub(32) as f64;
        if max_bits_lost > allowed_bits {
            return Err(format!(
                "poleQuadrature interpolation lost {:.1} decimal digits ({:.1} bits), exceeding encoding_extra_precision guard ({} bits - 32); increase --encoding-extra-precision",
                digits_lost, max_bits_lost, extra_bits
            )
            .into());
        }
    }

    let degree = k_count - 1;
    let sizes = [degree / 2 + 1, (degree + 1) / 2];
    let mu0 = encoding_weights.to_vec();
    let mu1: Vec<T> = encoding_points
        .iter()
        .zip(encoding_weights)
        .map(|(&y, &w)| y * w)
        .collect();
    let bases = sample_orthonormal_basis_mgs(encoding_points, &[mu0, mu1], sizes)?;

    let out = SampledColumns {
        dim: block.dim,
        points: k_count,
        width: block.width,
        c: new_c,
        b: new_b,
        bases,
    };
    let scale_log2 = compute_initial_scale_log2(block, &out);
    Ok((out, digits_lost, scale_log2))
}
