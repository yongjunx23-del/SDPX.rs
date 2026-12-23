//! Shared SDPB-style dual feasibility ("jump") correction and spectral
//! certification for sampled polynomial matrix programs.
//!
//! Used by both `sdpx-bootstrap certify` (`sdpx-pmp`) and the in-loop
//! `find_dual_feasible` jump (`sdpx-solver`) so CLI and solver enforce the exact
//! same mathematical acceptance criteria.

use crate::Scalar;

/// One parity's bilinear basis and symmetric Gram matrix for a polynomial block.
pub struct ParityGram<'a, T: Scalar> {
    /// Basis height `h` (number of basis polynomials in this parity).
    pub h: usize,
    /// Gram matrix side length `side = dim * h`.
    pub side: usize,
    /// Basis values in column-major order: sample `k` occupies `k*h .. (k+1)*h`.
    pub basis_col_major: &'a [T],
    /// Row-major symmetric `side × side` Gram matrix (updated in place with the
    /// Frobenius-minimal equality correction).
    pub y: &'a mut [T],
}

/// Verification report for one polynomial block group after Gram correction.
#[derive(Debug, Clone)]
pub struct BlockCertReport<T: Scalar> {
    /// True iff every corrected Gram matrix is strictly positive definite with
    /// a verified Weyl spectral margin exceeding the remaining equality defect
    /// (including floating-point evaluation rounding) and all post-correction
    /// residuals satisfy the relative tolerance.
    pub certified: bool,
    /// Worst relative equality residual across all `(r, s)` pairs before correction.
    pub residual_before: T,
    /// Worst relative equality residual across all `(r, s)` pairs after correction.
    pub residual_after: T,
    /// Upper bound on the Frobenius norm of the remaining exact Gram correction
    /// needed to eliminate `residual_after` (including evaluation rounding).
    pub rem_correction_norm: T,
    /// Verified lower bound on the smallest eigenvalue across all parities'
    /// corrected Gram matrices (`0` if any Cholesky failed or margin vanished).
    pub min_eigenvalue_lb: T,
    /// Smallest diagonal Cholesky pivot relative to largest diagonal across
    /// all parities (`0` if any Cholesky failed).
    pub min_rel_pivot: T,
    /// Per-parity relative pivot (`None` if Cholesky failed for that parity).
    pub parity_pivots: Vec<Option<T>>,
}

/// Returns true iff `x` is finite and either exact zero or normal (`|x| >= min_positive_value()`),
/// preventing silent subnormal significand loss from corrupting certification bounds.
#[inline]
fn is_normal_or_zero<T: Scalar>(x: T) -> bool {
    if !x.is_finite() {
        return false;
    }
    let a = x.abs();
    a == T::zero() || a >= T::min_positive_value()
}

/// Returns true iff `x` is strictly positive, finite, and normal (`x >= min_positive_value()`).
#[inline]
fn is_normal_pos<T: Scalar>(x: T) -> bool {
    x.is_finite() && x >= T::min_positive_value()
}

fn vec_norm<T: Scalar>(v: &[T]) -> T {
    let mut max_abs = T::zero();
    for &x in v {
        let a = x.abs();
        if !a.is_finite() {
            return T::infinity();
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == T::zero() {
        return T::zero();
    }
    let mut sum = T::zero();
    for &x in v {
        let r = x / max_abs;
        sum += r * r;
    }
    max_abs * sum.sqrt()
}

/// Factor scaled `A_hat = (1/scale) * A = L_hat L_hat^T` (lower triangle, row-major)
/// and evaluate `(scale, L_hat, min_rel_pivot, ||L_hat^{-1}||_F^2)`.
fn scaled_cholesky_with_inv_frob_sq<T: Scalar>(
    a: &[T],
    n: usize,
    symmetrize: bool,
) -> Option<(T, Vec<T>, T, T)> {
    if n == 0 || a.len() != n * n || !a.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale = (0..n).fold(T::zero(), |m, i| m.max(a[i * n + i].abs()));
    if !(scale > T::zero()) || !scale.is_finite() {
        return None;
    }
    let inv_scale = T::one() / scale;
    if !inv_scale.is_finite() {
        return None;
    }

    let mut l = vec![T::zero(); n * n];
    if symmetrize {
        // Preserve the original rounding order even at extreme scales.
        let half = T::one() / T::from_usize(2).unwrap();
        for i in 0..n {
            for j in 0..=i {
                l[i * n + j] = (a[i * n + j] + a[j * n + i]) * half * inv_scale;
            }
        }
    } else {
        for i in 0..n {
            for j in 0..=i {
                l[i * n + j] = a[i * n + j] * inv_scale;
            }
        }
    }

    let mut min_rel_pivot = T::infinity();
    for j in 0..n {
        let mut d = l[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if !(d > T::zero()) || !d.is_finite() {
            return None;
        }
        min_rel_pivot = min_rel_pivot.min(d);
        let sq = d.sqrt();
        if !(sq > T::zero()) || !sq.is_finite() {
            return None;
        }
        l[j * n + j] = sq;
        for i in j + 1..n {
            let mut v = l[i * n + j];
            for k in 0..j {
                v -= l[i * n + k] * l[j * n + k];
            }
            let val = v / sq;
            if !val.is_finite() {
                return None;
            }
            l[i * n + j] = val;
        }
    }

    // Compute ||L_hat^{-1}||_F^2 by forward solving L_hat X = I_n.
    // Column `c` writes `col[c..n]` in increasing row order and only reads `col[c..i]`.
    let mut inv_frob_sq = T::zero();
    let mut col = vec![T::zero(); n];
    for c in 0..n {
        let diag_inv = T::one() / l[c * n + c];
        if !diag_inv.is_finite() {
            return None;
        }
        col[c] = diag_inv;
        inv_frob_sq += diag_inv * diag_inv;
        for i in c + 1..n {
            let mut s = T::zero();
            for k in c..i {
                s += l[i * n + k] * col[k];
            }
            let x = -s / l[i * n + i];
            if !x.is_finite() {
                return None;
            }
            col[i] = x;
            inv_frob_sq += x * x;
        }
    }
    if !(inv_frob_sq > T::zero()) || !inv_frob_sq.is_finite() {
        return None;
    }
    Some((scale, l, min_rel_pivot, inv_frob_sq))
}

/// Cholesky factorization `A = L L^T` in place (lower triangle, row-major).
/// Returns `(min_rel_pivot, lambda_min_lb)` where `lambda_min_lb` is a
/// conservative lower bound on `lambda_min(A)` computed via scaled `||L^{-1}||_F`.
/// Returns `None` if any entry is non-finite or any pivot is non-positive/non-finite.
pub fn cholesky_spectral_lb<T: Scalar>(a: &[T], n: usize) -> Option<(T, T)> {
    let (scale, _l, min_rel_pivot, inv_frob_sq) = scaled_cholesky_with_inv_frob_sq(a, n, true)?;

    // lambda_min(A_hat) = 1 / ||L_hat^{-1}||_2^2 >= 1 / ||L_hat^{-1}||_F^2.
    // Subtract a conservative Cholesky backward-error allowance 4*n^2*eps.
    let raw_lb = T::one() / inv_frob_sq;
    let chol_err = T::from_usize(4 * n * n).unwrap() * T::epsilon();
    let hat_lb = if raw_lb > chol_err {
        raw_lb - chol_err
    } else {
        T::zero()
    };
    let eig_lb = hat_lb * scale;
    if !is_normal_pos(eig_lb) {
        return None;
    }
    Some((min_rel_pivot, eig_lb))
}

/// Factor SPD sample Gram `G` (scaled by its max diagonal) and return
/// `(scale, L_hat, ||L_hat^{-1}||_F^2, ||L_G^{-1}||_F)`.
fn factor_sample_gram<T: Scalar>(g: &[T], np: usize) -> Option<(T, Vec<T>, T, T)> {
    let (scale, l, _min_rel_pivot, inv_frob_sq) = scaled_cholesky_with_inv_frob_sq(g, np, false)?;
    if !is_normal_pos(scale) {
        return None;
    }
    let inv_frob = (inv_frob_sq / scale).sqrt();
    if !is_normal_pos(inv_frob) {
        return None;
    }
    Some((scale, l, inv_frob_sq, inv_frob))
}

/// Forward-solve `L_hat u = rhs` (returns `None` on non-finite entry).
fn forward_solve<T: Scalar>(l_hat: &[T], np: usize, rhs: &[T]) -> Option<Vec<T>> {
    let mut u = rhs.to_vec();
    for i in 0..np {
        let mut acc = u[i];
        for k in 0..i {
            acc -= l_hat[i * np + k] * u[k];
        }
        acc /= l_hat[i * np + i];
        if !acc.is_finite() {
            return None;
        }
        u[i] = acc;
    }
    Some(u)
}

/// Solve `G w = rhs` given `G = scale * L_hat L_hat^T`.
fn chol_solve<T: Scalar>(scale: T, l_hat: &[T], np: usize, rhs: &[T]) -> Option<Vec<T>> {
    let mut w = forward_solve(l_hat, np, rhs)?;
    for i in (0..np).rev() {
        // Solve L_hatᵀ w = u / scale. The tail of w is already scaled.
        let mut acc = w[i] / scale;
        for k in i + 1..np {
            acc -= l_hat[k * np + i] * w[k];
        }
        acc /= l_hat[i * np + i];
        if !acc.is_finite() {
            return None;
        }
        w[i] = acc;
    }
    Some(w)
}

/// Solve a positive-definite normal system and bound its smallest eigenvalue.
/// Only the lower triangle is read. Callers that assembled the Gram matrix
/// numerically must subtract their own formation-error allowance.
pub fn solve_gram_with_bound<T: Scalar>(g: &[T], n: usize, rhs: &[T]) -> Option<(Vec<T>, T)> {
    if rhs.len() != n {
        return None;
    }
    let (scale, l, _, inv_frob_sq) = scaled_cholesky_with_inv_frob_sq(g, n, false)?;
    let lower = scale * (T::one() / inv_frob_sq - T::from_usize(4 * n * n)? * T::epsilon());
    if !lower.is_finite() || lower <= T::zero() {
        return None;
    }
    Some((chol_solve(scale, &l, n, rhs)?, lower))
}

/// Evaluate `q_k^T ((Y_{rs} + Y_{sr})/2) q_k` and an absolute-value sum for
/// evaluation rounding bounds in scale-safe coordinates. Returns `None` if
/// extreme scaling would overflow or underflow a nonzero result to zero.
fn eval_pair_sample<T: Scalar>(
    part: &ParityGram<'_, T>,
    r: usize,
    s: usize,
    k: usize,
) -> Option<(T, T)> {
    let h = part.h;
    let side = part.side;
    let qk = &part.basis_col_major[k * h..(k + 1) * h];
    let half = T::one() / T::from_usize(2).unwrap();

    let mut q_max = T::zero();
    for &q in qk {
        let a = q.abs();
        if !a.is_finite() {
            return None;
        }
        if a > q_max {
            q_max = a;
        }
    }
    if q_max == T::zero() {
        return Some((T::zero(), T::zero()));
    }

    let mut y_max = T::zero();
    for a in 0..h {
        for b in 0..h {
            let y_ab = if r == s {
                part.y[(r * h + a) * side + r * h + b]
            } else {
                (part.y[(r * h + a) * side + s * h + b] + part.y[(s * h + b) * side + r * h + a])
                    * half
            };
            let ay = y_ab.abs();
            if !ay.is_finite() {
                return None;
            }
            if ay > y_max {
                y_max = ay;
            }
        }
    }
    if y_max == T::zero() {
        return Some((T::zero(), T::zero()));
    }

    // Exponent-safe scaling: `e(y_max * q_max)` is the midpoint of `e(y_max)` and
    // `e(y_max * q_max^2)`, so multiplying `(y_max * q_max) * q_max` avoids subnormal
    // precision loss when `q_max^2` alone would underflow into the subnormal range
    // (e.g. `q_max ~ 2^-537`, `y_max ~ 2^1022`). Require normal intermediates throughout.
    if !is_normal_pos(q_max) || !is_normal_pos(y_max) {
        return None;
    }
    let yq = y_max * q_max;
    let scale = yq * q_max;
    if !is_normal_pos(yq) || !is_normal_pos(scale) {
        return None;
    }

    let mut val_scaled = T::zero();
    let mut abs_scaled = T::zero();
    for a in 0..h {
        let qa = qk[a] / q_max;
        let qa_abs = qa.abs();
        let mut inner = T::zero();
        let mut inner_abs = T::zero();
        for b in 0..h {
            let y_ab = if r == s {
                part.y[(r * h + a) * side + r * h + b]
            } else {
                (part.y[(r * h + a) * side + s * h + b] + part.y[(s * h + b) * side + r * h + a])
                    * half
            } / y_max;
            let qb = qk[b] / q_max;
            inner += y_ab * qb;
            inner_abs += y_ab.abs() * qb.abs();
        }
        val_scaled += qa * inner;
        abs_scaled += qa_abs * inner_abs;
    }
    let val = val_scaled * scale;
    let abs_sum = abs_scaled * scale;
    if !is_normal_or_zero(val)
        || !is_normal_or_zero(abs_sum)
        || (val_scaled != T::zero() && !is_normal_pos(val.abs()))
        || (abs_scaled > T::zero() && !is_normal_pos(abs_sum))
    {
        return None;
    }
    Some((val, abs_sum))
}

/// Apply the Frobenius-minimal Gram correction to one polynomial block group and
/// rigorously verify post-correction residuals, finiteness, positive definiteness,
/// and the Weyl spectral margin.
///
/// `targets` must have length `dim * (dim + 1) / 2 * np` ordered by
/// `for s in 0..dim { for r in 0..=s { for k in 0..np } }`.
pub fn correct_and_verify_block_group<T: Scalar>(
    dim: usize,
    np: usize,
    targets: &[T],
    parts: &mut [ParityGram<'_, T>],
) -> Result<BlockCertReport<T>, &'static str> {
    let pairs = dim
        .checked_mul(dim + 1)
        .map(|v| v / 2)
        .ok_or("block dimension overflow")?;
    let expected_targets = pairs.checked_mul(np).ok_or("target length overflow")?;
    if dim == 0 || np == 0 || parts.is_empty() || targets.len() != expected_targets {
        return Err("invalid block group dimensions");
    }
    if !targets.iter().all(|v| v.is_finite()) {
        return Err("non-finite target values");
    }
    let mut total_h2 = 0usize;
    for p in parts.iter() {
        if p.h == 0
            || p.side != dim * p.h
            || p.basis_col_major.len() != p.h * np
            || p.y.len() != p.side * p.side
        {
            return Err("invalid parity Gram layout");
        }
        if !p.basis_col_major.iter().all(|v| v.is_finite()) || !p.y.iter().all(|v| v.is_finite()) {
            return Err("non-finite basis or Gram matrix values");
        }
        total_h2 = total_h2.saturating_add(p.h * p.h);
    }

    // Build and Cholesky-factor the constant unscaled sample Gram
    // G[k, l] = sum_parity (q_k · q_l)^2.
    let mut g = vec![T::zero(); np * np];
    for part in parts.iter() {
        let h = part.h;
        for k in 0..np {
            let qk = &part.basis_col_major[k * h..(k + 1) * h];
            for l in 0..=k {
                let ql = &part.basis_col_major[l * h..(l + 1) * h];
                let d = qk
                    .iter()
                    .zip(ql)
                    .fold(T::zero(), |acc, (&a, &b)| acc + a * b);
                g[k * np + l] += d * d;
            }
        }
    }
    let (g_scale, g_lhat, g_hat_inv_frob_sq, g_inv_frob) =
        factor_sample_gram(&g, np).ok_or("sample Gram system is singular")?;
    let g_scale_sqrt = g_scale.sqrt();

    let half = T::one() / T::from_usize(2).unwrap();
    let two = T::one() + T::one();
    let eval_ops = T::from_usize(4 * (1 + total_h2)).unwrap();
    let eps = T::epsilon();
    let rel_tol = eps.sqrt().min(T::from_f64(1e-6).unwrap());

    // Rigorous scale-invariant Neumann-series guard on sample Gram formation/factorization error:
    // ||L_G^{-1}||_F^2 * ||Delta G||_F = ||L_hat^{-1}||_F^2 * (eval_ops * np * eps).
    // If >= 1/2, the computed inverse norm bound cannot rigorously bound ||G^{-1}||_2.
    let g_cond_err = g_hat_inv_frob_sq * (eval_ops * T::from_usize(np).unwrap() * eps);
    if !g_cond_err.is_finite() || g_cond_err >= half {
        return Err("sample Gram matrix is too ill-conditioned for rigorous certification");
    }

    let mut worst_before = T::zero();
    let mut worst_after = T::zero();
    let mut rem_terms: Vec<T> = Vec::with_capacity(pairs * 2);
    let mut residuals_ok = true;

    let mut e = 0usize;
    for s in 0..dim {
        for r in 0..=s {
            let factor = if r == s { T::one() } else { half };
            let inv_factor = if r == s { T::one() } else { two };
            let target = &targets[e * np..(e + 1) * np];
            let target_norm = vec_norm(target);

            // Two correction passes eliminate cancellation when Y_0 >> target.
            for pass in 0..2 {
                let mut res = Vec::with_capacity(np);
                let mut eval_ok = true;
                for k in 0..np {
                    let mut val = T::zero();
                    for part in parts.iter() {
                        match eval_pair_sample(part, r, s, k) {
                            Some((v, _)) => val += v,
                            None => {
                                eval_ok = false;
                                break;
                            }
                        }
                    }
                    if !eval_ok {
                        break;
                    }
                    res.push(target[k] - val);
                }
                if !eval_ok {
                    residuals_ok = false;
                    break;
                }
                if pass == 0 {
                    let r_norm = vec_norm(&res);
                    let rel = if r_norm == T::zero() {
                        T::zero()
                    } else if target_norm > T::zero() {
                        r_norm / target_norm
                    } else {
                        T::infinity()
                    };
                    worst_before = worst_before.max(rel);
                }
                let rhs: Vec<T> = res.iter().map(|&v| v * inv_factor).collect();
                let Some(w) = chol_solve(g_scale, &g_lhat, np, &rhs) else {
                    residuals_ok = false;
                    break;
                };
                for part in parts.iter_mut() {
                    let h = part.h;
                    let side = part.side;
                    if r == s {
                        for a in 0..h {
                            for b in a..h {
                                let d = (0..np).fold(T::zero(), |acc, k| {
                                    acc + w[k]
                                        * part.basis_col_major[k * h + a]
                                        * part.basis_col_major[k * h + b]
                                });
                                part.y[(r * h + a) * side + r * h + b] += d;
                                if a != b {
                                    part.y[(r * h + b) * side + r * h + a] += d;
                                }
                            }
                        }
                    } else {
                        for a in 0..h {
                            for b in 0..h {
                                let d = (0..np).fold(T::zero(), |acc, k| {
                                    acc + w[k]
                                        * part.basis_col_major[k * h + a]
                                        * part.basis_col_major[k * h + b]
                                }) * factor;
                                part.y[(r * h + a) * side + s * h + b] += d;
                                part.y[(s * h + b) * side + r * h + a] += d;
                            }
                        }
                    }
                }
            }

            // Re-evaluate post-correction residual and evaluation rounding bound.
            let mut res_after = Vec::with_capacity(np);
            let mut eval_err = Vec::with_capacity(np);
            for k in 0..np {
                let mut val = T::zero();
                let mut abs_sum = target[k].abs();
                for part in parts.iter() {
                    match eval_pair_sample(part, r, s, k) {
                        Some((v, a)) => {
                            val += v;
                            abs_sum += a;
                        }
                        None => {
                            residuals_ok = false;
                        }
                    }
                }
                let diff = target[k] - val;
                let err_k = eval_ops * eps * abs_sum;
                if !diff.is_finite()
                    || !abs_sum.is_finite()
                    || !is_normal_or_zero(err_k)
                    || (abs_sum > T::zero() && !is_normal_pos(err_k))
                {
                    residuals_ok = false;
                }
                res_after.push(diff);
                eval_err.push(err_k);
            }

            let r_after_norm = vec_norm(&res_after);
            if !r_after_norm.is_finite() {
                residuals_ok = false;
            }
            if target_norm > T::zero() {
                let rel = r_after_norm / target_norm;
                worst_after = worst_after.max(rel);
                if !rel.is_finite() || rel > rel_tol {
                    residuals_ok = false;
                }
            } else if r_after_norm > T::zero() {
                // Target is identically zero (e.g. exact-zero off-diagonal sample):
                // the Weyl spectral margin `6 * ||Delta Y_rem||_F < lambda_min_lb`
                // below is the exact mathematical authority for certifying whether
                // the remaining defect can disturb positive definiteness.
                let block_scale = parts
                    .iter()
                    .fold(T::zero(), |m, part| {
                        let y_diag = (0..part.side)
                            .fold(T::zero(), |d, i| d.max(part.y[i * part.side + i].abs()));
                        let q_norm = vec_norm(part.basis_col_major);
                        m.max((y_diag * q_norm) * q_norm)
                    })
                    .max(T::min_positive_value());
                let rel = r_after_norm / block_scale;
                worst_after = worst_after.max(rel);
                if !rel.is_finite() || rel > rel_tol {
                    residuals_ok = false;
                }
            }

            // Remaining exact Gram correction Frobenius norm for this (r, s) pair:
            //   diagonal (r == s):  ||L_G^{-1} r_after||_2
            //   off-diag (r < s):   sqrt(2) * ||L_G^{-1} r_after||_2
            // plus conservative rounding allowance ||L_G^{-1}||_F * ||eval_err||_2.
            // Push terms into `rem_terms` (twice for off-diagonal) so the combined
            // norm is computed scale-safely without squaring underflow.
            match forward_solve(&g_lhat, np, &res_after) {
                Some(u) => {
                    let u_norm = vec_norm(&u);
                    let exact_term = u_norm / g_scale_sqrt;
                    let eval_err_norm = vec_norm(&eval_err);
                    let round_term = g_inv_frob * eval_err_norm;
                    let pair_rem = exact_term + round_term;
                    if !is_normal_or_zero(pair_rem)
                        || (u_norm > T::zero() && !is_normal_pos(exact_term))
                        || (eval_err_norm > T::zero() && !is_normal_pos(round_term))
                    {
                        residuals_ok = false;
                        rem_terms.push(T::infinity());
                    } else {
                        rem_terms.push(pair_rem);
                        if r != s {
                            rem_terms.push(pair_rem);
                        }
                    }
                }
                None => {
                    residuals_ok = false;
                    rem_terms.push(T::infinity());
                }
            }

            e += 1;
        }
    }

    let rem_correction_norm = vec_norm(&rem_terms);
    if !rem_correction_norm.is_finite() {
        residuals_ok = false;
    }

    let mut all_pd = true;
    let mut min_rel_pivot = T::infinity();
    let mut min_eig_lb = T::infinity();
    let mut parity_pivots = Vec::with_capacity(parts.len());

    for part in parts.iter() {
        match cholesky_spectral_lb(part.y, part.side) {
            Some((piv, eig_lb)) => {
                min_rel_pivot = min_rel_pivot.min(piv);
                min_eig_lb = min_eig_lb.min(eig_lb);
                parity_pivots.push(Some(piv));
            }
            None => {
                all_pd = false;
                min_rel_pivot = T::zero();
                min_eig_lb = T::zero();
                parity_pivots.push(None);
            }
        }
    }

    // Require Weyl spectral margin accounting for the Neumann-series factor
    // ||G^{-1}||_2 <= 2 ||G_hat^{-1}||_2 (i.e. sqrt(2) on ||Delta Y_rem||_F):
    // 6 * ||Delta Y_rem||_F < lambda_min_lb(Y) guarantees strict SPD after exact repair.
    let six = T::from_usize(6).unwrap();
    let scaled_rem = six * rem_correction_norm;
    let spectral_ok = all_pd
        && min_eig_lb > T::zero()
        && min_eig_lb.is_finite()
        && rem_correction_norm.is_finite()
        && scaled_rem.is_finite()
        && (scaled_rem < min_eig_lb);

    Ok(BlockCertReport {
        certified: residuals_ok && spectral_ok,
        residual_before: worst_before,
        residual_after: worst_after,
        rem_correction_norm,
        min_eigenvalue_lb: min_eig_lb,
        min_rel_pivot,
        parity_pivots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_gram_rejects_near_collinear_f64_false_positive() {
        // Codex 53-bit counterexample: bases (1, 19) and (1, 19 + 2^-48),
        // infeasible targets (2, 722 - 2^-38), initial Gram values (1, 1).
        let b0 = [1.0f64, 19.0f64];
        let b1 = [1.0f64, 19.0f64 + 2.0f64.powi(-48)];
        let targets = [2.0f64, 722.0f64 - 2.0f64.powi(-38)];
        let mut y0 = [1.0f64];
        let mut y1 = [1.0f64];
        let mut parts = [
            ParityGram {
                h: 1,
                side: 1,
                basis_col_major: &b0,
                y: &mut y0,
            },
            ParityGram {
                h: 1,
                side: 1,
                basis_col_major: &b1,
                y: &mut y1,
            },
        ];
        let res = correct_and_verify_block_group(1, 2, &targets, &mut parts);
        assert!(
            res.is_err() || !res.unwrap().certified,
            "ill-conditioned near-collinear sample Gram must never certify infeasible targets"
        );
    }
    use crate::MpFloat;
    use num_traits::{FromPrimitive, One};

    fn pow2_mp4(exp: i32) -> MpFloat<4> {
        let two = MpFloat::<4>::from_f64(2.0).unwrap();
        let mut out = MpFloat::<4>::one();
        let steps = exp.unsigned_abs();
        let mut base = if exp >= 0 {
            two
        } else {
            MpFloat::<4>::one() / two
        };
        let mut e = steps;
        while e > 0 {
            if e & 1 == 1 {
                out *= base;
            }
            base *= base;
            e >>= 1;
        }
        out
    }

    #[test]
    fn non_unit_gram_scale_must_not_rescale_the_completed_tail() {
        // G=[[4,2],[2,3]], x=(1,2). A unit diagonal Gram or a single
        // sample cannot expose a second division by the scale.
        for scale in [0.125, 1.0, 32.0] {
            let (x, lb) = solve_gram_with_bound(
                &[4. * scale, 0., 2. * scale, 3. * scale],
                2,
                &[8. * scale, 8. * scale],
            )
            .unwrap();
            assert!((x[0] - 1.0_f64).abs() < 1e-14 && (x[1] - 2.0_f64).abs() < 1e-14);
            assert!(lb > 0.0 && lb < 1.44 * scale);
        }
    }

    #[test]
    fn rejects_impossible_negative_scalar_gram_at_256_bits() {
        // Review counterexample 1: scalar block, even basis [3], target t = -2^-339,
        // initial Gram Y_0 = 2^-80. The equality 9*Y = t < 0 with Y >= 0 is impossible,
        // even though one rounded correction pass at 256 bits yields Y = 2^-336 > 0.
        let basis = vec![MpFloat::<4>::from_f64(3.0).unwrap()];
        let target = vec![-pow2_mp4(-339)];
        let mut y = vec![pow2_mp4(-80)];
        let mut parts = [ParityGram {
            h: 1,
            side: 1,
            basis_col_major: &basis,
            y: &mut y,
        }];
        let report = correct_and_verify_block_group(1, 1, &target, &mut parts).unwrap();
        assert!(
            !report.certified,
            "impossible negative target must not certify: {report:?}"
        );
    }

    #[test]
    fn certifies_positive_control_and_two_parities_and_offdiag() {
        // Positive scalar control: 9 * Y = 9 with Y_0 = 1.01 -> Y = 1.
        let basis = vec![3.0f64];
        let target = vec![9.0f64];
        let mut y = vec![1.01f64];
        let mut parts = [ParityGram {
            h: 1,
            side: 1,
            basis_col_major: &basis,
            y: &mut y,
        }];
        let rep = correct_and_verify_block_group(1, 1, &target, &mut parts).unwrap();
        assert!(
            rep.certified,
            "positive scalar control should certify: {rep:?}"
        );
        assert!((y[0] - 1.0).abs() < 1e-14);

        // Two parities, dim=2 (includes off-diagonal sample) with exact zero off-diagonal target.
        // q_even(x) = [1], q_odd(x) = [sqrt(x)] at x = 1, 4 -> G = [[2, 5], [5, 17]] (SPD).
        let q_even = vec![1.0f64, 1.0]; // h=1, np=2
        let q_odd = vec![1.0f64, 2.0]; // h=1, np=2
                                       // True Y_even = [[2, 0], [0, 2]], Y_odd = [[1, 0], [0, 1]]:
                                       // (0,0) targets: [3, 6], (0,1) targets: [0, 0], (1,1) targets: [3, 6]
        let targets = vec![3.0, 6.0, 0.0, 0.0, 3.0, 6.0];
        let mut y_even = vec![2.05, 0.02, 0.02, 1.98];
        let mut y_odd = vec![0.97, -0.01, -0.01, 1.03];
        let mut parts = [
            ParityGram {
                h: 1,
                side: 2,
                basis_col_major: &q_even,
                y: &mut y_even,
            },
            ParityGram {
                h: 1,
                side: 2,
                basis_col_major: &q_odd,
                y: &mut y_odd,
            },
        ];
        let rep = correct_and_verify_block_group(2, 2, &targets, &mut parts).unwrap();
        assert!(
            rep.certified,
            "two-parity dim=2 zero-offdiag should certify: {rep:?}"
        );
        assert!(rep.residual_after < 1e-12);
    }

    #[test]
    fn rejects_zero_target_scalar_block() {
        let basis = vec![3.0f64];
        let target = vec![0.0f64];
        let mut y = vec![1.0f64];
        let mut parts = [ParityGram {
            h: 1,
            side: 1,
            basis_col_major: &basis,
            y: &mut y,
        }];
        let rep = correct_and_verify_block_group(1, 1, &target, &mut parts).unwrap();
        assert!(!rep.certified, "zero scalar target yields singular Gram");
    }

    #[test]
    fn rejects_underflowing_scalar_f64_counterexamples() {
        // Codex sign-off counterexample: basis = 2^200, Y = 2^-1000, target = -2^-600.
        // Naive squared norms underflow to 0 and certify an impossible negative target.
        let b1 = [2.0f64.powi(200)];
        let t1 = [-2.0f64.powi(-600)];
        let mut y1 = [2.0f64.powi(-1000)];
        let mut parts1 = [ParityGram {
            h: 1,
            side: 1,
            basis_col_major: &b1,
            y: &mut y1,
        }];
        let rep1 = correct_and_verify_block_group(1, 1, &t1, &mut parts1).unwrap();
        assert!(
            !rep1.certified,
            "must reject impossible negative target despite f64 underflow: {rep1:?}"
        );

        // Extreme evaluation underflow: basis = 2^-200, Y = 2^-1000, target = 0.
        // Exact q^2 * Y = 2^-1400 > 0, so Y_exact = 0 is singular.
        let b2 = [2.0f64.powi(-200)];
        let t2 = [0.0f64];
        let mut y2 = [2.0f64.powi(-1000)];
        let mut parts2 = [ParityGram {
            h: 1,
            side: 1,
            basis_col_major: &b2,
            y: &mut y2,
        }];
        let rep2 = correct_and_verify_block_group(1, 1, &t2, &mut parts2).unwrap();
        assert!(
            !rep2.certified,
            "must reject underflowing quadratic form evaluation: {rep2:?}"
        );

        // Codex subnormal-square counterexamples:
        // (a) u = 2^-54, a = (9/8)*2^-537, Y1 = u*I_2, Y2 = [2^1022], targets = u*[5, 5, 22].
        // Exact PSD requires T_3 <= 2*(T_1 + T_2) = 20*u < 22*u, so infeasible.
        let u = 2.0f64.powi(-54);
        let a1 = 1.125 * 2.0f64.powi(-537);
        let q1_p0 = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let q1_p1 = [a1, a1, 2.0 * a1];
        let mut y1_p0 = [u, 0.0, 0.0, u];
        let mut y1_p1 = [2.0f64.powi(1022)];
        let targets_sub1 = [5.0 * u, 5.0 * u, 22.0 * u];
        let mut parts_sub1 = [
            ParityGram {
                h: 2,
                side: 2,
                basis_col_major: &q1_p0,
                y: &mut y1_p0,
            },
            ParityGram {
                h: 1,
                side: 1,
                basis_col_major: &q1_p1,
                y: &mut y1_p1,
            },
        ];
        let rep_sub1 =
            correct_and_verify_block_group(1, 3, &targets_sub1, &mut parts_sub1).unwrap();
        assert!(
            !rep_sub1.certified,
            "must reject infeasible targets when q_max^2 would be subnormal (9/8*2^-537): {rep_sub1:?}"
        );

        // (b) t = 2^-55, a = 19*2^-541, Y1 = t*I_2, Y2 = [2^1020], targets = t*[3, 3, 14].
        // Exact PSD requires T_3 <= 2*(T_1 + T_2) = 12*t < 14*t, so infeasible.
        let t = 2.0f64.powi(-55);
        let a2 = 19.0 * 2.0f64.powi(-541);
        let q2_p1 = [a2, a2, 2.0 * a2];
        let mut y2_p0 = [t, 0.0, 0.0, t];
        let mut y2_p1 = [2.0f64.powi(1020)];
        let targets_sub2 = [3.0 * t, 3.0 * t, 14.0 * t];
        let mut parts_sub2 = [
            ParityGram {
                h: 2,
                side: 2,
                basis_col_major: &q1_p0,
                y: &mut y2_p0,
            },
            ParityGram {
                h: 1,
                side: 1,
                basis_col_major: &q2_p1,
                y: &mut y2_p1,
            },
        ];
        let rep_sub2 =
            correct_and_verify_block_group(1, 3, &targets_sub2, &mut parts_sub2).unwrap();
        assert!(
            !rep_sub2.certified,
            "must reject infeasible targets when q_max^2 would be subnormal (19*2^-541): {rep_sub2:?}"
        );
    }
}
