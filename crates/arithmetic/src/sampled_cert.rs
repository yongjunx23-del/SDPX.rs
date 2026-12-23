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

fn vec_norm<T: Scalar>(v: &[T]) -> T {
    let sum = v.iter().fold(T::zero(), |acc, &x| acc + x * x);
    sum.sqrt()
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
    if !eig_lb.is_finite() {
        return None;
    }
    Some((min_rel_pivot, eig_lb))
}

/// Factor SPD sample Gram `G` (scaled by its max diagonal) and return
/// `(scale, L_hat, ||L_G^{-1}||_F)`.
fn factor_sample_gram<T: Scalar>(g: &[T], np: usize) -> Option<(T, Vec<T>, T)> {
    let (scale, l, _min_rel_pivot, inv_frob_sq) = scaled_cholesky_with_inv_frob_sq(g, np, false)?;
    let inv_frob = (inv_frob_sq / scale).sqrt();
    if !inv_frob.is_finite() {
        return None;
    }
    Some((scale, l, inv_frob))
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
/// evaluation rounding bounds.
fn eval_pair_sample<T: Scalar>(part: &ParityGram<'_, T>, r: usize, s: usize, k: usize) -> (T, T) {
    let h = part.h;
    let side = part.side;
    let qk = &part.basis_col_major[k * h..(k + 1) * h];
    let half = T::one() / T::from_usize(2).unwrap();
    let mut val = T::zero();
    let mut abs_sum = T::zero();
    for a in 0..h {
        let qa = qk[a];
        let qa_abs = qa.abs();
        let mut inner = T::zero();
        let mut inner_abs = T::zero();
        for b in 0..h {
            let y_ab = if r == s {
                part.y[(r * h + a) * side + r * h + b]
            } else {
                (part.y[(r * h + a) * side + s * h + b] + part.y[(s * h + b) * side + r * h + a])
                    * half
            };
            inner += y_ab * qk[b];
            inner_abs += y_ab.abs() * qk[b].abs();
        }
        val += qa * inner;
        abs_sum += qa_abs * inner_abs;
    }
    (val, abs_sum)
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
    let (g_scale, g_lhat, g_inv_frob) =
        factor_sample_gram(&g, np).ok_or("sample Gram system is singular")?;
    let g_scale_sqrt = g_scale.sqrt();

    let half = T::one() / T::from_usize(2).unwrap();
    let two = T::one() + T::one();
    let eval_ops = T::from_usize(4 * (1 + total_h2)).unwrap();
    let eps = T::epsilon();
    let rel_tol = eps.sqrt().min(T::from_f64(1e-6).unwrap());

    // Rigorous Neumann-series guard on sample Gram formation/factorization error:
    // if ||L_hat^{-1}||_F^2 * ||Delta G||_F >= 1/2, the computed inverse norm bound
    // cannot rigorously bound ||G^{-1}||_2 (e.g. near-collinear bases at low precision).
    let g_err_bound = eval_ops * T::from_usize(np).unwrap() * eps * g_scale;
    let g_cond_err = (g_inv_frob * g_inv_frob) * g_err_bound;
    if !g_cond_err.is_finite() || g_cond_err >= half {
        return Err("sample Gram matrix is too ill-conditioned for rigorous certification");
    }

    let mut worst_before = T::zero();
    let mut worst_after = T::zero();
    let mut rem_norm_sq = T::zero();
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
                for k in 0..np {
                    let val = parts.iter().fold(T::zero(), |acc, part| {
                        acc + eval_pair_sample(part, r, s, k).0
                    });
                    res.push(target[k] - val);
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
                    let (v, a) = eval_pair_sample(part, r, s, k);
                    val += v;
                    abs_sum += a;
                }
                let diff = target[k] - val;
                if !diff.is_finite() || !abs_sum.is_finite() {
                    residuals_ok = false;
                }
                res_after.push(diff);
                eval_err.push(eval_ops * eps * abs_sum);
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
                // the Weyl spectral margin `4 * ||Delta Y_rem||_F < lambda_min_lb`
                // below is the exact mathematical authority for certifying whether
                // the remaining defect can disturb positive definiteness.
                let block_scale = parts
                    .iter()
                    .fold(T::zero(), |m, part| {
                        let y_diag = (0..part.side)
                            .fold(T::zero(), |d, i| d.max(part.y[i * part.side + i].abs()));
                        let q_sq = part
                            .basis_col_major
                            .iter()
                            .fold(T::zero(), |acc, &v| acc + v * v);
                        m.max(y_diag * q_sq)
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
            let pair_wt = if r == s { T::one() } else { two };
            match forward_solve(&g_lhat, np, &res_after) {
                Some(u) => {
                    let exact_term = vec_norm(&u) / g_scale_sqrt;
                    let round_term = g_inv_frob * vec_norm(&eval_err);
                    let pair_rem = exact_term + round_term;
                    if !pair_rem.is_finite() {
                        residuals_ok = false;
                        rem_norm_sq = T::infinity();
                    } else {
                        rem_norm_sq += pair_wt * pair_rem * pair_rem;
                    }
                }
                None => {
                    residuals_ok = false;
                    rem_norm_sq = T::infinity();
                }
            }

            e += 1;
        }
    }

    let rem_correction_norm = rem_norm_sq.sqrt();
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
    let spectral_ok = all_pd
        && min_eig_lb > T::zero()
        && min_eig_lb.is_finite()
        && rem_correction_norm.is_finite()
        && (six * rem_correction_norm < min_eig_lb);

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
}
