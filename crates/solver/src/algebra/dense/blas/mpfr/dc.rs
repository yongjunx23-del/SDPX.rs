//! Full working-precision symmetric tridiagonal Divide-and-Conquer (Cuppen's
//! algorithm / LAPACK `dstedc` with Gu-Eisenstat orthogonal eigenvectors).
//!
//! Splits the `n × n` symmetric tridiagonal matrix recursively down to leaves
//! of size `<= DC_LEAF` (solved via `tridiagonal_ql`), deflates zero weights
//! and numerically equal eigenvalues at full working precision, solves the
//! secular equations via `f64`-warm-started safeguarded two-pole rational
//! interpolation (cubic convergence) with Montgomery batch inversion,
//! reconstructs orthogonal eigenvectors via the Gu-Eisenstat single-division
//! product formula, and merges eigenvector blocks via Level-3 RNS-BLAS `xgemm`.

use super::*;
use num_traits::FromPrimitive;

// In MPFR, scalar O(m^3) QL leaves are much more expensive relative to O(m^2)
// secular solves + Level-3 merges than in f64; splitting down to m <= 6 cuts
// leaf QL cost by >5x while keeping merge overhead negligible.
const DC_LEAF: usize = 6;

/// Compute `out[j] = vals[j].recip()` for all `j` using Montgomery's batch
/// inversion (1 MPFR division + `3 * n` multiplies). Returns `false` if any
/// prefix underflows/overflows or is zero so the caller can fall back.
#[inline]
fn batch_recip<const N: usize>(
    vals: &[F<N>],
    prefix: &mut [F<N>],
    out: &mut [F<N>],
) -> bool {
    let n = vals.len();
    if n == 0 {
        return true;
    }
    // With inline schoolbook / BMI2+ADX division (`div_regular`), direct
    // `1 / v` has zero loop-carried dependency, zero prefix buffer traffic,
    // single-rounding (0.5 ULP) accuracy, and beats Montgomery's 3*n
    // multiplies across N = 2..=16 (where div <= 3*mul).
    if N <= 16 || n == 1 {
        for (o, &v) in out.iter_mut().zip(vals) {
            let inv = v.recip();
            if !inv.is_finite() {
                return false;
            }
            *o = inv;
        }
        return true;
    }
    let mut acc = vals[0];
    prefix[0] = acc;
    for j in 1..n {
        acc *= vals[j];
        prefix[j] = acc;
    }
    if acc == F::zero() || !acc.is_finite() {
        return false;
    }
    let mut inv_acc = acc.recip();
    if !inv_acc.is_finite() {
        return false;
    }
    for j in (1..n).rev() {
        out[j] = inv_acc * prefix[j - 1];
        inv_acc *= vals[j];
    }
    out[0] = inv_acc;
    true
}

/// Compute the full eigendecomposition of symmetric tridiagonal `(d, e)` directly
/// into `z` (`n × n`, column-major), without forming or multiplying an explicit `Q`.
/// On `Err(())`, `d` and `e` remain unmodified so the caller can fall back to QL.
pub(super) fn tridiagonal_dc_eig<const N: usize>(
    d: &mut [F<N>],
    e: &mut [F<N>],
    z: &mut [F<N>],
    n: usize,
) -> Result<(), ()> {
    if n == 0 || z.is_empty() {
        return Ok(());
    }
    let mut d_work = d[..n].to_vec();
    let mut e_work = e[..n].to_vec();
    e_work[n - 1] = F::zero();
    dc_recurse(&mut d_work, &mut e_work, &mut z[..n * n], n)?;
    d[..n].copy_from_slice(&d_work);
    for x in &mut e[..n] {
        *x = F::zero();
    }
    Ok(())
}

/// Compute the full eigendecomposition of symmetric tridiagonal `(d, e)` and
/// post-multiply `q <- q * Z` in place (`q` is `n × n`, column-major).
/// Returns `Err(())` on any numerical anomaly so the caller can fall back to
/// `tridiagonal_ql`.
#[cfg(test)]
pub(super) fn tridiagonal_dc<const N: usize>(
    d: &mut [F<N>],
    e: &mut [F<N>],
    q: &mut [F<N>],
    n: usize,
) -> Result<(), ()> {
    if n == 0 || q.is_empty() {
        return Ok(());
    }
    let mut z = vec![F::zero(); n * n];
    tridiagonal_dc_eig(d, e, &mut z, n)?;
    // Apply Q <- Q * Z in one Level-3 RNS-BLAS GEMM.
    let mut q_out = vec![F::zero(); n * n];
    F::xgemm(
        b'N',
        b'N',
        n as i32,
        n as i32,
        n as i32,
        F::one(),
        &q[..n * n],
        n as i32,
        &z,
        n as i32,
        F::zero(),
        &mut q_out,
        n as i32,
    );
    q[..n * n].copy_from_slice(&q_out);
    Ok(())
}

/// Recursive Cuppen solve: overwrites `d[..m]` with sorted ascending
/// eigenvalues and `z[..m*m]` with the corresponding column-major orthogonal
/// eigenvectors of `tridiag(d, e[..m-1])`.
fn dc_recurse<const N: usize>(
    d: &mut [F<N>],
    e: &mut [F<N>],
    z: &mut [F<N>],
    m: usize,
) -> Result<(), ()> {
    if m <= DC_LEAF {
        identity(z, m);
        let mut e_loc = vec![F::zero(); m];
        if m > 1 {
            e_loc[..m - 1].copy_from_slice(&e[..m - 1]);
        }
        eigen::tridiagonal_ql(d, &mut e_loc, z, m).map_err(|_| ())?;
        if !d[..m].iter().all(|v| v.is_finite()) {
            return Err(());
        }
        // Sort leaf eigenvalues ascending and permute columns of z accordingly.
        let mut perm: Vec<usize> = (0..m).collect();
        perm.sort_by(|&a, &b| {
            d[a].partial_cmp(&d[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let d_old = d[..m].to_vec();
        let z_old = z[..m * m].to_vec();
        for (new_col, &old_col) in perm.iter().enumerate() {
            d[new_col] = d_old[old_col];
            z[new_col * m..(new_col + 1) * m]
                .copy_from_slice(&z_old[old_col * m..(old_col + 1) * m]);
        }
        return Ok(());
    }

    let m1 = m / 2;
    let m2 = m - m1;
    let rho_raw = e[m1 - 1];

    let mut d1 = d[..m1].to_vec();
    let mut e1 = vec![F::zero(); m1];
    if m1 > 1 {
        e1[..m1 - 1].copy_from_slice(&e[..m1 - 1]);
    }
    let mut d2 = d[m1..m].to_vec();
    let mut e2 = vec![F::zero(); m2];
    if m2 > 1 {
        e2[..m2 - 1].copy_from_slice(&e[m1..m - 1]);
    }

    let rho_abs = rho_raw.abs();
    let neg_rho = rho_raw < F::zero();
    if rho_abs != F::zero() {
        d1[m1 - 1] -= rho_abs;
        d2[0] -= rho_abs;
    }

    let mut q1 = vec![F::zero(); m1 * m1];
    let mut q2 = vec![F::zero(); m2 * m2];
    dc_recurse(&mut d1, &mut e1, &mut q1, m1)?;
    dc_recurse(&mut d2, &mut e2, &mut q2, m2)?;

    if rho_abs == F::zero() {
        // Disconnected blocks: merge-sort eigenvalues and place block-diagonal eigenvectors.
        for x in &mut z[..m * m] {
            *x = F::zero();
        }
        let (mut i1, mut i2, mut out) = (0usize, 0usize, 0usize);
        while i1 < m1 && i2 < m2 {
            if d1[i1] <= d2[i2] {
                d[out] = d1[i1];
                z[out * m..out * m + m1].copy_from_slice(&q1[i1 * m1..(i1 + 1) * m1]);
                i1 += 1;
            } else {
                d[out] = d2[i2];
                z[out * m + m1..(out + 1) * m].copy_from_slice(&q2[i2 * m2..(i2 + 1) * m2]);
                i2 += 1;
            }
            out += 1;
        }
        while i1 < m1 {
            d[out] = d1[i1];
            z[out * m..out * m + m1].copy_from_slice(&q1[i1 * m1..(i1 + 1) * m1]);
            i1 += 1;
            out += 1;
        }
        while i2 < m2 {
            d[out] = d2[i2];
            z[out * m + m1..(out + 1) * m].copy_from_slice(&q2[i2 * m2..(i2 + 1) * m2]);
            i2 += 1;
            out += 1;
        }
        return Ok(());
    }

    // Build combined sorted (d_all, v_all, mask) from (d1, Q1) and (d2, Q2).
    // Rank-1 vector in eigenbasis: v = [Q1[m1-1, :]; +/- Q2[0, :]].
    let mut d_all = Vec::with_capacity(m);
    let mut v_all = Vec::with_capacity(m);
    let mut q_comb = vec![F::zero(); m * m];
    let mut mask = Vec::with_capacity(m); // 1 = top only, 2 = bottom only, 3 = mixed

    let (mut i1, mut i2) = (0usize, 0usize);
    for col in 0..m {
        let take_left = if i1 < m1 && i2 < m2 {
            d1[i1] <= d2[i2]
        } else {
            i1 < m1
        };
        if take_left {
            d_all.push(d1[i1]);
            v_all.push(q1[(m1 - 1) + i1 * m1]);
            q_comb[col * m..col * m + m1].copy_from_slice(&q1[i1 * m1..(i1 + 1) * m1]);
            mask.push(1u8);
            i1 += 1;
        } else {
            d_all.push(d2[i2]);
            let v_val = q2[i2 * m2];
            v_all.push(if neg_rho { -v_val } else { v_val });
            q_comb[col * m + m1..(col + 1) * m].copy_from_slice(&q2[i2 * m2..(i2 + 1) * m2]);
            mask.push(2u8);
            i2 += 1;
        }
    }

    // Scale problem by `scale = max(|d_all|, rho_abs * ||v||_2^2)` for scale-invariant deflation.
    let v_norm_sq = F::dot_slices(&v_all, &v_all);
    if !v_norm_sq.is_finite() || v_norm_sq == F::zero() {
        d[..m].copy_from_slice(&d_all);
        z[..m * m].copy_from_slice(&q_comb);
        return Ok(());
    }
    let v_norm = v_norm_sq.sqrt();
    let inv_v_norm = v_norm.recip();
    for vi in &mut v_all {
        *vi *= inv_v_norm;
    }
    let rho_eff = rho_abs * v_norm_sq;

    let mut scale = rho_eff.abs();
    for &di in &d_all {
        let a = di.abs();
        if a > scale {
            scale = a;
        }
    }
    if !scale.is_finite() || scale == F::zero() {
        d[..m].copy_from_slice(&d_all);
        z[..m * m].copy_from_slice(&q_comb);
        return Ok(());
    }
    let inv_scale = scale.recip();
    let d_s: Vec<F<N>> = d_all.iter().map(|&x| x * inv_scale).collect();
    let rho_s = rho_eff * inv_scale;

    // Exact LAPACK `dlaed2` deflation at working precision.
    let eps = F::<N>::epsilon();
    let eight = F::from_f64(8.0).unwrap();
    let tol = eight * eps; // d_s and rho_s are already scaled to <= 1.

    let mut deflated = vec![false; m];
    let mut prev_active: Option<usize> = None;
    for j in 0..m {
        if (rho_s * v_all[j].abs()) <= tol {
            deflated[j] = true;
            continue;
        }
        if let Some(p) = prev_active {
            if (d_s[j] - d_s[p]).abs() <= tol {
                // Deflate column `p` into column `j` via Givens rotation zeroing `v_all[p]`.
                let vp = v_all[p];
                let vj = v_all[j];
                let r = hypot(vp, vj);
                if r == F::zero() || !r.is_finite() {
                    return Err(());
                }
                let c = vj / r;
                let s = -vp / r;
                v_all[p] = F::zero();
                v_all[j] = r;
                deflated[p] = true;
                let (left_slice, right_slice) = q_comb.split_at_mut(j * m);
                let col_p = &mut left_slice[p * m..(p + 1) * m];
                let col_j = &mut right_slice[..m];
                let neg_s = -s;
                for row in 0..m {
                    let qp = col_p[row];
                    let qj = col_j[row];
                    col_p[row] = c.mul_add(qp, s * qj);
                    col_j[row] = neg_s.mul_add(qp, c * qj);
                }
                let combined_mask = mask[p] | mask[j];
                mask[p] = combined_mask;
                mask[j] = combined_mask;
                prev_active = Some(j);
                continue;
            }
        }
        prev_active = Some(j);
    }

    // Collect active and deflated column indices.
    let mut act_idx: Vec<usize> = Vec::with_capacity(m);
    let mut def_idx: Vec<usize> = Vec::with_capacity(m);
    for j in 0..m {
        if deflated[j] {
            def_idx.push(j);
        } else {
            act_idx.push(j);
        }
    }

    let r = act_idx.len();
    if r == 0 {
        d[..m].copy_from_slice(&d_all);
        z[..m * m].copy_from_slice(&q_comb);
        return Ok(());
    }

    // Active problem in ascending order of d_act: D_act + rho_s * z_act * z_act^T.
    let d_act: Vec<F<N>> = act_idx.iter().map(|&j| d_s[j]).collect();
    let d_f64: Vec<f64> = d_act
        .iter()
        .map(|v| v.to_f64().unwrap_or(f64::NAN))
        .collect();
    let z_act: Vec<F<N>> = act_idx.iter().map(|&j| v_all[j]).collect();
    let z2_act: Vec<F<N>> = z_act.iter().map(|&v| v * v).collect();
    let z2_f64: Vec<f64> = z2_act
        .iter()
        .map(|v| v.to_f64().unwrap_or(0.0))
        .collect();
    let z2_m2: Vec<F<2>> = if N >= 4 {
        z2_act.iter().map(|v| v.to_precision::<2>()).collect()
    } else {
        Vec::new()
    };
    let z2_m4: Vec<F<4>> = if N >= 8 {
        z2_act.iter().map(|v| v.to_precision::<4>()).collect()
    } else {
        Vec::new()
    };
    let z2_m8: Vec<F<8>> = if N >= 12 {
        z2_act.iter().map(|v| v.to_precision::<8>()).collect()
    } else {
        Vec::new()
    };
    let rho_f64 = rho_s.to_f64().unwrap_or(0.0);

    // Partition active columns into [top-only (1), mixed (3), bottom-only (2)]
    // up front so `solve_secular_root` can stash final `1 / (d_j - λ_k)` directly
    // into `u_mat`'s column `k` in `order_act` row order, avoiding a second
    // O(r^2) `batch_recip` pass during eigenvector assembly.
    let mut order_act: Vec<usize> = Vec::with_capacity(r);
    let mut c1 = 0usize;
    let mut c12 = 0usize;
    for (pos, &col) in act_idx.iter().enumerate() {
        if mask[col] == 1 {
            order_act.push(pos);
            c1 += 1;
        }
    }
    for (pos, &col) in act_idx.iter().enumerate() {
        if mask[col] == 3 {
            order_act.push(pos);
            c12 += 1;
        }
    }
    for (pos, &col) in act_idx.iter().enumerate() {
        if mask[col] == 2 {
            order_act.push(pos);
        }
    }
    let c2 = r - c1 - c12;
    let n_top = c1 + c12;
    let n_bot = c12 + c2;

    // Solve all `r` secular roots with shifted origin, staged precision-lifted
    // warm-start, Montgomery batch inversion, lazy derivative evaluation, and
    // exact IFMA dot_slices.
    let mut u_mat = vec![F::zero(); r * r];
    let parts = inner_tasks::<N>(12 * r * r, r);
    let root_results: Vec<Result<(usize, F<N>, F<N>, bool), ()>> = if parts > 1 && r >= 32 {
        u_mat
            .par_chunks_exact_mut(r)
            .with_min_len(r.div_ceil(parts))
            .enumerate()
            .map(|(k, u_col)| {
                let mut sc = SecularScratch::new(r);
                let (orig, tau, cached_invs) = solve_secular_root(
                    &d_act, &d_f64, &z2_act, &z2_f64, &z2_m2, &z2_m4, &z2_m8, rho_s, rho_f64, k, eps,
                    &order_act, u_col, &mut sc,
                )?;
                let lam = d_act[orig] + tau;
                if !lam.is_finite() {
                    return Err(());
                }
                Ok((orig, tau, lam, cached_invs))
            })
            .collect()
    } else {
        let mut sc = SecularScratch::new(r);
        u_mat
            .chunks_exact_mut(r)
            .enumerate()
            .map(|(k, u_col)| {
                let (orig, tau, cached_invs) = solve_secular_root(
                    &d_act, &d_f64, &z2_act, &z2_f64, &z2_m2, &z2_m4, &z2_m8, rho_s, rho_f64, k, eps,
                    &order_act, u_col, &mut sc,
                )?;
                let lam = d_act[orig] + tau;
                if !lam.is_finite() {
                    return Err(());
                }
                Ok((orig, tau, lam, cached_invs))
            })
            .collect()
    };

    let mut origins: Vec<usize> = Vec::with_capacity(r);
    let mut taus: Vec<F<N>> = Vec::with_capacity(r);
    let mut lam_s: Vec<F<N>> = Vec::with_capacity(r);
    let mut cached_inv_flags: Vec<bool> = Vec::with_capacity(r);
    for item in root_results {
        let (orig, tau, lam, cached_invs) = item?;
        origins.push(orig);
        taus.push(tau);
        lam_s.push(lam);
        cached_inv_flags.push(cached_invs);
    }

    // Exact cancellation-free `d_act[i] - lambda_k`.
    let diff_dk = |i: usize, k: usize| -> F<N> {
        let o = origins[k];
        if i == o {
            -taus[k]
        } else {
            (d_act[i] - d_act[o]) - taus[k]
        }
    };

    // Gu-Eisenstat modified weights `z_hat[i]` using a single MPFR division per
    // row `i` (falling back to per-term ratio only if products ever overflow).
    let compute_z_hat = |i: usize| -> Result<F<N>, ()> {
        let mut num_prod = -diff_dk(i, i);
        if !(num_prod > F::zero() && num_prod.is_finite()) {
            return Err(());
        }
        let mut den_prod = F::one();
        for k in 0..r {
            if k == i {
                continue;
            }
            let num = -diff_dk(i, k);
            let den = d_act[k] - d_act[i];
            if (num < F::zero()) != (den < F::zero()) || den == F::zero() {
                return Err(());
            }
            num_prod *= num.abs();
            den_prod *= den.abs();
        }
        let prod = if num_prod.is_finite() && den_prod.is_finite() && den_prod > F::zero() {
            let ratio = num_prod / den_prod;
            if ratio > F::zero() && ratio.is_finite() {
                Some(ratio)
            } else {
                None
            }
        } else {
            None
        };
        let prod = match prod {
            Some(v) => v,
            None => {
                let mut acc = -diff_dk(i, i);
                for k in 0..r {
                    if k == i {
                        continue;
                    }
                    let ratio = (-diff_dk(i, k)) / (d_act[k] - d_act[i]);
                    if !(ratio > F::zero() && ratio.is_finite()) {
                        return Err(());
                    }
                    acc *= ratio;
                }
                acc
            }
        };
        let mag = prod.sqrt();
        if !mag.is_finite() {
            return Err(());
        }
        Ok(if z_act[i] < F::zero() { -mag } else { mag })
    };

    // Fast path when all columns cached `1 / (d_j - λ_k)` in `u_mat`:
    // accumulate `prod_k |u_mat[row_out + k*r]|` in unit-stride column order
    // (eliminating all `2*r^2` subtractions in `diff_dk`) and `prod_{k!=i} |d_k - d_i|`
    // over the upper triangle only (halving `d_k - d_i` subtractions).
    let mut z_hat_ord: Vec<F<N>> = Vec::new();
    if parts <= 1 && cached_inv_flags.iter().all(|&f| f) {
        let mut inv_u_prod = vec![F::one(); r];
        let mut fast_ok = true;
        'cols: for (k, u_col) in u_mat.chunks_exact(r).enumerate() {
            for row_out in 0..r {
                let pos = order_act[row_out];
                let u = u_col[row_out];
                if (u < F::zero()) != (k >= pos) || u == F::zero() || !u.is_finite() {
                    fast_ok = false;
                    break 'cols;
                }
                inv_u_prod[row_out] *= u.abs();
            }
        }
        if fast_ok {
            let mut den_prod = vec![F::one(); r];
            'pairs: for i in 0..r {
                let di = d_act[i];
                let mut dp_i = den_prod[i];
                for k in (i + 1)..r {
                    let d_ik = d_act[k] - di;
                    if !(d_ik > F::zero() && d_ik.is_finite()) {
                        fast_ok = false;
                        break 'pairs;
                    }
                    dp_i *= d_ik;
                    den_prod[k] *= d_ik;
                }
                den_prod[i] = dp_i;
            }
            if fast_ok {
                z_hat_ord.reserve(r);
                for (row_out, &pos) in order_act.iter().enumerate() {
                    let prod_inv = inv_u_prod[row_out] * den_prod[pos];
                    if !(prod_inv > F::zero() && prod_inv.is_finite()) {
                        fast_ok = false;
                        break;
                    }
                    let mag = prod_inv.recip().sqrt();
                    if !mag.is_finite() {
                        fast_ok = false;
                        break;
                    }
                    z_hat_ord.push(if z_act[pos] < F::zero() { -mag } else { mag });
                }
                if !fast_ok {
                    z_hat_ord.clear();
                }
            }
        }
    }
    if z_hat_ord.is_empty() {
        let z_hat_res: Vec<Result<F<N>, ()>> = if parts > 1 && r >= 32 {
            (0..r)
                .into_par_iter()
                .with_min_len(r.div_ceil(parts))
                .map(compute_z_hat)
                .collect()
        } else {
            (0..r).map(compute_z_hat).collect()
        };
        let mut z_hat: Vec<F<N>> = Vec::with_capacity(r);
        for v in z_hat_res {
            z_hat.push(v?);
        }
        z_hat_ord = order_act.iter().map(|&pos| z_hat[pos]).collect();
    }

    // Finish eigenvector matrix U (r × r, column-major): reuse cached
    // `1 / (d_j - λ_k)` stashed in `u_mat` by `solve_secular_root` when
    // available, falling back to Montgomery batch inversion only for rare
    // non-residual exits.
    let build_u_col = |k: usize, u_col: &mut [F<N>], denoms: &mut Vec<F<N>>, prefix: &mut Vec<F<N>>, invs: &mut Vec<F<N>>| -> Result<(), ()> {
        if cached_inv_flags[k] {
            for (u, &zh) in u_col.iter_mut().zip(&z_hat_ord) {
                *u *= zh;
            }
        } else {
            if denoms.len() != r {
                denoms.resize(r, F::zero());
                prefix.resize(r, F::zero());
                invs.resize(r, F::zero());
            }
            for (row_out, &pos) in order_act.iter().enumerate() {
                let denom = diff_dk(pos, k);
                if denom == F::zero() || !denom.is_finite() {
                    return Err(());
                }
                denoms[row_out] = denom;
            }
            let ok_batch = batch_recip(denoms, prefix, invs);
            if ok_batch {
                for row_out in 0..r {
                    u_col[row_out] = z_hat_ord[row_out] * invs[row_out];
                }
            } else {
                for row_out in 0..r {
                    u_col[row_out] = z_hat_ord[row_out] / denoms[row_out];
                }
            }
        }
        let norm_sq = F::dot_slices(u_col, u_col);
        let inv_nrm = norm_sq.sqrt().recip();
        if !inv_nrm.is_finite() {
            return Err(());
        }
        for v in u_col.iter_mut() {
            *v *= inv_nrm;
        }
        Ok(())
    };

    if parts > 1 && r >= 32 {
        u_mat
            .par_chunks_exact_mut(r)
            .with_min_len(r.div_ceil(parts))
            .enumerate()
            .try_for_each(|(k, u_col)| {
                let mut denoms = Vec::new();
                let mut prefix = Vec::new();
                let mut invs = Vec::new();
                build_u_col(k, u_col, &mut denoms, &mut prefix, &mut invs)
            })?;
    } else {
        let mut denoms = Vec::new();
        let mut prefix = Vec::new();
        let mut invs = Vec::new();
        for (k, u_col) in u_mat.chunks_exact_mut(r).enumerate() {
            build_u_col(k, u_col, &mut denoms, &mut prefix, &mut invs)?;
        }
    }

    // Merge active eigenvectors into compact `z_top` (m1 × r, ldc = m1) and
    // `z_bot` (m2 × r, ldc = m2) so RNS-BLAS `xgemm` reconstructs directly
    // without allocating a temporary `product` buffer or running `axpby`.
    let mut z_top = if n_top > 0 {
        let mut q_top = vec![F::zero(); m1 * n_top];
        for (j, &pos) in order_act[..n_top].iter().enumerate() {
            let col = act_idx[pos];
            q_top[j * m1..(j + 1) * m1].copy_from_slice(&q_comb[col * m..col * m + m1]);
        }
        let mut out_top = vec![F::zero(); m1 * r];
        F::xgemm(
            b'N',
            b'N',
            m1 as i32,
            r as i32,
            n_top as i32,
            F::one(),
            &q_top,
            m1 as i32,
            &u_mat,
            r as i32,
            F::zero(),
            &mut out_top,
            m1 as i32,
        );
        out_top
    } else {
        Vec::new()
    };
    let mut z_bot = if n_bot > 0 {
        let mut q_bot = vec![F::zero(); m2 * n_bot];
        for (j, &pos) in order_act[c1..r].iter().enumerate() {
            let col = act_idx[pos];
            q_bot[j * m2..(j + 1) * m2].copy_from_slice(&q_comb[col * m + m1..(col + 1) * m]);
        }
        let mut out_bot = vec![F::zero(); m2 * r];
        F::xgemm(
            b'N',
            b'N',
            m2 as i32,
            r as i32,
            n_bot as i32,
            F::one(),
            &q_bot,
            m2 as i32,
            &u_mat[c1..],
            r as i32,
            F::zero(),
            &mut out_bot,
            m2 as i32,
        );
        out_bot
    } else {
        Vec::new()
    };
    let _ = (&mut z_top, &mut z_bot);

    // Merge-sort active eigenvalues (rescaled by `scale`) and deflated eigenvalues.
    let lam_unscaled: Vec<F<N>> = lam_s.iter().map(|&l| l * scale).collect();
    let write_active_col = |dst: &mut [F<N>], ia: usize| {
        if n_top > 0 {
            dst[..m1].copy_from_slice(&z_top[ia * m1..(ia + 1) * m1]);
        } else {
            dst[..m1].fill(F::zero());
        }
        if n_bot > 0 {
            dst[m1..m].copy_from_slice(&z_bot[ia * m2..(ia + 1) * m2]);
        } else {
            dst[m1..m].fill(F::zero());
        }
    };
    let (mut ia, mut id, mut out) = (0usize, 0usize, 0usize);
    while ia < r && id < def_idx.len() {
        if lam_unscaled[ia] <= d_all[def_idx[id]] {
            d[out] = lam_unscaled[ia];
            write_active_col(&mut z[out * m..(out + 1) * m], ia);
            ia += 1;
        } else {
            let col = def_idx[id];
            d[out] = d_all[col];
            z[out * m..(out + 1) * m].copy_from_slice(&q_comb[col * m..(col + 1) * m]);
            id += 1;
        }
        out += 1;
    }
    while ia < r {
        d[out] = lam_unscaled[ia];
        write_active_col(&mut z[out * m..(out + 1) * m], ia);
        ia += 1;
        out += 1;
    }
    while id < def_idx.len() {
        let col = def_idx[id];
        d[out] = d_all[col];
        z[out * m..(out + 1) * m].copy_from_slice(&q_comb[col * m..(col + 1) * m]);
        id += 1;
        out += 1;
    }
    Ok(())
}

/// Reusable scratch buffers for `solve_secular_root` (zero per-root allocations).
struct SecularScratch<const N: usize> {
    delta: Vec<F<N>>,
    delta_f64: Vec<f64>,
    denoms: Vec<F<N>>,
    prefix: Vec<F<N>>,
    invs: Vec<F<N>>,
    invs2: Vec<F<N>>,
    low2_delta: Vec<F<2>>,
    low2_denoms: Vec<F<2>>,
    low2_prefix: Vec<F<2>>,
    low2_invs: Vec<F<2>>,
    low2_invs2: Vec<F<2>>,
    low4_delta: Vec<F<4>>,
    low4_denoms: Vec<F<4>>,
    low4_prefix: Vec<F<4>>,
    low4_invs: Vec<F<4>>,
    low4_invs2: Vec<F<4>>,
    low8_delta: Vec<F<8>>,
    low8_denoms: Vec<F<8>>,
    low8_prefix: Vec<F<8>>,
    low8_invs: Vec<F<8>>,
    low8_invs2: Vec<F<8>>,
}

impl<const N: usize> SecularScratch<N> {
    fn new(r: usize) -> Self {
        let r2 = if N >= 4 { r } else { 0 };
        let r4 = if N >= 8 { r } else { 0 };
        let r8 = if N >= 12 { r } else { 0 };
        Self {
            delta: vec![F::zero(); r],
            delta_f64: vec![0.0; r],
            denoms: vec![F::zero(); r],
            prefix: vec![F::zero(); r],
            invs: vec![F::zero(); r],
            invs2: vec![F::zero(); r],
            low2_delta: vec![F::zero(); r2],
            low2_denoms: vec![F::zero(); r2],
            low2_prefix: vec![F::zero(); r2],
            low2_invs: vec![F::zero(); r2],
            low2_invs2: vec![F::zero(); r2],
            low4_delta: vec![F::zero(); r4],
            low4_denoms: vec![F::zero(); r4],
            low4_prefix: vec![F::zero(); r4],
            low4_invs: vec![F::zero(); r4],
            low4_invs2: vec![F::zero(); r4],
            low8_delta: vec![F::zero(); r8],
            low8_denoms: vec![F::zero(); r8],
            low8_prefix: vec![F::zero(); r8],
            low8_invs: vec![F::zero(); r8],
            low8_invs2: vec![F::zero(); r8],
        }
    }
}

/// Evaluate secular derivative `dpsi = rho * sum_{j<=k} z2[j] * inv[j]^2` and
/// `dphi = rho * sum_{j>k} z2[j] * inv[j]^2` at half-precision `H < N`.
/// Safe when `tau` is already accurate to `>= H` limbs so `f(tau) = O(2^{-64H})`,
/// yielding a rational step `eta` accurate to full `N` limbs; the caller always
/// certifies the resulting root at full working precision `N`.
#[inline]
fn half_prec_deriv_pair<const N: usize, const H: usize>(
    invs: &[F<N>],
    z2_h: &[F<H>],
    rho_h: F<H>,
    k: usize,
    h_invs2: &mut [F<H>],
) -> Option<(F<N>, F<N>)> {
    let r = invs.len();
    for j in 0..r {
        let v = invs[j].to_precision::<H>();
        h_invs2[j] = v.sqr();
    }
    let dpsi_h = rho_h * F::<H>::dot_slices(&z2_h[..=k], &h_invs2[..=k]);
    let dphi_h = rho_h * F::<H>::dot_slices(&z2_h[k + 1..r], &h_invs2[k + 1..r]);
    if dpsi_h.is_finite() && dphi_h.is_finite() {
        Some((dpsi_h.to_precision::<N>(), dphi_h.to_precision::<N>()))
    } else {
        None
    }
}

#[inline]
fn half_prec_deriv_outer<const N: usize, const H: usize>(
    invs: &[F<N>],
    z2_h: &[F<H>],
    rho_h: F<H>,
    h_invs2: &mut [F<H>],
) -> Option<F<N>> {
    let r = invs.len();
    for j in 0..r {
        let v = invs[j].to_precision::<H>();
        h_invs2[j] = v.sqr();
    }
    let dpsi_h = rho_h * F::<H>::dot_slices(z2_h, h_invs2);
    if dpsi_h.is_finite() {
        Some(dpsi_h.to_precision::<N>())
    } else {
        None
    }
}

/// Precision-lifted safeguarded cubic rational warm-start at limb width `M < N`.
/// Strictly an initial guess inside `(lo, hi)`; the caller always runs the full
/// working-precision solver and residual certification afterwards.
#[allow(clippy::too_many_arguments)]
fn warm_start_mp<const M: usize, const H: usize>(
    delta: &[F<M>],
    z2: &[F<M>],
    z2_h: Option<&[F<H>]>,
    rho: F<M>,
    k: usize,
    mut lo: F<M>,
    mut hi: F<M>,
    mut tau: F<M>,
    iters: usize,
    denoms: &mut [F<M>],
    prefix: &mut [F<M>],
    invs: &mut [F<M>],
    invs2: &mut [F<M>],
    h_invs2: &mut [F<H>],
) -> Option<F<M>> {
    let r = delta.len();
    if !(lo < hi && tau > lo && tau < hi && rho > F::zero() && rho.is_finite()) {
        return None;
    }
    let two = F::<M>::one() + F::<M>::one();
    let four = two + two;
    let half = two.recip();
    for _ in 0..iters {
        if M <= 16 {
            for j in 0..r {
                let d = delta[j] - tau;
                if d == F::zero() || !d.is_finite() {
                    return None;
                }
                let inv = d.recip();
                if !inv.is_finite() {
                    return None;
                }
                invs[j] = inv;
            }
        } else {
            for j in 0..r {
                let d = delta[j] - tau;
                if d == F::zero() || !d.is_finite() {
                    return None;
                }
                denoms[j] = d;
            }
            if !batch_recip(denoms, prefix, invs) {
                return None;
            }
        }
        if k + 1 == r {
            let psi = rho * F::dot_slices(z2, invs);
            let dpsi = if let Some(zh) = z2_h {
                half_prec_deriv_outer::<M, H>(invs, zh, rho.to_precision::<H>(), h_invs2)
                    .unwrap_or_else(|| {
                        for j in 0..r {
                            invs2[j] = invs[j].sqr();
                        }
                        rho * F::dot_slices(z2, invs2)
                    })
            } else {
                for j in 0..r {
                    invs2[j] = invs[j].sqr();
                }
                rho * F::dot_slices(z2, invs2)
            };
            let fval = F::one() + psi;
            if !fval.is_finite() || !dpsi.is_finite() {
                return None;
            }
            if fval < F::zero() {
                lo = tau;
            } else {
                hi = tau;
            }
            let d0 = -tau;
            let w = fval - d0 * dpsi;
            let next = if w != F::zero() && w.is_finite() {
                tau + (d0 * fval) / w
            } else {
                (lo + hi) * half
            };
            if !(next > lo && next < hi) || !next.is_finite() {
                return Some(tau);
            }
            tau = next;
        } else {
            let psi = rho * F::dot_slices(&z2[..=k], &invs[..=k]);
            let phi = rho * F::dot_slices(&z2[k + 1..r], &invs[k + 1..r]);
            let (dpsi, dphi) = if let Some(zh) = z2_h {
                half_prec_deriv_pair::<M, H>(invs, zh, rho.to_precision::<H>(), k, h_invs2)
                    .unwrap_or_else(|| {
                        for j in 0..r {
                            invs2[j] = invs[j].sqr();
                        }
                        (
                            rho * F::dot_slices(&z2[..=k], &invs2[..=k]),
                            rho * F::dot_slices(&z2[k + 1..r], &invs2[k + 1..r]),
                        )
                    })
            } else {
                for j in 0..r {
                    invs2[j] = invs[j].sqr();
                }
                (
                    rho * F::dot_slices(&z2[..=k], &invs2[..=k]),
                    rho * F::dot_slices(&z2[k + 1..r], &invs2[k + 1..r]),
                )
            };
            let fval = F::one() + psi + phi;
            let dfval = dpsi + dphi;
            if !fval.is_finite() || !dfval.is_finite() {
                return None;
            }
            if fval < F::zero() {
                lo = tau;
            } else {
                hi = tau;
            }
            let d0 = delta[k] - tau;
            let d1 = delta[k + 1] - tau;
            let a_c = fval - d0 * dpsi - d1 * dphi;
            let b_c = fval * (d0 + d1) - (d0 * d1) * dfval;
            let c_c = (d0 * d1) * fval;
            let disc = b_c.mul_add(b_c, -(four * a_c * c_c));
            let eta = if disc >= F::zero() && disc.is_finite() {
                let sdisc = disc.sqrt();
                if b_c >= F::zero() {
                    let den = b_c + sdisc;
                    if den != F::zero() {
                        (two * c_c) / den
                    } else {
                        -fval / dfval
                    }
                } else if a_c != F::zero() {
                    (b_c - sdisc) / (two * a_c)
                } else {
                    -fval / dfval
                }
            } else {
                -fval / dfval
            };
            let next = tau + eta;
            if !(next > lo && next < hi) || !next.is_finite() {
                return Some(tau);
            }
            tau = next;
        }
    }
    Some(tau)
}

/// Fast `f64` warm-start for an interior or outermost secular root in shifted
/// coordinates `tau in (lo, hi)`. Returns `Some(tau)` accurate to ~50 bits so
/// the subsequent MPFR cubic rational solver finishes in 2–3 iterations.
fn warm_start_f64(
    delta: &[f64],
    z2: &[f64],
    rho: f64,
    k: usize,
    mut lo: f64,
    mut hi: f64,
) -> Option<f64> {
    let r = delta.len();
    if !(lo < hi && lo.is_finite() && hi.is_finite() && rho > 0.0 && rho.is_finite()) {
        return None;
    }
    let mut tau = 0.5 * (lo + hi);
    if k + 1 == r {
        for _ in 0..16 {
            let mut psi = 0.0f64;
            let mut dpsi = 0.0f64;
            for j in 0..r {
                let denom = delta[j] - tau;
                if denom == 0.0 || !denom.is_finite() {
                    return None;
                }
                let inv = 1.0 / denom;
                let term = z2[j] * inv;
                psi += term;
                dpsi += term * inv;
            }
            psi *= rho;
            dpsi *= rho;
            let fval = 1.0 + psi;
            if !fval.is_finite() || !dpsi.is_finite() {
                return None;
            }
            if fval < 0.0 {
                lo = tau;
            } else {
                hi = tau;
            }
            if fval.abs() <= 1e-15 * (1.0 + psi.abs()) || (hi - lo) <= 1e-15 * (lo.abs() + hi.abs()) {
                return Some(tau);
            }
            let d0 = -tau;
            let w = fval - d0 * dpsi;
            let mut next = if w != 0.0 && w.is_finite() {
                tau + (d0 * fval) / w
            } else {
                0.5 * (lo + hi)
            };
            if !(next > lo && next < hi) || !next.is_finite() {
                next = 0.5 * (lo + hi);
            }
            tau = next;
        }
        return Some(tau);
    }

    for _ in 0..16 {
        let mut psi = 0.0f64;
        let mut dpsi = 0.0f64;
        for j in 0..=k {
            let denom = delta[j] - tau;
            if denom == 0.0 || !denom.is_finite() {
                return None;
            }
            let inv = 1.0 / denom;
            let term = z2[j] * inv;
            psi += term;
            dpsi += term * inv;
        }
        let mut phi = 0.0f64;
        let mut dphi = 0.0f64;
        for j in (k + 1)..r {
            let denom = delta[j] - tau;
            if denom == 0.0 || !denom.is_finite() {
                return None;
            }
            let inv = 1.0 / denom;
            let term = z2[j] * inv;
            phi += term;
            dphi += term * inv;
        }
        psi *= rho;
        dpsi *= rho;
        phi *= rho;
        dphi *= rho;
        let fval = 1.0 + psi + phi;
        let dfval = dpsi + dphi;
        if !fval.is_finite() || !dfval.is_finite() {
            return None;
        }
        if fval < 0.0 {
            lo = tau;
        } else {
            hi = tau;
        }
        if fval.abs() <= 1e-15 * (1.0 + psi.abs() + phi.abs())
            || (hi - lo) <= 1e-15 * (lo.abs() + hi.abs())
        {
            return Some(tau);
        }
        let d0 = delta[k] - tau;
        let d1 = delta[k + 1] - tau;
        let a_c = fval - d0 * dpsi - d1 * dphi;
        let b_c = fval * (d0 + d1) - (d0 * d1) * dfval;
        let c_c = (d0 * d1) * fval;
        let disc = b_c * b_c - 4.0 * a_c * c_c;
        let eta = if disc >= 0.0 && disc.is_finite() {
            let sdisc = disc.sqrt();
            if b_c >= 0.0 {
                let den = b_c + sdisc;
                if den != 0.0 {
                    (2.0 * c_c) / den
                } else {
                    -fval / dfval
                }
            } else if a_c != 0.0 {
                (b_c - sdisc) / (2.0 * a_c)
            } else {
                -fval / dfval
            }
        } else {
            -fval / dfval
        };
        let mut next = tau + eta;
        if !(next > lo && next < hi) || !next.is_finite() {
            next = 0.5 * (lo + hi);
        }
        tau = next;
    }
    Some(tau)
}

/// Solve the `k`-th root of `f(λ) = 1 + rho * sum_j z2[j] / (d[j] - λ) = 0`
/// using shifted coordinates `λ = d[orig] + tau`, `f64` warm-start, Montgomery
/// batch inversion, and safeguarded rational interpolation.
#[allow(clippy::too_many_arguments)]
fn solve_secular_root<const N: usize>(
    d: &[F<N>],
    d_f64: &[f64],
    z2: &[F<N>],
    z2_f64: &[f64],
    z2_m2: &[F<2>],
    z2_m4: &[F<4>],
    z2_m8: &[F<8>],
    rho: F<N>,
    rho_f64: f64,
    k: usize,
    eps: F<N>,
    order_act: &[usize],
    u_col: &mut [F<N>],
    sc: &mut SecularScratch<N>,
) -> Result<(usize, F<N>, bool), ()> {
    let r = d.len();
    let two = F::one() + F::one();
    let four = two + two;
    let half = two.recip();
    let max_iter = 64 + 8 * N;

    if k + 1 == r {
        // Outermost root: λ in (d[r-1], d[r-1] + rho], origin = d[r-1], tau in (0, rho].
        let orig = r - 1;
        for j in 0..r {
            let dj = d[j] - d[orig];
            sc.delta[j] = dj;
            sc.delta_f64[j] = dj.to_f64().unwrap_or(f64::NAN);
        }
        let mut lo = F::zero();
        let mut hi = rho;
        let mut tau = warm_start_f64(&sc.delta_f64, z2_f64, rho_f64, k, 0.0, rho_f64)
            .and_then(F::from_f64)
            .filter(|&t| t > lo && t < hi && t.is_finite())
            .unwrap_or(rho * half);
        let mut warm_lifted = false;
        if N >= 4 && !z2_m2.is_empty() {
            for j in 0..r {
                sc.low2_delta[j] = sc.delta[j].to_precision::<2>();
            }
            let mut empty_h: [F<2>; 0] = [];
            if let Some(t2) = warm_start_mp::<2, 2>(
                &sc.low2_delta,
                z2_m2,
                None,
                rho.to_precision::<2>(),
                k,
                lo.to_precision::<2>(),
                hi.to_precision::<2>(),
                tau.to_precision::<2>(),
                1,
                &mut sc.low2_denoms,
                &mut sc.low2_prefix,
                &mut sc.low2_invs,
                &mut sc.low2_invs2,
                &mut empty_h,
            ) {
                let lifted = t2.to_precision::<N>();
                if lifted > lo && lifted < hi && lifted.is_finite() {
                    tau = lifted;
                    if N == 4 {
                        warm_lifted = true;
                    }
                }
            }
        }
        if N >= 8 && !z2_m4.is_empty() {
            for j in 0..r {
                sc.low4_delta[j] = sc.delta[j].to_precision::<4>();
            }
            if let Some(t4) = warm_start_mp::<4, 2>(
                &sc.low4_delta,
                z2_m4,
                Some(z2_m2),
                rho.to_precision::<4>(),
                k,
                lo.to_precision::<4>(),
                hi.to_precision::<4>(),
                tau.to_precision::<4>(),
                1,
                &mut sc.low4_denoms,
                &mut sc.low4_prefix,
                &mut sc.low4_invs,
                &mut sc.low4_invs2,
                &mut sc.low2_invs2,
            ) {
                let lifted = t4.to_precision::<N>();
                if lifted > lo && lifted < hi && lifted.is_finite() {
                    tau = lifted;
                    if N == 8 {
                        warm_lifted = true;
                    }
                }
            }
        }
        if N >= 12 && !z2_m8.is_empty() {
            for j in 0..r {
                sc.low8_delta[j] = sc.delta[j].to_precision::<8>();
            }
            if let Some(t8) = warm_start_mp::<8, 4>(
                &sc.low8_delta,
                z2_m8,
                Some(z2_m4),
                rho.to_precision::<8>(),
                k,
                lo.to_precision::<8>(),
                hi.to_precision::<8>(),
                tau.to_precision::<8>(),
                1,
                &mut sc.low8_denoms,
                &mut sc.low8_prefix,
                &mut sc.low8_invs,
                &mut sc.low8_invs2,
                &mut sc.low4_invs2,
            ) {
                let lifted = t8.to_precision::<N>();
                if lifted > lo && lifted < hi && lifted.is_finite() {
                    tau = lifted;
                    warm_lifted = true;
                }
            }
        }

        for iter in 0..max_iter {
            if N <= 16 {
                for j in 0..r {
                    let denom = sc.delta[j] - tau;
                    if denom == F::zero() {
                        return Err(());
                    }
                    sc.invs[j] = denom.recip();
                }
            } else {
                for j in 0..r {
                    let denom = sc.delta[j] - tau;
                    if denom == F::zero() {
                        return Err(());
                    }
                    sc.denoms[j] = denom;
                }
                let ok_batch = batch_recip(&sc.denoms, &mut sc.prefix, &mut sc.invs);
                if !ok_batch {
                    for j in 0..r {
                        sc.invs[j] = sc.denoms[j].recip();
                    }
                }
            }
            let psi = rho * F::dot_slices(z2, &sc.invs);
            let fval = F::one() + psi;
            if !fval.is_finite() {
                return Err(());
            }
            if fval < F::zero() {
                lo = tau;
            } else {
                hi = tau;
            }
            if fval.abs() <= four * eps * (F::one() + psi.abs())
                || (hi - lo) <= two * eps * (lo.abs() + hi.abs())
            {
                for (row_out, &pos) in order_act.iter().enumerate() {
                    u_col[row_out] = sc.invs[pos];
                }
                return Ok((orig, tau, true));
            }
            let dpsi_half = if iter == 0 && warm_lifted {
                if N == 4 && !z2_m2.is_empty() {
                    half_prec_deriv_outer::<N, 2>(&sc.invs, z2_m2, rho.to_precision::<2>(), &mut sc.low2_invs2)
                } else if N == 8 && !z2_m4.is_empty() {
                    half_prec_deriv_outer::<N, 4>(&sc.invs, z2_m4, rho.to_precision::<4>(), &mut sc.low4_invs2)
                } else if N >= 12 && !z2_m8.is_empty() {
                    half_prec_deriv_outer::<N, 8>(&sc.invs, z2_m8, rho.to_precision::<8>(), &mut sc.low8_invs2)
                } else {
                    None
                }
            } else {
                None
            };
            let dpsi = match dpsi_half {
                Some(v) => v,
                None => {
                    for j in 0..r {
                        sc.invs2[j] = sc.invs[j].sqr();
                    }
                    rho * F::dot_slices(z2, &sc.invs2)
                }
            };
            if !dpsi.is_finite() {
                return Err(());
            }
            let d0 = -tau;
            let w = fval - d0 * dpsi;
            let mut next = if w != F::zero() && w.is_finite() {
                tau + (d0 * fval) / w
            } else {
                (lo + hi) * half
            };
            if !(next > lo && next < hi) || !next.is_finite() {
                next = (lo + hi) * half;
            }
            if (next - tau).abs() <= eps * tau.abs() {
                return Ok((orig, next, false));
            }
            tau = next;
        }
        return Ok((orig, (lo + hi) * half, false));
    }

    // Interior root: λ in (d[k], d[k+1]).
    // Certify the sign of `f(mid)` in f64 first; only fall back to MPFR when
    // `f(mid)` is near zero or ill-conditioned in f64.
    let gap = d[k + 1] - d[k];
    let f_mid_nonneg = {
        let mid_f64 = d_f64[k] + 0.5 * (d_f64[k + 1] - d_f64[k]);
        let mut s_f64 = 0.0f64;
        let mut abs_f64 = 0.0f64;
        let mut ok_f64 = mid_f64.is_finite()
            && mid_f64 > d_f64[k]
            && mid_f64 < d_f64[k + 1]
            && rho_f64.is_finite();
        if ok_f64 {
            for j in 0..r {
                let den = d_f64[j] - mid_f64;
                if den == 0.0 || !den.is_finite() {
                    ok_f64 = false;
                    break;
                }
                let term = z2_f64[j] / den;
                s_f64 += term;
                abs_f64 += term.abs();
            }
        }
        let val_f64 = 1.0 + rho_f64 * s_f64;
        let scale_f64 = 1.0 + rho_f64 * abs_f64;
        if ok_f64 && val_f64.is_finite() && scale_f64.is_finite() && val_f64.abs() > 1e-6 * scale_f64 {
            val_f64 >= 0.0
        } else {
            let mid = d[k] + gap * half;
            for j in 0..r {
                sc.denoms[j] = d[j] - mid;
            }
            let f_mid = if batch_recip(&sc.denoms, &mut sc.prefix, &mut sc.invs) {
                let mut s = F::zero();
                for j in 0..r {
                    s += z2[j] * sc.invs[j];
                }
                F::one() + rho * s
            } else {
                let mut s = F::one();
                for j in 0..r {
                    s += (rho * z2[j]) / sc.denoms[j];
                }
                s
            };
            f_mid >= F::zero()
        }
    };

    let (orig, mut lo, mut hi) = if f_mid_nonneg {
        (k, F::zero(), gap * half)
    } else {
        (k + 1, -(gap * half), F::zero())
    };
    for j in 0..r {
        let dj = d[j] - d[orig];
        sc.delta[j] = dj;
        sc.delta_f64[j] = dj.to_f64().unwrap_or(f64::NAN);
    }
    let lo_f64 = lo.to_f64().unwrap_or(f64::NAN);
    let hi_f64 = hi.to_f64().unwrap_or(f64::NAN);
    let mut tau = warm_start_f64(&sc.delta_f64, z2_f64, rho_f64, k, lo_f64, hi_f64)
        .and_then(F::from_f64)
        .filter(|&t| t > lo && t < hi && t.is_finite())
        .unwrap_or((lo + hi) * half);
    let mut warm_lifted = false;
    if N >= 4 && !z2_m2.is_empty() {
        for j in 0..r {
            sc.low2_delta[j] = sc.delta[j].to_precision::<2>();
        }
        let mut empty_h: [F<2>; 0] = [];
        if let Some(t2) = warm_start_mp::<2, 2>(
            &sc.low2_delta,
            z2_m2,
            None,
            rho.to_precision::<2>(),
            k,
            lo.to_precision::<2>(),
            hi.to_precision::<2>(),
            tau.to_precision::<2>(),
            1,
            &mut sc.low2_denoms,
            &mut sc.low2_prefix,
            &mut sc.low2_invs,
            &mut sc.low2_invs2,
            &mut empty_h,
        ) {
            let lifted = t2.to_precision::<N>();
            if lifted > lo && lifted < hi && lifted.is_finite() {
                tau = lifted;
                if N == 4 {
                    warm_lifted = true;
                }
            }
        }
    }
    if N >= 8 && !z2_m4.is_empty() {
        for j in 0..r {
            sc.low4_delta[j] = sc.delta[j].to_precision::<4>();
        }
        if let Some(t4) = warm_start_mp::<4, 2>(
            &sc.low4_delta,
            z2_m4,
            Some(z2_m2),
            rho.to_precision::<4>(),
            k,
            lo.to_precision::<4>(),
            hi.to_precision::<4>(),
            tau.to_precision::<4>(),
            1,
            &mut sc.low4_denoms,
            &mut sc.low4_prefix,
            &mut sc.low4_invs,
            &mut sc.low4_invs2,
            &mut sc.low2_invs2,
        ) {
            let lifted = t4.to_precision::<N>();
            if lifted > lo && lifted < hi && lifted.is_finite() {
                tau = lifted;
                if N == 8 {
                    warm_lifted = true;
                }
            }
        }
    }
    if N >= 12 && !z2_m8.is_empty() {
        for j in 0..r {
            sc.low8_delta[j] = sc.delta[j].to_precision::<8>();
        }
        if let Some(t8) = warm_start_mp::<8, 4>(
            &sc.low8_delta,
            z2_m8,
            Some(z2_m4),
            rho.to_precision::<8>(),
            k,
            lo.to_precision::<8>(),
            hi.to_precision::<8>(),
            tau.to_precision::<8>(),
            1,
            &mut sc.low8_denoms,
            &mut sc.low8_prefix,
            &mut sc.low8_invs,
            &mut sc.low8_invs2,
            &mut sc.low4_invs2,
        ) {
            let lifted = t8.to_precision::<N>();
            if lifted > lo && lifted < hi && lifted.is_finite() {
                tau = lifted;
                warm_lifted = true;
            }
        }
    }

    for iter in 0..max_iter {
        if N <= 16 {
            for j in 0..r {
                let denom = sc.delta[j] - tau;
                if denom == F::zero() {
                    return Err(());
                }
                sc.invs[j] = denom.recip();
            }
        } else {
            for j in 0..r {
                let denom = sc.delta[j] - tau;
                if denom == F::zero() {
                    return Err(());
                }
                sc.denoms[j] = denom;
            }
            let ok_batch = batch_recip(&sc.denoms, &mut sc.prefix, &mut sc.invs);
            if !ok_batch {
                for j in 0..r {
                    sc.invs[j] = sc.denoms[j].recip();
                }
            }
        }
        let psi = rho * F::dot_slices(&z2[..=k], &sc.invs[..=k]);
        let phi = rho * F::dot_slices(&z2[k + 1..r], &sc.invs[k + 1..r]);
        let fval = F::one() + psi + phi;
        if !fval.is_finite() {
            return Err(());
        }
        if fval < F::zero() {
            lo = tau;
        } else {
            hi = tau;
        }
        if fval.abs() <= four * eps * (F::one() + psi.abs() + phi.abs())
            || (hi - lo) <= two * eps * (lo.abs() + hi.abs())
        {
            for (row_out, &pos) in order_act.iter().enumerate() {
                u_col[row_out] = sc.invs[pos];
            }
            return Ok((orig, tau, true));
        }
        let deriv_half = if iter == 0 && warm_lifted {
            if N == 4 && !z2_m2.is_empty() {
                half_prec_deriv_pair::<N, 2>(&sc.invs, z2_m2, rho.to_precision::<2>(), k, &mut sc.low2_invs2)
            } else if N == 8 && !z2_m4.is_empty() {
                half_prec_deriv_pair::<N, 4>(&sc.invs, z2_m4, rho.to_precision::<4>(), k, &mut sc.low4_invs2)
            } else if N >= 12 && !z2_m8.is_empty() {
                half_prec_deriv_pair::<N, 8>(&sc.invs, z2_m8, rho.to_precision::<8>(), k, &mut sc.low8_invs2)
            } else {
                None
            }
        } else {
            None
        };
        let (dpsi, dphi) = match deriv_half {
            Some(pair) => pair,
            None => {
                for j in 0..r {
                    sc.invs2[j] = sc.invs[j].sqr();
                }
                (
                    rho * F::dot_slices(&z2[..=k], &sc.invs2[..=k]),
                    rho * F::dot_slices(&z2[k + 1..r], &sc.invs2[k + 1..r]),
                )
            }
        };
        let dfval = dpsi + dphi;
        if !dfval.is_finite() {
            return Err(());
        }
        let d0 = sc.delta[k] - tau;
        let d1 = sc.delta[k + 1] - tau;
        let a_c = fval - d0 * dpsi - d1 * dphi;
        let b_c = fval * (d0 + d1) - (d0 * d1) * dfval;
        let c_c = (d0 * d1) * fval;
        let disc = b_c.mul_add(b_c, -(four * a_c * c_c));
        let eta = if disc >= F::zero() && disc.is_finite() {
            let sdisc = disc.sqrt();
            if b_c >= F::zero() {
                let den = b_c + sdisc;
                if den != F::zero() {
                    (two * c_c) / den
                } else {
                    -fval / dfval
                }
            } else if a_c != F::zero() {
                (b_c - sdisc) / (two * a_c)
            } else {
                -fval / dfval
            }
        } else {
            -fval / dfval
        };
        let mut next = tau + eta;
        if !(next > lo && next < hi) || !next.is_finite() {
            next = (lo + hi) * half;
        }
        if (next - tau).abs() <= eps * tau.abs() {
            return Ok((orig, next, false));
        }
        tau = next;
    }
    Ok((orig, (lo + hi) * half, false))
}
