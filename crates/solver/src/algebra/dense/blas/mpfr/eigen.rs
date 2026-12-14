use super::*;

// Householder tridiagonalization of the scaled symmetric matrix in `b`
// (n×n, column-major, both triangles filled). Produces the diagonal `d`,
// the subdiagonal `e` (e[k] = T[k+1,k]). With nonempty `taus`, packs each
// reflector's v[1..] into b[k+2..n, k] for backward vector accumulation.
pub(super) fn tridiagonalize<const N: usize>(
    b: &mut [F<N>],
    n: usize,
    d: &mut [F<N>],
    e: &mut [F<N>],
    taus: &mut [F<N>],
    scratch: &mut [F<N>],
) {
    // Blocked Level-3 Householder tridiagonalization (LAPACK `dsytrd` / `dlatrd`
    // style): accumulate `NB` reflectors `(V, W)` and apply the trailing
    // symmetric rank-2k update via `F::xsyr2k` (RNS-BLAS GEMM).
    const NB: usize = 32;
    const BLOCK_MIN: usize = 48;
    let mut k0 = 0usize;
    if n >= BLOCK_MIN {
        let two = F::one() + F::one();
        let mut v_panel = vec![F::zero(); n * NB];
        let mut w_panel = vec![F::zero(); n * NB];
        // Interleaved row-major mirror `[V[i, 0], W[i, 0], V[i, 1], W[i, 1], ...]`
        // so both the trailing column update and panel correction reduce to a
        // single contiguous 8-wide IFMA `F::dot_slices` of length `2 * j` per row.
        let mut vw_row = vec![F::zero(); n * (2 * NB)];
        let mut c_pair = vec![F::zero(); 2 * NB];
        while n - k0 > 32 {
            let m = n - k0;
            let nb = NB.min(m - 16);
            let row_stride = 2 * nb;
            // Zero panel columns (length m * nb).
            for x in &mut v_panel[..m * nb] {
                *x = F::zero();
            }
            for x in &mut w_panel[..m * nb] {
                *x = F::zero();
            }
            let db_budget = ((F::<N>::PRECISION_BITS as i64) / 4).clamp(64, 192);
            let rns_min_m = if N <= 4 { 112 } else { 96 };
            let mut panel_rns = if m >= rns_min_m {
                super::super::rns_blas::PanelResidues::new(
                    &b[(k0 + 1) + (k0 + 1) * n..],
                    m - 1,
                    m - 1,
                    n,
                    db_budget,
                )
            } else {
                None
            };
            for j in 0..nb {
                let k = k0 + j;
                // Update column `k` (rows `k..n`, local rows `j..m`) from prior panel vectors `0..j`.
                if j > 0 {
                    let two_j = 2 * j;
                    for r in 0..j {
                        c_pair[2 * r] = -w_panel[j + r * m];
                        c_pair[2 * r + 1] = -v_panel[j + r * m];
                    }
                    let coeffs = &c_pair[..two_j];
                    let col = &mut b[k * n..k * n + n];
                    for i in j..m {
                        let row = &vw_row[i * row_stride..i * row_stride + two_j];
                        col[k0 + i] += F::dot_slices(row, coeffs);
                    }
                }
                let len = m - j - 1;
                let (v_buf, p_buf) = scratch.split_at_mut(n);
                let v = &mut v_buf[..len];
                for i in 0..len {
                    v[i] = b[k + 1 + i + k * n];
                }
                let (beta, tau) = reflector(v);
                e[k] = beta;
                if !taus.is_empty() {
                    taus[k] = tau;
                    for i in 1..len {
                        b[k + 1 + i + k * n] = v[i];
                    }
                }
                if tau != F::zero() {
                    // Store v into V[j+1..m, j]
                    v_panel[j * m + j + 1..j * m + m].copy_from_slice(v);
                    // y = B_raw[k+1..n, k+1..n] * v
                    let parts = inner_tasks::<N>(2 * len * len, len);
                    let p = &mut p_buf[..len];
                    let used_rns = parts <= 1
                        && len >= 32
                        && panel_rns
                            .as_mut()
                            .is_some_and(|pr| pr.matvec_sub(j, m - 1, j, m - 1, v, p));
                    if !used_rns {
                        if parts > 1 {
                            let tail: &[F<N>] = &b[(k + 1) * n..n * n];
                            p.par_iter_mut()
                                .with_min_len(len.div_ceil(parts))
                                .enumerate()
                                .for_each(|(i, pi)| {
                                    *pi = F::dot_slices(&tail[i * n + k + 1..i * n + n], v);
                                });
                        } else {
                            for i in 0..len {
                                let col = &b[(k + 1 + i) * n + k + 1..(k + 1 + i) * n + n];
                                p[i] = F::dot_slices(col, v);
                            }
                        }
                    }
                    // Panel correction: y -= V[j+1..m, 0..j] * (W[j+1..m, 0..j]^T v)
                    //                      + W[j+1..m, 0..j] * (V[j+1..m, 0..j]^T v)
                    if j > 0 {
                        let two_j = 2 * j;
                        for r in 0..j {
                            c_pair[2 * r] = -F::dot_slices(&w_panel[r * m + j + 1..r * m + m], v);
                            c_pair[2 * r + 1] = -F::dot_slices(&v_panel[r * m + j + 1..r * m + m], v);
                        }
                        let coeffs = &c_pair[..two_j];
                        if parts > 1 && len * two_j >= 4096 {
                            let vw_ref: &[F<N>] = &vw_row;
                            p.par_iter_mut()
                                .with_min_len(len.div_ceil(parts))
                                .enumerate()
                                .for_each(|(i, pi)| {
                                    let base = (j + 1 + i) * row_stride;
                                    *pi += F::dot_slices(&vw_ref[base..base + two_j], coeffs);
                                });
                        } else {
                            for (i, pi) in p.iter_mut().enumerate() {
                                let base = (j + 1 + i) * row_stride;
                                *pi += F::dot_slices(&vw_row[base..base + two_j], coeffs);
                            }
                        }
                    }
                    for pi in p.iter_mut() {
                        *pi *= tau;
                    }
                    let dot = F::dot_slices(p, v);
                    let alpha = (tau / two) * dot;
                    for i in 0..len {
                        p[i] -= alpha * v[i];
                    }
                    w_panel[j * m + j + 1..j * m + m].copy_from_slice(p);
                    for i in 0..len {
                        let base = (j + 1 + i) * row_stride + 2 * j;
                        vw_row[base] = v[i];
                        vw_row[base + 1] = p[i];
                    }
                } else {
                    for i in (j + 1)..m {
                        let base = i * row_stride + 2 * j;
                        vw_row[base] = F::zero();
                        vw_row[base + 1] = F::zero();
                    }
                }
            }
            // Trailing symmetric rank-2k update on b[k0+nb..n, k0+nb..n]:
            // B_rem -= V_rem * W_rem^T + W_rem * V_rem^T
            let rem = m - nb;
            let off = k0 + nb;
            F::xsyr2k(
                b'U',
                b'N',
                rem as i32,
                nb as i32,
                -F::one(),
                &v_panel[nb..],
                m as i32,
                &w_panel[nb..],
                m as i32,
                F::one(),
                &mut b[off + off * n..],
                n as i32,
            );
            // Mirror upper triangle to lower triangle so trailing symmetry holds.
            for j in 0..rem {
                for i in 0..j {
                    b[off + j + (off + i) * n] = b[off + i + (off + j) * n];
                }
            }
            k0 += nb;
        }
    }
    for k in k0..n.saturating_sub(2) {
        let len = n - k - 1;
        let (v, p) = scratch.split_at_mut(n);
        let v = &mut v[..len];
        for i in 0..len {
            v[i] = b[k + 1 + i + k * n];
        }
        let (beta, tau) = reflector(v);
        e[k] = beta;
        if !taus.is_empty() {
            taus[k] = tau;
        }
        if tau != F::zero() {
            // Two-sided update of the trailing block B = b[k+1..n, k+1..n]:
            // p = tau * B v; w = p - (tau/2)(p·v) v; B -= v wᵀ + w vᵀ.
            // B is symmetric (both triangles identical), so row i equals
            // contiguous column `k + 1 + i`.
            let parts = inner_tasks::<N>(2 * len * len, len);
            let p = &mut p[..len];
            if parts > 1 {
                let tail: &[F<N>] = &b[(k + 1) * n..n * n];
                p.par_iter_mut()
                    .with_min_len(len.div_ceil(parts))
                    .enumerate()
                    .for_each(|(i, pi)| {
                        let acc = F::dot_slices(&tail[i * n + k + 1..i * n + n], v);
                        *pi = tau * acc;
                    });
            } else {
                for i in 0..len {
                    let col = &b[(k + 1 + i) * n + k + 1..(k + 1 + i) * n + n];
                    p[i] = tau * F::dot_slices(col, v);
                }
            }
            let dot = F::dot_slices(p, v);
            let two = F::one() + F::one();
            let alpha = (tau / two) * dot;
            for i in 0..len {
                p[i] -= alpha * v[i];
            }
            if parts > 1 {
                b[(k + 1) * n..n * n]
                    .par_chunks_mut(n)
                    .with_min_len(len.div_ceil(parts))
                    .enumerate()
                    .for_each(|(j, col)| {
                        let npj = -p[j];
                        let nvj = -v[j];
                        for i in 0..=j {
                            let acc = v[i].mul_add(npj, col[k + 1 + i]);
                            col[k + 1 + i] = p[i].mul_add(nvj, acc);
                        }
                    });
            } else {
                for j in 0..len {
                    let npj = -p[j];
                    let nvj = -v[j];
                    let col = &mut b[(k + 1 + j) * n..(k + 2 + j) * n];
                    for i in 0..=j {
                        let acc = v[i].mul_add(npj, col[k + 1 + i]);
                        col[k + 1 + i] = p[i].mul_add(nvj, acc);
                    }
                }
            }
            // The update is symmetric: copy the rounded upper value instead
            // of repeating both MPFR products for its lower counterpart.
            for j in 0..len {
                for i in 0..j {
                    b[k + 1 + j + (k + 1 + i) * n] = b[k + 1 + i + (k + 1 + j) * n];
                }
            }
        }
        // v[0] == 1 is implicit; only vector requests need the packed tail.
        if !taus.is_empty() {
            for i in 1..len {
                b[k + 1 + i + k * n] = v[i];
            }
        }
    }
    if n >= 2 {
        e[n - 2] = b[n - 1 + (n - 2) * n];
    }
    for i in 0..n {
        d[i] = b[i + i * n];
    }
}
/// Build the compact WY representation `I - V * T * V^T` (LAPACK `dlarft`,
/// forward/columnwise) for reflectors `k0..k0+nb` acting on rows `k0+1..n`.
fn build_wy_block<const N: usize, const NB: usize>(
    b: &[F<N>],
    n: usize,
    taus: &[F<N>],
    k0: usize,
    nb: usize,
    m: usize,
    v: &mut [F<N>],
    t_mat: &mut [F<N>],
) {
    // Unit lower-trapezoidal V (m × nb)
    for x in &mut v[..m * nb] {
        *x = F::zero();
    }
    for j in 0..nb {
        let k = k0 + j;
        v[j + j * m] = F::one();
        let tail_len = m - j - 1;
        if tail_len > 0 {
            v[j + 1 + j * m..m + j * m]
                .copy_from_slice(&b[k + 2 + k * n..k + 2 + tail_len + k * n]);
        }
    }
    // Upper-triangular T (nb × nb) built backward:
    // T[j, j] = tau_j; T[j, r] = -tau_j * sum_{s=j+1..=r} (v_j^T v_s) * T[s, r]
    // Compute the upper triangle of G = V^T * V in one Level-3 RNS-BLAS Gram call
    // when profitable, and contract T rows with contiguous IFMA dot_slices.
    for x in &mut t_mat[..nb * nb] {
        *x = F::zero();
    }
    let tri = nb * (nb + 1) / 2;
    crate::algebra::scratch::with_scratch(|g_upper: &mut Vec<F<N>>| {
        if g_upper.len() < tri {
            g_upper.resize(tri, F::zero());
        }
        let used_rns = F::xgemm_upper_exact(
            b'T',
            b'N',
            nb,
            nb,
            m,
            &v[..m * nb],
            m,
            &v[..m * nb],
            m,
            &mut g_upper[..tri],
            None,
            None,
        );
        let mut z = [F::zero(); NB];
        for j in (0..nb).rev() {
            let tau = taus[k0 + j];
            t_mat[j + j * nb] = tau;
            if tau != F::zero() && j + 1 < nb {
                if used_rns {
                    for s in (j + 1)..nb {
                        z[s] = -tau * g_upper[s * (s + 1) / 2 + j];
                    }
                } else {
                    for s in (j + 1)..nb {
                        // V[:, s] is zero in rows < s and 1 in row s.
                        let dot = v[j * m + s]
                            + F::dot_slices(
                                &v[j * m + s + 1..j * m + m],
                                &v[s * m + s + 1..s * m + m],
                            );
                        z[s] = -tau * dot;
                    }
                }
                for r in (j + 1)..nb {
                    t_mat[j + r * nb] =
                        F::dot_slices(&z[j + 1..=r], &t_mat[r * nb + j + 1..r * nb + r + 1]);
                }
            }
        }
    });
}

/// Apply `Q = H_0 ... H_{n-3}` from the left directly onto `z` (`n × n`,
/// column-major) in place (LAPACK `dormtr` / `dlarfb`), avoiding explicit
/// `form_q` (`4/3 n^3`) + `Q * Z` (`2 n^3`) in favor of a single `2 n^3`
/// blocked WY back-transformation.
pub(super) fn apply_q_left<const N: usize>(
    b: &[F<N>],
    n: usize,
    taus: &[F<N>],
    z: &mut [F<N>],
) {
    // Wider WY block amortizes RNS-BLAS encoding & CRT reconstruction across
    // fewer passes over the full n×n eigenvector matrix Z.
    const NB: usize = 64;
    let total = n.saturating_sub(2);
    if total == 0 {
        return;
    }
    let mut k_end = total;
    if n >= 48 && total > 16 {
        let mut v = vec![F::zero(); n * NB];
        let mut t_mat = vec![F::zero(); NB * NB];
        let mut y_mat = vec![F::zero(); n * NB];
        let mut w1 = vec![F::zero(); NB * n];
        let tail_start = total.saturating_sub(16);
        for k in (tail_start..total).rev() {
            let v_tail = &b[k + 2 + k * n..n + k * n];
            let tau = taus[k];
            if tau == F::zero() {
                continue;
            }
            for zj in z[..n * n].chunks_exact_mut(n) {
                let dot = (zj[k + 1] + F::dot_slices(v_tail, &zj[k + 2..n])) * tau;
                zj[k + 1] -= dot;
                for (zij, &bi) in zj[k + 2..n].iter_mut().zip(v_tail) {
                    *zij -= bi * dot;
                }
            }
        }
        k_end = tail_start;
        while k_end > 0 {
            let blocks = k_end.div_ceil(NB);
            let nb = k_end.div_ceil(blocks);
            let k0 = k_end - nb;
            let r0 = k0 + 1;
            let m = n - r0;
            build_wy_block::<N, NB>(b, n, taus, k0, nb, m, &mut v, &mut t_mat);
            // Apply Z[r0..n, 0..n] <- (I - (V * T) * V^T) * Z[r0..n, 0..n].
            // Since m = n - r0 < n always, contracting Y = V * T (m × nb × nb)
            // instead of W2 = T * W1 (nb × nb × n) halves average T-multiply
            // flops and CRT reconstructions.
            let z_sub = &mut z[r0..];
            F::xgemm(
                b'N',
                b'N',
                m as i32,
                nb as i32,
                nb as i32,
                F::one(),
                &v[..m * nb],
                m as i32,
                &t_mat[..nb * nb],
                nb as i32,
                F::zero(),
                &mut y_mat[..m * nb],
                m as i32,
            );
            F::xgemm(
                b'T',
                b'N',
                nb as i32,
                n as i32,
                m as i32,
                F::one(),
                &v[..m * nb],
                m as i32,
                z_sub,
                n as i32,
                F::zero(),
                &mut w1[..nb * n],
                nb as i32,
            );
            F::xgemm(
                b'N',
                b'N',
                m as i32,
                n as i32,
                nb as i32,
                -F::one(),
                &y_mat[..m * nb],
                m as i32,
                &w1[..nb * n],
                nb as i32,
                F::one(),
                z_sub,
                n as i32,
            );
            k_end = k0;
        }
        return;
    }
    for k in (0..k_end).rev() {
        let v_tail = &b[k + 2 + k * n..n + k * n];
        let tau = taus[k];
        if tau == F::zero() {
            continue;
        }
        for zj in z[..n * n].chunks_exact_mut(n) {
            let dot = (zj[k + 1] + F::dot_slices(v_tail, &zj[k + 2..n])) * tau;
            zj[k + 1] -= dot;
            for (zij, &bi) in zj[k + 2..n].iter_mut().zip(v_tail) {
                *zij -= bi * dot;
            }
        }
    }
}

// Accumulate the packed reflectors backwards into the identity, matching the
// apply_reflectors pattern: Q = H_0 ... H_{n-3} with H_k acting on k+1..n.
pub(super) fn form_q<const N: usize>(b: &[F<N>], n: usize, taus: &[F<N>], q: &mut [F<N>]) {
    identity(q, n);
    // Blocked WY accumulation (LAPACK `dlarft` + `dlarfb`) for large matrices:
    // H_{k0} ... H_{k0+nb-1} = I - V * T * V^T, applied via Level-3 `F::xgemm` (RNS-BLAS).
    const NB: usize = 32;
    let total = n.saturating_sub(2);
    let mut k_end = total;
    if n >= 48 && total > 16 {
        let mut v = vec![F::zero(); n * NB];
        let mut t_mat = vec![F::zero(); NB * NB];
        let mut w1 = vec![F::zero(); NB * n];
        let mut w2 = vec![F::zero(); NB * n];
        // Handle the smallest trailing reflectors unblocked first so `k_end` starts
        // where `m = n - (k0 + 1) >= 32`.
        let tail_start = total.saturating_sub(16);
        for k in (tail_start..total).rev() {
            let v_tail = &b[k + 2 + k * n..n + k * n];
            let tau = taus[k];
            if tau == F::zero() {
                continue;
            }
            for qj in q[(k + 1) * n..n * n].chunks_exact_mut(n) {
                let dot = (qj[k + 1] + F::dot_slices(v_tail, &qj[k + 2..n])) * tau;
                qj[k + 1] -= dot;
                for (qij, &bi) in qj[k + 2..n].iter_mut().zip(v_tail) {
                    *qij -= bi * dot;
                }
            }
        }
        k_end = tail_start;
        while k_end > 0 {
            let nb = NB.min(k_end);
            let k0 = k_end - nb;
            let r0 = k0 + 1;
            let m = n - r0;
            build_wy_block::<N, NB>(b, n, taus, k0, nb, m, &mut v, &mut t_mat);
            // Apply Q_sub = (I - V * T * V^T) * Q_sub where Q_sub = Q[r0..n, r0..n].
            // Prior reflectors acted only on `r0 + nb..n`, so `Q_sub[:, 0..nb]` is
            // the identity and `Q_sub[0..nb, nb..m]` is identically zero:
            //   W1[:, 0..nb] = V[0..nb, 0..nb]^T  (upper triangular, zero GEMM)
            //   W1[:, nb..m] = V[nb..m, 0..nb]^T * Q_sub[nb..m, nb..m]
            let q_sub = &mut q[r0 + r0 * n..];
            for col in 0..nb {
                for row in 0..=col {
                    w1[row + col * nb] = v[col + row * m];
                }
                for row in (col + 1)..nb {
                    w1[row + col * nb] = F::zero();
                }
            }
            let tail_m = m - nb;
            if tail_m > 0 {
                F::xgemm(
                    b'T',
                    b'N',
                    nb as i32,
                    tail_m as i32,
                    tail_m as i32,
                    F::one(),
                    &v[nb..m * nb],
                    m as i32,
                    &q_sub[nb + nb * n..],
                    n as i32,
                    F::zero(),
                    &mut w1[nb * nb..nb * m],
                    nb as i32,
                );
            }
            F::xgemm(
                b'N',
                b'N',
                nb as i32,
                m as i32,
                nb as i32,
                F::one(),
                &t_mat[..nb * nb],
                nb as i32,
                &w1[..nb * m],
                nb as i32,
                F::zero(),
                &mut w2[..nb * m],
                nb as i32,
            );
            F::xgemm(
                b'N',
                b'N',
                m as i32,
                m as i32,
                nb as i32,
                -F::one(),
                &v[..m * nb],
                m as i32,
                &w2[..nb * m],
                nb as i32,
                F::one(),
                q_sub,
                n as i32,
            );
            k_end = k0;
        }
        return;
    }
    // Reflector H_k acts on rows k+1..n; columns 0..=k are still e_0..e_k
    // (identically zero on rows k+1..n), so only columns k+1..n need updates.
    for k in (0..k_end).rev() {
        let cols = n - k - 1;
        let parts = inner_tasks::<N>(2 * cols * cols, cols);
        let v_tail = &b[k + 2 + k * n..n + k * n];
        let tau = taus[k];
        if tau == F::zero() {
            continue;
        }
        if parts > 1 {
            q[(k + 1) * n..n * n]
                .par_chunks_mut(n)
                .with_min_len(cols.div_ceil(parts))
                .for_each(|qj| {
                    let dot = (qj[k + 1] + F::dot_slices(v_tail, &qj[k + 2..n])) * tau;
                    qj[k + 1] -= dot;
                    for (qij, &bi) in qj[k + 2..n].iter_mut().zip(v_tail) {
                        *qij -= bi * dot;
                    }
                });
        } else {
            for qj in q[(k + 1) * n..n * n].chunks_exact_mut(n) {
                let dot = (qj[k + 1] + F::dot_slices(v_tail, &qj[k + 2..n])) * tau;
                qj[k + 1] -= dot;
                for (qij, &bi) in qj[k + 2..n].iter_mut().zip(v_tail) {
                    *qij -= bi * dot;
                }
            }
        }
    }
}
// Implicit QL iteration with Wilkinson shift on the tridiagonal (d, e),
// following EISPACK tql2 / Numerical Recipes tqli. When `q` is nonempty its
// columns accumulate the rotations; the scalar sequence on (d, e) is
// identical either way, so 'N' and 'V' eigenvalues agree bit-for-bit.
pub(super) fn tridiagonal_ql<const N: usize>(
    d: &mut [F<N>],
    e: &mut [F<N>],
    q: &mut [F<N>],
    n: usize,
) -> Result<(), i32> {
    let eps = F::epsilon();
    let two = F::one() + F::one();
    if n == 0 {
        return Ok(());
    }
    e[n - 1] = F::zero();
    // For n >= 48 with eigenvectors, buffer `batch_sweeps` consecutive QL
    // sweeps and partition their rotations into dependency-valid 2D
    // parallelogram tiles (`key = i - sweep_idx` in descending bands of width
    // `tile_w`). Each tile touches only `w <= tile_w + batch_sweeps` columns,
    // so accumulating the tile into a small `w × w` orthogonal factor `G` via
    // sparse-tracked Fast Givens costs O(w^2) scalar ops per sweep instead of
    // O(n * w), and applies `Q[:, lo..lo+w] *= G` via Level-3 RNS-BLAS `xgemm`.
    let record_rots = !q.is_empty() && n >= 48;
    let batch_sweeps: usize = if n >= 192 {
        32
    } else if n >= 96 {
        24
    } else {
        16
    };
    let tile_w: usize = batch_sweeps;
    let mut g_buf: Vec<F<N>> = Vec::new();
    let mut q_tmp: Vec<F<N>> = Vec::new();
    let mut g_scale: Vec<F<N>> = Vec::new();
    let mut g_inv_scale: Vec<F<N>> = Vec::new();
    let mut rlo: Vec<usize> = Vec::new();
    let mut rhi: Vec<usize> = Vec::new();
    let mut fast_rots: Vec<(usize, bool, F<N>, F<N>)> = Vec::new();
    let mut tile_rots: Vec<(usize, F<N>, F<N>)> = Vec::new();
    let mut cursors: Vec<usize> = Vec::new();

    let mut apply_tile = |q: &mut [F<N>], rots: &[(usize, F<N>, F<N>)]| {
        if rots.is_empty() {
            return;
        }
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for &(i, _, _) in rots {
            if i < lo {
                lo = i;
            }
            if i + 1 > hi {
                hi = i + 1;
            }
        }
        let w = hi - lo + 1;
        // Use Level-3 RNS-BLAS `xgemm` when the tile's active column window is
        // wide enough and the batch amortizes the `n × w × w` matrix multiply.
        if w >= 16 && rots.len() >= 2 * w && residue_product_profitable::<N>(n, w, w) {
            g_buf.clear();
            g_buf.resize(w * w, F::zero());
            g_scale.clear();
            g_scale.resize(w, F::one());
            g_inv_scale.clear();
            g_inv_scale.resize(w, F::one());
            rlo.clear();
            rhi.clear();
            rlo.reserve(w);
            rhi.reserve(w);
            for j in 0..w {
                g_buf[j + j * w] = F::one();
                rlo.push(j);
                rhi.push(j);
            }
            for &(i, c, s) in rots {
                let p = i - lo;
                let qi = p + 1;
                let (dp, dq) = (g_scale[p], g_scale[qi]);
                let (inv_dp, inv_dq) = (g_inv_scale[p], g_inv_scale[qi]);
                let swap = c.abs() < s.abs();
                let r_cand = dp * inv_dq;
                let r = if r_cand.is_finite() && !r_cand.is_zero() {
                    r_cand
                } else {
                    dp / dq
                };
                let inv_r_cand = dq * inv_dp;
                let inv_r = if inv_r_cand.is_finite() && !inv_r_cand.is_zero() {
                    inv_r_cand
                } else {
                    dq / dp
                };
                let (alpha, beta) = if swap {
                    let inv_s = s.recip();
                    let ratio = c * inv_s;
                    g_scale[p] = -(s * dq);
                    g_scale[qi] = s * dp;
                    let ip = -(inv_s * inv_dq);
                    let iq = inv_s * inv_dp;
                    g_inv_scale[p] = if ip.is_finite() && !ip.is_zero() { ip } else { g_scale[p].recip() };
                    g_inv_scale[qi] = if iq.is_finite() && !iq.is_zero() { iq } else { g_scale[qi].recip() };
                    (-(ratio * r), ratio * inv_r)
                } else {
                    let inv_c = c.recip();
                    let ratio = s * inv_c;
                    g_scale[p] = c * dp;
                    g_scale[qi] = c * dq;
                    let ip = inv_c * inv_dp;
                    let iq = inv_c * inv_dq;
                    g_inv_scale[p] = if ip.is_finite() && !ip.is_zero() { ip } else { g_scale[p].recip() };
                    g_inv_scale[qi] = if iq.is_finite() && !iq.is_zero() { iq } else { g_scale[qi].recip() };
                    (-(ratio * inv_r), ratio * r)
                };
                let r0 = rlo[p].min(rlo[qi]);
                let r1 = rhi[p].max(rhi[qi]);
                let (col_p, col_q) = g_buf[p * w..(qi + 1) * w].split_at_mut(w);
                if swap {
                    for row in r0..=r1 {
                        let (x, y) = (col_p[row], col_q[row]);
                        col_p[row] = alpha.mul_add(x, y);
                        col_q[row] = beta.mul_add(y, x);
                    }
                } else {
                    for row in r0..=r1 {
                        let (x, y) = (col_p[row], col_q[row]);
                        col_p[row] = alpha.mul_add(y, x);
                        col_q[row] = beta.mul_add(x, y);
                    }
                }
                rlo[p] = r0;
                rhi[p] = r1;
                rlo[qi] = r0;
                rhi[qi] = r1;
            }
            for j in 0..w {
                let sj = g_scale[j];
                let col = &mut g_buf[j * w..(j + 1) * w];
                for row in rlo[j]..=rhi[j] {
                    col[row] *= sj;
                }
            }
            q_tmp.resize(n * w, F::zero());
            F::xgemm(
                b'N',
                b'N',
                n as i32,
                w as i32,
                w as i32,
                F::one(),
                &q[lo * n..],
                n as i32,
                &g_buf[..w * w],
                w as i32,
                F::zero(),
                &mut q_tmp[..n * w],
                n as i32,
            );
            q[lo * n..(lo + w) * n].copy_from_slice(&q_tmp[..n * w]);
            return;
        }
        // Direct Fast Givens on active column window `q[:, lo..=hi]`.
        g_scale.clear();
        g_scale.resize(w, F::one());
        g_inv_scale.clear();
        g_inv_scale.resize(w, F::one());
        fast_rots.clear();
        fast_rots.reserve(rots.len());
        for &(i, c, s) in rots {
            let p = i - lo;
            let qi = p + 1;
            let (dp, dq) = (g_scale[p], g_scale[qi]);
            let (inv_dp, inv_dq) = (g_inv_scale[p], g_inv_scale[qi]);
            let swap = c.abs() < s.abs();
            let r_cand = dp * inv_dq;
            let r = if r_cand.is_finite() && !r_cand.is_zero() {
                r_cand
            } else {
                dp / dq
            };
            let inv_r_cand = dq * inv_dp;
            let inv_r = if inv_r_cand.is_finite() && !inv_r_cand.is_zero() {
                inv_r_cand
            } else {
                dq / dp
            };
            let (alpha, beta) = if swap {
                let inv_s = s.recip();
                let ratio = c * inv_s;
                g_scale[p] = -(s * dq);
                g_scale[qi] = s * dp;
                let ip = -(inv_s * inv_dq);
                let iq = inv_s * inv_dp;
                g_inv_scale[p] = if ip.is_finite() && !ip.is_zero() { ip } else { g_scale[p].recip() };
                g_inv_scale[qi] = if iq.is_finite() && !iq.is_zero() { iq } else { g_scale[qi].recip() };
                (-(ratio * r), ratio * inv_r)
            } else {
                let inv_c = c.recip();
                let ratio = s * inv_c;
                g_scale[p] = c * dp;
                g_scale[qi] = c * dq;
                let ip = inv_c * inv_dp;
                let iq = inv_c * inv_dq;
                g_inv_scale[p] = if ip.is_finite() && !ip.is_zero() { ip } else { g_scale[p].recip() };
                g_inv_scale[qi] = if iq.is_finite() && !iq.is_zero() { iq } else { g_scale[qi].recip() };
                (-(ratio * inv_r), ratio * r)
            };
            fast_rots.push((p, swap, alpha, beta));
        }
        for &(p, swap, alpha, beta) in &fast_rots {
            let c0 = (lo + p) * n;
            let (col_p, col_q) = q[c0..c0 + 2 * n].split_at_mut(n);
            if swap {
                for (x, y) in col_p.iter_mut().zip(col_q.iter_mut()) {
                    let (xv, yv) = (*x, *y);
                    *x = alpha.mul_add(xv, yv);
                    *y = beta.mul_add(yv, xv);
                }
            } else {
                for (x, y) in col_p.iter_mut().zip(col_q.iter_mut()) {
                    let (xv, yv) = (*x, *y);
                    *x = alpha.mul_add(yv, xv);
                    *y = beta.mul_add(xv, yv);
                }
            }
        }
        for j in 0..w {
            let sj = g_scale[j];
            for v in &mut q[(lo + j) * n..(lo + j + 1) * n] {
                *v *= sj;
            }
        }
    };

    let mut flush_sweeps = |q: &mut [F<N>], rots: &[(usize, F<N>, F<N>)], sweeps: &[(usize, usize)]| {
        let ns = sweeps.len();
        if ns == 0 {
            return;
        }
        if ns < 4 {
            apply_tile(q, rots);
            return;
        }
        let mut max_key = isize::MIN;
        let mut min_key = isize::MAX;
        cursors.clear();
        cursors.reserve(ns);
        for (s, &(start, end)) in sweeps.iter().enumerate() {
            cursors.push(start);
            if start < end {
                let k_hi = rots[start].0 as isize - s as isize;
                let k_lo = rots[end - 1].0 as isize - s as isize;
                if k_hi > max_key {
                    max_key = k_hi;
                }
                if k_lo < min_key {
                    min_key = k_lo;
                }
            }
        }
        if max_key < min_key {
            return;
        }
        let mut hi_key = max_key;
        let step = tile_w as isize;
        while hi_key >= min_key {
            let lo_key = (hi_key - step + 1).max(min_key);
            tile_rots.clear();
            for (s, &(_, end)) in sweeps.iter().enumerate() {
                let mut cur = cursors[s];
                while cur < end {
                    let rot = rots[cur];
                    let key = rot.0 as isize - s as isize;
                    if key >= lo_key {
                        tile_rots.push(rot);
                        cur += 1;
                    } else {
                        break;
                    }
                }
                cursors[s] = cur;
            }
            apply_tile(q, &tile_rots);
            hi_key -= step;
        }
        debug_assert!(cursors
            .iter()
            .zip(sweeps.iter())
            .all(|(&c, &(_, end))| c == end));
    };

    let mut budget = (64 + 2 * N * 64) * n;
    let mut rots: Vec<(usize, F<N>, F<N>)> = if record_rots {
        Vec::with_capacity(batch_sweeps * n)
    } else {
        Vec::new()
    };
    let mut sweeps: Vec<(usize, usize)> = if record_rots {
        Vec::with_capacity(batch_sweeps)
    } else {
        Vec::new()
    };
    for l in 0..n {
        loop {
            // Locate a small subdiagonal element.
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= eps * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            budget -= 1;
            if budget == 0 {
                return Err(1);
            }
            let mut g = (d[l + 1] - d[l]) / (two * e[l]);
            let r = hypot(g, F::one());
            g = d[m] - d[l] + e[l] / (g + if g >= F::zero() { r } else { -r });
            let (mut s, mut c, mut p) = (F::one(), F::one(), F::zero());
            let mut underflow = false;
            let sweep_start = rots.len();
            for i in (l..m).rev() {
                let f = s * e[i];
                let bb = c * e[i];
                let r = hypot(f, g);
                e[i + 1] = r;
                if r == F::zero() {
                    // Recover from underflow.
                    d[i + 1] -= p;
                    e[m] = F::zero();
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                let r = (d[i] - g) * s + two * c * bb;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - bb;
                if record_rots {
                    rots.push((i, c, s));
                } else if !q.is_empty() {
                    for k in 0..n {
                        let f = q[k + (i + 1) * n];
                        q[k + (i + 1) * n] = s * q[k + i * n] + c * f;
                        q[k + i * n] = c * q[k + i * n] - s * f;
                    }
                }
            }
            if record_rots && rots.len() > sweep_start {
                sweeps.push((sweep_start, rots.len()));
                if sweeps.len() >= batch_sweeps {
                    flush_sweeps(q, &rots, &sweeps);
                    rots.clear();
                    sweeps.clear();
                }
            }
            if underflow {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = F::zero();
        }
    }
    if record_rots && !sweeps.is_empty() {
        flush_sweeps(q, &rots, &sweeps);
    }
    Ok(())
}

// Number of eigenvalues strictly below x on the tridiagonal (d, e), via
// the Sturm sequence of T - xI. Use the limit from below in x: an exactly
// zero pivot is not counted and is continued as a tiny positive pivot.
// Scale that continuation with the matrix; disconnected blocks require no
// division and hence no continuation of the preceding block's zero pivot.
pub(super) fn sturm_count<const N: usize>(d: &[F<N>], e: &[F<N>], n: usize, x: F<N>) -> usize {
    let mut scale = F::zero();
    for value in d[..n].iter().chain(e[..n.saturating_sub(1)].iter()) {
        if value.abs() > scale {
            scale = value.abs();
        }
    }
    let tiny = (scale * F::epsilon()).max(F::min_positive_value());
    let mut count = 0usize;
    let mut q = d[0] - x;
    if q < F::zero() {
        count += 1;
    }
    for i in 1..n {
        q = if e[i - 1] == F::zero() {
            d[i] - x
        } else {
            if q == F::zero() {
                q = tiny;
            }
            d[i] - x - (e[i - 1] * e[i - 1]) / q
        };
        if q < F::zero() {
            count += 1;
        }
    }
    count
}

// Solve (T - sI) x = b on the tridiagonal (d, e) by Gaussian elimination
// with partial pivoting (LAPACK dgtsv/dgttrs), fusing factor and solve.
// `dd`,`du`,`du2`,`dl` are n-sized scratch.  Returns false on an exactly
// singular pivot — at a nearly exact eigenvalue shift the caller treats
// that as convergence, not failure.
#[allow(clippy::too_many_arguments)]
pub(super) fn tridiag_solve<const N: usize>(
    d: &[F<N>],
    e: &[F<N>],
    n: usize,
    s: F<N>,
    b: &mut [F<N>],
    dl: &mut [F<N>],
    dd: &mut [F<N>],
    du: &mut [F<N>],
    du2: &mut [F<N>],
) -> bool {
    for i in 0..n {
        dd[i] = d[i] - s;
    }
    for i in 0..n - 1 {
        dl[i] = e[i];
        du[i] = e[i];
    }
    for i in 0..n.saturating_sub(2) {
        du2[i] = F::zero();
    }
    for i in 0..n - 1 {
        if dd[i].abs() >= dl[i].abs() {
            if dd[i] != F::zero() {
                let fact = dl[i] / dd[i];
                dd[i + 1] -= fact * du[i];
                if i + 1 < n - 1 {
                    // For tridiagonal input du2[i] is zero on entry to this
                    // step; retain the general banded elimination identity.
                    du[i + 1] -= fact * du2[i];
                }
                b[i + 1] -= fact * b[i];
                dl[i] = fact;
            } else {
                dl[i] = F::zero();
            }
        } else {
            let fact = dd[i] / dl[i];
            dd[i] = dl[i];
            let temp = dd[i + 1];
            dd[i + 1] = du[i] - fact * temp;
            if i + 1 < n - 1 {
                let next = du[i + 1];
                du[i + 1] = du2[i] - fact * next;
                du2[i] = next;
            } else {
                du2[i] = F::zero();
            }
            du[i] = temp;
            dl[i] = fact;
            b.swap(i, i + 1);
            b[i + 1] -= dl[i] * b[i];
        }
    }
    if (0..n).any(|i| dd[i] == F::zero()) {
        return false;
    }
    b[n - 1] /= dd[n - 1];
    if n >= 2 {
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / dd[n - 2];
        for i in (0..n - 2).rev() {
            b[i] = (b[i] - du[i] * b[i + 1] - du2[i] * b[i + 2]) / dd[i];
        }
    }
    true
}

#[cfg(test)]
std::thread_local! {
    pub(super) static EIGVAL_STEPS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

// The k-th smallest eigenvalue (0-based) of the tridiagonal (d, e).
// Sturm-sequence bisection first isolates a bracket containing only that
// eigenvalue, then Rayleigh quotient iteration on the same tridiagonal
// polishes it.  Sturm counts verify the result, so failure is detected
// and the caller can fall back to the full QL sweep.  `scratch` needs
// at least 6n cells and is left clobbered.
pub(super) fn tridiag_eigval_at<const N: usize>(
    d: &[F<N>],
    e: &[F<N>],
    n: usize,
    k: usize,
    scratch: &mut [F<N>],
) -> Option<F<N>> {
    #[cfg(test)]
    EIGVAL_STEPS.with(|v| v.set((0, 0)));
    if n == 1 {
        return (k == 0).then_some(d[0]);
    }
    // Gershgorin radius of the tridiagonal.
    let mut ger = d[0].abs() + e[0].abs();
    for i in 1..n {
        let mut r = d[i].abs() + e[i - 1].abs();
        if i + 1 < n {
            r += e[i].abs();
        }
        if r > ger {
            ger = r;
        }
    }
    if ger == F::zero() {
        return Some(F::zero());
    }
    let (mut lo, mut hi) = (-ger, ger);
    // Ensure the open-from-below Sturm bracket strictly encloses the k-th
    // eigenvalue even when an extreme eigenvalue equals ±ger (e.g. diagonal).
    let pad = (ger * F::epsilon() * num::<N>(4)).max(F::min_positive_value());
    if sturm_count(d, e, n, hi) <= k {
        hi += pad;
    }
    if sturm_count(d, e, n, lo) > k {
        lo -= pad;
    }
    // Isolate: keep count(lo) <= k and count(hi) >= k+1 until the bracket
    // holds exactly one eigenvalue.
    // This is a fast path: spend at most 32 halvings on isolation (a
    // 2^-32 fraction of the initial bracket). More tightly clustered or
    // repeated roots use the full QL sweep, at the original precision.
    let max_bisect = 32;
    for _ in 0..max_bisect {
        if sturm_count(d, e, n, hi).saturating_sub(sturm_count(d, e, n, lo)) <= 1 {
            break;
        }
        #[cfg(test)]
        EIGVAL_STEPS.with(|v| {
            let (b, r) = v.get();
            v.set((b + 1, r));
        });
        let mid = (lo + hi) / num::<N>(2);
        if mid == lo || mid == hi {
            break;
        }
        if sturm_count(d, e, n, mid) > k {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    if sturm_count(d, e, n, hi).saturating_sub(sturm_count(d, e, n, lo)) != 1 {
        return None;
    }
    // Rayleigh quotient iteration: solve (T - μI)ŷ = y, μ += ŷᵀy/ŷᵀŷ.
    let (y, rest) = scratch.split_at_mut(n);
    let (b, rest) = rest.split_at_mut(n);
    let (dl, rest) = rest.split_at_mut(n);
    let (dd, rest) = rest.split_at_mut(n);
    let (du, du2) = rest.split_at_mut(n);
    let mut mu = (lo + hi) / num::<N>(2);
    let inv_n = F::one() / num::<N>(n).sqrt();
    y.fill(inv_n);
    let eps = F::epsilon();
    for _ in 0..32 {
        #[cfg(test)]
        EIGVAL_STEPS.with(|v| {
            let (b, r) = v.get();
            v.set((b, r + 1));
        });
        b.copy_from_slice(y);
        if !tridiag_solve(d, e, n, mu, b, dl, dd, du, du2) {
            break; // exact singular pivot: μ is already an eigenvalue
        }
        let mut numer = F::zero();
        let mut denom = F::zero();
        for i in 0..n {
            numer += b[i] * y[i];
            denom += b[i] * b[i];
        }
        if denom == F::zero() {
            return None;
        }
        // Keep the isolating bracket: unconstrained RQI can converge to
        // a different eigenvalue. An escaping trial uses bisection instead.
        if sturm_count(d, e, n, mu) > k {
            hi = hi.min(mu);
        } else {
            lo = lo.max(mu);
        }
        let step = numer / denom;
        let trial = mu + step;
        let safeguarded = trial < lo || trial > hi;
        mu = if safeguarded {
            (lo + hi) / num::<N>(2)
        } else {
            trial
        };
        let inv = F::one() / denom.sqrt();
        for i in 0..n {
            y[i] = b[i] * inv;
        }
        if !safeguarded && step.abs() <= eps * (mu.abs() + ger) {
            break;
        }
    }
    // Verify: exactly k eigenvalues below and k+1 at-or-below the answer
    // within a few ulps of the Gershgorin scale.
    let delta = eps * ger * num::<N>(8);
    if sturm_count(d, e, n, mu - delta) == k && sturm_count(d, e, n, mu + delta) == k + 1 {
        Some(mu)
    } else {
        None
    }
}

impl<const N: usize> XsyevrScalar for F<N> {
    fn xsyevr(
        job: u8,
        range: u8,
        uplo: u8,
        n: i32,
        a: &mut [Self],
        lda: i32,
        vl: Self,
        vu: Self,
        il: i32,
        iu: i32,
        abstol: Self,
        m: &mut i32,
        w: &mut [Self],
        z: &mut [Self],
        ldz: i32,
        isuppz: &mut [i32],
        work: &mut [Self],
        lwork: i32,
        iwork: &mut [i32],
        liwork: i32,
        info: &mut i32,
    ) {
        let job = upper(job);
        let range = upper(range);
        *m = 0;
        *info = if !matches!(job, b'N' | b'V') {
            -1
        } else if !matches!(range, b'A' | b'V' | b'I') {
            -2
        } else if !tri(uplo) {
            -3
        } else if n < 0 {
            -4
        } else if lda < n.max(1) {
            -6
        } else if range == b'V' && n > 0 && vu <= vl {
            -8
        } else if range == b'I' && (il < 1 || il > n.max(1)) {
            -9
        } else if range == b'I' && (iu < n.min(il) || iu > n) {
            -10
        } else if ldz < 1 || (job == b'V' && ldz < n) {
            -15
        } else if work.is_empty() || lwork < -1 || (lwork != -1 && liwork != -1 && lwork < 1) {
            -18
        } else if iwork.is_empty() || liwork < -1 || (lwork != -1 && liwork != -1 && liwork < 1) {
            -20
        } else {
            0
        };
        if *info != 0 {
            return;
        }
        let nn = n as usize;
        // Owned scratch: b (n²) + d/e (2n) + v/p (2n), plus taus (n)
        // and Q (n²) for vectors, or a 7n single-index block (Sturm + RQI).
        let indexed = job == b'N' && range == b'I' && il == iu;
        let Some(required) = nn
            .checked_mul(nn)
            .and_then(|cells| cells.checked_mul(if job == b'V' { 2 } else { 1 }))
            .and_then(|cells| {
                cells.checked_add(nn.checked_mul(if job == b'V' {
                    5
                } else if indexed {
                    11
                } else {
                    4
                })?)
            })
            .map(|cells| cells.max(1))
            .filter(|&cells| cells <= i32::MAX as usize)
        else {
            *info = -18;
            return;
        };
        let integer_required = nn.max(1);
        work[0] = num::<N>(required);
        iwork[0] = integer_required as i32;
        if lwork == -1 || liwork == -1 {
            return;
        }
        if lwork < required as i32 || work.len() < lwork as usize {
            *info = -18;
            return;
        }
        if liwork < integer_required as i32 || iwork.len() < liwork as usize {
            *info = -20;
            return;
        }
        if !valid(a.len(), n, n, lda) {
            *info = -5;
            return;
        }
        if w.len() < n as usize {
            *info = -13;
            return;
        }
        let mut tail = &mut work[..required];
        let b = take_work(&mut tail, nn * nn);
        let d = take_work(&mut tail, nn);
        let e = take_work(&mut tail, nn);
        let scratch = take_work(&mut tail, 2 * nn);
        let taus = take_work(&mut tail, if job == b'V' { nn } else { 0 });
        let idx = take_work(&mut tail, if indexed { 7 * nn } else { 0 });
        let q = if job == b'V' {
            take_work(&mut tail, nn * nn)
        } else {
            &mut tail[..0]
        };
        let mut scale = Self::zero();
        for j in 0..nn {
            for i in 0..nn {
                let x = sym(a, lda as usize, i, j, uplo);
                if !x.is_finite() {
                    *info = 1;
                    return;
                }
                b[i + j * nn] = x;
                if x.abs() > scale {
                    scale = x.abs();
                }
            }
        }
        if scale_checked(b, scale).is_err() {
            *info = 1;
            return;
        }
        tridiagonalize(b, nn, d, e, taus, scratch);
        if indexed {
            // Single eigenvalue by index: Sturm isolation plus RQI polish,
            // verified by Sturm counts.  (d, e) are read-only here, so a
            // failure can fall through to the full QL sweep below.
            match tridiag_eigval_at(d, e, nn, (il - 1) as usize, idx) {
                Some(v) => {
                    w[0] = v * scale;
                    *m = 1;
                    work[0] = num::<N>(required);
                    iwork[0] = integer_required as i32;
                    return;
                }
                None => {}
            }
        }
        // ABSTOL is accepted for LAPACK signature compatibility but must not
        // loosen the eps-based deflation criterion inside the QL iteration.
        let _ = abstol;
        if job == b'V' && nn >= 24 && dc::tridiagonal_dc_eig(d, e, q, nn).is_ok() {
            apply_q_left(b, nn, taus, q);
        } else {
            if job == b'V' {
                form_q(b, nn, taus, q);
            }
            if tridiagonal_ql(d, e, q, nn).is_err() || !d[..nn].iter().all(|v| v.is_finite()) {
                *info = 1;
                return;
            }
        }
        let order = &mut iwork[..nn];
        for (i, p) in order.iter_mut().enumerate() {
            *p = i as i32;
        }
        order.sort_unstable_by(|&i, &j| {
            let (i, j) = (i as usize, j as usize);
            d[i].partial_cmp(&d[j])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(i.cmp(&j))
        });
        let selected = |k: usize, p: usize| {
            range == b'A'
                || (range == b'I' && k + 1 >= il as usize && k + 1 <= iu as usize)
                || (range == b'V' && d[p] * scale > vl && d[p] * scale <= vu)
        };
        let count = order
            .iter()
            .enumerate()
            .filter(|&(k, &p)| selected(k, p as usize))
            .count();
        if job == b'V' && (!valid(z.len(), n, count as i32, ldz) || isuppz.len() < 2 * count) {
            *info = -14;
            return;
        }
        let mut j = 0;
        for (k, &p) in order.iter().enumerate() {
            let p = p as usize;
            if !selected(k, p) {
                continue;
            }
            w[j] = d[p] * scale;
            if job == b'V' {
                for i in 0..nn {
                    z[i + j * ldz as usize] = q[i + p * nn];
                }
                isuppz[2 * j] = 1;
                isuppz[2 * j + 1] = n;
            }
            j += 1;
        }
        *m = count as i32;
        work[0] = num::<N>(required);
        iwork[0] = integer_required as i32;
    }
}
