//! Blocked Householder QR (`M = Q R`) accelerated by `RNS-BLAS` `gemm`.
//!
//! Uses the Schreiber–Van Loan compact WY representation `I - V T Vᵀ` with
//! panel width `NB = 64` so ~95% of floating-point work executes inside
//! hardware-BLAS-accelerated exact RNS `gemm` while preserving the unconditional
//! backward stability of Householder reflections (no squaring of κ(M)).

use super::*;
use num_traits::One;

/// Panel width for compact-WY Householder blocking.
const NB: usize = 64;

/// Exact fallback `op(A) * op(B)` when `rns_blas::gemm` declines an extreme-spread operand.
#[allow(clippy::too_many_arguments)]
fn gemm_or_fallback<const N: usize>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    b: &[F<N>],
    ldb: usize,
    pool: Option<&rayon::ThreadPool>,
    out: &mut [F<N>],
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out[..m * n].fill(F::zero());
        return;
    }
    if gemm(ta, tb, m, n, k, a, lda, b, ldb, false, pool, out, None) {
        return;
    }
    let ta_t = ta.to_ascii_uppercase() == b'T';
    let tb_t = tb.to_ascii_uppercase() == b'T';
    let compute_col = |(j, col_out): (usize, &mut [F<N>])| {
        if ta_t && !tb_t {
            let b_col = &b[j * ldb..j * ldb + k];
            for (i, dst) in col_out.iter_mut().enumerate() {
                let a_col = &a[i * lda..i * lda + k];
                *dst = F::<N>::dot_slices(a_col, b_col);
            }
        } else {
            for (i, dst) in col_out.iter_mut().enumerate() {
                *dst = F::<N>::dot_fma((0..k).map(|p| {
                    let ia = if ta_t { p + i * lda } else { i + p * lda };
                    let ib = if tb_t { j + p * ldb } else { p + j * ldb };
                    (&a[ia], &b[ib])
                }));
            }
        }
    };
    match pool {
        Some(p) if p.current_num_threads() > 1 && n >= 4 => {
            p.install(|| out[..m * n].par_chunks_mut(m).enumerate().for_each(compute_col));
        }
        _ => {
            out[..m * n].chunks_mut(m).enumerate().for_each(compute_col);
        }
    }
}

/// Thin Blocked Householder QR factorization `M = Q R` of a column-major `m × n`
/// matrix (`m >= n`) in fixed-width arbitrary precision `MpFloat<N>`.
///
/// On success (`true`):
/// - `a` (`m * n`, column-major) is overwritten in-place with orthonormal `Q` (`Qᵀ Q = I_n`).
/// - `r_out` (`n * n`, column-major) contains upper-triangular `R` with `R_{ii} > 0`.
///
/// Returns `false` if `m < n` or a numerically zero / non-finite pivot is encountered.
pub fn blocked_householder_qr<const N: usize>(
    m: usize,
    n: usize,
    a: &mut [F<N>],
    r_out: &mut [F<N>],
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    if m < n || m.checked_mul(n) != Some(a.len()) || n.checked_mul(n) != Some(r_out.len()) {
        return false;
    }
    if n == 0 {
        return true;
    }

    let n_panels = n.div_ceil(NB);
    let mut t_panels: Vec<(usize, usize, Vec<F<N>>)> = Vec::with_capacity(n_panels);
    let mut v_mat: Vec<F<N>> = vec![F::zero(); m * NB.min(n)];
    let mut z = [F::<N>::zero(); NB];
    let mut w1: Vec<F<N>> = Vec::new();
    let mut w2: Vec<F<N>> = Vec::new();
    let mut delta: Vec<F<N>> = Vec::new();

    // ---- Forward pass: blocked Householder factorization into in-place `V` + `R` ----
    let mut j0 = 0usize;
    while j0 < n {
        let b = NB.min(n - j0);
        let rem_rows = m - j0;
        let rem_cols = n - (j0 + b);

        // Build compact-WY `(V, T)` on panel columns `j0..j0+b` reusing `v_mat`.
        let v_panel = &mut v_mat[..rem_rows * b];
        let mut t_mat = vec![F::<N>::zero(); b * b];

        for k in 0..b {
            let col = j0 + k;
            let row0 = j0 + k;
            let len = m - row0;
            let col_slice = &a[col * m + row0..(col + 1) * m];
            let norm_sq = F::<N>::dot_slices(col_slice, col_slice);
            let norm = norm_sq.sqrt();
            if !norm.is_finite() || norm <= F::<N>::zero() {
                return false;
            }
            let x0 = col_slice[0];
            let alpha = if x0 >= F::<N>::zero() { -norm } else { norm };
            let v0 = x0 - alpha;
            let inv_v0 = v0.recip();
            let tau = -v0 / alpha;

            // Populate unit Householder vector `v_k` in `v_panel[k..rem_rows, k]`
            // and store reflector tail in `a[row0+1..m, col]` with `R_{col,col} = alpha`.
            let v_col = &mut v_panel[k * rem_rows..(k + 1) * rem_rows];
            v_col[..k].fill(F::<N>::zero());
            v_col[k] = F::<N>::one();
            for i in 1..len {
                v_col[k + i] = col_slice[i] * inv_v0;
            }
            a[col * m + row0] = alpha;
            a[col * m + row0 + 1..(col + 1) * m].copy_from_slice(&v_col[k + 1..rem_rows]);

            // Apply `H_k = I - tau * v_k v_kᵀ` to remaining columns within this panel.
            let v_tail = &v_panel[k * rem_rows + k..(k + 1) * rem_rows];
            if k + 1 < b {
                let panel_rest = &mut a[(col + 1) * m..(j0 + b) * m];
                let apply_col = |c_slice: &mut [F<N>]| {
                    let sub = &mut c_slice[row0..m];
                    let dot = F::<N>::dot_slices(v_tail, sub);
                    let sc = tau * dot;
                    for (dst, &vi) in sub.iter_mut().zip(v_tail) {
                        *dst = *dst - sc * vi;
                    }
                };
                match pool {
                    Some(p)
                        if p.current_num_threads() > 1
                            && b - k - 1 >= 4
                            && qr_tasks::<N>(len, b - k - 1) > 1 =>
                    {
                        p.install(|| panel_rest.par_chunks_mut(m).for_each(apply_col));
                    }
                    _ => panel_rest.chunks_mut(m).for_each(apply_col),
                }
            }

            // Update compact `T`: `T[0..k, k] = -tau * T[0..k, 0..k] * (V[:, 0..k]ᵀ v_k)`, `T[k, k] = tau`.
            if k > 0 {
                for r in 0..k {
                    let vr = &v_panel[r * rem_rows + k..(r + 1) * rem_rows];
                    z[r] = F::<N>::dot_slices(vr, v_tail);
                }
                let neg_tau = -tau;
                for i in 0..k {
                    let mut acc = F::<N>::zero();
                    for r in i..k {
                        acc = acc + t_mat[i + r * b] * z[r];
                    }
                    t_mat[i + k * b] = neg_tau * acc;
                }
            }
            t_mat[k + k * b] = tau;
        }

        // Trailing update via `RNS-BLAS`: `A_trail -= V * (Tᵀ * (Vᵀ * A_trail))`.
        if rem_cols > 0 {
            let trail_off = (j0 + b) * m + j0;
            w1.resize(b * rem_cols, F::zero());
            gemm_or_fallback(
                b'T',
                b'N',
                b,
                rem_cols,
                rem_rows,
                v_panel,
                rem_rows,
                &a[trail_off..],
                m,
                pool,
                &mut w1,
            );
            // `w2 = Tᵀ * w1` (column `i` of upper-triangular `T` is contiguous `0..=i`).
            w2.resize(b * rem_cols, F::zero());
            let apply_tt = |(c, w2_col): (usize, &mut [F<N>])| {
                let w1_col = &w1[c * b..(c + 1) * b];
                for (i, dst) in w2_col.iter_mut().enumerate() {
                    *dst = F::<N>::dot_slices(&t_mat[i * b..i * b + i + 1], &w1_col[..i + 1]);
                }
            };
            match pool {
                Some(p) if p.current_num_threads() > 1 && rem_cols >= 8 => {
                    p.install(|| w2[..b * rem_cols].par_chunks_mut(b).enumerate().for_each(apply_tt));
                }
                _ => w2[..b * rem_cols].chunks_mut(b).enumerate().for_each(apply_tt),
            }

            delta.resize(rem_rows * rem_cols, F::zero());
            gemm_or_fallback(
                b'N',
                b'N',
                rem_rows,
                rem_cols,
                b,
                v_panel,
                rem_rows,
                &w2,
                b,
                pool,
                &mut delta,
            );

            let trail_slice = &mut a[(j0 + b) * m..n * m];
            let sub_col = |(c, a_col): (usize, &mut [F<N>])| {
                let d_col = &delta[c * rem_rows..(c + 1) * rem_rows];
                for (dst, &dv) in a_col[j0..m].iter_mut().zip(d_col) {
                    *dst = *dst - dv;
                }
            };
            match pool {
                Some(p) if p.current_num_threads() > 1 && rem_cols >= 8 => {
                    p.install(|| trail_slice.par_chunks_mut(m).enumerate().for_each(sub_col));
                }
                _ => trail_slice.chunks_mut(m).enumerate().for_each(sub_col),
            }
        }

        t_panels.push((j0, b, t_mat));
        j0 += b;
    }

    // Extract upper-triangular `R` before forming `Q` in place inside `a`.
    r_out.fill(F::zero());
    for j in 0..n {
        let a_col = &a[j * m..j * m + j + 1];
        r_out[j * n..j * n + j + 1].copy_from_slice(a_col);
    }

    // ---- In-place backward pass (`DORGQR`): overwrite `a` with thin `Q` ----
    // Inductive invariant before step `(j0, b)`: columns `j0+b..n` of `a` hold
    // `(H_{j0+b} ... H_{n-1})(:, j0+b..n)` with rows `0..j0+b` identically zero,
    // while columns `0..j0+b` still hold their stored Householder reflector tails.
    for (j0, b, t_mat) in t_panels.into_iter().rev() {
        let rem_rows = m - j0;
        let q_cols = n - j0;
        let rem_cols = q_cols - b;
        let v_panel = &mut v_mat[..rem_rows * b];
        for k in 0..b {
            let col = j0 + k;
            let v_col = &mut v_panel[k * rem_rows..(k + 1) * rem_rows];
            v_col[..k].fill(F::<N>::zero());
            v_col[k] = F::<N>::one();
            let tail_len = rem_rows - k - 1;
            if tail_len > 0 {
                v_col[k + 1..rem_rows]
                    .copy_from_slice(&a[col * m + j0 + k + 1..(col + 1) * m]);
            }
        }

        // Form `w2` (`b × q_cols`) = `T * Vᵀ * Q[j0..m, j0..n]`:
        // - Panel columns `0..b` act on `[I_b; 0]`, so `Vᵀ [I_b; 0] = V_1ᵀ` (unit upper
        //   triangular `b × b`) and `w2[:, 0..b] = T * V_1ᵀ` directly in O(b³/6).
        // - Trailing columns `b..q_cols` are zero on rows `j0..j0+b`, so
        //   `Vᵀ Q_trail = V_2ᵀ Q[j0+b..m, j0+b..n]` over `trail_rows = rem_rows - b`.
        w2.resize(b * q_cols, F::zero());
        for c in 0..b {
            let w2_col = &mut w2[c * b..(c + 1) * b];
            for i in 0..=c {
                let mut acc = t_mat[i + c * b];
                for r in i..c {
                    acc = acc + t_mat[i + r * b] * v_panel[c + r * rem_rows];
                }
                w2_col[i] = acc;
            }
            w2_col[c + 1..b].fill(F::<N>::zero());
        }

        if rem_cols > 0 {
            let trail_rows = rem_rows - b;
            if trail_rows > 0 {
                w1.resize(b * rem_cols, F::zero());
                let q2_off = (j0 + b) * m + (j0 + b);
                gemm_or_fallback(
                    b'T',
                    b'N',
                    b,
                    rem_cols,
                    trail_rows,
                    &v_panel[b..],
                    rem_rows,
                    &a[q2_off..n * m],
                    m,
                    pool,
                    &mut w1,
                );
                let apply_t = |(c, w2_col): (usize, &mut [F<N>])| {
                    let w1_col = &w1[c * b..(c + 1) * b];
                    for i in 0..b {
                        let mut acc = F::<N>::zero();
                        for r in i..b {
                            acc = acc + t_mat[i + r * b] * w1_col[r];
                        }
                        w2_col[i] = acc;
                    }
                };
                let w2_trail = &mut w2[b * b..b * q_cols];
                match pool {
                    Some(p) if p.current_num_threads() > 1 && rem_cols >= 8 => {
                        p.install(|| w2_trail.par_chunks_mut(b).enumerate().for_each(apply_t));
                    }
                    _ => w2_trail.chunks_mut(b).enumerate().for_each(apply_t),
                }
            } else {
                w2[b * b..b * q_cols].fill(F::<N>::zero());
            }
        }

        delta.resize(rem_rows * q_cols, F::zero());
        gemm_or_fallback(
            b'N',
            b'N',
            rem_rows,
            q_cols,
            b,
            v_panel,
            rem_rows,
            &w2,
            b,
            pool,
            &mut delta,
        );

        let q_slice = &mut a[j0 * m..n * m];
        let update_col = |(c, q_col): (usize, &mut [F<N>])| {
            let d_col = &delta[c * rem_rows..(c + 1) * rem_rows];
            if c < b {
                q_col[..j0].fill(F::<N>::zero());
                for (i, (dst, &dv)) in q_col[j0..m].iter_mut().zip(d_col).enumerate() {
                    *dst = if i == c { F::<N>::one() - dv } else { -dv };
                }
            } else {
                for (dst, &dv) in q_col[j0..j0 + b].iter_mut().zip(&d_col[..b]) {
                    *dst = -dv;
                }
                for (dst, &dv) in q_col[j0 + b..m].iter_mut().zip(&d_col[b..rem_rows]) {
                    *dst = *dst - dv;
                }
            }
        };
        match pool {
            Some(p) if p.current_num_threads() > 1 && q_cols >= 8 => {
                p.install(|| q_slice.par_chunks_mut(m).enumerate().for_each(update_col));
            }
            _ => q_slice.chunks_mut(m).enumerate().for_each(update_col),
        }
    }

    // Normalize diagonal signs in place so `R_{ii} > 0` (standard QR convention).
    let neg_sign: Vec<bool> = (0..n).map(|i| r_out[i + i * n] < F::<N>::zero()).collect();
    if neg_sign.iter().any(|&neg| neg) {
        for i in 0..n {
            if neg_sign[i] {
                for j in i..n {
                    r_out[i + j * n] = -r_out[i + j * n];
                }
            }
        }
        let flip_q = |(j, q_col): (usize, &mut [F<N>])| {
            if neg_sign[j] {
                for v in q_col.iter_mut() {
                    *v = -*v;
                }
            }
        };
        match pool {
            Some(p) if p.current_num_threads() > 1 && n >= 8 => {
                p.install(|| a.par_chunks_mut(m).enumerate().for_each(flip_q));
            }
            _ => a.chunks_mut(m).enumerate().for_each(flip_q),
        }
    }

    true
}

// One reflector has a dot and an update per remaining column. Reflectors
// in a panel are sequential, so count a single wave, not the entire QR.
fn qr_tasks<const N: usize>(m: usize, n: usize) -> usize {
    use sdpx_arithmetic::inner_parallel::weight;
    // These wrappers create a new pool per call. Spawning OS threads costs
    // more than splitting a panel on the existing solver pool.
    const POOL_GRAIN: u128 = 1 << 15;
    let Some(area) = m.checked_mul(n) else { return 1 };
    let work = 2 * area as u128 * weight(N * 64);
    (work / POOL_GRAIN).min(n as u128).max(1) as usize
}

fn build_qr_pool<const N: usize>(
    m: usize,
    n: usize,
    max_threads: usize,
) -> Option<rayon::ThreadPool> {
    let tasks = qr_tasks::<N>(m, n);
    if tasks <= 1 || max_threads == 1 {
        return None;
    }
    let threads = if max_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        max_threads
    }
    .min(tasks);
    if threads <= 1 {
        return None;
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()
}

/// Convenience wrapper for [`blocked_householder_qr`] with a temporary pool
/// of up to `max_threads` workers (`0` = automatic, `1` = serial).
pub fn blocked_householder_qr_threaded<const N: usize>(
    m: usize,
    n: usize,
    a: &mut [F<N>],
    r_out: &mut [F<N>],
    max_threads: usize,
) -> bool {
    let pool = build_qr_pool::<N>(m, n, max_threads);
    blocked_householder_qr(m, n, a, r_out, pool.as_ref())
}

/// Binary-wire wrapper for [`blocked_householder_qr`] that shares a single
/// Rayon pool across parallel column wire-decoding, QR factorization, and
/// parallel column wire-encoding.
pub fn blocked_householder_qr_wire_threaded<const N: usize>(
    m: usize,
    n: usize,
    a_bytes: &mut [u8],
    r_bytes: &mut [u8],
    max_threads: usize,
) -> Result<(), &'static str> {
    use sdpx_arithmetic::Scalar;
    if m < n {
        return Err("QR requires m >= n");
    }
    let size = F::<N>::wire_size().ok_or("scalar has no binary wire encoding")?;
    let mn = m.checked_mul(n).ok_or("QR dimensions overflow")?;
    let nn = n.checked_mul(n).ok_or("QR R dimensions overflow")?;
    if a_bytes.len() != mn.checked_mul(size).ok_or("QR A wire byte length overflow")? {
        return Err("QR A wire buffer length mismatch");
    }
    if r_bytes.len() != nn.checked_mul(size).ok_or("QR R wire byte length overflow")? {
        return Err("QR R wire buffer length mismatch");
    }
    if n == 0 {
        return Ok(());
    }

    let pool = build_qr_pool::<N>(m, n, max_threads);
    let mut a = vec![F::<N>::zero(); mn];
    let col_bytes = m * size;
    let decode_col = |(src_col, dst_col): (&[u8], &mut [F<N>])| -> Result<(), &'static str> {
        for (chunk, dst) in src_col.chunks_exact(size).zip(dst_col.iter_mut()) {
            *dst = F::<N>::read_wire(chunk).ok_or("corrupt QR wire scalar")?;
        }
        Ok(())
    };
    match pool.as_ref() {
        Some(p) if n >= 4 => p.install(|| {
            a_bytes
                .par_chunks_exact(col_bytes)
                .zip(a.par_chunks_exact_mut(m))
                .try_for_each(decode_col)
        })?,
        _ => a_bytes
            .chunks_exact(col_bytes)
            .zip(a.chunks_exact_mut(m))
            .try_for_each(decode_col)?,
    }

    let mut r = vec![F::<N>::zero(); nn];
    if !blocked_householder_qr(m, n, &mut a, &mut r, pool.as_ref()) {
        return Err("QR factorization failed (rank-deficient or non-finite input)");
    }

    let encode_q_col = |(dst_col, src_col): (&mut [u8], &[F<N>])| -> Result<(), &'static str> {
        for (dst, &val) in dst_col.chunks_exact_mut(size).zip(src_col.iter()) {
            if !val.write_wire(dst) {
                return Err("failed to encode QR Q wire scalar");
            }
        }
        Ok(())
    };
    let r_col_bytes = n * size;
    let encode_r_col = |(dst_col, src_col): (&mut [u8], &[F<N>])| -> Result<(), &'static str> {
        for (dst, &val) in dst_col.chunks_exact_mut(size).zip(src_col.iter()) {
            if !val.write_wire(dst) {
                return Err("failed to encode QR R wire scalar");
            }
        }
        Ok(())
    };
    match pool.as_ref() {
        Some(p) if n >= 4 => {
            p.install(|| {
                a_bytes
                    .par_chunks_exact_mut(col_bytes)
                    .zip(a.par_chunks_exact(m))
                    .try_for_each(encode_q_col)?;
                r_bytes
                    .par_chunks_exact_mut(r_col_bytes)
                    .zip(r.par_chunks_exact(n))
                    .try_for_each(encode_r_col)
            })?;
        }
        _ => {
            a_bytes
                .chunks_exact_mut(col_bytes)
                .zip(a.chunks_exact(m))
                .try_for_each(encode_q_col)?;
            r_bytes
                .chunks_exact_mut(r_col_bytes)
                .zip(r.chunks_exact(n))
                .try_for_each(encode_r_col)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qr_pool_tracks_independent_work() {
        assert!(build_qr_pool::<4>(18, 12, 0).is_none());
        assert!(build_qr_pool::<4>(32, 20, 8).is_none());
        assert!(build_qr_pool::<4>(512, 256, 1).is_none());
        assert!(qr_tasks::<4>(75, 68) >= 2);
        assert!(qr_tasks::<8>(256, 8) <= 8);
    }

    #[test]
    fn qr_strided_fallback_preserves_cancellation() {
        let one = F::<4>::one();
        let hi = one.scale_pow2(MAX_SPREAD + 5);
        let mut out = [F::<4>::zero(); 2];
        let a = [hi, one, one, -one, -hi, one];
        gemm_or_fallback(b'N', b'N', 2, 1, 3, &a, 2, &[one; 3], 3, None, &mut out);
        assert_eq!(out, [one, one]);
    }
}
