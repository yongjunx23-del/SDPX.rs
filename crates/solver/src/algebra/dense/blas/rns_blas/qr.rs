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
                let mut acc = F::<N>::zero();
                for p in 0..k {
                    let av = if ta_t { a[p + i * lda] } else { a[i + p * lda] };
                    let bv = if tb_t { b[j + p * ldb] } else { b[p + j * ldb] };
                    acc = acc + av * bv;
                }
                *dst = acc;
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
/// - `a` (`m * n`, column-major) is overwritten with orthonormal `Q` (`Qᵀ Q = I_n`).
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
    if m < n || a.len() != m * n || r_out.len() != n * n {
        return false;
    }
    if n == 0 {
        return true;
    }

    let n_panels = n.div_ceil(NB);
    let mut t_panels: Vec<(usize, usize, Vec<F<N>>)> = Vec::with_capacity(n_panels);
    let mut w1: Vec<F<N>> = Vec::new();
    let mut w2: Vec<F<N>> = Vec::new();
    let mut delta: Vec<F<N>> = Vec::new();

    #[cfg(feature = "cuda")]
    let mut gpu_mat = if N <= 16
        && m >= 256
        && n >= 128
        && m.saturating_mul(n).saturating_mul(n) >= sdpx_cuda::min_mpfr_work(N)
        && sdpx_cuda::available()
    {
        sdpx_cuda::GpuMpfrMat::new::<N>(m, n).and_then(|mut gm| {
            gm.upload_rect(0, 0, m, n, a, m).then_some(gm)
        })
    } else {
        None
    };

    // ---- Forward pass: blocked Householder factorization into in-place `V` + `R` ----
    let mut j0 = 0usize;
    while j0 < n {
        let b = NB.min(n - j0);
        let rem_rows = m - j0;
        let rem_cols = n - (j0 + b);

        #[cfg(feature = "cuda")]
        if j0 > 0 {
            if let Some(gm) = gpu_mat.as_ref() {
                if !gm.download_rect(0, j0, m, b, &mut a[j0 * m..(j0 + b) * m], m) {
                    return false;
                }
            }
        }

        // Build compact-WY `(V, T)` on panel columns `j0..j0+b`.
        let mut v_mat = vec![F::<N>::zero(); rem_rows * b];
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

            // Populate unit Householder vector `v_k` in `v_mat[k..rem_rows, k]`
            // and store reflector tail in `a[row0+1..m, col]` with `R_{col,col} = alpha`.
            let v_col = &mut v_mat[k * rem_rows..(k + 1) * rem_rows];
            v_col[k] = F::<N>::one();
            for i in 1..len {
                v_col[k + i] = col_slice[i] * inv_v0;
            }
            a[col * m + row0] = alpha;
            a[col * m + row0 + 1..(col + 1) * m].copy_from_slice(&v_col[k + 1..rem_rows]);

            // Apply `H_k = I - tau * v_k v_kᵀ` to remaining columns within this panel.
            let v_tail = &v_mat[k * rem_rows + k..(k + 1) * rem_rows];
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
                    Some(p) if p.current_num_threads() > 1 && (b - k - 1) >= 4 => {
                        p.install(|| panel_rest.par_chunks_mut(m).for_each(apply_col));
                    }
                    _ => panel_rest.chunks_mut(m).for_each(apply_col),
                }
            }

            // Update compact `T`: `T[0..k, k] = -tau * T[0..k, 0..k] * (V[:, 0..k]ᵀ v_k)`, `T[k, k] = tau`.
            if k > 0 {
                let mut z = vec![F::<N>::zero(); k];
                for r in 0..k {
                    let vr = &v_mat[r * rem_rows + k..(r + 1) * rem_rows];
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
            #[cfg(feature = "cuda")]
            let gpu_updated = if let Some(gm) = gpu_mat.as_mut() {
                if gm.qr_update(j0, j0 + b, rem_rows, rem_cols, b, &v_mat, &t_mat, true) {
                    true
                } else {
                    // Fallback to CPU for remaining panels: sync trailing cols from VRAM.
                    let _ = gm.download_rect(
                        0,
                        j0 + b,
                        m,
                        rem_cols,
                        &mut a[(j0 + b) * m..n * m],
                        m,
                    );
                    gpu_mat = None;
                    false
                }
            } else {
                false
            };
            #[cfg(not(feature = "cuda"))]
            let gpu_updated = false;
            if !gpu_updated {
            let trail_off = (j0 + b) * m + j0;
            w1.resize(b * rem_cols, F::zero());
            gemm_or_fallback(
                b'T',
                b'N',
                b,
                rem_cols,
                rem_rows,
                &v_mat,
                rem_rows,
                &a[trail_off..],
                m,
                pool,
                &mut w1,
            );
            // `w2 = Tᵀ * w1` (T is upper triangular -> Tᵀ is lower triangular).
            w2.resize(b * rem_cols, F::zero());
            let apply_tt = |(c, w2_col): (usize, &mut [F<N>])| {
                let w1_col = &w1[c * b..(c + 1) * b];
                for i in 0..b {
                    let mut acc = F::<N>::zero();
                    for r in 0..=i {
                        acc = acc + t_mat[r + i * b] * w1_col[r];
                    }
                    w2_col[i] = acc;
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
                &v_mat,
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
        }

        t_panels.push((j0, b, t_mat));
        j0 += b;
    }

    // Extract upper-triangular `R` before overwriting `a` with `Q`.
    r_out.fill(F::zero());
    for j in 0..n {
        let a_col = &a[j * m..j * m + j + 1];
        r_out[j * n..j * n + j + 1].copy_from_slice(a_col);
    }

    // ---- Backward pass (`DORGQR`): form explicit thin `Q = H_0 ... H_{n-1} [I_n; 0]` ----
    #[cfg(feature = "cuda")]
    let mut q_from_gpu = false;
    #[cfg(not(feature = "cuda"))]
    let q_from_gpu = false;

    let mut q: Vec<F<N>> = Vec::new();
    #[cfg(feature = "cuda")]
    if let Some(mut gm) = gpu_mat {
        if gm.set_identity() {
            let mut ok_bwd = true;
            for &(j0, b, ref t_mat) in t_panels.iter().rev() {
                let rem_rows = m - j0;
                let q_cols = n - j0;
                let mut v_mat = vec![F::<N>::zero(); rem_rows * b];
                for k in 0..b {
                    let col = j0 + k;
                    let v_col = &mut v_mat[k * rem_rows..(k + 1) * rem_rows];
                    v_col[k] = F::<N>::one();
                    let tail_len = rem_rows - k - 1;
                    if tail_len > 0 {
                        v_col[k + 1..rem_rows]
                            .copy_from_slice(&a[col * m + j0 + k + 1..(col + 1) * m]);
                    }
                }
                if !gm.qr_update(j0, j0, rem_rows, q_cols, b, &v_mat, t_mat, false) {
                    ok_bwd = false;
                    break;
                }
            }
            if ok_bwd && gm.download_rect(0, 0, m, n, a, m) {
                q_from_gpu = true;
            }
        }
    }

    if !q_from_gpu {
    q.resize(m * n, F::<N>::zero());
    for i in 0..n {
        q[i + i * m] = F::<N>::one();
    }

    for (j0, b, t_mat) in t_panels.into_iter().rev() {
        let rem_rows = m - j0;
        let q_cols = n - j0;
        let mut v_mat = vec![F::<N>::zero(); rem_rows * b];
        for k in 0..b {
            let col = j0 + k;
            let v_col = &mut v_mat[k * rem_rows..(k + 1) * rem_rows];
            v_col[k] = F::<N>::one();
            let tail_len = rem_rows - k - 1;
            if tail_len > 0 {
                v_col[k + 1..rem_rows]
                    .copy_from_slice(&a[col * m + j0 + k + 1..(col + 1) * m]);
            }
        }

        // Apply `I - V T Vᵀ` to `Q[j0..m, j0..n]` via `RNS-BLAS`.
        let q_off = j0 * m + j0;
        w1.resize(b * q_cols, F::zero());
        gemm_or_fallback(
            b'T',
            b'N',
            b,
            q_cols,
            rem_rows,
            &v_mat,
            rem_rows,
            &q[q_off..],
            m,
            pool,
            &mut w1,
        );
        // `w2 = T * w1` (T is upper triangular).
        w2.resize(b * q_cols, F::zero());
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
        match pool {
            Some(p) if p.current_num_threads() > 1 && q_cols >= 8 => {
                p.install(|| w2[..b * q_cols].par_chunks_mut(b).enumerate().for_each(apply_t));
            }
            _ => w2[..b * q_cols].chunks_mut(b).enumerate().for_each(apply_t),
        }

        delta.resize(rem_rows * q_cols, F::zero());
        gemm_or_fallback(
            b'N',
            b'N',
            rem_rows,
            q_cols,
            b,
            &v_mat,
            rem_rows,
            &w2,
            b,
            pool,
            &mut delta,
        );

        let q_slice = &mut q[j0 * m..n * m];
        let sub_col = |(c, q_col): (usize, &mut [F<N>])| {
            let d_col = &delta[c * rem_rows..(c + 1) * rem_rows];
            for (dst, &dv) in q_col[j0..m].iter_mut().zip(d_col) {
                *dst = *dst - dv;
            }
        };
        match pool {
            Some(p) if p.current_num_threads() > 1 && q_cols >= 8 => {
                p.install(|| q_slice.par_chunks_mut(m).enumerate().for_each(sub_col));
            }
            _ => q_slice.chunks_mut(m).enumerate().for_each(sub_col),
        }
    }
    }

    // Normalize diagonal signs so `R_{ii} > 0` (matching standard QR convention).
    let neg_sign: Vec<bool> = (0..n).map(|i| r_out[i + i * n] < F::<N>::zero()).collect();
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
    let q_target: &mut [F<N>] = if q_from_gpu { a } else { &mut q };
    match pool {
        Some(p) if p.current_num_threads() > 1 && n >= 8 => {
            p.install(|| q_target.par_chunks_mut(m).enumerate().for_each(flip_q));
        }
        _ => q_target.chunks_mut(m).enumerate().for_each(flip_q),
    }

    if !q_from_gpu {
        a.copy_from_slice(&q);
    }
    true
}

/// Convenience wrapper for [`blocked_householder_qr`] that builds a temporary
/// Rayon pool of `max_threads` workers (`0` = all available CPUs, `1` = serial).
pub fn blocked_householder_qr_threaded<const N: usize>(
    m: usize,
    n: usize,
    a: &mut [F<N>],
    r_out: &mut [F<N>],
    max_threads: usize,
) -> bool {
    let threads = if max_threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        max_threads
    };
    if threads <= 1 {
        return blocked_householder_qr(m, n, a, r_out, None);
    }
    match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(pool) => blocked_householder_qr(m, n, a, r_out, Some(&pool)),
        Err(_) => blocked_householder_qr(m, n, a, r_out, None),
    }
}
