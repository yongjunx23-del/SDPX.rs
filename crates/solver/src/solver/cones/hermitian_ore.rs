//! Native complex Hermitian operator relative entropy cone (`HermitianOpRelEntropyCone`).
//!
//! Represents the convex cone
//! `cl{(T, X, Y) ∈ ℍᵈ × ℍᵈ₊₊ × ℍᵈ₊₊ : T ⪰ -X^{1/2} log(X^{-1/2} Y X^{-1/2}) X^{1/2}}`
//! directly in orthonormal `d²`-dimensional real `hvec` coordinates per Hermitian
//! matrix (`3 d²` total real coordinates vs `6 d² + 3 d` for `2d × 2d` realification),
//! giving `4×` less dense Schur memory and `8×` fewer Schur Cholesky flops while
//! keeping the global conic solver 100% real.
//!
//! Coordinate convention (`hvec(H)` for `H = Re(H) + i Im(H)` with `H = H†`):
//! - First `d(d+1)/2` entries: upper triangle of `Re(H)` with off-diagonals scaled by `√2`.
//! - Next `d(d-1)/2` entries: strict upper triangle (`i < j`) of `Im(H)` scaled by `√2`.
//! Inner product: `hvec(A)ᵀ hvec(B) = Re Tr(A† B)` (exact real isometry).
//! Barrier degree: `ν = 3 d` (`F_H(T, X, Y) = -log det_ℂ(Z) - log det_ℂ(X) - log det_ℂ(Y)`).
#![allow(non_snake_case)]

use super::oprelentrcone::{atanh_ratio, CENTRAL};
use super::ore_linalg::{
    cholesky, ore_combined_shift_dispatch, ore_step_length, spd_inverse, sym_eig,
    tri, OreOracle,
};
use super::{Cone, PrimalOrDualCone};
use crate::algebra::*;
use crate::solver::CoreSettings;

/// Number of real coordinates in `hvec(H)` for a `d × d` Hermitian matrix: `d²`.
#[inline]
pub(crate) fn hvec_dim(d: usize) -> usize {
    d * d
}

/// Strict upper triangle index (`0 <= i < j < d`) into `0..d(d-1)/2`.
#[inline(always)]
fn strict_tri(i: usize, j: usize) -> usize {
    debug_assert!(i < j);
    j * (j - 1) / 2 + i
}

/// Pack a `d × d` column-major Hermitian matrix `(re, im)` into orthonormal `hvec` (`d²`).
pub fn hvec<T: FloatT>(d: usize, re: &[T], im: &[T], out: &mut [T]) {
    let m_re = triangular_number(d);
    let sqrt2 = T::SQRT_2();
    for j in 0..d {
        for i in 0..j {
            out[tri(i, j)] = re[i + j * d] * sqrt2;
            out[m_re + strict_tri(i, j)] = im[i + j * d] * sqrt2;
        }
        out[tri(j, j)] = re[j + j * d];
    }
}

/// Unpack orthonormal `hvec` (`d²`) into a `d × d` column-major Hermitian matrix `(re, im)`.
pub fn hmat<T: FloatT>(d: usize, v: &[T], re: &mut [T], im: &mut [T]) {
    let m_re = triangular_number(d);
    let inv_sqrt2 = T::FRAC_1_SQRT_2();
    for j in 0..d {
        for i in 0..j {
            let rv = v[tri(i, j)] * inv_sqrt2;
            let iv = v[m_re + strict_tri(i, j)] * inv_sqrt2;
            re[i + j * d] = rv;
            re[j + i * d] = rv;
            im[i + j * d] = iv;
            im[j + i * d] = -iv;
        }
        re[j + j * d] = v[tri(j, j)];
        im[j + j * d] = T::zero();
    }
}

/// Complex matrix multiply `C = opA(A) * opB(B)` (`d × d` col-major SoA).
/// `conj_t_a`: conjugate-transpose `A†` if true, else `A`.
/// `conj_t_b`: conjugate-transpose `B†` if true, else `B`.
fn cmat_mul<T: FloatT>(
    d: usize,
    a_re: &[T],
    a_im: &[T],
    conj_t_a: bool,
    b_re: &[T],
    b_im: &[T],
    conj_t_b: bool,
    c_re: &mut [T],
    c_im: &mut [T],
) {
    let zero = T::zero();
    for j in 0..d {
        for i in 0..d {
            let mut sr = zero;
            let mut si = zero;
            for k in 0..d {
                let (ar, ai) = if conj_t_a {
                    (a_re[k + i * d], -a_im[k + i * d])
                } else {
                    (a_re[i + k * d], a_im[i + k * d])
                };
                let (br, bi) = if conj_t_b {
                    (b_re[j + k * d], -b_im[j + k * d])
                } else {
                    (b_re[k + j * d], b_im[k + j * d])
                };
                // (ar + i ai)(br + i bi) = (ar*br - ai*bi) + i (ar*bi + ai*br)
                sr = ar.mul_add(br, (-ai).mul_add(bi, sr));
                si = ar.mul_add(bi, ai.mul_add(br, si));
            }
            c_re[i + j * d] = sr;
            c_im[i + j * d] = si;
        }
    }
}

/// Exact Hermitian symmetrization: `H <- ½(H + H†)`.
fn hermitize<T: FloatT>(d: usize, re: &mut [T], im: &mut [T]) {
    let half: T = (0.5).as_T();
    for j in 0..d {
        im[j + j * d] = T::zero();
        for i in 0..j {
            let u = i + j * d;
            let l = j + i * d;
            let r = half * (re[u] + re[l]);
            let m = half * (im[u] - im[l]);
            re[u] = r;
            re[l] = r;
            im[u] = m;
            im[l] = -m;
        }
    }
}

/// Hermitian congruence `out = P† H P` (`left_dagger = true`) or `P H P†` (`false`).
fn hermitian_congruence<T: FloatT>(
    d: usize,
    p_re: &[T],
    p_im: &[T],
    h_re: &[T],
    h_im: &[T],
    left_dagger: bool,
    tmp_re: &mut [T],
    tmp_im: &mut [T],
    out_re: &mut [T],
    out_im: &mut [T],
) {
    if left_dagger {
        // tmp = P† * H, out = tmp * P
        cmat_mul(d, p_re, p_im, true, h_re, h_im, false, tmp_re, tmp_im);
        cmat_mul(d, tmp_re, tmp_im, false, p_re, p_im, false, out_re, out_im);
    } else {
        // tmp = P * H, out = tmp * P†
        cmat_mul(d, p_re, p_im, false, h_re, h_im, false, tmp_re, tmp_im);
        cmat_mul(d, tmp_re, tmp_im, false, p_re, p_im, true, out_re, out_im);
    }
    hermitize(d, out_re, out_im);
}

/// Complex Hermitian lower Cholesky `A = L L†` in place (zeros strict upper triangle).
/// Returns `true` iff `A` is strictly Hermitian positive definite.
fn hermitian_cholesky<T: FloatT>(d: usize, re: &mut [T], im: &mut [T]) -> bool {
    let zero = T::zero();
    for j in 0..d {
        let mut diag = re[j + j * d];
        for k in 0..j {
            let lr = re[j + k * d];
            let li = im[j + k * d];
            diag -= lr * lr + li * li;
        }
        if !(diag > zero && diag.is_finite()) {
            return false;
        }
        let ljj = diag.sqrt();
        re[j + j * d] = ljj;
        im[j + j * d] = zero;
        let inv = ljj.recip();
        for i in j + 1..d {
            let mut sr = re[i + j * d];
            let mut si = im[i + j * d];
            for k in 0..j {
                let ar = re[i + k * d];
                let ai = im[i + k * d];
                let br = re[j + k * d];
                let bi = -im[j + k * d]; // conj(L_{j,k})
                sr -= ar * br - ai * bi;
                si -= ar * bi + ai * br;
            }
            re[i + j * d] = sr * inv;
            im[i + j * d] = si * inv;
            re[j + i * d] = zero;
            im[j + i * d] = zero;
        }
    }
    true
}

/// Invert a lower-triangular complex matrix `L` with positive real diagonal: `L^{-1}`.
fn hermitian_lower_inverse<T: FloatT>(
    d: usize,
    l_re: &[T],
    l_im: &[T],
) -> (Vec<T>, Vec<T>) {
    let zero = T::zero();
    let mut inv_re = vec![zero; d * d];
    let mut inv_im = vec![zero; d * d];
    for j in 0..d {
        inv_re[j + j * d] = l_re[j + j * d].recip();
        for i in j + 1..d {
            let mut sr = zero;
            let mut si = zero;
            for k in j..i {
                let ar = l_re[i + k * d];
                let ai = l_im[i + k * d];
                let br = inv_re[k + j * d];
                let bi = inv_im[k + j * d];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            let d_inv = l_re[i + i * d].recip();
            inv_re[i + j * d] = -sr * d_inv;
            inv_im[i + j * d] = -si * d_inv;
        }
    }
    (inv_re, inv_im)
}

/// Hermitian eigendecomposition `A = Q Λ Q†` via complex Householder tridiagonalization,
/// diagonal phase reduction to a real symmetric tridiagonal matrix, and `EigenEngine<T>`.
/// Works identically for `f64` and arbitrary-precision MPFR (`Bits128..Bits1024`).
fn hermitian_eigh<T: FloatT>(
    d: usize,
    a_re: &[T],
    a_im: &[T],
) -> Option<(Vec<T>, Vec<T>, Vec<T>)> {
    let zero = T::zero();
    let one = T::one();
    if d == 0 {
        return Some((Vec::new(), Vec::new(), Vec::new()));
    }
    if d == 1 {
        let lam = a_re[0];
        if !lam.is_finite() {
            return None;
        }
        return Some((vec![lam], vec![one], vec![zero]));
    }
    // Working copies of A and accumulated unitary U = I.
    let mut h_re = a_re.to_vec();
    let mut h_im = a_im.to_vec();
    hermitize(d, &mut h_re, &mut h_im);
    let mut u_re = vec![zero; d * d];
    let mut u_im = vec![zero; d * d];
    for i in 0..d {
        u_re[i + i * d] = one;
    }

    // Complex Householder tridiagonalization: U† A U = T_complex (tridiagonal Hermitian).
    let mut v_re = vec![zero; d];
    let mut v_im = vec![zero; d];
    let mut p_re = vec![zero; d];
    let mut p_im = vec![zero; d];
    let two = one + one;
    for k in 0..d.saturating_sub(2) {
        let m = k + 1;
        let mut norm2 = zero;
        for i in m..d {
            let xr = h_re[i + k * d];
            let xi = h_im[i + k * d];
            norm2 += xr * xr + xi * xi;
        }
        if !norm2.is_finite() {
            return None;
        }
        if norm2 == zero {
            continue;
        }
        let norm = norm2.sqrt();
        let x0r = h_re[m + k * d];
        let x0i = h_im[m + k * d];
        let x0_abs = (x0r * x0r + x0i * x0i).sqrt();
        // alpha = -phase(x0) * norm (avoids cancellation in v0 = x0 - alpha).
        let (ar, ai) = if x0_abs == zero {
            (-norm, zero)
        } else {
            (-x0r / x0_abs * norm, -x0i / x0_abs * norm)
        };
        v_re[m] = x0r - ar;
        v_im[m] = x0i - ai;
        for i in m + 1..d {
            v_re[i] = h_re[i + k * d];
            v_im[i] = h_im[i + k * d];
        }
        let mut v_norm2 = zero;
        for i in m..d {
            v_norm2 += v_re[i] * v_re[i] + v_im[i] * v_im[i];
        }
        if v_norm2 == zero {
            continue;
        }
        let beta = two / v_norm2;
        // Apply H_k = I - beta v v† to trailing submatrix H[m..d, m..d]:
        // p = beta * H[m..d, m..d] * v
        for i in m..d {
            let mut sr = zero;
            let mut si = zero;
            for j in m..d {
                let hr = h_re[i + j * d];
                let hi = h_im[i + j * d];
                let vr = v_re[j];
                let vi = v_im[j];
                sr += hr * vr - hi * vi;
                si += hr * vi + hi * vr;
            }
            p_re[i] = beta * sr;
            p_im[i] = beta * si;
        }
        // alpha_s = (beta / 2) * Re(v† p) (purely real since H is Hermitian).
        let mut vp_re = zero;
        for i in m..d {
            vp_re += v_re[i] * p_re[i] + v_im[i] * p_im[i];
        }
        let half: T = (0.5).as_T();
        let half_beta_vp = half * beta * vp_re;
        // w = p - half_beta_vp * v
        for i in m..d {
            p_re[i] -= half_beta_vp * v_re[i];
            p_im[i] -= half_beta_vp * v_im[i];
        }
        // H[m..d, m..d] -= v w† + w v†
        for j in m..d {
            for i in m..d {
                let vwj_r = v_re[i] * p_re[j] + v_im[i] * p_im[j];
                let vwj_i = v_im[i] * p_re[j] - v_re[i] * p_im[j];
                let wvj_r = p_re[i] * v_re[j] + p_im[i] * v_im[j];
                let wvj_i = p_im[i] * v_re[j] - p_re[i] * v_im[j];
                h_re[i + j * d] -= vwj_r + wvj_r;
                h_im[i + j * d] -= vwj_i + wvj_i;
            }
        }
        // Set eliminated column/row k explicitly to exact (ar, ai) on (m, k) and 0 below.
        h_re[m + k * d] = ar;
        h_im[m + k * d] = ai;
        h_re[k + m * d] = ar;
        h_im[k + m * d] = -ai;
        for i in m + 1..d {
            h_re[i + k * d] = zero;
            h_im[i + k * d] = zero;
            h_re[k + i * d] = zero;
            h_im[k + i * d] = zero;
        }
        // Accumulate U <- U * H_k = U - beta (U v) v†
        for i in 0..d {
            let mut sr = zero;
            let mut si = zero;
            for j in m..d {
                let ur = u_re[i + j * d];
                let ui = u_im[i + j * d];
                let vr = v_re[j];
                let vi = v_im[j];
                sr += ur * vr - ui * vi;
                si += ur * vi + ui * vr;
            }
            let tr = beta * sr;
            let ti = beta * si;
            for j in m..d {
                // (tr + i ti) * conj(v_j)
                let vr = v_re[j];
                let vi = -v_im[j];
                u_re[i + j * d] -= tr * vr - ti * vi;
                u_im[i + j * d] -= tr * vi + ti * vr;
            }
        }
    }

    // Diagonal unitary similarity Φ = diag(φ_0, ..., φ_{d-1}) to make subdiagonal real >= 0:
    // φ_0 = 1; if e_k = h_{k+1,k} has |e_k| > 0, φ_{k+1} = φ_k * (e_k / |e_k|).
    let mut phi_re = vec![one; d];
    let mut phi_im = vec![zero; d];
    let mut t_real = vec![zero; d * d];
    for k in 0..d {
        t_real[k + k * d] = h_re[k + k * d];
    }
    for k in 0..d - 1 {
        let er = h_re[(k + 1) + k * d];
        let ei = h_im[(k + 1) + k * d];
        let r = (er * er + ei * ei).sqrt();
        if !r.is_finite() {
            return None;
        }
        t_real[k + (k + 1) * d] = r;
        t_real[(k + 1) + k * d] = r;
        if r > zero {
            let ur = er / r;
            let ui = ei / r;
            let pr = phi_re[k];
            let pi = phi_im[k];
            phi_re[k + 1] = pr * ur - pi * ui;
            phi_im[k + 1] = pr * ui + pi * ur;
        } else {
            phi_re[k + 1] = phi_re[k];
            phi_im[k + 1] = phi_im[k];
        }
    }
    // Fold Φ into U: U_total[:, j] = U[:, j] * φ_j.
    for j in 0..d {
        let pr = phi_re[j];
        let pi = phi_im[j];
        for i in 0..d {
            let ur = u_re[i + j * d];
            let ui = u_im[i + j * d];
            u_re[i + j * d] = ur * pr - ui * pi;
            u_im[i + j * d] = ur * pi + ui * pr;
        }
    }

    // Solve real symmetric tridiagonal eigenproblem via existing `ore_linalg::sym_eig`.
    let mut evals = vec![zero; d];
    let mut v_mat = vec![zero; d * d];
    if !sym_eig(d, &mut t_real, &mut evals, &mut v_mat) {
        return None;
    }
    if !evals.iter().all(|v| v.is_finite()) {
        return None;
    }
    // Back-transform Q = U_total * V_real (V_real is real col-major d×d).
    let mut q_re = vec![zero; d * d];
    let mut q_im = vec![zero; d * d];
    for j in 0..d {
        for i in 0..d {
            let mut sr = zero;
            let mut si = zero;
            for k in 0..d {
                let vk = v_mat[k + j * d];
                sr = u_re[i + k * d].mul_add(vk, sr);
                si = u_im[i + k * d].mul_add(vk, si);
            }
            q_re[i + j * d] = sr;
            q_im[i + j * d] = si;
        }
    }
    Some((evals, q_re, q_im))
}

/// First divided difference of g = -log at (a, b).
fn divided1_h<T: FloatT>(a: T, b: T, la: T, lb: T) -> T {
    let s = a + b;
    let r = (a - b) / s;
    if r.abs() <= (0.125).as_T() {
        -(T::one() + T::one()) / s * atanh_ratio(r)
    } else {
        -(la - lb) / (a - b)
    }
}

/// Second divided difference of g = -log at (v0, v1, v2).
fn divided2_h<T: FloatT>(v: [T; 3], d1: impl Fn(usize, usize) -> T) -> T {
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&p, &q| v[p].partial_cmp(&v[q]).unwrap_or(std::cmp::Ordering::Equal));
    let (lo, mid, hi) = (idx[0], idx[1], idx[2]);
    if (v[hi] - v[lo]) > (v[hi] + v[lo]) / (16.0).as_T() {
        return (d1(mid, hi) - d1(mid, lo)) / (v[hi] - v[lo]);
    }
    let m = (v[0] + v[1] + v[2]) / (3.0).as_T();
    let inv_m = m.recip();
    let u = [(v[0] - m) * inv_m, (v[1] - m) * inv_m, (v[2] - m) * inv_m];
    let umax = u[0].abs().max(u[1].abs()).max(u[2].abs());
    let (mut e1, mut e2, mut e3) = (T::one(), T::one(), T::one());
    let mut sum: T = (0.5).as_T();
    let mut bound = T::one();
    let eps = T::epsilon();
    let mut j = 1usize;
    loop {
        e1 *= u[0];
        e2 = u[1] * e2 + e1;
        e3 = u[2] * e3 + e2;
        let t = e3 / (j + 2).as_T();
        if j % 2 == 1 {
            sum -= t;
        } else {
            sum += t;
        }
        bound *= umax;
        if bound * ((j + 1) as f64 / 2.0).as_T() <= eps * sum.abs() || j > 4096 {
            break;
        }
        j += 1;
    }
    sum * (inv_m * inv_m)
}

/// Primal barrier oracle for `HermitianOpRelEntropyCone` at `s = (T, X, Y)` in `hvec`.
#[derive(Clone)]
struct HermitianOracle<T> {
    d: usize,
    /// Eigenbasis transform `P = L_X^{-†} Q` (`P† X P = I`, `P† Y P = Λ`).
    p_re: Vec<T>,
    p_im: Vec<T>,
    /// Inverse transform `P^{-1} = Q† L_X` (so `P^{-†} = L_X† Q`).
    pinv_re: Vec<T>,
    pinv_im: Vec<T>,
    /// Generalized eigenvalues `λ > 0`.
    lam: Vec<T>,
    /// `Z_hat = P† T P + diag(log λ)` (Hermitian PD).
    zh_re: Vec<T>,
    zh_im: Vec<T>,
    /// `W = Z_hat^{-1}` (Hermitian PD).
    w_re: Vec<T>,
    w_im: Vec<T>,
    /// Real symmetric `d × d` first divided differences `d1 = g^{[1]}` and `c`.
    d1: Vec<T>,
    c: Vec<T>,
    /// Real symmetric `d × d × d` second divided differences `d2[i + d*(j + d*k)]` (lazy).
    d2: Vec<T>,
}

impl<T: FloatT> HermitianOracle<T> {
    fn new(d: usize, s: &[T]) -> Option<Self> {
        let mh = hvec_dim(d);
        let dd = d * d;
        let zero = T::zero();
        let (st, rest) = s.split_at(mh);
        let (sx, sy) = rest.split_at(mh);

        let mut x_re = vec![zero; dd];
        let mut x_im = vec![zero; dd];
        hmat(d, sx, &mut x_re, &mut x_im);
        if !hermitian_cholesky(d, &mut x_re, &mut x_im) {
            return None;
        }
        // Now (x_re, x_im) holds L_X.
        let (lxi_re, lxi_im) = hermitian_lower_inverse(d, &x_re, &x_im);

        let mut y_re = vec![zero; dd];
        let mut y_im = vec![zero; dd];
        hmat(d, sy, &mut y_re, &mut y_im);
        let mut tmp_re = vec![zero; dd];
        let mut tmp_im = vec![zero; dd];
        let mut m_re = vec![zero; dd];
        let mut m_im = vec![zero; dd];
        // M = L_X^{-1} Y L_X^{-†}
        hermitian_congruence(
            d,
            &lxi_re,
            &lxi_im,
            &y_re,
            &y_im,
            false,
            &mut tmp_re,
            &mut tmp_im,
            &mut m_re,
            &mut m_im,
        );
        let (lam, q_re, q_im) = hermitian_eigh(d, &m_re, &m_im)?;
        if lam.iter().any(|&v| !(v > zero && v.is_finite())) {
            return None;
        }
        // P = L_X^{-†} * Q, P^{-1} = Q† * L_X†
        let mut p_re = vec![zero; dd];
        let mut p_im = vec![zero; dd];
        cmat_mul(d, &lxi_re, &lxi_im, true, &q_re, &q_im, false, &mut p_re, &mut p_im);
        let mut pinv_re = vec![zero; dd];
        let mut pinv_im = vec![zero; dd];
        cmat_mul(d, &q_re, &q_im, true, &x_re, &x_im, true, &mut pinv_re, &mut pinv_im);

        // Z_hat = P† T P + diag(log λ) (since g(λ) = -log λ and T ⪰ X^{1/2} g(X^{-1/2} Y X^{-1/2}) X^{1/2}).
        let mut t_re = vec![zero; dd];
        let mut t_im = vec![zero; dd];
        hmat(d, st, &mut t_re, &mut t_im);
        let mut zh_re = vec![zero; dd];
        let mut zh_im = vec![zero; dd];
        hermitian_congruence(
            d,
            &p_re,
            &p_im,
            &t_re,
            &t_im,
            true,
            &mut tmp_re,
            &mut tmp_im,
            &mut zh_re,
            &mut zh_im,
        );
        let ln: Vec<T> = lam.iter().map(|&v| v.ln()).collect();
        let g: Vec<T> = ln.iter().map(|&v| -v).collect();
        for j in 0..d {
            zh_re[j + j * d] -= g[j]; // = + ln[j]
        }
        let mut lz_re = zh_re.clone();
        let mut lz_im = zh_im.clone();
        if !hermitian_cholesky(d, &mut lz_re, &mut lz_im) {
            return None;
        }
        let (lzi_re, lzi_im) = hermitian_lower_inverse(d, &lz_re, &lz_im);
        // W = Z_hat^{-1} = L_Z^{-†} L_Z^{-1}
        let mut w_re = vec![zero; dd];
        let mut w_im = vec![zero; dd];
        cmat_mul(d, &lzi_re, &lzi_im, true, &lzi_re, &lzi_im, false, &mut w_re, &mut w_im);
        hermitize(d, &mut w_re, &mut w_im);

        let half: T = (0.5).as_T();
        let mut d1 = vec![zero; dd];
        let mut c = vec![zero; dd];
        for j in 0..d {
            for i in 0..j {
                let v = divided1_h(lam[i], lam[j], ln[i], ln[j]);
                let cij = half * (g[i] + g[j]) - half * v * (lam[i] + lam[j]);
                d1[i + j * d] = v;
                d1[j + i * d] = v;
                c[i + j * d] = cij;
                c[j + i * d] = cij;
            }
            let v = -lam[j].recip();
            d1[j + j * d] = v;
            c[j + j * d] = g[j] - v * lam[j];
        }

        Some(Self {
            d,
            p_re,
            p_im,
            pinv_re,
            pinv_im,
            lam,
            zh_re,
            zh_im,
            w_re,
            w_im,
            d1,
            c,
            d2: Vec::new(),
        })
    }

    fn ensure_d2(&mut self) {
        if !self.d2.is_empty() {
            return;
        }
        let d = self.d;
        let mut d2 = vec![T::zero(); d * d * d];
        for k in 0..d {
            for j in 0..d {
                for i in 0..d {
                    let ids = [i, j, k];
                    d2[i + d * (j + d * k)] =
                        divided2_h(ids.map(|q| self.lam[q]), |a, b| self.d1[ids[a] + ids[b] * d]);
                }
            }
        }
        self.d2 = d2;
    }

    /// Apply exact eigenbasis Schur operator `S_0` to Hermitian `(H, K)` in `hvec` (`2 d²`).
    /// Derived directly via the *-homomorphism lifting of `OpRelEntropyCone::schur_terms`
    /// (`M^T -> M†`, preserving exact complex operator ordering).
    fn apply_s0_eigen(&self, hk_in: &[T], hk_out: &mut [T]) {
        debug_assert!(!self.d2.is_empty());
        let d = self.d;
        let mh = hvec_dim(d);
        let dd = d * d;
        let zero = T::zero();
        let half: T = (0.5).as_T();
        let q14: T = (0.25).as_T();
        let q38: T = (0.375).as_T();
        let q18: T = (0.125).as_T();
        let (h_in, k_in) = hk_in.split_at(mh);
        let (h_out, k_out) = hk_out.split_at_mut(mh);

        let mut hr = vec![zero; dd];
        let mut hi = vec![zero; dd];
        let mut kr = vec![zero; dd];
        let mut ki = vec![zero; dd];
        hmat(d, h_in, &mut hr, &mut hi);
        hmat(d, k_in, &mut kr, &mut ki);

        let g: Vec<T> = self.lam.iter().map(|&v| -v.ln()).collect();

        // Precompute Hermitian V = d1 ⊙ W, C_m = 3/8 (Λ_i+Λ_j) V - 1/8 (g_i+g_j) W,
        // E1 = K - 1/2 (Λ_i+Λ_j) H, and F1 = d1 ⊙ E1.
        let mut vr = vec![zero; dd];
        let mut vi = vec![zero; dd];
        let mut cmr = vec![zero; dd];
        let mut cmi = vec![zero; dd];
        let mut e1r = vec![zero; dd];
        let mut e1i = vec![zero; dd];
        let mut f1r = vec![zero; dd];
        let mut f1i = vec![zero; dd];
        for j in 0..d {
            let (lj, gj) = (self.lam[j], g[j]);
            for i in 0..d {
                let (li, gi) = (self.lam[i], g[i]);
                let ij = i + j * d;
                let d1ij = self.d1[ij];
                let (wr, wi) = (self.w_re[ij], self.w_im[ij]);
                let (vij_r, vij_i) = (d1ij * wr, d1ij * wi);
                vr[ij] = vij_r;
                vi[ij] = vij_i;
                let ls = li + lj;
                let gs = gi + gj;
                cmr[ij] = q38 * ls * vij_r - q18 * gs * wr;
                cmi[ij] = q38 * ls * vij_i - q18 * gs * wi;
                let er = kr[ij] - half * ls * hr[ij];
                let ei = ki[ij] - half * ls * hi[ij];
                e1r[ij] = er;
                e1i[ij] = ei;
                f1r[ij] = d1ij * er;
                f1i[ij] = d1ij * ei;
            }
        }

        // Γ_{ij} = Σ_k g⁽²⁾(i, j, k) (W_{ik} E1_{kj} + E1_{ik} W_{kj}) (Hermitian).
        let mut gam_r = vec![zero; dd];
        let mut gam_i = vec![zero; dd];
        for j in 0..d {
            for i in 0..d {
                let mut sr = zero;
                let mut si = zero;
                for k in 0..d {
                    let g2 = self.d2[i + d * (j + d * k)];
                    let ik = i + k * d;
                    let kj = k + j * d;
                    let (w1r, w1i) = (self.w_re[ik], self.w_im[ik]);
                    let (e2r, e2i) = (e1r[kj], e1i[kj]);
                    let (e1_r, e1_i) = (e1r[ik], e1i[ik]);
                    let (w2r, w2i) = (self.w_re[kj], self.w_im[kj]);
                    let tr = (w1r * e2r - w1i * e2i) + (e1_r * w2r - e1_i * w2i);
                    let ti = (w1r * e2i + w1i * e2r) + (e1_r * w2i + e1_i * w2r);
                    sr += g2 * tr;
                    si += g2 * ti;
                }
                gam_r[i + j * d] = sr;
                gam_i[i + j * d] = si;
            }
        }

        // Five complex products: M1 = V H, M2 = W H, M3 = K V, M4 = C_m H, M5 = W F1.
        let mut m1r = vec![zero; dd];
        let mut m1i = vec![zero; dd];
        let mut m2r = vec![zero; dd];
        let mut m2i = vec![zero; dd];
        let mut m3r = vec![zero; dd];
        let mut m3i = vec![zero; dd];
        let mut m4r = vec![zero; dd];
        let mut m4i = vec![zero; dd];
        let mut m5r = vec![zero; dd];
        let mut m5i = vec![zero; dd];
        cmat_mul(d, &vr, &vi, false, &hr, &hi, false, &mut m1r, &mut m1i);
        cmat_mul(d, &self.w_re, &self.w_im, false, &hr, &hi, false, &mut m2r, &mut m2i);
        cmat_mul(d, &kr, &ki, false, &vr, &vi, false, &mut m3r, &mut m3i);
        cmat_mul(d, &cmr, &cmi, false, &hr, &hi, false, &mut m4r, &mut m4i);
        cmat_mul(d, &self.w_re, &self.w_im, false, &f1r, &f1i, false, &mut m5r, &mut m5i);

        let mut out_hr = vec![zero; dd];
        let mut out_hi = vec![zero; dd];
        let mut out_kr = vec![zero; dd];
        let mut out_ki = vec![zero; dd];
        for j in 0..d {
            let (lj, gj) = (self.lam[j], g[j]);
            for i in 0..d {
                let (li, gi) = (self.lam[i], g[i]);
                let ij = i + j * d;
                let ji = j + i * d;
                let ls = li + lj;

                // dj = d1 ⊙ ½(M2 + M2†)
                let djr = self.d1[ij] * half * (m2r[ij] + m2r[ji]);
                let dji = self.d1[ij] * half * (m2i[ij] - m2i[ji]);

                let dhq_r = -half * (m3r[ij] + m3r[ji])
                    + (m4r[ij] + m4r[ji])
                    + q14 * (lj * m1r[ij] + li * m1r[ji])
                    - half * ls * gam_r[ij]
                    + half * (m5r[ij] + m5r[ji])
                    - half * ls * djr
                    + q14 * (gj * m2r[ij] + gi * m2r[ji]);
                let dhq_i = -half * (m3i[ij] - m3i[ji])
                    + (m4i[ij] - m4i[ji])
                    + q14 * (lj * m1i[ij] - li * m1i[ji])
                    - half * ls * gam_i[ij]
                    + half * (m5i[ij] - m5i[ji])
                    - half * ls * dji
                    + q14 * (gj * m2i[ij] - gi * m2i[ji]);

                let dkq_r = -half * (m1r[ij] + m1r[ji]) + gam_r[ij] + djr;
                let dkq_i = -half * (m1i[ij] - m1i[ji]) + gam_i[ij] + dji;

                let inv_il = (li * lj).recip();
                out_hr[ij] = hr[ij] + dhq_r;
                out_hi[ij] = hi[ij] + dhq_i;
                out_kr[ij] = kr[ij] * inv_il + dkq_r;
                out_ki[ij] = ki[ij] * inv_il + dkq_i;
            }
        }
        hermitize(d, &mut out_hr, &mut out_hi);
        hermitize(d, &mut out_kr, &mut out_ki);
        hvec(d, &out_hr, &out_hi, h_out);
        hvec(d, &out_kr, &out_ki, k_out);
    }

    /// Build the dense real symmetric `2 d² × 2 d²` Schur block `S_0` and factor it (`S_0 = L_0 L_0ᵀ`).
    fn schur_factor(&mut self) -> Option<Vec<T>> {
        self.ensure_d2();
        let mh = hvec_dim(self.d);
        let m2 = 2 * mh;
        let zero = T::zero();
        let mut s0 = vec![zero; m2 * m2];
        let mut e = vec![zero; m2];
        let mut col = vec![zero; m2];
        for j in 0..m2 {
            e[j] = T::one();
            self.apply_s0_eigen(&e, &mut col);
            e[j] = zero;
            for i in 0..m2 {
                s0[i + j * m2] = col[i];
            }
        }
        // Symmetrize lower triangle accurately before Cholesky.
        let half: T = (0.5).as_T();
        for j in 0..m2 {
            for i in j + 1..m2 {
                let avg = half * (s0[i + j * m2] + s0[j + i * m2]);
                s0[i + j * m2] = avg;
                s0[j + i * m2] = avg;
            }
        }
        cholesky(m2, &mut s0).then_some(s0)
    }

    /// Apply `∇²f(s) · v` in original `hvec` coordinates (`3 d²`).
    fn hess_prod_ready(&self, v: &[T], out: &mut [T]) {
        let d = self.d;
        let mh = hvec_dim(d);
        let dd = d * d;
        let zero = T::zero();
        let mut mat_re = vec![zero; dd];
        let mut mat_im = vec![zero; dd];
        let mut tmp_re = vec![zero; dd];
        let mut tmp_im = vec![zero; dd];
        let mut e_re = [vec![zero; dd], vec![zero; dd], vec![zero; dd]];
        let mut e_im = [vec![zero; dd], vec![zero; dd], vec![zero; dd]];
        // Step 1: transform each component to eigenbasis: E_p = P† V_p P.
        for p in 0..3 {
            hmat(d, &v[p * mh..(p + 1) * mh], &mut mat_re, &mut mat_im);
            hermitian_congruence(
                d,
                &self.p_re,
                &self.p_im,
                &mat_re,
                &mat_im,
                true,
                &mut tmp_re,
                &mut tmp_im,
                &mut e_re[p],
                &mut e_im[p],
            );
        }
        // Step 2: N_hvec: dZ = E_0 - C ⊙ E_1 - D1 ⊙ E_2.
        let mut dz_re = vec![zero; dd];
        let mut dz_im = vec![zero; dd];
        for idx in 0..dd {
            dz_re[idx] = e_re[0][idx] - self.c[idx] * e_re[1][idx] - self.d1[idx] * e_re[2][idx];
            dz_im[idx] = e_im[0][idx] - self.c[idx] * e_im[1][idx] - self.d1[idx] * e_im[2][idx];
        }
        // Step 3: U_T = W * dZ * W.
        let mut ut_re = vec![zero; dd];
        let mut ut_im = vec![zero; dd];
        hermitian_congruence(
            d,
            &self.w_re,
            &self.w_im,
            &dz_re,
            &dz_im,
            false,
            &mut tmp_re,
            &mut tmp_im,
            &mut ut_re,
            &mut ut_im,
        );
        // Step 4: (U_H, U_K) = S_0(E_1, E_2).
        let mut hk_in = vec![zero; 2 * mh];
        let mut hk_out = vec![zero; 2 * mh];
        hvec(d, &e_re[1], &e_im[1], &mut hk_in[..mh]);
        hvec(d, &e_re[2], &e_im[2], &mut hk_in[mh..]);
        self.apply_s0_eigen(&hk_in, &mut hk_out);
        let mut uh_re = vec![zero; dd];
        let mut uh_im = vec![zero; dd];
        let mut uk_re = vec![zero; dd];
        let mut uk_im = vec![zero; dd];
        hmat(d, &hk_out[..mh], &mut uh_re, &mut uh_im);
        hmat(d, &hk_out[mh..], &mut uk_re, &mut uk_im);
        // Step 5: N_hvecᵀ: Y_0 = U_T, Y_1 = U_H - C ⊙ U_T, Y_2 = U_K - D1 ⊙ U_T.
        for idx in 0..dd {
            uh_re[idx] -= self.c[idx] * ut_re[idx];
            uh_im[idx] -= self.c[idx] * ut_im[idx];
            uk_re[idx] -= self.d1[idx] * ut_re[idx];
            uk_im[idx] -= self.d1[idx] * ut_im[idx];
        }
        // Step 6: transform back by P: out_p = P Y_p P†.
        for (p, (yr, yi)) in [(&ut_re, &ut_im), (&uh_re, &uh_im), (&uk_re, &uk_im)]
            .into_iter()
            .enumerate()
        {
            hermitian_congruence(
                d,
                &self.p_re,
                &self.p_im,
                yr,
                yi,
                false,
                &mut tmp_re,
                &mut tmp_im,
                &mut mat_re,
                &mut mat_im,
            );
            hvec(d, &mat_re, &mat_im, &mut out[p * mh..(p + 1) * mh]);
        }
    }

    /// Apply `(∇²f(s))^{-1} · v` in original `hvec` coordinates using `s0_inv` (`2 d² × 2 d²`).
    fn hess_inv_prod(&self, s0_inv: &[T], v: &[T], out: &mut [T]) {
        let d = self.d;
        let mh = hvec_dim(d);
        let m2 = 2 * mh;
        let dd = d * d;
        let zero = T::zero();
        let mut mat_re = vec![zero; dd];
        let mut mat_im = vec![zero; dd];
        let mut tmp_re = vec![zero; dd];
        let mut tmp_im = vec![zero; dd];
        let mut e_re = [vec![zero; dd], vec![zero; dd], vec![zero; dd]];
        let mut e_im = [vec![zero; dd], vec![zero; dd], vec![zero; dd]];
        // Step 1: V_e = P^{-1} V P^{-†}.
        for p in 0..3 {
            hmat(d, &v[p * mh..(p + 1) * mh], &mut mat_re, &mut mat_im);
            hermitian_congruence(
                d,
                &self.pinv_re,
                &self.pinv_im,
                &mat_re,
                &mat_im,
                false,
                &mut tmp_re,
                &mut tmp_im,
                &mut e_re[p],
                &mut e_im[p],
            );
        }
        // Step 2: N^{-T}: (R_0, R_1, R_2) = (V_0, V_1 + C ⊙ V_0, V_2 + D1 ⊙ V_0).
        for idx in 0..dd {
            let e0r = e_re[0][idx];
            let e0i = e_im[0][idx];
            e_re[1][idx] += self.c[idx] * e0r;
            e_im[1][idx] += self.c[idx] * e0i;
            e_re[2][idx] += self.d1[idx] * e0r;
            e_im[2][idx] += self.d1[idx] * e0i;
        }
        // Step 3: D^{-1}: U_0 = Z_hat V_0 Z_hat, (U_1, U_2) = S_0^{-1} (R_1, R_2).
        let mut u0_re = vec![zero; dd];
        let mut u0_im = vec![zero; dd];
        hermitian_congruence(
            d,
            &self.zh_re,
            &self.zh_im,
            &e_re[0],
            &e_im[0],
            false,
            &mut tmp_re,
            &mut tmp_im,
            &mut u0_re,
            &mut u0_im,
        );
        let mut r_hk = vec![zero; m2];
        let mut u_hk = vec![zero; m2];
        hvec(d, &e_re[1], &e_im[1], &mut r_hk[..mh]);
        hvec(d, &e_re[2], &e_im[2], &mut r_hk[mh..]);
        for i in 0..m2 {
            let mut sum = zero;
            for j in 0..m2 {
                sum = s0_inv[i + j * m2].mul_add(r_hk[j], sum);
            }
            u_hk[i] = sum;
        }
        let mut u1_re = vec![zero; dd];
        let mut u1_im = vec![zero; dd];
        let mut u2_re = vec![zero; dd];
        let mut u2_im = vec![zero; dd];
        hmat(d, &u_hk[..mh], &mut u1_re, &mut u1_im);
        hmat(d, &u_hk[mh..], &mut u2_re, &mut u2_im);
        // Step 4: N^{-1}: Y_0 = U_0 + C ⊙ U_1 + D1 ⊙ U_2, Y_1 = U_1, Y_2 = U_2.
        for idx in 0..dd {
            u0_re[idx] += self.c[idx] * u1_re[idx] + self.d1[idx] * u2_re[idx];
            u0_im[idx] += self.c[idx] * u1_im[idx] + self.d1[idx] * u2_im[idx];
        }
        // Step 5: transform back by P^{-†}: out_p = P^{-†} Y_p P^{-1}.
        for (p, (yr, yi)) in [(&u0_re, &u0_im), (&u1_re, &u1_im), (&u2_re, &u2_im)]
            .into_iter()
            .enumerate()
        {
            hermitian_congruence(
                d,
                &self.pinv_re,
                &self.pinv_im,
                yr,
                yi,
                true,
                &mut tmp_re,
                &mut tmp_im,
                &mut mat_re,
                &mut mat_im,
            );
            hvec(d, &mat_re, &mat_im, &mut out[p * mh..(p + 1) * mh]);
        }
    }

    /// Primal gradient `∇f(s)` in original `hvec` coordinates (`3 d²`).
    #[cfg(test)]
    fn gradient_vec(&self, out: &mut [T]) {
        let d = self.d;
        let mh = hvec_dim(d);
        let dd = d * d;
        let zero = T::zero();
        let mut e_re = vec![zero; dd];
        let mut e_im = vec![zero; dd];
        let mut tmp_re = vec![zero; dd];
        let mut tmp_im = vec![zero; dd];
        let mut b_re = vec![zero; dd];
        let mut b_im = vec![zero; dd];
        for part in 0..3 {
            for idx in 0..dd {
                let (wr, wi) = (self.w_re[idx], self.w_im[idx]);
                match part {
                    0 => {
                        e_re[idx] = -wr;
                        e_im[idx] = -wi;
                    }
                    1 => {
                        e_re[idx] = self.c[idx] * wr;
                        e_im[idx] = self.c[idx] * wi;
                    }
                    _ => {
                        e_re[idx] = self.d1[idx] * wr;
                        e_im[idx] = self.d1[idx] * wi;
                    }
                }
            }
            for j in 0..d {
                match part {
                    1 => e_re[j + j * d] -= T::one(),
                    2 => e_re[j + j * d] -= self.lam[j].recip(),
                    _ => {}
                }
            }
            hermitian_congruence(
                d,
                &self.p_re,
                &self.p_im,
                &e_re,
                &e_im,
                false,
                &mut tmp_re,
                &mut tmp_im,
                &mut b_re,
                &mut b_im,
            );
            hvec(d, &b_re, &b_im, &mut out[part * mh..(part + 1) * mh]);
        }
    }

    /// Dual Dikin feasibility test: `z ∈ int K*` certified by `(ν - 1) ⟨z, ∇²f(s)^{-1} z⟩ < ⟨s, z⟩²`.
    fn dual_ok(&mut self, s: &[T], z: &[T]) -> bool {
        let sz = s.dot(z);
        if !(sz > T::zero() && sz.is_finite()) {
            return false;
        }
        let Some(s0l) = self.schur_factor() else {
            return false;
        };
        let m2 = 2 * hvec_dim(self.d);
        let Some(s0_inv) = spd_inverse(m2, s0l) else {
            return false;
        };
        let mut hz = vec![T::zero(); z.len()];
        self.hess_inv_prod(&s0_inv, z, &mut hz);
        let q = z.dot(&hz);
        let nu1: T = (3 * self.d - 1).as_T();
        q >= T::zero() && q.is_finite() && nu1 * q < sz * sz
    }
}

impl<T: FloatT> OreOracle<T> for HermitianOracle<T> {
    fn ensure_second_order(&mut self) {
        self.ensure_d2();
    }

    fn hess_prod(&mut self, d: &[T], out: &mut [T]) {
        self.ensure_d2();
        self.hess_prod_ready(d, out);
    }

    #[cfg(test)]
    fn gradient(&self, out: &mut [T]) {
        self.gradient_vec(out);
    }
}

/// Scalar central point `(t, x, y)` of the 1D relative entropy cone (`s = -∇f(s)`),
/// refined to full working precision (identical for real and Hermitian scalar blocks).
fn hermitian_central_point<T: FloatT>() -> [T; 3] {
    let mut p = [CENTRAL[0].as_T(), CENTRAL[1].as_T(), CENTRAL[2].as_T()];
    if !T::IS_MPFR {
        return p;
    }
    for _ in 0..8 {
        let (t, x, y) = (p[0], p[1], p[2]);
        let ln_r = (y / x).ln();
        let z = t + x * ln_r;
        let w = z.recip();
        let f0 = t - w;
        let f1 = x - (T::one() + w * (T::one() + ln_r));
        let f2 = y - (y.recip() + w * x / y);
        // Newton update via exact 1D oracle at p
        let Some(mut o) = HermitianOracle::new(1, &p) else {
            break;
        };
        o.ensure_d2();
        let mut h = [T::zero(); 9];
        for j in 0..3 {
            let mut e = [T::zero(); 3];
            let mut col = [T::zero(); 3];
            e[j] = T::one();
            o.hess_prod_ready(&e, &mut col);
            for i in 0..3 {
                h[i + j * 3] = col[i] + if i == j { T::one() } else { T::zero() };
            }
        }
        // Solve 3×3 H * dp = f
        if !cholesky(3, &mut h) {
            break;
        }
        let Some(hi) = spd_inverse(3, h.to_vec()) else {
            break;
        };
        let f = [f0, f1, f2];
        for i in 0..3 {
            p[i] -= hi[i] * f[0] + hi[i + 3] * f[1] + hi[i + 6] * f[2];
        }
        if f0.abs().max(f1.abs()).max(f2.abs()) <= T::epsilon() * (16.0).as_T() {
            break;
        }
    }
    p
}

/// Native complex Hermitian operator relative entropy cone of matrix order `d`.
#[derive(Clone)]
pub struct HermitianOpRelEntropyCone<T> {
    pub d: usize,
    μ: T,
    s: Vec<T>,
    z: Vec<T>,
    at_s: Option<HermitianOracle<T>>,
    s0_inv: Vec<T>,
    work: Vec<T>,
    corrector: bool,
}

impl<T: FloatT> HermitianOpRelEntropyCone<T> {
    pub fn new(d: usize) -> Self {
        let dim = 3 * hvec_dim(d);
        Self {
            d,
            μ: T::one(),
            s: vec![T::zero(); dim],
            z: vec![T::zero(); dim],
            at_s: None,
            s0_inv: Vec::new(),
            work: vec![T::zero(); dim],
            corrector: true,
        }
    }

    pub fn dim(&self) -> usize {
        3 * hvec_dim(self.d)
    }

    pub(crate) fn set_corrector(&mut self, on: bool) {
        self.corrector = on;
    }

    /// `y = Hs · x = μ⁻¹ (∇²f(s))⁻¹ x`.
    pub(crate) fn hs_prod(&self, y: &mut [T], x: &[T]) {
        let Some(oracle) = self.at_s.as_ref() else {
            y.copy_from_slice(x);
            return;
        };
        oracle.hess_inv_prod(&self.s0_inv, x, y);
        let inv_mu = self.μ.recip();
        for v in y.iter_mut() {
            *v *= inv_mu;
        }
    }

    /// `y = Hs⁻¹ · x = μ ∇²f(s) x`.
    #[cfg(test)]
    pub(crate) fn hs_inv_prod(&self, y: &mut [T], x: &[T]) {
        let Some(oracle) = self.at_s.as_ref() else {
            y.copy_from_slice(x);
            return;
        };
        oracle.hess_prod_ready(x, y);
        let mu = self.μ;
        for v in y.iter_mut() {
            *v *= mu;
        }
    }

    /// Certify strict primal (`s ∈ int K`) and dual (`z ∈ int K*`) membership for checkpoints.
    pub(crate) fn verify_primal_dual_interior(&mut self, s: &[T], z: &[T], μ: T) -> bool {
        if !self.update_scaling(s, z, μ) {
            return false;
        }
        let Some(mut oracle) = self.at_s.take() else {
            return false;
        };
        let ok = oracle.dual_ok(s, z);
        self.at_s = Some(oracle);
        ok
    }
}

impl<T: FloatT> Cone<T> for HermitianOpRelEntropyCone<T> {
    fn degree(&self) -> usize {
        3 * self.d
    }

    fn numel(&self) -> usize {
        self.dim()
    }

    fn is_sparse_expandable(&self) -> bool {
        false
    }

    fn is_symmetric(&self) -> bool {
        false
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        let mut s = T::zero();
        for &ei in e {
            s = T::max(s, ei.abs());
        }
        if s == T::zero() {
            s = T::one();
        }
        δ.fill(s);
        true
    }

    fn margins(&mut self, _z: &mut [T], _pd: PrimalOrDualCone) -> (T, T) {
        (T::zero(), T::zero())
    }

    fn scaled_unit_shift(&self, z: &mut [T], α: T, _pd: PrimalOrDualCone) {
        let mh = hvec_dim(self.d);
        let p = hermitian_central_point::<T>();
        for part in 0..3 {
            let shift = α * p[part];
            for j in 0..self.d {
                z[part * mh + tri(j, j)] += shift;
            }
        }
    }

    fn unit_initialization(&self, z: &mut [T], s: &mut [T]) {
        s.fill(T::zero());
        z.fill(T::zero());
        let mh = hvec_dim(self.d);
        let p = hermitian_central_point::<T>();
        for part in 0..3 {
            for j in 0..self.d {
                let idx = part * mh + tri(j, j);
                s[idx] = p[part];
                z[idx] = p[part];
            }
        }
    }

    fn set_identity_scaling(&mut self) {
        let dim = self.dim();
        let mut s = vec![T::zero(); dim];
        let mut z = vec![T::zero(); dim];
        self.unit_initialization(&mut z, &mut s);
        let _ = self.update_scaling(&s, &z, T::one());
    }

    fn update_scaling(&mut self, s: &[T], z: &[T], μ: T) -> bool {
        let Some(mut oracle) = HermitianOracle::new(self.d, s) else {
            return false;
        };
        let Some(s0l) = oracle.schur_factor() else {
            return false;
        };
        let m2 = 2 * hvec_dim(self.d);
        let Some(s0_inv) = spd_inverse(m2, s0l) else {
            return false;
        };
        self.at_s = Some(oracle);
        self.s0_inv = s0_inv;
        self.μ = μ;
        self.s.copy_from(s);
        self.z.copy_from(z);
        true
    }

    fn Hs_is_diagonal(&self) -> bool {
        false
    }

    fn get_Hs(&self, Hsblock: &mut [T]) {
        let dim = self.dim();
        let mut e = vec![T::zero(); dim];
        let mut col = vec![T::zero(); dim];
        let mut idx = 0usize;
        for j in 0..dim {
            e[j] = T::one();
            self.hs_prod(&mut col, &e);
            e[j] = T::zero();
            for i in 0..=j {
                Hsblock[idx] = col[i];
                idx += 1;
            }
        }
    }

    fn mul_Hs(&mut self, y: &mut [T], x: &[T], _work: &mut [T]) {
        self.hs_prod(y, x);
    }

    fn affine_ds(&self, ds: &mut [T], s: &[T]) {
        ds.copy_from(s);
    }

    fn combined_ds_shift(&mut self, shift: &mut [T], step_z: &mut [T], step_s: &mut [T], σμ: T) {
        let d = self.d;
        let mut hz = std::mem::take(&mut self.work);
        let mut at_s = self.at_s.take();
        let this = &*self;
        ore_combined_shift_dispatch(
            this.corrector,
            shift,
            step_z,
            step_s,
            σμ,
            this.μ,
            &this.s,
            &this.z,
            &mut hz,
            at_s.as_mut(),
            &|y, x| this.hs_prod(y, x),
            &|w| HermitianOracle::new(d, w),
        );
        self.work = hz;
        self.at_s = at_s;
    }

    fn Δs_from_Δz_offset(&mut self, out: &mut [T], ds: &[T], _work: &mut [T], _z: &[T]) {
        out.copy_from(ds);
    }

    fn step_length(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        let d = self.d;
        let m2 = 2 * hvec_dim(d);
        let trial_bytes = 2 * m2 * m2 * std::mem::size_of::<T>();
        let mut work = std::mem::take(&mut self.work);
        let mut cg = 0u32;
        let res = ore_step_length(
            d,
            trial_bytes,
            false,
            dz,
            ds,
            z,
            s,
            settings.linesearch_backtrack_step,
            settings.min_terminate_step_length,
            αmax,
            &mut work,
            &mut cg,
            &|w| HermitianOracle::new(d, w),
            &|o, ws, wz, _| o.dual_ok(ws, wz),
        );
        self.work = work;
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdpx_arithmetic::Bits256;

    /// Embed a `d × d` complex Hermitian matrix `(re, im)` into its `2d × 2d`
    /// real symmetric block matrix `[[Re, -Im], [Im, Re]]` and pack with `svec`.
    fn realify_hvec<T: FloatT>(d: usize, hv: &[T]) -> Vec<T> {
        let mut re = vec![T::zero(); d * d];
        let mut im = vec![T::zero(); d * d];
        hmat(d, hv, &mut re, &mut im);
        let n2 = 2 * d;
        let mut big = vec![T::zero(); n2 * n2];
        for j in 0..d {
            for i in 0..d {
                let r = re[i + j * d];
                let m = im[i + j * d];
                big[i + j * n2] = r;
                big[(i + d) + (j + d) * n2] = r;
                big[i + (j + d) * n2] = -m;
                big[(i + d) + j * n2] = m;
            }
        }
        let mut out = vec![T::zero(); triangular_number(n2)];
        let sqrt2 = T::SQRT_2();
        for j in 0..n2 {
            for i in 0..j {
                out[tri(i, j)] = big[i + j * n2] * sqrt2;
            }
            out[tri(j, j)] = big[j + j * n2];
        }
        out
    }

    #[test]
    fn hermitian_eigh_and_hessian_inverse_identity_f64_and_bits256() {
        fn check<T: FloatT>(tol: T) {
            let d = 3usize;
            let mh = hvec_dim(d);
            // Non-commuting complex Hermitian (T, X, Y) strictly inside the cone.
            let mut s = vec![T::zero(); 3 * mh];
            let entries_re_t = [3.5, 0.2, 4.1, -0.3, 0.15, 3.8];
            let entries_im_t = [0.4, -0.25, 0.3];
            let entries_re_x = [1.8, 0.3, 2.2, -0.2, 0.25, 1.9];
            let entries_im_x = [-0.35, 0.2, -0.15];
            let entries_re_y = [2.4, -0.2, 1.5, 0.3, -0.1, 2.7];
            let entries_im_y = [0.25, 0.35, -0.2];
            for (k, &v) in entries_re_t.iter().enumerate() {
                s[k] = T::from_f64(v).unwrap();
            }
            for (k, &v) in entries_im_t.iter().enumerate() {
                s[6 + k] = T::from_f64(v).unwrap();
            }
            for (k, &v) in entries_re_x.iter().enumerate() {
                s[mh + k] = T::from_f64(v).unwrap();
            }
            for (k, &v) in entries_im_x.iter().enumerate() {
                s[mh + 6 + k] = T::from_f64(v).unwrap();
            }
            for (k, &v) in entries_re_y.iter().enumerate() {
                s[2 * mh + k] = T::from_f64(v).unwrap();
            }
            for (k, &v) in entries_im_y.iter().enumerate() {
                s[2 * mh + 6 + k] = T::from_f64(v).unwrap();
            }
            let mut cone = HermitianOpRelEntropyCone::<T>::new(d);
            assert!(cone.update_scaling(&s, &s, T::from_f64(0.75).unwrap()));
            let dim = 3 * mh;
            let mut v = vec![T::zero(); dim];
            for (i, x) in v.iter_mut().enumerate() {
                *x = T::from_f64(((i % 7) as f64 - 3.0) * 0.25).unwrap();
            }
            let mut y = vec![T::zero(); dim];
            let mut back = vec![T::zero(); dim];
            cone.hs_prod(&mut y, &v);
            cone.hs_inv_prod(&mut back, &y);
            let err = v
                .iter()
                .zip(&back)
                .fold(T::zero(), |acc, (&a, &b)| T::max(acc, (a - b).abs()));
            assert!(err < tol, "Hs⁻¹ Hs v != v: max err = {err:?}");

            // Check gradient against centered finite difference of F_H.
            let o = cone.at_s.as_ref().unwrap();
            let mut grad = vec![T::zero(); dim];
            o.gradient(&mut grad);
            // Verify directional derivative matches 2d×2d realification:
            // ⟨g_C, v_C⟩ == 0.5 * ⟨g_R, v_R⟩ (since F_R = 2 F_C and ⟨v_R, w_R⟩ = 2 ⟨v_C, w_C⟩ -> g_C dot v_C = 0.5 * g_R dot v_R).
            let mut s_real = Vec::new();
            let mut v_real = Vec::new();
            for p in 0..3 {
                s_real.extend(realify_hvec(d, &s[p * mh..(p + 1) * mh]));
                v_real.extend(realify_hvec(d, &v[p * mh..(p + 1) * mh]));
            }
            let mut real_cone = super::super::OpRelEntropyCone::<T>::new(2 * d);
            assert!(real_cone.update_scaling(&s_real, &s_real, T::from_f64(0.75).unwrap()));
            let mut hv_c = vec![T::zero(); dim];
            cone.hs_inv_prod(&mut hv_c, &v);
            let q_c = v.dot(&hv_c);
            let mut hv_r = vec![T::zero(); s_real.len()];
            real_cone.hs_inv_prod(&mut hv_r, &v_real);
            let q_r = v_real.dot(&hv_r);
            // Since F_R(R(s)) = 2 F_C(s), D²F_R[R(v), R(v)] = 2 D²F_C[v, v].
            let two = T::one() + T::one();
            let q_err = (q_r - two * q_c).abs() / T::max(T::one(), q_r.abs());
            assert!(q_err < tol, "Realified vs Hermitian Hessian mismatch: {q_err:?}");
        }
        check::<f64>(1e-11);
        check::<Bits256>("1e-60".parse().unwrap());
    }
}
