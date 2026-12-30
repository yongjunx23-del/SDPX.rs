#![allow(non_snake_case)]
//! Limit of the operator relative entropy cone along a recession ray
//!
//! K = cl(K_ore + R₊(0, −W, −W)) has a lineality space, so it is passed in
//! reduced coordinates (n, m = rank W, k = n − m; the caller applies the
//! basis [U V], V = ker W):
//! K = cl{(T', B, A, C) : A, C ≻ 0, T' ⪰ G}, G = Δ' + E·N(A, C)·Eᵀ,
//! Δ' = [0 B; Bᵀ A − C], E = [B; A − C], N(A, C) = ∫₀¹ (1−s)((1−s)C + sA)⁻¹ds,
//! for T' ∈ Sⁿ, B ∈ R^{m×k}, A, C ∈ Sᵏ, stacked as
//! svec T' | vec B (column-major, (i, j) at j·m + i) | svec A | svec C.
//! m = 0 is the ORE cone (`OpRelEntropyConeT(n)`, X = A, Y = C).
//!
//! Barrier F = −logdet(T' − G) − logdet A − logdet C, ν = n + 2k, used as
//! the ORE cone uses its own: Hs = (μ∇²F(s))⁻¹ and a Dikin dual test.
//!
//! Everything is evaluated in the ORE's eigenbasis of (A, C): A = LLᵀ,
//! L⁻¹CL⁻ᵀ = UΛUᵀ, Q = L⁻ᵀU, P = LU = Q⁻ᵀ, Π = I_m ⊕ Q, B̂ = BQ. There
//! N = Q·diag(ñ)·Qᵀ, ñ = g[λ, 1, 1] (divided differences of g = −log), and
//! Ĝ = ΠᵀGΠ = [B̂ñB̂ᵀ B̂·diag(m̃); · g(Λ)], m̃ = −g[λ, 1], Ŝ = ΠᵀT'Π − Ĝ,
//! F = −logdet Ŝ − 3 logdet A + Σ g(λᵢ). The VV block is the ORE's: an ORE
//! oracle with W = Ŵ_VV (`vv`) gives its kernels and S₀ terms. The U border
//! carries single divided differences of g, φ = x log x and χ = x² log x with
//! nodes 1, 1 appended (`Nodes`), each of fixed sign:
//!   DĜ: VV c∘Ã + g⁽¹⁾∘C̃ (the ORE's), UV −Ĥ_B·diag(g[λ,1]) + B̂(eᴬ∘Ã + eᶜ∘C̃),
//!       UU Ĥ_BñB̂ᵀ + B̂ñĤ_Bᵀ + B̂(c̃∘Ã + ã∘C̃)B̂ᵀ, with ã = g[λᵢ,λⱼ,1,1],
//!       c̃ = φ[λᵢ,λⱼ,1,1], eᶜ = −g[λᵢ,λⱼ,1], eᴬᵢⱼ = λⱼ·g[λᵢ,λⱼ,1];
//!   D²N: K_CC = g[λᵢ,λₗ,λⱼ,1,1], K_AC = φ[…], K_AA = −χ[…];
//!   the second-order term of N(A − C) (the UV block) along (Ã, C̃):
//!       T₂ₚ_q = Σᵣ (L₀C̃ₚᵣ + L₁Ãₚᵣ)(C̃ᵣ_q − λ_qÃᵣ_q), L₀ = −g[λₚ,λᵣ,λ_q,1],
//!       L₁ = −φ[λₚ,λᵣ,λ_q,1].
//! ∇²F = Lᵀ·diag(Ŵ⊗Ŵ, S₀)·L with L = [I −DĜ; 0 I] as for the ORE; S₀ has
//! order mk + 2t(k). Eliminate its rectangular border before bounding
//! the remaining curvature by the log determinants. Large MPFR blocks
//! use the projected column kernels for ambiguous trials.

mod matrix_free;
use matrix_free::LimitKernels;
use std::sync::Arc;

use super::oprelentrcone::{atanh_ratio, central_point, OpRelEntropyRows, Oracle as Ore};
use super::ore_linalg::*;
use super::*;
use crate::algebra::*;

/// `op(a)·op(b)` (`rows × cols`, inner `k`; zero when a dimension is).
fn mul<T: FloatT>(
    t: (u8, u8),
    (rows, cols, k): (usize, usize, usize),
    a: (&[T], usize),
    b: (&[T], usize),
) -> Vec<T> {
    let mut c = vec![T::zero(); rows * cols];
    if rows * cols * k > 0 {
        product(t, (rows, cols, k), a, b, &mut c);
    }
    c
}

/// ΠᵀXΠ (`left_t`) or ΠXΠᵀ for Π = I_m ⊕ B (B k×k, X n×n symmetric).
fn pi_congruence<T: FloatT>(n: usize, m: usize, b: &[T], x: &[T], left_t: bool, out: &mut [T]) {
    pi_congruence_cached(n, m, b, x, left_t, out, None);
}

fn pi_congruence_cached<T: FloatT>(
    n: usize,
    m: usize,
    b: &[T],
    x: &[T],
    left_t: bool,
    out: &mut [T],
    b_cache: Option<&mut crate::algebra::ResidueCache>,
) {
    let k = n - m;
    let kk = k * k;
    let mk = m * k;
    crate::algebra::scratch::with_scratch(
        |(xvv, tmp, ovv, xuv, uv): &mut (Vec<T>, Vec<T>, Vec<T>, Vec<T>, Vec<T>)| {
            xvv.resize(kk, T::zero());
            for j in 0..k {
                for i in 0..k {
                    xvv[i + j * k] = x[(m + i) + (m + j) * n];
                }
            }
            tmp.resize(kk, T::zero());
            ovv.resize(kk, T::zero());
            congruence_cached(k, b, &xvv[..kk], left_t, &mut tmp[..kk], &mut ovv[..kk], b_cache);
            for j in 0..k {
                for i in 0..k {
                    out[(m + i) + (m + j) * n] = ovv[i + j * k];
                }
            }
            if m == 0 {
                return;
            }
            for j in 0..m {
                for i in 0..m {
                    out[i + j * n] = x[i + j * n];
                }
            }
            xuv.resize(mk, T::zero());
            for j in 0..k {
                for i in 0..m {
                    xuv[i + j * m] = x[i + (m + j) * n];
                }
            }
            uv.resize(mk, T::zero());
            let tb = if left_t { b'N' } else { b'T' };
            product(
                (b'N', tb),
                (m, k, k),
                (&xuv[..mk], m),
                (b, k),
                &mut uv[..mk],
            );
            for j in 0..k {
                for i in 0..m {
                    out[i + (m + j) * n] = uv[i + j * m];
                    out[(m + j) + i * n] = uv[i + j * m];
                }
            }
        },
    );
}

fn clustered<T: FloatT>(lo: T, hi: T) -> bool {
    (hi - lo) * (8.0).as_T() <= hi + lo
}

/// Taylor weights 1/q, 1/(q(q−1)), 1/(q(q−1)(q−2)) for q = r + j (`taylor`),
/// cached once per scalar type `T` across all oracles.
#[derive(Clone)]
struct Weights<T>(std::sync::Arc<Vec<[T; 3]>>);

impl<T: FloatT> Weights<T> {
    fn new() -> Self {
        use std::any::{Any, TypeId};
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex, OnceLock};

        static CACHE: OnceLock<Mutex<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>> =
            OnceLock::new();
        let map = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = TypeId::of::<T>();
        if let Some(entry) = map.lock().unwrap().get(&key) {
            if let Some(table) = entry.downcast_ref::<Arc<Vec<[T; 3]>>>() {
                return Self(Arc::clone(table));
            }
        }
        // |v| ≤ 1/8: about three bits a term; q = r + j with r <= 4.
        let len = T::precision_bits() as usize / 2 + 68;
        let table = Arc::new((0..len).map(Self::at_q).collect::<Vec<[T; 3]>>());
        map.lock()
            .unwrap()
            .entry(key)
            .or_insert_with(|| Arc::new(Arc::clone(&table)));
        Self(table)
    }

    fn at_q(q: usize) -> [T; 3] {
        let w0 = if q > 0 {
            T::one() / q.as_T()
        } else {
            T::zero()
        };
        let w1 = if q > 1 {
            w0 / (q - 1).as_T()
        } else {
            T::zero()
        };
        let w2 = if q > 2 {
            w1 / (q - 2).as_T()
        } else {
            T::zero()
        };
        [w0, w1, w2]
    }

    #[inline(always)]
    fn get(&self, r: usize, j: usize) -> [T; 3] {
        let q = r + j;
        self.0.get(q).copied().unwrap_or_else(|| Self::at_q(q))
    }
}

/// Divided differences of g = −log, φ = x log x and χ = x² log x (the first
/// `want`; φ needs order r ≥ 2, χ r ≥ 3) at the sorted nodes x (order
/// r = len − 1) with hi − lo ≤ (hi + lo)/8, by their Taylor series about
/// c = (lo + hi)/2: f[x] = Σⱼ f⁽ʳ⁺ʲ⁾(c)/(r+j)!·hⱼ(x − c), hⱼ the complete
/// homogeneous symmetric polynomial. With v = (x − c)/c,
/// g[x] = (−1)ʳc⁻ʳ·Σⱼ(−1)ʲhⱼ(v)/(r+j), φ[x] = (−1)ʳc¹⁻ʳ·Σⱼ(−1)ʲhⱼ(v)/((r+j)(r+j−1)),
/// χ[x] = 2(−1)ʳ⁻¹c²⁻ʳ·Σⱼ(−1)ʲhⱼ(v)/((r+j)(r+j−1)(r+j−2)).
fn taylor<T: FloatT>(x: &[T], want: usize, w: &Weights<T>) -> [T; 3] {
    let r = x.len() - 1;
    debug_assert!(r >= 1 && (want < 2 || r >= 2) && (want < 3 || r >= 3));
    let (lo, hi) = (x[0], x[r]);
    let two = T::one() + T::one();
    let c = (lo + hi) * (0.5).as_T();
    let inv_c = c.recip();
    let mut v = [T::zero(); 5];
    for (v, &x) in v.iter_mut().zip(x) {
        *v = (x - c) * inv_c;
    }
    let vmax = (hi - lo) / (hi + lo);
    let mut e = [T::one(); 5];
    let mut sum = [T::zero(); 3];
    // bound on |hⱼ(v)|: C(j+r, r)·vmaxʲ. Track in f64 whenever eps is normal in
    // f64 (up through Bits1024), avoiding an MPFR division every term.
    let eps = T::epsilon();
    let eps_f64 = eps.to_f64().unwrap_or(0.0);
    let use_f64_bound = eps_f64 > 1e-300;
    let vmax_f64 = if use_f64_bound {
        vmax.to_f64().unwrap_or(0.25) * (1.0 + 1e-12)
    } else {
        0.0
    };
    let mut bound_f64 = 1.0f64;
    let mut bound = T::one();
    let mut j = 0usize;
    loop {
        if j > 0 {
            e[0] *= v[0];
            for i in 1..=r {
                e[i] = v[i] * e[i] + e[i - 1];
            }
            if use_f64_bound {
                bound_f64 *= vmax_f64 * ((j + r) as f64 / j as f64) * (1.0 + 1e-12);
            } else {
                bound *= vmax * (j + r).as_T() / j.as_T();
            }
        }
        let wj = w.get(r, j);
        for f in 0..want {
            let t = e[r] * wj[f];
            if j % 2 == 1 {
                sum[f] -= t;
            } else {
                sum[f] += t;
            }
        }
        let done = if use_f64_bound {
            let sum0 = sum[0].abs().to_f64().unwrap_or(0.0);
            sum0 > 0.0 && bound_f64 <= eps_f64 * sum0 * (r + j) as f64
        } else {
            bound * wj[0] <= eps * sum[0].abs()
        };
        if done || j > 4096 {
            break;
        }
        j += 1;
    }
    let mut cr = T::one();
    for _ in 0..r {
        cr *= c;
    }
    let sgn = if r % 2 == 1 { -T::one() } else { T::one() };
    let inv_cr = sgn / cr;
    let s1 = sum[1] * c;
    [
        sum[0] * inv_cr,
        s1 * inv_cr,
        -two * sum[2] * (c * c) * inv_cr,
    ]
}

/// Fused Taylor evaluation of divided differences on `[x_lo..., k_val]` (order
/// `r = x_lo.len()`, `want_hi` outputs) and `[x_lo...]` (order `r - 1`,
/// `want_lo` outputs) when `clustered(lo, hi)` holds. Because `k_val` already
/// appears in `x_lo`, both node sets share `[lo, hi]`, `c`, `vmax`, and the
/// homogeneous polynomial recurrence `e[0..=r]` (`e[r - 1]` is `h_j(x_lo)` and
/// `e[r]` is `h_j(x_lo, k_val)`), halving Taylor work in `ensure_k3` and `Oracle::new`.
fn taylor_pair<T: FloatT>(
    x_lo: &[T],
    k_val: T,
    lo: T,
    hi: T,
    want_hi: usize,
    want_lo: usize,
    w: &Weights<T>,
) -> ([T; 3], [T; 3]) {
    let r = x_lo.len();
    debug_assert!(r >= 2 && r <= 4);
    let two = T::one() + T::one();
    let c = (lo + hi) * (0.5).as_T();
    let inv_c = c.recip();
    let mut v = [T::zero(); 5];
    for i in 0..r {
        v[i] = (x_lo[i] - c) * inv_c;
    }
    v[r] = (k_val - c) * inv_c;
    let vmax = (hi - lo) / (hi + lo);
    let mut e = [T::one(); 5];
    let mut sum_hi = [T::zero(); 3];
    let mut sum_lo = [T::zero(); 3];
    let eps = T::epsilon();
    let eps_f64 = eps.to_f64().unwrap_or(0.0);
    let use_f64_bound = eps_f64 > 1e-300;
    let vmax_f64 = if use_f64_bound {
        vmax.to_f64().unwrap_or(0.25) * (1.0 + 1e-12)
    } else {
        0.0
    };
    let mut bound_f64 = 1.0f64;
    let mut bound = T::one();
    let mut j = 0usize;
    loop {
        if j > 0 {
            e[0] *= v[0];
            for i in 1..=r {
                e[i] = v[i] * e[i] + e[i - 1];
            }
            if use_f64_bound {
                bound_f64 *= vmax_f64 * ((j + r) as f64 / j as f64) * (1.0 + 1e-12);
            } else {
                bound *= vmax * (j + r).as_T() / j.as_T();
            }
        }
        let wj_hi = w.get(r, j);
        let wj_lo = w.get(r - 1, j);
        if j % 2 == 1 {
            for f in 0..want_hi {
                sum_hi[f] -= e[r] * wj_hi[f];
            }
            for f in 0..want_lo {
                sum_lo[f] -= e[r - 1] * wj_lo[f];
            }
        } else {
            for f in 0..want_hi {
                sum_hi[f] += e[r] * wj_hi[f];
            }
            for f in 0..want_lo {
                sum_lo[f] += e[r - 1] * wj_lo[f];
            }
        }
        let done = if use_f64_bound {
            let s0 = sum_hi[0]
                .abs()
                .to_f64()
                .unwrap_or(0.0)
                .min(sum_lo[0].abs().to_f64().unwrap_or(0.0));
            s0 > 0.0 && bound_f64 <= eps_f64 * s0 * (r - 1 + j) as f64
        } else {
            bound * wj_lo[0] <= eps * sum_hi[0].abs().min(sum_lo[0].abs())
        };
        if done || j > 4096 {
            break;
        }
        j += 1;
    }
    let mut cr = T::one();
    for _ in 0..r {
        cr *= c;
    }
    let sgn_hi = if r % 2 == 1 { -T::one() } else { T::one() };
    let inv_cr_hi = sgn_hi / cr;
    let inv_cr_lo = -c * inv_cr_hi;
    let c2 = c * c;
    let out_hi = [
        sum_hi[0] * inv_cr_hi,
        sum_hi[1] * c * inv_cr_hi,
        -two * sum_hi[2] * c2 * inv_cr_hi,
    ];
    let out_lo = [
        sum_lo[0] * inv_cr_lo,
        sum_lo[1] * c * inv_cr_lo,
        -two * sum_lo[2] * c2 * inv_cr_lo,
    ];
    (out_hi, out_lo)
}

/// The nodes λ₀, …, λ_{k−1} and 1 (index k) of the border kernels, with
/// the first divided differences of g between every pair.
#[derive(Clone)]
struct Nodes<T> {
    lam: Vec<T>,
    /// g[ℓₐ, ℓ_b] ((k+1)×(k+1)), from ln(ℓₐ/ℓ_b) or, for close nodes, atanh
    pair: Vec<T>,
    w: Weights<T>,
}

impl<T: FloatT> Nodes<T> {
    #[inline]
    fn pair_value(x: T, y: T, gx: T, gy: T, two: T, cutoff: T) -> T {
        let s = x + y;
        let r = (x - y) / s;
        if r.abs() <= cutoff {
            -two / s * atanh_ratio(r)
        } else {
            // g(t) = -ln(t), so -(ln(x/y))/(x - y) = (g(x) - g(y))/(x - y).
            (gx - gy) / (x - y)
        }
    }

    /// Populate only the boundary node `k` (value 1, `g = 0`) and diagonal
    /// entries needed before the `T' - G ≻ 0` Cholesky check; defer the
    /// remaining `k(k-1)/2` interior pairs to [`Self::fill_pairs`] after
    /// primal feasibility passes.
    fn new_partial(lam: &[T], g: &[T]) -> Self {
        let k = lam.len();
        let kp = k + 1;
        let mut pair = vec![T::zero(); kp * kp];
        let two = T::one() + T::one();
        let cutoff: T = (0.125).as_T();
        let one = T::one();
        let zero = T::zero();
        for a in 0..k {
            pair[a + a * kp] = -lam[a].recip();
            let v = Self::pair_value(lam[a], one, g[a], zero, two, cutoff);
            pair[a + k * kp] = v;
            pair[k + a * kp] = v;
        }
        pair[k + k * kp] = -one;
        Self {
            lam: lam.to_vec(),
            pair,
            w: Weights::new(),
        }
    }

    /// Populate the remaining `a < b < k` divided-difference pairs using
    /// precomputed `g[i] = -ln(lam[i])` (zero extra `.ln()` calls).
    fn fill_pairs(&mut self, g: &[T]) {
        let k = self.lam.len();
        let kp = k + 1;
        let two = T::one() + T::one();
        let cutoff: T = (0.125).as_T();
        for b in 1..k {
            let (y, gy) = (self.lam[b], g[b]);
            for a in 0..b {
                let v = Self::pair_value(self.lam[a], y, g[a], gy, two, cutoff);
                self.pair[a + b * kp] = v;
                self.pair[b + a * kp] = v;
            }
        }
    }

    #[cfg(test)]
    fn new(lam: &[T]) -> Self {
        let g: Vec<T> = lam.iter().map(|&l| -l.ln()).collect();
        let mut nodes = Self::new_partial(lam, &g);
        nodes.fill_pairs(&g);
        nodes
    }

    fn ell(&self, a: usize) -> T {
        self.lam.get(a).copied().unwrap_or(T::one())
    }

    /// g, φ and χ divided differences (the first `want`) at the nodes `ids`
    /// (3 to 5 of them). Clustered nodes take the Taylor series; otherwise
    /// g comes from the recurrence on the sorted nodes (`entry`) and
    /// φ[x₀..xᵣ] = −x₀g[x₀..xᵣ] − g[x₁..xᵣ], χ[x₀..xᵣ] = x₀φ[x₀..xᵣ] + φ[x₁..xᵣ]
    /// (Leibniz with x₀ the least node: the subtracted share is at most
    /// (r−1)/r, so at most log₂ r bits cancel).
    fn divided(&self, ids: &[usize], want: usize) -> [T; 3] {
        let len = ids.len();
        let mut id = [0usize; 5];
        id[..len].copy_from_slice(ids);
        for i in 1..len {
            let mut j = i;
            while j > 0 && self.ell(id[j - 1]) > self.ell(id[j]) {
                id.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut x = [T::zero(); 5];
        for i in 0..len {
            x[i] = self.ell(id[i]);
        }
        let (x, id) = (&x[..len], &id[..len]);
        let r = len - 1;
        if clustered(x[0], x[r]) {
            return taylor(x, want, &self.w);
        }
        let mut memo = [[None; 5]; 5];
        let g0 = self.entry(x, id, (0, r), &mut memo);
        let mut out = [g0, T::zero(), T::zero()];
        if want > 1 {
            let g1 = self.entry(x, id, (1, r), &mut memo);
            out[1] = -x[0] * g0 - g1;
            if want > 2 {
                let g2 = self.entry(x, id, (2, r), &mut memo);
                out[2] = x[0] * out[1] - x[1] * g1 - g2;
            }
        }
        out
    }

    /// Fused evaluation of `divided(&[base..., k, k], want_hi)` and
    /// `divided(&[base..., k], want_lo)` sharing the Taylor recurrence when
    /// clustered and reusing `memo` when `1` lies at either endpoint.
    fn divided_with_k(&self, base: &[usize], want_hi: usize, want_lo: usize) -> ([T; 3], [T; 3]) {
        let k = self.lam.len();
        let r = base.len() + 1;
        let len = r + 1;
        let mut id = [0usize; 5];
        id[..base.len()].copy_from_slice(base);
        id[base.len()] = k;
        id[r] = k;
        for i in 1..len {
            let mut j = i;
            while j > 0 && self.ell(id[j - 1]) > self.ell(id[j]) {
                id.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut x = [T::zero(); 5];
        for i in 0..len {
            x[i] = self.ell(id[i]);
        }
        if clustered(x[0], x[r]) {
            let mut x_lo = [T::zero(); 4];
            for (i, &b) in base.iter().enumerate() {
                x_lo[i] = self.ell(b);
            }
            x_lo[base.len()] = T::one();
            return taylor_pair(&x_lo[..r], T::one(), x[0], x[r], want_hi, want_lo, &self.w);
        }
        let (x, id) = (&x[..len], &id[..len]);
        let mut memo = [[None; 5]; 5];
        let g0 = self.entry(x, id, (0, r), &mut memo);
        let mut out_hi = [g0, T::zero(), T::zero()];
        if want_hi > 1 {
            let g1 = self.entry(x, id, (1, r), &mut memo);
            out_hi[1] = -x[0] * g0 - g1;
            if want_hi > 2 {
                let g2 = self.entry(x, id, (2, r), &mut memo);
                out_hi[2] = x[0] * out_hi[1] - x[1] * g1 - g2;
            }
        }
        let out_lo = if id[0] == k {
            let gl0 = self.entry(x, id, (1, r), &mut memo);
            let mut o = [gl0, T::zero(), T::zero()];
            if want_lo > 1 {
                let gl1 = self.entry(x, id, (2, r), &mut memo);
                o[1] = -x[1] * gl0 - gl1;
            }
            o
        } else if id[r] == k {
            let gl0 = self.entry(x, id, (0, r - 1), &mut memo);
            let mut o = [gl0, T::zero(), T::zero()];
            if want_lo > 1 {
                let gl1 = self.entry(x, id, (1, r - 1), &mut memo);
                o[1] = -x[0] * gl0 - gl1;
            }
            o
        } else {
            let mut lo_ids = [0usize; 4];
            lo_ids[..base.len()].copy_from_slice(base);
            lo_ids[base.len()] = k;
            self.divided(&lo_ids[..r], want_lo)
        };
        (out_hi, out_lo)
    }

    /// g[xᵢ..xⱼ] at the sorted nodes x (indices `id`): the Taylor series
    /// where they cluster, else the recurrence on the widest gap, whose two
    /// terms share their sign (order-r divided differences of g are
    /// (−1)ʳ∫₀^∞ dt/Π(xᵢ + t)) and differ by a share the gap bounds below.
    fn entry(
        &self,
        x: &[T],
        id: &[usize],
        (i, j): (usize, usize),
        memo: &mut [[Option<T>; 5]; 5],
    ) -> T {
        if j == i + 1 {
            return self.pair[id[i] + id[j] * (self.lam.len() + 1)];
        }
        if let Some(v) = memo[i][j] {
            return v;
        }
        let v = if clustered(x[i], x[j]) {
            taylor(&x[i..=j], 1, &self.w)[0]
        } else {
            (self.entry(x, id, (i + 1, j), memo) - self.entry(x, id, (i, j - 1), memo))
                / (x[j] - x[i])
        };
        memo[i][j] = Some(v);
        v
    }
}

/// The cone's change of KKT row coordinates, as `OpRelEntropyRows`: with 𝒬
/// the map of primal directions to eigen coordinates (T ↦ ΠᵀTΠ, B ↦ BQ,
/// A ↦ QᵀAQ, C ↦ QᵀCQ), (μ∇²F)⁻¹ = N·D·Nᵀ, N = 𝒬⁻¹·[I DĜ; 0 I],
/// D = diag(Ŝ⊗Ŝ, S₀⁻¹)/μ. Carries DĜ's kernels.
#[derive(Clone, Default)]
pub(crate) struct OpRelEntropyLimitRows<T> {
    n: usize,
    m: usize,
    q: Vec<T>,
    q_cache: crate::algebra::ResidueCache,
    /// B̂ = BQ (m×k)
    pub(crate) bh: Vec<T>,
    /// ñ = g[λ, 1, 1] and m̃ = −g[λ, 1] (k)
    nt: Vec<T>,
    mg: Vec<T>,
    /// ã, c̃, eᴬ, eᶜ and the ORE's c, g⁽¹⁾ (k×k)
    at: Vec<T>,
    ct: Vec<T>,
    ea: Vec<T>,
    ec: Vec<T>,
    c: Vec<T>,
    d1: Vec<T>,
}

type Parts<T> = (Vec<T>, Vec<T>, Vec<T>, Vec<T>);

impl<T: FloatT> OpRelEntropyLimitRows<T> {
    fn k(&self) -> usize {
        self.n - self.m
    }

    /// (T n×n, B m×k, A k×k, C k×k) of a cone vector.
    fn split(&self, v: &[T]) -> Parts<T> {
        let (n, m, k) = (self.n, self.m, self.k());
        let (tn, mk, tk) = (triangular_number(n), m * k, triangular_number(k));
        let mut t = vec![T::zero(); n * n];
        smat(n, &v[..tn], &mut t);
        let h = v[tn..tn + mk].to_vec();
        let mut a = vec![T::zero(); k * k];
        smat(k, &v[tn + mk..tn + mk + tk], &mut a);
        let mut c = vec![T::zero(); k * k];
        smat(k, &v[tn + mk + tk..], &mut c);
        (t, h, a, c)
    }

    fn join(&self, (t, h, a, c): (&[T], &[T], &[T], &[T]), v: &mut [T]) {
        let (n, m, k) = (self.n, self.m, self.k());
        let (tn, mk, tk) = (triangular_number(n), m * k, triangular_number(k));
        svec(n, t, &mut v[..tn]);
        v[tn..tn + mk].copy_from_slice(h);
        svec(k, a, &mut v[tn + mk..tn + mk + tk]);
        svec(k, c, &mut v[tn + mk + tk..]);
    }

    /// T ↦ ΠᵀTΠ, B ↦ BM, A ↦ MᵀAM (`left_t`, Π = I ⊕ M) or T ↦ ΠTΠᵀ,
    /// B ↦ BMᵀ, A ↦ MAMᵀ: with M = Q primal directions to eigen
    /// coordinates and eigen covectors back; with M = P covectors to eigen
    /// coordinates and eigen directions back.
    fn map(
        &self,
        b: &[T],
        left_t: bool,
        (t, h, a, c): (&mut [T], &mut Vec<T>, &mut [T], &mut [T]),
    ) {
        let (n, m, k) = (self.n, self.m, self.k());
        let (nn, kk) = (n * n, k * k);
        crate::algebra::scratch::with_scratch(
            |(out, tmp, o, b_cache): &mut (
                Vec<T>,
                Vec<T>,
                Vec<T>,
                crate::algebra::ResidueCache,
            )| {
                out.resize(nn, T::zero());
                pi_congruence_cached(n, m, b, t, left_t, &mut out[..nn], Some(b_cache));
                t.copy_from_slice(&out[..nn]);
                if m > 0 {
                    let tb = if left_t { b'N' } else { b'T' };
                    *h = mul((b'N', tb), (m, k, k), (&h[..], m), (b, k));
                }
                tmp.resize(kk, T::zero());
                o.resize(kk, T::zero());
                for x in [a, c] {
                    congruence_cached(
                        k,
                        b,
                        x,
                        left_t,
                        &mut tmp[..kk],
                        &mut o[..kk],
                        Some(b_cache),
                    );
                    x.copy_from_slice(&o[..kk]);
                }
            },
        );
    }

    /// DĜ[H, A, C] (eigen coordinates, n×n).
    fn dg(&self, h: &[T], a: &[T], c: &[T], out: &mut [T]) {
        let (n, m, k) = (self.n, self.m, self.k());
        for j in 0..k {
            for i in 0..k {
                let ij = i + j * k;
                out[(m + i) + (m + j) * n] = self.c[ij] * a[ij] + self.d1[ij] * c[ij];
            }
        }
        if m == 0 {
            return;
        }
        let kk = k * k;
        let mk = m * k;
        let mm = m * m;
        let bh = &self.bh;
        let half: T = (0.5).as_T();
        crate::algebra::scratch::with_scratch(
            |(n1, t1, hn, x, y, z, bt): &mut (
                Vec<T>,
                Vec<T>,
                Vec<T>,
                Vec<T>,
                Vec<T>,
                Vec<T>,
                Vec<T>,
            )| {
                n1.resize(kk, T::zero());
                t1.resize(kk, T::zero());
                for ij in 0..kk {
                    n1[ij] = self.ct[ij] * a[ij] + self.at[ij] * c[ij];
                    t1[ij] = self.ea[ij] * a[ij] + self.ec[ij] * c[ij];
                }
                hn.resize(mk, T::zero());
                for e in 0..mk {
                    hn[e] = h[e] * self.nt[e / m];
                }
                x.resize(mm, T::zero());
                y.resize(mk, T::zero());
                z.resize(mm, T::zero());
                bt.resize(mk, T::zero());
                product((b'N', b'T'), (m, m, k), (&hn[..mk], m), (bh, m), &mut x[..mm]);
                product((b'N', b'N'), (m, k, k), (bh, m), (&n1[..kk], k), &mut y[..mk]);
                product((b'N', b'T'), (m, m, k), (&y[..mk], m), (bh, m), &mut z[..mm]);
                product((b'N', b'N'), (m, k, k), (bh, m), (&t1[..kk], k), &mut bt[..mk]);
                for j in 0..m {
                    for i in 0..m {
                        out[i + j * n] =
                            x[i + j * m] + x[j + i * m] + half * (z[i + j * m] + z[j + i * m]);
                    }
                }
                for j in 0..k {
                    for i in 0..m {
                        let v = h[i + j * m] * self.mg[j] + bt[i + j * m];
                        out[i + (m + j) * n] = v;
                        out[(m + j) + i * n] = v;
                    }
                }
            },
        );
    }

    /// DĜᵀ[R] for a symmetric n×n R: the eigen covector (H, A, C).
    fn dg_adj(&self, r: &[T], oh: &mut [T], oa: &mut [T], oc: &mut [T]) {
        let (n, m, k) = (self.n, self.m, self.k());
        for j in 0..k {
            for i in 0..k {
                let ij = i + j * k;
                let v = r[(m + i) + (m + j) * n];
                oa[ij] = self.c[ij] * v;
                oc[ij] = self.d1[ij] * v;
            }
        }
        if m == 0 {
            return;
        }
        let bh = &self.bh;
        let ruu: Vec<T> = (0..m * m).map(|e| r[e % m + e / m * n]).collect();
        let ruv: Vec<T> = (0..m * k).map(|e| r[e % m + (m + e / m) * n]).collect();
        let rb = mul((b'N', b'N'), (m, k, m), (&ruu, m), (bh, m));
        let two = T::one() + T::one();
        for e in 0..m * k {
            oh[e] = two * (rb[e] * self.nt[e / m] + ruv[e] * self.mg[e / m]);
        }
        let mm = mul((b'T', b'N'), (k, k, m), (bh, m), (&ruv, m));
        let om = mul((b'T', b'N'), (k, k, m), (bh, m), (&rb, m));
        let half: T = (0.5).as_T();
        for j in 0..k {
            for i in 0..k {
                let (ij, ji) = (i + j * k, j + i * k);
                let s = half * (om[ij] + om[ji]);
                oa[ij] += self.ea[ij] * mm[ij] + self.ea[ji] * mm[ji] + self.ct[ij] * s;
                oc[ij] += self.ec[ij] * mm[ij] + self.ec[ji] * mm[ji] + self.at[ij] * s;
            }
        }
    }

    /// v ← N⁻¹v = [I −DĜ; 0 I]·𝒬v
    pub(crate) fn to_eigen(&self, v: &mut [T]) {
        let (mut t, mut h, mut a, mut c) = self.split(v);
        self.map(&self.q, true, (&mut t, &mut h, &mut a, &mut c));
        let mut d = vec![T::zero(); t.len()];
        self.dg(&h, &a, &c, &mut d);
        t.iter_mut().zip(&d).for_each(|(t, &d)| *t -= d);
        self.join((&t, &h, &a, &c), v);
    }

    /// [`Self::to_eigen`] of a `v` that is zero outside the sorted indices `nz`,
    /// skipping congruences, GEMMs, and `dg` for empty blocks and reusing
    /// thread-local scratch buffers.
    pub(crate) fn to_eigen_sparse(&self, v: &mut [T], nz: &[usize]) {
        let (n, m, k) = (self.n, self.m, self.k());
        let (tn, mk, tk) = (triangular_number(n), m * k, triangular_number(k));
        let lo_h = nz.partition_point(|&i| i < tn);
        let lo_a = nz.partition_point(|&i| i < tn + mk);
        let lo_c = nz.partition_point(|&i| i < tn + mk + tk);
        let has_t = lo_h > 0;
        let has_h = lo_h < lo_a;
        let has_a = lo_a < lo_c;
        let has_c = lo_c < nz.len();
        if !(has_t || has_h || has_a || has_c) {
            return;
        }
        let (nn, kk) = (n * n, k * k);
        let mut q_cache = self.q_cache.clone();
        crate::algebra::scratch::with_scratch(
            |(t, h, a, c, d): &mut (Vec<T>, Vec<T>, Vec<T>, Vec<T>, Vec<T>)| {
                t.resize(nn, T::zero());
                if has_t {
                    smat(n, &v[..tn], &mut t[..nn]);
                    d.resize(nn, T::zero());
                    pi_congruence_cached(
                        n,
                        m,
                        &self.q,
                        &t[..nn],
                        true,
                        &mut d[..nn],
                        Some(&mut q_cache),
                    );
                    t[..nn].copy_from_slice(&d[..nn]);
                } else {
                    t[..nn].fill(T::zero());
                }
                h.resize(mk, T::zero());
                if has_h {
                    if m > 0 {
                        product(
                            (b'N', b'N'),
                            (m, k, k),
                            (&v[tn..tn + mk], m),
                            (&self.q, k),
                            &mut h[..mk],
                        );
                    }
                } else {
                    h[..mk].fill(T::zero());
                }
                a.resize(kk, T::zero());
                if has_a {
                    super::oprelentrcone::congruence_sparse(
                        k,
                        &self.q,
                        Some(&mut q_cache),
                        &nz[lo_a..lo_c],
                        tn + mk,
                        &mut v[tn + mk..tn + mk + tk],
                    );
                    smat(k, &v[tn + mk..tn + mk + tk], &mut a[..kk]);
                } else {
                    a[..kk].fill(T::zero());
                }
                c.resize(kk, T::zero());
                if has_c {
                    super::oprelentrcone::congruence_sparse(
                        k,
                        &self.q,
                        Some(&mut q_cache),
                        &nz[lo_c..],
                        tn + mk + tk,
                        &mut v[tn + mk + tk..],
                    );
                    smat(k, &v[tn + mk + tk..], &mut c[..kk]);
                } else {
                    c[..kk].fill(T::zero());
                }
                if has_h || has_a || has_c {
                    d.resize(nn, T::zero());
                    d[..nn].fill(T::zero());
                    self.dg(&h[..mk], &a[..kk], &c[..kk], &mut d[..nn]);
                    for i in 0..nn {
                        t[i] -= d[i];
                    }
                }
                self.join((&t[..nn], &h[..mk], &a[..kk], &c[..kk]), v);
            },
        );
    }

    /// v ← N⁻ᵀv = 𝒬ᵀ·[I 0; −DĜᵀ I]v
    pub(crate) fn from_eigen(&self, v: &mut [T]) {
        let (mut t, mut h, mut a, mut c) = self.split(v);
        let k = self.k();
        let (mut oh, mut oa, mut oc) = (
            vec![T::zero(); h.len()],
            vec![T::zero(); k * k],
            vec![T::zero(); k * k],
        );
        self.dg_adj(&t, &mut oh, &mut oa, &mut oc);
        h.iter_mut().zip(&oh).for_each(|(x, &d)| *x -= d);
        a.iter_mut().zip(&oa).for_each(|(x, &d)| *x -= d);
        c.iter_mut().zip(&oc).for_each(|(x, &d)| *x -= d);
        self.map(&self.q, false, (&mut t, &mut h, &mut a, &mut c));
        self.join((&t, &h, &a, &c), v);
    }
}

/// The KKT row transform of an operator relative entropy cone or its limit.
#[derive(Clone)]
pub(crate) enum EigenRows<T> {
    Ore(OpRelEntropyRows<T>),
    Limit(OpRelEntropyLimitRows<T>),
}

impl<T: FloatT> Default for EigenRows<T> {
    fn default() -> Self {
        Self::Ore(OpRelEntropyRows::default())
    }
}

impl<T: FloatT> EigenRows<T> {
    /// The rows of `cone`'s current scaling.
    pub(crate) fn update(&mut self, cone: &SupportedCone<T>) {
        match cone {
            SupportedCone::OpRelEntropyCone(c) => match self {
                Self::Ore(t) => t.clone_from(c.rows()),
                s => *s = Self::Ore(c.rows().clone()),
            },
            SupportedCone::OpRelEntropyLimitCone(c) => match self {
                Self::Limit(t) => t.clone_from(c.rows()),
                s => *s = Self::Limit(c.rows().clone()),
            },
            _ => {}
        }
    }

    pub(crate) fn to_eigen(&self, v: &mut [T]) {
        match self {
            Self::Ore(t) => t.to_eigen(v),
            Self::Limit(t) => t.to_eigen(v),
        }
    }

    /// [`Self::to_eigen`] of a v that is zero outside the sorted rows `nz`.
    pub(crate) fn to_eigen_sparse(&self, v: &mut [T], nz: &[usize]) {
        match self {
            Self::Ore(t) => t.to_eigen_sparse(v, nz),
            Self::Limit(t) => t.to_eigen_sparse(v, nz),
        }
    }

    pub(crate) fn from_eigen(&self, v: &mut [T]) {
        match self {
            Self::Ore(t) => t.from_eigen(v),
            Self::Limit(t) => t.from_eigen(v),
        }
    }
}

/// S₀'s border data: Ŵ_UU, Ŵ_UV, Ŵ_UU·B̂, Ω = B̂ᵀŴ_UUB̂, Z = B̂ᵀŴ_UV.
#[derive(Clone, Default)]
struct Border<T> {
    wuu: Vec<T>,
    wuv: Vec<T>,
    wb: Vec<T>,
    om: Vec<T>,
    z: Vec<T>,
}

/// Barrier oracle at an interior point, in the eigenbasis of (A, C).
#[derive(Clone)]
pub(crate) struct Oracle<T> {
    rows: OpRelEntropyLimitRows<T>,
    p: Vec<T>,
    /// the ORE oracle of the VV block: λ, g, g⁽¹⁾, c and W = Ŵ_VV
    vv: Ore<T>,
    nodes: Nodes<T>,
    sh: Vec<T>,
    ls: Vec<T>,
    w: Vec<T>,
    /// (K_AA, K_AC, K_CC, L₀, L₁) per ordered index triple (built on demand)
    k3: Vec<T>,
    border: Border<T>,
    /// Lower Cholesky factor of S₀ (built on demand; None if not ≻ 0).
    s0l: Option<Option<Vec<T>>>,
    /// F(s) (the tests check the gradient against it)
    #[cfg(test)]
    pub barrier: T,
}

/// Complete the square in the rectangular coordinates once per trial.
/// The remaining quadratic form is anchor + rhsᵀ S_reduced⁻¹ rhs.
struct Reduction<T> {
    lower: T,
    upper: T,
    anchor: T,
    rhs: Vec<T>,
    chol: Vec<T>,
}

impl<T: FloatT> Oracle<T> {
    /// None unless s is interior.
    pub(crate) fn new(n: usize, m: usize, s: &[T]) -> Option<Self> {
        let k = n - m;
        let (tn, mk, tk, kk) = (triangular_number(n), m * k, triangular_number(k), k * k);
        let (st, rest) = s.split_at(tn);
        let (sb, rest) = rest.split_at(mk);
        let (sa, sc_in) = rest.split_at(tk);
        for i in 0..k {
            let d = tri(i, i);
            if !(sa[d].is_finite()
                && sa[d] > T::zero()
                && sc_in[d].is_finite()
                && sc_in[d] > T::zero())
            {
                return None;
            }
        }
        #[derive(Default)]
        struct LimitOracleScratch<T> {
            la: Vec<T>,
            li: Vec<T>,
            cm: Vec<T>,
            tmp: Vec<T>,
            psi: Vec<T>,
            u: Vec<T>,
            tm: Vec<T>,
        }
        let is_f64 = std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>();
        crate::algebra::scratch::with_scratch(|sc: &mut LimitOracleScratch<T>| {
            sc.la.resize(kk, T::zero());
            smat(k, sa, &mut sc.la[..kk]);
            if !cholesky(k, &mut sc.la[..kk]) {
                return None;
            }
            sc.li.resize(kk, T::zero());
            lower_inverse(k, &sc.la[..kk], &mut sc.li[..kk]);
            sc.cm.resize(kk, T::zero());
            smat(k, sc_in, &mut sc.cm[..kk]);
            sc.tmp.resize(kk, T::zero());
            sc.psi.resize(kk, T::zero());
            congruence(
                k,
                &sc.li[..kk],
                &sc.cm[..kk],
                false,
                &mut sc.tmp[..kk],
                &mut sc.psi[..kk],
            );
            let mut lam = vec![T::zero(); k];
            sc.u.resize(kk, T::zero());
            if !sym_eig(k, &mut sc.psi[..kk], &mut lam, &mut sc.u[..kk]) {
                return None;
            }
            if !lam.iter().all(|&l| l.is_finite() && l > T::zero()) {
                return None;
            }
            let mut q = vec![T::zero(); kk];
            if is_f64 && k > 0 {
                q.copy_from_slice(&sc.u[..kk]);
                let ki = k as i32;
                // SAFETY: checked `T == f64`.
                unsafe {
                    let li_f = std::slice::from_raw_parts(sc.li.as_ptr() as *const f64, kk);
                    let q_f = std::slice::from_raw_parts_mut(q.as_mut_ptr() as *mut f64, kk);
                    blas::dtrmm(b'L', b'L', b'T', b'N', ki, ki, 1.0, li_f, ki, q_f, ki);
                }
            } else {
                gemm(true, false, k, &sc.li[..kk], &sc.u[..kk], &mut q);
            }
            let g: Vec<T> = lam.iter().map(|&l| -l.ln()).collect();
            let mut nodes = Nodes::new_partial(&lam, &g);
            let mut rows = OpRelEntropyLimitRows {
                n,
                m,
                ..Default::default()
            };
            if m > 0 {
                rows.bh = mul((b'N', b'N'), (m, k, k), (sb, m), (&q, k));
                rows.nt = (0..k).map(|i| nodes.divided(&[i, k, k], 1)[0]).collect();
                rows.mg = (0..k).map(|i| -nodes.pair[i + k * (k + 1)]).collect();
            }
            sc.tm.resize(n * n, T::zero());
            smat(n, st, &mut sc.tm[..n * n]);
            let mut sh = vec![T::zero(); n * n];
            pi_congruence(n, m, &q, &sc.tm[..n * n], true, &mut sh);
            for i in 0..k {
                sh[(m + i) + (m + i) * n] -= g[i];
            }
            if m > 0 {
                let bh = &rows.bh;
                let hn: Vec<T> = (0..mk).map(|e| bh[e] * rows.nt[e / m]).collect();
                let bnb = mul((b'N', b'T'), (m, m, k), (&hn, m), (bh, m));
                let half: T = (0.5).as_T();
                for j in 0..m {
                    for i in 0..m {
                        sh[i + j * n] -= half * (bnb[i + j * m] + bnb[j + i * m]);
                    }
                }
                for j in 0..k {
                    for i in 0..m {
                        let v = bh[i + j * m] * rows.mg[j];
                        sh[i + (m + j) * n] -= v;
                        sh[(m + j) + i * n] -= v;
                    }
                }
            }
            let mut ls = sh.clone();
            if !cholesky(n, &mut ls) {
                return None;
            }
            nodes.fill_pairs(&g);
            // Defer P = L_A U past `T' - G ≻ 0` Cholesky check.
            let mut p = vec![T::zero(); kk];
            if is_f64 && k > 0 {
                p.copy_from_slice(&sc.u[..kk]);
                let ki = k as i32;
                // SAFETY: checked `T == f64`.
                unsafe {
                    let la_f = std::slice::from_raw_parts(sc.la.as_ptr() as *const f64, kk);
                    let p_f = std::slice::from_raw_parts_mut(p.as_mut_ptr() as *mut f64, kk);
                    blas::dtrmm(b'L', b'L', b'N', b'N', ki, ki, 1.0, la_f, ki, p_f, ki);
                }
            } else {
                gemm(false, false, k, &sc.la[..kk], &sc.u[..kk], &mut p);
            }
            let w = spd_inverse(n, ls.clone())?;
            #[cfg(test)]
            let barrier = {
                let two = T::one() + T::one();
                let mut logdet_s = T::zero();
                let mut logdet_a = T::zero();
                for i in 0..n {
                    logdet_s += two * ls[i + i * n].ln();
                }
                for i in 0..k {
                    logdet_a += two * sc.la[i + i * k].ln();
                }
                let three: T = (3.0).as_T();
                -logdet_s - three * logdet_a + g.iter().fold(T::zero(), |a, &v| a + v)
            };
            let mut wvv = vec![T::zero(); kk];
            for j in 0..k {
                for i in 0..k {
                    wvv[i + j * k] = w[(m + i) + (m + j) * n];
                }
            }
            let vv = Ore::eigen_part(lam, wvv);
            rows.q = q;
            rows.c = vv.c.clone();
            rows.d1 = vv.d1.clone();
            if m > 0 {
                for v in [&mut rows.at, &mut rows.ct, &mut rows.ea, &mut rows.ec] {
                    v.resize(kk, T::zero());
                }
                let lam = &vv.lam;
                for j in 0..k {
                    for i in 0..=j {
                        let ([a4, c4, _], [g3, _, _]) = nodes.divided_with_k(&[i, j], 2, 1);
                        for (ij, lj) in [(i + j * k, lam[j]), (j + i * k, lam[i])] {
                            rows.at[ij] = a4;
                            rows.ct[ij] = c4;
                            rows.ec[ij] = -g3;
                            rows.ea[ij] = lj * g3;
                        }
                    }
                }
            }
            Some(Self {
                rows,
                p,
                vv,
                nodes,
                sh,
                ls,
                w,
                k3: Vec::new(),
                border: Border::default(),
                s0l: None,
                #[cfg(test)]
                barrier,
            })
        })
    }

    /// The second-order kernels and border data of S₀.
    fn ensure_k3(&mut self) {
        self.vv.ensure_d2();
        let (m, k) = (self.rows.m, self.rows.k());
        if m == 0 || !self.k3.is_empty() {
            return;
        }
        let ids: Vec<[usize; 3]> = (0..k)
            .flat_map(|a| (a..k).flat_map(move |b| (b..k).map(move |c| [a, b, c])))
            .collect();
        let mut x = vec![T::zero(); 5 * ids.len()];
        let nodes = &self.nodes;
        pieces::<T>(&mut x, 5 * k, 1024 * ids.len(), |piece, out| {
            for (o, t) in out.chunks_exact_mut(5).zip(&ids[piece * k..]) {
                let ([g5, p5, c5], [g4, p4, _]) = nodes.divided_with_k(&t[..], 3, 2);
                o.copy_from_slice(&[-c5, p5, g5, -g4, -p4]);
            }
        });
        let mut k3 = vec![T::zero(); 5 * k * k * k];
        for (&[a, b, c], v) in ids.iter().zip(x.chunks_exact(5)) {
            for (i, j, l) in [
                (a, b, c),
                (a, c, b),
                (b, a, c),
                (b, c, a),
                (c, a, b),
                (c, b, a),
            ] {
                let at = 5 * (i + k * (j + k * l));
                k3[at..at + 5].copy_from_slice(v);
            }
        }
        self.k3 = k3;
        self.ensure_border();
    }

    fn ensure_border(&mut self) {
        let (n, m, k) = (self.rows.n, self.rows.m, self.rows.k());
        if m == 0 || !self.border.wuu.is_empty() {
            return;
        }
        let (w, bh) = (&self.w, &self.rows.bh);
        let wuu: Vec<T> = (0..m * m).map(|e| w[e % m + e / m * n]).collect();
        let wuv: Vec<T> = (0..m * k).map(|e| w[e % m + (m + e / m) * n]).collect();
        let wb = mul((b'N', b'N'), (m, k, m), (&wuu, m), (bh, m));
        let mut om = mul((b'T', b'N'), (k, k, m), (bh, m), (&wb, m));
        symmetrize(k, &mut om);
        let z = mul((b'T', b'N'), (k, k, m), (bh, m), (&wuv, m));
        self.border = Border {
            wuu,
            wuv,
            wb,
            om,
            z,
        };
    }

    /// Primal gradient ∇F(s).
    #[cfg(test)]
    pub(crate) fn gradient(&self, out: &mut [T]) {
        let rows = &self.rows;
        let (m, k) = (rows.m, rows.k());
        let (mut gh, mut ga, mut gc) = (
            vec![T::zero(); m * k],
            vec![T::zero(); k * k],
            vec![T::zero(); k * k],
        );
        rows.dg_adj(&self.w, &mut gh, &mut ga, &mut gc);
        for i in 0..k {
            ga[i + i * k] -= T::one();
            gc[i + i * k] -= self.vv.lam[i].recip();
        }
        let mut gt: Vec<T> = self.w.iter().map(|&v| -v).collect();
        rows.map(&rows.q, false, (&mut gt, &mut gh, &mut ga, &mut gc));
        rows.join((&gt, &gh, &ga, &gc), out);
    }

    /// The border part of S₀y, y = (H, A, C) in eigen coordinates (A, C
    /// full k×k): adds to `oh` and to the unsymmetrized `ra`, `rc`. Reads only
    /// the columns `hcols` of H and the entries `pairs` of A, C (both
    /// orders), so a unit column of S₀ costs O(k). The terms are the
    /// gradients of ½⟨Ŵ, D²Ĝ[y, y]⟩ outside Ŵ_VV:
    /// ⟨Ŵ_UU, HñHᵀ⟩ + 2⟨HᵀŴ_UUB̂, N₁⟩ + ½⟨Ω, D²N[y, y]⟩ + 2⟨HᵀŴ_UV, T₁⟩
    /// + 2⟨Z, T₂⟩, N₁ = c̃∘A + ã∘C, T₁ = eᴬ∘A + eᶜ∘C and T₂ the second-order
    /// term of N(A − C) (module docs).
    #[allow(clippy::too_many_arguments)]
    fn schur_border(
        &self,
        (h, a, c): (&[T], &[T], &[T]),
        hcols: &[usize],
        pairs: &[(usize, usize)],
        oh: &mut [T],
        ra: &mut [T],
        rc: &mut [T],
    ) {
        let rows = &self.rows;
        let (m, k) = (rows.m, rows.k());
        let Border {
            wuu,
            wuv,
            wb,
            om,
            z,
        } = &self.border;
        let (nt, ct, at, ea, ec, lam) = (
            &rows.nt,
            &rows.ct,
            &rows.at,
            &rows.ea,
            &rows.ec,
            &self.vv.lam,
        );
        let two = T::one() + T::one();
        for &l in hcols {
            // ⟨Ŵ_UU, HñHᵀ⟩
            for b in 0..m {
                let hb = h[b + l * m];
                if hb == T::zero() {
                    continue;
                }
                let f = two * nt[l] * hb;
                for i in 0..m {
                    oh[i + l * m] += f * wuu[i + b * m];
                }
            }
            // (HᵀŴ_UUB̂)ₗ_q and (HᵀŴ_UV)ₗ_q
            for qq in 0..k {
                let (mut xw, mut x4) = (T::zero(), T::zero());
                for i in 0..m {
                    xw += h[i + l * m] * wb[i + qq * m];
                    x4 += h[i + l * m] * wuv[i + qq * m];
                }
                let (lq, ql) = (l + qq * k, qq + l * k);
                ra[lq] += ct[lq] * xw + two * ea[lq] * x4;
                ra[ql] += ct[ql] * xw;
                rc[lq] += at[lq] * xw + two * ec[lq] * x4;
                rc[ql] += at[ql] * xw;
            }
        }
        for &(x, y) in pairs {
            let xy = x + y * k;
            let (ax, cx) = (a[xy], c[xy]);
            let n1 = ct[xy] * ax + at[xy] * cx;
            let t1 = ea[xy] * ax + ec[xy] * cx;
            for i in 0..m {
                oh[i + y * m] += two * wb[i + x * m] * n1;
                oh[i + x * m] += two * wuv[i + y * m] * t1;
            }
            let d = cx - lam[y] * ax;
            for zz in 0..k {
                let kv = &self.k3[5 * (zz + k * (x + k * y))..][..5];
                // ½⟨Ω, D²N⟩
                let (ua, uc) = (kv[0] * ax + kv[1] * cx, kv[1] * ax + kv[2] * cx);
                let (oy, ox) = (om[y + zz * k], om[zz + x * k]);
                ra[x + zz * k] += ua * oy;
                rc[x + zz * k] += uc * oy;
                ra[zz + y * k] += ua * ox;
                rc[zz + y * k] += uc * ox;
                // 2⟨Z, T₂⟩: through the first factor (index p = zz) ...
                let f = two * z[zz + y * k] * d;
                rc[zz + x * k] += kv[3] * f;
                ra[zz + x * k] += kv[4] * f;
                // ... and the second (index q = zz)
                let s = two * z[x + zz * k] * (kv[3] * cx + kv[4] * ax);
                rc[y + zz * k] += s;
                ra[y + zz * k] -= lam[zz] * s;
            }
        }
    }

    /// S₀y for y = (H, A, C) (eigen coordinates, full matrices): the ORE's
    /// VV terms and log-dets plus the border.
    #[allow(clippy::too_many_arguments)]
    fn schur_apply(
        &self,
        y: (&[T], &[T], &[T]),
        oh: &mut [T],
        oa: &mut [T],
        oc: &mut [T],
        ws: &mut Vec<T>,
    ) {
        let (m, k) = (self.rows.m, self.rows.k());
        self.vv.schur_apply(y.1, y.2, oa, oc, ws);
        oh.fill(T::zero());
        if m == 0 {
            return;
        }
        let kk = k * k;
        let (mut ra, mut rc) = (vec![T::zero(); kk], vec![T::zero(); kk]);
        let cols: Vec<usize> = (0..k).collect();
        let pairs: Vec<(usize, usize)> = (0..k).flat_map(|j| (0..k).map(move |i| (i, j))).collect();
        self.schur_border(y, &cols, &pairs, oh, &mut ra, &mut rc);
        let half: T = (0.5).as_T();
        for j in 0..k {
            for i in 0..k {
                let (ij, ji) = (i + j * k, j + i * k);
                oa[ij] += half * (ra[ij] + ra[ji]);
                oc[ij] += half * (rc[ij] + rc[ji]);
            }
        }
    }

    /// Hessian product ∇²F(s)[d].
    pub(crate) fn hess_prod(&mut self, d: &[T], out: &mut [T]) {
        self.ensure_k3();
        let rows = &self.rows;
        let (n, m, k) = (rows.n, rows.m, rows.k());
        let nn = n * n;
        let (mut t, mut h, mut a, mut c) = rows.split(d);
        rows.map(&rows.q, true, (&mut t, &mut h, &mut a, &mut c));
        let mut dd = vec![T::zero(); nn];
        rows.dg(&h, &a, &c, &mut dd);
        for e in 0..nn {
            dd[e] = t[e] - dd[e];
        }
        // R = Ŵ(Ĥ_T − DĜ[y])Ŵ; outputs (R, S₀y − DĜᵀR).
        let mut r = vec![T::zero(); nn];
        congruence(n, &self.w, &dd, false, &mut t, &mut r);
        let (mut oh, mut oa, mut oc) = (
            vec![T::zero(); m * k],
            vec![T::zero(); k * k],
            vec![T::zero(); k * k],
        );
        let mut ws = Vec::new();
        self.schur_apply((&h, &a, &c), &mut oh, &mut oa, &mut oc, &mut ws);
        rows.dg_adj(&r, &mut h, &mut a, &mut c);
        oh.iter_mut().zip(&h).for_each(|(o, &v)| *o -= v);
        oa.iter_mut().zip(&a).for_each(|(o, &v)| *o -= v);
        oc.iter_mut().zip(&c).for_each(|(o, &v)| *o -= v);
        rows.map(&rows.q, false, (&mut r, &mut oh, &mut oa, &mut oc));
        rows.join((&r, &oh, &oa, &oc), out);
    }

    /// Direct O(m + k) scatter of one unit column's border contribution into
    /// `column` (pre-populated with the ORE VV block), dropping `schur_matrix`
    /// from O(n⁴) to O(n³).
    fn schur_border_unit_column(&self, col: usize, upper: &[(usize, usize)], column: &mut [T]) {
        let rows = &self.rows;
        let (m, k) = (rows.m, rows.k());
        let (mk, tk) = (m * k, triangular_number(k));
        let Border {
            wuu,
            wuv,
            wb,
            om,
            z,
        } = &self.border;
        let (nt, ct, at, ea, ec, lam) = (
            &rows.nt,
            &rows.ct,
            &rows.at,
            &rows.ea,
            &rows.ec,
            &self.vv.lam,
        );
        let two = T::one() + T::one();
        let inv_sqrt2 = T::FRAC_1_SQRT_2();
        let add_svec_lower = |column: &mut [T], part_offset: usize, r: usize, c: usize, val: T| {
            let (i, j) = if r <= c { (r, c) } else { (c, r) };
            let row = part_offset + tri(i, j);
            if row >= col {
                column[row] += if i == j { val } else { val * inv_sqrt2 };
            }
        };
        if col < mk {
            let (b, l) = (col % m, col / m);
            let f = two * nt[l];
            for i in b..m {
                column[i + l * m] += f * wuu[i + b * m];
            }
            for qq in 0..k {
                let xw = wb[b + qq * m];
                let x4 = wuv[b + qq * m];
                let (lq, ql) = (l + qq * k, qq + l * k);
                add_svec_lower(column, mk, l, qq, ct[lq] * xw + two * ea[lq] * x4);
                add_svec_lower(column, mk, qq, l, ct[ql] * xw);
                add_svec_lower(column, mk + tk, l, qq, at[lq] * xw + two * ec[lq] * x4);
                add_svec_lower(column, mk + tk, qq, l, at[ql] * xw);
            }
        } else {
            let e = col - mk;
            let is_a = e < tk;
            let (pi, pj) = upper[e % tk];
            let u = if pi == pj { T::one() } else { inv_sqrt2 };
            let pair_buf = [(pi, pj), (pj, pi)];
            let pairs = if pi == pj {
                &pair_buf[..1]
            } else {
                &pair_buf[..2]
            };
            for &(x, y) in pairs {
                let k3_xy = &self.k3[5 * k * (x + k * y)..];
                if is_a {
                    let d = -lam[y] * u;
                    for zz in 0..k {
                        let kv = &k3_xy[5 * zz..5 * zz + 5];
                        let (ua, uc) = (kv[0] * u, kv[1] * u);
                        let (oy, ox) = (om[y + zz * k], om[zz + x * k]);
                        add_svec_lower(column, mk, x, zz, ua * oy);
                        add_svec_lower(column, mk + tk, x, zz, uc * oy);
                        add_svec_lower(column, mk, zz, y, ua * ox);
                        add_svec_lower(column, mk + tk, zz, y, uc * ox);
                        let f = two * z[zz + y * k] * d;
                        add_svec_lower(column, mk + tk, zz, x, kv[3] * f);
                        add_svec_lower(column, mk, zz, x, kv[4] * f);
                        let s = two * z[x + zz * k] * (kv[4] * u);
                        add_svec_lower(column, mk + tk, y, zz, s);
                        add_svec_lower(column, mk, y, zz, -lam[zz] * s);
                    }
                } else {
                    // C column: all A rows (< mk + tk <= col) are strictly above diagonal.
                    let two_u = two * u;
                    for zz in 0..k {
                        let kv = &k3_xy[5 * zz..5 * zz + 5];
                        let uc = kv[2] * u;
                        let (oy, ox) = (om[y + zz * k], om[zz + x * k]);
                        add_svec_lower(column, mk + tk, x, zz, uc * oy);
                        add_svec_lower(column, mk + tk, zz, y, uc * ox);
                        let f = two_u * z[zz + y * k];
                        add_svec_lower(column, mk + tk, zz, x, kv[3] * f);
                        let s = two_u * z[x + zz * k] * kv[3];
                        add_svec_lower(column, mk + tk, y, zz, s);
                    }
                }
            }
        }
    }

    /// Lower triangle of S₀ (column-major, order mk + 2t(k)) in eigen coordinates
    /// (vec H | svec A | svec C): the ORE's lower block of (A, C) plus the
    /// border's unit columns in O(n³) time.
    pub(super) fn schur_matrix_lower(&mut self) -> Vec<T> {
        self.ensure_k3();
        let (m, k) = (self.rows.m, self.rows.k());
        let core = self.vv.schur_matrix_lower();
        if m == 0 {
            return core;
        }
        let (mk, tk) = (m * k, triangular_number(k));
        let (nc, ny) = (2 * tk, mk + 2 * tk);
        let mut s0 = zeros::<T>(ny * ny);
        for j in 0..nc {
            s0[(mk + j) * ny + mk + j..][..nc - j].copy_from_slice(&core[j * nc + j..(j + 1) * nc]);
        }
        drop(core);
        let upper: Vec<(usize, usize)> =
            (0..k).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
        let this = &*self;
        pieces::<T>(&mut s0, k * ny, 32 * k * ny, |piece, cols| {
            for (cidx, column) in cols.chunks_exact_mut(ny).enumerate() {
                let col = piece * k + cidx;
                this.schur_border_unit_column(col, &upper, column);
            }
        });
        s0
    }

    /// Lower Cholesky factor of S₀.
    /// When `m > 0`, exploits the exact Kronecker block-diagonal leading block
    /// `S₁₁ = diag(2ñ) ⊗ W_UU` (factoring `W_UU` once in O(m³)), solving only
    /// the `≤ 2k` nonzero rows of `S₂₁` per block-column (O(k²m²)), updating
    /// `S₂₂ -= L₂₁ L₂₁ᵀ` sparsely (O(k³m)), and factoring only the `2t(k)`
    /// trailing block (4×–11× fewer flops than dense `ny³ / 3`).
    fn schur_factor(&mut self) -> Option<Vec<T>> {
        let (m, k) = (self.rows.m, self.rows.k());
        if m == 0 {
            let mut s0 = self.schur_matrix_lower();
            let ny = self.ny();
            let timer = crate::receipt::start();
            let ok = schur_cholesky(ny, &mut s0);
            crate::receipt::finish("ore.schur_cholesky", timer);
            return ok.then_some(s0);
        }
        let mut s0 = self.schur_matrix_lower();
        let (mk, tk) = (m * k, triangular_number(k));
        let (nc, ny) = (2 * tk, mk + 2 * tk);
        let timer = crate::receipt::start();
        // 1. Factor W_UU (m × m) once.
        let mut l_uu = self.border.wuu.clone();
        if !cholesky(m, &mut l_uu) {
            crate::receipt::finish("ore.schur_cholesky", timer);
            return None;
        }
        let two = T::one() + T::one();
        let mut s_nt = vec![T::zero(); k];
        let mut inv_s_nt = vec![T::zero(); k];
        for l in 0..k {
            let d = two * self.rows.nt[l];
            if !(d > T::zero()) {
                crate::receipt::finish("ore.schur_cholesky", timer);
                return None;
            }
            let rt = d.sqrt();
            s_nt[l] = rt;
            inv_s_nt[l] = rt.recip();
        }
        // Write L₁₁ = diag(√(2ñ_l) L_UU) into the leading mk × mk diagonal blocks.
        for l in 0..k {
            let sc = s_nt[l];
            let base = l * m;
            for j in 0..m {
                let dst = (base + j) * ny + base;
                let src = j * m;
                for i in j..m {
                    s0[dst + i] = sc * l_uu[src + i];
                }
            }
        }
        // 2. Sparse L₂₁ = S₂₁ L₁₁⁻ᵀ: block-column l has nonzero entries only in
        //    the ≤ 2k rows corresponding to pairs (l, q) / (q, l) in A and C.
        let mut active_rows: Vec<Vec<usize>> = Vec::with_capacity(k);
        for l in 0..k {
            let mut rows = Vec::with_capacity(2 * k);
            for q in 0..k {
                let p = tri(l.min(q), l.max(q));
                rows.push(p);
                rows.push(tk + p);
            }
            rows.sort_unstable();
            rows.dedup();
            active_rows.push(rows);
        }
        let mut l21_blocks: Vec<Vec<T>> = (0..k)
            .map(|l| vec![T::zero(); active_rows[l].len() * m])
            .collect();
        // Store L_UU rows contiguously when m >= 16 so forward solves use exact `dot_slices`.
        let mut l_uu_rows: Vec<T> = Vec::new();
        if T::IS_MPFR && m >= 16 {
            l_uu_rows.resize(m * (m + 1) / 2, T::zero());
            for i in 0..m {
                let off = i * (i + 1) / 2;
                for p in 0..=i {
                    l_uu_rows[off + p] = l_uu[i + p * m];
                }
            }
        }
        {
            let s0_ptr = Out(s0.as_mut_ptr());
            let blk_ptrs: Vec<usize> = l21_blocks.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
            let active_ref = &active_rows;
            let inv_ref = &inv_s_nt;
            let l_uu_ref = &l_uu;
            let l_uu_rows_ref = &l_uu_rows;
            items::<T>(k, k * (2 * k) * m * m / 2, |l| {
                let rows = &active_ref[l];
                let inv = inv_ref[l];
                let base = l * m;
                let s0_base = &s0_ptr;
                // SAFETY: each `l` exclusively owns `l21_blocks[l]` and columns `l*m..(l+1)*m` of `s0`.
                let block = unsafe {
                    std::slice::from_raw_parts_mut(blk_ptrs[l] as *mut T, rows.len() * m)
                };
                for (ri, &r_sub) in rows.iter().enumerate() {
                    let r = mk + r_sub;
                    let row = &mut block[ri * m..(ri + 1) * m];
                    for p in 0..m {
                        row[p] = unsafe { *s0_base.0.add((base + p) * ny + r) };
                    }
                    // Forward solve L_UU * x = rhs, then scale by 1 / √(2ñ_l).
                    if !l_uu_rows_ref.is_empty() {
                        for i in 0..m {
                            let off = i * (i + 1) / 2;
                            let mut sum = row[i];
                            if i > 0 {
                                sum -= T::dot_slices(&l_uu_rows_ref[off..off + i], &row[..i]);
                            }
                            row[i] = sum / l_uu_rows_ref[off + i];
                        }
                    } else {
                        for i in 0..m {
                            let mut sum = row[i];
                            for p in 0..i {
                                sum -= l_uu_ref[i + p * m] * row[p];
                            }
                            row[i] = sum / l_uu_ref[i + i * m];
                        }
                    }
                    for p in 0..m {
                        let v = row[p] * inv;
                        row[p] = v;
                        unsafe { *s0_base.0.add((base + p) * ny + r) = v };
                    }
                }
            });
        }
        // 3. Extract lower triangle of S₂₂ and apply sparse update S₂₂ -= Σ_l L₂₁⁽ˡ⁾ (L₂₁⁽ˡ⁾)ᵀ.
        let mut s22 = zeros::<T>(nc * nc);
        for j in 0..nc {
            s22[j * nc + j..(j + 1) * nc]
                .copy_from_slice(&s0[(mk + j) * ny + (mk + j)..(mk + j) * ny + ny]);
        }
        for l in 0..k {
            let rows = &active_rows[l];
            let block = &l21_blocks[l];
            for (b_idx, &rb) in rows.iter().enumerate() {
                let vb = &block[b_idx * m..(b_idx + 1) * m];
                for (a_idx, &ra) in rows[b_idx..].iter().enumerate() {
                    let va = &block[(b_idx + a_idx) * m..(b_idx + a_idx + 1) * m];
                    // rows is sorted ascending, so ra >= rb (lower triangle).
                    s22[ra + rb * nc] -= T::dot_slices(va, vb);
                }
            }
        }
        // 4. Factor trailing nc × nc Schur complement.
        let ok = schur_cholesky(nc, &mut s22);
        if ok {
            for j in 0..nc {
                s0[(mk + j) * ny + (mk + j)..(mk + j) * ny + ny]
                    .copy_from_slice(&s22[j * nc + j..(j + 1) * nc]);
            }
            if ny >= DOT_PANEL_MIN && T::IS_MPFR {
                mirror_lower(ny, &mut s0);
            }
        }
        crate::receipt::finish("ore.schur_cholesky", timer);
        ok.then_some(s0)
    }

    fn ny(&self) -> usize {
        let k = self.rows.k();
        self.rows.m * k + 2 * triangular_number(k)
    }

    /// S₀⁻¹ (column-major) in eigen coordinates.
    #[cfg(test)]
    pub(crate) fn schur_inverse(&mut self) -> Option<Vec<T>> {
        let ny = self.ny();
        let l = self.schur_factor()?;
        let timer = crate::receipt::start();
        let s0i = spd_inverse(ny, l);
        crate::receipt::finish("ore.schur_inverse", timer);
        s0i
    }

    /// ⟨z, (∇²F)⁻¹z⟩ = t + vᵀS₀⁻¹v with t = tr(ŜR̂ŜR̂) = ‖L_ŜᵀR̂L_Ŝ‖²,
    /// (R̂, ŷ) = 𝒬⁻ᵀz and v = ŷ + DĜᵀ[R̂]. Returns (t, v).
    fn dual_parts(&self, z: &[T]) -> (T, Vec<T>) {
        let rows = &self.rows;
        let (n, m, k) = (rows.n, rows.m, rows.k());
        let (mk, tk) = (m * k, triangular_number(k));
        let (mut t, mut h, mut a, mut c) = rows.split(z);
        rows.map(&self.p, true, (&mut t, &mut h, &mut a, &mut c));
        let (mut oh, mut oa, mut oc) = (
            vec![T::zero(); mk],
            vec![T::zero(); k * k],
            vec![T::zero(); k * k],
        );
        rows.dg_adj(&t, &mut oh, &mut oa, &mut oc);
        let mut x = vec![T::zero(); n * n];
        let mut tmp = vec![T::zero(); n * n];
        congruence(n, &self.ls, &t, true, &mut tmp, &mut x);
        let tt = x.iter().fold(T::zero(), |a, &t| a + t * t);
        let mut v = vec![T::zero(); mk + 2 * tk];
        for e in 0..mk {
            v[e] = h[e] + oh[e];
        }
        a.iter_mut().zip(&oa).for_each(|(a, &d)| *a += d);
        c.iter_mut().zip(&oc).for_each(|(c, &d)| *c += d);
        svec(k, &a, &mut v[mk..mk + tk]);
        svec(k, &c, &mut v[mk + tk..]);
        (tt, v)
    }

    /// ⟨z, (∇²F)⁻¹z⟩ through S₀'s factor.
    #[cfg(test)]
    pub(crate) fn dual_form(&mut self, z: &[T]) -> Option<T> {
        let (t, v) = self.dual_parts(z);
        Some(t + self.schur_norm(v)?)
    }

    /// wᵀS₀⁻¹w = ‖L₀⁻¹w‖² by forward substitution (S₀'s factor built once
    /// per oracle).
    fn schur_norm(&mut self, w: Vec<T>) -> Option<T> {
        if self.s0l.is_none() {
            self.s0l = Some(self.schur_factor());
        }
        let l = self.s0l.as_ref().unwrap().as_ref()?;
        Some(cholesky_norm(w.len(), l, w))
    }

    /// Bounds on vᵀ S₀⁻¹ v in O(m³ + m²k + mk² + k²) work.
    /// Partition S₀ by the rectangular H and symmetric (A,C) coordinates.
    /// The curvature of G is PSD, so after eliminating its positive H block
    /// U=2 diag(ñ) ⊗ Ŵ_UU the remaining Hessian dominates the logdet
    /// Hessian D. Complete the square before dropping the curvature. Simply
    /// ignoring H or the off-diagonal blocks would give an unsafe dual test.
    fn schur_bounds(&mut self, v: &[T]) -> Option<Reduction<T>> {
        let mut chol = Vec::new();
        let (m, k) = (self.rows.m, self.rows.k());
        let (mk, tk) = (m * k, triangular_number(k));
        let mut reduced = v[mk..].to_vec();
        let mut upper = T::zero();
        if m > 0 {
            self.ensure_border();
            let mut l = self.border.wuu.clone();
            if !schur_cholesky(m, &mut l) {
                return None;
            }
            let mut h = vec![T::zero(); mk];
            let half: T = (0.5).as_T();
            for col in 0..k {
                let w = &mut h[col * m..(col + 1) * m];
                cholesky_solve(m, &l, &v[col * m..(col + 1) * m], w);
                let d = self.rows.nt[col];
                if !(d > T::zero()) {
                    return None;
                }
                w.scale(half / d);
            }
            chol = l;
            upper = T::dot_slices(&v[..mk], &h);
            if !(upper >= T::zero()) {
                return None;
            }
            // Only the (A, C) cross terms from H are needed here (`oh` is dead).
            // Since `h_l = 0.5 / nt_l * W_UU⁻¹ v_{H,l}` and `wb = W_UU B̂`,
            // `wbᵀ h_l = 0.5 / nt_l * B̂ᵀ v_{H,l}` directly without O(m²k) work.
            let two = T::one() + T::one();
            let mut v_scaled = vec![T::zero(); mk];
            for col in 0..k {
                let s = half / self.rows.nt[col];
                for p in 0..m {
                    v_scaled[p + col * m] = v[p + col * m] * s;
                }
            }
            let xw = mul((b'T', b'N'), (k, k, m), (&self.rows.bh, m), (&v_scaled, m));
            let x4 = mul((b'T', b'N'), (k, k, m), (&self.border.wuv, m), (&h, m));
            let mut a_sym = vec![T::zero(); k * k];
            let mut c_sym = vec![T::zero(); k * k];
            for j in 0..k {
                for i in 0..k {
                    let (ij, ji) = (i + j * k, j + i * k);
                    let va = self.rows.ct[ij] * xw[j + i * k]
                        + self.rows.ct[ji] * xw[i + j * k]
                        + two * self.rows.ea[ij] * x4[j + i * k];
                    let vc = self.rows.at[ij] * xw[j + i * k]
                        + self.rows.at[ji] * xw[i + j * k]
                        + two * self.rows.ec[ij] * x4[j + i * k];
                    a_sym[ij] = va;
                    c_sym[ij] = vc;
                }
            }
            symmetrize(k, &mut a_sym);
            symmetrize(k, &mut c_sym);
            let mut cross = vec![T::zero(); tk];
            for (row, part) in [&a_sym, &c_sym].into_iter().zip(reduced.chunks_mut(tk)) {
                svec(k, row, &mut cross);
                for (y, &x) in part.iter_mut().zip(&cross) {
                    *y -= x;
                }
            }
        }
        // Restrict the remaining solve to A = diag(a), C = Λ diag(a).
        // H = B̂ diag(a) makes the perspective affine along each column
        // ray. After eliminating H its curvature vanishes there, leaving
        // the logdet metric 2 ||a||². Restricting the variational maximum
        // of 2 vᵀx − xᵀ S₀ x therefore gives a lower bound.
        let half: T = (0.5).as_T();
        let anchor = upper;
        let mut lower = upper;
        for j in 0..k {
            let p = tri(j, j);
            let sum = self.vv.lam[j].mul_add(reduced[tk + p], reduced[p]);
            lower += (half * sum) * sum;
            for i in 0..=j {
                let p = tri(i, j);
                let (a, c) = (reduced[p], reduced[tk + p]);
                upper += a * a + (c * self.vv.lam[i]) * (c * self.vv.lam[j]);
            }
        }
        upper.is_finite().then_some(Reduction {
            lower,
            upper,
            anchor,
            rhs: reduced,
            chol,
        })
    }

    /// `ok(⟨z, (∇²F)⁻¹z⟩)` for a monotone `ok` (true below a limit): the
    /// T term alone can reject. Only test the projected norm for overlapping bounds.
    pub(crate) fn dual_ok(&mut self, z: &[T], ok: impl Fn(T) -> bool) -> bool {
        let (t, v) = self.dual_parts(z);
        if !ok(t) {
            return false;
        }
        let free = matrix_free::use_columns::<T>(self.rows.n, self.rows.m);
        if self.s0l.is_none() {
            if let Some(reduced) = self.schur_bounds(&v) {
                let guard: T = (8 * self.ny() + 16).as_T();
                let upper = (t + reduced.upper) * (T::one() + guard * T::epsilon());
                if upper.is_finite() && ok(upper) {
                    return true;
                }
                let lower = (t + reduced.lower) * (T::one() - guard * T::epsilon());
                if lower.is_finite() && lower <= upper && !ok(lower) {
                    return false;
                }
                if free {
                    return self.column_test(t, &reduced, ok).unwrap_or(false);
                }
            }
        }
        // A failed reduction must not trigger a dense allocation.
        !free && self.schur_norm(v).is_some_and(|q| ok(t + q))
    }
}

impl<T: FloatT> OreOracle<T> for Oracle<T> {
    fn ensure_second_order(&mut self) {
        self.ensure_k3();
    }
    fn hess_prod(&mut self, d: &[T], out: &mut [T]) {
        Oracle::hess_prod(self, d, out);
    }
    #[cfg(test)]
    fn gradient(&self, out: &mut [T]) {
        Oracle::gradient(self, out);
    }
}

#[derive(Clone)]
pub struct OpRelEntropyLimitConeData<T> {
    μ: T,
    s: Vec<T>,
    z: Vec<T>,
    /// Hs = N·D·Nᵀ (`OpRelEntropyLimitRows`): N's parts, P, Ŝ, L₀ (Cholesky of S₀), and lazy S₀⁻¹
    rows: OpRelEntropyLimitRows<T>,
    p: Vec<T>,
    sh: Vec<T>,
    s0l: SchurFactor<T>,
    /// Inverse triangular factor of Ŝ for the condensed Gram product.
    lzi: Vec<T>,
    lzi_cache: crate::algebra::ResidueCache,
    s0i: LazyInverse<T>,
    work: Vec<T>,
    /// The scaling's oracle at s (kernels built), for the corrector's ∇²F(s).
    at_s: Option<Oracle<T>>,
    /// Matrix-free column kernels shared with the condensed snapshot.
    kernels: Option<Arc<LimitKernels<T>>>,
    corrector: bool,
    kkt: Option<T>,
    certified: T,
}

#[derive(Clone)]
pub struct OpRelEntropyLimitCone<T> {
    pub n: usize,
    pub m: usize,
    data: Box<OpRelEntropyLimitConeData<T>>,
}

impl<T: FloatT> OpRelEntropyLimitCone<T> {
    pub fn new(n: usize, m: usize) -> Self {
        let d = Self::size(n, m);
        Self {
            n,
            m,
            data: Box::new(OpRelEntropyLimitConeData {
                μ: T::one(),
                s: vec![T::zero(); d],
                z: vec![T::zero(); d],
                rows: OpRelEntropyLimitRows::default(),
                p: Vec::new(),
                sh: Vec::new(),
                s0l: SchurFactor::default(),
                lzi: Vec::new(),
                lzi_cache: crate::algebra::ResidueCache::default(),
                s0i: LazyInverse::default(),
                work: vec![T::zero(); d],
                at_s: None,
                kernels: None,
                corrector: true,
                kkt: None,
                certified: T::zero(),
            }),
        }
    }

    /// t(n) + m(n − m) + 2t(n − m)
    pub(crate) fn size(n: usize, m: usize) -> usize {
        let k = n - m;
        triangular_number(n) + m * k + 2 * triangular_number(k)
    }

    /// The condensed block needs the scaling, not the higher derivatives
    /// kept by the current-point oracle for the corrector.
    pub(crate) fn copy_scaling_from(&mut self, other: &Self) {
        let (src, dst) = (&other.data, &mut self.data);
        dst.μ = src.μ;
        dst.rows.clone_from(&src.rows);
        dst.kernels.clone_from(&src.kernels);
        // Condensed snapshots (both factored and matrix-free eigen-space Gram)
        // need the inverse triangular factor of Ŝ.
        dst.lzi.resize(self.n * self.n, T::zero());
        let oracle = src.at_s.as_ref().expect("current limit-cone scaling");
        lower_inverse(self.n, &oracle.ls, &mut dst.lzi);
        dst.lzi_cache = crate::algebra::ResidueCache::default();
        if other.matrix_free() {
            return;
        }
        dst.p.clone_from(&src.p);
        dst.sh.clone_from(&src.sh);
        dst.s0l.clone_from(&src.s0l);
    }

    pub(crate) fn condensed_factors(&self) -> (&SchurFactor<T>, &[T], T) {
        (&self.data.s0l, &self.data.lzi, self.data.μ)
    }

    pub(crate) fn free_factors(&self) -> (&LimitKernels<T>, &[T], T) {
        (
            self.data.kernels.as_ref().expect("matrix-free scaling"),
            &self.data.lzi,
            self.data.μ,
        )
    }

    /// Estimate the centering parameter in the current local metric for
    /// factored ORL cones (exact analog of `OpRelEntropyCone::affine_estimate`).
    pub(super) fn affine_estimate(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        alpha: T,
    ) -> Option<T> {
        if !T::IS_MPFR {
            return None;
        }
        if self.matrix_free() {
            self.data.kernels.as_ref()?;
            let mut work = std::mem::take(&mut self.data.work);
            let res = ore_affine_estimate_free(
                self.data.μ,
                self.nu(),
                dz,
                ds,
                z,
                s,
                &mut work,
                settings.min_terminate_step_length,
                settings.linesearch_backtrack_step,
                alpha,
                |w, x| self.hess_mul(w, x),
            );
            self.data.work = work;
            return res;
        }
        if self.data.s0l.lower.is_empty() {
            return None;
        }
        let mut hz = std::mem::take(&mut self.data.work);
        let res = ore_affine_estimate(
            self.data.μ,
            self.nu(),
            dz,
            ds,
            z,
            s,
            &mut hz,
            settings.min_terminate_step_length,
            settings.linesearch_backtrack_step,
            alpha,
            |w, x| self.hs_prod(w, x),
        );
        self.data.work = hz;
        res
    }

    pub(crate) fn hs_inv_prod(&self, y: &mut [T], x: &[T]) {
        let data = &self.data;
        let y = &mut y[..Self::size(self.n, self.m)];
        y.copy_from_slice(&x[..y.len()]);
        data.rows.to_eigen(y);
        data.s0l.apply_scaling(self.n, &data.lzi, data.μ, y);
        data.rows.from_eigen(y);
    }

    fn combined_ds_shift_free(&mut self, shift: &mut [T], step_s: &[T], σμ: T) {
        let (n, m) = (self.n, self.m);
        self.hess_mul(shift, &self.data.s);
        let mu = self.data.μ;
        let c = σμ / mu;
        for ((o, &z), &s) in shift.iter_mut().zip(&self.data.z).zip(&self.data.s) {
            *o = z - c * *o - s;
        }
        if !self.data.corrector {
            return;
        }
        // Use the already-built `LimitKernels` on `s` to compute `‖Δs‖ₛ²`
        // (avoiding `at_s.ensure_k3()`), and evaluate `∇²f(s ± t Δs) w` via
        // 2-field parallel `LimitKernels` instead of 5-field `ensure_k3()` +
        // serial `schur_border`.
        let mut ha = vec![T::zero(); step_s.len()];
        self.hess_mul(&mut ha, step_s);
        let norm2 = ha.dot(step_s) / mu;
        if !(norm2 > T::zero()) || !norm2.is_finite() {
            return;
        }
        let eps = T::epsilon().sqrt().sqrt().min((0.1).as_T());
        let t = eps / norm2.sqrt();
        let w: Vec<T> = step_s
            .iter()
            .zip(&self.data.s)
            .map(|(&d, &s)| -mu * (d + s))
            .collect();
        let s_ref = &self.data.s;
        let eval_side = |sign: T| -> Option<Vec<T>> {
            let mut pt = vec![T::zero(); step_s.len()];
            pt.waxpby(T::one(), s_ref, sign * t, step_s);
            let mut o = Oracle::new(n, m, &pt)?;
            let lk = matrix_free::LimitKernels::new(&mut o);
            let mut v = w.clone();
            o.rows.to_eigen(&mut v);
            let mut h = vec![T::zero(); w.len()];
            lk.product(&o.rows, &v, &mut h, T::one());
            Some(h)
        };
        let paired = sdpx_arithmetic::inner_parallel::paired();
        let (hp, hm) = join_if(paired, || eval_side(T::one()), || eval_side(-T::one()));
        if let (Some(hp), Some(hm)) = (hp, hm) {
            let scale = (t + t).recip();
            let mut v = vec![T::zero(); w.len()];
            for ((out, &p), &m_val) in v.iter_mut().zip(&hp).zip(&hm) {
                *out = (p - m_val) * scale;
            }
            if v.iter().all(|x| x.is_finite()) {
                let σ = (σμ / mu).max(T::zero()).min(T::one());
                let half: T = (0.5).as_T();
                let weight = half * (T::one() - σ.cbrt());
                shift
                    .iter_mut()
                    .zip(&v)
                    .for_each(|(o, &vi)| *o -= weight * vi);
            }
        }
    }

    pub(crate) fn set_corrector(&mut self, on: bool) {
        self.data.corrector = on;
    }

    pub(crate) fn matrix_free(&self) -> bool {
        matrix_free::use_columns::<T>(self.n, self.m)
    }

    /// Apply μ ∇²f(s) in the original cone coordinates.
    pub(crate) fn hess_mul(&self, y: &mut [T], x: &[T]) {
        let mut v = x.to_vec();
        self.data.rows.to_eigen(&mut v);
        self.data
            .kernels
            .as_ref()
            .expect("matrix-free scaling")
            .product(&self.data.rows, &v, y, self.data.μ);
    }

    /// Consume one sparse Schur column in place.
    pub(crate) fn column_product(&self, x: &mut [T], y: &mut [T], nz: &[usize]) {
        let t_only = nz.last().is_none_or(|&r| r < triangular_number(self.n));
        self.data.rows.to_eigen_sparse(x, nz);
        self.data
            .kernels
            .as_ref()
            .expect("matrix-free scaling")
            .product_sparse(&self.data.rows, x, y, self.data.μ, t_only);
    }

    pub(crate) fn set_kkt(&mut self, fraction: Option<T>) {
        self.data.kkt = fraction;
    }

    pub(crate) fn kkt_step_fraction(&self) -> Option<T> {
        self.data.kkt
    }

    pub(crate) fn step_length_with_cap(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
        apply_kkt_fraction: bool,
    ) -> (T, T) {
        let (n, m) = (self.n, self.m);
        let k = n - m;
        let ny = m * k + k * (k + 1);
        let kkt = self.data.kkt;
        let αmax = if apply_kkt_fraction {
            kkt.map_or(αmax, |f| f * αmax)
        } else {
            αmax
        };
        let mut work = std::mem::take(&mut self.data.work);
        let mut cg = 0u32;
        let this = &*self;
        let res = ore_step_length(
            n,
            if self.matrix_free() {
                // Five border coefficients plus the ORE kernel, projections
                // and block-Jacobi work for each trial.
                (10 * k * k * k + 3 * n * n) * std::mem::size_of::<T>()
            } else {
                2 * ny * ny * std::mem::size_of::<T>()
            },
            kkt.is_some(),
            dz,
            ds,
            z,
            s,
            settings.linesearch_backtrack_step,
            settings.min_terminate_step_length,
            αmax,
            &mut work,
            &mut cg,
            &|w| Oracle::new(n, m, w),
            &|o, ws, wz, _| this.dual_ok(o, ws, wz),
        );
        self.data.work = work;
        if kkt.is_some() {
            self.data.certified = res.0;
        }
        res
    }

    /// The step of the last combined search's certified exact pair, cleared.
    pub(crate) fn take_certified(&mut self) -> T {
        std::mem::replace(&mut self.data.certified, T::zero())
    }

    /// Whether the pair at step `α` is certified (`r < 1`).
    pub(crate) fn certifies(&self, dz: &[T], ds: &[T], z: &[T], s: &[T], α: T) -> bool {
        ore_certifies(
            dz,
            ds,
            z,
            s,
            α,
            |p| Oracle::new(self.n, self.m, p),
            |o, p, q| self.dual_ok(o, p, q),
        )
    }

    fn nu(&self) -> T {
        (3 * self.n - 2 * self.m).as_T()
    }

    #[cfg(test)]
    fn third_order(&self, h: &[T]) -> Option<Vec<T>> {
        let (n, m) = (self.n, self.m);
        ore_third_order(&self.data.s, h, |w| Oracle::new(n, m, w))
    }

    #[cfg(test)]
    fn third_mixed(&self, a: &[T], b: &[T]) -> Option<Vec<T>> {
        let (n, m) = (self.n, self.m);
        let pts = ore_mixed_points(&self.data.s, None, a, false, &|w| Oracle::new(n, m, w))?;
        ore_third_mixed_at(pts, b, false)
    }

    /// y = Hs x = N·D·Nᵀx.
    pub(in crate::solver) fn hs_prod(&self, y: &mut [T], x: &[T]) {
        struct LimitHsScratch<T> {
            oh: Vec<T>,
            oa: Vec<T>,
            oc: Vec<T>,
            v: Vec<T>,
            u: Vec<T>,
            tmp: Vec<T>,
            b: Vec<T>,
            uh: Vec<T>,
            d: Vec<T>,
        }
        impl<T> Default for LimitHsScratch<T> {
            fn default() -> Self {
                Self {
                    oh: Vec::new(),
                    oa: Vec::new(),
                    oc: Vec::new(),
                    v: Vec::new(),
                    u: Vec::new(),
                    tmp: Vec::new(),
                    b: Vec::new(),
                    uh: Vec::new(),
                    d: Vec::new(),
                }
            }
        }
        let data = &self.data;
        let rows = &data.rows;
        let (n, m, k) = (self.n, self.m, self.n - self.m);
        let (mk, tk, kk, nn) = (m * k, triangular_number(k), k * k, n * n);
        let ny = mk + 2 * tk;
        let (mut t, mut h, mut a, mut c) = rows.split(x);
        rows.map(&data.p, true, (&mut t, &mut h, &mut a, &mut c));
        crate::algebra::scratch::with_scratch(|sc: &mut LimitHsScratch<T>| {
            sc.oh.resize(mk, T::zero());
            sc.oh[..mk].fill(T::zero());
            sc.oa.resize(kk, T::zero());
            sc.oa[..kk].fill(T::zero());
            sc.oc.resize(kk, T::zero());
            sc.oc[..kk].fill(T::zero());
            rows.dg_adj(&t, &mut sc.oh[..mk], &mut sc.oa[..kk], &mut sc.oc[..kk]);
            sc.v.resize(ny, T::zero());
            for e in 0..mk {
                sc.v[e] = h[e] + sc.oh[e];
            }
            a.iter_mut().zip(&sc.oa[..kk]).for_each(|(a, &d)| *a += d);
            c.iter_mut().zip(&sc.oc[..kk]).for_each(|(c, &d)| *c += d);
            svec(k, &a, &mut sc.v[mk..mk + tk]);
            svec(k, &c, &mut sc.v[mk + tk..ny]);
            let inv = data.μ.recip();
            sc.u.resize(ny, T::zero());
            cholesky_solve(ny, &data.s0l.lower, &sc.v[..ny], &mut sc.u[..ny]);
            sc.u[..ny].iter_mut().for_each(|u| *u *= inv);
            sc.tmp.resize(nn, T::zero());
            sc.b.resize(nn, T::zero());
            congruence(n, &data.sh, &t, false, &mut sc.tmp[..nn], &mut sc.b[..nn]);
            sc.b[..nn].iter_mut().for_each(|b| *b *= inv);
            sc.uh.resize(mk, T::zero());
            sc.uh[..mk].copy_from_slice(&sc.u[..mk]);
            smat(k, &sc.u[mk..mk + tk], &mut a);
            smat(k, &sc.u[mk + tk..ny], &mut c);
            sc.d.resize(nn, T::zero());
            sc.d[..nn].fill(T::zero());
            rows.dg(&sc.uh[..mk], &a, &c, &mut sc.d[..nn]);
            sc.b[..nn]
                .iter_mut()
                .zip(&sc.d[..nn])
                .for_each(|(b, &d)| *b += d);
            rows.map(
                &data.p,
                false,
                (&mut sc.b[..nn], &mut sc.uh, &mut a, &mut c),
            );
            rows.join((&sc.b[..nn], &sc.uh[..mk], &a, &c), y);
        });
    }

    pub(crate) fn rows(&self) -> &OpRelEntropyLimitRows<T> {
        &self.data.rows
    }

    pub(crate) fn lzi_cache(&self) -> crate::algebra::ResidueCache {
        self.data.lzi_cache.clone()
    }

    /// z passes the Dikin test at the primal point of `oracle`:
    /// (ν−1)⟨z, ∇²F(s)⁻¹z⟩ < ⟨s, z⟩² certifies z ∈ int K*.
    fn dual_ok(&self, oracle: &mut Oracle<T>, s: &[T], z: &[T]) -> bool {
        let sz = s.dot(z);
        if !(sz > T::zero()) || !z.iter().all(|v| v.is_finite()) {
            return false;
        }
        let nu1 = self.nu() - T::one();
        oracle.dual_ok(z, |q| nu1 * q < sz * sz)
    }

    /// Certify strict primal (`s ∈ int K`) and dual (`z ∈ int K*`) cone
    /// membership for checkpoint restoration.
    pub(crate) fn verify_primal_dual_interior(&mut self, s: &[T], z: &[T], μ: T) -> bool {
        if !self.update_scaling(s, z, μ) {
            return false;
        }
        let Some(mut oracle) = self.data.at_s.take() else {
            return false;
        };
        let ok = self.dual_ok(&mut oracle, s, z);
        self.data.at_s = Some(oracle);
        ok
    }
}

impl<T> Cone<T> for OpRelEntropyLimitCone<T>
where
    T: FloatT,
{
    fn degree(&self) -> usize {
        3 * self.n - 2 * self.m
    }

    fn numel(&self) -> usize {
        Self::size(self.n, self.m)
    }

    fn is_symmetric(&self) -> bool {
        false
    }

    fn is_sparse_expandable(&self) -> bool {
        false
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        // one scalar for the whole cone: (T', B, A, C) ↦ c(T', B, A, C) keeps K
        δ.copy_from(e).recip().scale(e.mean());
        true
    }

    fn margins(&mut self, _z: &mut [T], _pd: PrimalOrDualCone) -> (T, T) {
        // nonsymmetric problems always use unit_initialization
        unreachable!();
    }

    fn scaled_unit_shift(&self, _z: &mut [T], _α: T, _pd: PrimalOrDualCone) {
        unreachable!();
    }

    fn unit_initialization(&self, z: &mut [T], s: &mut [T]) {
        // (I_m ⊕ tI_k, 0, xI_k, yI_k) with the ORE's central (t, x, y)
        let (n, m, k) = (self.n, self.m, self.n - self.m);
        let (tn, mk, tk) = (triangular_number(n), m * k, triangular_number(k));
        let [t, x, y] = central_point::<T>();
        s.set(T::zero());
        for i in 0..n {
            s[tri(i, i)] = if i < m { T::one() } else { t };
        }
        for i in 0..k {
            s[tn + mk + tri(i, i)] = x;
            s[tn + mk + tk + tri(i, i)] = y;
        }
        z.copy_from(s);
    }

    fn set_identity_scaling(&mut self) {
        unreachable!();
    }

    fn update_scaling(&mut self, s: &[T], z: &[T], μ: T) -> bool {
        // As for the ORE cone: the previous factor, inverse, and oracle are dead here.
        self.data.s0l = SchurFactor::default();
        self.data.s0i = LazyInverse::default();
        self.data.at_s = None;
        self.data.kernels = None;
        let Some(mut oracle) = Oracle::new(self.n, self.m, s) else {
            return false;
        };
        let s0l = if self.matrix_free() {
            self.data.kernels = Some(Arc::new(LimitKernels::new(&mut oracle)));
            Vec::new()
        } else {
            let Some(s0l) = oracle.schur_factor() else {
                return false;
            };
            s0l
        };
        let data = &mut self.data;
        data.rows.clone_from(&oracle.rows);
        data.rows.q_cache = crate::algebra::ResidueCache::default();
        data.p.clone_from(&oracle.p);
        data.sh.clone_from(&oracle.sh);
        data.lzi_cache = crate::algebra::ResidueCache::default();
        data.at_s = Some(oracle);
        data.s0l.lower = s0l.into();
        data.μ = μ;
        data.s.copy_from(s);
        data.z.copy_from(z);
        true
    }

    fn Hs_is_diagonal(&self) -> bool {
        false
    }

    fn get_Hs(&self, Hsblock: &mut [T]) {
        let ny = self.numel() - triangular_number(self.n);
        let s0i = self.data.s0i.0.get_or_init(|| {
            let timer = crate::receipt::start();
            let inv = spd_inverse(ny, self.data.s0l.lower.to_vec()).unwrap_or_default();
            crate::receipt::finish("ore.schur_inverse", timer);
            inv
        });
        pack_ore_hs(self.n, ny, self.data.μ.recip(), &self.data.sh, s0i, Hsblock);
    }

    fn mul_Hs(&mut self, y: &mut [T], x: &[T], _work: &mut [T]) {
        self.hs_prod(y, x);
    }

    fn affine_ds(&self, ds: &mut [T], s: &[T]) {
        ds.copy_from(s);
    }

    fn combined_ds_shift(&mut self, shift: &mut [T], step_z: &mut [T], step_s: &mut [T], σμ: T) {
        if self.matrix_free() {
            return self.combined_ds_shift_free(shift, step_s, σμ);
        }
        let (n, m) = (self.n, self.m);
        let mut hz = std::mem::take(&mut self.data.work);
        let mut at_s = self.data.at_s.take();
        let this = &*self;
        ore_combined_shift_dispatch(
            this.data.corrector,
            shift,
            step_z,
            step_s,
            σμ,
            this.data.μ,
            &this.data.s,
            &this.data.z,
            &mut hz,
            at_s.as_mut(),
            &|y, x| this.hs_prod(y, x),
            &|w| Oracle::new(n, m, w),
        );
        self.data.work = hz;
        self.data.at_s = at_s;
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
        self.step_length_with_cap(dz, ds, z, s, settings, αmax, true)
    }
}

#[cfg(test)]
#[path = "tests/oprelentrlimitcone.rs"]
mod tests;
