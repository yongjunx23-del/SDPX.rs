#![allow(dead_code)]
//! Pure-Rust 3D Ising (Lambda=11, Kos-Poland-Simmons-Duffin 1406.4858)
//! Sigma-Navigator with exact in-memory `approx-objective` gradients and
//! in-memory `DefaultSolver::warm_start_from` (centered mid-solve snapshots)
//! vs. matched Cold-Start A/B benchmarking.

use num_traits::{FromPrimitive, One, ToPrimitive, Zero};
use rayon::prelude::*;
use sdpx_arithmetic::{Bits512, Scalar};
use sdpx_pmp::{PolynomialMatrix, PolynomialMatrixProgram, Prefactor};
use sdpx_solver::solver::sampled::{read_sdpb_sampled, SampledJsonProblem};
use sdpx_solver::solver::{DefaultSettings, DefaultSolver, IPSolver, SolverStatus};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

type T = Bits512;

#[derive(Clone, Copy)]
struct NavConfig {
    lambda: usize,
    k_max: usize,
    l_max: usize,
    m_max: usize,
    n_max: usize,
    n_odd: usize,
    n_even: usize,
    n_comp: usize,
}

impl NavConfig {
    fn from_lambda(lambda: usize) -> Self {
        let (k_max, l_max, m_max, n_max) = match lambda {
            11 => (14, 12, 2, 4),
            19 => (20, 24, 1, 9),
            27 => (26, 30, 1, 13),
            _ => panic!("Unsupported --lambda {lambda}; supported: 11, 19, 27"),
        };
        let mut n_odd = 0usize;
        let mut n_even = 0usize;
        for n in 0..=n_max {
            for m in 0..=(2 * (n_max - n) + m_max) {
                if m % 2 == 1 {
                    n_odd += 1;
                } else {
                    n_even += 1;
                }
            }
        }
        let n_comp = 4 * n_odd + n_even;
        Self {
            lambda,
            k_max,
            l_max,
            m_max,
            n_max,
            n_odd,
            n_even,
            n_comp,
        }
    }
}

fn from_f(x: f64) -> T {
    T::from_f64(x).unwrap()
}
fn from_i(x: i64) -> T {
    T::from_i64(x).unwrap()
}
fn from_u(x: usize) -> T {
    T::from_usize(x).unwrap()
}
fn to_f(x: T) -> f64 {
    x.to_f64().unwrap()
}

fn r_cross() -> T {
    from_i(3) - from_i(2) * from_i(2).sqrt()
}

fn factorial(n: usize) -> T {
    let mut r = T::one();
    for k in 2..=n {
        r *= from_u(k);
    }
    r
}

fn rising_factorial(x: T, n: usize) -> T {
    let mut r = T::one();
    for k in 0..n {
        r *= x + from_u(k);
    }
    r
}

// ============================================================================
// Exact polynomial arithmetic in Delta over T = Bits256
// ============================================================================
#[derive(Clone, Debug)]
struct Poly(Vec<T>);

impl Poly {
    fn zero() -> Self {
        Self(vec![])
    }
    fn constant(c: T) -> Self {
        if c == T::zero() {
            Self(vec![])
        } else {
            Self(vec![c])
        }
    }
    fn trim(&mut self) {
        while self.0.last().is_some_and(|c| *c == T::zero()) {
            self.0.pop();
        }
    }
    fn deg(&self) -> usize {
        self.0.len().saturating_sub(1)
    }
    fn eval(&self, x: T) -> T {
        let mut acc = T::zero();
        for &c in self.0.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }
    fn scale(&self, s: T) -> Self {
        if s == T::zero() || self.0.is_empty() {
            return Self::zero();
        }
        Self(self.0.iter().map(|&c| c * s).collect())
    }
    fn add_assign(&mut self, other: &Self) {
        if other.0.len() > self.0.len() {
            self.0.resize(other.0.len(), T::zero());
        }
        for (a, &b) in self.0.iter_mut().zip(other.0.iter()) {
            *a += b;
        }
        self.trim();
    }
    fn add_scaled(&mut self, other: &Self, s: T) {
        if s == T::zero() || other.0.is_empty() {
            return;
        }
        if other.0.len() > self.0.len() {
            self.0.resize(other.0.len(), T::zero());
        }
        for (a, &b) in self.0.iter_mut().zip(other.0.iter()) {
            *a += b * s;
        }
        self.trim();
    }
    fn mul(&self, other: &Self) -> Self {
        if self.0.is_empty() || other.0.is_empty() {
            return Self::zero();
        }
        let mut out = vec![T::zero(); self.0.len() + other.0.len() - 1];
        for (i, &a) in self.0.iter().enumerate() {
            if a == T::zero() {
                continue;
            }
            for (j, &b) in other.0.iter().enumerate() {
                out[i + j] += a * b;
            }
        }
        let mut p = Self(out);
        p.trim();
        p
    }
    /// Multiply by (delta - r).
    fn mul_linear(&self, r: T) -> Self {
        if self.0.is_empty() {
            return Self::zero();
        }
        let mut out = vec![T::zero(); self.0.len() + 1];
        for (i, &a) in self.0.iter().enumerate() {
            out[i] -= a * r;
            out[i + 1] += a;
        }
        let mut p = Self(out);
        p.trim();
        p
    }
    /// Return P(x + shift) as a polynomial in x via synthetic Horner shift.
    fn shift(&self, shift: T) -> Self {
        if self.0.is_empty() || shift == T::zero() {
            return self.clone();
        }
        let n = self.0.len();
        let mut c = self.0.clone();
        for i in 0..n {
            for j in (i..n - 1).rev() {
                let next = c[j + 1];
                c[j] += next * shift;
            }
        }
        let mut p = Self(c);
        p.trim();
        p
    }
}

// ============================================================================
// 3D Scalar Conformal Block Recursion (PyCFTBoot exact match: blocks1.py + bootstrap.py)
// ============================================================================
fn delta_pole(nu: T, k: usize, l: usize, series: u8) -> T {
    match series {
        1 => from_i(1) - from_u(l) - from_u(k),
        2 => from_i(1) + nu - from_u(k),
        3 => from_i(1) + from_u(l) + from_i(2) * nu - from_u(k),
        _ => unreachable!(),
    }
}

fn delta_residue(nu: T, k: usize, l: usize, d12: T, d34: T, series: u8) -> T {
    if series != 2 && k % 2 == 1 && d12 == T::zero() && d34 == T::zero() {
        return T::zero();
    }
    let two = from_i(2);
    let fk = factorial(k);
    let fk2 = fk * fk;
    match series {
        1 => {
            let neg4k = from_i(-4).powf(from_u(k));
            let mut ret = -(from_u(k) * neg4k / fk2)
                * rising_factorial((from_i(1) - from_u(k) + d12) / two, k)
                * rising_factorial((from_i(1) - from_u(k) + d34) / two, k);
            if ret == T::zero() {
                return T::zero();
            }
            if l == 0 && nu == T::zero() {
                ret *= two;
            } else {
                ret *= rising_factorial(from_u(l) + two * nu, k)
                    / rising_factorial(from_u(l) + nu, k);
            }
            ret
        }
        2 => {
            let lnu = from_u(l) + nu;
            let mut ret = (from_u(k) * rising_factorial(nu + T::one(), k - 1) / fk2)
                * ((lnu - from_u(k)) / (lnu + from_u(k)));
            let denom = rising_factorial((lnu - from_u(k) + T::one()) / two, k)
                * rising_factorial((lnu - from_u(k)) / two, k);
            ret *= rising_factorial(-nu, k + 1) / (denom * denom);
            for f in [
                lnu + T::one() - d12,
                lnu + T::one() + d12,
                lnu + T::one() - d34,
                lnu + T::one() + d34,
            ] {
                ret *= rising_factorial((f - from_u(k)) / two, k);
            }
            ret
        }
        3 => {
            let neg4k = from_i(-4).powf(from_u(k));
            -(from_u(k) * neg4k / fk2)
                * (rising_factorial(from_i(1) + from_u(l) - from_u(k), k)
                    * rising_factorial((from_i(1) - from_u(k) + d12) / two, k)
                    * rising_factorial((from_i(1) - from_u(k) + d34) / two, k)
                    / rising_factorial(from_i(1) + nu + from_u(l) - from_u(k), k))
        }
        _ => unreachable!(),
    }
}

/// 4-term Taylor series [c0, c1, c2, c3] for (1 + s * (r + eps))^alpha at eps=0,
/// where s in {+1, -1}. Returns [f, f', f'', f'''] at r = rc.
fn leading_r_derivs_3d(l: usize, d12: T, d34: T) -> [T; 4] {
    let rc = r_cross();
    let half = from_f(0.5);
    let alpha = -from_f(1.5) - d12 + d34; // exponent of (1 + r)
    let beta = -from_f(1.5) + d12 - d34; // exponent of (1 - r)
    let one_p = T::one() + rc;
    let one_m = T::one() - rc;

    // Derivatives of (1 + r)^alpha and (1 - r)^beta at r = rc
    let mut a_d = [T::zero(); 4];
    let mut b_d = [T::zero(); 4];
    let mut pa = one_p.powf(alpha);
    let mut pb = one_m.powf(beta);
    for k in 0..4 {
        a_d[k] = pa;
        b_d[k] = pb;
        pa *= (alpha - from_u(k)) / one_p;
        pb *= -(beta - from_u(k)) / one_m;
    }
    let _ = half;
    let sign = if l % 2 == 1 { -T::one() } else { T::one() };
    let mut out = [T::zero(); 4];
    let binom = [[1, 0, 0, 0], [1, 1, 0, 0], [1, 2, 1, 0], [1, 3, 3, 1]];
    for m in 0..4 {
        let mut s = T::zero();
        for j in 0..=m {
            s += from_u(binom[m][j]) * a_d[j] * b_d[m - j];
        }
        out[m] = sign * s;
    }
    out
}

/// Exact derivatives [r'(1), r''(1), r'''(1)] of r(a) = 2*sqrt(2)/(sqrt(2) + sqrt(2-a)) - 1 at a = 1.
fn r_of_a_derivs() -> [T; 4] {
    let s2 = from_i(2).sqrt();
    // u(eps) = sqrt(1 - eps) = 1 - 1/2 eps - 1/8 eps^2 - 1/16 eps^3
    let u = [
        T::one(),
        -from_f(0.5),
        -from_f(0.125),
        -from_f(0.0625),
    ];
    // denom(eps) = (s2 + 1) + u[1] eps + u[2] eps^2 + u[3] eps^3
    let d0 = s2 + T::one();
    let d = [d0, u[1], u[2], u[3]];
    // q(eps) = 2*s2 / denom(eps)
    let mut q = [T::zero(); 4];
    q[0] = from_i(2) * s2 / d[0];
    for k in 1..4 {
        let mut s = T::zero();
        for j in 1..=k {
            s += d[j] * q[k - j];
        }
        q[k] = -s / d[0];
    }
    [
        q[0] - T::one(),
        q[1],
        from_i(2) * q[2],
        from_i(6) * q[3],
    ]
}

#[derive(Clone)]
struct BlockEntry {
    spin: usize,
    poles: Vec<T>,
    derivs: Vec<Poly>, // indexed by (m_order, n_order)
}

#[derive(Clone)]
struct ConformalBlockTable {
    d12: T,
    d34: T,
    odd_spins: bool,
    m_order: Vec<usize>,
    n_order: Vec<usize>,
    table: Vec<BlockEntry>,
}

fn build_conformal_block_table_3d(
    k_max: usize,
    l_max: usize,
    m_max: usize,
    n_max: usize,
    d12: T,
    d34: T,
    odd_spins: bool,
) -> ConformalBlockTable {
    let nu = from_f(0.5); // (3 - 2) / 2
    let rc = r_cross();
    let d_seed = 3usize; // m_max=3, n_max=0 seed => 4 r-derivatives (0..=3)
    let l_tot = l_max + k_max + 1;

    // 4x4 matrix R^k for multiplying r^k into [h, h', h'', h''']
    let mut r_mat = [[T::zero(); 4]; 4];
    for i in 0..4 {
        r_mat[i][i] = rc;
        if i > 0 {
            r_mat[i][i - 1] = from_u(i);
        }
    }
    let mat_mul4 = |a: &[[T; 4]; 4], b: &[[T; 4]; 4]| -> [[T; 4]; 4] {
        let mut c = [[T::zero(); 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = T::zero();
                for k in 0..4 {
                    s += a[i][k] * b[k][j];
                }
                c[i][j] = s;
            }
        }
        c
    };
    let mat_vec4 = |a: &[[T; 4]; 4], v: &[T; 4]| -> [T; 4] {
        let mut c = [T::zero(); 4];
        for i in 0..4 {
            let mut s = T::zero();
            for j in 0..4 {
                s += a[i][j] * v[j];
            }
            c[i] = s;
        }
        c
    };
    let mut r_powers = Vec::with_capacity(k_max + 1);
    let mut eye4 = [[T::zero(); 4]; 4];
    for i in 0..4 {
        eye4[i][i] = T::one();
    }
    r_powers.push(eye4);
    r_powers.push(r_mat);
    for k in 1..k_max {
        let nxt = mat_mul4(&r_powers[k], &r_powers[1]);
        r_powers.push(nxt);
    }

    // Leading blocks for l = 0..l_tot
    let leading: Vec<[T; 4]> = (0..l_tot).map(|l| leading_r_derivs_3d(l, d12, d34)).collect();

    // Pole lists: (n_shift, k, l_new, series, residue, pole_val)
    #[derive(Clone, Copy)]
    struct PoleInfo {
        n_shift: usize,
        l_new: usize,
        residue: T,
        pole_val: T,
    }
    let mut pol_list: Vec<Vec<PoleInfo>> = Vec::with_capacity(l_tot);
    for l in 0..l_tot {
        let mut cur = Vec::new();
        for k in 1..=k_max {
            if l + k <= l_max + k_max {
                let r1 = delta_residue(nu, k, l, d12, d34, 1);
                if r1 != T::zero() {
                    cur.push(PoleInfo {
                        n_shift: k,
                        l_new: l + k,
                        residue: r1,
                        pole_val: delta_pole(nu, k, l, 1),
                    });
                }
            }
            if k % 2 == 0 {
                let r2 = delta_residue(nu, k / 2, l, d12, d34, 2);
                if r2 != T::zero() {
                    cur.push(PoleInfo {
                        n_shift: k,
                        l_new: l,
                        residue: r2,
                        pole_val: delta_pole(nu, k / 2, l, 2),
                    });
                }
            }
            if k <= l {
                let r3 = delta_residue(nu, k, l, d12, d34, 3);
                if r3 != T::zero() {
                    cur.push(PoleInfo {
                        n_shift: k,
                        l_new: l - k,
                        residue: r3,
                        pole_val: delta_pole(nu, k, l, 3),
                    });
                }
            }
        }
        pol_list.push(cur);
    }

    // Initialize recursion buffers
    let mut res_list: Vec<Vec<[T; 4]>> = (0..l_tot)
        .map(|l| pol_list[l].iter().map(|p| leading[p.l_new]).collect())
        .collect();
    let mut pow_list: Vec<Vec<usize>> = (0..l_tot).map(|l| vec![0; pol_list[l].len()]).collect();
    let mut new_pow_list: Vec<Vec<usize>> = (0..l_tot)
        .map(|l| pol_list[l].iter().map(|p| p.n_shift).collect())
        .collect();

    // Zamolodchikov recursion k = 1..=k_max
    for _step in 1..=k_max {
        for l in 0..l_tot {
            for i in 0..res_list[l].len() {
                if pow_list[l][i] >= k_max {
                    continue;
                }
                let pi = pol_list[l][i];
                pow_list[l][i] = new_pow_list[l][i];
                let mv = mat_vec4(&r_powers[pi.n_shift], &res_list[l][i]);
                for m in 0..4 {
                    res_list[l][i][m] = mv[m] * pi.residue;
                }
            }
        }
        let mut next_res: Vec<Vec<[T; 4]>> = res_list.clone();
        for l in 0..l_tot {
            for i in 0..res_list[l].len() {
                if pow_list[l][i] >= k_max {
                    continue;
                }
                let pi = pol_list[l][i];
                let l_new = pi.l_new;
                let mut acc = leading[l_new];
                let pole1 = pi.pole_val + from_u(pi.n_shift);
                let mut min_n = k_max;
                for (i_new, p2) in pol_list[l_new].iter().enumerate() {
                    if p2.n_shift < min_n {
                        min_n = p2.n_shift;
                    }
                    let inv_dp = T::one() / (pole1 - p2.pole_val);
                    let rv = &res_list[l_new][i_new];
                    for m in 0..4 {
                        acc[m] += rv[m] * inv_dp;
                    }
                }
                next_res[l][i] = acc;
                new_pow_list[l][i] = pow_list[l][i] + min_n;
            }
        }
        res_list = next_res;
    }

    // s_matrix[i][j] (4x4 polynomials in delta)
    let mut s_mat: Vec<Vec<Poly>> = vec![vec![Poly::zero(); d_seed + 1]; d_seed + 1];
    for i in 0..=d_seed {
        let mut elem = Poly::constant(T::one());
        for j in (0..=i).rev() {
            s_mat[i][j] = elem.clone();
            if j > 0 {
                let factor = from_u(j) / (from_u(i - j + 1) * rc);
                elem = elem.mul_linear(from_u(i - j)).scale(factor);
            }
        }
    }

    let r_d = r_of_a_derivs();
    let r1 = r_d[1];
    let r2 = r_d[2];
    let r3 = r_d[3];

    let step_l = if odd_spins { 1 } else { 2 };
    let spins: Vec<usize> = (0..=l_max).step_by(step_l).collect();

    // Precompute derivative polynomials for diagonal a-recursion (bootstrap.py lines 169-231)
    let two = from_i(2);
    let delta_prod = -d12 * d34 / two;
    let delta_sum = -(d12 - d34) / two;
    let total_m = m_max + 2 * n_max;

    // Build each spin block in parallel!
    let table: Vec<BlockEntry> = spins
        .par_iter()
        .map(|&l| {
            // 1. Assemble seed r-derivative polynomials (0..=3)
            let mut h_r: [Poly; 4] = [
                Poly::constant(leading[l][0]),
                Poly::constant(leading[l][1]),
                Poly::constant(leading[l][2]),
                Poly::constant(leading[l][3]),
            ];
            let mut prod = Poly::constant(T::one());
            let mut poles = Vec::with_capacity(pol_list[l].len());
            for (k, pi) in pol_list[l].iter().enumerate() {
                poles.push(pi.pole_val);
                for m in 0..4 {
                    let mut p = h_r[m].mul_linear(pi.pole_val);
                    p.add_scaled(&prod, res_list[l][k][m]);
                    h_r[m] = p;
                }
                prod = prod.mul_linear(pi.pole_val);
            }
            // Multiply by s_mat
            let mut g_r: [Poly; 4] = [Poly::zero(), Poly::zero(), Poly::zero(), Poly::zero()];
            for i in 0..4 {
                let mut acc = Poly::zero();
                for j in 0..=i {
                    acc.add_assign(&s_mat[i][j].mul(&h_r[j]));
                }
                g_r[i] = acc;
            }
            // Chain rule r -> a for m = 0..=3
            let mut derivs: Vec<Poly> = Vec::with_capacity((total_m + 1) * (n_max + 1));
            derivs.push(g_r[0].clone()); // m=0
            derivs.push(g_r[1].scale(r1)); // m=1
            let mut d2 = g_r[1].scale(r2);
            d2.add_scaled(&g_r[2], r1 * r1);
            derivs.push(d2); // m=2
            let mut d3 = g_r[1].scale(r3);
            d3.add_scaled(&g_r[2], from_i(3) * r1 * r2);
            d3.add_scaled(&g_r[3], r1 * r1 * r1);
            derivs.push(d3); // m=3

            // 2. Diagonal a-derivative recursion m = 4..=total_m
            // c_2(delta) = (l*(l+2*nu) + delta*(delta - 2*nu - 2)) / 2
            // c_4(delta) = l*(l+2*nu) * (delta - 1) * (delta - 2*nu - 1)
            let ll = from_u(l) * (from_u(l) + two * nu);
            let c2 = Poly(vec![
                ll / two,
                -(two * nu + two) / two,
                T::one() / two,
            ]);
            let c4 = Poly(vec![
                ll * (two * nu + T::one()),
                -ll * (two * nu + two),
                ll,
            ]);

            // Build polynomials in a (degree <= 7), where each coeff of a^p is a Poly in delta!
            let p_const = |v: T| Poly::constant(v);
            let mut a_polys: [Vec<Poly>; 5] = [
                vec![Poly::zero(); 8],
                vec![Poly::zero(); 8],
                vec![Poly::zero(); 8],
                vec![Poly::zero(); 8],
                vec![Poly::zero(); 8],
            ];
            let twonu_p1 = two * nu + T::one();
            let twonu_m1 = two * nu - T::one();
            let ds_m_nu = delta_sum - nu;

            // polys[0]
            {
                let mut t0 = c2.scale(from_i(16) * twonu_p1);
                t0.add_scaled(&c4, from_i(-8));
                a_polys[0][0] = t0;

                let mut t1 = c4.scale(from_i(4));
                t1.add_scaled(&c2, from_i(8) * twonu_p1 * (delta_sum - T::one()));
                t1.add_assign(&p_const(from_i(8) * twonu_p1 * nu * delta_prod));
                a_polys[0][1] = t1;

                let mut t2 = c2.scale(two * ds_m_nu * (two * delta_sum - T::one()));
                t2.add_assign(&p_const(
                    two * ds_m_nu * delta_prod * (from_i(6) * nu - T::one()),
                ));
                a_polys[0][2] = t2;

                a_polys[0][3] = p_const(two * delta_prod * ds_m_nu * (ds_m_nu + T::one()));
            }
            // polys[1]
            {
                a_polys[1][1] = c2.scale(from_i(-16) * twonu_p1);

                let mut t2 = c2.scale(from_i(4) * (T::one() - from_i(4) * delta_sum + from_i(6) * nu));
                t2.add_assign(&p_const(
                    from_i(4) * delta_prod - from_i(24) * nu * delta_prod
                        + from_i(8) * nu * twonu_m1 * (two * delta_sum + T::one()),
                ));
                a_polys[1][2] = t2;

                let mut t3 = c2.scale(two * (from_i(4) * delta_sum - two * nu + T::one()));
                t3.add_assign(&p_const(
                    from_i(4) * twonu_m1 * (two * delta_sum + T::one()) * (ds_m_nu + T::one())
                        + two * delta_prod * (from_i(10) * nu - from_i(5) - from_i(4) * delta_sum),
                ));
                a_polys[1][3] = t3;

                a_polys[1][4] = p_const(
                    (ds_m_nu + T::one())
                        * (from_i(4) * delta_prod + (two * delta_sum + T::one()) * (ds_m_nu + two)),
                );
            }
            // polys[2]
            {
                let mut t2 = c2.scale(from_i(16));
                t2.add_assign(&p_const(from_i(16) * nu - from_i(32) * nu * nu));
                a_polys[2][2] = t2;

                let mut t3 = c2.scale(from_i(-16));
                t3.add_assign(&p_const(
                    from_i(8) * delta_prod
                        - from_i(8) * (from_i(3) * delta_sum - nu + from_i(3)) * twonu_m1
                        - from_i(8) * nu
                        + from_i(16) * nu * nu,
                ));
                a_polys[2][3] = t3;

                let mut t4 = c2.scale(from_i(4));
                t4.add_assign(&p_const(
                    from_i(4) * (-delta_prod + (from_i(3) * delta_sum - nu + from_i(3)) * twonu_m1)
                        - from_i(4) * delta_prod
                        - two * (ds_m_nu + two) * (from_i(5) * delta_sum - nu + from_i(5)),
                ));
                a_polys[2][4] = t4;

                a_polys[2][5] = p_const(
                    two * delta_prod + (ds_m_nu + two) * (from_i(5) * delta_sum - nu + from_i(5)),
                );
            }
            // polys[3]
            {
                let c_4ds = from_i(4) * delta_sum - two * nu + from_i(7);
                a_polys[3][3] = p_const(from_i(32) * nu - from_i(16));
                a_polys[3][4] = p_const(from_i(16) - from_i(32) * nu + from_i(4) * c_4ds);
                a_polys[3][5] = p_const(from_i(4) * twonu_m1 - from_i(4) * c_4ds);
                a_polys[3][6] = p_const(c_4ds);
            }
            // polys[4] = a^7 - 6 a^6 + 12 a^5 - 8 a^4
            {
                a_polys[4][4] = p_const(from_i(-8));
                a_polys[4][5] = p_const(from_i(12));
                a_polys[4][6] = p_const(from_i(-6));
                a_polys[4][7] = p_const(T::one());
            }

            // poly_derivs[i][j] = (d^j / da^j polys[i])|_{a=1}
            let mut poly_derivs: [Vec<Poly>; 5] = [vec![], vec![], vec![], vec![], vec![]];
            for i in 0..5 {
                let mut cur = a_polys[i].clone();
                for _j in 0..(i + 4) {
                    let mut sum = Poly::zero();
                    for p in &cur {
                        sum.add_assign(p);
                    }
                    poly_derivs[i].push(sum);
                    // Differentiate wrt a
                    let mut next = vec![Poly::zero(); cur.len()];
                    for p in 1..cur.len() {
                        next[p - 1] = cur[p].scale(from_u(p));
                    }
                    cur = next;
                }
            }
            let inv_p40 = T::one() / poly_derivs[4][0].0[0]; // = -1

            for m in 4..=total_m {
                let mut new_d = Poly::zero();
                let lo = m.saturating_sub(7);
                for i in (lo..m).rev() {
                    let mut coeff = Poly::zero();
                    let mut idx = (m - i).saturating_sub(4);
                    let mut pref = T::one();
                    for kk in 0..idx {
                        pref *= from_u(m - 4 - kk) / from_u(kk + 1);
                    }
                    let mut kk = (4 + i).saturating_sub(m);
                    while kk <= 4 && idx <= m - 4 {
                        coeff.add_scaled(&poly_derivs[kk][idx], pref);
                        pref *= from_u(m - 4 - idx) / from_u(idx + 1);
                        idx += 1;
                        kk += 1;
                    }
                    new_d.add_scaled(&coeff.mul(&derivs[i]), -T::one());
                }
                derivs.push(new_d.scale(inv_p40));
            }

            // 3. Off-diagonal b-derivative recursion n = 1..=n_max
            let mut idx_map: Vec<Vec<usize>> = Vec::with_capacity(n_max + 1);
            idx_map.push((0..=total_m).collect());
            for n in 1..=n_max {
                let mut row = Vec::new();
                let m_lim = 2 * (n_max - n) + m_max;
                let nf = from_u(n);
                let denom = from_i(2) - from_i(4) * nf - from_i(4) * nu;
                let inv_denom = T::one() / denom;
                for m in 0..=m_lim {
                    let mf = from_u(m);
                    let c1 = -mf * denom;
                    let c2_s = mf * (mf - T::one()) * denom;
                    let c3_s = mf * (mf - T::one()) * (mf - two) * denom;
                    let c5 = from_i(-6) + mf + from_i(4) * nf - two * nu - two * delta_sum;
                    let mut c6 = c2.scale(from_i(-4));
                    let c6_const = -(mf * mf + from_i(8) * mf * nf - from_i(5) * mf
                        + from_i(4) * nf * nf - two * nf - two
                        - from_i(4) * nu * (T::one() - mf - nf)
                        + from_i(4) * delta_sum * (mf + two * nf - two)
                        + two * delta_prod);
                    c6.add_assign(&p_const(c6_const));
                    let c7 = -mf
                        * (mf * mf + from_i(12) * mf * nf - from_i(13) * mf
                            + from_i(12) * nf * nf - from_i(34) * nf + from_i(22)
                            - two * nu * (two * nf - mf - T::one())
                            + two * delta_sum * (mf + from_i(4) * nf - from_i(5))
                            + two * delta_prod);
                    let c8 = T::one() - nf;
                    let c9 = (T::one() - nf)
                        * (from_i(-6) + from_i(3) * mf + from_i(4) * nf - two * nu
                            + two * delta_sum);

                    let mut nd = Poly::zero();
                    if m > 0 {
                        nd.add_scaled(&derivs[row[m - 1]], c1);
                    }
                    if m > 1 {
                        nd.add_scaled(&derivs[row[m - 2]], c2_s);
                    }
                    if m > 2 {
                        nd.add_scaled(&derivs[row[m - 3]], c3_s);
                    }
                    nd.add_assign(&derivs[idx_map[n - 1][m + 2]]);
                    nd.add_scaled(&derivs[idx_map[n - 1][m + 1]], c5);
                    nd.add_assign(&c6.mul(&derivs[idx_map[n - 1][m]]));
                    if m > 0 {
                        nd.add_scaled(&derivs[idx_map[n - 1][m - 1]], c7);
                    }
                    if n > 1 {
                        nd.add_scaled(&derivs[idx_map[n - 2][m + 2]], c8);
                        nd.add_scaled(&derivs[idx_map[n - 2][m + 1]], c9);
                    }
                    row.push(derivs.len());
                    derivs.push(nd.scale(inv_denom));
                }
                idx_map.push(row);
            }

            BlockEntry {
                spin: l,
                poles,
                derivs,
            }
        })
        .collect();

    let mut m_order = Vec::new();
    let mut n_order = Vec::new();
    for m in 0..=total_m {
        m_order.push(m);
        n_order.push(0);
    }
    for n in 1..=n_max {
        for m in 0..=(2 * (n_max - n) + m_max) {
            m_order.push(m);
            n_order.push(n);
        }
    }

    ConformalBlockTable {
        d12,
        d34,
        odd_spins,
        m_order,
        n_order,
        table,
    }
}

/// Evaluate convolved F_- (symmetric=false, odd m) or F_+ (symmetric=true, even m)
/// for a given spin entry and external dimension parameter `delta_ext`.
fn convolve_entry(
    cb: &ConformalBlockTable,
    entry: &BlockEntry,
    symmetric: bool,
    delta_ext: T,
    cfg: NavConfig,
) -> Vec<Poly> {
    // Build (n, m) -> index lookup
    let mut idx = vec![vec![usize::MAX; cfg.m_max + 2 * cfg.n_max + 1]; cfg.n_max + 1];
    for (k, (&m, &n)) in cb.m_order.iter().zip(cb.n_order.iter()).enumerate() {
        idx[n][m] = k;
    }
    let quarter_pow = from_f(0.25).powf(delta_ext);
    let two = from_i(2);
    let mut out = Vec::new();
    for n in 0..=cfg.n_max {
        for m in 0..=(2 * (cfg.n_max - n) + cfg.m_max) {
            if (!symmetric && m % 2 == 0) || (symmetric && m % 2 == 1) {
                continue;
            }
            let mut expr = Poly::zero();
            let mut old_coeff = quarter_pow;
            for j in 0..=n {
                let mut coeff = old_coeff;
                for i in 0..=m {
                    expr.add_scaled(&entry.derivs[idx[n - j][m - i]], coeff);
                    coeff *= (from_u(i + 2 * j) - two * delta_ext) * from_u(m - i) / from_u(i + 1);
                }
                old_coeff *= (from_u(j) - delta_ext) * from_u(n - j) / from_u(j + 1);
            }
            let scale = two / (factorial(m) * factorial(n));
            out.push(expr.scale(scale));
        }
    }
    out
}

fn identity_convolved_vec(symmetric: bool, param: T, cfg: NavConfig) -> Vec<T> {
    let quarter_pow = from_f(0.25).powf(param);
    let two = from_i(2);
    let mut out = Vec::new();
    for n in 0..=cfg.n_max {
        for m in 0..=(2 * (cfg.n_max - n) + cfg.m_max) {
            if (!symmetric && m % 2 == 0) || (symmetric && m % 2 == 1) {
                continue;
            }
            let val = two
                * quarter_pow
                * rising_factorial(-param, n)
                * rising_factorial(two * from_u(n) - two * param, m)
                / (factorial(m) * factorial(n));
            out.push(val);
        }
    }
    out
}

fn shifted_prefactor(poles: &[T], x: T, shift: T) -> T {
    let rc = r_cross();
    let mut denom = T::one();
    for &p in poles {
        denom *= x - (p - shift);
    }
    rc.powf(x + shift) / denom
}

// ============================================================================
// Assemble 3D Ising Lambda=11 Sigma-Navigator PMP & SampledJsonProblem
// ============================================================================
struct NavBlock {
    size: usize,
    poles: Vec<T>,
    delta_min: T,
    is_point: bool,
    point_val: T,
    /// mat[r][s][comp] (comp in 0..80)
    mat: Vec<Vec<Vec<Poly>>>,
}

fn build_ising_blocks(
    ds: T,
    de: T,
    g1: &ConformalBlockTable,
    cfg: NavConfig,
) -> (Vec<T>, Vec<NavBlock>) {
    let d_avg = (ds + de) * from_f(0.5);
    let g2 = build_conformal_block_table_3d(cfg.k_max, cfg.l_max, cfg.m_max, cfg.n_max, de - ds, ds - de, true);
    let g3 = build_conformal_block_table_3d(cfg.k_max, cfg.l_max, cfg.m_max, cfg.n_max, ds - de, ds - de, true);

    // 1. Identity vector (n_comp components: m1, m2, m3=0, m4, m5)
    let mut unit = Vec::with_capacity(cfg.n_comp);
    unit.extend(identity_convolved_vec(false, ds, cfg));
    unit.extend(identity_convolved_vec(false, de, cfg));
    unit.extend(vec![T::zero(); cfg.n_odd]);
    unit.extend(identity_convolved_vec(false, d_avg, cfg));
    unit.extend(identity_convolved_vec(true, d_avg, cfg));
    assert_eq!(unit.len(), cfg.n_comp);

    let zero_odd = || vec![Poly::zero(); cfg.n_odd];
    let zero_even = || vec![Poly::zero(); cfg.n_even];
    let half = from_f(0.5);

    // Helper: construct z2-even-l-even 2x2 block at even spin l
    let make_even_2x2 = |l: usize| -> (Vec<T>, Vec<Vec<Vec<Poly>>>) {
        let e1 = &g1.table[l / 2];
        let f_m_ds = convolve_entry(g1, e1, false, ds, cfg);
        let f_m_de = convolve_entry(g1, e1, false, de, cfg);
        let f_m_av = convolve_entry(g1, e1, false, d_avg, cfg);
        let f_p_av = convolve_entry(g1, e1, true, d_avg, cfg);

        let mut m00 = Vec::with_capacity(cfg.n_comp);
        m00.extend(f_m_ds);
        m00.extend(zero_odd());
        m00.extend(zero_odd());
        m00.extend(zero_odd());
        m00.extend(zero_even());

        let mut m11 = Vec::with_capacity(cfg.n_comp);
        m11.extend(zero_odd());
        m11.extend(f_m_de);
        m11.extend(zero_odd());
        m11.extend(zero_odd());
        m11.extend(zero_even());

        let mut m01 = Vec::with_capacity(cfg.n_comp);
        m01.extend(zero_odd());
        m01.extend(zero_odd());
        m01.extend(zero_odd());
        m01.extend(f_m_av.iter().map(|p| p.scale(half)));
        m01.extend(f_p_av.iter().map(|p| p.scale(half)));

        let mat = vec![vec![m00, m01.clone()], vec![m01, m11]];
        (e1.poles.clone(), mat)
    };

    // Helper: unify poles of two entries (with multiplicities) and return common poles + missing factors
    let unify_poles = |p1: &[T], p2: &[T]| -> (Vec<T>, Vec<T>, Vec<T>) {
        let mut all: Vec<T> = p1.to_vec();
        let mut used1 = vec![false; p1.len()];
        let mut miss1 = Vec::new();
        for &q in p2 {
            let mut found = false;
            for (i, &r) in p1.iter().enumerate() {
                if !used1[i] && to_f((q - r).abs()) < 1e-10 {
                    used1[i] = true;
                    found = true;
                    break;
                }
            }
            if !found {
                all.push(q);
                miss1.push(q);
            }
        }
        let mut miss2 = Vec::new();
        for (i, &r) in p1.iter().enumerate() {
            if !used1[i] {
                miss2.push(r);
            }
        }
        (all, miss1, miss2)
    };

    // Helper: construct z2-odd 1x1 block (is_odd = false => vec2; true => vec3)
    let make_odd_1x1 = |l: usize, is_odd: bool| -> (Vec<T>, Vec<Vec<Vec<Poly>>>) {
        let e2 = &g2.table[l];
        let e3 = &g3.table[l];
        let (all_poles, miss_e2, miss_e3) = unify_poles(&e2.poles, &e3.poles);
        let mul_poles = |mut vec_p: Vec<Poly>, missing: &[T]| -> Vec<Poly> {
            for &pole in missing {
                for p in &mut vec_p {
                    *p = p.mul_linear(pole);
                }
            }
            vec_p
        };
        let f3_m = mul_poles(convolve_entry(&g3, e3, false, d_avg, cfg), &miss_e3);
        let f2_m = mul_poles(convolve_entry(&g2, e2, false, ds, cfg), &miss_e2);
        let f2_p = mul_poles(convolve_entry(&g2, e2, true, ds, cfg), &miss_e2);
        let s3 = if is_odd { -T::one() } else { T::one() };
        let s4 = if is_odd { T::one() } else { -T::one() };

        let mut v = Vec::with_capacity(cfg.n_comp);
        v.extend(zero_odd());
        v.extend(zero_odd());
        v.extend(f3_m);
        v.extend(f2_m.iter().map(|p| p.scale(s3)));
        v.extend(f2_p.iter().map(|p| p.scale(s4)));
        (all_poles, vec![vec![v]])
    };

    let even_spins: Vec<usize> = (0..=cfg.l_max).step_by(2).collect();
    let odd_spins: Vec<usize> = (1..=cfg.l_max).step_by(2).collect();

    // Build all three continuous spin sectors in parallel!
    let even_blocks: Vec<NavBlock> = even_spins
        .par_iter()
        .map(|&l| {
            let (poles, mat) = make_even_2x2(l);
            let dmin = if l == 0 { from_i(3) } else { from_u(l + 1) };
            NavBlock {
                size: 2,
                poles,
                delta_min: dmin,
                is_point: false,
                point_val: T::zero(),
                mat,
            }
        })
        .collect();

    let odd_even_blocks: Vec<NavBlock> = even_spins
        .par_iter()
        .map(|&l| {
            let (poles, mat) = make_odd_1x1(l, false);
            let dmin = if l == 0 { from_i(3) } else { from_u(l + 1) };
            NavBlock {
                size: 1,
                poles,
                delta_min: dmin,
                is_point: false,
                point_val: T::zero(),
                mat,
            }
        })
        .collect();

    let odd_odd_blocks: Vec<NavBlock> = odd_spins
        .par_iter()
        .map(|&l| {
            let (poles, mat) = make_odd_1x1(l, true);
            NavBlock {
                size: 1,
                poles,
                delta_min: from_u(l + 1),
                is_point: false,
                point_val: T::zero(),
                mat,
            }
        })
        .collect();

    // 4. Merged isolated (sigma, epsilon) 2x2 block (UNFIXED OPE RATIO — pure KPS 2014 Eq. (2.21)):
    //    M_iso = V_{even,0}(de) + diag(V_{odd,0}(ds), 0) with exact (4*r_cross)^Delta prefactor.
    let ep_blk = &even_blocks[0];
    let sg_blk = &odd_even_blocks[0];
    let four = from_i(4);
    let chi_ep = four.powf(de) * shifted_prefactor(&ep_blk.poles, de, T::zero());
    let chi_sg = four.powf(ds) * shifted_prefactor(&sg_blk.poles, ds, T::zero());
    let mut iso_mat = vec![vec![vec![Poly::zero(); cfg.n_comp]; 2]; 2];
    for r in 0..2 {
        for s in 0..2 {
            for n in 0..cfg.n_comp {
                let mut v = chi_ep * ep_blk.mat[r][s][n].eval(de);
                if r == 0 && s == 0 {
                    v += chi_sg * sg_blk.mat[0][0][n].eval(ds);
                }
                iso_mat[r][s][n] = Poly(vec![v]);
            }
        }
    }
    let iso_block = NavBlock {
        size: 2,
        poles: vec![],
        delta_min: T::zero(),
        is_point: true,
        point_val: T::zero(),
        mat: iso_mat,
    };

    let mut blocks = Vec::with_capacity(even_blocks.len() + odd_even_blocks.len() + odd_odd_blocks.len() + 1);
    blocks.extend(even_blocks);
    blocks.extend(odd_even_blocks);
    blocks.extend(odd_odd_blocks);
    blocks.push(iso_block);

    (unit, blocks)
}

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn ram_tmp_root() -> PathBuf {
    let shm = Path::new("/dev/shm");
    if shm.is_dir() {
        shm.join(format!("sdpx_nav_{}", std::process::id()))
    } else {
        env::temp_dir().join(format!("sdpx_nav_{}", std::process::id()))
    }
}

fn build_sampled_sigma_navigator(
    ds_f: f64,
    de_f: f64,
    g1: &ConformalBlockTable,
    cfg: NavConfig,
    weights_opt: Option<&[f64]>,
    locked_pivot_opt: Option<usize>,
    pmp_threads: usize,
) -> (SampledJsonProblem<T>, Vec<f64>, usize, f64) {
    let t0 = Instant::now();
    let ds = from_f(ds_f);
    let de = from_f(de_f);
    let (mut unit, mut blocks) = build_ising_blocks(ds, de, g1, cfg);
    let n_comp = cfg.n_comp;

    let shifts_f: &[f64] = match cfg.lambda {
        11 => &[0.05, 0.4, 1.5, 4.0, 10.0, 22.0],
        19 => &[0.03, 0.15, 0.5, 1.2, 2.5, 4.5, 7.5, 12.0, 18.0, 26.0],
        _ => &[0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5, 5.2, 7.5, 10.5, 14.5, 19.5, 26.0, 34.0],
    };
    let shifts: Vec<T> = shifts_f.iter().map(|&x| from_f(x)).collect();

    // Evaluate M_Sigma(p) deep in int(C(p)) with physical (4*r_cross)^Delta decay:
    // every (block, shift) contributes strictly positively so M_Sigma is strictly interior,
    // while avoiding the ~1e9 inside/outside scale kink caused by flat O(1) high-Delta weights.
    let mut bvecs: Vec<(f64, Vec<T>)> = Vec::with_capacity(blocks.len() * shifts.len());
    for blk in &blocks {
        if blk.is_point {
            let mut bv = vec![T::zero(); n_comp];
            let chi = shifted_prefactor(&blk.poles, blk.point_val, T::zero());
            for r in 0..blk.size {
                for n in 0..n_comp {
                    bv[n] += chi * blk.mat[r][r][n].eval(blk.point_val);
                }
            }
            bvecs.push((0.0, bv));
        } else {
            for &xd in &shifts {
                let mut bv = vec![T::zero(); n_comp];
                let chi = shifted_prefactor(&blk.poles, xd, blk.delta_min);
                let arg = blk.delta_min + xd;
                for r in 0..blk.size {
                    for n in 0..n_comp {
                        bv[n] += chi * blk.mat[r][r][n].eval(arg);
                    }
                }
                bvecs.push((to_f(arg), bv));
            }
        }
    }

    let weights: Vec<f64> = match weights_opt {
        Some(w) => w.to_vec(),
        None => {
            let four_r = 4.0 * (3.0 - 2.0 * 2.0_f64.sqrt()); // ~0.6862915
            let raw: Vec<f64> = bvecs
                .iter()
                .map(|(delta, bv)| {
                    let mx = bv.iter().map(|&v| to_f(v).abs()).fold(0.0_f64, f64::max);
                    let decay = if *delta <= 0.0 { 1.0 } else { four_r.powf(*delta) };
                    if mx > 0.0 { decay / mx } else { decay }
                })
                .collect();
            let mut tmp_sig = vec![T::zero(); n_comp];
            for (&wf, (_, bv)) in raw.iter().zip(bvecs.iter()) {
                let w = from_f(wf);
                for n in 0..n_comp {
                    tmp_sig[n] += w * bv[n];
                }
            }
            let unit_mx = unit.iter().map(|&v| to_f(v).abs()).fold(0.0_f64, f64::max);
            let sig_mx = tmp_sig.iter().map(|&v| to_f(v).abs()).fold(0.0_f64, f64::max);
            let scale = if sig_mx > 0.0 { unit_mx / sig_mx } else { 1.0 };
            raw.into_iter().map(|w| w * scale).collect()
        }
    };

    let mut sigma_vec = vec![T::zero(); n_comp];
    for (&wf, (_, bv)) in weights.iter().zip(bvecs.iter()) {
        let w = from_f(wf);
        for n in 0..n_comp {
            sigma_vec[n] += w * bv[n];
        }
    }
    let locked_pivot = locked_pivot_opt.unwrap_or_else(|| {
        sigma_vec
            .iter()
            .enumerate()
            .max_by(|a, b| to_f(*a.1).abs().partial_cmp(&to_f(*b.1).abs()).unwrap())
            .unwrap()
            .0
    });
    let pivot_scale = from_f(100.0);
    unit[locked_pivot] *= pivot_scale;
    sigma_vec[locked_pivot] *= pivot_scale;
    for blk in &mut blocks {
        for r in 0..blk.size {
            for s in 0..blk.size {
                blk.mat[r][s][locked_pivot] = blk.mat[r][s][locked_pivot].scale(pivot_scale);
            }
        }
    }
    let pivot = sigma_vec
        .iter()
        .enumerate()
        .max_by(|a, b| to_f(*a.1).abs().partial_cmp(&to_f(*b.1).abs()).unwrap())
        .unwrap()
        .0;

    // Build sdpx_pmp::PolynomialMatrixProgram in parallel across blocks!
    let rc = r_cross();
    let rc_s = rc.decimal_string();
    let matrices: Vec<PolynomialMatrix> = blocks
        .par_iter()
        .map(|blk| {
            if blk.is_point {
                let chi = shifted_prefactor(&blk.poles, blk.point_val, T::zero());
                let mut polys = vec![vec![vec![vec![]; n_comp]; blk.size]; blk.size];
                for r in 0..blk.size {
                    for s in 0..blk.size {
                        for n in 0..n_comp {
                            let v = chi * blk.mat[r][s][n].eval(blk.point_val);
                            polys[r][s][n] = vec![v.decimal_string()];
                        }
                    }
                }
                PolynomialMatrix {
                    polynomials: polys,
                    prefactor: Some(Prefactor {
                        constant: "1".to_string(),
                        base: "1".to_string(),
                        poles: vec![],
                    }),
                    ..Default::default()
                }
            } else {
                let mut polys = vec![vec![vec![vec![]; n_comp]; blk.size]; blk.size];
                for r in 0..blk.size {
                    for s in 0..blk.size {
                        for n in 0..n_comp {
                            let sp = blk.mat[r][s][n].shift(blk.delta_min);
                            polys[r][s][n] = if sp.0.is_empty() {
                                vec!["0".to_string()]
                            } else {
                                sp.0.iter().map(|c| c.decimal_string()).collect()
                            };
                        }
                    }
                }
                let pref_const = rc.powf(blk.delta_min).decimal_string();
                let pref_poles: Vec<String> = blk
                    .poles
                    .iter()
                    .map(|&p| (p - blk.delta_min).decimal_string())
                    .collect();
                PolynomialMatrix {
                    polynomials: polys,
                    prefactor: Some(Prefactor {
                        constant: pref_const,
                        base: rc_s.clone(),
                        poles: pref_poles,
                    }),
                    ..Default::default()
                }
            }
        })
        .collect();

    let pmp = PolynomialMatrixProgram {
        objective: unit.iter().map(|v| v.decimal_string()).collect(),
        normalization: Some(sigma_vec.iter().map(|v| v.decimal_string()).collect()),
        matrices,
    };

    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = ram_tmp_root().join(format!("sdp_{id}"));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(tmp_dir.parent().unwrap()).unwrap();
    pmp.write_sdp_with_threads::<T>(&tmp_dir, pmp_threads)
        .expect("pmp.write_sdp_with_threads failed");
    let sampled = read_sdpb_sampled::<T>(&tmp_dir).expect("read_sdpb_sampled failed");
    let _ = fs::remove_dir_all(&tmp_dir);
    (sampled, weights, pivot, t0.elapsed().as_secs_f64())
}

/// Exact first-order Lagrangian L(sdp; x, y) for in-memory `approx-objective` gradients.
fn lagrangian(sdp: &SampledJsonProblem<T>, x: &[T], z: &[T]) -> T {
    let neq = sdp.num_equalities;
    let mut val = sdp.objective_constant;
    // y_r = -z[r] for r in 0..neq
    for r in 0..neq {
        val -= sdp.problem.b[r] * z[r];
    }
    let a = &sdp.problem.A;
    for k in 0..sdp.problem.q.len() {
        let mut by = T::zero();
        for idx in a.colptr[k]..a.colptr[k + 1] {
            let r = a.rowval[idx];
            if r < neq {
                by -= a.nzval[idx] * z[r];
            }
        }
        val += x[k] * (sdp.problem.q[k] - by);
    }
    val
}

fn make_settings(threads: usize, tol_gap_str: &str, tol_feas_str: &str) -> DefaultSettings<T> {
    let mut s = DefaultSettings::<T>::default();
    let tol_gap = T::from_str(tol_gap_str).unwrap();
    let tol_feas = T::from_str(tol_feas_str).unwrap();
    s.verbose = std::env::var("SDPX_VERBOSE").is_ok();
    s.max_iter = 250;
    s.tol_feas = tol_feas;
    s.tol_gap_abs = tol_gap;
    s.tol_gap_rel = tol_gap;
    s.max_threads = threads as u32;
    s
}

fn solve_sampled(
    sdp: &SampledJsonProblem<T>,
    prev_warm: Option<&DefaultSolver<T>>,
    threads: usize,
    tol_gap_str: &str,
    tol_feas_str: &str,
) -> (DefaultSolver<T>, f64, usize, f64, SolverStatus) {
    let p = &sdp.problem;
    let settings = make_settings(threads, tol_gap_str, tol_feas_str);
    let mut solver = DefaultSolver::new_sampled(
        &p.P,
        &p.q,
        &p.A,
        &p.b,
        &p.cones,
        p.sampled.clone(),
        settings,
    )
    .expect("new_sampled failed");
    if let Some(prev) = prev_warm {
        solver.warm_start_from(prev).expect("warm_start_from failed");
    }
    let t0 = Instant::now();
    solver.solve();
    let wall = t0.elapsed().as_secs_f64();
    let orig_dual = sdp.objective_constant + solver.solution.obj_val_dual;
    let iters = solver.solution.iterations as usize;
    let status = solver.solution.status;
    (solver, to_f(orig_dual), iters, wall, status)
}

// ============================================================================
// Pure-Rust 2D linear algebra helpers
// ============================================================================
fn vadd(a: [f64; 2], b: [f64; 2]) -> [f64; 2] { [a[0] + b[0], a[1] + b[1]] }
fn vsub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] { [a[0] - b[0], a[1] - b[1]] }
fn vscale(s: f64, a: [f64; 2]) -> [f64; 2] { [s * a[0], s * a[1]] }
fn vdot(a: [f64; 2], b: [f64; 2]) -> f64 { a[0] * b[0] + a[1] * b[1] }
fn vnorm(a: [f64; 2]) -> f64 { a[0].hypot(a[1]) }
fn mv2(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]]
}
fn mtv2(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [m[0][0] * v[0] + m[1][0] * v[1], m[0][1] * v[0] + m[1][1] * v[1]]
}
fn mm2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}
fn inv2(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let lambda: usize = args
        .iter()
        .position(|a| a == "--lambda")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(27);
    let cfg = NavConfig::from_lambda(lambda);
    let out_json_path: String = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| format!("navigator_L{}_results.json", lambda));
    let sanity_only = args.iter().any(|a| a == "--sanity-only");
    let skip_cold = args.iter().any(|a| a == "--warm-only");
    let trace_dir: f64 = args
        .iter()
        .position(|a| a == "--dir")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let skip_bfgs_ray = args.iter().any(|a| a == "--trace-only");
    let start_b_ds: f64 = args
        .iter()
        .position(|a| a == "--start-ds")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.51835);
    let start_b_de: f64 = args
        .iter()
        .position(|a| a == "--start-de")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.41263);
    let max_ds: f64 = args
        .iter()
        .position(|a| a == "--max-ds")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.5350);
    let tol_gap_str: String = args
        .iter()
        .position(|a| a == "--tol-gap")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| if cfg.lambda >= 19 { "1e-16".to_string() } else { "1e-11".to_string() });
    let tol_feas_str: String = args
        .iter()
        .position(|a| a == "--tol-feas")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| if cfg.lambda >= 19 { "1e-26".to_string() } else { "1e-16".to_string() });

    println!(
        "=== PURE-RUST 3D ISING (Lambda={}, k_max={}, l_max={}, n_comp={}, unfixed OPE ratio, 512-bit, tol={}/{}, {} threads) SIGMA-NAVIGATOR ===",
        cfg.lambda, cfg.k_max, cfg.l_max, cfg.n_comp, tol_gap_str, tol_feas_str, threads
    );
    let t_g1 = Instant::now();
    let g1 = build_conformal_block_table_3d(cfg.k_max, cfg.l_max, cfg.m_max, cfg.n_max, T::zero(), T::zero(), false);
    println!("Built cached G1 table in {:.3}s", t_g1.elapsed().as_secs_f64());

    // 1. Sanity check (full check only under --sanity-only; otherwise start BFGS immediately!)
    let (p_out, p_in, p_ne, s_vec, t_ray_init, ray_clamp, m_major, m_minor, h_arc, max_steps) = match cfg.lambda {
        11 => (
            [0.5145_f64, 1.3900_f64],
            [0.51815_f64, 1.41263_f64],
            [0.5260_f64, 1.4700_f64],
            [0.0015_f64, 0.012_f64],
            0.0008_f64,
            0.0020_f64,
            0.018_f64,
            0.0006_f64,
            0.36_f64,
            26usize,
        ),
        19 => (
            // Lambda=19 unfixed OPE ratio (KPS 2014 Fig. 1): razor-sharp closed island around (0.51818, 1.4128)
            [0.51775_f64, 1.40940_f64],
            [0.51818_f64, 1.41280_f64],
            [0.5205_f64, 1.4320_f64],
            [0.00025_f64, 0.0020_f64],
            0.00005_f64,
            0.00006_f64,
            0.0014_f64,
            0.000045_f64,
            0.36_f64,
            26usize,
        ),
        _ => (
            // Lambda=27 unfixed OPE ratio (KPS 2014 Fig. 2): closed island around (0.51815, 1.41263)
            [0.5172_f64, 1.4045_f64],
            [0.51815_f64, 1.41263_f64],
            [0.5192_f64, 1.4210_f64],
            [0.00035_f64, 0.0028_f64],
            0.00025_f64,
            0.0006_f64,
            0.0042_f64,
            0.00014_f64,
            0.38_f64,
            24usize,
        ),
    };
    let pmp_threads = threads.min(32);

    let (sdp_out, weights, locked_pivot, b_out) =
        build_sampled_sigma_navigator(p_out[0], p_out[1], &g1, cfg, None, None, pmp_threads);
    let sign = if !sanity_only {
        1.0
    } else {
        println!("\n=== 1. SANITY CHECK: CLOSED-ISLAND SIGNS & APPROX-OBJECTIVE GRADIENT ===");
        let (sol_out, val_out, it_out, s_out, st_out) = solve_sampled(&sdp_out, None, threads, &tol_gap_str, &tol_feas_str);
        println!(
            "SAN_OUT ({:.5},{:.5}): piv={} build={:.3}s status={:?} iters={} solve={:.2}s N={:+.12e}",
            p_out[0], p_out[1], locked_pivot, b_out, st_out, it_out, s_out, val_out
        );

        let (sdp_in, _, piv_in, b_in) =
            build_sampled_sigma_navigator(p_in[0], p_in[1], &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let (_sol_in, val_in, it_in, s_in, st_in) = solve_sampled(&sdp_in, None, threads, &tol_gap_str, &tol_feas_str);
        println!(
            "SAN_IN  ({:.5},{:.5}): piv={} build={:.3}s status={:?} iters={} solve={:.2}s N={:+.12e}",
            p_in[0], p_in[1], piv_in, b_in, st_in, it_in, s_in, val_in
        );
        let (sdp_ne, _, piv_ne, b_ne) =
            build_sampled_sigma_navigator(p_ne[0], p_ne[1], &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let (_sol_ne, val_ne, it_ne, s_ne, st_ne) = solve_sampled(&sdp_ne, None, threads, &tol_gap_str, &tol_feas_str);
        println!(
            "SAN_NE  ({:.5},{:.5}): piv={} build={:.3}s status={:?} iters={} solve={:.2}s N={:+.12e}",
            p_ne[0], p_ne[1], piv_ne, b_ne, st_ne, it_ne, s_ne, val_ne
        );

        let sign = if val_out > 0.0 && val_in < 0.0 {
            1.0
        } else if val_out < 0.0 && val_in > 0.0 {
            -1.0
        } else {
            panic!("Unexpected navigator signs: out={val_out}, in={val_in}");
        };

        let tg = Instant::now();
        let h = 1e-6_f64;
        let base_l = lagrangian(&sdp_out, &sol_out.solution.x, &sol_out.solution.z);
        let (s0, _, _, _) = build_sampled_sigma_navigator(p_out[0] + h, p_out[1], &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let (s1, _, _, _) = build_sampled_sigma_navigator(p_out[0], p_out[1] + h, &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let l0 = lagrangian(&s0, &sol_out.solution.x, &sol_out.solution.z);
        let l1 = lagrangian(&s1, &sol_out.solution.x, &sol_out.solution.z);
        let g_approx = [sign * to_f(l0 - base_l) / h, sign * to_f(l1 - base_l) / h];
        let gt = tg.elapsed().as_secs_f64();

        let h_fd = 1e-5;
        let (fd0, _, piv_fd0, _) = build_sampled_sigma_navigator(p_out[0] + h_fd, p_out[1], &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let (s_fd0_c, v_fd0_c, it_fd0_c, t_fd0_c, st_fd0_c) = solve_sampled(&fd0, None, threads, &tol_gap_str, &tol_feas_str);
        let (s_fd0_w, v_fd0_w, it_fd0_w, t_fd0_w, st_fd0_w) = solve_sampled(&fd0, Some(&sol_out), threads, &tol_gap_str, &tol_feas_str);
        println!("FD0_DIAG piv={} COLD=({}it,{:.2}s,{:?},N={:+.10e}) WARM=({}it,{:.2}s,{:?},N={:+.10e}) sp={:.2}x/{:.2}x",
            piv_fd0, it_fd0_c, t_fd0_c, st_fd0_c, v_fd0_c, it_fd0_w, t_fd0_w, st_fd0_w, v_fd0_w,
            (it_fd0_c as f64)/(it_fd0_w.max(1) as f64), t_fd0_c/t_fd0_w.max(1e-9));
        let _ = (&s_fd0_c, &s_fd0_w);
        let (fd1, _, _, _) = build_sampled_sigma_navigator(p_out[0], p_out[1] + h_fd, &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let (_, v_fd1, _, _, _) = solve_sampled(&fd1, Some(&sol_out), threads, &tol_gap_str, &tol_feas_str);
        let g_fd = [sign * (v_fd0_w - val_out) / h_fd, sign * (v_fd1 - val_out) / h_fd];
        let rel_err = vnorm(vsub(g_approx, g_fd)) / vnorm(g_fd).max(1e-30);
        println!(
            "GRAD_CHECK approx=[{:.6}, {:.6}] fd=[{:.6}, {:.6}] rel_err={:.3e} grad_time={:.3}s",
            g_approx[0], g_approx[1], g_fd[0], g_fd[1], rel_err, gt
        );
        sign
    };

    let eval_grad = |p: [f64; 2], base_sdp: &SampledJsonProblem<T>, sol: &DefaultSolver<T>| -> ([f64; 2], f64) {
        let tg = Instant::now();
        let h = 1e-6_f64;
        let base_l = lagrangian(base_sdp, &sol.solution.x, &sol.solution.z);
        let (s0, _, _, _) = build_sampled_sigma_navigator(p[0] + h, p[1], &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let (s1, _, _, _) = build_sampled_sigma_navigator(p[0], p[1] + h, &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let l0 = lagrangian(&s0, &sol.solution.x, &sol.solution.z);
        let l1 = lagrangian(&s1, &sol.solution.x, &sol.solution.z);
        let g0 = sign * to_f(l0 - base_l) / h;
        let g1_v = sign * to_f(l1 - base_l) / h;
        ([g0, g1_v], tg.elapsed().as_secs_f64())
    };

    if sanity_only {
        let _ = fs::remove_dir_all(ram_tmp_root());
        return;
    }

    // Record history
    let mut history: Vec<serde_json::Value> = Vec::new();
    let eval_step = |history: &mut Vec<serde_json::Value>,
                     phase: &str,
                     tag: &str,
                     p: [f64; 2],
                     prev_warm: Option<&DefaultSolver<T>>|
     -> (DefaultSolver<T>, f64, [f64; 2]) {
        let (sdp, _, piv, build_s) =
            build_sampled_sigma_navigator(p[0], p[1], &g1, cfg, Some(&weights), Some(locked_pivot), pmp_threads);
        let (sol_w, val_w, it_w, tw, st_w) = solve_sampled(&sdp, prev_warm, threads, &tol_gap_str, &tol_feas_str);
        let (val_c, it_c, tc, st_c) = if prev_warm.is_some() && !skip_cold {
            let (_sol_c, vc, ic, tc, sc) = solve_sampled(&sdp, None, threads, &tol_gap_str, &tol_feas_str);
            (vc, ic, tc, sc)
        } else {
            (val_w, it_w, tw, st_w)
        };
        let (grad, grad_s) = eval_grad(p, &sdp, &sol_w);
        let nav_w = sign * val_w;
        let nav_c = sign * val_c;
        let diff = (nav_w - nav_c).abs();
        let it_sp = (it_c as f64) / (it_w.max(1) as f64);
        let tm_sp = tc / tw.max(1e-9);
        println!(
            "[{:5}] {:10} piv={} p=({:.6},{:.6}) N={:+.5e} |dN|={:.1e} COLD=({:3}it,{:5.2}s,{:?}) WARM=({:3}it,{:5.2}s,{:?}) sp={:.2}x/{:.2}x (build={:.2}s,grad={:.2}s)",
            phase, tag, piv, p[0], p[1], nav_w, diff, it_c, tc, st_c, it_w, tw, st_w, it_sp, tm_sp, build_s, grad_s
        );
        history.push(serde_json::json!({
            "phase": phase, "tag": tag, "ds": p[0], "de": p[1], "piv": piv,
            "nav": nav_w, "nav_cold": nav_c, "grad": grad,
            "cold_iters": it_c, "cold_s": tc, "cold_status": format!("{:?}", st_c),
            "warm_iters": it_w, "warm_s": tw, "warm_status": format!("{:?}", st_w),
            "build_s": build_s, "grad_s": grad_s,
        }));
        (sol_w, nav_w, grad)
    };

    // Cigar-aligned metric M = [m_major * e1, m_minor * e2] used for BOTH BFGS and Phase 2B
    // so the 30:1 tilted Ising island becomes an O(1)-conditioned unit disk in u-space!
    let _ = s_vec;
    let e1_raw = [0.001_f64, 0.0082_f64];
    let e1 = vscale(1.0 / vnorm(e1_raw), e1_raw);
    let e2 = [-e1[1], e1[0]];
    let m_mat = [[m_major * e1[0], m_minor * e2[0]], [m_major * e1[1], m_minor * e2[1]]];
    let m_inv = inv2(m_mat);

    // ========================================================================
    // 2. PHASE 1 & 2A (skipped when --trace-only is supplied)
    // ========================================================================
    let mut bfgs_path: Vec<[f64; 3]> = Vec::new();
    let (p_center, p_b0, mut cur_sol, g_b, nv_b, island_depth) = if skip_bfgs_ray {
        let pc = p_in;
        let pb = [start_b_ds, start_b_de];
        let (sb, nv, gb) = eval_step(&mut history, "TRACE", "tr_start", pb, None);
        let depth = if cfg.lambda >= 19 { 1.0e-4 } else { 1.0e-3 };
        (pc, pb, sb, gb, nv, depth)
    } else {
        println!("\n=== 2. PHASE 1: BFGS ISLAND LOCALIZATION (CIGAR-ALIGNED METRIC) ===");
        let mut p = p_out;
        let (mut cur_sol, mut f_val, g_raw) = eval_step(&mut history, "BFGS", "bfgs_0", p, None);
        let mut g = mtv2(m_mat, g_raw);
        let mut h_mat = [[1.0_f64, 0.0], [0.0, 1.0]];
        let mut h_initialized = false;
        bfgs_path.push([p[0], p[1], f_val]);

        for k in 1..=14 {
            if vnorm(g) < 1e-11 && f_val < 0.0 {
                break;
            }
            let mut d_u = if !h_initialized {
                let gn = vnorm(g);
                vscale(-0.6 / gn, g)
            } else {
                let mut d = vscale(-1.0, mv2(h_mat, g));
                if vdot(d, g) >= 0.0 {
                    let gn = vnorm(g);
                    h_mat = [[1.0 / gn, 0.0], [0.0, 1.0 / gn]];
                    d = vscale(-0.6 / gn, g);
                }
                d
            };
            let dn = vnorm(d_u);
            if dn > 0.9 {
                d_u = vscale(0.9 / dn, d_u);
            }
            let mut alpha = 1.0;
            let mut accepted = None;
            for ls in 0..5 {
                let dp = mv2(m_mat, vscale(alpha, d_u));
                let p_try = vadd(p, dp);
                if !(0.505..=0.535).contains(&p_try[0]) || !(1.33..=1.52).contains(&p_try[1]) {
                    alpha *= 0.5;
                    continue;
                }
                let (s_try, f_try, g_try) = eval_step(&mut history, "BFGS", &format!("bfgs_{k}_{ls}"), p_try, Some(&cur_sol));
                if f_try < f_val {
                    accepted = Some((p_try, s_try, f_try, g_try));
                    break;
                }
                alpha *= 0.45;
            }
            let Some((p_new, s_new, f_new, g_raw_new)) = accepted else {
                println!("BFGS line search stopped");
                break;
            };
            let s_u = mv2(m_inv, vsub(p_new, p));
            let g_new = mtv2(m_mat, g_raw_new);
            let y_u = vsub(g_new, g);
            let sy = vdot(s_u, y_u);
            if sy > 1e-18 {
                if !h_initialized {
                    let yy = vdot(y_u, y_u);
                    let gamma = (sy / yy).clamp(1e-4, 1e6);
                    h_mat = [[gamma, 0.0], [0.0, gamma]];
                    h_initialized = true;
                }
                let rho = 1.0 / sy;
                let a_m = [
                    [1.0 - rho * s_u[0] * y_u[0], -rho * s_u[0] * y_u[1]],
                    [-rho * s_u[1] * y_u[0], 1.0 - rho * s_u[1] * y_u[1]],
                ];
                let a_t = [[a_m[0][0], a_m[1][0]], [a_m[0][1], a_m[1][1]]];
                let hn = mm2(mm2(a_m, h_mat), a_t);
                h_mat = [
                    [hn[0][0] + rho * s_u[0] * s_u[0], hn[0][1] + rho * s_u[0] * s_u[1]],
                    [hn[1][0] + rho * s_u[1] * s_u[0], hn[1][1] + rho * s_u[1] * s_u[1]],
                ];
            }
            p = p_new;
            cur_sol = s_new;
            f_val = f_new;
            g = g_new;
            bfgs_path.push([p[0], p[1], f_val]);
            if vnorm(s_u) < 0.08 && f_val < 0.0 {
                println!(
                    "BFGS converged inside island at p=({:.6},{:.6}), N={:+.6e}",
                    p[0], p[1], f_val
                );
                break;
            }
        }

        let p_center = p;
        let depth = f_val.abs().max(1e-10);
        let ray_tol = (0.03 * depth).max(1e-11);
        println!(
            "ISLAND_CENTER p_c=({:.6}, {:.6}) N={:+.6e} depth={:.3e} ray_tol={:.3e}",
            p_center[0], p_center[1], f_val, depth, ray_tol
        );

        println!("\n=== 3. PHASE 2A: RAY-NEWTON TO BOUNDARY ===");
        let u_ray = [1.0_f64, 0.0];
        let mut t_ray = t_ray_init;
        let mut p_b = p_center;
        let mut g_b = [0.0, 0.0];
        let mut nv_b = 0.0;
        for j in 0..6 {
            p_b = vadd(p_center, vscale(t_ray, u_ray));
            let (s_b, nv, gb) = eval_step(&mut history, "RAY", &format!("ray_{j}"), p_b, Some(&cur_sol));
            cur_sol = s_b;
            g_b = gb;
            nv_b = nv;
            if nv.abs() < ray_tol {
                break;
            }
            let dv = vdot(gb, u_ray);
            let dt = (-nv / dv).clamp(-ray_clamp, ray_clamp);
            t_ray += dt;
        }
        println!(
            "BOUNDARY_START p_b0=({:.6}, {:.6}) N={:+.6e}",
            p_b[0], p_b[1], nv_b
        );
        (p_center, p_b, cur_sol, g_b, nv_b, depth)
    };

    // ========================================================================
    // 4. PHASE 2B: Tangential Predictor-Corrector Closed Boundary Trace
    // ========================================================================
    let trace_tol = (0.06 * island_depth).max(2e-11);
    println!("\n=== 4. PHASE 2B: TANGENTIAL PREDICTOR-CORRECTOR CLOSED ISLAND TRACE (trace_tol={:.2e}) ===", trace_tol);
    let to_z = |pt: [f64; 2]| mv2(m_inv, vsub(pt, p_center));
    let from_z = |zv: [f64; 2]| vadd(p_center, mv2(m_mat, zv));

    let mut boundary_pts = vec![[p_b0[0], p_b0[1], nv_b]];
    let mut p_cur = p_b0;
    let mut g_cur = g_b;
    let z_start = to_z(p_b0);
    let mut moved_away = false;

    for step in 1..=max_steps {
        let g_z = mtv2(m_mat, g_cur);
        let n_z = vscale(1.0 / vnorm(g_z), g_z);
        let t_z = [-trace_dir * n_z[1], trace_dir * n_z[0]];
        let z_pred = vadd(to_z(p_cur), vscale(h_arc, t_z));
        let mut p_try = from_z(z_pred);

        let mut nv = 0.0;
        let mut gt = g_cur;
        let mut p_eval = p_try;
        for corr in 0..3 {
            let (s_t, nv_t, g_t) = eval_step(&mut history, "TRACE", &format!("tr_{step}_{corr}"), p_try, Some(&cur_sol));
            cur_sol = s_t;
            p_eval = p_try;
            nv = nv_t;
            gt = g_t;
            if nv.abs() < trace_tol || corr == 2 {
                break;
            }
            let gz_t = mtv2(m_mat, gt);
            let mut dz = vscale(-nv / vdot(gz_t, gz_t), gz_t);
            let dzn = vnorm(dz);
            if dzn > 0.45 {
                dz = vscale(0.45 / dzn, dz);
            }
            p_try = from_z(vadd(to_z(p_try), dz));
        }

        p_cur = p_eval;
        g_cur = gt;
        boundary_pts.push([p_cur[0], p_cur[1], nv]);
        // Persist incremental JSON after each boundary step!
        let _ = fs::write(
            &out_json_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "lambda": cfg.lambda,
                "bfgs_path": bfgs_path,
                "boundary_pts": boundary_pts,
                "history": history,
            }))
            .unwrap(),
        );
        let dist_start = vnorm(vsub(to_z(p_cur), z_start));
        if step >= 5 && dist_start > 0.6 {
            moved_away = true;
        }
        if moved_away && dist_start < 0.42 {
            println!("BOUNDARY_LOOP_CLOSED at step={step}, dist_start={dist_start:.3}");
            break;
        }
        if p_cur[0] > max_ds {
            println!("BOUNDARY_EXIT_WINDOW at step={step}, p=({:.6},{:.6})", p_cur[0], p_cur[1]);
            break;
        }
    }

    // Print phase summaries
    for ph in ["ALL", "BFGS", "RAY", "TRACE"] {
        let sub: Vec<&serde_json::Value> = history
            .iter()
            .filter(|r| ph == "ALL" || r["phase"].as_str() == Some(ph))
            .collect();
        if sub.is_empty() {
            continue;
        }
        let sub_w: Vec<&&serde_json::Value> = sub
            .iter()
            .filter(|r| r["tag"].as_str() != Some("bfgs_0"))
            .collect();
        let ci: u64 = sub.iter().map(|r| r["cold_iters"].as_u64().unwrap()).sum();
        let wi: u64 = sub.iter().map(|r| r["warm_iters"].as_u64().unwrap()).sum();
        let cs: f64 = sub.iter().map(|r| r["cold_s"].as_f64().unwrap()).sum();
        let ws: f64 = sub.iter().map(|r| r["warm_s"].as_f64().unwrap()).sum();
        let ci_w: u64 = sub_w.iter().map(|r| r["cold_iters"].as_u64().unwrap()).sum();
        let wi_w: u64 = sub_w.iter().map(|r| r["warm_iters"].as_u64().unwrap()).sum();
        let cs_w: f64 = sub_w.iter().map(|r| r["cold_s"].as_f64().unwrap()).sum();
        let ws_w: f64 = sub_w.iter().map(|r| r["warm_s"].as_f64().unwrap()).sum();
        println!(
            "SUMMARY[{:5}] n={:2} | ALL: cold=({}it,{:.2}s) warm=({}it,{:.2}s) sp={:.2}x/{:.2}x | WARM_ONLY({}): cold=({}it,{:.2}s) warm=({}it,{:.2}s) sp={:.2}x/{:.2}x",
            ph,
            sub.len(),
            ci, cs, wi, ws,
            (ci as f64) / (wi.max(1) as f64),
            cs / ws.max(1e-9),
            sub_w.len(),
            ci_w, cs_w, wi_w, ws_w,
            (ci_w as f64) / (wi_w.max(1) as f64),
            cs_w / ws_w.max(1e-9)
        );
    }

    let out_val = serde_json::json!({
        "bfgs_path": bfgs_path,
        "boundary_pts": boundary_pts,
        "history": history,
    });
    fs::write(&out_json_path, serde_json::to_string_pretty(&out_val).unwrap()).unwrap();
    println!("SAVED {out_json_path}");
    let _ = fs::remove_dir_all(ram_tmp_root());
}
