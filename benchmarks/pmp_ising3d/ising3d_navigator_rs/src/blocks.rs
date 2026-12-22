//! Three-dimensional crossing vectors and radial pole recursion.
use crate::{jet::Field, NavConfig};
use rayon::prelude::*;
pub(crate) mod mixed;
pub(crate) mod single;
pub(crate) mod stress;
mod xml;
pub(crate) fn r_cross<T: Field>() -> T {
    T::i(3) - T::i(2) * T::i(2).root()
}

fn factorial<T: Field>(n: usize) -> T {
    let mut r = T::one();
    for k in 2..=n {
        r *= T::u(k);
    }
    r
}

fn rising_factorial<T: Field>(x: T, n: usize) -> T {
    let mut r = T::one();
    for k in 0..n {
        r *= x + T::u(k);
    }
    r
}

// ============================================================================
// Polynomials in the exchanged dimension
// ============================================================================
#[derive(Clone, Debug)]
pub(crate) struct Poly<T>(pub Vec<T>);

impl<T: Field> Poly<T> {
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
    pub fn eval(&self, x: T) -> T {
        let mut acc = T::zero();
        for &c in self.0.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }
    pub fn scale(&self, s: T) -> Self {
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
    pub fn shift(&self, shift: T) -> Self {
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
// 3D scalar conformal block pole recursion
// ============================================================================
fn delta_pole<T: Field>(nu: T, k: usize, l: usize, series: u8) -> T {
    match series {
        1 => T::i(1) - T::u(l) - T::u(k),
        2 => T::i(1) + nu - T::u(k),
        3 => T::i(1) + T::u(l) + T::i(2) * nu - T::u(k),
        _ => unreachable!(),
    }
}

fn delta_residue<T: Field>(nu: T, k: usize, l: usize, d12: T, d34: T, series: u8) -> T {
    if series != 2 && k % 2 == 1 && d12 == T::zero() && d34 == T::zero() {
        return T::zero();
    }
    let two = T::i(2);
    let fk = factorial::<T>(k);
    let fk2 = fk * fk;
    match series {
        1 => {
            let neg4k = T::i(-4).power(T::u(k));
            let mut ret = -(T::u(k) * neg4k / fk2)
                * rising_factorial::<T>((T::i(1) - T::u(k) + d12) / two, k)
                * rising_factorial::<T>((T::i(1) - T::u(k) + d34) / two, k);
            if ret == T::zero() {
                return T::zero();
            }
            if l == 0 && nu == T::zero() {
                ret *= two;
            } else {
                ret *= rising_factorial::<T>(T::u(l) + two * nu, k)
                    / rising_factorial::<T>(T::u(l) + nu, k);
            }
            ret
        }
        2 => {
            let lnu = T::u(l) + nu;
            let mut ret = (T::u(k) * rising_factorial::<T>(nu + T::one(), k - 1) / fk2)
                * ((lnu - T::u(k)) / (lnu + T::u(k)));
            let denom = rising_factorial::<T>((lnu - T::u(k) + T::one()) / two, k)
                * rising_factorial::<T>((lnu - T::u(k)) / two, k);
            ret *= rising_factorial::<T>(-nu, k + 1) / (denom * denom);
            for f in [
                lnu + T::one() - d12,
                lnu + T::one() + d12,
                lnu + T::one() - d34,
                lnu + T::one() + d34,
            ] {
                ret *= rising_factorial::<T>((f - T::u(k)) / two, k);
            }
            ret
        }
        3 => {
            let neg4k = T::i(-4).power(T::u(k));
            -(T::u(k) * neg4k / fk2)
                * (rising_factorial::<T>(T::i(1) + T::u(l) - T::u(k), k)
                    * rising_factorial::<T>((T::i(1) - T::u(k) + d12) / two, k)
                    * rising_factorial::<T>((T::i(1) - T::u(k) + d34) / two, k)
                    / rising_factorial::<T>(T::i(1) + nu + T::u(l) - T::u(k), k))
        }
        _ => unreachable!(),
    }
}

/// 4-term Taylor series [c0, c1, c2, c3] for (1 + s * (r + eps))^alpha at eps=0,
/// where s in {+1, -1}. Returns [f, f', f'', f'''] at r = rc.
fn leading_r_derivs_3d<T: Field>(l: usize, d12: T, d34: T) -> [T; 4] {
    let rc = r_cross::<T>();
    let half = T::f(0.5);
    let alpha = -T::f(1.5) - d12 + d34; // exponent of (1 + r)
    let beta = -T::f(1.5) + d12 - d34; // exponent of (1 - r)
    let one_p = T::one() + rc;
    let one_m = T::one() - rc;

    // Derivatives of (1 + r)^alpha and (1 - r)^beta at r = rc
    let mut a_d = [T::zero(); 4];
    let mut b_d = [T::zero(); 4];
    let mut pa = one_p.power(alpha);
    let mut pb = one_m.power(beta);
    for k in 0..4 {
        a_d[k] = pa;
        b_d[k] = pb;
        pa *= (alpha - T::u(k)) / one_p;
        pb *= -(beta - T::u(k)) / one_m;
    }
    let _ = half;
    let sign = if l % 2 == 1 { -T::one() } else { T::one() };
    let mut out = [T::zero(); 4];
    let binom = [[1, 0, 0, 0], [1, 1, 0, 0], [1, 2, 1, 0], [1, 3, 3, 1]];
    for m in 0..4 {
        let mut s = T::zero();
        for j in 0..=m {
            s += T::u(binom[m][j]) * a_d[j] * b_d[m - j];
        }
        out[m] = sign * s;
    }
    out
}

/// Exact derivatives [r'(1), r''(1), r'''(1)] of r(a) = 2*sqrt(2)/(sqrt(2) + sqrt(2-a)) - 1 at a = 1.
fn r_of_a_derivs<T: Field>() -> [T; 4] {
    let s2 = T::i(2).root();
    // u(eps) = sqrt(1 - eps) = 1 - 1/2 eps - 1/8 eps^2 - 1/16 eps^3
    let u = [T::one(), -T::f(0.5), -T::f(0.125), -T::f(0.0625)];
    // denom(eps) = (s2 + 1) + u[1] eps + u[2] eps^2 + u[3] eps^3
    let d0 = s2 + T::one();
    let d = [d0, u[1], u[2], u[3]];
    // q(eps) = 2*s2 / denom(eps)
    let mut q = [T::zero(); 4];
    q[0] = T::i(2) * s2 / d[0];
    for k in 1..4 {
        let mut s = T::zero();
        for j in 1..=k {
            s += d[j] * q[k - j];
        }
        q[k] = -s / d[0];
    }
    [q[0] - T::one(), q[1], T::i(2) * q[2], T::i(6) * q[3]]
}

#[derive(Clone)]
pub(crate) struct BlockEntry<T> {
    poles: Vec<T>,
    derivs: Vec<Poly<T>>, // indexed by (m_order, n_order)
}

#[derive(Clone)]
pub(crate) struct ConformalBlockTable<T> {
    m_order: Vec<usize>,
    n_order: Vec<usize>,
    table: Vec<BlockEntry<T>>,
}

#[derive(Clone)]
pub(crate) struct Seed<T> {
    pub poles: Vec<T>,
    pub h: [Poly<T>; 4],
}
pub(crate) fn radial_seeds<T: Field>(
    cfg: NavConfig,
    d12: T,
    d34: T,
    odd_spins: bool,
) -> Vec<Seed<T>> {
    let NavConfig { k_max, l_max, .. } = cfg;
    let nu = T::f(0.5); // (3 - 2) / 2
    let rc = r_cross::<T>();
    let l_tot = l_max + k_max + 1;

    // 4x4 matrix R^k for multiplying r^k into [h, h', h'', h''']
    let mut r_mat = [[T::zero(); 4]; 4];
    for i in 0..4 {
        r_mat[i][i] = rc;
        if i > 0 {
            r_mat[i][i - 1] = T::u(i);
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
    let leading: Vec<[T; 4]> = (0..l_tot)
        .map(|l| leading_r_derivs_3d::<T>(l, d12, d34))
        .collect();

    // Pole lists: (n_shift, k, l_new, series, residue, pole_val)
    #[derive(Clone, Copy)]
    struct PoleInfo<T> {
        n_shift: usize,
        l_new: usize,
        residue: T,
        pole_val: T,
    }
    let mut pol_list: Vec<Vec<PoleInfo<T>>> = Vec::with_capacity(l_tot);
    for l in 0..l_tot {
        let mut cur = Vec::new();
        for k in 1..=k_max {
            if l + k <= l_max + k_max {
                let r1 = delta_residue::<T>(nu, k, l, d12, d34, 1);
                if r1 != T::zero() {
                    cur.push(PoleInfo {
                        n_shift: k,
                        l_new: l + k,
                        residue: r1,
                        pole_val: delta_pole::<T>(nu, k, l, 1),
                    });
                }
            }
            if k % 2 == 0 {
                let r2 = delta_residue::<T>(nu, k / 2, l, d12, d34, 2);
                if r2 != T::zero() {
                    cur.push(PoleInfo {
                        n_shift: k,
                        l_new: l,
                        residue: r2,
                        pole_val: delta_pole::<T>(nu, k / 2, l, 2),
                    });
                }
            }
            if k <= l {
                let r3 = delta_residue::<T>(nu, k, l, d12, d34, 3);
                if r3 != T::zero() {
                    cur.push(PoleInfo {
                        n_shift: k,
                        l_new: l - k,
                        residue: r3,
                        pole_val: delta_pole::<T>(nu, k, l, 3),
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
        // Different spins read the same previous layer. Keep the sum over
        // poles strictly ordered, including in the mixed-correlator case.
        res_list
            .par_iter_mut()
            .zip(&mut pow_list)
            .enumerate()
            .for_each(|(l, (row, powers))| {
                for (i, value) in row.iter_mut().enumerate() {
                    if powers[i] >= k_max {
                        continue;
                    }
                    let pi = pol_list[l][i];
                    powers[i] = new_pow_list[l][i];
                    let mv = mat_vec4(&r_powers[pi.n_shift], value);
                    for m in 0..4 {
                        value[m] = mv[m] * pi.residue;
                    }
                }
            });
        if pow_list.iter().flatten().all(|&power| power >= k_max) {
            break;
        }
        let mut next_res = res_list.clone();
        next_res
            .par_iter_mut()
            .zip(&mut new_pow_list)
            .enumerate()
            .for_each(|(l, (row, powers))| {
                for (i, value) in row.iter_mut().enumerate() {
                    if pow_list[l][i] >= k_max {
                        continue;
                    }
                    let pi = pol_list[l][i];
                    let l_new = pi.l_new;
                    let mut acc = leading[l_new];
                    let pole1 = pi.pole_val + T::u(pi.n_shift);
                    let mut min_n = k_max;
                    for (i_new, p2) in pol_list[l_new].iter().enumerate() {
                        min_n = min_n.min(p2.n_shift);
                        let inv_dp = T::one() / (pole1 - p2.pole_val);
                        let rv = &res_list[l_new][i_new];
                        for m in 0..4 {
                            acc[m] += rv[m] * inv_dp;
                        }
                    }
                    *value = acc;
                    powers[i] = pow_list[l][i] + min_n;
                }
            });
        res_list = next_res;
    }

    let step_l = if odd_spins { 1 } else { 2 };
    let spins: Vec<_> = (0..=l_max).step_by(step_l).collect();
    spins
        .par_iter()
        .map(|&l| {
            // 1. Assemble seed r-derivative polynomials (0..=3)
            let mut h_r: [Poly<T>; 4] = [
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
            Seed { poles, h: h_r }
        })
        .collect()
}
pub(crate) fn table<T: Field>(
    cfg: NavConfig,
    d12: T,
    d34: T,
    odd_spins: bool,
    seeds: &[Seed<T>],
) -> ConformalBlockTable<T> {
    let NavConfig {
        m_max,
        n_max,
        l_max,
        ..
    } = cfg;
    let nu = T::f(0.5); // (3 - 2) / 2
    let rc = r_cross::<T>();
    let d_seed = 3usize; // m_max=3, n_max=0 seed => 4 r-derivatives (0..=3)
                         // s_matrix[i][j] (4x4 polynomials in delta)
    let mut s_mat: Vec<Vec<Poly<T>>> = vec![vec![Poly::zero(); d_seed + 1]; d_seed + 1];
    for i in 0..=d_seed {
        let mut elem = Poly::constant(T::one());
        for j in (0..=i).rev() {
            s_mat[i][j] = elem.clone();
            if j > 0 {
                let factor = T::u(j) / (T::u(i - j + 1) * rc);
                elem = elem.mul_linear(T::u(i - j)).scale(factor);
            }
        }
    }

    let r_d = r_of_a_derivs::<T>();
    let r1 = r_d[1];
    let r2 = r_d[2];
    let r3 = r_d[3];

    let step_l = if odd_spins { 1 } else { 2 };
    let spins: Vec<usize> = (0..=l_max).step_by(step_l).collect();

    // Precompute derivative polynomials for diagonal a-recursion (bootstrap.py lines 169-231)
    let two = T::i(2);
    let delta_prod = -d12 * d34 / two;
    let delta_sum = -(d12 - d34) / two;
    let total_m = m_max + 2 * n_max;

    // Build each spin block in parallel!
    let table: Vec<BlockEntry<T>> = spins
        .par_iter()
        .map(|&l| {
            let seed = &seeds[if odd_spins { l } else { l / 2 }];
            let h_r = &seed.h;
            let poles = seed.poles.clone();
            // Multiply by s_mat
            let mut g_r: [Poly<T>; 4] = [Poly::zero(), Poly::zero(), Poly::zero(), Poly::zero()];
            for i in 0..4 {
                let mut acc = Poly::zero();
                for j in 0..=i {
                    acc.add_assign(&s_mat[i][j].mul(&h_r[j]));
                }
                g_r[i] = acc;
            }
            // Chain rule r -> a for m = 0..=3
            let mut derivs: Vec<Poly<T>> = Vec::with_capacity((total_m + 1) * (n_max + 1));
            derivs.push(g_r[0].clone()); // m=0
            derivs.push(g_r[1].scale(r1)); // m=1
            let mut d2 = g_r[1].scale(r2);
            d2.add_scaled(&g_r[2], r1 * r1);
            derivs.push(d2); // m=2
            let mut d3 = g_r[1].scale(r3);
            d3.add_scaled(&g_r[2], T::i(3) * r1 * r2);
            d3.add_scaled(&g_r[3], r1 * r1 * r1);
            derivs.push(d3); // m=3

            // 2. Diagonal a-derivative recursion m = 4..=total_m
            // c_2(delta) = (l*(l+2*nu) + delta*(delta - 2*nu - 2)) / 2
            // c_4(delta) = l*(l+2*nu) * (delta - 1) * (delta - 2*nu - 1)
            let ll = T::u(l) * (T::u(l) + two * nu);
            let c2 = Poly(vec![ll / two, -(two * nu + two) / two, T::one() / two]);
            let c4 = Poly(vec![ll * (two * nu + T::one()), -ll * (two * nu + two), ll]);

            // Build polynomials in a (degree <= 7), where each coeff of a^p is a Poly in delta!
            let p_const = |v: T| Poly::constant(v);
            let mut a_polys: [Vec<Poly<T>>; 5] = [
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
                let mut t0 = c2.scale(T::i(16) * twonu_p1);
                t0.add_scaled(&c4, T::i(-8));
                a_polys[0][0] = t0;

                let mut t1 = c4.scale(T::i(4));
                t1.add_scaled(&c2, T::i(8) * twonu_p1 * (delta_sum - T::one()));
                t1.add_assign(&p_const(T::i(8) * twonu_p1 * nu * delta_prod));
                a_polys[0][1] = t1;

                let mut t2 = c2.scale(two * ds_m_nu * (two * delta_sum - T::one()));
                t2.add_assign(&p_const(
                    two * ds_m_nu * delta_prod * (T::i(6) * nu - T::one()),
                ));
                a_polys[0][2] = t2;

                a_polys[0][3] = p_const(two * delta_prod * ds_m_nu * (ds_m_nu + T::one()));
            }
            // polys[1]
            {
                a_polys[1][1] = c2.scale(T::i(-16) * twonu_p1);

                let mut t2 = c2.scale(T::i(4) * (T::one() - T::i(4) * delta_sum + T::i(6) * nu));
                t2.add_assign(&p_const(
                    T::i(4) * delta_prod - T::i(24) * nu * delta_prod
                        + T::i(8) * nu * twonu_m1 * (two * delta_sum + T::one()),
                ));
                a_polys[1][2] = t2;

                let mut t3 = c2.scale(two * (T::i(4) * delta_sum - two * nu + T::one()));
                t3.add_assign(&p_const(
                    T::i(4) * twonu_m1 * (two * delta_sum + T::one()) * (ds_m_nu + T::one())
                        + two * delta_prod * (T::i(10) * nu - T::i(5) - T::i(4) * delta_sum),
                ));
                a_polys[1][3] = t3;

                a_polys[1][4] = p_const(
                    (ds_m_nu + T::one())
                        * (T::i(4) * delta_prod + (two * delta_sum + T::one()) * (ds_m_nu + two)),
                );
            }
            // polys[2]
            {
                let mut t2 = c2.scale(T::i(16));
                t2.add_assign(&p_const(T::i(16) * nu - T::i(32) * nu * nu));
                a_polys[2][2] = t2;

                let mut t3 = c2.scale(T::i(-16));
                t3.add_assign(&p_const(
                    T::i(8) * delta_prod
                        - T::i(8) * (T::i(3) * delta_sum - nu + T::i(3)) * twonu_m1
                        - T::i(8) * nu
                        + T::i(16) * nu * nu,
                ));
                a_polys[2][3] = t3;

                let mut t4 = c2.scale(T::i(4));
                t4.add_assign(&p_const(
                    T::i(4) * (-delta_prod + (T::i(3) * delta_sum - nu + T::i(3)) * twonu_m1)
                        - T::i(4) * delta_prod
                        - two * (ds_m_nu + two) * (T::i(5) * delta_sum - nu + T::i(5)),
                ));
                a_polys[2][4] = t4;

                a_polys[2][5] = p_const(
                    two * delta_prod + (ds_m_nu + two) * (T::i(5) * delta_sum - nu + T::i(5)),
                );
            }
            // polys[3]
            {
                let c_4ds = T::i(4) * delta_sum - two * nu + T::i(7);
                a_polys[3][3] = p_const(T::i(32) * nu - T::i(16));
                a_polys[3][4] = p_const(T::i(16) - T::i(32) * nu + T::i(4) * c_4ds);
                a_polys[3][5] = p_const(T::i(4) * twonu_m1 - T::i(4) * c_4ds);
                a_polys[3][6] = p_const(c_4ds);
            }
            // polys[4] = a^7 - 6 a^6 + 12 a^5 - 8 a^4
            {
                a_polys[4][4] = p_const(T::i(-8));
                a_polys[4][5] = p_const(T::i(12));
                a_polys[4][6] = p_const(T::i(-6));
                a_polys[4][7] = p_const(T::one());
            }

            // poly_derivs[i][j] = (d^j / da^j polys[i])|_{a=1}
            let mut poly_derivs: [Vec<Poly<T>>; 5] = [vec![], vec![], vec![], vec![], vec![]];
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
                        next[p - 1] = cur[p].scale(T::u(p));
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
                        pref *= T::u(m - 4 - kk) / T::u(kk + 1);
                    }
                    let mut kk = (4 + i).saturating_sub(m);
                    while kk <= 4 && idx <= m - 4 {
                        coeff.add_scaled(&poly_derivs[kk][idx], pref);
                        pref *= T::u(m - 4 - idx) / T::u(idx + 1);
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
                let nf = T::u(n);
                let denom = T::i(2) - T::i(4) * nf - T::i(4) * nu;
                let inv_denom = T::one() / denom;
                for m in 0..=m_lim {
                    let mf = T::u(m);
                    let c1 = -mf * denom;
                    let c2_s = mf * (mf - T::one()) * denom;
                    let c3_s = mf * (mf - T::one()) * (mf - two) * denom;
                    let c5 = T::i(-6) + mf + T::i(4) * nf - two * nu - two * delta_sum;
                    let mut c6 = c2.scale(T::i(-4));
                    let c6_const = -(mf * mf + T::i(8) * mf * nf - T::i(5) * mf
                        + T::i(4) * nf * nf
                        - two * nf
                        - two
                        - T::i(4) * nu * (T::one() - mf - nf)
                        + T::i(4) * delta_sum * (mf + two * nf - two)
                        + two * delta_prod);
                    c6.add_assign(&p_const(c6_const));
                    let c7 = -mf
                        * (mf * mf + T::i(12) * mf * nf - T::i(13) * mf + T::i(12) * nf * nf
                            - T::i(34) * nf
                            + T::i(22)
                            - two * nu * (two * nf - mf - T::one())
                            + two * delta_sum * (mf + T::i(4) * nf - T::i(5))
                            + two * delta_prod);
                    let c8 = T::one() - nf;
                    let c9 = (T::one() - nf)
                        * (T::i(-6) + T::i(3) * mf + T::i(4) * nf - two * nu + two * delta_sum);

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

            BlockEntry { poles, derivs }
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
        m_order,
        n_order,
        table,
    }
}

/// Evaluate convolved F_- (symmetric=false, odd m) or F_+ (symmetric=true, even m)
/// for a given spin entry and external dimension parameter `delta_ext`.
fn convolve_entry<T: Field>(
    cb: &ConformalBlockTable<T>,
    entry: &BlockEntry<T>,
    symmetric: bool,
    delta_ext: T,
    cfg: NavConfig,
) -> Vec<Poly<T>> {
    // Build (n, m) -> index lookup
    let mut idx = vec![vec![usize::MAX; cfg.m_max + 2 * cfg.n_max + 1]; cfg.n_max + 1];
    for (k, (&m, &n)) in cb.m_order.iter().zip(cb.n_order.iter()).enumerate() {
        idx[n][m] = k;
    }
    let quarter_pow = T::f(0.25).power(delta_ext);
    let two = T::i(2);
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
                    coeff *= (T::u(i + 2 * j) - two * delta_ext) * T::u(m - i) / T::u(i + 1);
                }
                old_coeff *= (T::u(j) - delta_ext) * T::u(n - j) / T::u(j + 1);
            }
            let scale = two / (factorial::<T>(m) * factorial::<T>(n));
            out.push(expr.scale(scale));
        }
    }
    out
}

fn identity_convolved_vec<T: Field>(symmetric: bool, param: T, cfg: NavConfig) -> Vec<T> {
    let quarter_pow = T::f(0.25).power(param);
    let two = T::i(2);
    let mut out = Vec::new();
    for n in 0..=cfg.n_max {
        for m in 0..=(2 * (cfg.n_max - n) + cfg.m_max) {
            if (!symmetric && m % 2 == 0) || (symmetric && m % 2 == 1) {
                continue;
            }
            let val = two
                * quarter_pow
                * rising_factorial::<T>(-param, n)
                * rising_factorial::<T>(two * T::u(n) - two * param, m)
                / (factorial::<T>(m) * factorial::<T>(n));
            out.push(val);
        }
    }
    out
}

pub(crate) fn shifted_prefactor<T: Field>(poles: &[T], x: T, shift: T) -> T {
    let rc = r_cross::<T>();
    let mut denom = T::one();
    for &p in poles {
        denom *= x - (p - shift);
    }
    rc.power(x + shift) / denom
}

// ============================================================================
// Assemble 3D Ising Lambda=11 Sigma-Navigator PMP & SampledJsonProblem
// ============================================================================
pub(crate) struct NavBlock<T> {
    pub size: usize,
    pub poles: Vec<T>,
    pub delta_min: T,
    pub is_point: bool,
    /// mat[r][s][comp] (comp in 0..80)
    pub mat: Vec<Vec<Vec<Poly<T>>>>,
}

pub(crate) fn build_ising_blocks<T: Field>(
    ds: T,
    de: T,
    g1: &ConformalBlockTable<T>,
    g2: &ConformalBlockTable<T>,
    g3: &ConformalBlockTable<T>,
    cfg: NavConfig,
) -> (Vec<T>, Vec<NavBlock<T>>) {
    let d_avg = (ds + de) * T::f(0.5);

    // 1. Identity vector (n_comp components: m1, m2, m3=0, m4, m5)
    let mut unit = Vec::with_capacity(cfg.n_comp);
    unit.extend(identity_convolved_vec::<T>(false, ds, cfg));
    unit.extend(identity_convolved_vec::<T>(false, de, cfg));
    unit.extend(vec![T::zero(); cfg.n_odd]);
    unit.extend(identity_convolved_vec::<T>(false, d_avg, cfg));
    unit.extend(identity_convolved_vec::<T>(true, d_avg, cfg));
    assert_eq!(unit.len(), cfg.n_comp);

    let zero_odd = || vec![Poly::zero(); cfg.n_odd];
    let zero_even = || vec![Poly::zero(); cfg.n_even];
    let half = T::f(0.5);

    // Helper: construct z2-even-l-even 2x2 block at even spin l
    let make_even_2x2 = |l: usize| -> (Vec<T>, Vec<Vec<Vec<Poly<T>>>>) {
        let e1 = &g1.table[l / 2];
        let f_m_ds = convolve_entry::<T>(g1, e1, false, ds, cfg);
        let f_m_de = convolve_entry::<T>(g1, e1, false, de, cfg);
        let f_m_av = convolve_entry::<T>(g1, e1, false, d_avg, cfg);
        let f_p_av = convolve_entry::<T>(g1, e1, true, d_avg, cfg);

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
                if !used1[i] && q == r {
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
    let make_odd_1x1 = |l: usize, is_odd: bool| -> (Vec<T>, Vec<Vec<Vec<Poly<T>>>>) {
        let e2 = &g2.table[l];
        let e3 = &g3.table[l];
        let (all_poles, miss_e2, miss_e3) = unify_poles(&e2.poles, &e3.poles);
        let mul_poles = |mut vec_p: Vec<Poly<T>>, missing: &[T]| -> Vec<Poly<T>> {
            for &pole in missing {
                for p in &mut vec_p {
                    *p = p.mul_linear(pole);
                }
            }
            vec_p
        };
        let f3_m = mul_poles(convolve_entry::<T>(g3, e3, false, d_avg, cfg), &miss_e3);
        let f2_m = mul_poles(convolve_entry::<T>(g2, e2, false, ds, cfg), &miss_e2);
        let f2_p = mul_poles(convolve_entry::<T>(g2, e2, true, ds, cfg), &miss_e2);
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
    let even_blocks: Vec<NavBlock<T>> = even_spins
        .par_iter()
        .map(|&l| {
            let (poles, mat) = make_even_2x2(l);
            let dmin = if l == 0 { T::i(3) } else { T::u(l + 1) };
            NavBlock {
                size: 2,
                poles,
                delta_min: dmin,
                is_point: false,
                mat,
            }
        })
        .collect();

    let odd_even_blocks: Vec<NavBlock<T>> = even_spins
        .par_iter()
        .map(|&l| {
            let (poles, mat) = make_odd_1x1(l, false);
            let dmin = if l == 0 { T::i(3) } else { T::u(l + 1) };
            NavBlock {
                size: 1,
                poles,
                delta_min: dmin,
                is_point: false,
                mat,
            }
        })
        .collect();

    let odd_odd_blocks: Vec<NavBlock<T>> = odd_spins
        .par_iter()
        .map(|&l| {
            let (poles, mat) = make_odd_1x1(l, true);
            NavBlock {
                size: 1,
                poles,
                delta_min: T::u(l + 1),
                is_point: false,
                mat,
            }
        })
        .collect();

    // 4. Merged isolated (sigma, epsilon) 2x2 block (free OPE ratio, KPS 2014 Eq. (2.21)):
    //    M_iso = V_{even,0}(de) + diag(V_{odd,0}(ds), 0) with exact (4*r_cross)^Delta prefactor.
    let ep_blk = &even_blocks[0];
    let sg_blk = &odd_even_blocks[0];
    let four = T::i(4);
    let chi_ep = four.power(de) * shifted_prefactor::<T>(&ep_blk.poles, de, T::zero());
    let chi_sg = four.power(ds) * shifted_prefactor::<T>(&sg_blk.poles, ds, T::zero());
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
        mat: iso_mat,
    };

    let mut blocks =
        Vec::with_capacity(even_blocks.len() + odd_even_blocks.len() + odd_odd_blocks.len() + 1);
    blocks.extend(even_blocks);
    blocks.extend(odd_even_blocks);
    blocks.extend(odd_odd_blocks);
    blocks.push(iso_block);

    (unit, blocks)
}
