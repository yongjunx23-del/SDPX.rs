#![allow(non_snake_case)]
//! Operator relative entropy cone
//!
//! K = cl{(T, X, Y) : X, Y ≻ 0, T ⪰ D(X, Y)},  D(X, Y) = X^½ g(X^-½ Y X^-½) X^½,
//! g = −log, for n×n symmetric T, X, Y stacked in SDPX's scaled triangle
//! form (the PSD cone's svec). D(X, Y) = −X^½ log(X^-½ Y X^-½) X^½ is picos'
//! `oprelentr(X, Y)` and QICS' `OpPerspecEpi(n, "log")`.
//!
//! Barrier f = −logdet(T − D) − logdet X − logdet Y, ν = 3n. Only the primal
//! barrier is known, so the cone uses it as the scaling: Hs = (μ∇²f(s))⁻¹ and
//! the centrality condition z = −μ∇f(s) linearizes to
//! Δs + HsΔz = −(Hs z − σs) for the target σμ (`combined_ds_shift`).
//!
//! Everything is evaluated in the generalized eigenbasis of (X, Y):
//! X = LLᵀ, L⁻¹YL⁻ᵀ = UΛUᵀ, Q = L⁻ᵀU (QᵀXQ = I, QᵀYQ = Λ), P = XQ = LU = Q⁻ᵀ.
//! Primal directions map as M ↦ QᵀMQ, covectors as M ↦ PᵀMP and back as
//! M ↦ QMQᵀ. There Ẑ = QᵀTQ − g(Λ) = Qᵀ(T − D)Q and W = Ẑ⁻¹, the derivative
//! of D is entrywise, DD[H, K]ᵢⱼ = cᵢⱼHᵢⱼ + g⁽¹⁾ᵢⱼKᵢⱼ, and
//! ∇²f = Lᵀ·diag(W⊗W, S₀)·L with L = [I −DD; 0 I] and S₀ the (X, Y) Schur
//! block (`schur_apply`). So (∇²f)⁻¹ needs only S₀⁻¹ (size 2m, m = n(n+1)/2)
//! and the explicit Ẑ⊗Ẑ, which keeps W's conditioning from being squared.
//!
//! Dual iterates are kept in K* by a Dikin test at the trial primal point:
//! z ∈ int K* when ⟨z, s⟩² > (ν − 1)⟨z, (∇²f)⁻¹z⟩. Bounding ∇²f below by
//! dropping S₀'s (positive semidefinite) curvature of D gives an upper bound
//! of the quadratic form in O(n³) (`dual_form`); it is exact on the central
//! path, where z ∝ −∇f(s).

pub(super) mod matrix_free;

use super::ore_linalg::*;
use super::*;
use crate::algebra::*;

/// Whether an order-`n` cone never forms S₀ (order n(n+1)): binary64 from
/// n = 64, wider types once its dense storage would exceed 1 GiB. At
/// n = 256, S₀ alone is 35 GB and its factor 10¹⁴ multiply-adds. Such a
/// cone uses only Hessian products Hs⁻¹ = μ∇²f (O(n³)): the condensed KKT
/// eliminates it with its rows scaled by Hs⁻¹ (`hess_mul`), its combined
/// shift is returned so scaled, and its dual test brackets the exact form
/// by conjugate gradients without factoring S₀.
pub(crate) fn matrix_free<T: FloatT>(n: usize) -> bool {
    let m2 = (n * (n + 1)) as u128;
    (!T::IS_MPFR && n >= 64) || m2 * m2 * std::mem::size_of::<T>() as u128 > 1 << 30
}

/// Conjugate-gradient step cap of a matrix-free cone's dual test.
const CG_STEPS: usize = 2000;

/// Start of column `(p, q)`, `p <= q`, of packed `g⁽²⁾`: its entries `(p, q, r)`,
/// `r = q..n`, follow one another, columns `q = p..n` make slab `p`, and slabs
/// follow in `p` (`n(n+1)(n+2)/6` entries in all).
#[inline(always)]
fn d2_col(n: usize, p: usize, q: usize) -> usize {
    let tet = |k: usize| k * (k + 1) * (k + 2) / 6;
    tet(n) - tet(n - p) + (q - p) * (2 * n - q - p + 1) / 2
}

/// Read symmetric `g⁽²⁾[a, b, c]` from packed storage (`d2_col`).
#[inline(always)]
fn d2_at<T: Copy>(d2: &[T], n: usize, a: usize, b: usize, c: usize) -> T {
    let mut v = [a, b, c];
    if v[0] > v[1] {
        v.swap(0, 1);
    }
    if v[1] > v[2] {
        v.swap(1, 2);
        if v[0] > v[1] {
            v.swap(0, 1);
        }
    }
    d2[d2_col(n, v[0], v[1]) + v[2] - v[1]]
}

/// `x·y` rounded as `dot` (one `mul_add` chain), inlined into its caller's
/// target features.
#[inline(always)]
fn chain<T: FloatT>(x: &[T], y: &[T]) -> T {
    let mut acc = T::zero();
    for (&x, &y) in x.iter().zip(y) {
        acc = x.mul_add(y, acc);
    }
    acc
}

/// Scalar central point (t, x, y) of the relative entropy cone, s = −∇f(s);
/// refined to the working precision by `central_point`.
pub(super) const CENTRAL: [f64; 3] = [0.8278383990656786, 0.8051020015847954, 1.290927709856958];

/// Sum of rᵏ/(2k+1), k ≥ 0, i.e. atanh(r)/r, for |r| ≤ 1/8.
pub(super) fn atanh_ratio<T: FloatT>(r: T) -> T {
    let r2 = r * r;
    let (mut term, mut sum) = (T::one(), T::one());
    let eps = T::epsilon();
    let mut k = 1usize;
    loop {
        term *= r2;
        let t = term / (2 * k + 1).as_T();
        sum += t;
        if t <= eps * sum {
            return sum;
        }
        k += 1;
    }
}

/// First divided difference of g = −log at (a, b), with ln a, ln b given.
fn divided1<T: FloatT>(a: T, b: T, la: T, lb: T) -> T {
    let s = a + b;
    let r = (a - b) / s;
    if r.abs() <= (0.125).as_T() {
        // ln(a/b) = 2·atanh(r), a − b = r·s: no cancellation for close a, b.
        -(T::one() + T::one()) / s * atanh_ratio(r)
    } else {
        -(la - lb) / (a - b)
    }
}

/// Second divided difference of g = −log at (a, b, c), given g⁽¹⁾ values.
fn divided2<T: FloatT>(v: [T; 3], d1: impl Fn(usize, usize) -> T) -> T {
    // Order the nodes; (lo, hi) carries the widest gap.
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&p, &q| v[p].partial_cmp(&v[q]).unwrap_or(std::cmp::Ordering::Equal));
    let (lo, mid, hi) = (idx[0], idx[1], idx[2]);
    if (v[hi] - v[lo]) > (v[hi] + v[lo]) / (16.0).as_T() {
        return (d1(mid, hi) - d1(mid, lo)) / (v[hi] - v[lo]);
    }
    // Taylor series at the mean m: Σⱼ (−1)ʲ hⱼ(u)/(j+2) / m², u = (v − m)/m,
    // hⱼ the complete homogeneous symmetric polynomial (|u| ≤ 1/8 here).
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
        // |hⱼ| ≤ (j+1)(j+2)/2·umaxʲ
        if bound * ((j + 1) as f64 / 2.0).as_T() <= eps * sum.abs() || j > 4096 {
            break;
        }
        j += 1;
    }
    sum * (inv_m * inv_m)
}

/// The first divided differences g⁽¹⁾ of g = −log at λ (logarithms `ln`,
/// values `g`) and c = (gᵢ+gⱼ)/2 − g⁽¹⁾ᵢⱼ(λᵢ+λⱼ)/2 (n×n).
fn first_kernels<T: FloatT>(lam: &[T], ln: &[T], g: &[T]) -> (Vec<T>, Vec<T>) {
    let n = lam.len();
    let half: T = (0.5).as_T();
    let mut d1 = vec![T::zero(); n * n];
    let mut c = vec![T::zero(); n * n];
    for j in 0..n {
        for i in 0..j {
            let v = divided1(lam[i], lam[j], ln[i], ln[j]);
            let cij = half * (g[i] + g[j]) - half * v * (lam[i] + lam[j]);
            d1[i + j * n] = v;
            d1[j + i * n] = v;
            c[i + j * n] = cij;
            c[j + i * n] = cij;
        }
        let v = -lam[j].recip();
        d1[j + j * n] = v;
        c[j + j * n] = g[j] - v * lam[j];
    }
    (d1, c)
}

/// S₀ = Pᵀ L Lᵀ P in the eigenbasis. Empty order denotes the identity.
/// Keep the permutation with its factor, including for the CG preconditioner.
#[derive(Clone, Default)]
pub(crate) struct SchurFactor<T> {
    /// Immutable across the cone and the KKT snapshot of one scaling.
    pub(crate) lower: std::sync::Arc<Vec<T>>,
    order: Vec<usize>,
}

impl<T: FloatT> SchurFactor<T> {
    pub(crate) fn gather(&self, input: &[T], out: &mut [T]) {
        if self.order.is_empty() {
            out.copy_from_slice(input);
        } else {
            for (i, &j) in self.order.iter().enumerate() {
                out[i] = input[j];
            }
        }
    }

    // Both callers already own two work vectors. The input is disposable.
    fn transform(&self, input: &mut [T], out: &mut [T], kernel: fn(usize, &[T], &[T], &mut [T])) {
        if self.order.is_empty() {
            kernel(input.len(), &self.lower, input, out);
        } else {
            self.gather(input, out);
            kernel(input.len(), &self.lower, out, input);
            for (i, &j) in self.order.iter().enumerate() {
                out[j] = input[i];
            }
        }
    }

    fn inverse(self, d: usize) -> Option<Vec<T>> {
        let mut inv = spd_inverse(d, std::sync::Arc::unwrap_or_clone(self.lower))?;
        if !self.order.is_empty() {
            let mut tmp = vec![T::zero(); d];
            for col in inv.chunks_exact_mut(d) {
                tmp.copy_from_slice(col);
                for (i, &j) in self.order.iter().enumerate() {
                    col[j] = tmp[i];
                }
            }
            for row in 0..d {
                for (i, x) in tmp.iter_mut().enumerate() {
                    *x = inv[row + d * i];
                }
                for (i, &j) in self.order.iter().enumerate() {
                    inv[row + d * j] = tmp[i];
                }
            }
        }
        Some(inv)
    }

    /// In the eigenbasis the two ORE cones differ only in the size and
    /// ordering of the trailing block. Apply μ diag(W ⊗_s W, S₀) directly.
    pub(super) fn apply_scaling(&self, n: usize, lzi: &[T], mu: T, y: &mut [T]) {
        let m = triangular_number(n);
        let nn = n * n;
        let ny = y.len() - m;
        crate::algebra::scratch::with_scratch(
            |(a, tmp, b, u): &mut (Vec<T>, Vec<T>, Vec<T>, Vec<T>)| {
                a.resize(nn, T::zero());
                tmp.resize(nn, T::zero());
                b.resize(nn, T::zero());
                smat(n, &y[..m], &mut a[..nn]);
                // W M W = L_Z⁻ᵀ (L_Z⁻¹ M L_Z⁻ᵀ) L_Z⁻¹
                congruence(n, lzi, &a[..nn], false, &mut tmp[..nn], &mut b[..nn]);
                congruence(n, lzi, &b[..nn], true, &mut tmp[..nn], &mut a[..nn]);
                svec(n, &a[..nn], &mut y[..m]);
                u.resize(ny, T::zero());
                self.transform(&mut y[m..], &mut u[..ny], cholesky_apply);
                y[m..].copy_from_slice(&u[..ny]);
                for v in y {
                    *v *= mu;
                }
            },
        );
    }
}

/// Transform a column of the T-block in eigen coordinates by `L_Z⁻¹ · smat(v) · L_Z⁻ᵀ`
/// so `Fᵀ F = A_Tᵀ (W ⊗_s W) A_T`, reusing an optional `ResidueCache` on `lzi`.
pub(crate) fn ore_factor_t_column_cached<T: FloatT>(
    n: usize,
    lzi: &[T],
    eigen_t: &[T],
    out: &mut [T],
    cache: Option<&mut crate::algebra::ResidueCache>,
) {
    let nn = n * n;
    crate::algebra::scratch::with_scratch(|(a, tmp, b): &mut (Vec<T>, Vec<T>, Vec<T>)| {
        a.resize(nn, T::zero());
        tmp.resize(nn, T::zero());
        b.resize(nn, T::zero());
        smat(n, eigen_t, &mut a[..nn]);
        congruence_cached(n, lzi, &a[..nn], false, &mut tmp[..nn], &mut b[..nn], cache);
        svec(n, &b[..nn], out);
    });
}

/// Barrier oracle at an interior point, in the generalized eigenbasis.
#[derive(Clone)]
pub(crate) struct Oracle<T> {
    n: usize,
    q: Vec<T>,
    p: Vec<T>,
    pub(super) lam: Vec<T>,
    g: Vec<T>,
    /// g⁽¹⁾ (n×n) and c = (gᵢ+gⱼ)/2 − g⁽¹⁾ᵢⱼ(λᵢ+λⱼ)/2, the X-part of DD.
    pub(super) d1: Vec<T>,
    pub(super) c: Vec<T>,
    /// g⁽²⁾ at sorted triples (packed via `d2_col`, 6× smaller than dense),
    /// built on demand for Hessian products, with the point's constant Schur
    /// operands V = g⁽¹⁾∘W and C = ⅜(ΛV + VΛ) − ⅛(GW + WG) (`n×n` each).
    d2: Vec<T>,
    vaa: Vec<T>,
    zh: Vec<T>,
    lz: Vec<T>,
    w: Vec<T>,
    /// Lower Cholesky factor of S₀ (built on demand; None if S₀ is not ≻ 0).
    s0l: Option<Option<SchurFactor<T>>>,
    /// f(s) (the tests check the gradient against it)
    #[cfg(test)]
    pub barrier: T,
}

impl<T: FloatT> Oracle<T> {
    /// None unless s is interior.
    pub(crate) fn new(n: usize, s: &[T]) -> Option<Self> {
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let (st, rest) = s.split_at(m);
        let (sx, sy) = rest.split_at(m);
        for i in 0..n {
            let d = tri(i, i);
            if !(sx[d].is_finite() && sx[d] > T::zero() && sy[d].is_finite() && sy[d] > T::zero()) {
                return None;
            }
        }
        #[derive(Default)]
        struct OracleScratch<T> {
            lx: Vec<T>,
            li: Vec<T>,
            y: Vec<T>,
            tmp: Vec<T>,
            psi: Vec<T>,
            u: Vec<T>,
            tm: Vec<T>,
        }
        let is_f64 = std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>();
        crate::algebra::scratch::with_scratch(|sc: &mut OracleScratch<T>| {
            sc.lx.resize(nn, T::zero());
            smat(n, sx, &mut sc.lx[..nn]);
            if !cholesky(n, &mut sc.lx[..nn]) {
                return None;
            }
            sc.li.resize(nn, T::zero());
            lower_inverse(n, &sc.lx[..nn], &mut sc.li[..nn]);
            sc.y.resize(nn, T::zero());
            smat(n, sy, &mut sc.y[..nn]);
            sc.tmp.resize(nn, T::zero());
            sc.psi.resize(nn, T::zero());
            congruence(
                n,
                &sc.li[..nn],
                &sc.y[..nn],
                false,
                &mut sc.tmp[..nn],
                &mut sc.psi[..nn],
            );
            let mut lam = vec![T::zero(); n];
            sc.u.resize(nn, T::zero());
            if !sym_eig(n, &mut sc.psi[..nn], &mut lam, &mut sc.u[..nn]) {
                return None;
            }
            if !lam.iter().all(|&l| l.is_finite() && l > T::zero()) {
                return None;
            }
            // Q = L_X^{-T} U: for binary64 `li` is lower triangular so `dtrmm`
            // halves the flops of `dgemm`.
            let mut q = vec![T::zero(); nn];
            if is_f64 && n > 0 {
                q.copy_from_slice(&sc.u[..nn]);
                let ni = n as i32;
                // SAFETY: checked `T == f64`.
                unsafe {
                    let li_f = std::slice::from_raw_parts(sc.li.as_ptr() as *const f64, nn);
                    let q_f = std::slice::from_raw_parts_mut(q.as_mut_ptr() as *mut f64, nn);
                    blas::dtrmm(b'L', b'L', b'T', b'N', ni, ni, 1.0, li_f, ni, q_f, ni);
                }
            } else {
                gemm(true, false, n, &sc.li[..nn], &sc.u[..nn], &mut q);
            }
            let ln: Vec<T> = lam.iter().map(|&l| l.ln()).collect();
            let g: Vec<T> = ln.iter().map(|&l| -l).collect();
            let mut zh = vec![T::zero(); nn];
            sc.tm.resize(nn, T::zero());
            smat(n, st, &mut sc.tm[..nn]);
            congruence(n, &q, &sc.tm[..nn], true, &mut sc.tmp[..nn], &mut zh);
            for i in 0..n {
                zh[i + i * n] -= g[i];
            }
            let mut lz = zh.clone();
            if !cholesky(n, &mut lz) {
                return None;
            }
            // Defer P = L_X U, W = Ẑ⁻¹, and divided differences until after
            // `T - D ≻ 0` passes so rejected primal trials skip them.
            let mut p = vec![T::zero(); nn];
            if is_f64 && n > 0 {
                p.copy_from_slice(&sc.u[..nn]);
                let ni = n as i32;
                // SAFETY: checked `T == f64`.
                unsafe {
                    let lx_f = std::slice::from_raw_parts(sc.lx.as_ptr() as *const f64, nn);
                    let p_f = std::slice::from_raw_parts_mut(p.as_mut_ptr() as *mut f64, nn);
                    blas::dtrmm(b'L', b'L', b'N', b'N', ni, ni, 1.0, lx_f, ni, p_f, ni);
                }
            } else {
                gemm(false, false, n, &sc.lx[..nn], &sc.u[..nn], &mut p);
            }
            let w = spd_inverse(n, lz.clone())?;
            let (d1, c) = first_kernels(&lam, &ln, &g);
            #[cfg(test)]
            let barrier = {
                let two = T::one() + T::one();
                let mut logdet_z = T::zero();
                let mut logdet_x = T::zero();
                for i in 0..n {
                    logdet_z += two * lz[i + i * n].ln();
                    logdet_x += two * sc.lx[i + i * n].ln();
                }
                let three: T = (3.0).as_T();
                -logdet_z - three * logdet_x + g.iter().fold(T::zero(), |a, &v| a + v)
            };
            Some(Self {
                n,
                q,
                p,
                lam,
                g,
                d1,
                c,
                d2: Vec::new(),
                vaa: Vec::new(),
                s0l: None,
                zh,
                lz,
                w,
                #[cfg(test)]
                barrier,
            })
        })
    }

    /// The eigenbasis kernels of λ and W alone, for the products of S₀ (the
    /// limit cone's VV block, `oprelentrlimitcone`).
    pub(super) fn eigen_part(lam: Vec<T>, w: Vec<T>) -> Self {
        let ln: Vec<T> = lam.iter().map(|&l| l.ln()).collect();
        let g: Vec<T> = ln.iter().map(|&l| -l).collect();
        let (d1, c) = first_kernels(&lam, &ln, &g);
        Self {
            n: lam.len(),
            q: Vec::new(),
            p: Vec::new(),
            lam,
            g,
            d1,
            c,
            d2: Vec::new(),
            vaa: Vec::new(),
            s0l: None,
            zh: Vec::new(),
            lz: Vec::new(),
            w,
            #[cfg(test)]
            barrier: T::zero(),
        }
    }

    pub(super) fn ensure_d2(&mut self) {
        let n = self.n;
        if !self.d2.is_empty() || n == 0 {
            return;
        }
        let (d1, lam) = (&self.d1, &self.lam);
        // g⁽²⁾ at each sorted triple a ≤ b ≤ c, by columns (a, b) on the pool,
        // spreading first touch across NUMA nodes and using 6× less memory.
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (a..n).map(move |b| (a, b))).collect();
        let len = d2_col(n, n - 1, n - 1) + 1;
        let mut d2: Vec<T> = Vec::with_capacity(len);
        let base = Out(d2.as_mut_ptr());
        items::<T>(pairs.len(), 64 * len, |k| {
            let (base, (a, b)) = (&base, pairs[k]);
            let col = d2_col(n, a, b);
            for c in b..n {
                let ids = [a, b, c];
                let x = divided2(ids.map(|i| lam[i]), |p, q| d1[ids[p] + ids[q] * n]);
                // SAFETY: column `(a, b)` belongs to this item alone.
                unsafe { base.0.add(col + c - b).write(x) };
            }
        });
        // SAFETY: the columns tile the packed array, written above.
        unsafe { d2.set_len(len) };
        self.d2 = d2;
        let nn = n * n;
        let mut vaa = vec![T::zero(); 2 * nn];
        let (v, cm) = vaa.split_at_mut(nn);
        let (lam, g, w) = (&self.lam, &self.g, &self.w);
        let (q38, q18): (T, T) = ((0.375).as_T(), (0.125).as_T());
        for j in 0..n {
            for i in 0..n {
                let ij = i + j * n;
                let vij = self.d1[ij] * w[ij];
                v[ij] = vij;
                cm[ij] = q38 * (lam[i] + lam[j]) * vij - q18 * (g[i] + g[j]) * w[ij];
            }
        }
        self.vaa = vaa;
    }

    /// Primal gradient ∇f(s) (svec, stacked T, X, Y).
    #[cfg(test)]
    pub(crate) fn gradient(&self, out: &mut [T]) {
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let mut e = vec![T::zero(); nn];
        let mut tmp = vec![T::zero(); nn];
        let mut b = vec![T::zero(); nn];
        for part in 0..3 {
            for j in 0..n {
                for i in 0..n {
                    let w = self.w[i + j * n];
                    e[i + j * n] = match part {
                        0 => -w,
                        1 => self.c[i + j * n] * w,
                        _ => self.d1[i + j * n] * w,
                    };
                }
                match part {
                    1 => e[j + j * n] -= T::one(),
                    2 => e[j + j * n] -= self.lam[j].recip(),
                    _ => {}
                }
            }
            congruence(n, &self.q, &e, false, &mut tmp, &mut b);
            svec(n, &b, &mut out[part * m..(part + 1) * m]);
        }
    }

    /// E1 = K − (λᵢ+λⱼ)H/2 and F1 = g⁽¹⁾∘E1 at `(i, j)`, from `H` and `K` there.
    fn ef(&self) -> impl Fn(usize, usize, T, T) -> (T, T) + Sync + '_ {
        let (n, lam, d1) = (self.n, &self.lam, &self.d1);
        let half: T = (0.5).as_T();
        move |i, j, h, k| {
            let e = k - half * (lam[i] + lam[j]) * h;
            (e, d1[i + j * n] * e)
        }
    }

    /// The terms of [`Self::schur_apply`]: entry `(i, j)` of both outputs, for
    /// `i >= j` (`Γ` keeps its lower triangle). Caller must pre-populate `E1` in
    /// `ws[0..nn]` and `F1` in `ws[2*nn..3*nn]`.
    fn schur_terms<'a>(
        &'a self,
        h: &'a [T],
        k: &'a [T],
        ws: &'a mut Vec<T>,
    ) -> impl Fn(usize, usize) -> (T, T) + Sync + 'a {
        let n = self.n;
        let nn = n * n;
        ws.resize(8 * nn, T::zero());
        let (e1, rest) = ws.split_at_mut(nn);
        let (gam, rest) = rest.split_at_mut(nn);
        let (f1, rest) = rest.split_at_mut(nn);
        let (m1, rest) = rest.split_at_mut(nn);
        let (m2, rest) = rest.split_at_mut(nn);
        let (m3, rest) = rest.split_at_mut(nn);
        let (m4, rest) = rest.split_at_mut(nn);
        let (m5, _) = rest.split_at_mut(nn);
        let (lam, g, d1, w, d2) = (&self.lam, &self.g, &self.d1, &self.w, &self.d2);
        let (v, cm) = self.vaa.split_at(nn);
        let (half, q14): (T, T) = ((0.5).as_T(), (0.25).as_T());
        // Γ is symmetric: compute its lower triangle by columns `a`, pairing
        // heavy and light columns `(a, n - 1 - a)` for balanced parallel work
        // while streaming packed `g⁽²⁾` contiguously in one pass.
        let (e1, f1) = (&*e1, &*f1);
        let gp = Out(gam.as_mut_ptr());
        let gamma = || {
            items::<T>(n, 3 * n * nn / 2, |item| {
                let (gp, a) = (
                    &gp,
                    if item % 2 == 0 {
                        item / 2
                    } else {
                        n - 1 - item / 2
                    },
                );
                // SAFETY: column `a` belongs to `item` alone.
                let acc = unsafe { std::slice::from_raw_parts_mut(gp.0.add(a + a * n), n - a) };
                acc.fill(T::zero());
                for c in 0..n {
                    let (wca, eca) = (w[c + a * n], e1[c + a * n]);
                    if c < a {
                        let col = d2_col(n, c, a);
                        let (g, wc, ec) = (
                            &d2[col..col + n - a],
                            &w[a + c * n..(c + 1) * n],
                            &e1[a + c * n..(c + 1) * n],
                        );
                        for (((acc, &g), &wcb), &ecb) in acc.iter_mut().zip(g).zip(wc).zip(ec) {
                            *acc += g * (wca * ecb + eca * wcb);
                        }
                        continue;
                    }
                    let col = d2_col(n, a, c);
                    let (g, wc, ec) = (
                        &d2[col..col + n - c],
                        &w[c + c * n..(c + 1) * n],
                        &e1[c + c * n..(c + 1) * n],
                    );
                    let (wa, ea) = (
                        &w[c + 1 + a * n..(a + 1) * n],
                        &e1[c + 1 + a * n..(a + 1) * n],
                    );
                    let (first, rest) = acc[c - a..].split_first_mut().unwrap();
                    *first += g[0] * (wca * ec[0] + eca * wc[0]);
                    let mut s = *first;
                    for (((((acc, &g), &wcb), &ecb), &wra), &era) in rest
                        .iter_mut()
                        .zip(&g[1..])
                        .zip(&wc[1..])
                        .zip(&ec[1..])
                        .zip(wa)
                        .zip(ea)
                    {
                        *acc += g * (wca * ecb + eca * wcb);
                        s += g * (wra * ecb + era * wcb);
                    }
                    *first = s;
                }
            })
        };
        // Overlap memory-bound Γ with compute-bound 5-GEMM batch:
        // V H, W H, K V, C H, W F1.
        use sdpx_arithmetic::inner_parallel as ip;
        let grant = (ip::active(), ip::paired(), crate::algebra::split_hint());
        let products = || {
            let _gate = ip::Guard::enter_levels(grant.0, grant.1);
            crate::algebra::with_split_hint(grant.2, || {
                gemm_jobs(
                    n,
                    &mut [
                        (false, false, v, h, &mut *m1),
                        (false, false, w, h, &mut *m2),
                        (false, false, k, v, &mut *m3),
                        (false, false, cm, h, &mut *m4),
                        (false, false, w, f1, &mut *m5),
                    ],
                )
            })
        };
        join_if(grant.1, gamma, products);
        let (gam, m1, m2, m3, m4, m5): (&[T], &[T], &[T], &[T], &[T], &[T]) =
            (gam, m1, m2, m3, m4, m5);
        move |i: usize, j: usize| {
            let (ij, ji) = (i + j * n, j + i * n);
            let (li, lj, gi, gj) = (lam[i], lam[j], g[i], g[j]);
            let gij = if i < j { gam[ji] } else { gam[ij] };
            let dj = d1[ij] * half * (m2[ij] + m2[ji]);
            let dhq =
                -half * (m3[ij] + m3[ji]) + (m4[ij] + m4[ji]) + q14 * (lj * m1[ij] + li * m1[ji])
                    - half * (li + lj) * gij
                    + half * (m5[ij] + m5[ji])
                    - half * (li + lj) * dj
                    + q14 * (gj * m2[ij] + gi * m2[ji]);
            let dkq = -half * (m1[ij] + m1[ji]) + gij + dj;
            (h[ij] + dhq, k[ij] / (li * lj) + dkq)
        }
    }

    /// Schur block S₀[H, K] in eigen-coordinates, with the T block eliminated.
    pub(super) fn schur_apply(
        &self,
        h: &[T],
        k: &[T],
        out_h: &mut [T],
        out_k: &mut [T],
        ws: &mut Vec<T>,
    ) {
        let n = self.n;
        let (nn, ef) = (n * n, self.ef());
        ws.resize(8 * nn, T::zero());
        let (e1, rest) = ws.split_at_mut(nn);
        let f1p = Out(rest[nn..].as_mut_ptr());
        pieces::<T>(e1, n, 2 * nn, |j, col| {
            let f1p = &f1p;
            for (i, e) in col.iter_mut().enumerate() {
                let (ev, fv) = ef(i, j, h[i + j * n], k[i + j * n]);
                *e = ev;
                // SAFETY: column `j` of `F1` belongs to this item alone.
                unsafe { *f1p.0.add(i + j * n) = fv };
            }
        });
        let entry = self.schur_terms(h, k, ws);
        let (ohp, okp) = (Out(out_h.as_mut_ptr()), Out(out_k.as_mut_ptr()));
        items::<T>(n, 15 * nn, |j| {
            let (ohp, okp) = (&ohp, &okp);
            for i in j..n {
                let (a, b) = entry(i, j);
                // SAFETY: `(i, j)` and `(j, i)` (`i >= j`) belong to item `j` alone.
                unsafe {
                    (*ohp.0.add(i + j * n), *ohp.0.add(j + i * n)) = (a, a);
                    (*okp.0.add(i + j * n), *okp.0.add(j + i * n)) = (b, b);
                }
            }
        });
    }

    /// `S₀ p` for `svec` `p` (both halves) into `sp`, through `n×n` scratch `h`,
    /// `k`: the conjugate gradients' product. Fuses `smat`+`E1`/`F1` and lower-triangle `svec`.
    fn s0_mul(&self, p: &[T], sp: &mut [T], (h, k): (&mut [T], &mut [T]), ws: &mut Vec<T>) {
        let n = self.n;
        let (m, nn) = (n * (n + 1) / 2, n * n);
        let r = T::FRAC_1_SQRT_2();
        ws.resize(8 * nn, T::zero());
        let ef = self.ef();
        let (ph, pk) = p.split_at(m);
        let (hp, kp, wp) = (
            Out(h.as_mut_ptr()),
            Out(k.as_mut_ptr()),
            Out(ws.as_mut_ptr()),
        );
        items::<T>(n, 4 * nn, |j| {
            let (hp, kp, wp) = (&hp, &kp, &wp);
            for i in 0..n {
                let t = if i < j { tri(i, j) } else { tri(j, i) };
                let (hv, kv) = if i == j {
                    (ph[t], pk[t])
                } else {
                    (ph[t] * r, pk[t] * r)
                };
                let (e, f) = ef(i, j, hv, kv);
                let ij = i + j * n;
                // SAFETY: column `j` of `H`, `K`, `E1`, `F1` belongs to item `j` alone.
                unsafe {
                    (*hp.0.add(ij), *kp.0.add(ij)) = (hv, kv);
                    (*wp.0.add(ij), *wp.0.add(2 * nn + ij)) = (e, f);
                }
            }
        });
        let entry = self.schur_terms(h, k, ws);
        let base = Out(sp.as_mut_ptr());
        items::<T>(n, 15 * nn, |j| {
            let base = &base;
            for i in j..n {
                let (a, b) = entry(i, j);
                let (a, b) = if i == j {
                    (a, b)
                } else {
                    ((a + a) * r, (b + b) * r)
                };
                // SAFETY: entries `tri(j, ·)` of both halves belong to item `j` alone.
                unsafe { (*base.0.add(tri(j, i)), *base.0.add(m + tri(j, i))) = (a, b) };
            }
        });
    }

    /// Direct O(n) evaluation of one unit column of S₀ into `column` (pre-zeroed,
    /// length `2m`). When `lower_only` is true, evaluates ONLY the lower triangle
    /// (`row >= col`), skipping the entire H-block on K-columns (~2× faster).
    fn schur_unit_column(
        &self,
        is_h: bool,
        (p, q): (usize, usize),
        column: &mut [T],
        lower_only: bool,
    ) {
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let col_idx = tri(p, q);
        let (lam, g, d1, w, d2) = (&self.lam, &self.g, &self.d1, &self.w, &self.d2);
        let (v, cm) = self.vaa.split_at(nn);
        let (half, q14): (T, T) = ((0.5).as_T(), (0.25).as_T());
        let r = T::FRAC_1_SQRT_2();
        let u = if p == q { T::one() } else { r };
        let e1_pq = if is_h {
            -half * (lam[p] + lam[q]) * u
        } else {
            u
        };
        let f1_pq = if is_h || !lower_only {
            d1[p + q * n] * e1_pq
        } else {
            T::zero()
        };

        #[inline]
        fn xs<T: FloatT>(x: &[T], n: usize, p: usize, q: usize, s_val: T, i: usize, j: usize) -> T {
            if p == q {
                if j == p {
                    x[i + p * n] * s_val
                } else {
                    T::zero()
                }
            } else if j == q {
                x[i + p * n] * s_val
            } else if j == p {
                x[i + q * n] * s_val
            } else {
                T::zero()
            }
        }

        let mut eval = |i: usize, j: usize| {
            let idx = tri(i, j);
            if lower_only && !is_h && idx < col_idx {
                return;
            }
            let (li, lj) = (lam[i], lam[j]);
            let gam = if p == q {
                let mut t = T::zero();
                if j == p {
                    t += w[i + p * n] * e1_pq;
                }
                if i == p {
                    t += e1_pq * w[p + j * n];
                }
                d2_at(d2, n, p, i, j) * t
            } else {
                let mut tp = T::zero();
                if j == q {
                    tp += w[i + p * n] * e1_pq;
                }
                if i == q {
                    tp += e1_pq * w[p + j * n];
                }
                let mut tq = T::zero();
                if j == p {
                    tq += w[i + q * n] * e1_pq;
                }
                if i == p {
                    tq += e1_pq * w[q + j * n];
                }
                d2_at(d2, n, p, i, j) * tp + d2_at(d2, n, q, i, j) * tq
            };
            if !is_h && lower_only {
                let k_self = if i == p && j == q {
                    u / (li * lj)
                } else {
                    T::zero()
                };
                let out_k = k_self + gam;
                column[m + idx] = if i == j { out_k } else { (out_k + out_k) * r };
                return;
            }
            let write_h = !lower_only || (is_h && idx >= col_idx);
            let (out_h, out_k) = if is_h {
                let m1_ij = xs(v, n, p, q, u, i, j);
                let m1_ji = xs(v, n, p, q, u, j, i);
                let m2_ij = xs(w, n, p, q, u, i, j);
                let m2_ji = xs(w, n, p, q, u, j, i);
                let dj = d1[i + j * n] * half * (m2_ij + m2_ji);
                let dkq = -half * (m1_ij + m1_ji) + gam + dj;
                let out_h = if write_h {
                    let (gi, gj) = (g[i], g[j]);
                    let m5_sum = xs(w, n, p, q, f1_pq, i, j) + xs(w, n, p, q, f1_pq, j, i);
                    let m4_sum = xs(cm, n, p, q, u, i, j) + xs(cm, n, p, q, u, j, i);
                    let dhq = m4_sum + q14 * (lj * m1_ij + li * m1_ji) - half * (li + lj) * gam
                        + half * m5_sum
                        - half * (li + lj) * dj
                        + q14 * (gj * m2_ij + gi * m2_ji);
                    let h_self = if i == p && j == q { u } else { T::zero() };
                    h_self + dhq
                } else {
                    T::zero()
                };
                (out_h, dkq)
            } else {
                let m5_sum = xs(w, n, p, q, f1_pq, i, j) + xs(w, n, p, q, f1_pq, j, i);
                let m3_sum = xs(v, n, p, q, u, j, i) + xs(v, n, p, q, u, i, j);
                let out_h = -half * m3_sum - half * (li + lj) * gam + half * m5_sum;
                let k_self = if i == p && j == q {
                    u / (li * lj)
                } else {
                    T::zero()
                };
                (out_h, k_self + gam)
            };
            if i == j {
                if write_h {
                    column[idx] = out_h;
                }
                column[m + idx] = out_k;
            } else {
                if write_h {
                    column[idx] = (out_h + out_h) * r;
                }
                column[m + idx] = (out_k + out_k) * r;
            }
        };

        // Visit every distinct upper-triangle (i, j) with i <= j touching {p, q}.
        if lower_only && !is_h {
            if p == q {
                eval(p, p);
                for j in p + 1..n {
                    eval(p, j);
                }
            } else {
                for j in q..n {
                    eval(p, j);
                }
                for i in p + 1..=q {
                    eval(i, q);
                }
                for j in q + 1..n {
                    eval(q, j);
                }
            }
        } else {
            for i in 0..=p {
                eval(i, p);
            }
            for j in p + 1..n {
                eval(p, j);
            }
            if p != q {
                for i in 0..=q {
                    if i != p {
                        eval(i, q);
                    }
                }
                for j in q + 1..n {
                    eval(q, j);
                }
            }
        }
    }

    /// Hessian product ∇²f(s)[d] (svec in, svec out).
    pub(crate) fn hess_prod(&mut self, d: &[T], out: &mut [T]) {
        self.ensure_d2();
        self.hess_prod_ready(d, out);
    }

    /// [`Self::hess_prod`] once g⁽²⁾ is built.
    pub(crate) fn hess_prod_ready(&self, d: &[T], out: &mut [T]) {
        debug_assert!(self.n == 0 || !self.d2.is_empty());
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let mut mats = vec![T::zero(); 3 * nn];
        let mut tmp = vec![T::zero(); 3 * nn];
        let mut x = vec![T::zero(); 3 * nn];
        // If only T varies, DD[H,K] and S₀[H,K] vanish exactly. The pullback
        // through DDᵀ below still contributes to both X and Y.
        let t_only = d[m..].iter().all(|&v| v == T::zero());
        let len = if t_only { nn } else { 3 * nn };
        for (dp, xp) in d.chunks_exact(m).zip(x[..len].chunks_exact_mut(nn)) {
            smat(n, dp, xp);
        }
        congruences(
            n,
            &self.q,
            &x[..len],
            true,
            &mut tmp[..len],
            &mut mats[..len],
        );
        let (s, hk) = mats.split_at_mut(nn);
        // outputs (R, S₀h − DDᵀR) stacked in `x`
        let (r, ohk) = x.split_at_mut(nn);
        let (oh, ok) = ohk.split_at_mut(nn);
        if !t_only {
            let (h, k) = hk.split_at(nn);
            self.schur_apply(h, k, oh, ok, &mut Vec::new());
            for ij in 0..nn {
                s[ij] -= self.c[ij] * h[ij] + self.d1[ij] * k[ij];
            }
        } else {
            oh.fill(T::zero());
            ok.fill(T::zero());
        }
        // R = W(S − DD[H,K])W
        congruence(n, &self.w, s, false, &mut tmp[..nn], r);
        for ij in 0..nn {
            oh[ij] -= self.c[ij] * r[ij];
            ok[ij] -= self.d1[ij] * r[ij];
        }
        congruences(n, &self.q, &x, false, &mut tmp, &mut mats);
        for (part, mat) in mats.chunks_exact(nn).enumerate() {
            svec(n, mat, &mut out[part * m..(part + 1) * m]);
        }
    }

    /// S₀⁻¹ (column-major, size 2m) in eigen svec coordinates.
    #[cfg(test)]
    pub(crate) fn schur_inverse(&mut self) -> Option<Vec<T>> {
        let m2 = self.n * (self.n + 1);
        let l = self.schur_factor()?;
        let timer = crate::receipt::start();
        let s0i = l.inverse(m2);
        crate::receipt::finish("ore.schur_inverse", timer);
        s0i
    }

    /// Cholesky factor of S₀, with its eigen-coordinate ordering.
    pub(crate) fn schur_factor(&mut self) -> Option<SchurFactor<T>> {
        let order = spectral_order::<T>(self.n);
        let mut lower = self.schur_matrix(&order);
        let timer = crate::receipt::start();
        let ok = if order.is_empty() {
            schur_cholesky(2 * triangular_number(self.n), &mut lower)
        } else {
            spectral_cholesky(self.n, &mut lower)
        };
        crate::receipt::finish("ore.schur_cholesky", timer);
        ok.then_some(SchurFactor {
            lower: lower.into(),
            order,
        })
    }

    /// The limit cone embeds this submatrix in natural svec order.
    pub(super) fn schur_matrix_lower(&mut self) -> Vec<T> {
        self.schur_matrix(&[])
    }

    fn schur_matrix(&mut self, order: &[usize]) -> Vec<T> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        self.ensure_d2();
        let m = n * (n + 1) / 2;
        let m2 = 2 * m;
        let mut s0 = zeros::<T>(m2 * m2);
        let pairs: Vec<(usize, usize)> =
            (0..n).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
        let this = &*self;
        pieces::<T>(&mut s0, n * m2, 16 * m2 * n, |piece, cols| {
            let mut tmp = zeros::<T>(order.len());
            for (c, column) in cols.chunks_exact_mut(m2).enumerate() {
                let j = piece * n + c;
                let col = if order.is_empty() { j } else { order[j] };
                this.schur_unit_column(col < m, pairs[col % m], column, true);
                if !order.is_empty() {
                    tmp.copy_from_slice(column);
                    for (i, &src) in order.iter().enumerate() {
                        column[i] = tmp[src];
                    }
                }
            }
        });
        // Evaluate each coefficient in its original orientation. Reordering
        // moves some entries above the diagonal. Their transposed slots are
        // still zero, so restore them without a second dense matrix.
        for (j, &src) in order.iter().enumerate() {
            for i in j + 1..m2 {
                if order[i] < src {
                    s0[i + j * m2] = s0[j + i * m2];
                }
            }
        }
        s0
    }

    /// ⟨z, (∇²f)⁻¹z⟩ = t + vᵀS₀⁻¹v with t = tr(ẐR̂ẐR̂) = ‖LzᵀR̂Lz‖²,
    /// R̂ = PᵀZ_TP and v = svec(Û + c∘R̂, V̂ + g⁽¹⁾∘R̂). Returns (t, v) and
    /// the diagonal of B = diag(1, λᵢλⱼ) ⪰ S₀⁻¹ (exact on the central path).
    fn dual_parts(&self, z: &[T]) -> (T, Vec<T>, Vec<T>) {
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let mut x = vec![T::zero(); nn];
        let mut tmp = vec![T::zero(); nn];
        let mut hat = vec![T::zero(); 3 * nn];
        for part in 0..3 {
            smat(n, &z[part * m..(part + 1) * m], &mut x);
            congruence(
                n,
                &self.p,
                &x,
                true,
                &mut tmp,
                &mut hat[part * nn..(part + 1) * nn],
            );
        }
        let (r, rest) = hat.split_at_mut(nn);
        let (u, v) = rest.split_at_mut(nn);
        congruence(n, &self.lz, r, true, &mut tmp, &mut x);
        let t = x.iter().fold(T::zero(), |a, &t| a + t * t);
        for ij in 0..nn {
            u[ij] += self.c[ij] * r[ij];
            v[ij] += self.d1[ij] * r[ij];
        }
        let mut w = vec![T::zero(); 2 * m];
        svec(n, u, &mut w[..m]);
        svec(n, v, &mut w[m..]);
        let mut b = vec![T::one(); 2 * m];
        for j in 0..n {
            for i in 0..=j {
                b[m + tri(i, j)] = self.lam[i] * self.lam[j];
            }
        }
        (t, w, b)
    }

    /// ⟨z, (∇²f)⁻¹z⟩ (`exact`, through S₀'s factor) or its upper bound with
    /// B in place of S₀⁻¹ (`dual_parts`).
    #[cfg(test)]
    pub(crate) fn dual_form(&mut self, z: &[T], exact: bool) -> Option<T> {
        let (t, w, b) = self.dual_parts(z);
        if exact {
            Some(t + self.schur_norm(w)?)
        } else {
            Some(w.iter().zip(&b).fold(t, |a, (&w, &b)| a + b * w * w))
        }
    }

    /// wᵀS₀⁻¹w = ‖L₀⁻¹w‖² by forward substitution (S₀'s factor built once
    /// per oracle).
    fn schur_norm(&mut self, w: Vec<T>) -> Option<T> {
        if self.s0l.is_none() {
            self.s0l = Some(self.schur_factor());
        }
        let l = self.s0l.as_ref().unwrap().as_ref()?;
        let rhs = if l.order.is_empty() {
            w
        } else {
            l.order.iter().map(|&i| w[i]).collect()
        };
        Some(cholesky_norm(rhs.len(), &l.lower, rhs))
    }

    /// `ok(⟨z, (∇²f)⁻¹z⟩)` for a monotone `ok` (true below a limit), decided
    /// as the exact form would be. For any x and r = v − S₀x,
    /// vᵀS₀⁻¹v = 2vᵀx − xᵀS₀x + rᵀS₀⁻¹r with 0 ≤ rᵀS₀⁻¹r ≤ rᵀBr. Conjugate
    /// gradients on S₀ narrow these bounds, two O(n³) S₀ products per step
    /// (one recomputes the residual for the bounds). The first step takes B,
    /// which decides points near the central path (one_L12 at 128 bits, first
    /// iterations: 20 of 27 tests). Otherwise CG starts over, preconditioned
    /// by the current iterate's S₀⁻¹ via its Cholesky factor `s0l` (at
    /// eigenbasis `p0`, from `update_scaling`), which fits the trial points
    /// of its step: N = QᵀP₀ carries covectors to P₀'s coordinates (NᵀMN)
    /// and the product back (NMNᵀ).
    /// S₀'s O(n⁶) factor decides only what about as many steps as it costs
    /// leave open. That budget is halved `cg` times: the caller counts tests
    /// CG left open since it last decided one (`cg` += 1, or 0 on a decision).
    pub(crate) fn dual_ok(
        &mut self,
        z: &[T],
        ok: impl Fn(T) -> bool,
        cg: &mut u32,
        (p0, s0l): (&[T], &SchurFactor<T>),
    ) -> bool {
        let (t, w, b) = self.dual_parts(z);
        let upper = w.iter().zip(&b).fold(t, |a, (&w, &b)| a + b * w * w);
        if ok(upper) {
            return true;
        }
        let n = self.n;
        let m = n * (n + 1) / 2;
        let nn = n * n;
        let m2 = w.len();
        // For binary64, LAPACK factors small S₀ (`n < 20`, `2m < 420`) faster
        // than CG, whereas at `n >= 20` (`2m >= 420`) a few preconditioned CG
        // steps (`dtrsv` + stacked `4n×n×n` GEMM) avoid the O(n⁶) factorization.
        let budget = if !T::IS_MPFR {
            if n >= 20 && !s0l.lower.is_empty() {
                ((m2.pow(3) / 120) / (26 * n.pow(3) + m2 * m2))
                    .clamp(2, 8)
                    .checked_shr(*cg)
                    .unwrap_or(0)
            } else {
                0
            }
        } else {
            let per = if m2 > BASE { 28 } else { 6 };
            ((m2.pow(3) / per + 24 * m2 * n * n) / (26 * n.pow(3) + m2 * m2))
                .max(1)
                .checked_shr(*cg)
                .unwrap_or(0)
        };
        // the exact form is t + q with q ≥ 0
        if !ok(t) {
            return false;
        }
        // On diagonal directions H = diag(h), K = Λ diag(k), the scalar
        // perspective contributes Wᵢᵢ(hᵢ − kᵢ)² to hᵢ² + kᵢ². Inverting
        // each 2-by-2 restriction in its sum and difference coordinates
        // gives a lower bound on the full inverse quadratic form.
        let half: T = (0.5).as_T();
        let mut lower = t;
        for (i, &lambda) in self.lam.iter().enumerate() {
            let j = tri(i, i);
            let sum = lambda.mul_add(w[m + j], w[j]);
            let difference = half * (-lambda).mul_add(w[m + j], w[j]);
            lower += (half * sum) * sum + (difference / (half + self.w[i * (n + 1)])) * difference;
        }
        // Leave a rounding margin for both squares per coordinate.
        let guard: T = (2 * n + 8).as_T();
        let guarded = lower - lower * (guard * T::epsilon());
        if guarded < lower && !ok(guarded) {
            return false;
        }
        if s0l.lower.is_empty() {
            return self.dual_ok_free(t, &w, &b, ok);
        }
        if budget == 0 || self.s0l.is_some() {
            return self.schur_norm(w).is_some_and(|q| ok(t + q));
        }
        self.ensure_d2();
        struct DualOkScratch<T> {
            nm: Vec<T>,
            a: Vec<T>,
            tmp: Vec<T>,
            c: Vec<T>,
            v: Vec<T>,
            x: Vec<T>,
            r: Vec<T>,
            br: Vec<T>,
            p: Vec<T>,
            sp: Vec<T>,
            sx: Vec<T>,
            h: Vec<T>,
            k: Vec<T>,
            ws: Vec<T>,
        }
        impl<T> Default for DualOkScratch<T> {
            fn default() -> Self {
                Self {
                    nm: Vec::new(),
                    a: Vec::new(),
                    tmp: Vec::new(),
                    c: Vec::new(),
                    v: Vec::new(),
                    x: Vec::new(),
                    r: Vec::new(),
                    br: Vec::new(),
                    p: Vec::new(),
                    sp: Vec::new(),
                    sx: Vec::new(),
                    h: Vec::new(),
                    k: Vec::new(),
                    ws: Vec::new(),
                }
            }
        }
        let cg_decision = crate::algebra::scratch::with_scratch(|sc: &mut DualOkScratch<T>| {
            let DualOkScratch {
                nm,
                a,
                tmp,
                c,
                v,
                x,
                r,
                br,
                p,
                sp,
                sx,
                h,
                k,
                ws,
            } = sc;
            nm.resize(nn, T::zero());
            a.resize(nn, T::zero());
            tmp.resize(nn, T::zero());
            c.resize(nn, T::zero());
            v.resize(m2, T::zero());
            x.clear();
            x.resize(m2, T::zero());
            r.clear();
            r.extend_from_slice(&w);
            br.clear();
            br.extend(r.iter().zip(&b).map(|(&ri, &bi)| ri * bi));
            p.clear();
            p.extend_from_slice(br);
            sp.resize(m2, T::zero());
            sx.clear();
            sx.resize(m2, T::zero());
            h.resize(nn, T::zero());
            k.resize(nn, T::zero());

            gemm(true, false, n, &self.q, p0, nm);
            let mut pre = |r_in: &[T], out: &mut [T]| {
                for part in 0..2 {
                    smat(n, &r_in[part * m..(part + 1) * m], a);
                    congruence(n, nm, a, true, tmp, c);
                    svec(n, c, &mut v[part * m..(part + 1) * m]);
                }
                s0l.transform(v, out, cholesky_solve);
                for part in 0..2 {
                    smat(n, &out[part * m..(part + 1) * m], a);
                    congruence(n, nm, a, false, tmp, c);
                    svec(n, c, &mut out[part * m..(part + 1) * m]);
                }
            };
            let mut rho = r.dot(br);
            for step in 0..budget {
                self.s0_mul(p, sp, (h, k), ws);
                let psp = p.dot(sp);
                if !(psp > T::zero()) {
                    break;
                }
                let alpha = rho / psp;
                x.axpby(alpha, p, T::one());
                // Track sx ≈ S₀x incrementally; only run exact `s0_mul(&x)`
                // to certify when the tentative bracket triggers accept/reject.
                sx.axpby(alpha, sp, T::one());
                r.waxpby(T::one(), &w, -T::one(), sx);
                let wx = w.dot(x);
                let low_est = t + wx + wx - x.dot(sx);
                let upper_est = r
                    .iter()
                    .zip(&b)
                    .fold(low_est, |acc, (&ri, &bi)| acc + bi * ri * ri);
                if ok(upper_est) || !ok(low_est) {
                    // Certify with exact r = w − S₀x (skip on step 0 where x = αp => S₀x = α·sp).
                    if step > 0 {
                        self.s0_mul(x, sx, (h, k), ws);
                        r.waxpby(T::one(), &w, -T::one(), sx);
                    }
                    let low = t + wx + wx - x.dot(sx);
                    let upper = r
                        .iter()
                        .zip(&b)
                        .fold(low, |acc, (&ri, &bi)| acc + bi * ri * ri);
                    if ok(upper) {
                        return Some(true);
                    }
                    if !ok(low) {
                        return Some(false);
                    }
                }
                if step == 0 {
                    // B's step left it open: CG starts over on the transported S₀⁻¹
                    x.fill(T::zero());
                    sx.fill(T::zero());
                    r.copy_from(&w);
                }
                pre(r, br);
                let rho1 = r.dot(br);
                let beta = if step == 0 { T::zero() } else { rho1 / rho };
                rho = rho1;
                for i in 0..m2 {
                    p[i] = br[i] + beta * p[i];
                }
            }
            None
        });
        if let Some(decision) = cg_decision {
            *cg = 0;
            return decision;
        }
        *cg += 1;
        self.schur_norm(w).is_some_and(|q| ok(t + q))
    }

    /// Matrix-free inverse norm test. MPFR uses the dual minimum and
    /// verifies the bounds directly. The fallback and binary64 use CG
    /// on S₀ preconditioned by B, with Gauss and Gauss–Radau bounds
    /// (Meurant & Tichý, CGQ). S₀ ⪰ B⁻¹ fixes the prescribed node at 1.
    fn dual_ok_free(&mut self, t: T, w: &[T], b: &[T], ok: impl Fn(T) -> bool) -> bool {
        if T::IS_MPFR {
            self.ensure_d2();
            if let Some(answer) = matrix_free::Curvature::new(self).test(t, w, b, &ok) {
                return answer;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::algebra::has_avx2_fma() {
            // SAFETY: CPU supports AVX2 and FMA.
            return unsafe { self.cg_fma(t, w, b, ok) };
        }
        self.cg(t, w, b, ok)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    unsafe fn cg_fma(&mut self, t: T, w: &[T], b: &[T], ok: impl Fn(T) -> bool) -> bool {
        self.cg(t, w, b, ok)
    }

    /// [`Self::dual_ok_free`]'s conjugate gradients.
    #[inline(always)]
    fn cg(&mut self, t: T, w: &[T], b: &[T], ok: impl Fn(T) -> bool) -> bool {
        self.ensure_d2();
        let (n, m2) = (self.n, w.len());
        let nn = n * n;
        let mut r = w.to_vec();
        let mut z: Vec<T> = r.iter().zip(b).map(|(&r, &b)| r * b).collect();
        let mut p = z.clone();
        let mut sp = vec![T::zero(); m2];
        let (mut h, mut k) = (vec![T::zero(); nn], vec![T::zero(); nn]);
        let mut ws = Vec::new();
        let mut rho = chain(&r, &z);
        let (mut low, mut radau) = (t, T::one());
        for _ in 0..CG_STEPS {
            self.s0_mul(&p, &mut sp, (&mut h, &mut k), &mut ws);
            let psp = chain(&p, &sp);
            if !(psp > T::zero()) {
                break;
            }
            let gamma = rho / psp;
            low += gamma * rho;
            let mut rho1 = T::zero();
            for (((r, z), &s), &b) in r.iter_mut().zip(z.iter_mut()).zip(&sp).zip(b) {
                *r = -gamma * s + *r;
                *z = *r * b;
                rho1 = r.mul_add(*z, rho1);
            }
            let delta = rho1 / rho;
            let d = (radau - gamma).max(T::zero());
            radau = d / (d + delta);
            if ok(low + radau * rho1) {
                return true;
            }
            if !ok(low) {
                return false;
            }
            for (p, &z) in p.iter_mut().zip(&z) {
                *p = z + delta * *p;
            }
            rho = rho1;
        }
        false
    }
}

/// Scalar central point refined by Newton's method at the working precision.
pub(super) fn central_point<T: FloatT>() -> [T; 3] {
    let mut p: [T; 3] = [CENTRAL[0].as_T(), CENTRAL[1].as_T(), CENTRAL[2].as_T()];
    for _ in 0..12 {
        let [t, x, y] = p;
        let r = (x / y).ln();
        let zeta = t - x * r;
        let one = T::one();
        let f = [
            t - zeta.recip(),
            x - x.recip() + (r + one) / zeta,
            y - y.recip() - x / (y * zeta),
        ];
        // dζ = dt − (r+1)dx + (x/y)dy, dr = dx/x − dy/y
        let dz = [one, -(r + one), x / y];
        let dr = [T::zero(), x.recip(), -y.recip()];
        let z2 = zeta * zeta;
        let mut jac = [[T::zero(); 3]; 3];
        for c in 0..3 {
            let id = |row: usize| if row == c { one } else { T::zero() };
            jac[0][c] = id(0) + dz[c] / z2;
            jac[1][c] = id(1) * (one + (x * x).recip()) + dr[c] / zeta - (r + one) * dz[c] / z2;
            let dx = id(1);
            let dy = id(2);
            jac[2][c] = dy * (one + (y * y).recip())
                - (dx / (y * zeta) - x * dy / (y * y * zeta) - x * dz[c] / (y * z2));
        }
        let step = solve3(jac, f);
        let mut size = T::zero();
        for i in 0..3 {
            p[i] -= step[i];
            size = size.max(step[i].abs());
        }
        if size <= T::epsilon() {
            break;
        }
    }
    p
}

fn solve3<T: FloatT>(mut a: [[T; 3]; 3], mut b: [T; 3]) -> [T; 3] {
    for c in 0..3 {
        let piv = (c..3)
            .max_by(|&i, &j| {
                a[i][c]
                    .abs()
                    .partial_cmp(&a[j][c].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..3 {
            let f = a[r][c] / a[c][c];
            for k in c..3 {
                let v = a[c][k];
                a[r][k] -= f * v;
            }
            let v = b[c];
            b[r] -= f * v;
        }
    }
    let mut x = [T::zero(); 3];
    for r in (0..3).rev() {
        let mut v = b[r];
        for k in r + 1..3 {
            v -= a[r][k] * x[k];
        }
        x[r] = v / a[r][r];
    }
    x
}

impl<T: FloatT> OreOracle<T> for Oracle<T> {
    fn ensure_second_order(&mut self) {
        self.ensure_d2();
    }
    fn hess_prod(&mut self, d: &[T], out: &mut [T]) {
        Oracle::hess_prod(self, d, out);
    }
    #[cfg(test)]
    fn gradient(&self, out: &mut [T]) {
        Oracle::gradient(self, out);
    }
}

/// The cone's change of KKT row coordinates. With 𝒫[M] = PMPᵀ,
/// (μ∇²f)⁻¹ = N·D·Nᵀ, N = 𝒫·[I DD; 0 I], D = diag(Ẑ⊗Ẑ, S₀⁻¹)/μ. Forming
/// N·D·Nᵀ explicitly adds D's T-block (O(μ²) on the boundary) to O(1)
/// terms, so it is lost once μ² falls below the rounding unit. The augmented
/// KKT instead takes the cone's rows as N⁻¹A with −D on its diagonal and
/// maps the solution back by N⁻ᵀ.
#[derive(Clone, Default)]
pub(crate) struct OpRelEntropyRows<T> {
    n: usize,
    q: Vec<T>,
    /// Shared RNS residue cache for `q` across all threads during one iteration.
    q_cache: ResidueCache,
    /// DD in svec form: the X (c) and Y (g⁽¹⁾) coefficients
    dc: Vec<T>,
    dk: Vec<T>,
}

impl<T: FloatT> OpRelEntropyRows<T> {
    fn parts(&self, b: &[T], v: &mut [T], left_t: bool) {
        congruence_parts(self.n, b, v, left_t);
    }

    /// v ← N⁻¹v
    pub(crate) fn to_eigen(&self, v: &mut [T]) {
        self.parts(&self.q, v, true);
        self.minus_dd(v);
    }

    /// [`Self::to_eigen`] of a v that is zero outside the sorted rows `nz`.
    /// Each part's congruence runs over the indices its entries touch: for
    /// sparse binary64 blocks (`2*r < n`) uses rank-`r` BLAS-3 `dgemm`; for
    /// wide precision reuses `self.q_cache` across all columns when dense.
    pub(crate) fn to_eigen_sparse(&self, v: &mut [T], nz: &[usize]) {
        let m = self.dc.len();
        let n = self.n;
        if !T::IS_MPFR {
            let nn = n * n;
            crate::algebra::scratch::with_scratch(
                |(x, tmp, out): &mut (Vec<T>, Vec<T>, Vec<T>)| {
                    x.resize(nn, T::zero());
                    tmp.resize(nn, T::zero());
                    out.resize(nn, T::zero());
                    for (p, part) in v.chunks_exact_mut(m).enumerate() {
                        let lo = nz.partition_point(|&k| k < p * m);
                        let hi = nz.partition_point(|&k| k < (p + 1) * m);
                        if lo < hi {
                            if n >= 8 && (hi - lo) * 4 < m {
                                congruence_sparse(n, &self.q, None, &nz[lo..hi], p * m, part);
                            } else {
                                smat(n, part, &mut x[..nn]);
                                congruence(
                                    n,
                                    &self.q,
                                    &x[..nn],
                                    true,
                                    &mut tmp[..nn],
                                    &mut out[..nn],
                                );
                                svec(n, &out[..nn], part);
                            }
                        }
                    }
                },
            );
            self.minus_dd(v);
            return;
        }
        let mut q_cache = self.q_cache.clone();
        for (p, part) in v.chunks_exact_mut(m).enumerate() {
            let lo = nz.partition_point(|&k| k < p * m);
            let hi = nz.partition_point(|&k| k < (p + 1) * m);
            if lo < hi {
                congruence_sparse(n, &self.q, Some(&mut q_cache), &nz[lo..hi], p * m, part);
            }
        }
        self.minus_dd(v);
    }

    /// The T rows' −DD·(X, Y) term of N⁻¹.
    fn minus_dd(&self, v: &mut [T]) {
        let m = self.dc.len();
        let (t, xy) = v.split_at_mut(m);
        let (x, y) = xy.split_at(m);
        for i in 0..m {
            t[i] -= self.dc[i] * x[i] + self.dk[i] * y[i];
        }
    }

    /// `v ← N⁻ᵀv`, reusing an optional `ResidueCache` on `Q`.
    pub(crate) fn from_eigen_cached(
        &self,
        v: &mut [T],
        q_cache: Option<&mut ResidueCache>,
    ) {
        let m = self.dc.len();
        let (t, xy) = v.split_at_mut(m);
        let (x, y) = xy.split_at_mut(m);
        for i in 0..m {
            x[i] -= self.dc[i] * t[i];
            y[i] -= self.dk[i] * t[i];
        }
        congruence_parts_cached(self.n, &self.q, v, false, q_cache);
    }

    /// v ← N⁻ᵀv
    pub(crate) fn from_eigen(&self, v: &mut [T]) {
        let mut q_cache = self.q_cache.clone();
        self.from_eigen_cached(v, Some(&mut q_cache));
    }
}

/// Each of the three svec parts of v ← BᵀMB (`left_t`) or BMBᵀ.
fn congruence_parts<T: FloatT>(n: usize, b: &[T], v: &mut [T], left_t: bool) {
    congruence_parts_cached(n, b, v, left_t, None);
}

fn congruence_parts_cached<T: FloatT>(
    n: usize,
    b: &[T],
    v: &mut [T],
    left_t: bool,
    cache: Option<&mut ResidueCache>,
) {
    let m = n * (n + 1) / 2;
    let nn = n * n;
    if !T::IS_MPFR && n >= 64 {
        let mut x = vec![T::zero(); 3 * nn];
        let mut tmp = vec![T::zero(); 3 * nn];
        let mut out = vec![T::zero(); 3 * nn];
        for (part, xp) in v.chunks_exact(m).zip(x.chunks_exact_mut(nn)) {
            smat(n, part, xp);
        }
        congruences(n, b, &x, left_t, &mut tmp, &mut out);
        for (part, op) in v.chunks_exact_mut(m).zip(out.chunks_exact(nn)) {
            svec(n, op, part);
        }
        return;
    }
    crate::algebra::scratch::with_scratch(|(x, tmp, out): &mut (Vec<T>, Vec<T>, Vec<T>)| {
        x.resize(nn, T::zero());
        tmp.resize(nn, T::zero());
        out.resize(nn, T::zero());
        let mut local_cache = ResidueCache::default();
        let b_cache = cache.unwrap_or(&mut local_cache);
        for part in v.chunks_exact_mut(m) {
            smat(n, part, &mut x[..nn]);
            congruence_cached(
                n,
                b,
                &x[..nn],
                left_t,
                &mut tmp[..nn],
                &mut out[..nn],
                Some(b_cache),
            );
            svec(n, &out[..nn], part);
        }
    });
}

/// One part's `v ← BᵀMB` (as [`congruence_parts`]) for an M whose nonzeros
/// lie at the sorted svec indices `nz` (offset by `base`). M·B vanishes
/// outside the rows R those entries touch, so both products sum over R.
pub(super) fn congruence_sparse<T: FloatT>(
    n: usize,
    b: &[T],
    mut b_cache: Option<&mut ResidueCache>,
    nz: &[usize],
    base: usize,
    v: &mut [T],
) {
    if nz.len() == 1 {
        let k = nz[0] - base;
        let val = v[k];
        let (p, q) = upper_triangular_index_to_coord(k);
        let sqrt2 = T::SQRT_2();
        let mut idx = 0;
        if p == q {
            for c in 0..n {
                let bc = b[p + c * n];
                let mbc = val * bc;
                let mbc_s2 = mbc * sqrt2;
                for a in 0..c {
                    v[idx] = b[p + a * n] * mbc_s2;
                    idx += 1;
                }
                v[idx] = bc * mbc;
                idx += 1;
            }
        } else {
            let val_s2 = val * sqrt2;
            for c in 0..n {
                let bpc = b[p + c * n];
                let bqc = b[q + c * n];
                for a in 0..c {
                    let bpa = b[p + a * n];
                    let bqa = b[q + a * n];
                    let sum = if T::IS_MPFR {
                        T::dot_slices(&[bpa, bqa], &[bqc, bpc])
                    } else {
                        bpa.mul_add(bqc, bqa * bpc)
                    };
                    v[idx] = val * sum;
                    idx += 1;
                }
                v[idx] = val_s2 * (bpc * bqc);
                idx += 1;
            }
        }
        return;
    }
    #[derive(Default)]
    struct SparseIdxScratch {
        ij: Vec<(usize, usize)>,
        idx: Vec<usize>,
        at: Vec<usize>,
    }
    let s = T::FRAC_1_SQRT_2();
    crate::algebra::scratch::with_scratch(|isc: &mut SparseIdxScratch| {
        isc.ij.clear();
        isc.idx.clear();
        for &k in nz {
            let (i, j) = upper_triangular_index_to_coord(k - base);
            isc.ij.push((i, j));
            isc.idx.push(i);
            isc.idx.push(j);
        }
        isc.idx.sort_unstable();
        isc.idx.dedup();
        let r = isc.idx.len();
        isc.at.resize(n, 0);
        for (a, &i) in isc.idx.iter().enumerate() {
            isc.at[i] = a;
        }
        crate::algebra::scratch::with_scratch(
            |(x, br, tmp, out): &mut (Vec<T>, Vec<T>, Vec<T>, Vec<T>)| {
                x.resize(r * r, T::zero());
                x[..r * r].fill(T::zero());
                for (&k, &(i, j)) in nz.iter().zip(&isc.ij) {
                    let (a, c) = (isc.at[i], isc.at[j]);
                    if i == j {
                        x[a + a * r] = v[k - base];
                    } else {
                        let w = v[k - base] * s;
                        x[a + c * r] = w;
                        x[c + a * r] = w;
                    }
                }
                let dense_b = r == n;
                let b_slice: &[T] = if dense_b {
                    b
                } else {
                    br.resize(r * n, T::zero());
                    for j in 0..n {
                        let bcol = &b[j * n..(j + 1) * n];
                        let brcol = &mut br[j * r..(j + 1) * r];
                        for (a, &p) in isc.idx.iter().enumerate() {
                            brcol[a] = bcol[p];
                        }
                    }
                    &br[..r * n]
                };
                out.resize(n * n, T::zero());
                let exact = if T::IS_MPFR && n > 0 && r > 0 {
                    let ways = tasks::<T>(n * r * (n + r), usize::MAX);
                    let cache = if dense_b { b_cache.as_deref_mut() } else { None };
                    crate::algebra::with_split_hint(ways, || {
                        T::xcongruence_exact(
                            b'T',
                            n,
                            r,
                            b_slice,
                            r,
                            &x[..r * r],
                            r,
                            &mut out[..n * n],
                            true,
                            None,
                            cache,
                        )
                    })
                } else {
                    false
                };
                if exact {
                    for j in 0..n {
                        for i in 0..j {
                            out[j + i * n] = out[i + j * n];
                        }
                    }
                } else {
                    tmp.resize(r * n, T::zero());
                    product(
                        (b'N', b'N'),
                        (r, n, r),
                        (&x[..r * r], r),
                        (b_slice, r),
                        &mut tmp[..r * n],
                    ); // (M·B)[R, :]
                    product(
                        (b'T', b'N'),
                        (n, n, r),
                        (b_slice, r),
                        (&tmp[..r * n], r),
                        &mut out[..n * n],
                    ); // Bᵀ·M·B
                    symmetrize(n, &mut out[..n * n]);
                }
                svec(n, &out[..n * n], v);
            },
        );
    });
}

#[derive(Clone)]
pub struct OpRelEntropyConeData<T> {
    μ: T,
    s: Vec<T>,
    z: Vec<T>,
    /// Hs = N·D·Nᵀ (`OpRelEntropyRows`): N's parts, Ẑ, L_Z⁻¹, and L₀ (Cholesky of S₀)
    rows: OpRelEntropyRows<T>,
    p: Vec<T>,
    zh: Vec<T>,
    lzi: Vec<T>,
    lzi_cache: ResidueCache,
    s0l: SchurFactor<T>,
    s0i: LazyInverse<T>,
    work: Vec<T>,
    /// Dual tests CG left open since it last decided one or the scaling
    /// moved (`Oracle::dual_ok`).
    cg: u32,
    /// The scaling's oracle at s (g⁽²⁾ built), for the corrector's ∇²f(s).
    /// Shared via `Arc` so `copy_scaling_from` is O(1) instead of deep-cloning O(n³) tables.
    at_s: Option<std::sync::Arc<Oracle<T>>>,
    /// Cached matrix-free curvature `(lam, kernels)` built once per `update_scaling`.
    free_kernels: Option<std::sync::Arc<(Vec<T>, Vec<T>)>>,
    /// Whether the combined shift takes the third-order corrector
    /// (`CompositeCone::ore_corrector`).
    corrector: bool,
    /// The combined search's step fraction (`CompositeCone::kkt_step_length`)
    /// and the step whose exact pair it certified (0 if none).
    kkt: Option<T>,
    certified: T,
}

#[derive(Clone)]
pub struct OpRelEntropyCone<T> {
    pub n: usize,
    data: Box<OpRelEntropyConeData<T>>,
}

impl<T: FloatT> OpRelEntropyCone<T> {
    pub fn new(n: usize) -> Self {
        let d = 3 * triangular_number(n);
        Self {
            n,
            data: Box::new(OpRelEntropyConeData {
                μ: T::one(),
                s: vec![T::zero(); d],
                z: vec![T::zero(); d],
                rows: OpRelEntropyRows::default(),
                p: Vec::new(),
                zh: Vec::new(),
                lzi: Vec::new(),
                lzi_cache: ResidueCache::default(),
                s0l: SchurFactor::default(),
                s0i: LazyInverse::default(),
                work: vec![T::zero(); d],
                cg: 0,
                at_s: None,
                free_kernels: None,
                corrector: true,
                kkt: None,
                certified: T::zero(),
            }),
        }
    }

    /// Lightweight clone of scaling factors only (retains `at_s` when matrix-free,
    /// since `hess_mul` reads it directly).
    pub(crate) fn copy_scaling_from(&mut self, other: &Self) {
        self.n = other.n;
        let dst = &mut self.data;
        let src = &other.data;
        dst.μ = src.μ;
        dst.rows.clone_from(&src.rows);
        dst.p.clone_from(&src.p);
        dst.zh.clone_from(&src.zh);
        dst.lzi.clone_from(&src.lzi);
        dst.lzi_cache = src.lzi_cache.clone();
        dst.s0l.clone_from(&src.s0l);
        dst.s0i = LazyInverse::default();
        if other.matrix_free() {
            dst.at_s.clone_from(&src.at_s);
            dst.free_kernels.clone_from(&src.free_kernels);
        } else {
            dst.at_s = None;
            dst.free_kernels = None;
        }
    }

    /// Whether this cone never forms S₀ (`matrix_free`).
    pub(crate) fn matrix_free(&self) -> bool {
        matrix_free::<T>(self.n)
    }

    /// `y = Hs⁻¹ x = μ ∇²f(s) x`, from the scaling's oracle (`g⁽²⁾` built).
    pub(crate) fn hess_mul(&self, y: &mut [T], x: &[T]) {
        let oracle = self.data.at_s.as_ref().expect("scaling oracle");
        oracle.hess_prod_ready(x, y);
        let mu = self.data.μ;
        y.iter_mut().for_each(|v| *v *= mu);
    }

    /// `combined_ds_shift` of a matrix-free cone, so that the caller's
    /// `ds = s + shift` is the combined `ds` scaled by `Hs⁻¹ = μ ∇²f(s)`:
    /// `Hs⁻¹ ds = z − (σμ/μ) Hs⁻¹ s − ½(1 − σ^{1/3}) ∇³f(s)[Δs, μ Hs Δz]`.
    fn combined_ds_shift_free(&mut self, shift: &mut [T], step_s: &[T], σμ: T) {
        let n = self.n;
        self.hess_mul(shift, &self.data.s);
        let data = &mut self.data;
        ore_free_shift(
            shift,
            &data.s,
            &data.z,
            step_s,
            data.μ,
            σμ,
            data.corrector,
            data.at_s.as_mut().map(std::sync::Arc::make_mut),
            &|x| Oracle::new(n, x),
        );
    }

    pub(crate) fn set_corrector(&mut self, on: bool) {
        self.data.corrector = on;
    }

    /// Only persistent search state for a factored cone. A speculative
    /// trial must restore this hint if its starting cap changes.
    pub(super) fn trial_hint(&mut self) -> &mut u32 {
        &mut self.data.cg
    }

    /// A matrix-free cone's combined search tests exact pairs below `fraction`
    /// of its cap, so the step it certifies can be taken as is.
    pub(crate) fn set_kkt(&mut self, fraction: Option<T>) {
        self.data.kkt = fraction;
    }

    /// Return the KKT step-fraction cap configured for matrix-free ORE search,
    /// if any. Applied once across all cones in `CompositeCone::fold_step_bounds`.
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
        let n = self.n;
        let kkt = self.data.kkt;
        let αmax = if apply_kkt_fraction {
            kkt.map_or(αmax, |f| f * αmax)
        } else {
            αmax
        };
        let m2 = n * (n + 1);
        let trial_bytes = if self.matrix_free() {
            // The MPFR dual test also holds the column kernels and their
            // block preconditioner while building the trial witness.
            let cubes = if T::IS_MPFR { 4 } else { 2 };
            cubes * n.pow(3) * std::mem::size_of::<T>()
        } else {
            2 * m2 * m2 * std::mem::size_of::<T>()
        };
        let mut work = std::mem::take(&mut self.data.work);
        let mut cg = self.data.cg;
        let this = &*self;
        let res = ore_step_length(
            n,
            trial_bytes,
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
            &|w| Oracle::new(n, w),
            &|o, ws, wz, cg| this.dual_ok(o, ws, wz, cg),
        );
        self.data.work = work;
        self.data.cg = cg;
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
        let mut cg = self.data.cg;
        ore_certifies(
            dz,
            ds,
            z,
            s,
            α,
            |p| Oracle::new(self.n, p),
            |o, p, q| self.dual_ok(o, p, q, &mut cg),
        )
    }

    /// Apply the factored inverse in the eigenbasis without forming S₀⁻¹.
    pub(crate) fn hs_inv_prod(&self, y: &mut [T], x: &[T]) {
        let data = &self.data;
        let y = &mut y[..self.dim()];
        y.copy_from_slice(&x[..y.len()]);
        data.rows.to_eigen(y);
        data.s0l.apply_scaling(self.n, &data.lzi, data.μ, y);
        data.rows.from_eigen(y);
    }

    pub(crate) fn condensed_factors(&self) -> (&SchurFactor<T>, &[T], T) {
        (&self.data.s0l, &self.data.lzi, self.data.μ)
    }

    fn dim(&self) -> usize {
        3 * triangular_number(self.n)
    }

    fn nu(&self) -> T {
        (3 * self.n).as_T()
    }

    #[cfg(test)]
    fn third_order(&self, h: &[T]) -> Option<Vec<T>> {
        let n = self.n;
        ore_third_order(&self.data.s, h, |w| Oracle::new(n, w))
    }

    #[cfg(test)]
    fn third_mixed(&self, a: &[T], b: &[T]) -> Option<Vec<T>> {
        let n = self.n;
        let pts = ore_mixed_points(&self.data.s, None, a, false, &|w| Oracle::new(n, w))?;
        ore_third_mixed_at(pts, b, false)
    }

    /// y = Hs x = N·D·Nᵀx.
    pub(in crate::solver) fn hs_prod(&self, y: &mut [T], x: &[T]) {
        let n = self.n;
        let m = triangular_number(n);
        let nn = n * n;
        let data = &self.data;
        let rows = &data.rows;
        crate::algebra::scratch::with_scratch(
            |(v, a, tmp, b): &mut (Vec<T>, Vec<T>, Vec<T>, Vec<T>)| {
                v.resize(3 * m, T::zero());
                v[..3 * m].copy_from_slice(&x[..3 * m]);
                congruence_parts(n, &data.p, &mut v[..3 * m], true);
                for i in 0..m {
                    let t = v[i];
                    v[m + i] += rows.dc[i] * t;
                    v[2 * m + i] += rows.dk[i] * t;
                }
                a.resize(nn, T::zero());
                tmp.resize(nn, T::zero());
                b.resize(nn, T::zero());
                smat(n, &v[..m], &mut a[..nn]);
                congruence(n, &data.zh, &a[..nn], false, &mut tmp[..nn], &mut b[..nn]);
                let inv = data.μ.recip();
                svec(n, &b[..nn], &mut y[..m]);
                debug_assert!(
                    !data.s0l.lower.is_empty(),
                    "a matrix-free cone has no Hs product"
                );
                data.s0l
                    .transform(&mut v[m..3 * m], &mut y[m..3 * m], cholesky_solve);
                y[..3 * m].iter_mut().for_each(|t| *t *= inv);
                for i in 0..m {
                    y[i] += rows.dc[i] * y[m + i] + rows.dk[i] * y[2 * m + i];
                }
                congruence_parts(n, &data.p, &mut y[..3 * m], false);
            },
        );
    }

    /// Estimate the centering parameter in the current local metric.
    /// This is only for the affine predictor. A step actually taken by
    /// the IPM still needs the full primal and dual cone tests.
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
            self.data.at_s.as_ref()?;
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

    pub(crate) fn free_factors(&self) -> (&[T], &[T], &[T], T) {
        let (lam, kernels) = self
            .data
            .free_kernels
            .as_deref()
            .expect("matrix-free curvature kernels");
        (lam, kernels, &self.data.lzi, self.data.μ)
    }

    pub(crate) fn rows(&self) -> &OpRelEntropyRows<T> {
        &self.data.rows
    }

    pub(crate) fn lzi_cache(&self) -> ResidueCache {
        self.data.lzi_cache.clone()
    }

    /// z passes the Dikin test at the primal point s of `oracle`:
    /// r = (ν−1)⟨z, ∇²f(s)⁻¹z⟩/⟨s,z⟩² < 1 certifies z ∈ int K* (r₀ =
    /// (ν−1)/ν on the central path). The O(n³) bound first, then the exact
    /// form (QICS's proximity test), bracketed by conjugate gradients before
    /// S₀'s factor: the bound can be far above it off the central path
    /// (two_matrix_L6: r 0.913 by the bound, 0.8333 exact).
    fn dual_ok(&self, oracle: &mut Oracle<T>, s: &[T], z: &[T], cg: &mut u32) -> bool {
        let sz = s.dot(z);
        if !(sz > T::zero()) || !z.iter().all(|v| v.is_finite()) {
            return false;
        }
        let nu1 = self.nu() - T::one();
        oracle.dual_ok(z, |q| nu1 * q < sz * sz, cg, (&self.data.p, &self.data.s0l))
    }

    /// Certify strict primal (`s ∈ int K`) and dual (`z ∈ int K*`) cone
    /// membership for checkpoint restoration.
    pub(crate) fn verify_primal_dual_interior(&mut self, s: &[T], z: &[T], μ: T) -> bool {
        if !self.update_scaling(s, z, μ) {
            return false;
        }
        let Some(mut oracle_arc) = self.data.at_s.take() else {
            return false;
        };
        let mut cg = 0u32;
        let ok = self.dual_ok(std::sync::Arc::make_mut(&mut oracle_arc), s, z, &mut cg);
        self.data.at_s = Some(oracle_arc);
        ok
    }
}

impl<T> Cone<T> for OpRelEntropyCone<T>
where
    T: FloatT,
{
    fn degree(&self) -> usize {
        3 * self.n
    }

    fn numel(&self) -> usize {
        self.dim()
    }

    fn is_symmetric(&self) -> bool {
        false
    }

    fn is_sparse_expandable(&self) -> bool {
        false
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        // one scalar for the whole cone: (T, X, Y) ↦ c(T, X, Y) keeps K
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
        let n = self.n;
        let m = triangular_number(n);
        let [t, x, y] = central_point::<T>();
        s.set(T::zero());
        for i in 0..n {
            let k = tri(i, i);
            s[k] = t;
            s[m + k] = x;
            s[2 * m + k] = y;
        }
        z.copy_from(s);
    }

    fn set_identity_scaling(&mut self) {
        unreachable!();
    }

    fn update_scaling(&mut self, s: &[T], z: &[T], μ: T) -> bool {
        // Nothing reads the previous factor or oracle while they are rebuilt
        // (a failed update ends the solve), and they would otherwise coexist
        // with the new factor's buffers.
        self.data.s0l = SchurFactor::default();
        self.data.s0i = LazyInverse::default();
        self.data.at_s = None;
        self.data.free_kernels = None;
        let Some(mut oracle) = Oracle::new(self.n, s) else {
            return false;
        };
        let (s0l, free_kernels) = if self.matrix_free() {
            oracle.ensure_d2();
            // Only MPFR consumes the n³ `free_kernels` cube (for eigen-space
            // and sparse-column assembly); skipping it in binary64 saves
            // `n³ * 8` bytes (~128 MiB/cone at n=256).
            let kernels = if T::IS_MPFR {
                let curv = matrix_free::Curvature::new(&oracle);
                Some(std::sync::Arc::new((curv.lam.to_vec(), curv.kernels)))
            } else {
                None
            };
            (SchurFactor::default(), kernels)
        } else {
            let Some(s0l) = oracle.schur_factor() else {
                return false;
            };
            (s0l, None)
        };
        let n = self.n;
        let m = triangular_number(n);
        let mut lzi = vec![T::zero(); n * n];
        lower_inverse(n, &oracle.lz, &mut lzi);
        let data = &mut self.data;
        let rows = &mut data.rows;
        rows.n = n;
        rows.dc.resize(m, T::zero());
        rows.dk.resize(m, T::zero());
        for j in 0..n {
            for i in 0..=j {
                rows.dc[tri(i, j)] = oracle.c[i + j * n];
                rows.dk[tri(i, j)] = oracle.d1[i + j * n];
            }
        }
        rows.q = oracle.q.clone();
        rows.q_cache = ResidueCache::default();
        data.p = oracle.p.clone();
        data.zh = oracle.zh.clone();
        data.lzi = lzi;
        data.lzi_cache = ResidueCache::default();
        data.at_s = Some(std::sync::Arc::new(oracle));
        data.free_kernels = free_kernels;
        data.s0l = s0l;
        // the next searches have a fresh preconditioner: forgive one open test
        data.cg = data.cg.saturating_sub(1);
        data.μ = μ;
        data.s.copy_from(s);
        data.z.copy_from(z);
        true
    }

    fn Hs_is_diagonal(&self) -> bool {
        false
    }

    fn get_Hs(&self, Hsblock: &mut [T]) {
        debug_assert!(
            !self.matrix_free(),
            "a matrix-free operator relative entropy cone needs the condensed KKT"
        );
        let m2 = 2 * triangular_number(self.n);
        let s0i = self.data.s0i.0.get_or_init(|| {
            let timer = crate::receipt::start();
            let inv = self.data.s0l.clone().inverse(m2).unwrap_or_default();
            crate::receipt::finish("ore.schur_inverse", timer);
            inv
        });
        pack_ore_hs(self.n, m2, self.data.μ.recip(), &self.data.zh, s0i, Hsblock);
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
        let n = self.n;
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
            at_s.as_mut().map(std::sync::Arc::make_mut),
            &|y, x| this.hs_prod(y, x),
            &|w| Oracle::new(n, w),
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
#[path = "tests/oprelentrcone.rs"]
mod tests;
