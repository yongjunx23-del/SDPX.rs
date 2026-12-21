//! Matrix-free Schur products for a relative entropy limit face.

use super::super::oprelentrcone::matrix_free::Curvature;
use super::*;

pub(super) fn use_columns<T: FloatT>(n: usize, m: usize) -> bool {
    // One reduced factor above 16 MiB also incurs a quadratic workspace
    // per simultaneous trial. A large face can have a tiny kernel.
    let dim = (n - m) as u128 * (n + 1) as u128;
    T::IS_MPFR && dim * dim * std::mem::size_of::<T>() as u128 > 1 << 24
}

/// In the generalized eigenbasis the additional curvature acts column
/// by column on H = ΔB − B̂ ΔA and Y = Λ ΔA − ΔC. Its quadratic form is
/// 2 Σⱼ [Hⱼ;Yⱼ]ᵀ Kⱼ [Hⱼ;Yⱼ]. In the integral for the perspective, Kⱼ
/// is the Gram matrix of
///   [(Hⱼ+B̂ R Yⱼ)/(1+u); R Yⱼ], R=(Λ+uI)⁻¹,
/// with weight Ŵ/(λⱼ+u). The two symmetric log-det terms are separate.
pub(crate) struct LimitKernels<T> {
    pub(crate) lam: Vec<T>,
    pub(crate) w: Vec<T>,
    pub(crate) kernels: Vec<T>,
}

impl<T: FloatT> Oracle<T> {
    // Add the UU and UV terms to the usual ORE kernel. The i,b
    // coordinates use g[λᵢ,λⱼ,λ_b,1,1] and −g[λᵢ,λⱼ,λ_b,1].
    // Computes only the two required fields (g5, -g4) directly when `k3` is
    // not materialized, avoiding 5×k³ storage and ~2.5× extra Taylor work.
    fn trailing_curvature(&self) -> Curvature<'_, T> {
        let mut d = Curvature::new(&self.vv);
        if self.rows.m == 0 {
            return d;
        }
        let k = self.rows.k();
        let Border { om, z, .. } = &self.border;
        if !self.k3.is_empty() {
            let k3 = &self.k3;
            pieces::<T>(&mut d.kernels, k * k, k * k * k, |j, col| {
                for b in 0..k {
                    for i in 0..=b {
                        let (u, v) = (i + b * k, b + i * k);
                        let f = &k3[5 * (i + k * (j + k * b))..];
                        let y = col[u] + om[u] * f[2] + (z[u] + z[v]) * f[3];
                        col[u] = y;
                        col[v] = y;
                    }
                }
            });
            return d;
        }
        // Compute only the symmetric 2-field table `(g5, -g4)` on unique sorted triples.
        let ids: Vec<[usize; 3]> = (0..k)
            .flat_map(|a| (a..k).flat_map(move |b| (b..k).map(move |c| [a, b, c])))
            .collect();
        let mut pair_vals = vec![T::zero(); 2 * ids.len()];
        let nodes = &self.nodes;
        pieces::<T>(&mut pair_vals, 2 * k, 512 * ids.len(), |piece, out| {
            for (o, t) in out.chunks_exact_mut(2).zip(&ids[piece * k..]) {
                let ([g5, _, _], [g4, _, _]) = nodes.divided_with_k(&t[..], 1, 1);
                o[0] = g5;
                o[1] = -g4;
            }
        });
        let mut row_off = vec![0usize; k + 1];
        for a in 0..k {
            let rem = k - a;
            row_off[a + 1] = row_off[a] + rem * (rem + 1) / 2;
        }
        let idx_sorted = |a: usize, b: usize, c: usize| -> usize {
            let (mut x, mut y, mut w) = (a, b, c);
            if x > y {
                std::mem::swap(&mut x, &mut y);
            }
            if y > w {
                std::mem::swap(&mut y, &mut w);
            }
            if x > y {
                std::mem::swap(&mut x, &mut y);
            }
            let dy = y - x;
            let dw = w - x;
            let rem = k - x;
            row_off[x] + dy * rem - dy * (dy.saturating_sub(1)) / 2 + (dw - dy)
        };
        pieces::<T>(&mut d.kernels, k * k, k * k * k, |j, col| {
            for b in 0..k {
                for i in 0..=b {
                    let (u, v) = (i + b * k, b + i * k);
                    let at = 2 * idx_sorted(i, j, b);
                    let y = col[u] + om[u] * pair_vals[at] + (z[u] + z[v]) * pair_vals[at + 1];
                    col[u] = y;
                    col[v] = y;
                }
            }
        });
        d
    }

    fn cross(&self, j: usize, b: usize, p: usize) -> T {
        let e = p + b * self.rows.m;
        let x = b + j * self.rows.k();
        self.border.wb[e] * self.rows.at[x] + self.border.wuv[e] * self.rows.ec[x]
    }

    /// Minimize first over H. Since Kⱼ,HH = ñⱼ Ŵ_UU and `wb = Ŵ_UU B̂`, we have
    /// `Ŵ_UU⁻¹ wb = B̂` identically! Thus projecting out H requires only `k`
    /// forward triangular solves `X = L_UU⁻¹ W_UV` and one `k × k` Gram
    /// `G = XᵀX`, reducing the border projection from O(k²m² + k³m) to
    /// O(km² + k²m + k³).
    pub(super) fn column_test(
        &mut self,
        t: T,
        reduced: &Reduction<T>,
        ok: impl Fn(T) -> bool,
    ) -> Option<bool> {
        self.vv.ensure_d2();
        self.ensure_border();
        let (m, k) = (self.rows.m, self.rows.k());
        let mut d = self.trailing_curvature();
        if m > 0 {
            let Border { wuv, om, z, .. } = &self.border;
            // Solve L_UU * X = W_UV (m × k) via k forward triangular solves.
            let mut x_mat = wuv.clone();
            let l_uu = &reduced.chol;
            for col in x_mat.chunks_exact_mut(m) {
                for i in 0..m {
                    let mut sum = col[i];
                    for p in 0..i {
                        sum -= l_uu[i + p * m] * col[p];
                    }
                    col[i] = sum / l_uu[i + i * m];
                }
            }
            // G = Xᵀ X (k × k symmetric).
            let mut g_mat = vec![T::zero(); k * k];
            let mut packed = if T::residue_product_applies(k, k, m) {
                vec![T::zero(); triangular_number(k)]
            } else {
                Vec::new()
            };
            if !packed.is_empty()
                && T::xgemm_upper_exact(
                    b'T',
                    b'N',
                    k,
                    k,
                    m,
                    &x_mat,
                    m,
                    &x_mat,
                    m,
                    &mut packed,
                    None,
                    None,
                )
            {
                for b in 0..k {
                    for i in 0..=b {
                        let v = packed[tri(i, b)];
                        g_mat[i + b * k] = v;
                        g_mat[b + i * k] = v;
                    }
                }
            } else {
                for b in 0..k {
                    let xb = &x_mat[b * m..(b + 1) * m];
                    for i in 0..=b {
                        let v = T::dot_slices(&x_mat[i * m..(i + 1) * m], xb);
                        g_mat[i + b * k] = v;
                        g_mat[b + i * k] = v;
                    }
                }
            }
            let (at, ec, nt) = (&self.rows.at, &self.rows.ec, &self.rows.nt);
            pieces::<T>(&mut d.kernels, k * k, k * k * k, |j, col| {
                let inv = nt[j].recip();
                let j_off = j * k;
                for b in 0..k {
                    let (at_bj, ec_bj) = (at[b + j_off], ec[b + j_off]);
                    for i in 0..=b {
                        let (at_ij, ec_ij) = (at[i + j_off], ec[i + j_off]);
                        let (ib, bi) = (i + b * k, b + i * k);
                        let dot = at_ij * (at_bj * om[ib] + ec_bj * z[ib])
                            + ec_ij * (at_bj * z[bi] + ec_bj * g_mat[ib]);
                        let x = col[ib] - inv * dot;
                        col[ib] = x;
                        col[bi] = x;
                    }
                }
            });
        }
        let h = triangular_number(k);
        let mut b = vec![T::one(); 2 * h];
        for j in 0..k {
            for i in 0..=j {
                b[h + tri(i, j)] = self.vv.lam[i] * self.vv.lam[j];
            }
        }
        d.test(t + reduced.anchor, &reduced.rhs, &b, ok)
    }
}

impl<T: FloatT> LimitKernels<T> {
    pub(super) fn new(o: &mut Oracle<T>) -> Self {
        o.vv.ensure_d2();
        o.ensure_border();
        let (n, m, k) = (o.rows.n, o.rows.m, o.rows.k());
        let d = o.trailing_curvature();
        let mut kernels = vec![T::zero(); k * n * n];
        pieces::<T>(&mut kernels, n * n, k * n * n, |j, block| {
            for b in 0..m {
                for i in 0..m {
                    block[i + b * n] = o.rows.nt[j] * o.border.wuu[i + b * m];
                }
            }
            for b in 0..k {
                for p in 0..m {
                    let x = -o.cross(j, b, p);
                    block[p + (m + b) * n] = x;
                    block[m + b + p * n] = x;
                }
                let start = m + (m + b) * n;
                let src = (j * k + b) * k;
                block[start..start + k].copy_from_slice(&d.kernels[src..src + k]);
            }
        });
        Self {
            lam: o.vv.lam.clone(),
            w: o.w.clone(),
            kernels,
        }
    }

    /// Input is in the eigenbasis with the perspective derivative
    /// subtracted. The adjoint congruence maps the output back.
    pub(super) fn product(&self, rows: &OpRelEntropyLimitRows<T>, d: &[T], out: &mut [T], mu: T) {
        self.product_inner(rows, d, out, mu, false);
    }

    pub(super) fn product_sparse(
        &self,
        rows: &OpRelEntropyLimitRows<T>,
        d: &[T],
        out: &mut [T],
        mu: T,
        t_only: bool,
    ) {
        self.product_inner(rows, d, out, mu, t_only);
    }

    fn product_inner(
        &self,
        rows: &OpRelEntropyLimitRows<T>,
        d: &[T],
        out: &mut [T],
        mu: T,
        t_only: bool,
    ) {
        struct LimitProdScratch<T> {
            t: Vec<T>,
            tmp: Vec<T>,
            r: Vec<T>,
            input: Vec<T>,
            y: Vec<T>,
            oh: Vec<T>,
            oa: Vec<T>,
            oc: Vec<T>,
            a: Vec<T>,
            c: Vec<T>,
            w_cache: crate::algebra::ResidueCache,
        }
        impl<T> Default for LimitProdScratch<T> {
            fn default() -> Self {
                Self {
                    t: Vec::new(),
                    tmp: Vec::new(),
                    r: Vec::new(),
                    input: Vec::new(),
                    y: Vec::new(),
                    oh: Vec::new(),
                    oa: Vec::new(),
                    oc: Vec::new(),
                    a: Vec::new(),
                    c: Vec::new(),
                    w_cache: crate::algebra::ResidueCache::default(),
                }
            }
        }
        let (n, m, k) = (rows.n, rows.m, rows.k());
        let (tn, mk, tk, nn, kk) = (triangular_number(n), m * k, triangular_number(k), n * n, k * k);
        crate::algebra::scratch::with_scratch(|sc: &mut LimitProdScratch<T>| {
            sc.t.resize(nn, T::zero());
            sc.tmp.resize(nn, T::zero());
            sc.r.resize(nn, T::zero());
            smat(n, &d[..tn], &mut sc.t[..nn]);
            congruence_cached(
                n,
                &self.w,
                &sc.t[..nn],
                false,
                &mut sc.tmp[..nn],
                &mut sc.r[..nn],
                Some(&mut sc.w_cache),
            );
            if t_only {
                svec(n, &sc.r[..nn], &mut out[..tn]);
                out[tn..].fill(T::zero());
            } else {
                let h = &d[tn..tn + mk];
                sc.a.resize(kk, T::zero());
                sc.c.resize(kk, T::zero());
                smat(k, &d[tn + mk..tn + mk + tk], &mut sc.a[..kk]);
                smat(k, &d[tn + mk + tk..], &mut sc.c[..kk]);
                sc.input.resize(n * k, T::zero());
                sc.y.resize(n * k, T::zero());
                sc.oh.resize(mk, T::zero());
                sc.oa.resize(kk, T::zero());
                sc.oc.resize(kk, T::zero());
                let ba = mul((b'N', b'N'), (m, k, k), (&rows.bh, m), (&sc.a[..kk], k));
                for j in 0..k {
                    for p in 0..m {
                        sc.input[p + j * n] = h[p + j * m] - ba[p + j * m];
                    }
                    for i in 0..k {
                        sc.input[i + m + j * n] =
                            self.lam[i].mul_add(sc.a[i + j * k], -sc.c[i + j * k]);
                    }
                }
                let input_slice = &sc.input[..n * k];
                pieces::<T>(&mut sc.y[..n * k], n, k * n * n, |j, col| {
                    for (z, row) in col
                        .iter_mut()
                        .zip(self.kernels[j * n * n..].chunks_exact(n))
                    {
                        *z = T::dot_slices(row, &input_slice[j * n..(j + 1) * n]);
                    }
                });
                for j in 0..k {
                    for i in 0..m {
                        let u = sc.y[i + j * n];
                        sc.oh[i + j * m] = u + u;
                    }
                }
                let bh = mul((b'T', b'N'), (k, k, m), (&rows.bh, m), (&sc.y[..n * k], n));
                for j in 0..k {
                    for i in 0..=j {
                        let u = sc.y[m + i + j * n];
                        let v = sc.y[m + j + i * n];
                        let aa = sc.a[i + j * k] + self.lam[i] * u + self.lam[j] * v
                            - bh[i + j * k]
                            - bh[j + i * k];
                        let cc = sc.c[i + j * k] / (self.lam[i] * self.lam[j]) - u - v;
                        sc.oa[i + j * k] = aa;
                        sc.oa[j + i * k] = aa;
                        sc.oc[i + j * k] = cc;
                        sc.oc[j + i * k] = cc;
                    }
                }
                rows.join((&sc.r[..nn], &sc.oh[..mk], &sc.oa[..kk], &sc.oc[..kk]), out);
            }
        });
        rows.from_eigen(out);
        out.scale(mu);
    }
}
