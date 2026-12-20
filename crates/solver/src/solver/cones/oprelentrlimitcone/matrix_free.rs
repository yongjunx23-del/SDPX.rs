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
pub(super) struct LimitKernels<T> {
    lam: Vec<T>,
    w: Vec<T>,
    kernels: Vec<T>,
}

impl<T: FloatT> Oracle<T> {
    // Add the UU and UV terms to the usual ORE kernel. The i,b
    // coordinates use g[λᵢ,λⱼ,λ_b,1,1] and −g[λᵢ,λⱼ,λ_b,1].
    fn trailing_curvature(&self) -> Curvature<'_, T> {
        let mut d = Curvature::new(&self.vv);
        if self.rows.m == 0 {
            return d;
        }
        let k = self.rows.k();
        let Border { om, z, .. } = &self.border;
        pieces::<T>(&mut d.kernels, k * k, k * k * k, |j, col| {
            for b in 0..k {
                for i in 0..=b {
                    let (u, v) = (i + b * k, b + i * k);
                    let f = &self.k3[5 * (i + k * (j + k * b))..];
                    let y = col[u] + om[u] * f[2] + (z[u] + z[v]) * f[3];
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

    /// Minimize first over H. Since Kⱼ,HH = ñⱼ Ŵ_UU, its projection
    /// costs k solves with the same order-m Cholesky factor for every j.
    /// The remaining PSD curvature has exactly the full cone's VᵀDV form.
    pub(super) fn column_test(
        &mut self,
        t: T,
        reduced: &Reduction<T>,
        ok: impl Fn(T) -> bool,
    ) -> Option<bool> {
        self.ensure_k3();
        let (m, k) = (self.rows.m, self.rows.k());
        let mut d = self.trailing_curvature();
        if m > 0 {
            pieces::<T>(&mut d.kernels, k * k, k * k * k * m, |j, col| {
                let mut cross = vec![T::zero(); m * k];
                let mut solved = cross.clone();
                for (i, (c, v)) in cross
                    .chunks_exact_mut(m)
                    .zip(solved.chunks_exact_mut(m))
                    .enumerate()
                {
                    for (p, a) in c.iter_mut().enumerate() {
                        *a = self.cross(j, i, p);
                    }
                    cholesky_solve(m, &reduced.chol, c, v);
                }
                let inv = self.rows.nt[j].recip();
                for (b, u) in solved.chunks_exact(m).enumerate() {
                    for (i, v) in cross.chunks_exact(m).take(b + 1).enumerate() {
                        let x = col[i + b * k] - inv * T::dot_slices(v, u);
                        col[i + b * k] = x;
                        col[b + i * k] = x;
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
        o.ensure_k3();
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
        let (n, m, k) = (rows.n, rows.m, rows.k());
        let (t, h, a, c) = rows.split(d);
        let mut tmp = vec![T::zero(); n * n];
        let mut r = vec![T::zero(); n * n];
        congruence(n, &self.w, &t, false, &mut tmp, &mut r);
        let mut input = vec![T::zero(); n * k];
        let mut y = vec![T::zero(); n * k];
        let mut oh = vec![T::zero(); m * k];
        let mut oa = vec![T::zero(); k * k];
        let mut oc = vec![T::zero(); k * k];
        let ba = mul((b'N', b'N'), (m, k, k), (&rows.bh, m), (&a, k));
        for j in 0..k {
            for p in 0..m {
                input[p + j * n] = h[p + j * m] - ba[p + j * m];
            }
            for i in 0..k {
                input[i + m + j * n] = self.lam[i].mul_add(a[i + j * k], -c[i + j * k]);
            }
        }
        pieces::<T>(&mut y, n, k * n * n, |j, col| {
            for (z, row) in col
                .iter_mut()
                .zip(self.kernels[j * n * n..].chunks_exact(n))
            {
                *z = T::dot_slices(row, &input[j * n..(j + 1) * n]);
            }
        });
        for j in 0..k {
            for i in 0..m {
                let u = y[i + j * n];
                oh[i + j * m] = u + u;
            }
        }
        let bh = mul((b'T', b'N'), (k, k, m), (&rows.bh, m), (&y, n));
        for j in 0..k {
            for i in 0..=j {
                let u = y[m + i + j * n];
                let v = y[m + j + i * n];
                let aa = a[i + j * k] + self.lam[i] * u + self.lam[j] * v
                    - bh[i + j * k]
                    - bh[j + i * k];
                let cc = c[i + j * k] / (self.lam[i] * self.lam[j]) - u - v;
                oa[i + j * k] = aa;
                oa[j + i * k] = aa;
                oc[i + j * k] = cc;
                oc[j + i * k] = cc;
            }
        }
        rows.join((&r, &oh, &oa, &oc), out);
        rows.from_eigen(out);
        out.scale(mu);
    }
}
