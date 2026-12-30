//! Column kernels for MPFR Hessian products and dual feasibility tests.
use super::*;

// At (I,Λ), the second variation of X(Y+uX)⁻¹X is
// 2 R (ΛH−K) R (HΛ−K) R for R=(Λ+uI)⁻¹. Integrate for −log:
// S₀=B⁻¹+VᵀDV, V(H,K)=√2 (ΛH−K). D acts on each column j by a
// positive semidefinite kernel W[i,k] g⁽²⁾(λ_i,λ_j,λ_k).
pub(crate) struct Curvature<'a, T> {
    pub(crate) lam: &'a [T],
    pub(crate) kernels: Vec<T>,
}

impl<'a, T: FloatT> Curvature<'a, T> {
    pub(in crate::solver::cones) fn new(oracle: &'a Oracle<T>) -> Self {
        let n = oracle.n;
        let mut kernels = zeros(n * n * n);
        pieces::<T>(&mut kernels, n * n, n * n * n, |j, d| {
            for k in 0..n {
                for i in 0..=k {
                    let a = oracle.w[i + k * n] * d2_at(&oracle.d2, n, i, j, k);
                    d[i + k * n] = a;
                    d[k + i * n] = a;
                }
            }
        });
        Self {
            lam: &oracle.lam,
            kernels,
        }
    }

    // VBVᵀ y = d y + C y, d[i,j]=λ_i(λ_i+λ_j), C y[i,j]=2λ_i λ_j y[j,i].
    // Z=(D⁻¹+d)⁻¹ is block Jacobi. Form it through I+√d D √d, without
    // inverting D or factoring the order-n(n+1) Schur block.
    fn jacobi(&self, d: &[T]) -> Option<Vec<T>> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let n = self.lam.len();
        let mut z = zeros(n * n * n);
        let failed = AtomicBool::new(false);
        pieces::<T>(&mut z, n * n, n * n * n * n, |j, out| {
            let kernel = &self.kernels[j * n * n..];
            let root: Vec<_> = d[j * n..(j + 1) * n].iter().map(|&v| v.sqrt()).collect();
            let mut a = vec![T::zero(); n * n];
            for k in 0..n {
                for i in k..n {
                    a[i + k * n] = kernel[i + k * n] * (root[i] * root[k]);
                }
                a[k + k * n] += T::one();
            }
            let Some(mut inv) = cholesky(n, &mut a).then(|| spd_inverse(n, a)).flatten() else {
                failed.store(true, Ordering::Relaxed);
                return;
            };
            let scale: Vec<_> = root.iter().map(|&v| v.recip()).collect();
            for k in 0..n {
                inv[k + k * n] -= T::one();
                for i in k..n {
                    let v = -inv[i + k * n] * (scale[i] * scale[k]);
                    out[i + k * n] = v;
                    out[k + i * n] = v;
                }
            }
        });
        (!failed.into_inner()).then_some(z)
    }

    fn apply(&self, blocks: &[T], x: &[T], out: &mut [T]) {
        apply_column_blocks(self.lam.len(), blocks, x, out);
    }

    // D ≤ n diag(D) by Cauchy–Schwarz. Also G=VBVᵀ dominates
    // diag(g): on (i,j),(j,i) the remaining 2×2 block is rank-one PSD.
    // Thus (D⁻¹+G)⁻¹ ≤ diag(h), including when λ_i=λ_j.
    fn error_weights(&self) -> Vec<T> {
        let n = self.lam.len();
        let factor: T = n.as_T();
        let root: Vec<_> = self.lam.iter().map(|&v| v.sqrt()).collect();
        let mut h = zeros(n * n);
        for (j, &l) in root.iter().enumerate() {
            for (i, &k) in self.lam.iter().enumerate() {
                let a = (root[i] - l).abs();
                let g = if i == j { (k + k) * (k + k) } else { k * a * a };
                let b = factor * self.kernels[j * n * n + i * (n + 1)];
                h[i + j * n] = b / g.mul_add(b, T::one());
            }
        }
        h
    }

    // For ANY η set y=Dη, v=w−Vᵀy, r=VBv−η. Completing the square gives
    // U=‖v‖²_B+ηᵀDη, U−rᵀ(D⁻¹+G)⁻¹r = wᵀS₀⁻¹w.
    // Recompute both witnesses at working precision. The CG recurrence
    // only selects when to try this check, never whether the step passes.
    fn bounds(
        &self,
        t: T,
        w: &[T],
        b: &[T],
        eta: &[T],
        weights: &[T],
        y: &mut [T],
        r: &mut [T],
    ) -> (T, T) {
        let n = self.lam.len();
        let m = triangular_number(n);
        self.apply(&self.kernels, eta, y);
        let energy = T::dot_slices(eta, y);
        let mut upper = t + energy;
        let mut magnitude = upper;
        let nf: T = n.as_T();
        for (j, &l) in self.lam.iter().enumerate() {
            for (i, &k) in self.lam[..=j].iter().enumerate() {
                let e = tri(i, j);
                let (a, c) = (y[i + j * n], y[j + i * n]);
                let (u, v) = if i == j {
                    (T::SQRT_2() * a * k, T::SQRT_2() * a)
                } else {
                    (k.mul_add(a, l * c), a + c)
                };
                let (h, g) = (w[e] - u, w[m + e] + v);
                upper += h * h + b[m + e] * g * g;
                // Guard cancellation in both the projected right hand
                // side and the kernel energy, with |D| ≤ n diag(D).
                magnitude += w[e] * w[e] + b[m + e] * w[m + e] * w[m + e];
                let z = (-l).mul_add(g, h) * k;
                if i == j {
                    r[i + j * n] = T::SQRT_2() * z - eta[i + j * n];
                } else {
                    r[i + j * n] = z - eta[i + j * n];
                    r[j + i * n] = (-k).mul_add(g, h) * l - eta[j + i * n];
                }
            }
        }
        let loss = weighted(r, weights, y);
        let factor: T = (16 * w.len()).as_T();
        for (j, col) in eta.chunks_exact(n).enumerate() {
            for (i, &z) in col.iter().enumerate() {
                magnitude += nf * self.kernels[j * n * n + i * (n + 1)] * z * z;
            }
        }
        let guard = (magnitude + loss) * T::epsilon() * factor;
        if energy < T::zero() || loss < T::zero() || !guard.is_finite() {
            return (t, T::infinity());
        }
        (upper - loss - guard, upper + guard)
    }

    // Minimize the upper bound over y. PCG solves (D⁻¹+VBVᵀ)y=VBw.
    // Carry q=Z⁻¹p and h=Z⁻¹y, so a step uses one block product and a
    // weighted transpose. η=h−dZh provides a witness without applying D⁻¹.
    // A failed preconditioner or loss of positive curvature falls back
    // to the primal CG test. An inconclusive step at the cap is rejected.
    pub(in crate::solver::cones) fn test(
        &self,
        t: T,
        w: &[T],
        b: &[T],
        ok: impl Fn(T) -> bool,
    ) -> Option<bool> {
        let n = self.lam.len();
        let m = triangular_number(n);
        let mut d = vec![T::zero(); n * n];
        let mut c = d.clone();
        let mut r = d.clone();
        for (j, &l) in self.lam.iter().enumerate() {
            for (i, &k) in self.lam.iter().enumerate() {
                let e = tri(i.min(j), i.max(j));
                d[i + j * n] = k * (k + l);
                c[i + j * n] = (k + k) * l;
                let u = (-l).mul_add(w[m + e], w[e]) * k;
                r[i + j * n] = if i == j { T::SQRT_2() * u } else { u };
            }
        }
        let z = self.jacobi(&d)?;
        let weights = self.error_weights();
        let mut h = vec![T::zero(); n * n];
        let mut tmp = h.clone();
        let mut p = h.clone();
        let mut q = r.clone();
        let mut by = h.clone();
        let mut br = h.clone();
        self.apply(&z, &r, &mut p);
        let mut rho = inner(&r, &p);
        let mut estimate = w.iter().zip(b).fold(t, |acc, (&x, &d)| acc + x * x * d);
        let mut next_ok_check = 1usize;
        let mut ok_backoff = 1usize;
        for step in 1..=CG_STEPS {
            pieces::<T>(&mut tmp, n, 2 * n * n, |j, col| {
                for (i, v) in col.iter_mut().enumerate() {
                    let e = i + j * n;
                    *v = c[e].mul_add(p[j + i * n], q[e]);
                }
            });
            let den = inner(&p, &tmp);
            if !(den > T::zero() && rho > T::zero()) {
                return None;
            }
            let alpha = rho / den;
            estimate -= alpha * rho;
            // Fuse r -= alpha*tmp and h += alpha*q into a single parallel dispatch.
            let neg_alpha = -alpha;
            if tasks::<T>(r.len(), r.len().div_ceil(512)) > 1 {
                let len = r.len();
                let r_ptr = r.as_mut_ptr() as usize;
                let h_ptr = h.as_mut_ptr() as usize;
                let t_ptr = tmp.as_ptr() as usize;
                let q_ptr = q.as_ptr() as usize;
                let chunks = tasks::<T>(len, len.div_ceil(512));
                items::<T>(chunks, len, |ci| {
                    let lo = ci * len / chunks;
                    let hi = (ci + 1) * len / chunks;
                    unsafe {
                        let rp = r_ptr as *mut T;
                        let hp = h_ptr as *mut T;
                        let tp = t_ptr as *const T;
                        let qp = q_ptr as *const T;
                        for k in lo..hi {
                            *rp.add(k) = neg_alpha.mul_add(*tp.add(k), *rp.add(k));
                            *hp.add(k) = alpha.mul_add(*qp.add(k), *hp.add(k));
                        }
                    }
                });
            } else {
                for ((rv, hv), (&tv, &qv)) in r.iter_mut().zip(&mut h).zip(tmp.iter().zip(&q)) {
                    *rv = neg_alpha.mul_add(tv, *rv);
                    *hv = alpha.mul_add(qv, *hv);
                }
            }
            // Cheap recurrence estimates schedule a fresh bound check, with
            // exponential backoff after an inconclusive `ok(estimate)` check so
            // CG does not triple its matvec cost on every subsequent iteration.
            let try_ok = step >= next_ok_check && ok(estimate);
            if try_ok
                || step == CG_STEPS
                || (step % 16 == 0 && !ok(estimate - weighted(&r, &weights, &mut tmp)))
            {
                self.apply(&z, &h, &mut tmp);
                for ((v, &x), &a) in tmp.iter_mut().zip(&h).zip(&d) {
                    *v = (-a).mul_add(*v, x);
                }
                let (lo, hi) = self.bounds(t, w, b, &tmp, &weights, &mut by, &mut br);
                if !hi.is_finite() || !lo.is_finite() {
                    return None;
                }
                if ok(hi) {
                    return Some(true);
                }
                if !ok(lo) {
                    return Some(false);
                }
                if try_ok {
                    next_ok_check = step + ok_backoff;
                    ok_backoff = (ok_backoff * 2).min(16);
                }
            }
            self.apply(&z, &r, &mut tmp);
            let next = inner(&r, &tmp);
            let beta = next / rho;
            rho = next;
            if tasks::<T>(p.len(), p.len().div_ceil(512)) > 1 {
                let len = p.len();
                let p_ptr = p.as_mut_ptr() as usize;
                let q_ptr = q.as_mut_ptr() as usize;
                let t_ptr = tmp.as_ptr() as usize;
                let r_ptr = r.as_ptr() as usize;
                let chunks = tasks::<T>(len, len.div_ceil(512));
                items::<T>(chunks, len, |ci| {
                    let lo = ci * len / chunks;
                    let hi = (ci + 1) * len / chunks;
                    unsafe {
                        let pp = p_ptr as *mut T;
                        let qp = q_ptr as *mut T;
                        let tp = t_ptr as *const T;
                        let rp = r_ptr as *const T;
                        for k in lo..hi {
                            *pp.add(k) = beta.mul_add(*pp.add(k), *tp.add(k));
                            *qp.add(k) = beta.mul_add(*qp.add(k), *rp.add(k));
                        }
                    }
                });
            } else {
                for ((pv, qv), (&tv, &rv)) in p.iter_mut().zip(&mut q).zip(tmp.iter().zip(&r)) {
                    *pv = beta.mul_add(*pv, tv);
                    *qv = beta.mul_add(*qv, rv);
                }
            }
        }
        Some(false)
    }
}

// A single rounded reduction, with integer partial sums for MPFR.
fn inner<T: FloatT>(x: &[T], y: &[T]) -> T {
    let ways = tasks::<T>(x.len(), x.len().div_ceil(256));
    if ways == 1 {
        return T::dot_slices(x, y);
    }
    T::dot_slices_chunked(x, y, ways, &|n, f| items::<T>(n, x.len(), f))
}

fn weighted<T: FloatT>(r: &[T], weights: &[T], tmp: &mut [T]) -> T {
    pieces::<T>(tmp, 128, r.len(), |j, part| {
        for ((x, &y), &d) in part.iter_mut().zip(&r[128 * j..]).zip(&weights[128 * j..]) {
            *x = y * d;
        }
    });
    inner(r, tmp)
}

// Apply n symmetric n×n column blocks `blocks[j]` to `x[:, j]`.
fn apply_column_blocks<T: FloatT>(n: usize, blocks: &[T], x: &[T], out: &mut [T]) {
    pieces::<T>(out, n, n * n * n, |j, col| {
        let input = &x[j * n..(j + 1) * n];
        let block = &blocks[j * n * n..(j + 1) * n * n];
        for (v, row) in col.iter_mut().zip(block.chunks_exact(n)) {
            *v = T::dot_slices(row, input);
        }
    });
}

impl<T: FloatT> OpRelEntropyCone<T> {
    /// Share the n column kernels across all sparse A columns in this Schur update.
    /// Reuses cached `self.data.free_kernels` when already built by `update_scaling`,
    /// avoiding a duplicate O(n³) cube allocation (~1.15 GiB at n=256, 512-bit).
    /// The first argument is the assembled input column and is consumed in place.
    pub(crate) fn column_products(&self) -> impl Fn(&mut [T], &mut [T], &[usize]) + Sync + '_ {
        let oracle = self.data.at_s.as_ref().expect("scaling oracle");
        let cached = self.data.free_kernels.as_ref().map(std::sync::Arc::clone);
        let fallback = if cached.is_none() {
            Some(Curvature::new(oracle))
        } else {
            None
        };
        let n = oracle.n;
        let m = triangular_number(n);
        move |x, y, nz| {
            let (lam, kernels): (&[T], &[T]) = match (&cached, &fallback) {
                (Some(c), _) => (&c.0, &c.1),
                (None, Some(f)) => (f.lam, &f.kernels),
                _ => unreachable!(),
            };
            let t_only = nz.last().is_none_or(|&r| r < m);
            self.rows().to_eigen_sparse(x, nz);
            crate::algebra::scratch::with_scratch(
                |(a, b, c, w_cache, q_cache): &mut (
                    Vec<T>,
                    Vec<T>,
                    Vec<T>,
                    crate::algebra::ResidueCache,
                    crate::algebra::ResidueCache,
                )| {
                    for z in [&mut *a, &mut *b, &mut *c] {
                        z.resize(n * n, T::zero());
                    }
                    smat(n, &x[..m], a);
                    congruence_cached(n, &oracle.w, a, false, b, c, Some(w_cache));
                    svec(n, c, &mut y[..m]);

                    if t_only {
                        y[m..].fill(T::zero());
                    } else {
                        // S₀ x = B⁻¹ x + Vᵀ D V x. For off-diagonal entries V's
                        // √2 cancels the unpacking factor in svec.
                        let (h, k) = x[m..].split_at(m);
                        for j in 0..n {
                            for (i, &l) in lam.iter().enumerate() {
                                let e = tri(i.min(j), i.max(j));
                                let u = l.mul_add(h[e], -k[e]);
                                a[i + j * n] = if i == j { T::SQRT_2() * u } else { u };
                            }
                        }
                        apply_column_blocks(n, kernels, a, b);
                        let (u, v) = y[m..].split_at_mut(m);
                        for (j, &l) in lam.iter().enumerate() {
                            for (i, &z) in lam[..=j].iter().enumerate() {
                                let e = tri(i, j);
                                let (p, q) = (b[i + j * n], b[j + i * n]);
                                let (s, r) = if i == j {
                                    (T::SQRT_2() * p * z, T::SQRT_2() * p)
                                } else {
                                    (z.mul_add(p, l * q), p + q)
                                };
                                u[e] = h[e] + s;
                                v[e] = k[e] / (z * l) - r;
                            }
                        }
                    }
                    self.rows().from_eigen_cached(y, Some(q_cache));
                },
            );
            for v in y {
                *v *= self.data.μ;
            }
        }
    }
}

#[test]
fn sparse_columns_agree_with_full_hessian_products() {
    use num_traits::{FromPrimitive, One, Zero};
    use sdpx_arithmetic::{Bits256 as F, Scalar};
    let n = 7;
    let m = triangular_number(n);
    let mut s = vec![F::zero(); 3 * m];
    let mut cone = OpRelEntropyCone::<F>::new(n);
    for (i, x) in s.iter_mut().enumerate() {
        *x = F::from_f64((i % 11) as f64 / 1024.).unwrap();
    }
    for j in 0..n {
        s[tri(j, j)] += F::one();
        s[m + tri(j, j)] += F::one();
        s[2 * m + tri(j, j)] += F::from_f64(0.75 + j as f64 / 9.).unwrap();
    }
    assert!(cone.update_scaling(&s, &s, F::from_f64(0.125).unwrap()));
    let product = cone.column_products();
    let mut out = vec![F::zero(); 3 * m];
    let mut expected = out.clone();
    for step in [1, 5, 27, 43, 99] {
        let mut x = vec![F::zero(); 3 * m];
        let nz: Vec<_> = (0..3 * m).step_by(step).collect();
        for &i in &nz {
            x[i] = s[(i + 7) % s.len()];
        }
        cone.hess_mul(&mut expected, &x);
        product(&mut x, &mut out, &nz);
        let tol: F = "1e-65".parse().unwrap();
        assert!(out
            .iter()
            .zip(&expected)
            .all(|(&a, &b)| (a - b).abs() < tol));
    }
}

#[test]
fn dual_witness_and_decisions_agree_with_dense_schur() {
    use num_traits::{FromPrimitive, One, Zero};
    use sdpx_arithmetic::Bits256 as F;
    // The repeated eigenvalues exercise the confluent divided differences.
    for (n, seed) in [(3usize, 1usize), (7, 2), (11, 3)] {
        let m = triangular_number(n);
        let mut s = vec![F::zero(); 3 * m];
        for j in 0..n {
            for i in 0..j {
                s[tri(i, j)] = ((i * 7 + j * 13 + seed) % 11).as_T();
                s[tri(i, j)] *= F::from_f64(0.01).unwrap();
            }
            s[tri(j, j)] = F::from_f64(1.5).unwrap();
            s[m + tri(j, j)] = F::one();
            s[2 * m + tri(j, j)] = F::from_f64(0.5 + ((j + seed) % 5) as f64 * 0.75).unwrap();
        }
        let mut o = Oracle::new(n, &s).unwrap();
        let z: Vec<F> = (0..3 * m)
            .map(|i| (((i * 47 + seed * 11) % 101) as f64 / 113. - 0.5).as_T())
            .collect();
        let (t, w, b) = o.dual_parts(&z);
        let q = o.schur_norm(w.clone()).unwrap();
        let tol: F = "1e-65".parse().unwrap();
        let eta: Vec<_> = (0..n * n)
            .map(|k| z[k] / F::from_f64(10.).unwrap())
            .collect();
        let rows = Curvature::new(&o);
        let mut by = vec![F::zero(); n * n];
        let mut br = vec![F::zero(); n * n];
        let (lower, upper) = rows.bounds(t, &w, &b, &eta, &rows.error_weights(), &mut by, &mut br);
        assert!(lower <= t + q + tol && upper + tol >= t + q);
        // wᵀS₀⁻¹w itself would require a dense n(n+1) factor.
        let delta: F = "1e-48".parse().unwrap();
        for (limit, expected) in [(t + q + delta, true), (t + q - delta, false)] {
            assert_eq!(rows.test(t, &w, &b, |v| v < limit), Some(expected));
        }
    }
}

#[test]
fn unresolved_jacobi_correction_uses_the_primal_form() {
    use num_traits::{One, Zero};
    use sdpx_arithmetic::Bits256 as F;
    // Here I + √d D √d rounds to I. The dual preconditioner is zero,
    // although S₀ is well conditioned and the primal test can decide.
    let s = ["1e100".parse().unwrap(), F::one(), F::one()];
    let mut o = Oracle::new(1, &s).unwrap();
    o.ensure_d2();
    let w = [F::one(), F::zero()];
    let b = [F::one(), F::one()];
    let above = |value| value < F::one() + F::one();
    assert_eq!(Curvature::new(&o).test(F::zero(), &w, &b, above), None);
    assert!(o.dual_ok_free(F::zero(), &w, &b, above));
    assert!(!o.dual_ok_free(F::zero(), &w, &b, |value| value
        < F::one() / (F::one() + F::one())));
}
