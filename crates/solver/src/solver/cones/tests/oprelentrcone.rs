use super::*;

#[test]
fn wide_triangular_products_keep_the_serial_rounding_order() {
    verify_triangular_products(211);
    verify_triangular_products(277); // panels with an uneven tail
}

fn verify_triangular_products(n: usize) {
    use num_traits::{FromPrimitive, Zero};
    use sdpx_arithmetic::{Bits256 as F, Scalar};
    let mut l = vec![F::zero(); n * n];
    for j in 0..n {
        for i in j..n {
            l[j * n + i] = F::from_f64(if i == j {
                1.1 + j as f64 / 997.0
            } else {
                ((17 * i + 23 * j) % 43) as f64 / 10430.0 - 0.0021
            })
            .unwrap();
            l[i * n + j] = l[j * n + i];
        }
    }
    // Strictly diagonally dominant input. Check the product against the
    // original matrix independently of the factor's storage convention.
    let a = l.clone();
    assert!(schur_cholesky(n, &mut l));
    let x: Vec<_> = (0..n)
        .map(|i| F::from_f64(i as f64 / 98.3 - 1.0).unwrap())
        .collect();
    let run = || {
        let mut y = vec![F::zero(); n];
        let mut z = y.clone();
        cholesky_apply(n, &l, &x, &mut y);
        cholesky_solve(n, &l, &y, &mut z);
        let q = cholesky_norm(n, &l, x.clone());
        (y, z, q)
    };
    let serial = run();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    assert_eq!(serial, pool.install(run));
    let tol: F = "1e-70".parse().unwrap();
    for (col, &y) in a.chunks_exact(n).zip(&serial.0) {
        assert!((F::dot_slices(col, &x) - y).abs() < tol);
    }
    assert!(serial.1.iter().zip(&x).all(|(&a, &b)| (a - b).abs() < tol));
    let mut inv_x = vec![F::zero(); n];
    cholesky_solve(n, &l, &x, &mut inv_x);
    assert!((serial.2 - F::dot_slices(&x, &inv_x)).abs() < tol);
}

#[test]
fn spectral_separator_solves_the_original_schur_system() {
    use num_traits::Zero;
    use sdpx_arithmetic::{inner_parallel::Guard, Bits256 as F, Scalar};
    let n = 17; // unequal independent panels
    let d = n * (n + 1);
    let mut s = point(n, 55);
    for part in s.chunks_exact_mut(d / 2) {
        for j in 0..n {
            for i in 0..j {
                part[tri(i, j)] *= 0.125;
            }
        }
    }
    let s: Vec<F> = s.iter().map(|&x| x.as_T()).collect();
    let mut oracle = Oracle::new(n, &s).unwrap();
    let mut a = oracle.schur_matrix_lower();
    for j in 0..d {
        for i in 0..j {
            a[i + j * d] = a[j + i * d];
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let factor = pool.install(|| {
        let _guard = Guard::enter();
        oracle.schur_factor().unwrap()
    });
    assert_eq!(factor.order.len(), d);
    let x: Vec<F> = (0..d)
        .map(|i| (i as f64 / d as f64 - 0.25).as_T())
        .collect();
    let b: Vec<_> = a
        .chunks_exact(d)
        .map(|col| F::dot_slices(col, &x))
        .collect();
    let mut out = vec![F::zero(); d];
    let tol: F = "1e-68".parse().unwrap();
    let close = |a: &[F], b: &[F]| assert!(a.iter().zip(b).all(|(&x, &y)| (x - y).abs() < tol));
    factor.transform(&mut x.clone(), &mut out, cholesky_apply);
    close(&b, &out);
    factor.transform(&mut b.clone(), &mut out, cholesky_solve);
    close(&x, &out);
    let q = oracle.schur_norm(b.clone()).unwrap();
    assert!((q - F::dot_slices(&x, &b)).abs() < tol);
    let inv = factor.inverse(d).unwrap();
    for (col, &val) in inv.chunks_exact(d).zip(&x) {
        assert!((F::dot_slices(col, &b) - val).abs() < tol);
    }
}

// Deterministic interior point: X, Y = I + small symmetric perturbations,
// T = D(X, Y) + margin·I (built through the oracle's own Ẑ shift).
fn point(n: usize, seed: u64) -> Vec<f64> {
    let m = n * (n + 1) / 2;
    let mut state = seed;
    let mut rnd = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut s = vec![0.0; 3 * m];
    for part in 1..3 {
        for j in 0..n {
            for i in 0..=j {
                let v = 0.3 * rnd();
                s[part * m + tri(i, j)] = if i == j {
                    1.0 + 0.4 * (part as f64) * (j as f64 + 1.0) / n as f64 + v
                } else {
                    v
                };
            }
        }
    }
    // T: large enough diagonal that T − D ≻ 0
    for j in 0..n {
        for i in 0..=j {
            s[tri(i, j)] = if i == j {
                2.5 + 0.2 * rnd()
            } else {
                0.2 * rnd()
            };
        }
    }
    s
}

fn direction(n: usize, seed: u64) -> Vec<f64> {
    let mut d = point(n, seed);
    d.iter_mut().for_each(|v| *v -= 0.7);
    d
}

#[test]
fn gradient_and_hessian_match_differences() {
    for n in [1usize, 2, 4, 6] {
        let s = point(n, 7 + n as u64);
        let d = direction(n, 101 + n as u64);
        let mut o = Oracle::new(n, &s).expect("interior");
        let dim = s.len();
        let mut g = vec![0.0; dim];
        o.gradient(&mut g);
        let h = 1e-6;
        let at = |t: f64| {
            let p: Vec<f64> = s.iter().zip(&d).map(|(a, b)| a + t * b).collect();
            Oracle::new(n, &p).unwrap()
        };
        let fd = (at(h).barrier - at(-h).barrier) / (2.0 * h);
        let an: f64 = g.iter().zip(&d).map(|(a, b)| a * b).sum();
        assert!(
            (fd - an).abs() <= 1e-6 * (1.0 + an.abs()),
            "n={n} grad {fd} vs {an}"
        );
        // Hessian product against the gradient difference
        let mut hd = vec![0.0; dim];
        o.hess_prod(&d, &mut hd);
        let (mut gp, mut gm) = (vec![0.0; dim], vec![0.0; dim]);
        at(h).gradient(&mut gp);
        at(-h).gradient(&mut gm);
        let scale = hd.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for k in 0..dim {
            let fd = (gp[k] - gm[k]) / (2.0 * h);
            assert!(
                (fd - hd[k]).abs() <= 1e-5 * (1.0 + scale),
                "n={n} k={k} {fd} vs {}",
                hd[k]
            );
        }
        // log-homogeneity: ⟨g, s⟩ = −ν and H s = −g
        let gs: f64 = g.iter().zip(&s).map(|(a, b)| a * b).sum();
        assert!((gs + 3.0 * n as f64).abs() < 1e-9, "n={n} <g,s> {gs}");
        let mut hs = vec![0.0; dim];
        o.hess_prod(&s, &mut hs);
        for k in 0..dim {
            assert!(
                (hs[k] + g[k]).abs() < 1e-8 * (1.0 + g[k].abs()),
                "n={n} Hs+g at {k}"
            );
        }
    }
}

#[test]
fn factored_scaling_inverts_hessian() {
    for n in [1usize, 2, 3, 5] {
        let s = point(n, 31 + n as u64);
        let mut o = Oracle::new(n, &s).unwrap();
        let dim = s.len();
        let mu = 0.37;
        let mut cone = OpRelEntropyCone::<f64>::new(n);
        assert!(cone.update_scaling(&s, &s, mu, ScalingStrategy::Dual));
        let (mut e, mut col, mut back) = (vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]);
        for j in 0..dim {
            e.fill(0.0);
            e[j] = 1.0;
            o.hess_prod(&e, &mut col);
            col.iter_mut().for_each(|v| *v *= mu);
            cone.mul_Hs(&mut back, &col, &mut []);
            for i in 0..dim {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((back[i] - want).abs() < 1e-8, "n={n} ({i},{j}) {}", back[i]);
            }
        }
        // N⁻¹·Hs·N⁻ᵀ is the packed KKT block D
        let mut packed = vec![0.0; dim * (dim + 1) / 2];
        cone.get_Hs(&mut packed);
        let rows = cone.rows().clone();
        let mut v = vec![0.0; dim];
        for j in 0..dim {
            v.fill(0.0);
            v[j] = 1.0;
            rows.from_eigen(&mut v);
            cone.mul_Hs(&mut back, &v, &mut []);
            rows.to_eigen(&mut back);
            for i in 0..dim {
                let (a, b) = (i.min(j), i.max(j));
                let want = packed[b * (b + 1) / 2 + a];
                assert!(
                    (back[i] - want).abs() < 1e-9 * (1.0 + want.abs()),
                    "n={n} D({i},{j})"
                );
            }
        }
    }
}

#[test]
fn dual_bound_is_upper_and_tight_on_central_path() {
    for n in [1usize, 2, 4] {
        let s = point(n, 57 + n as u64);
        let mut o = Oracle::new(n, &s).unwrap();
        let mut cone = OpRelEntropyCone::<f64>::new(n);
        assert!(cone.update_scaling(&s, &s, 1.0, ScalingStrategy::Dual));
        let mut hz = vec![0.0; s.len()];
        let mut quad = |z: &[f64]| -> f64 {
            cone.mul_Hs(&mut hz, z, &mut []);
            hz.iter().zip(z).map(|(a, b)| a * b).sum()
        };
        let mut g = vec![0.0; s.len()];
        o.gradient(&mut g);
        let z: Vec<f64> = g.iter().map(|v| -2.0 * v).collect();
        let (b, q) = (o.dual_form(&z, false).unwrap(), quad(&z));
        assert!((b - q).abs() < 1e-8 * q, "n={n} central {b} vs {q}");
        assert!((q - 4.0 * 3.0 * n as f64).abs() < 1e-8 * q);
        for seed in 0..5u64 {
            let z = direction(n, 900 + seed);
            let (b, q) = (o.dual_form(&z, false).unwrap(), quad(&z));
            assert!(b >= q * (1.0 - 1e-10), "n={n} bound {b} < {q}");
            let e = o.dual_form(&z, true).unwrap();
            assert!((e - q).abs() < 1e-9 * q, "n={n} exact {e} vs {q}");
            for limit in [q * (1.0 - 1e-7), q * (1.0 + 1e-7)] {
                let mut trial = Oracle::new(n, &s).unwrap();
                assert_eq!(
                    trial.dual_ok(&z, |v| v < limit, &mut 0, (&[], &SchurFactor::default())),
                    q < limit
                );
            }
        }
    }
}

#[test]
fn dual_ok_keeps_cheap_bound_lazy() {
    let n = 4;
    let s = point(n, 61);
    let mut o = Oracle::new(n, &s).unwrap();
    let mut z = vec![0.0; s.len()];
    o.gradient(&mut z);
    z.iter_mut().for_each(|v| *v = -*v);
    let sz = s.dot(&z);
    let mut cur = Oracle::new(n, &s).unwrap();
    let s0l = cur.schur_factor().unwrap();
    assert!(o.dual_ok(
        &z,
        |q| (3 * n - 1) as f64 * q < sz * sz,
        &mut 0,
        (&cur.p, &s0l)
    ));
    // At z = −∇f the epigraph contributes n, the diagonal subspace 2n.
    // A limit between those values and the full 3n needs no factor or CG.
    assert!(!o.dual_ok(&z, |q| q < (2 * n) as f64, &mut 0, (&cur.p, &s0l)));
    assert!(o.d2.is_empty() && o.vaa.is_empty() && o.s0l.is_none());
}

#[test]
fn dual_ok_rejects_opposite_diagonal_directions_before_factorization() {
    let n = 2;
    let m = triangular_number(n);
    let mut s = vec![0.0; 3 * m];
    let mut z = vec![0.0; 3 * m];
    for i in 0..n {
        let j = tri(i, i);
        s[j] = 1.0;
        s[m + j] = 1.0;
        s[2 * m + j] = 1.0;
        z[m + j] = 1.0;
        z[2 * m + j] = -1.0;
    }
    // X = Y = Z = I. Opposite diagonal components have curvature three.
    let mut oracle = Oracle::<f64>::new(n, &s).unwrap();
    assert!(!oracle.dual_ok(
        &z,
        |q| q < n as f64 / 2.0,
        &mut 0,
        (&[], &SchurFactor::default())
    ));
    assert!(oracle.d2.is_empty() && oracle.s0l.is_none());
}

#[test]
fn dual_ok_matches_factor_near_threshold() {
    fn check<T: FloatT>() {
        let separation = T::epsilon().sqrt().sqrt();
        for n in [4usize, 6] {
            let m = triangular_number(n);
            // T − D = margin·I, safely above rounding even for binary64.
            for margin in [1.0, 1.0 / 1024.0, 1.0 / 16777216.0] {
                let mut s = vec![T::zero(); 3 * m];
                for j in 0..n {
                    s[tri(j, j)] = margin.as_T();
                    s[m + tri(j, j)] = T::one();
                    s[2 * m + tri(j, j)] = T::one();
                }
                // This Schur eigenvector finishes CG in one step; a generic
                // covector also exercises the factor fallback near its limit.
                let mut eigen = vec![T::zero(); 3 * m];
                eigen[m] = T::one();
                eigen[2 * m] = -T::one();
                let generic = direction(n, 911 + n as u64)
                    .into_iter()
                    .map(|v| v.as_T())
                    .collect();
                for (probe, z) in [eigen, generic].into_iter().enumerate() {
                    let mut factor = Oracle::new(n, &s).unwrap();
                    let exact = factor.dual_form(&z, true).unwrap();
                    let s0l = factor.schur_factor().unwrap();
                    for sign in [-T::one(), T::one()] {
                        let limit = exact * (T::one() + sign * separation);
                        let mut cg = Oracle::new(n, &s).unwrap();
                        assert_eq!(
                            cg.dual_ok(&z, |q| q < limit, &mut 0, (&factor.p, &s0l)),
                            exact < limit,
                            "n={n} margin={margin} probe={probe}"
                        );
                        // binary64 factors without CG
                        if probe == 0 && sign > T::zero() && T::IS_MPFR {
                            assert!(
                                !cg.d2.is_empty() && cg.s0l.is_none(),
                                "CG must decide the eigenvector probe"
                            );
                        }
                    }
                }
            }
        }
    }
    check::<f64>();
    check::<sdpx_arithmetic::MpFloat<2>>();
}

#[test]
fn affine_estimate_uses_the_existing_factor_without_certifying_a_step() {
    use num_traits::{One, Zero};
    use sdpx_arithmetic::Bits256 as F;
    let mut cone = OpRelEntropyCone::<F>::new(3);
    let mut s = vec![F::zero(); cone.numel()];
    let mut z = s.clone();
    cone.unit_initialization(&mut z, &mut s);
    let one = F::one();
    let settings = CoreSettings::default();
    let dz: Vec<_> = z.iter().map(|v| -*v - *v).collect();
    // At the centre Hs z = s. This predictor would reverse the dual ray
    // at alpha = 1/2. Its estimate must stay on the positive side.
    assert_eq!(cone.affine_estimate(&dz, &s, &z, &s, &settings, one), None);
    assert!(cone.update_scaling(&s, &z, one, ScalingStrategy::Dual));
    let alpha = cone
        .affine_estimate(&dz, &s, &z, &s, &settings, one)
        .unwrap();
    assert!(alpha > F::zero() && alpha + alpha < one);
    assert_eq!(cone.take_certified(), F::zero());
    let mut zero_floor = settings.clone();
    zero_floor.min_terminate_step_length = F::zero();
    let off_center: Vec<_> = s.iter().map(|v| *v / (one + one)).collect();
    let correction: Vec<_> = s.iter().zip(&off_center).map(|(x, y)| -*x - *y).collect();
    // Collinear predictors cannot reach the target on this ray. Even
    // with the normal step cutoff disabled we must fall back promptly.
    assert!(cone
        .affine_estimate(&z, &correction, &z, &off_center, &zero_floor, one)
        .is_none());
    // A nonpositive quadratic coefficient must use the ordinary search.
    assert!(cone
        .affine_estimate(&z, &s, &z, &s, &settings, one)
        .is_none());
}

#[test]
fn unit_initialization_is_central() {
    for n in [1usize, 3] {
        let cone = OpRelEntropyCone::<f64>::new(n);
        let dim = cone.numel();
        let (mut z, mut s) = (vec![0.0; dim], vec![0.0; dim]);
        cone.unit_initialization(&mut z, &mut s);
        let o = Oracle::new(n, &s).unwrap();
        let mut g = vec![0.0; dim];
        o.gradient(&mut g);
        for k in 0..dim {
            assert!(
                (s[k] + g[k]).abs() < 1e-12,
                "n={n} s=-g at {k}: {} {}",
                s[k],
                g[k]
            );
        }
    }
}

#[test]
fn divided_differences_near_coincident_nodes() {
    // g = −log: g[a,b] → −1/a, g[a,b,c] → 1/(2a²)
    let a = 0.7f64;
    let b = a * (1.0 + 1e-9);
    let d1 = divided1(a, b, a.ln(), b.ln());
    assert!((d1 + 1.0 / (a * b).sqrt()).abs() < 1e-14);
    let v = [a, a * (1.0 + 1e-7), a * (1.0 - 2e-7)];
    let lns: Vec<f64> = v.iter().map(|x| x.ln()).collect();
    let d1f = |p: usize, q: usize| {
        if p == q {
            -1.0 / v[p]
        } else {
            divided1(v[p], v[q], lns[p], lns[q])
        }
    };
    let d2 = divided2(v, d1f);
    assert!((d2 - 0.5 / (a * a)).abs() < 1e-6 * d2);
    // well-separated nodes agree with the closed form 1/(abc)·(...) via recursion
    let w = [0.2f64, 1.3, 4.0];
    let lw: Vec<f64> = w.iter().map(|x| x.ln()).collect();
    let f1 = |p: usize, q: usize| -(lw[p] - lw[q]) / (w[p] - w[q]);
    let want = (f1(0, 1) - f1(1, 2)) / (w[0] - w[2]);
    let got = divided2(w, |p, q| if p == q { -1.0 / w[p] } else { f1(p, q) });
    assert!((got - want).abs() < 1e-14 * want.abs());
}

#[test]
fn third_order_matches_hessian_differences() {
    for n in [1usize, 2, 3] {
        let s = point(n, 211 + n as u64);
        let h = direction(n, 307 + n as u64);
        let mut cone = OpRelEntropyCone::<f64>::new(n);
        assert!(cone.update_scaling(&s, &s, 1.0, ScalingStrategy::Dual));
        let v = cone.third_order(&h).expect("interior");
        let e = 1e-5;
        let hp = |t: f64| {
            let p: Vec<f64> = s.iter().zip(&h).map(|(a, b)| a + t * b).collect();
            let mut o = Oracle::new(n, &p).unwrap();
            let mut out = vec![0.0; s.len()];
            o.hess_prod(&h, &mut out);
            out
        };
        let (a, b) = (hp(e), hp(-e));
        let scale = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let mixed = cone.third_mixed(&h, &h).expect("interior");
        let g = direction(n, 401 + n as u64);
        let (ab, ba) = (
            cone.third_mixed(&h, &g).unwrap(),
            cone.third_mixed(&g, &h).unwrap(),
        );
        for k in 0..s.len() {
            assert!(
                (mixed[k] - v[k]).abs() <= 1e-6 * (1.0 + scale),
                "n={n} k={k} mixed"
            );
            assert!(
                (ab[k] - ba[k]).abs() <= 1e-6 * (1.0 + ab[k].abs()),
                "n={n} k={k} symmetric"
            );
        }
        for k in 0..s.len() {
            let fd = (a[k] - b[k]) / (2.0 * e);
            assert!(
                (fd - v[k]).abs() <= 1e-5 * (1.0 + scale),
                "n={n} k={k} fd {fd} toa {}",
                v[k]
            );
        }
    }
}

#[test]
fn unit_schur_columns_match_dense() {
    for n in [1usize, 3, 5] {
        let s = point(n, 71 + n as u64);
        let mut o = Oracle::new(n, &s).unwrap();
        o.ensure_d2();
        let (nn, m) = (n * n, n * (n + 1) / 2);
        let mut e = vec![0.0; m];
        let (mut h, mut k) = (vec![0.0; nn], vec![0.0; nn]);
        let (mut a1, mut a2) = (vec![0.0; nn], vec![0.0; nn]);
        let mut ws = Vec::new();
        for j in 0..n {
            for i in 0..=j {
                for part in 0..2 {
                    e.fill(0.0);
                    e[tri(i, j)] = 1.0;
                    if part == 0 {
                        smat(n, &e, &mut h);
                        k.fill(0.0);
                    } else {
                        h.fill(0.0);
                        smat(n, &e, &mut k);
                    }
                    o.schur_apply(&h, &k, &mut a1, &mut a2, &mut ws);
                    let mut dense_col = vec![0.0; 2 * m];
                    svec(n, &a1, &mut dense_col[..m]);
                    svec(n, &a2, &mut dense_col[m..]);
                    let mut unit_col = vec![0.0; 2 * m];
                    o.schur_unit_column(part == 0, (i, j), &mut unit_col, false);
                    for (idx, (&d, &u)) in dense_col.iter().zip(&unit_col).enumerate() {
                        let tol = 1e-12 * d.abs().max(1.0);
                        assert!(
                            (d - u).abs() <= tol,
                            "n={n} ({i},{j}) part {part} idx={idx}: dense={d} unit={u}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn congruence_sparse_matches_dense_wide() {
    use num_traits::{FromPrimitive, One, Zero};
    use sdpx_arithmetic::Scalar;

    type W = sdpx_arithmetic::Bits256;
    for (n, active) in [(6usize, 3usize), (32usize, 20usize)] {
        let m = n * (n + 1) / 2;
        let b: Vec<W> = (0..n * n)
            .map(|idx| {
                let signed = ((idx * 37 + 13) % 29) as i64 - 14;
                W::from_i64(signed).unwrap() / W::from_i64(7).unwrap()
            })
            .collect();
        // Run two distinct patterns back to back to verify scratch zeroing.
        for shift in [0usize, 1usize] {
            let mut dense = vec![W::zero(); m];
            let mut nz = Vec::new();
            for j in 0..active {
                let col = (j + shift) % n;
                for i in 0..=j {
                    let row = (i + shift) % n;
                    let (lo, hi) = if row <= col { (row, col) } else { (col, row) };
                    let k = tri(lo, hi);
                    if (i + j + shift) % 3 != 0 {
                        let val = W::from_i64(((i * 11 + j * 5 + shift + 1) % 19) as i64 - 9)
                            .unwrap()
                            / W::from_i64(5).unwrap();
                        dense[k] = val;
                        nz.push(k);
                    }
                }
            }
            nz.sort_unstable();
            nz.dedup();
            let mut sparse = dense.clone();
            congruence_parts(n, &b, &mut dense, true);
            congruence_sparse(n, &b, None, &nz, 0, &mut sparse);
            let scale = dense
                .iter()
                .fold(W::zero(), |acc, &v| acc.max(v.abs()))
                .max(W::one());
            let tol = W::epsilon() * W::from_i64(64).unwrap() * scale;
            for k in 0..m {
                assert!(
                    (dense[k] - sparse[k]).abs() <= tol,
                    "n={n} shift={shift} k={k}: diff={}",
                    (dense[k] - sparse[k]).abs()
                );
            }
        }
    }
}

#[test]
#[ignore]
fn bench_ore_cones() {
    use crate::solver::cones::oprelentrlimitcone::{OpRelEntropyLimitCone, Oracle as LimitOracle};
    use num_traits::Zero;
    use sdpx_arithmetic::Bits256;
    use std::time::Instant;

    // 1. OpRelEntropyCone<Bits256> (n = 12, m2 = 156)
    let n = 12usize;
    let s_f64 = point(n, 42);
    let d_f64 = direction(n, 99);
    let s: Vec<Bits256> = s_f64.iter().map(|&v| v.as_T()).collect();
    let d: Vec<Bits256> = d_f64.iter().map(|&v| v.as_T()).collect();
    let z = s.clone();
    let mu: Bits256 = (0.37).as_T();

    let t0 = Instant::now();
    let mut o = Oracle::new(n, &s).unwrap();
    let t_new = t0.elapsed().as_secs_f64() * 1e3;

    let t0 = Instant::now();
    let mut s0 = o.schur_matrix_lower();
    let t_s0 = t0.elapsed().as_secs_f64() * 1e3;

    let m2 = n * (n + 1);
    let t0 = Instant::now();
    assert!(cholesky(m2, &mut s0));
    let t_chol = t0.elapsed().as_secs_f64() * 1e3;

    let t0 = Instant::now();
    let _inv = spd_inverse(m2, s0).unwrap();
    let t_inv = t0.elapsed().as_secs_f64() * 1e3;

    let mut cone = OpRelEntropyCone::<Bits256>::new(n);
    let t0 = Instant::now();
    assert!(cone.update_scaling(&s, &z, mu, ScalingStrategy::Dual));
    let t_upd = t0.elapsed().as_secs_f64() * 1e3;

    let mut y = vec![Bits256::zero(); s.len()];
    let t0 = Instant::now();
    for _ in 0..4 {
        cone.mul_Hs(&mut y, &d, &mut []);
    }
    let t_hs4 = t0.elapsed().as_secs_f64() * 1e3;

    let mut shift = vec![Bits256::zero(); s.len()];
    let mut step_z: Vec<Bits256> = d.iter().map(|&v| v * (1e-3).as_T()).collect();
    let mut step_s = step_z.clone();
    let t0 = Instant::now();
    cone.combined_ds_shift(&mut shift, &mut step_z, &mut step_s, mu * (0.1).as_T());
    let t_comb = t0.elapsed().as_secs_f64() * 1e3;

    println!(
        "ORE Bits256 (n={n}, m2={m2}): new={t_new:.2} ms, s0_mat={t_s0:.2} ms, chol={t_chol:.2} ms, inv={t_inv:.2} ms, upd={t_upd:.2} ms, 4x_hs={t_hs4:.2} ms, comb={t_comb:.2} ms"
    );

    // 2. OpRelEntropyLimitCone<Bits256> (n = 12, m = 4, k = 8, ny = 104)
    let (ln, lm) = (12usize, 4usize);
    let lk = ln - lm;
    let (tn, mk, tk) = (triangular_number(ln), lm * lk, triangular_number(lk));
    let mut ls = vec![Bits256::zero(); tn + mk + 2 * tk];
    let mut state = 12345u64;
    let mut rnd = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    for j in 0..ln {
        for i in 0..=j {
            ls[tri(i, j)] = if i == j {
                (3.0 + 0.3 * rnd()).as_T()
            } else {
                (0.2 * rnd()).as_T()
            };
        }
    }
    for e in 0..mk {
        ls[tn + e] = (0.5 * rnd()).as_T();
    }
    for part in 0..2 {
        let off = tn + mk + part * tk;
        for j in 0..lk {
            for i in 0..=j {
                let v = 0.25 * rnd();
                ls[off + tri(i, j)] = if i == j {
                    (1.0 + 0.4 * (part as f64) * (j as f64 + 1.0) / lk as f64 + v).as_T()
                } else {
                    v.as_T()
                };
            }
        }
    }
    let ld: Vec<Bits256> = (0..ls.len()).map(|_| (rnd() * 1e-3).as_T()).collect();
    let lz = ls.clone();

    let t0 = Instant::now();
    let mut lo = LimitOracle::new(ln, lm, &ls).unwrap();
    let lt_new = t0.elapsed().as_secs_f64() * 1e3;

    let t0 = Instant::now();
    let mut ls0 = lo.schur_matrix_lower();
    let lt_s0 = t0.elapsed().as_secs_f64() * 1e3;

    let ny = mk + 2 * tk;
    let t0 = Instant::now();
    assert!(cholesky(ny, &mut ls0));
    let lt_chol = t0.elapsed().as_secs_f64() * 1e3;

    let mut lcone = OpRelEntropyLimitCone::<Bits256>::new(ln, lm);
    let t0 = Instant::now();
    assert!(lcone.update_scaling(&ls, &lz, mu, ScalingStrategy::Dual));
    let lt_upd = t0.elapsed().as_secs_f64() * 1e3;

    let mut ly = vec![Bits256::zero(); ls.len()];
    let t0 = Instant::now();
    for _ in 0..4 {
        lcone.mul_Hs(&mut ly, &ld, &mut []);
    }
    let lt_hs4 = t0.elapsed().as_secs_f64() * 1e3;

    let mut lshift = vec![Bits256::zero(); ls.len()];
    let mut lsz = ld.clone();
    let mut lss = ld.clone();
    let t0 = Instant::now();
    lcone.combined_ds_shift(&mut lshift, &mut lsz, &mut lss, mu * (0.1).as_T());
    let lt_comb = t0.elapsed().as_secs_f64() * 1e3;

    println!(
        "ORE-Limit Bits256 (n={ln}, m={lm}, ny={ny}): new={lt_new:.2} ms, s0_mat={lt_s0:.2} ms, chol={lt_chol:.2} ms, upd={lt_upd:.2} ms, 4x_hs={lt_hs4:.2} ms, comb={lt_comb:.2} ms"
    );
}

#[test]
fn dense_ore_retry_omits_only_the_third_order_term() {
    let n = 3;
    let (s, z) = (point(n, 23), direction(n, 17));
    let (mut dz, mut ds) = (direction(n, 54), direction(n, 71));
    let mut cone = OpRelEntropyCone::<f64>::new(n);
    let (mu, sigma) = (0.7, 0.125);
    assert!(!cone.matrix_free());
    assert!(cone.update_scaling(&s, &z, mu, ScalingStrategy::Dual));
    let mut corrected = vec![0.0; s.len()];
    cone.combined_ds_shift(&mut corrected, &mut dz, &mut ds, sigma * mu);
    let mut expected = vec![0.0; s.len()];
    cone.mul_Hs(&mut expected, &z, &mut []);
    for (v, &si) in expected.iter_mut().zip(&s) {
        *v -= (1.0 + sigma) * si;
    }
    let mut shift = vec![f64::NAN; s.len()];
    cone.set_corrector(false);
    cone.combined_ds_shift(&mut shift, &mut dz, &mut ds, sigma * mu);
    assert_eq!(shift, expected);
    assert_ne!(shift, corrected);
    cone.set_corrector(true);
    cone.combined_ds_shift(&mut shift, &mut dz, &mut ds, sigma * mu);
    assert_eq!(shift, corrected);
}
