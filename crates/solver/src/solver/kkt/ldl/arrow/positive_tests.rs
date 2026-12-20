use crate::solver::kkt::ldl::{dense_block::DenseBlockSolver, qdldl::QDLDLDirectLDLSolver};
use sdpx_arithmetic::Bits128;

// The shared variables include the first and last positive ids. Private
// families are interleaved. Family 0 in the saddle fixture only meets the
// shared variables through the equations.
pub(crate) fn shared_kkt<T: FloatT>(
    families: usize,
    width: usize,
    shared: usize,
    equations: usize,
) -> (CscMatrix<T>, Vec<i8>, Vec<usize>) {
    let p = families * width + shared;
    let n = p + equations;
    let border: Vec<_> = (0..shared)
        .map(|i| i * (p - 1) / (shared - 1).max(1))
        .collect();
    let mut family = vec![None; p];
    let mut private = 0;
    for (i, slot) in family.iter_mut().enumerate() {
        if border.binary_search(&i).is_err() {
            *slot = Some((private % families, private / families));
            private += 1;
        }
    }
    let mut signs = vec![1i8; n];
    signs[p..].fill(-1);
    let mut ptr = vec![0];
    let mut rows = Vec::new();
    let mut vals = Vec::new();
    for j in 0..n {
        for i in 0..=j {
            let edge = if j < p {
                match (family[i], family[j]) {
                    (Some((a, _)), Some((b, _))) => a == b,
                    (Some((a, _)), None) | (None, Some((a, _))) => equations == 0 || a != 0,
                    _ => true,
                }
            } else if i < p {
                let e = j - p;
                e >= families
                    || if e == 0 {
                        family[i].is_none_or(|(a, _)| a == 0)
                    } else {
                        family[i] == Some((e, width - 1))
                    }
            } else {
                i == j
            };
            if edge {
                rows.push(i);
                let val = if i == j {
                    8. * signs[i] as f64
                } else {
                    ((i * 3 + j * 7) % 5 + 1) as f64 / 4096.
                };
                vals.push(T::from_f64(val).unwrap());
            }
        }
        ptr.push(rows.len());
    }
    (CscMatrix::new(n, n, ptr, rows, vals), signs, border)
}

pub(crate) fn shared_rhs<T: FloatT>(n: usize, cols: usize) -> Vec<T> {
    (0..cols * n)
        .map(|i| T::from_i32(((i * 17 + 11 * (i / n)) % 61) as i32 - 29).unwrap())
        .collect()
}

pub(crate) fn check_shared_solves<T: FloatT>(k: &CscMatrix<T>, b: &[T], x: &[T], reference: &[T]) {
    assert_eq!(b.len(), x.len());
    assert_eq!(b.len(), reference.len());
    let tol = T::from_i32(10)
        .unwrap()
        .powi(if T::IS_MPFR { -35 } else { -13 });
    for ((rhs, sol), other) in b
        .chunks_exact(k.n)
        .zip(x.chunks_exact(k.n))
        .zip(reference.chunks_exact(k.n))
    {
        for u in [sol, other] {
            let mut r = rhs.to_vec();
            k.sym_up().symv(&mut r, u, -T::one(), T::one());
            assert!(rhs.norm_inf() > T::zero() && r.is_finite());
            let err = r.norm_inf() / rhs.norm_inf();
            assert!(err < tol, "residual {err} >= {tol}");
        }
        let mut diff = sol.to_vec();
        diff.axpby(-T::one(), other, T::one());
        assert!(other.norm_inf() > T::zero() && diff.is_finite());
        let err = diff.norm_inf() / other.norm_inf();
        assert!(err < tol, "solution error {err} >= {tol}");
    }
}

fn positive_cases<T: FloatT>() {
    let settings = CoreSettings::<T>::default();
    for (g, s, m) in [(80, 40, 0), (88, 32, 64)] {
        let (mut k, signs, shared) = shared_kkt::<T>(4, g, s, m);
        let plan = ArrowLDLSolver::plan(&k, &signs, 0, &mut None).unwrap();
        if m == 0 {
            assert_eq!(plan.work3, 6_720_000);
        }
        let mut arrow = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
        assert_eq!(arrow.leaves.len(), 4);
        assert_eq!(arrow.trunk, [shared, (k.n - m..k.n).collect()].concat());
        let mut dirs = [0; 2];
        for j in 0..k.n - m {
            for &i in &k.rowval[k.colptr[j]..k.colptr[j + 1]] {
                if (arrow.owner[i] == usize::MAX) != (arrow.owner[j] == usize::MAX) {
                    dirs[(arrow.owner[i] == usize::MAX) as usize] += 1;
                }
            }
        }
        assert!(dirs.iter().all(|&count| count > 0));
        let mut widths = Vec::new();
        for leaf in &arrow.leaves {
            assert_eq!(leaf.ids.len(), g);
            widths.push(leaf.coupled.len());
        }
        widths.sort_unstable();
        assert_eq!(
            widths,
            if m == 0 {
                vec![40; 4]
            } else {
                vec![61, 93, 93, 93]
            }
        );
        let mut qd = QDLDLDirectLDLSolver::new(&k, &signs, &settings, None);
        let mut auto = T::auto_ldlsolver(&k, &signs, &settings, None);
        assert_eq!(auto.linear_solver_info().name, "arrow");
        let mut pinned = settings.clone();
        pinned.direct_solve_method = "qdldl".into();
        assert_eq!(
            T::get_ldlsolver_config(&pinned).1(&k, &signs, &pinned, None)
                .linear_solver_info()
                .name,
            "qdldl"
        );
        let cols = 3;
        let rhs = shared_rhs(k.n, cols);
        let indices: Vec<_> = (0..k.nnz()).rev().collect();
        for threads in [1, 2] {
            let pool = (threads > 1).then(|| {
                Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap(),
                )
            });
            arrow.set_pool(pool.clone());
            auto.set_pool(pool);
            for round in 0..if m == 0 { 1 } else { 2 } {
                // Change both B orientations, the shared block, diagonal and equations.
                for (pos, a) in k.nzval.iter_mut().enumerate() {
                    let plus = (pos + round + threads) % 3 == 0;
                    *a += T::from_f64(if plus { 1. / 32768. } else { -1. / 65536. }).unwrap();
                }
                let values: Vec<_> = indices.iter().map(|&i| k.nzval[i]).collect();
                let mut reference = vec![T::zero(); rhs.len()];
                let mid = indices.len() / 2;
                for solver in [
                    &mut qd as &mut dyn DirectLDLSolver<T>,
                    &mut arrow,
                    &mut *auto,
                ] {
                    solver.update_values(&indices[..mid], &values[..mid]);
                    solver.update_from_kkt(&k, &indices[mid..]);
                    assert!(solver.refactor(&k));
                }
                assert!(arrow.use_arrow && arrow.fallback.is_none());
                assert_eq!(auto.linear_solver_info().name, "arrow");
                qd.solve_many(&k, &mut reference, &mut rhs.clone(), cols);
                let mut x = vec![T::nan(); rhs.len()];
                let mut b = rhs.clone();
                arrow.solve_many(&k, &mut x, &mut b, cols);
                assert_eq!(b, rhs);
                check_shared_solves(&k, &rhs, &x, &reference);
                auto.solve(&k, &mut x[..k.n], &mut b[..k.n]);
                check_shared_solves(&k, &rhs[..k.n], &x[..k.n], &reference[..k.n]);
                assert_eq!(auto.linear_solver_info().name, "arrow");
            }
        }
    }
}

#[test]
fn positive_separator_f64() {
    let (k, signs, _) = shared_kkt::<f64>(4, 88, 32, 64);
    assert_eq!(
        DenseBlockSolver::eligible(&k, &signs, &CoreSettings::default(), &mut None),
        Some(384)
    );
    positive_cases::<f64>();
}

#[test]
fn positive_separator_bits128() {
    positive_cases::<Bits128>();
}

fn check_signed_and_local<T: FloatT>(mpi: Option<crate::MpiContext>) {
    let (k, signs, _) = shared_kkt::<T>(4, 88, 32, 64);
    let mut perm: Vec<_> = (0..k.n).collect();
    for j in 0..64 {
        perm.swap(384 + j, 7 * j + 1);
    }
    let mut revsign = vec![0; k.n];
    let (mut row, mut col, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..k.n {
        revsign[perm[j]] = -signs[j];
        for p in k.colptr[j]..k.colptr[j + 1] {
            let i = perm[k.rowval[p]];
            row.push(i.min(perm[j]));
            col.push(i.max(perm[j]));
            vals.push(-k.nzval[p]);
        }
    }
    let mut k = CscMatrix::new_from_triplets(k.n, k.n, row, col, vals);
    let mut settings = CoreSettings::<T>::default();
    settings.dynamic_regularization_enable = true;
    let mut neg = ArrowLDLSolver::try_negated(&k, &revsign, &settings, None, 0).unwrap();
    let mut auto = T::auto_ldlsolver(&k, &revsign, &settings, None);
    assert_eq!(auto.linear_solver_info().name, "negated_arrow");
    assert_eq!(neg.inner.leaves.len(), 4);
    let bs = &neg.inner.border_signs;
    assert!(bs.windows(2).any(|w| w[0] < w[1]) && bs.windows(2).any(|w| w[0] > w[1]));
    for (&j, &s) in neg.inner.trunk.iter().zip(bs) {
        assert_eq!(s, -revsign[j]);
    }
    if let Some(world) = mpi {
        neg.set_world(world);
        auto.set_world(world);
        assert!(neg.inner.ranks.is_some());
    }
    let cols = 3;
    let b = shared_rhs(k.n, cols);
    let mut reference = vec![T::zero(); b.len()];
    let mut x = reference.clone();
    for round in 0..2 {
        let mut qd = QDLDLDirectLDLSolver::new(&k, &revsign, &settings, None);
        assert!(qd.refactor(&k));
        qd.solve_many(&k, &mut reference, &mut b.clone(), cols);
        let serial = mpi.map(|_| {
            let mut local = ArrowLDLSolver::try_negated(&k, &revsign, &settings, None, 0).unwrap();
            assert!(local.inner.ranks.is_none() && local.refactor(&k));
            let mut batch = vec![T::zero(); b.len()];
            let mut first = vec![T::zero(); k.n];
            local.solve_many(&k, &mut batch, &mut b.clone(), cols);
            local.solve(&k, &mut first, &mut b[..k.n].to_vec());
            (batch, first)
        });
        for a in [&mut neg as &mut dyn DirectLDLSolver<T>, &mut *auto] {
            let mut rhs = b.clone();
            assert!(a.refactor(&k));
            assert_eq!(a.linear_solver_info().name, "negated_arrow");
            a.solve_many(&k, &mut x, &mut rhs, cols);
            assert_eq!(rhs, b);
            check_shared_solves(&k, &b, &x, &reference);
            if let Some((batch, _)) = &serial {
                assert_eq!(&x, batch);
            }
            a.solve(&k, &mut x[..k.n], &mut rhs[..k.n]);
            if let Some((_, first)) = &serial {
                assert_eq!(&x[..k.n], &first[..]);
            }
            assert_eq!(rhs, b);
            check_shared_solves(&k, &b[..k.n], &x[..k.n], &reference[..k.n]);
        }
        if round == 0 {
            for v in k.nzval.iter_mut().step_by(7) {
                *v *= T::from_f64(0.75).unwrap();
            }
        }
    }
    if mpi.is_some() {
        return;
    }
    // A local solver, unlike a generic one, must route both CSC orientations
    // through its cached ValuePlan. Use an arbitrary order with a repeated slot.
    let signs = neg.inner.signs.clone();
    let mut local = ArrowLDLSolver::from_groups(
        &k,
        signs.clone(),
        &settings,
        neg.inner.leaves.iter().map(|l| l.ids.clone()).collect(),
        neg.inner.trunk.clone(),
        true,
    );
    local.set_pool(Some(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    )));
    let mut indices: Vec<_> = (0..k.nnz()).rev().collect();
    assert!(indices.len() > VALUE_PLAN_MIN);
    indices.push(indices[0]);
    for pass in 0..2 {
        for a in &mut k.nzval {
            *a = if pass == 0 {
                -*a
            } else {
                *a * T::from_f64(0.875).unwrap()
            };
        }
        let mut values: Vec<_> = indices.iter().map(|&p| k.nzval[p]).collect();
        values[0] = T::nan(); // overwritten by the repeated, final slot
        local.update_values(&indices, &values);
        assert_eq!(local.value_plans.len(), 1);
        assert!(local.refactor(&k) && local.use_arrow);
        assert_eq!(local.linear_solver_info().name, "local_cone_arrow");
        let mut qd = QDLDLDirectLDLSolver::new(&k, &signs, &settings, None);
        assert!(qd.refactor(&k));
        qd.solve_many(&k, &mut reference, &mut b.clone(), cols);
        local.solve_many(&k, &mut x, &mut b.clone(), cols);
        check_shared_solves(&k, &b, &x, &reference);
    }
}

#[test]
fn positive_separator_signed_and_local() {
    check_signed_and_local::<f64>(None);
    check_signed_and_local::<Bits128>(None);
}

// A zero first separator pivot is nonsingular together with its neighbor.
// The prescribed QDLDL ordering eliminates that neighbor first.
fn fallback_border<T: FloatT>() {
    let (mut k, signs, shared) = shared_kkt::<T>(4, 80, 40, 0);
    let mut settings = CoreSettings::<T>::default();
    settings.dynamic_regularization_enable = false;
    let mut perm: Vec<_> = (0..k.n).collect();
    perm.swap(0, shared[1]);
    let mut a = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
    a.fallback_perm = Some(perm.clone());
    let rev: Vec<_> = signs.iter().map(|s| -*s).collect();
    let mut flip = ArrowLDLSolver::try_negated(&k, &rev, &settings, Some(perm), 0).unwrap();
    let mut rhs = shared_rhs(k.n, 2);
    let backup = rhs.clone();
    let mut x = vec![T::zero(); rhs.len()];
    k.nzval.fill(T::zero());
    for j in 1..k.n {
        k.nzval[k.colptr[j + 1] - 1] = T::from_i32(8).unwrap();
    }
    for value in [1, 2, 0] {
        k.nzval[k.colptr[shared[1]]] = T::from_i32(value).unwrap();
        k.nzval[0] = if value == 0 { T::one() } else { T::zero() };
        assert!(a.refactor(&k));
        assert_eq!(a.use_arrow, value == 0);
        assert_eq!(
            a.linear_solver_info().name,
            if value == 0 { "arrow" } else { "qdldl" }
        );
        a.solve_many(&k, &mut x, &mut rhs, 2);
        check_shared_solves(&k, &rhs, &x, &x);
        k.nzval.negate();
        assert!(flip.refactor(&k));
        assert_eq!(flip.inner.use_arrow, value == 0);
        assert_eq!(
            flip.linear_solver_info().name,
            if value == 0 {
                "negated_arrow"
            } else {
                "negated_qdldl"
            }
        );
        flip.solve_many(&k, &mut x, &mut rhs, 2);
        assert_eq!(rhs, backup);
        check_shared_solves(&k, &rhs, &x, &x);
        k.nzval.negate();
    }
    let (mut k, signs, shared) = shared_kkt::<T>(4, 88, 32, 64);
    settings.dynamic_regularization_enable = true;
    settings.dynamic_regularization_eps = T::from_f64(0.01).unwrap();
    settings.dynamic_regularization_delta = T::from_f64(0.125).unwrap();
    let mut a = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
    k.nzval.fill(T::zero());
    for j in 0..k.n {
        if j != shared[0] && j != 384 {
            k.nzval[k.colptr[j + 1] - 1] = T::from_i8(signs[j]).unwrap();
        }
    }
    assert!(a.refactor(&k) && a.use_arrow);
    assert_eq!(a.regularize_count, 2);
    assert_eq!(a.tf.dinv[0], T::from_i32(8).unwrap());
    assert_eq!(a.tf.dinv[32], T::from_i32(-8).unwrap());
}

#[test]
fn positive_separator_fallback() {
    fallback_border::<f64>();
    fallback_border::<Bits128>();
}

#[test]
fn scalar_gram_panel_updates_and_rhs_match_qdldl() {
    type T = sdpx_arithmetic::Bits512;
    use sdpx_arithmetic::Scalar;
    let (mut k, signs, _) = shared_kkt::<T>(272, 1, 27, 0);
    let cfg = CoreSettings::<T>::default();
    let mut a = ArrowLDLSolver::try_new(&k, &signs, &cfg, 0).unwrap();
    let mut ref_ldl = QDLDLDirectLDLSolver::new(&k, &signs, &cfg, None);
    assert!(a.prefer_direct_factor());
    for threads in [1, 3] {
        let pool = (threads > 1).then(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap(),
            )
        });
        a.set_pool(pool);
        for (i, v) in k.nzval.iter_mut().enumerate() {
            if i % 7 == 0 {
                *v += T::from_f64(0.00001).unwrap();
            }
        }
        assert!(a.refactor(&k) && a.use_arrow);
        let ix: Vec<_> = (0..k.nnz()).collect();
        ref_ldl.update_values(&ix, &k.nzval);
        assert!(ref_ldl.refactor(&k));
        for cols in [1, 2, 3] {
            let b = shared_rhs(k.n, cols);
            let mut z = vec![T::zero(); k.n * cols];
            let mut x = z.clone();
            ref_ldl.solve_many(&k, &mut z, &mut b.clone(), cols);
            a.solve_many(&k, &mut x, &mut b.clone(), cols);
            for (sol, rhs) in x.chunks(k.n).zip(b.chunks(k.n)) {
                let mut err = rhs.to_vec();
                let one = T::from_i32(1).unwrap();
                k.sym_up().symv(&mut err, sol, -one, one);
                assert!(err.norm_inf() < T::from_i32(2).unwrap().powi(-430));
                let mut one_x = vec![T::zero(); k.n];
                a.solve(&k, &mut one_x, &mut rhs.to_vec());
                assert_eq!(one_x, sol);
            }
            check_shared_solves(&k, &b, &x, &z);
        }
    }
}
