use sdpx_solver::{algebra::*, solver::*};

fn lp() -> (
    CscMatrix<f64>,
    Vec<f64>,
    CscMatrix<f64>,
    Vec<f64>,
    Vec<SupportedConeT<f64>>,
) {
    let p = CscMatrix::<f64>::zeros((3, 3));
    let mut a = CscMatrix::vcat(&CscMatrix::identity(3), &{
        let mut m = CscMatrix::<f64>::identity(3);
        m.negate();
        m
    })
    .unwrap();
    a.scale(2.);
    (
        p,
        vec![3., -2., 1.],
        a,
        vec![1.; 6],
        vec![NonnegativeConeT(3), NonnegativeConeT(3)],
    )
}

// A 1e-8 objective check needs a tighter gap than the 1e-8 default.
fn tight() -> DefaultSettings<f64> {
    DefaultSettings {
        tol_gap_abs: 1e-9,
        tol_gap_rel: 1e-9,
        ..DefaultSettings::default()
    }
}

fn checkpointed(
    q: &[f64],
    file: &std::path::Path,
    every: u32,
    max_iter: u32,
) -> DefaultSolver<f64> {
    let (p, _, a, b, cones) = lp();
    let settings = DefaultSettings {
        max_iter,
        ..tight()
    };
    let mut solver = DefaultSolver::new(&p, q, &a, &b, &cones, settings).unwrap();
    solver.set_checkpoint(file, every);
    solver.solve();
    solver
}

#[test]
fn restart_from_checkpoint_solves() {
    let (p, q, a, b, cones) = lp();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("iterate.ckpt");
    let first = checkpointed(&q, &file, 1, 200);
    assert_eq!(first.solution.status, SolverStatus::Solved);
    assert!(file.exists());

    let mut second = DefaultSolver::new(&p, &q, &a, &b, &cones, tight()).unwrap();
    second.set_restart(&file);
    second.check_restart().unwrap();
    second.solve();
    assert_eq!(second.solution.status, SolverStatus::Solved);
    assert!((second.solution.obj_val + 3.).abs() <= 1e-8);
    assert!(second.solution.iterations <= first.solution.iterations);
}

#[test]
fn exact_continuation_keeps_the_next_corrector() {
    let (p, q, a, b, cones) = lp();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("iterate.ckpt");
    let next = checkpointed(&q, &dir.path().join("next.ckpt"), 1, 3);
    let first = checkpointed(&q, &file, 1, 2);
    assert_eq!(first.solution.status, SolverStatus::MaxIterations);
    for in_memory in [false, true] {
        let mut settings = tight();
        settings.max_iter = 1;
        let mut resumed = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).unwrap();
        if in_memory {
            resumed.set_restart_checkpoint(first.snapshot_checkpoint().unwrap());
        } else {
            resumed.set_restart(&file);
        }
        resumed.solve();
        assert_eq!(resumed.solution.iterations, 1);
        assert_eq!(resumed.solution.x, next.solution.x);
        assert_eq!(resumed.solution.s, next.solution.s);
        assert_eq!(resumed.solution.z, next.solution.z);
    }
}

#[test]
fn hot_start_from_nearby_problem() {
    let (p, q, a, b, cones) = lp();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("iterate.ckpt");
    // an interrupted solve of a nearby objective
    checkpointed(&[3.1, -2., 1.], &file, 1, 4);

    let mut solver =
        DefaultSolver::new(&p, &q, &a, &b, &cones, DefaultSettings::default()).unwrap();
    solver.set_restart(&file);
    solver.check_restart().unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert!((solver.solution.obj_val + 3.).abs() <= 1e-8);
}

#[test]
fn restart_rejects_different_structure() {
    let (p, q, a, b, _) = lp();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("iterate.ckpt");
    checkpointed(&q, &file, 1, 200);

    // NN(3)+NN(3) merges to NN(6); a second-order cone is a different structure
    let other = vec![SecondOrderConeT(3), NonnegativeConeT(3)];
    let mut solver =
        DefaultSolver::new(&p, &q, &a, &b, &other, DefaultSettings::default()).unwrap();
    solver.set_restart(&file);
    assert!(solver.check_restart().is_err());
    std::fs::write(&file, b"junk").unwrap();
    assert!(solver.check_restart().is_err());
}

#[test]
fn restart_rejects_invalid_iterate_and_scaling_before_assignment() {
    let (p, q, a, b, cones) = lp();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("iterate.ckpt");
    checkpointed(&q, &file, 1, 4);
    let original = std::fs::read(&file).unwrap();
    let mut solver =
        DefaultSolver::new(&p, &q, &a, &b, &cones, DefaultSettings::default()).unwrap();
    solver.variables.x.fill(2.);
    solver.variables.s.fill(3.);
    solver.variables.z.fill(4.);
    let (n, m) = (solver.variables.x.len(), solver.variables.s.len());
    // Float64 checkpoint: 52-byte header, then tau/kappa/c, x/s/z, d/e.
    for index in 0..3 + 2 * n + 3 * m {
        for invalid in [f64::NAN, f64::INFINITY, 0., -1.] {
            if invalid.is_finite() && index >= 3 && index < 3 + n + 2 * m {
                continue; // Iterate coordinates may have either sign or be zero.
            }
            let mut bytes = original.clone();
            let at = 52 + 8 * index;
            bytes[at..at + 8].copy_from_slice(&invalid.to_le_bytes());
            std::fs::write(&file, bytes).unwrap();
            let error = solver
                .variables
                .read_checkpoint(&solver.data, &file)
                .unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert_eq!(solver.variables.x, vec![2.; n]);
            assert_eq!(solver.variables.s, vec![3.; m]);
            assert_eq!(solver.variables.z, vec![4.; m]);
            assert_eq!((solver.variables.τ, solver.variables.κ), (1., 1.));
        }
    }
}

#[test]
fn checkpoint_writes_final_iterate_even_when_every_exceeds_iterations() {
    let (p, q, a, b, cones) = lp();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("final_only.ckpt");
    let first = checkpointed(&q, &file, 100, 200);
    assert_eq!(first.solution.status, SolverStatus::Solved);
    assert!(first.solution.iterations < 100);
    assert!(file.exists(), "final solved iterate must be checkpointed");

    // Exact restart from the final solved iterate finishes in 0 iterations.
    let mut second = DefaultSolver::new(&p, &q, &a, &b, &cones, tight()).unwrap();
    second.set_restart(&file);
    second.check_restart().unwrap();
    second.solve();
    assert_eq!(second.solution.status, SolverStatus::Solved);
    assert_eq!(second.solution.iterations, 0);
    assert!((second.solution.obj_val + 3.).abs() <= 1e-8);
}

/// Build an n-variable SDP+SOC+NN problem whose feasible region is a smooth
/// convex body (spectrahedron + Euclidean ball), ideal for testing 2D angle
/// scans and cutting-plane cone appends.
fn smooth_sdp<T: FloatT>(
    extra_cuts: &[(Vec<f64>, f64)],
    extra_psd: bool,
) -> (
    CscMatrix<T>,
    Vec<T>,
    CscMatrix<T>,
    Vec<T>,
    Vec<SupportedConeT<T>>,
) {
    let n = 6usize;
    let p = CscMatrix::<T>::zeros((n, n));
    let q: Vec<T> = [1.0, 0.0, 0.2, -0.3, 0.1, -0.15]
        .iter()
        .map(|&v| T::from_f64(v).unwrap())
        .collect();

    // Base cones:
    // 1) SOC(n+1): ||x||_2 <= 2.0   -> rows 0..7: [0; -I] x + s = [2; 0]
    // 2) PSD(3): I - sum_k x_k B_k >= 0 -> rows 7..13 (6 triangle rows)
    // 3) Nonnegative(2): x_0 + x_1 <= 1.8, x_2 - x_3 <= 1.8 -> rows 13..15
    // Optional appended:
    // 4) Nonnegative(extra_cuts.len()): a_r^T x <= rhs_r (collapses into NN!)
    // 5) PSD(3): 1.5*I - sum_k x_k C_k >= 0 (if extra_psd)
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
    let mut b_f64 = Vec::new();
    let mut cones: Vec<SupportedConeT<T>> = Vec::new();

    // SOC(7): s_0 = 2.0, s_{1+k} = x_k => A_0 = 0, A_{1+k} = -e_k
    rows.push(vec![]);
    b_f64.push(2.0);
    for k in 0..n {
        rows.push(vec![(k, -1.0)]);
        b_f64.push(0.0);
    }
    cones.push(SecondOrderConeT(n + 1));

    // PSD(3): upper triangle order (0,0), (0,1), (1,1), (0,2), (1,2), (2,2)
    let s2 = std::f64::consts::SQRT_2;
    let psd_b = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let psd_rows: [Vec<(usize, f64)>; 6] = [
        vec![(0, 0.4), (2, 0.25), (4, -0.15)],
        vec![(1, 0.3 * s2), (3, -0.2 * s2)],
        vec![(0, -0.2), (1, 0.35), (5, 0.25)],
        vec![(2, 0.25 * s2), (4, 0.2 * s2)],
        vec![(3, 0.3 * s2), (5, -0.15 * s2)],
        vec![(0, 0.15), (1, -0.2), (4, 0.3), (5, 0.2)],
    ];
    for r in 0..6 {
        rows.push(psd_rows[r].clone());
        b_f64.push(psd_b[r]);
    }
    cones.push(PSDTriangleConeT(3));

    // Base NN(2)
    rows.push(vec![(0, 1.0), (1, 1.0)]);
    b_f64.push(1.8);
    rows.push(vec![(2, 1.0), (3, -1.0)]);
    b_f64.push(1.8);
    cones.push(NonnegativeConeT(2));

    // Appended NN cuts (adjacent to NN(2) -> tests collapsed NonnegativeConeT tail!)
    if !extra_cuts.is_empty() {
        for (a_row, rhs) in extra_cuts {
            let mut entries = Vec::new();
            for (j, &v) in a_row.iter().enumerate() {
                if v != 0.0 {
                    entries.push((j, v));
                }
            }
            rows.push(entries);
            b_f64.push(*rhs);
        }
        cones.push(NonnegativeConeT(extra_cuts.len()));
    }

    // Appended PSD(3) cone
    if extra_psd {
        let psd2_b = [1.2, 0.0, 1.2, 0.0, 0.0, 1.2];
        let psd2_rows: [Vec<(usize, f64)>; 6] = [
            vec![(0, -0.5), (1, 0.2), (3, 0.2)],
            vec![(0, 0.2 * s2), (2, -0.25 * s2)],
            vec![(1, -0.4), (4, 0.3)],
            vec![(3, 0.25 * s2), (5, 0.2 * s2)],
            vec![(1, 0.15 * s2), (4, -0.2 * s2)],
            vec![(0, 0.3), (2, 0.25), (5, -0.35)],
        ];
        for r in 0..6 {
            rows.push(psd2_rows[r].clone());
            b_f64.push(psd2_b[r]);
        }
        cones.push(PSDTriangleConeT(3));
    }

    let m = rows.len();
    let mut cols: Vec<Vec<(usize, T)>> = vec![Vec::new(); n];
    for (r, entries) in rows.iter().enumerate() {
        for &(c, v) in entries {
            cols[c].push((r, T::from_f64(v).unwrap()));
        }
    }
    let mut colptr = Vec::with_capacity(n + 1);
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    colptr.push(0);
    for col in cols {
        for (r, v) in col {
            rowval.push(r);
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    let a = CscMatrix::new(m, n, colptr, rowval, nzval);
    let b = b_f64.into_iter().map(|v| T::from_f64(v).unwrap()).collect();
    (p, q, a, b, cones)
}

#[test]
fn angle_scan_2d_warm_start_converges_faster_than_cold_start() {
    let (p, _q0, a, b, cones) = smooth_sdp::<f64>(&[], false);
    let settings = DefaultSettings {
        presolve_enable: false,
        verbose: false,
        ..DefaultSettings::default()
    };

    // Sweep 6 angles separated by ~2 degrees in the (q_0, q_1) plane
    let angles: Vec<f64> = (0..6).map(|k| 0.1 + 0.035 * k as f64).collect();
    let q_at = |theta: f64| vec![theta.cos(), theta.sin(), 0.2, -0.3, 0.1, -0.15];

    let mut cold_total = 0u32;
    let mut warm_mem_total = 0u32;
    let mut warm_file_total = 0u32;

    let mut reuse =
        DefaultSolver::new(&p, &q_at(angles[0]), &a, &b, &cones, settings.clone()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let ckpt_path = dir.path().join("angle.ckpt");

    for (idx, &theta) in angles.iter().enumerate() {
        let q = q_at(theta);
        let mut cold = DefaultSolver::new(&p, &q, &a, &b, &cones, settings.clone()).unwrap();
        cold.solve();
        assert_eq!(cold.solution.status, SolverStatus::Solved);
        cold_total += cold.solution.iterations;

        // In-memory warm start on the same handle via update_q + snapshot
        if idx > 0 {
            let snap = reuse.snapshot_checkpoint().unwrap();
            reuse.update_q(&q).unwrap();
            reuse.set_restart_checkpoint(snap);
        }
        reuse.solve();
        assert_eq!(reuse.solution.status, SolverStatus::Solved);
        assert!(
            (reuse.solution.obj_val - cold.solution.obj_val).abs() <= 1e-7,
            "angle {idx}: warm obj {} vs cold {}",
            reuse.solution.obj_val,
            cold.solution.obj_val
        );
        warm_mem_total += reuse.solution.iterations;

        // File-based --restart warm start
        let mut file_solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings.clone()).unwrap();
        file_solver.set_checkpoint(&ckpt_path, 100);
        if idx > 0 {
            file_solver.set_restart(&ckpt_path);
            file_solver.check_restart().unwrap();
        }
        file_solver.solve();
        assert_eq!(file_solver.solution.status, SolverStatus::Solved);
        assert!((file_solver.solution.obj_val - cold.solution.obj_val).abs() <= 1e-7);
        warm_file_total += file_solver.solution.iterations;
    }

    assert!(
        warm_mem_total < cold_total,
        "in-memory angle-scan warm start ({warm_mem_total}) should beat cold start ({cold_total})"
    );
    assert!(
        warm_file_total < cold_total,
        "file angle-scan warm start ({warm_file_total}) should beat cold start ({cold_total})"
    );
}

#[test]
fn append_cone_warm_start_cutting_plane_nn_and_psd_f64_and_bits128() {
    // 2) High-precision Bits128 append-cone warm start
    use num_traits::ToPrimitive;
    use sdpx_arithmetic::{Bits128, Scalar};

    // 1) Float64: start with base problem, solve, then append BOTH active+inactive
    //    NonnegativeCone cuts (testing collapsed NN tail) AND a new PSD(3) cone.
    let (p0, q0, a0, b0, cones0) = smooth_sdp::<f64>(&[], false);
    let settings = DefaultSettings {
        presolve_enable: false,
        verbose: false,
        ..DefaultSettings::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let ckpt_path = dir.path().join("base.ckpt");

    let mut base = DefaultSolver::new(&p0, &q0, &a0, &b0, &cones0, settings.clone()).unwrap();
    base.set_checkpoint(&ckpt_path, 100);
    base.solve();
    assert_eq!(base.solution.status, SolverStatus::Solved);

    // Cut 1 violates base.solution.x (active cut); Cut 2 is satisfied (inactive cut).
    let x0 = &base.solution.x;
    let cut_val = x0[0] - 0.5 * x0[1] + 0.3 * x0[2];
    let cuts = vec![
        (vec![1.0, -0.5, 0.3, 0.0, 0.0, 0.0], cut_val - 0.15),
        (vec![0.0, 1.0, 0.0, 1.0, 0.0, 0.0], 5.0),
    ];
    let (p1, q1, a1, b1, cones1) = smooth_sdp::<f64>(&cuts, true);

    let mut cold = DefaultSolver::new(&p1, &q1, &a1, &b1, &cones1, settings.clone()).unwrap();
    cold.solve();
    assert_eq!(cold.solution.status, SolverStatus::Solved);

    // File-based append-cone restart
    let mut warm_file = DefaultSolver::new(&p1, &q1, &a1, &b1, &cones1, settings.clone()).unwrap();
    warm_file.set_restart(&ckpt_path);
    warm_file.check_restart().unwrap();
    warm_file.solve();
    assert_eq!(warm_file.solution.status, SolverStatus::Solved);
    assert!((warm_file.solution.obj_val - cold.solution.obj_val).abs() <= 1e-7);

    // Zero-disk in-memory append-cone warm start
    let mut warm_mem = DefaultSolver::new(&p1, &q1, &a1, &b1, &cones1, settings).unwrap();
    warm_mem.warm_start_from(&base).unwrap();
    warm_mem.solve();
    assert_eq!(warm_mem.solution.status, SolverStatus::Solved);
    assert!((warm_mem.solution.obj_val - cold.solution.obj_val).abs() <= 1e-7);
    assert_eq!(warm_mem.solution.iterations, warm_file.solution.iterations);

    // 2) High-precision Bits128 append-cone warm start
    let (p0_mp, q0_mp, a0_mp, b0_mp, cones0_mp) = smooth_sdp::<Bits128>(&[], false);
    let settings_mp = DefaultSettings::<Bits128> {
        presolve_enable: false,
        verbose: false,
        ..DefaultSettings::default()
    };
    let mut base_mp = DefaultSolver::new(
        &p0_mp,
        &q0_mp,
        &a0_mp,
        &b0_mp,
        &cones0_mp,
        settings_mp.clone(),
    )
    .unwrap();
    base_mp.solve();
    assert_eq!(base_mp.solution.status, SolverStatus::Solved);

    let (p1_mp, q1_mp, a1_mp, b1_mp, cones1_mp) = smooth_sdp::<Bits128>(&cuts, true);
    let mut cold_mp = DefaultSolver::new(
        &p1_mp,
        &q1_mp,
        &a1_mp,
        &b1_mp,
        &cones1_mp,
        settings_mp.clone(),
    )
    .unwrap();
    cold_mp.solve();
    assert_eq!(cold_mp.solution.status, SolverStatus::Solved);

    let mut warm_mp =
        DefaultSolver::new(&p1_mp, &q1_mp, &a1_mp, &b1_mp, &cones1_mp, settings_mp).unwrap();
    warm_mp.warm_start_from(&base_mp).unwrap();
    warm_mp.solve();
    assert_eq!(warm_mp.solution.status, SolverStatus::Solved);
    let diff = (warm_mp.solution.obj_val - cold_mp.solution.obj_val).abs();
    assert!(
        diff.to_f64().unwrap() <= 1e-17,
        "Bits128 append-cone objective diff too large: {diff}"
    );
}

#[test]
fn append_cone_warm_start_works_with_nonsymmetric_ore_cone() {
    // Start with NN(3) bounds, then append an OpRelEntropyConeT(2) (9 rows).
    let n = 3usize;
    let p = CscMatrix::<f64>::zeros((n, n));
    let q = vec![1.0, 0.5, 0.5];
    let a0 = CscMatrix::new(
        3,
        3,
        vec![0, 1, 2, 3],
        vec![0, 1, 2],
        vec![-1.0, -1.0, -1.0],
    );
    let b0 = vec![-0.5, -0.5, -0.5];
    let cones0 = vec![NonnegativeConeT(3)];
    let settings = DefaultSettings {
        presolve_enable: false,
        verbose: false,
        ..DefaultSettings::default()
    };
    let mut base = DefaultSolver::new(&p, &q, &a0, &b0, &cones0, settings.clone()).unwrap();
    base.solve();
    assert_eq!(base.solution.status, SolverStatus::Solved);

    // Append ORE(2): stacks T(3), X(3), Y(3). Set T = x_0*I, X = (1+x_1)*I, Y = (2+x_2)*I.
    // s = b - A x => T_00 = x_0, T_11 = x_0, X_00 = 1+x_1, X_11 = 1+x_1, Y_00 = 2+x_2, Y_11 = 2+x_2
    let a1 = CscMatrix::new(
        12,
        3,
        vec![0, 3, 6, 9],
        vec![0, 3, 5, 1, 6, 8, 2, 9, 11],
        vec![-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
    );
    let b1 = vec![
        -0.5, -0.5, -0.5, // NN(3)
        0.0, 0.0, 0.0, // T
        1.0, 0.0, 1.0, // X
        2.0, 0.0, 2.0, // Y
    ];
    let cones1 = vec![NonnegativeConeT(3), OpRelEntropyConeT(2)];

    let mut cold = DefaultSolver::new(&p, &q, &a1, &b1, &cones1, settings.clone()).unwrap();
    cold.solve();
    assert_eq!(cold.solution.status, SolverStatus::Solved);

    let mut warm = DefaultSolver::new(&p, &q, &a1, &b1, &cones1, settings).unwrap();
    warm.warm_start_from(&base).unwrap();
    warm.solve();
    assert_eq!(warm.solution.status, SolverStatus::Solved);
    assert!((warm.solution.obj_val - cold.solution.obj_val).abs() <= 1e-6);
}

#[test]
fn append_cone_rejects_shrunken_m_wrong_n_and_presolved_elimination() {
    let (p0, q0, a0, b0, cones0) = smooth_sdp::<f64>(&[], false);
    let (p1, q1, a1, b1, cones1) =
        smooth_sdp::<f64>(&[(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2.0)], false);
    let settings = DefaultSettings {
        presolve_enable: false,
        verbose: false,
        ..DefaultSettings::default()
    };
    let mut big = DefaultSolver::new(&p1, &q1, &a1, &b1, &cones1, settings.clone()).unwrap();
    big.solve();
    let mut small = DefaultSolver::new(&p0, &q0, &a0, &b0, &cones0, settings.clone()).unwrap();
    // Shrunken m must fail
    assert!(small.warm_start_from(&big).is_err());

    // Wrong n must fail
    let (lp_p, lp_q, lp_a, lp_b, lp_cones) = lp();
    let mut wrong_n = DefaultSolver::new(&lp_p, &lp_q, &lp_a, &lp_b, &lp_cones, settings).unwrap();
    assert!(wrong_n.warm_start_from(&big).is_err());

    // Presolved elimination + append must fail cleanly
    let mut b_inf = b0.clone();
    b_inf[13] = f64::INFINITY;
    let mut presolved_base = DefaultSolver::new(
        &p0,
        &q0,
        &a0,
        &b_inf,
        &cones0,
        DefaultSettings {
            presolve_enable: true,
            verbose: false,
            ..DefaultSettings::default()
        },
    )
    .unwrap();
    presolved_base.solve();
    let mut target = DefaultSolver::new(
        &p1,
        &q1,
        &a1,
        &b1,
        &cones1,
        DefaultSettings {
            presolve_enable: false,
            verbose: false,
            ..DefaultSettings::default()
        },
    )
    .unwrap();
    assert!(target.warm_start_from(&presolved_base).is_err());
}

#[test]
fn legacy_v2_checkpoint_file_is_still_readable() {
    let (p, q, a, b, cones) = lp();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("v3.ckpt");
    let first = checkpointed(&q, &file, 1, 200);
    assert_eq!(first.solution.status, SolverStatus::Solved);

    // Strip the v3 cone trailer and downgrade magic to SDPXCKP2
    let v3 = std::fs::read(&file).unwrap();
    let (n, m) = (3usize, 6usize);
    let v2_len = 52 + 8 * (3 + 2 * n + 3 * m);
    let mut v2 = v3[..v2_len].to_vec();
    v2[..8].copy_from_slice(b"SDPXCKP2");
    let v2_file = dir.path().join("v2.ckpt");
    std::fs::write(&v2_file, v2).unwrap();

    let mut second = DefaultSolver::new(&p, &q, &a, &b, &cones, tight()).unwrap();
    second.set_restart(&v2_file);
    second.check_restart().unwrap();
    second.solve();
    assert_eq!(second.solution.status, SolverStatus::Solved);
    assert!((second.solution.obj_val + 3.).abs() <= 1e-8);
}

#[test]
fn grow_and_permute_primal_columns_in_one_warm_start() {
    // Project the four-dimensional unit ball onto the old coordinates 2 and 0.
    // A change of column order also tests the transfer of Ruiz scales.
    let cfg = DefaultSettings {
        verbose: false,
        presolve_enable: false,
        ..tight()
    };
    let cone = [SecondOrderConeT(5)];
    let b = [1., 0., 0., 0., 0.];
    let an = CscMatrix::new(5, 2, vec![0, 1, 2], vec![3, 1], vec![4., 0.25]);
    let mut small = DefaultSolver::new(
        &CscMatrix::zeros((2, 2)),
        &[4., 0.25],
        &an,
        &b,
        &cone,
        cfg.clone(),
    )
    .unwrap();
    small.solve();
    assert_eq!(small.solution.status, SolverStatus::Solved);
    let ck = small.warm_checkpoint().unwrap();
    for invalid in [&[1, 1][..], &[4, 1], &[1], &[1, 2, 3]] {
        assert!(ck.clone().extend_columns(4, invalid).is_err());
    }
    assert!(ck.clone().extend_columns(2, &[1, 0]).is_err());
    let a = CscMatrix::new(
        5,
        4,
        vec![0, 1, 2, 3, 4],
        vec![1, 2, 3, 4],
        vec![0.25, 1., 4., 1.],
    );
    let mut full = DefaultSolver::new(
        &CscMatrix::zeros((4, 4)),
        &[0.25, 1., 4., 1.],
        &a,
        &b,
        &cone,
        cfg,
    )
    .unwrap();
    full.set_restart_checkpoint(ck.extend_columns(4, &[2, 0]).unwrap());
    full.check_restart().unwrap();
    full.solve();
    assert_eq!(full.solution.status, SolverStatus::Solved);
    assert!((full.solution.obj_val + 2.).abs() < 1e-8);
    assert!(full.solution.r_prim < 1e-8 && full.solution.r_dual < 1e-8);
}
