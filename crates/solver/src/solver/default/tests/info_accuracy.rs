use super::*;
use crate::solver::cones::{CompositeCone, SupportedConeT};
use num_traits::{FromPrimitive, One, Zero};
use sdpx_arithmetic::{Bits256, Scalar};

fn settings<T: FloatT>() -> DefaultSettings<T> {
    DefaultSettings {
        verbose: false,
        presolve_enable: false,
        input_sparse_dropzeros: false,
        equilibrate_enable: false,
        ..DefaultSettings::default()
    }
}
fn close<T: FloatT>(actual: T, expected: T) {
    let tolerance = T::from_usize(4096).unwrap() * T::epsilon() * expected.abs().max(T::one());
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual}, expected={expected}"
    );
}

fn large_iterate_upstream_normalization<T: FloatT>() {
    let mut settings = settings::<T>();
    let two = T::from_usize(2).unwrap();
    settings.tol_feas = two.powi(-40);
    let kinds = [SupportedConeT::NonnegativeConeT(1)];
    let mut data = DefaultProblemData::new(
        &CscMatrix::zeros((2, 2)),
        &[T::zero(); 2],
        &CscMatrix::from(&[[T::one(), -T::one()]]),
        &[T::zero()],
        &kinds,
        &settings,
    );
    for primal_fault in [true, false] {
        let variables = DefaultVariables {
            // Large enough for upstream normwise convergence, while keeping
            // the unit affine error representable in Float64 accumulation.
            x: vec![two.powi(44); 2],
            s: vec![if primal_fault { T::one() } else { T::zero() }],
            z: vec![if primal_fault { T::zero() } else { T::one() }],
            τ: T::one(),
            κ: T::zero(),
            fixed_tau: false,
        };
        let mut residuals = DefaultResiduals::new(2, 1);
        residuals.update(&variables, &data);
        let mut info = DefaultInfo::new();
        info.update(&mut data, &variables, &residuals, &Timers::default());
        close(info.gap_abs, T::zero());
        let expected_primal =
            residuals.rz.norm() / T::one().max(variables.x.norm() + variables.s.norm());
        let expected_dual =
            residuals.rx.norm() / T::one().max(variables.x.norm() + variables.z.norm());
        close(info.res_primal, expected_primal);
        close(info.res_dual, expected_dual);
        // Upstream normalization accepts this synthetic point despite a unit
        // original equation error. External point audits remain independent.
        assert_eq!(
            if primal_fault {
                residuals.rz.norm_inf()
            } else {
                residuals.rx.norm_inf()
            },
            T::one()
        );
        info.check_convergence_full(&settings);
        assert_eq!(info.status, SolverStatus::Solved);

        // An opt-in audit must not be fooled by growth in the null space.
        data.data_scaled_residuals = true;
        let mut audit = DefaultInfo::new();
        audit.update(&mut data, &variables, &residuals, &Timers::default());
        audit.check_convergence_full(&settings);
        assert_eq!(audit.status, SolverStatus::Unsolved);
        close(audit.res_primal, residuals.rz.norm());
        close(audit.res_dual, residuals.rx.norm());
        data.data_scaled_residuals = false;
    }
}

#[test]
fn large_iterate_accuracy_f64() {
    large_iterate_upstream_normalization::<f64>();
}
#[test]
fn large_iterate_accuracy_mpfr256() {
    large_iterate_upstream_normalization::<Bits256>();
}

fn ruiz_qp_original_coordinates<T: FloatT>() {
    let c = |n| T::from_i32(n).unwrap();
    let mut settings = settings::<T>();
    settings.equilibrate_enable = true;
    let p = CscMatrix::from(&[[c(16), c(2)], [c(0), c(8)]]);
    let a = CscMatrix::from(&[[c(4), c(0)], [c(0), T::one() / c(4)]]);
    let q = [c(64), c(128)];
    let b = [c(-2), c(3)];
    let kinds = [SupportedConeT::NonnegativeConeT(2)];
    let mut data = DefaultProblemData::new(&p, &q, &a, &b, &kinds, &settings);
    data.equilibrate(&CompositeCone::new(&kinds), &settings);
    assert_ne!(data.equilibration.c, T::one());
    assert!(data.equilibration.d.iter().any(|d| *d != T::one()));
    assert!(data.equilibration.e.iter().any(|e| *e != T::one()));
    let x = vec![T::one() / c(2), -T::one() / c(4)];
    let s = vec![T::one(), c(2)];
    let z = vec![c(3) / c(4), -c(5) / c(4)];
    let tau = c(2);
    let eq = &data.equilibration;
    let variables = DefaultVariables {
        x: x.iter()
            .zip(&eq.dinv)
            .map(|(&x, &di)| tau * di * x)
            .collect(),
        s: s.iter().zip(&eq.e).map(|(&s, &e)| tau * e * s).collect(),
        z: z.iter()
            .zip(&eq.einv)
            .map(|(&z, &ei)| tau * eq.c * ei * z)
            .collect(),
        τ: tau,
        κ: T::one() / c(4),
        fixed_tau: false,
    };
    let saved = (
        variables.x.clone(),
        variables.s.clone(),
        variables.z.clone(),
    );
    let mut residuals = DefaultResiduals::new(2, 2);
    residuals.update(&variables, &data);
    let mut info = DefaultInfo::new();
    info.update(&mut data, &variables, &residuals, &Timers::default());
    // Directly compute original QP equations, independently of D/E/c/τ.
    let mut rp = s.clone();
    a.gemv(&mut rp, &x, T::one(), T::one());
    for i in 0..2 {
        rp[i] -= b[i];
    }
    let mut rd = q.to_vec();
    a.t().gemv(&mut rd, &z, T::one(), T::one());
    p.sym_up().symv(&mut rd, &x, T::one(), T::one());
    let expected_primal = rp.norm() / T::one().max(b.norm_inf() + x.norm() + s.norm());
    let expected_dual = rd.norm() / T::one().max(q.norm_inf() + x.norm() + z.norm());
    close(info.res_primal, expected_primal);
    close(info.res_dual, expected_dual);
    close(info.cost_primal, c(2));
    close(info.cost_dual, c(13) / c(4));
    assert_eq!((variables.x, variables.s, variables.z), saved);
}
#[test]
fn ruiz_qp_accuracy_f64() {
    ruiz_qp_original_coordinates::<f64>();
}
#[test]
fn ruiz_qp_accuracy_mpfr256() {
    ruiz_qp_original_coordinates::<Bits256>();
}

#[test]
fn checkpoint_identity_belongs_to_the_solved_iterate() {
    use crate::solver::core::IPSolver;
    let mut solver = DefaultSolver::new(
        &CscMatrix::identity(2),
        &[1., -2.],
        &CscMatrix::identity(2),
        &[2., 3.],
        &[SupportedConeT::NonnegativeConeT(2)],
        settings::<f64>(),
    )
    .unwrap();
    let path = tempfile::tempdir().unwrap();
    let file = path.path().join("reuse.ckpt");
    solver.set_checkpoint(&file, 1);
    for k in 0..3 {
        let before = solver.data.checkpoint_identity();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        let disk = crate::solver::core::checkpoint::read::<f64>(&file, 2, 2).unwrap();
        assert_eq!(
            (disk.structure, disk.values),
            (before.structure, before.values)
        );
        solver.update_q(&vec![k as f64 + 2., -2.]).unwrap();
        solver.update_b(&vec![3., 4. + k as f64]).unwrap();
        let snap = solver.snapshot_checkpoint().unwrap();
        assert_ne!(before.values, solver.data.checkpoint_identity().values);
        assert_eq!(
            (snap.structure, snap.values),
            (before.structure, before.values)
        );
        solver.set_restart_checkpoint(snap);
        solver.check_restart().unwrap();
    }
}

#[test]
fn updated_q_b_refresh_original_normalizers() {
    let mut settings = settings::<f64>();
    settings.equilibrate_enable = true;
    let mut solver = DefaultSolver::new(
        &CscMatrix::identity(2),
        &[32., 64.],
        &CscMatrix::from(&[[4., 0.], [0., 0.25]]),
        &[2., 3.],
        &[SupportedConeT::NonnegativeConeT(2)],
        settings,
    )
    .unwrap();
    close(solver.data.get_normq(), 64.);
    close(solver.data.get_normb(), 3.);
    solver.update_q(&vec![5., -7.]).unwrap();
    solver.update_b(&vec![-11., 13.]).unwrap();
    close(solver.data.get_normq(), 7.);
    close(solver.data.get_normb(), 13.);
    let eq = &solver.data.equilibration;
    let variables = DefaultVariables {
        x: vec![0.; 2],
        s: vec![0.; 2],
        z: vec![0.; 2],
        τ: 2.,
        κ: 0.,
        fixed_tau: false,
    };
    let mut residuals = DefaultResiduals::new(2, 2);
    residuals.update(&variables, &solver.data);
    let old_primal = residuals.rz.norm_scaled(&eq.einv) / 2. / 13.;
    let old_dual = residuals.rx.norm_scaled(&eq.dinv) / 2. / eq.c / 7.;
    let mut info = DefaultInfo::new();
    info.update(&mut solver.data, &variables, &residuals, &Timers::default());
    close(info.res_primal, old_primal);
    close(info.res_dual, old_dual);
    // Updated zero affine terms refresh the ordinary residuals and data norms.
    solver.update_q(&vec![0.; 2]).unwrap();
    solver.update_b(&vec![0.; 2]).unwrap();
    residuals.update(&variables, &solver.data);
    info.update(&mut solver.data, &variables, &residuals, &Timers::default());
    assert_eq!(info.res_primal, 0.);
    assert_eq!(info.res_dual, 0.);
}

fn affine_scale_accuracy<T: FloatT>(tiny: T) {
    let kinds = [SupportedConeT::NonnegativeConeT(2)];
    let settings = settings::<T>();
    // The first equation is exact and dominates the global data norm; only
    // the tiny second equation is wrong, on both sides of the KKT system.
    let mut data = DefaultProblemData::new(
        &CscMatrix::zeros((2, 2)),
        &[T::one(), tiny],
        &CscMatrix::identity(2),
        &[T::one(), tiny],
        &kinds,
        &settings,
    );
    let variables = DefaultVariables {
        x: vec![T::one(), T::zero()],
        s: vec![T::zero(); 2],
        z: vec![-T::one(), T::zero()],
        τ: T::one(),
        κ: T::zero(),
        fixed_tau: false,
    };
    let mut residuals = DefaultResiduals::new(2, 2);
    residuals.update(&variables, &data);
    let mut info = DefaultInfo::new();
    info.update(&mut data, &variables, &residuals, &Timers::default());
    assert!(info.res_primal < settings.tol_feas);
    assert!(info.res_dual < settings.tol_feas);
    // Retain the tiny-row discrepancy as external evidence: upstream ordinary
    // convergence uses the global norms and does not impose a per-row gate.
    assert_eq!(residuals.rz[1], -tiny);
    assert_eq!(residuals.rx[1], -tiny);
    info.check_convergence_full(&settings);
    assert_eq!(info.status, SolverStatus::Solved);
    info.status = SolverStatus::MaxIterations;
    info.post_process(&settings);
    assert_eq!(info.status, SolverStatus::AlmostSolved);
}

#[test]
fn affine_scale_accuracy_f64() {
    affine_scale_accuracy::<f64>(1e-14);
}

#[test]
fn affine_scale_accuracy_mpfr512() {
    // Far below f64's exponent range: no precision-losing conversion is viable.
    affine_scale_accuracy::<sdpx_arithmetic::Bits512>(
        sdpx_arithmetic::Bits512::from_u32(2).unwrap().powi(-1500),
    );
}

#[test]
fn homogeneous_boundary_equations_still_solve() {
    use crate::solver::IPSolver;
    for a in [0., -1.] {
        let mut solver = DefaultSolver::new(
            &CscMatrix::zeros((1, 1)),
            &[0.],
            &CscMatrix::from(&[[a]]),
            &[0.],
            &[SupportedConeT::NonnegativeConeT(1)],
            settings::<f64>(),
        )
        .unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        assert!(solver.info.res_primal < solver.settings.tol_feas);
        assert!(solver.info.res_dual < solver.settings.tol_feas);
    }
}

#[test]
fn ordinary_convergence_uses_live_non_nested_tolerances() {
    let mut info = DefaultInfo::new();
    info.res_primal = 1e-5;
    info.res_dual = 1e-5;
    info.gap_abs = 1e-5;
    info.gap_rel = 1e-5;
    info.ktratio = 0.;
    let mut settings = settings();
    info.check_convergence_full(&settings);
    assert_eq!(info.status, SolverStatus::Unsolved);
    info.status = SolverStatus::MaxIterations;
    info.post_process(&settings);
    assert_eq!(info.status, SolverStatus::AlmostSolved);

    // Swap the two sets: full-only convergence must use current settings,
    // without requiring an Info or residual refresh.
    std::mem::swap(&mut settings.tol_gap_abs, &mut settings.reduced_tol_gap_abs);
    std::mem::swap(&mut settings.tol_gap_rel, &mut settings.reduced_tol_gap_rel);
    std::mem::swap(&mut settings.tol_feas, &mut settings.reduced_tol_feas);
    info.status = SolverStatus::Unsolved;
    info.check_convergence_full(&settings);
    assert_eq!(info.status, SolverStatus::Solved);
    info.status = SolverStatus::MaxIterations;
    info.post_process(&settings);
    assert_eq!(info.status, SolverStatus::MaxIterations);
}

#[test]
fn ordinary_recovery_restores_accepted_metrics_and_variables() {
    let mut info = DefaultInfo::<f64>::new();
    let mut variables = DefaultVariables::new(1, 1);
    variables.x[0] = 2.;
    variables.τ = 2.;
    variables.κ = 0.5;
    let mut previous = DefaultVariables::new(1, 1);
    info.cost_primal = 3.;
    info.cost_dual = 3.;
    info.res_primal = 1e-12;
    info.res_dual = 2e-12;
    info.gap_abs = 0.;
    info.gap_rel = 0.;
    info.save_prev_iterate(&variables, &mut previous);
    variables.x[0] = 7.;
    variables.τ = 0.5;
    variables.κ = 2.;
    info.ktratio = 4.;
    info.cost_primal = 5.;
    info.cost_dual = 6.;
    info.res_primal = 1.;
    info.res_dual = 1.;
    info.gap_abs = 1.;
    info.gap_rel = 1.;
    info.reset_to_prev_iterate(&mut variables, &previous);
    assert_eq!(variables.x, vec![2.]);
    assert_eq!((variables.τ, variables.κ, info.ktratio), (2., 0.5, 0.25));
    assert_eq!((info.cost_primal, info.cost_dual), (3., 3.));
    assert_eq!((info.res_primal, info.res_dual), (1e-12, 2e-12));
    assert_eq!((info.gap_abs, info.gap_rel), (0., 0.));
    // Ordinary solved checks consume the restored Info metrics directly.
    info.status = SolverStatus::InsufficientProgress;
    info.post_process(&settings());
    assert_eq!(info.status, SolverStatus::AlmostSolved);
    info.reset(&mut Timers::default());
    assert_eq!(info.status, SolverStatus::Unsolved);
}

#[test]
fn ordinary_convergence_requires_gap_and_both_residuals() {
    let settings = settings();
    for fault in 0..3 {
        let mut info = DefaultInfo::new();
        match fault {
            0 => {
                info.gap_abs = 1.;
                info.gap_rel = 1.;
            }
            1 => info.res_primal = 1.,
            _ => info.res_dual = 1.,
        }
        info.check_convergence_full(&settings);
        assert_eq!(info.status, SolverStatus::Unsolved);
        info.status = SolverStatus::MaxIterations;
        info.post_process(&settings);
        assert_eq!(info.status, SolverStatus::MaxIterations);
    }
}

#[test]
fn infeasibility_predicate_is_scale_invariant_and_rejects_bounded_restart_ray() {
    use crate::solver::IPSolver;

    // 1. Exact review counterexample:
    // Source: min -x s.t. -x <= 0 (unbounded).
    // Target: append x <= 1 (optimum -1 at x = 1).
    // Synthetic checkpoint with tau = 2^-34, x = s = kappa = 1, z = 2^-34.
    let mut cfg = settings::<f64>();
    cfg.verbose = false;
    let p = CscMatrix::zeros((1, 1));
    let q = [-1.0];
    let a_src = CscMatrix::from(&[[-1.0]]);
    let b_src = [0.0];
    let c_src = [SupportedConeT::NonnegativeConeT(1)];

    let mut src_solver = DefaultSolver::new(&p, &q, &a_src, &b_src, &c_src, cfg.clone()).unwrap();
    src_solver.solve();
    assert_eq!(src_solver.solution.status, SolverStatus::DualInfeasible);

    let a_tgt = CscMatrix::from(&[[-1.0], [1.0]]);
    let b_tgt = [0.0, 1.0];
    let c_tgt = [
        SupportedConeT::NonnegativeConeT(1),
        SupportedConeT::NonnegativeConeT(1),
    ];

    // Cold solve of bounded target.
    let mut cold = DefaultSolver::new(&p, &q, &a_tgt, &b_tgt, &c_tgt, cfg.clone()).unwrap();
    cold.solve();
    assert_eq!(cold.solution.status, SolverStatus::Solved);
    assert!((cold.solution.obj_val - (-1.0)).abs() < 1e-7);

    // Restarted solve from actual unbounded solver checkpoint must NOT declare DualInfeasible.
    let mut restarted = DefaultSolver::new(&p, &q, &a_tgt, &b_tgt, &c_tgt, cfg.clone()).unwrap();
    restarted.warm_start_from(&src_solver).unwrap();
    restarted.solve();
    assert_eq!(
        restarted.solution.status,
        SolverStatus::Solved,
        "restarted bounded LP must solve instead of falsely certifying DualInfeasible"
    );
    assert!((restarted.solution.obj_val - (-1.0)).abs() < 1e-7);

    // Direct replay of the synthetic restart state: L = 2^34, x = s0 = kappa = L, z0 = tau = 1, s1 = z1 = 1000.
    let mut data_tgt = DefaultProblemData::new(&p, &q, &a_tgt, &b_tgt, &c_tgt, &cfg);
    let big = 2.0f64.powi(34);
    let vars_bad = DefaultVariables {
        x: vec![big],
        s: vec![big, 1000.0],
        z: vec![1.0, 1000.0],
        τ: 1.0,
        κ: big,
        fixed_tau: false,
    };
    let mut res = DefaultResiduals::new(1, 2);
    res.update(&vars_bad, &data_tgt);
    let mut info = DefaultInfo::new();
    info.update(&mut data_tgt, &vars_bad, &res, &Timers::default());
    info.check_convergence_full(&cfg);
    assert_eq!(
        info.status,
        SolverStatus::Unsolved,
        "bounded LP ray with ||Ax+s||/(-q^Tx) > 1 must never pass DualInfeasible"
    );
    info.status = SolverStatus::MaxIterations;
    info.post_process(&cfg);
    assert_eq!(
        info.status,
        SolverStatus::MaxIterations,
        "reduced-accuracy check must also reject the invalid ray"
    );

    // 2. Ray-scaling invariance across powers of two spanning both sides of unity,
    // with both unit and non-unit Ruiz equilibration, for primal and dual infeasibility.
    for equil in [false, true] {
        let mut s = settings::<f64>();
        s.equilibrate_enable = equil;
        // Primal-infeasible problem: x >= 0, -x <= -1 (wait: A x + s = b with A = [[1], [-1]], b = [0, -1], s >= 0 -> x <= 0 and x >= 1).
        let a_pinf = CscMatrix::from(&[[1.0], [-1.0]]);
        let b_pinf = [0.0, -1.0];
        let q_pinf = [1.0];
        let p_pinf = CscMatrix::zeros((1, 1));
        let cones_pinf = [SupportedConeT::NonnegativeConeT(2)];
        let mut d_pinf =
            DefaultProblemData::new(&p_pinf, &q_pinf, &a_pinf, &b_pinf, &cones_pinf, &s);
        if equil {
            d_pinf.equilibrate(&CompositeCone::new(&cones_pinf), &s);
        }
        let eq_c = d_pinf.equilibration.c;
        let eq_einv = d_pinf.equilibration.einv.clone();
        for exp in [-30i32, -10, 0, 10, 30] {
            let alpha = 2.0f64.powi(exp);
            // Valid primal-infeas ray in original coords: z = alpha * [1, 1] => A^T z = 0, b^T z = -alpha < 0.
            let v_ok = DefaultVariables {
                x: vec![0.0],
                s: vec![0.0, 0.0],
                z: vec![alpha * eq_c * eq_einv[0], alpha * eq_c * eq_einv[1]],
                τ: 1e-12 * alpha,
                κ: alpha,
                fixed_tau: false,
            };
            let mut r = DefaultResiduals::new(1, 2);
            r.update(&v_ok, &d_pinf);
            let mut inf = DefaultInfo::new();
            inf.update(&mut d_pinf, &v_ok, &r, &Timers::default());
            inf.check_convergence_full(&s);
            assert_eq!(
                inf.status,
                SolverStatus::PrimalInfeasible,
                "valid primal ray must be accepted at scale 2^{exp}, equil={equil}"
            );

            // Invalid primal ray: z = alpha * [0.5, 1.0] => ||A^T z|| / (-b^T z) = 0.5 >> tol.
            let v_bad = DefaultVariables {
                x: vec![0.0],
                s: vec![0.0, 0.0],
                z: vec![0.5 * alpha * eq_c * eq_einv[0], alpha * eq_c * eq_einv[1]],
                τ: 1e-12 * alpha,
                κ: alpha,
                fixed_tau: false,
            };
            r.update(&v_bad, &d_pinf);
            let mut inf2 = DefaultInfo::new();
            inf2.update(&mut d_pinf, &v_bad, &r, &Timers::default());
            inf2.check_convergence_full(&s);
            assert_eq!(
                inf2.status,
                SolverStatus::Unsolved,
                "invalid primal ray must be rejected at scale 2^{exp}, equil={equil}"
            );
        }

        // Dual-infeasible scaling invariance (with non-zero P and A, equil on/off).
        let p_dinf = CscMatrix::from(&[[0.0, 0.0], [0.0, 4.0]]);
        let q_dinf = [-2.0, 1.0];
        let a_dinf = CscMatrix::from(&[[-3.0, 0.0], [0.0, 1.0]]);
        let b_dinf = [0.0, 1.0];
        let cones_dinf = [SupportedConeT::NonnegativeConeT(2)];
        let mut d_dinf =
            DefaultProblemData::new(&p_dinf, &q_dinf, &a_dinf, &b_dinf, &cones_dinf, &s);
        if equil {
            d_dinf.equilibrate(&CompositeCone::new(&cones_dinf), &s);
        }
        let eqd_dinv = d_dinf.equilibration.dinv.clone();
        let eqd_e = d_dinf.equilibration.e.clone();
        for exp in [-30i32, -10, 0, 10, 30] {
            let alpha = 2.0f64.powi(exp);
            // Valid dual ray: x = alpha * [1, 0], s = alpha * [3, 0] => Px = 0, Ax + s = 0, q^T x = -2*alpha < 0.
            let v_ok = DefaultVariables {
                x: vec![alpha * eqd_dinv[0], 0.0],
                s: vec![3.0 * alpha * eqd_e[0], 0.0],
                z: vec![0.0, 0.0],
                τ: 1e-12 * alpha,
                κ: alpha,
                fixed_tau: false,
            };
            let mut r = DefaultResiduals::new(2, 2);
            r.update(&v_ok, &d_dinf);
            let mut inf = DefaultInfo::new();
            inf.update(&mut d_dinf, &v_ok, &r, &Timers::default());
            inf.check_convergence_full(&s);
            assert_eq!(
                inf.status,
                SolverStatus::DualInfeasible,
                "valid dual ray must be accepted at scale 2^{exp}, equil={equil}"
            );

            // Invalid dual ray: x = alpha * [1, 0.1] => ||Px||/(-q^Tx) = 0.4/1.9 >> tol.
            let v_bad = DefaultVariables {
                x: vec![alpha * eqd_dinv[0], 0.1 * alpha * eqd_dinv[1]],
                s: vec![3.0 * alpha * eqd_e[0], 0.0],
                z: vec![0.0, 0.0],
                τ: 1e-12 * alpha,
                κ: alpha,
                fixed_tau: false,
            };
            r.update(&v_bad, &d_dinf);
            let mut inf2 = DefaultInfo::new();
            inf2.update(&mut d_dinf, &v_bad, &r, &Timers::default());
            inf2.check_convergence_full(&s);
            assert_eq!(
                inf2.status,
                SolverStatus::Unsolved,
                "invalid dual ray must be rejected at scale 2^{exp}, equil={equil}"
            );
        }
    }
}

#[test]
fn feasibility_jump_certifies_rays_without_false_positives() {
    use crate::solver::core::IPSolver;
    use sdpx_arithmetic::Bits512;

    // 1. High-precision (Bits512) ray check: standard check_convergence_full
    // requires κ/τ > 1000 / tol_ktratio (~1e80), whereas feasibility_jump stops
    // as soon as κ/τ > 1e4 and the Farkas ray meets `tol_feas` (1e-25).
    {
        let mut s = settings::<Bits512>();
        s.tol_feas = Bits512::from_f64(1e-25).unwrap();
        s.feasibility_jump = true;
        let zero = Bits512::zero();
        let one = Bits512::one();
        let two = Bits512::from_f64(2.0).unwrap();
        let p = CscMatrix::zeros((1, 1));
        let q = [-one];
        let a = CscMatrix::from(&[[-two]]);
        let b = [zero];
        let cones = [SupportedConeT::NonnegativeConeT(1)];
        let mut data = DefaultProblemData::new(&p, &q, &a, &b, &cones, &s);
        let vars = DefaultVariables {
            x: vec![one],
            s: vec![two],
            z: vec![zero],
            τ: Bits512::from_f64(1e-6).unwrap(),
            κ: one, // κ/τ = 1e6 >> 1e4, far below 1e80
            fixed_tau: false,
        };
        let mut res = DefaultResiduals::new(1, 1);
        res.update(&vars, &data);
        let mut inf = DefaultInfo::new();
        inf.update(&mut data, &vars, &res, &Timers::default());
        inf.check_convergence_full(&s);
        assert_eq!(
            inf.status,
            SolverStatus::Unsolved,
            "standard check_convergence_full should not stop yet at ktratio=1e6"
        );
        assert_eq!(
            inf.check_feasibility_jump(&s, Bits512::from_f64(1e5).unwrap()),
            Some(SolverStatus::DualInfeasible),
            "feasibility_jump must accept exact dual ray when ktratio is diverging above 1e4"
        );
        // Must reject when ktratio is shrinking (defeats Counterexamples A & B!).
        assert_eq!(
            inf.check_feasibility_jump(&s, Bits512::from_f64(1e7).unwrap()),
            None,
            "feasibility_jump must reject non-increasing ktratio"
        );

        // Must reject when ktratio <= 1e4 even if ray is exact.
        let mut vars_low_kt = vars.copy_of();
        vars_low_kt.τ = Bits512::from_f64(1e-3).unwrap();
        res.update(&vars_low_kt, &data);
        let mut inf_low = DefaultInfo::new();
        inf_low.update(&mut data, &vars_low_kt, &res, &Timers::default());
        assert_eq!(inf_low.check_feasibility_jump(&s, Bits512::one()), None);

        // Must reject when ray residual exceeds tol_feas.
        let mut vars_bad = vars.copy_of();
        vars_bad.s[0] = two + Bits512::from_f64(1e-20).unwrap();
        res.update(&vars_bad, &data);
        let mut inf_bad = DefaultInfo::new();
        inf_bad.update(&mut data, &vars_bad, &res, &Timers::default());
        assert_eq!(
            inf_bad.check_feasibility_jump(&s, Bits512::from_f64(1e5).unwrap()),
            None
        );

        // NaN masking regression: overflowing Ax + s with P = 0 must NOT yield finite zero!
        let mut s_f64 = settings::<f64>();
        s_f64.feasibility_jump = true;
        let p0 = CscMatrix::zeros((1, 1));
        let q0 = [-1.0];
        let a0 = CscMatrix::from(&[[1e308], [1e308]]);
        let b0 = [0.0, 0.0];
        let c0 = [SupportedConeT::NonnegativeConeT(2)];
        let mut d0 = DefaultProblemData::new(&p0, &q0, &a0, &b0, &c0, &s_f64);
        let v_ovf = DefaultVariables {
            x: vec![2.0],
            s: vec![1.0, 1.0],
            z: vec![0.0, 0.0],
            τ: 1e-6,
            κ: 1.0,
            fixed_tau: false,
        };
        let mut r0 = DefaultResiduals::new(1, 2);
        r0.update(&v_ovf, &d0);
        let mut inf_ovf = DefaultInfo::new();
        inf_ovf.update(&mut d0, &v_ovf, &r0, &Timers::default());
        assert!(
            !inf_ovf.dinf_cert_ratio.is_finite(),
            "overflowing Ax+s must not mask NaN to 0"
        );
        assert_eq!(inf_ovf.check_feasibility_jump(&s_f64, 1e5), None);

        // Codex short-row cancellation counterexample (H = 2^60):
        // sequential `Ax + s` cancels `[1, H, -H]·[1,1,1] + 1` to 0, yet `z = [1, 1]`
        // is an exact dual-feasible witness! `verify_feasibility_jump_exact` MUST reject it!
        {
            let h = 2.0f64.powi(60);
            let p_c = CscMatrix::zeros((3, 3));
            let q_c = [-1.0, 0.0, 0.0];
            let a_c = CscMatrix::from(&[[1.0, h, -h], [0.0, -h, h]]);
            let b_c = [0.0, 0.0];
            let c_c = [SupportedConeT::NonnegativeConeT(2)];
            let mut d_c = DefaultProblemData::new(&p_c, &q_c, &a_c, &b_c, &c_c, &s_f64);
            let v_c = DefaultVariables {
                x: vec![1.0, 1.0, 1.0],
                s: vec![1.0, 1.0],
                z: vec![2.0f64.powi(-20), 2.0f64.powi(-20)],
                τ: 2.0f64.powi(-20),
                κ: 1.0,
                fixed_tau: false,
            };
            let mut r_c = DefaultResiduals::new(3, 2);
            r_c.update(&v_c, &d_c);
            let mut inf_c = DefaultInfo::new();
            inf_c.update(&mut d_c, &v_c, &r_c, &Timers::default());
            assert!(
                !inf_c.verify_feasibility_jump_exact(
                    &d_c,
                    &v_c,
                    &r_c,
                    &s_f64,
                    SolverStatus::DualInfeasible,
                ),
                "exact ray verifier must reject short-row sequential cancellation"
            );
        }

        // Backward serialization compatibility: default feasibility_jump = false is omitted.
        #[cfg(feature = "serde")]
        {
            let def_json = serde_json::to_value(&DefaultSettings::<f64>::default()).unwrap();
            assert!(def_json.get("feasibility_jump").is_none());
        }
    }

    // 2. End-to-end bounded LP with extreme initial_tau = 1e-12 (starting κ/τ = 1e24):
    // feasibility_jump must NEVER falsely declare infeasibility on a solvable LP.
    {
        let mut s = settings::<Bits256>();
        s.tol_feas = Bits256::from_f64(1e-20).unwrap();
        s.tol_gap_abs = Bits256::from_f64(1e-20).unwrap();
        s.tol_gap_rel = Bits256::from_f64(1e-20).unwrap();
        s.initial_tau = Bits256::from_f64(1e-12).unwrap();
        s.feasibility_jump = true;
        let p = CscMatrix::zeros((2, 2));
        let q = [Bits256::from_f64(1.0).unwrap(), Bits256::from_f64(2.0).unwrap()];
        let a = CscMatrix::from(&[
            [Bits256::from_f64(-1.0).unwrap(), Bits256::from_f64(0.0).unwrap()],
            [Bits256::from_f64(0.0).unwrap(), Bits256::from_f64(-1.0).unwrap()],
            [Bits256::from_f64(-1.0).unwrap(), Bits256::from_f64(-1.0).unwrap()],
        ]);
        let b = [
            Bits256::from_f64(0.0).unwrap(),
            Bits256::from_f64(0.0).unwrap(),
            Bits256::from_f64(-3.0).unwrap(),
        ];
        let cones = [SupportedConeT::NonnegativeConeT(3)];
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, s).unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        let diff = (solver.solution.obj_val - Bits256::from_f64(3.0).unwrap()).abs();
        assert!(diff < Bits256::from_f64(1e-18).unwrap());
    }

    // 3. End-to-end dual-infeasible LP at Bits256: feasibility_jump finishes
    // with DualInfeasible in strictly fewer iterations than standard mode.
    {
        let p = CscMatrix::zeros((1, 1));
        let q = [Bits256::from_f64(-1.0).unwrap()];
        let a = CscMatrix::from(&[[Bits256::from_f64(-1.0).unwrap()]]);
        let b = [Bits256::from_f64(0.0).unwrap()];
        let cones = [SupportedConeT::NonnegativeConeT(1)];

        let mut s_std = settings::<Bits256>();
        s_std.tol_feas = Bits256::from_f64(1e-20).unwrap();
        s_std.feasibility_jump = false;
        let mut solver_std = DefaultSolver::new(&p, &q, &a, &b, &cones, s_std).unwrap();
        solver_std.solve();
        assert!(
            matches!(
                solver_std.solution.status,
                SolverStatus::DualInfeasible | SolverStatus::AlmostDualInfeasible
            ),
            "unexpected std status {:?}",
            solver_std.solution.status
        );

        let mut s_jump = settings::<Bits256>();
        s_jump.tol_feas = Bits256::from_f64(1e-20).unwrap();
        s_jump.feasibility_jump = true;
        let mut solver_jump = DefaultSolver::new(&p, &q, &a, &b, &cones, s_jump).unwrap();
        solver_jump.solve();
        assert_eq!(solver_jump.solution.status, SolverStatus::DualInfeasible);
        assert!(
            solver_jump.solution.iterations < solver_std.solution.iterations,
            "jump iters {} should be strictly < std iters {}",
            solver_jump.solution.iterations,
            solver_std.solution.iterations
        );
    }
}
