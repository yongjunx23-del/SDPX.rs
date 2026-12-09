use sdpx_solver::algebra::{CscMatrix, FloatT};
use sdpx_solver::solver::*;

fn number<T: FloatT>(x: f64) -> T {
    T::from_f64(x).unwrap()
}

fn compare<T: FloatT>() {
    let q = vec![T::one(); 2];
    let b = vec![-T::one(), T::zero(), -T::one()];
    let p = CscMatrix::zeros((2, 2));
    let linear = CscMatrix::zeros((3, 2));
    let block = SampledBlock {
        row_start: 0,
        column_start: 0,
        dim: 1,
        basis_rows: 2,
        basis_cols: 2,
        basis: vec![T::one(), number(0.25), number(0.25), T::one()],
        weights: vec![-T::one(); 2],
    };
    let operator = SampledOperator::new(linear.clone(), vec![block.clone()]).unwrap();
    let a = operator.materialize();
    let cones = vec![PSDTriangleConeT(2)];
    let mut settings = DefaultSettings::<T>::default();
    settings.verbose = false;
    settings.direct_solve_method = "qdldl".into();
    settings.kkt_form = "condensed".into();
    let tol = number::<T>(if T::precision_bits() > 53 {
        1e-28
    } else {
        1e-9
    });
    settings.tol_feas = tol;
    settings.tol_gap_abs = tol;
    settings.tol_gap_rel = tol;
    let mut generic = DefaultSolver::new(&p, &q, &a, &b, &cones, settings.clone()).unwrap();
    let mut sampled =
        DefaultSolver::new_sampled(&p, &q, &linear, &b, &cones, vec![block], settings).unwrap();
    assert_eq!(sampled.info.linsolver.name, "condensed_sampled_qdldl");
    // The factor route retains Ruiz and chooses a genuinely scalar PSD map.
    let e = &sampled.data.equilibration.e;
    assert!(e.iter().all(|v| *v == e[0]));
    generic.solve();
    sampled.solve();
    assert_eq!(generic.solution.status, SolverStatus::Solved);
    assert_eq!(sampled.solution.status, SolverStatus::Solved);
    // Symmetry makes both primal variables 1/(1-1/4)^2 = 16/9.
    let expected = number::<T>(16.) / number(9.);
    let bound = number::<T>(128.) * tol;
    for x in &sampled.solution.x {
        assert!((*x - expected).abs() <= bound);
    }
    assert!((sampled.solution.obj_val - generic.solution.obj_val).abs() <= bound);
    // Evaluate original factors outside the solver, independently of its CSC.
    let mut residual = b.iter().map(|v| -*v).collect::<Vec<_>>();
    operator.apply(
        &mut residual,
        &sampled.solution.x,
        T::one(),
        T::one(),
        &mut SampledWorkspace::new(&operator),
    );
    for (r, s) in residual.iter().zip(&sampled.solution.s) {
        assert!((*r + *s).abs() <= bound);
    }
    // Updating affine terms retains factors.
    let twice_b: Vec<_> = b.iter().map(|v| number::<T>(2.) * *v).collect();
    sampled.update_b(&twice_b).unwrap();
    sampled.update_q(&q).unwrap();
    sampled.solve();
    assert_eq!(sampled.solution.status, SolverStatus::Solved);
    for x in &sampled.solution.x {
        assert!((*x - number::<T>(2.) * expected).abs() <= number::<T>(4.) * bound);
    }
}

#[test]
fn sampled_solver_float64() {
    compare::<f64>();
}
#[test]
fn sampled_solver_mpfr256() {
    compare::<sdpx_arithmetic::Bits256>();
}
#[test]
fn sampled_solver_mpfr512() {
    compare::<sdpx_arithmetic::Bits512>();
}

#[test]
fn sampled_singleton_retains_factors() {
    let linear = CscMatrix::<f64>::zeros((1, 1));
    let block = SampledBlock {
        row_start: 0,
        column_start: 0,
        dim: 1,
        basis_rows: 1,
        basis_cols: 1,
        basis: vec![1.],
        weights: vec![-1.],
    };
    let mut settings = DefaultSettings::default();
    settings.verbose = false;
    settings.kkt_form = "condensed".into();
    let mut solver = DefaultSolver::new_sampled(
        &CscMatrix::zeros((1, 1)),
        &[1.],
        &linear,
        &[-1.],
        &[PSDTriangleConeT(1)],
        vec![block],
        settings,
    )
    .unwrap();
    assert!(solver.info.linsolver.name.contains("sampled"));
    assert!(matches!(solver.data.cones[0], PSDTriangleConeT(1)));
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert!((solver.solution.x[0] - 1.).abs() < 1e-7);
}

#[test]
fn sampled_blocks_must_cover_whole_psd_cones() {
    let block = SampledBlock {
        row_start: 0,
        column_start: 0,
        dim: 1,
        basis_rows: 2,
        basis_cols: 1,
        basis: vec![1., 1.],
        weights: vec![-1.],
    };
    let result = DefaultSolver::new_sampled(
        &CscMatrix::zeros((1, 1)),
        &[1.],
        &CscMatrix::zeros((3, 1)),
        &[0.; 3],
        &[NonnegativeConeT(3)],
        vec![block],
        DefaultSettings::default(),
    );
    assert!(result.is_err());
}

fn sampled_presolve<T: FloatT>() {
    // Drop two redundant rows and a singleton column before the factor block.
    // Its zero primitive column remains, including its singleton equality.
    let linear = CscMatrix::new(7, 4, vec![0, 1, 1, 1, 2], vec![2, 3], vec![T::one(); 2]);
    let block = SampledBlock {
        row_start: 4,
        column_start: 1,
        dim: 1,
        basis_rows: 2,
        basis_cols: 3,
        basis: vec![
            T::one(),
            number(0.25),
            number(0.25),
            T::one(),
            T::zero(),
            T::zero(),
        ],
        weights: vec![-T::one(), -T::one(), T::zero()],
    };
    let operator = SampledOperator::new(linear.clone(), vec![block.clone()]).unwrap();
    let b = vec![
        T::zero(),
        T::zero(),
        number(2.),
        number(3.),
        -T::one(),
        T::zero(),
        -T::one(),
    ];
    let mut settings = DefaultSettings::<T>::default();
    settings.verbose = false;
    settings.kkt_form = "condensed".into();
    settings.direct_solve_method = "qdldl".into();
    let tol = number::<T>(if T::precision_bits() > 53 {
        1e-28
    } else {
        1e-8
    });
    settings.tol_feas = tol;
    settings.tol_gap_abs = tol;
    settings.tol_gap_rel = tol;
    let mut solver = DefaultSolver::new_sampled(
        &CscMatrix::zeros((4, 4)),
        &[T::one(), T::one(), T::one(), T::zero()],
        &linear,
        &b,
        &[ZeroConeT(4), PSDTriangleConeT(2)],
        vec![block],
        settings,
    )
    .unwrap();
    assert_eq!(solver.variables.z.len(), 4);
    assert_eq!(solver.variables.x.len(), 3);
    assert_eq!(solver.info.linsolver.name, "condensed_sampled_qdldl");
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert_eq!(&solver.solution.s[..2], &[T::zero(); 2]);
    assert_eq!(&solver.solution.z[..2], &[T::zero(); 2]);
    assert_eq!(solver.solution.x[0], number(2.));
    assert!((solver.solution.x[3] - number(3.)).abs() < number::<T>(128.) * tol);
    assert!(
        (solver.solution.obj_val - number::<T>(50.) / number(9.)).abs() < number::<T>(128.) * tol
    );
    let mut residual = b.iter().map(|v| -*v).collect::<Vec<_>>();
    operator.apply(
        &mut residual,
        &solver.solution.x,
        T::one(),
        T::one(),
        &mut SampledWorkspace::new(&operator),
    );
    for (r, s) in residual.iter().zip(&solver.solution.s) {
        assert!((*r + *s).abs() < number::<T>(128.) * tol);
    }
}
#[test]
fn sampled_presolve_f64() {
    sampled_presolve::<f64>();
}
#[test]
fn sampled_presolve_256() {
    sampled_presolve::<sdpx_arithmetic::Bits256>();
}
#[test]
fn sampled_presolve_512() {
    sampled_presolve::<sdpx_arithmetic::Bits512>();
}

#[test]
fn sampled_update_q_syncs_dual_jump() {
    // Regression: DefaultSolver::update_q must also update data.jump.0 so
    // find_dual_feasible certifies the updated q rather than the stale q.
    let p = CscMatrix::<f64>::zeros((1, 1));
    let linear = CscMatrix::<f64>::zeros((1, 1));
    let block = SampledBlock {
        row_start: 0,
        column_start: 0,
        dim: 1,
        basis_rows: 1,
        basis_cols: 1,
        basis: vec![1.0],
        weights: vec![-1.0],
    };
    let mut settings = DefaultSettings::<f64>::default();
    settings.verbose = false;
    settings.presolve_enable = false;
    settings.find_dual_feasible = true;
    settings.kkt_form = "condensed".into();
    let mut solver = DefaultSolver::new_sampled(
        &p,
        &[1.0],
        &linear,
        &[-1.0],
        &[PSDTriangleConeT(1)],
        vec![block],
        settings,
    )
    .unwrap();
    // Update q to -1.0 (dual feasible requires -z = -1 => z = 1 >= 0; wait:
    // A^T z + q = 0 with A = [-1] => -z + q = 0 => z = q. So q = 1 -> z = 1 >= 0
    // is dual feasible, while q = -1 -> z = -1 < 0 is NOT dual feasible!).
    solver.update_q(&[-1.0_f64][..]).unwrap();
    solver.solve();
    assert_ne!(
        solver.solution.status,
        SolverStatus::DualFeasible,
        "stale jump q=1 must not falsely certify q=-1 as dual feasible"
    );
}
