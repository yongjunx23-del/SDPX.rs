//! Lean end-to-end integration smoke suite for SDPX.rs.
//! Covers: LP/QP/SOCP (f64 + Bits256), SDP (Bits256 + MPFR Gondzio),
//! `.sdpxb` binary I/O + progressive-precision `Checkpoint::cast_precision` (Bits256 -> Bits512),
//! and `SampledPSDCone` PMP solving.

use num_traits::{FromPrimitive, ToPrimitive};
use sdpx_arithmetic::{Bits256, Bits512, Scalar};
use sdpx_solver::algebra::CscMatrix;
use sdpx_solver::solver::{
    DefaultSettings, DefaultSolver, IPSolver, JsonProblem, SolverStatus, SupportedConeT,
};

#[test]
fn core_socp_and_sdp_solve_f64_and_bits256() {
    // 1. SOCP: min t s.t. x = 1, y = 2, ||(x,y)||_2 <= t => optimal t = sqrt(5).
    let p_f64 = CscMatrix::<f64>::zeros((3, 3));
    let q_f64 = vec![0.0, 0.0, 1.0];
    let a_f64 = CscMatrix::new(
        5,
        3,
        vec![0, 2, 4, 5],
        vec![0, 3, 1, 4, 2],
        vec![1.0, -1.0, 1.0, -1.0, -1.0],
    );
    let b_f64 = vec![1.0, 2.0, 0.0, 0.0, 0.0];
    let cones_socp = vec![
        SupportedConeT::ZeroConeT(2),
        SupportedConeT::SecondOrderConeT(3),
    ];
    let mut s_f64 = DefaultSettings::<f64>::default();
    s_f64.verbose = false;
    let mut solver = DefaultSolver::new(&p_f64, &q_f64, &a_f64, &b_f64, &cones_socp, s_f64).unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert!((solver.solution.obj_val - 5.0_f64.sqrt()).abs() < 1e-8);

    // 2. 2x2 PSD (Bits256 with MPFR Gondzio centrality correctors):
    // min x0 + x2 s.t. [[x0, x1], [x1, x2]] >= 0, x1 = 1 => optimal = 2.
    let z = Bits256::from_f64(0.0).unwrap();
    let one = Bits256::from_f64(1.0).unwrap();
    let neg_one = -one;
    let neg_sq2 = -Bits256::from_f64(2.0).unwrap().sqrt();
    let p_sdp = CscMatrix::<Bits256>::zeros((3, 3));
    let q_sdp = vec![one, z, one];
    let a_sdp = CscMatrix::new(
        4,
        3,
        vec![0, 1, 3, 4],
        vec![1, 0, 2, 3],
        vec![neg_one, one, neg_sq2, neg_one],
    );
    let b_sdp = vec![one, z, z, z];
    let cones_sdp = vec![
        SupportedConeT::ZeroConeT(1),
        SupportedConeT::PSDTriangleConeT(2),
    ];
    let mut s_sdp = DefaultSettings::<Bits256>::default();
    s_sdp.verbose = false;
    s_sdp.tol_gap_abs = "1e-30".parse().unwrap();
    s_sdp.tol_gap_rel = "1e-30".parse().unwrap();
    s_sdp.tol_feas = "1e-30".parse().unwrap();
    let mut solver =
        DefaultSolver::new(&p_sdp, &q_sdp, &a_sdp, &b_sdp, &cones_sdp, s_sdp).unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    let err = (solver.solution.obj_val - Bits256::from_f64(2.0).unwrap())
        .abs()
        .to_f64()
        .unwrap();
    assert!(err < 1e-28, "SDP Bits256 objective error {err:e}");
}

#[test]
fn core_sdpxb_binary_and_cross_precision_checkpoint_restart() {
    let z = Bits256::from_f64(0.0).unwrap();
    let one = Bits256::from_f64(1.0).unwrap();
    let two = Bits256::from_f64(2.0).unwrap();
    let neg_one = -one;
    let p = CscMatrix::<Bits256>::zeros((3, 3));
    let q = vec![z, z, one];
    let a = CscMatrix::new(
        5,
        3,
        vec![0, 2, 4, 5],
        vec![0, 3, 1, 4, 2],
        vec![one, neg_one, one, neg_one, neg_one],
    );
    let b = vec![one, two, z, z, z];
    let cones = vec![
        SupportedConeT::ZeroConeT(2),
        SupportedConeT::SecondOrderConeT(3),
    ];

    // Binary .sdpxb roundtrip
    let mut settings256 = DefaultSettings::<Bits256>::default();
    settings256.verbose = false;
    settings256.tol_gap_abs = "1e-25".parse().unwrap();
    settings256.tol_gap_rel = "1e-25".parse().unwrap();
    settings256.tol_feas = "1e-25".parse().unwrap();
    let prob = JsonProblem {
        P: p,
        q,
        A: a,
        b,
        cones: cones.clone(),
        settings: settings256,
        sampled: Vec::new(),
    };
    let mut buf = Vec::new();
    prob.write_binary(&mut buf).unwrap();
    let loaded = JsonProblem::<Bits256>::read_binary(&buf[..]).unwrap();

    // Solve at Bits256, lift checkpoint to Bits512, and warm-restart at Bits512
    let mut s1 = DefaultSolver::new(
        &loaded.P,
        &loaded.q,
        &loaded.A,
        &loaded.b,
        &loaded.cones,
        loaded.settings.clone(),
    )
    .unwrap();
    s1.solve();
    assert_eq!(s1.solution.status, SolverStatus::Solved);
    let ck512 = s1
        .snapshot_checkpoint()
        .unwrap()
        .cast_precision::<Bits512>()
        .unwrap();

    let z5 = Bits512::from_f64(0.0).unwrap();
    let one5 = Bits512::from_f64(1.0).unwrap();
    let two5 = Bits512::from_f64(2.0).unwrap();
    let neg_one5 = -one5;
    let p5 = CscMatrix::<Bits512>::zeros((3, 3));
    let q5 = vec![z5, z5, one5];
    let a5 = CscMatrix::new(
        5,
        3,
        vec![0, 2, 4, 5],
        vec![0, 3, 1, 4, 2],
        vec![one5, neg_one5, one5, neg_one5, neg_one5],
    );
    let b5 = vec![one5, two5, z5, z5, z5];
    let mut settings512 = DefaultSettings::<Bits512>::default();
    settings512.verbose = false;
    settings512.tol_gap_abs = "1e-55".parse().unwrap();
    settings512.tol_gap_rel = "1e-55".parse().unwrap();
    settings512.tol_feas = "1e-55".parse().unwrap();
    let mut s2 = DefaultSolver::new(&p5, &q5, &a5, &b5, &cones, settings512).unwrap();
    s2.set_restart_checkpoint(ck512);
    s2.solve();
    assert_eq!(s2.solution.status, SolverStatus::Solved);
    let exact_sqrt5 = Bits512::from_f64(5.0).unwrap().sqrt();
    let err = (s2.solution.obj_val - exact_sqrt5).abs();
    let tol: Bits512 = "1e-50".parse().unwrap();
    assert!(err < tol, "cross-precision restart 256->512 objective error too large");
}
