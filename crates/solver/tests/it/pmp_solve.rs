//! End to end: PMP JSON -> sampled SDP directory -> solve. Maximize y subject
//! to 1 - y + x^2 >= 0 for x >= 0, whose optimum is y = 1.
#![cfg(feature = "serde")]
use sdpx_arithmetic::Bits128;
use sdpx_pmp::PolynomialMatrixProgram;
use sdpx_solver::solver::*;

#[test]
fn readme_pmp_solves_to_one() {
    let pmp: PolynomialMatrixProgram = serde_json::from_str(
        r#"{"objective":["0","1"],"PositiveMatrixWithPrefactorArray":[{
            "prefactor":{"constant":"1","base":"0.5","poles":[]},
            "polynomials":[[[["1","0","1"],["-1"]]]]}]}"#,
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("sdp");
    pmp.write_sdp::<Bits128>(&out).unwrap();
    let sdp = read_sdpb_sampled::<Bits128>(&out).unwrap();
    let mut problem = sdp.problem;
    let tol: Bits128 = "1e-20".parse().unwrap();
    problem.settings.tol_gap_abs = tol;
    problem.settings.tol_gap_rel = tol;
    problem.settings.tol_feas = tol;
    problem.settings.verbose = false;
    let mut solver = problem.into_solver().unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    let y = -solver.solution.z[0];
    let one: Bits128 = "1".parse().unwrap();
    let tol: Bits128 = "1e-15".parse().unwrap();
    let error = y - one;
    assert!(error < tol && -error < tol, "y = {y:?}");
}

#[test]
fn numeric_sampling_and_refresh_match_file_and_cold_solver() {
    use sdpx_pmp::{Normalization, SamplingGrid};
    use sdpx_solver::solver::sampled::sampled_from_numeric;
    type T = Bits128;
    let number = |s: &str| s.parse::<T>().unwrap();
    let (zero, one) = (number("0"), number("1"));
    let grid = SamplingGrid::new(3, one, number("0.5"), vec![]).unwrap();
    let make = |a: T, b: T, c: T, grid: &SamplingGrid<T>| {
        let norm = Normalization::new(&[zero, b], vec![one, zero], None).unwrap();
        let coeff = [vec![c, zero, one], vec![-a]];
        let block = grid.sample(1, &norm, |_, _, k| &coeff[k]).unwrap();
        let mut p = sampled_from_numeric(&norm, [block]).unwrap().problem;
        p.settings.kkt_form = "condensed".into();
        p.settings.verbose = false;
        p.settings.presolve_enable = false;
        p.settings.tol_feas = number("1e-17");
        p.settings.tol_gap_abs = number("1e-17");
        p.settings.tol_gap_rel = number("1e-17");
        p
    };
    let p = make(one, one, one, &grid);
    let file: PolynomialMatrixProgram = serde_json::from_str(
        r#"{"objective":["0","1"],"PositiveMatrixWithPrefactorArray":[{
            "prefactor":{"constant":"1","base":"0.5","poles":[]},
            "polynomials":[[[["1","0","1"],["-1"]]]]}]}"#,
    )
    .unwrap();
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("p");
    file.write_sdp::<T>(&path).unwrap();
    let other = read_sdpb_sampled::<T>(&path).unwrap().problem;
    assert_eq!(other.q, p.q);
    assert_eq!(other.b, p.b);
    assert_eq!(other.A, p.A);
    assert_eq!(p.sampled.len(), 2);
    for (a, b) in other.sampled.iter().zip(&p.sampled) {
        assert_eq!(a.basis, b.basis);
        assert_eq!(a.weights, b.weights);
    }
    let mut solver = p.into_solver().unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    // A parameter change can use an earlier interior point. A continuation
    // of the identical sampled problem must still take the final iterate.
    let centered = solver.warm_checkpoint().unwrap().iter();
    assert!(centered > 0 && centered < solver.snapshot_checkpoint().unwrap().iter());
    let mut same = make(one, one, one, &grid).into_solver().unwrap();
    same.warm_start_from(&solver).unwrap();
    same.solve();
    assert_eq!(same.solution.status, SolverStatus::Solved);
    assert_eq!(same.solution.iterations, 0);

    let second = SamplingGrid::new(3, one, number("0.42"), vec![]).unwrap();
    for rule in [&grid, &second] {
        let mut q = make(number("1.1"), number("1.3"), number("1.6"), rule);
        assert!(solver.try_update_sampled(&q).unwrap());
        solver.warm_start_from_self().unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        let old = solver.data.q.clone();
        q.A.colptr[1] = 0;
        assert!(!solver.try_update_sampled(&q).unwrap());
        assert_eq!(old, solver.data.q);
        q.A.colptr[1] = 1;
        let mut cold = q.into_solver().unwrap();
        cold.solve();
        assert_eq!(cold.solution.status, SolverStatus::Solved);
        let delta = solver.solution.obj_val - cold.solution.obj_val;
        assert!(delta < number("1e-14") && -delta < number("1e-14"));
    }
}
