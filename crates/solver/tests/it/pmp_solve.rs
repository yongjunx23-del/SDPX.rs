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

#[test]
fn pmp_direct_sdpxb_matches_sdpb_json_and_solves_identically() {
    use sdpx_arithmetic::{Bits256, Scalar};
    use std::fs::File;
    use std::io::BufReader;

    let pmp_json = r#"{"objective":["0","1"],"PositiveMatrixWithPrefactorArray":[
        {"prefactor":{"constant":"1","base":"0.5","poles":[]},
         "polynomials":[[[["1","0","1"],["-1"]]]]},
        {"prefactor":{"constant":"1","base":"0.25","poles":["-1"]},
         "polynomials":[[[["2","1","0.5"],["0","0.25"]],[["0.1","-0.2"],["0.05"]]],
                        [[["0.1","-0.2"],["0.05"]],[["3","0","1"],["-0.5","0.1"]]]]}
    ]}"#;
    let pmp_xml = r#"<sdp>
  <objective><elt>0</elt><elt>1</elt></objective>
  <polynomialVectorMatrices>
    <polynomialVectorMatrix>
      <rows>1</rows><cols>1</cols>
      <elements>
        <polynomialVector>
          <polynomial><coeff>1</coeff><coeff>0</coeff><coeff>1</coeff></polynomial>
          <polynomial><coeff>-1</coeff></polynomial>
        </polynomialVector>
      </elements>
      <samplePoints><elt>0</elt><elt>1</elt><elt>2</elt></samplePoints>
      <sampleScalings><elt>1</elt><elt>0.5</elt><elt>0.25</elt></sampleScalings>
      <bilinearBasis><polynomial><coeff>1</coeff></polynomial><polynomial><coeff>0</coeff><coeff>1</coeff></polynomial></bilinearBasis>
    </polynomialVectorMatrix>
  </polynomialVectorMatrices>
</sdp>"#;

    let dir = tempfile::tempdir().unwrap();
    for (tag, ext, body) in [("json", "json", pmp_json), ("xml", "xml", pmp_xml)] {
        let input = dir.path().join(format!("in_{tag}.{ext}"));
        std::fs::write(&input, body).unwrap();
        let sdp_dir = dir.path().join(format!("sdp_{tag}"));
        let sdpxb_path = dir.path().join(format!("sdp_{tag}.sdpxb"));

        sdpx_pmp::convert_file::<Bits256>(&input, &sdp_dir, 2, false).unwrap();
        sdpx_pmp::convert_file::<Bits256>(&input, &sdpxb_path, 2, false).unwrap();

        let from_json_sampled = read_sdpb_sampled::<Bits256>(&sdp_dir).unwrap();
        let from_json = from_json_sampled.problem;
        let (from_bin, meta_json) = JsonProblem::<Bits256>::read_auto_with_meta(BufReader::new(
            File::open(&sdpxb_path).unwrap(),
        ))
        .unwrap();
        assert!(
            !meta_json.is_empty(),
            "{tag} .sdpxb should carry embedded sampled metadata"
        );
        let meta: serde_json::Value = serde_json::from_slice(&meta_json).unwrap();
        assert_eq!(
            meta["num_equalities"].as_u64().unwrap() as usize,
            from_json_sampled.num_equalities
        );
        let bin_const: Bits256 = meta["objective_constant"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(bin_const, from_json_sampled.objective_constant);
        assert_eq!(
            meta["grams"].as_array().unwrap().len(),
            from_json_sampled.grams.len()
        );

        assert_eq!(from_json.cones, from_bin.cones, "{tag} cones mismatch");
        assert_eq!(from_json.q, from_bin.q, "{tag} q mismatch");
        assert_eq!(from_json.b, from_bin.b, "{tag} b mismatch");
        assert_eq!(from_json.A, from_bin.A, "{tag} A mismatch");
        assert_eq!(
            from_json.sampled.len(),
            from_bin.sampled.len(),
            "{tag} sampled len mismatch"
        );
        for (a, b) in from_json.sampled.iter().zip(&from_bin.sampled) {
            assert_eq!(a.row_start, b.row_start);
            assert_eq!(a.column_start, b.column_start);
            assert_eq!(a.dim, b.dim);
            assert_eq!(a.basis_rows, b.basis_rows);
            assert_eq!(a.basis_cols, b.basis_cols);
            assert_eq!(a.basis, b.basis);
            assert_eq!(a.weights, b.weights);
        }

        let tol: Bits256 = "1e-24".parse().unwrap();
        let mut p1 = from_json;
        let mut p2 = from_bin;
        for p in [&mut p1, &mut p2] {
            p.settings.tol_gap_abs = tol;
            p.settings.tol_gap_rel = tol;
            p.settings.tol_feas = tol;
            p.settings.verbose = false;
        }
        let mut s1 = p1.into_solver().unwrap();
        let mut s2 = p2.into_solver().unwrap();
        s1.solve();
        s2.solve();
        assert_eq!(s1.solution.status, SolverStatus::Solved);
        assert_eq!(s2.solution.status, SolverStatus::Solved);
        assert_eq!(s1.solution.iterations, s2.solution.iterations);
        let diff = (s1.solution.obj_val - s2.solution.obj_val).abs();
        let eps: Bits256 = "1e-60".parse().unwrap();
        assert!(diff < eps, "{tag} obj diff {diff:?}");
    }
}
