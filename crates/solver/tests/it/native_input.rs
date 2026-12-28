#![cfg(feature = "serde")]
use sdpx_arithmetic::{MpFloat, Scalar};
use sdpx_solver::solver::*;
use std::{fs, process::Command};

const LP: &str = r#"{
  "P":{"m":1,"n":1,"colptr":[0,0],"rowval":[],"nzval":[]},
  "q":[1],"A":{"m":1,"n":1,"colptr":[0,1],"rowval":[0],"nzval":[-1]},
  "b":[-1],"cones":[{"NonnegativeConeT":1}],"settings":{"verbose":false}
}"#;

#[test]
fn mpfr_json_retains_digits_and_rejects_f64_transport() {
    type T = MpFloat<4>;
    let exact = "1.0000000000000000000000000000000000000000000000000000000001";
    let input = LP.replace("\"q\":[1]", &format!("\"q\":[\"{exact}\"]"));
    let data = JsonProblem::<T>::read(input.as_bytes()).unwrap();
    assert_eq!(data.q[0], exact.parse().unwrap());
    assert_ne!(data.q[0], "1".parse().unwrap());
    let json = serde_json::to_string(&data.q).unwrap();
    let recovered: Vec<T> = serde_json::from_str(&json).unwrap();
    assert_eq!(data.q, recovered);
    let mut bytes = Vec::new();
    data.write(&mut bytes).unwrap();
    let reread = JsonProblem::<T>::read(bytes.as_slice()).unwrap();
    assert_eq!(reread.q, data.q);
    assert_eq!(reread.settings.time_limit, f64::INFINITY);
    for bad in ["1.25", "\"NaN\"", "\"inf\"", "1e100"] {
        let input = LP.replace("\"q\":[1]", &format!("\"q\":[{bad}]"));
        assert!(JsonProblem::<T>::read(input.as_bytes()).is_err(), "{bad}");
    }
    let mut solver = data.into_solver().unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert!((solver.solution.x[0] - "1".parse::<T>().unwrap()).abs() < "1e-20".parse().unwrap());
}

#[test]
fn native_cli_status_settings_and_precision() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("input.json");
    fs::write(&input, LP).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_sdpx"))
            .arg(&input)
            .args(args)
            .output()
            .unwrap()
    };
    let extra: &[&str] = if cfg!(feature = "all-precisions") {
        &["768", "2048"]
    } else if cfg!(feature = "prec-768") {
        &["768"]
    } else {
        &[]
    };
    for precision in ["53", "128", "256", "512", "1024"]
        .into_iter()
        .chain(extra.iter().copied())
    {
        let output = run(&["--precision", precision, "--threads", "1"]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let point: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(point["status"], "Solved");
        assert_eq!(point["precision_bits"], precision.parse::<usize>().unwrap());
        assert!(point.get("psd_direction").is_none());
        assert_eq!(point["mpi_world_size"], 1);
        assert_eq!(point["output_rank"], 0);
        assert_eq!(point["settings"]["equilibrate_enable"], true);
        assert_eq!(point["settings"]["presolve_enable"], true);
        assert!(point["api_seconds"].as_f64().unwrap() > 0.0);
        assert_eq!(point["x"][0].is_string(), precision != "53");
        if precision == "53" || precision == "256" {
            let settings_path = temp.path().join("roundtrip-settings.json");
            fs::write(
                &settings_path,
                serde_json::to_vec(&point["settings"]).unwrap(),
            )
            .unwrap();
            let rerun = run(&[
                "--precision",
                precision,
                "--settings",
                settings_path.to_str().unwrap(),
            ]);
            assert!(
                rerun.status.success(),
                "{}",
                String::from_utf8_lossy(&rerun.stderr)
            );
            let repeated: serde_json::Value = serde_json::from_slice(&rerun.stdout).unwrap();
            assert_eq!(repeated["x"], point["x"]);
        }
    }
    let settings = temp.path().join("settings.json");
    fs::write(
        &settings,
        r#"{"max_iter":0,"verbose":false,"presolve_enable":false}"#,
    )
    .unwrap();
    let output = run(&["--settings", settings.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(2));
    let point: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(point["status"], "MaxIterations");
    assert_eq!(run(&["--precision", "106"]).status.code(), Some(1));
    assert_eq!(run(&["--direction", "typo"]).status.code(), Some(1));
    assert_eq!(run(&["--unknown"]).status.code(), Some(1));
    let malformed = LP.replace("\"colptr\":[0,1]", "\"colptr\":[1,1]");
    fs::write(&input, malformed).unwrap();
    let output = run(&[]);
    assert_eq!(output.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"));
}

#[test]
fn native_cli_rejects_bad_cones_and_reports_infeasibility() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("input.json");
    let run = |bits: &str| {
        Command::new(env!("CARGO_BIN_EXE_sdpx"))
            .arg(&input)
            .args(["--precision", bits, "--quiet"])
            .output()
            .unwrap()
    };
    for cone in [
        r#"{"GenPowerConeT":[[],1]}"#,
        r#"{"GenPowerConeT":[[1,1],0]}"#,
        r#"{"PowerConeT":0}"#,
    ] {
        fs::write(&input, LP.replace(r#"{"NonnegativeConeT":1}"#, cone)).unwrap();
        let output = run("53");
        assert_eq!(output.status.code(), Some(1));
        assert!(!String::from_utf8_lossy(&output.stderr).contains("panicked"));
    }
    // A one-dimensional SOC is deliberately supported and collapses to NN.
    fs::write(&input, LP.replace("NonnegativeConeT", "SecondOrderConeT")).unwrap();
    assert!(run("53").status.success());
    fs::write(
        &input,
        r#"{
      "P":{"m":1,"n":1,"colptr":[0,0],"rowval":[],"nzval":[]},
      "q":[-1],"A":{"m":0,"n":1,"colptr":[0,0],"rowval":[],"nzval":[]},
      "b":[],"cones":[],"settings":{"verbose":false}
    }"#,
    )
    .unwrap();
    for bits in ["53", "256"] {
        let output = run(bits);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let point: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(point["status"], "DualInfeasible");
        assert!(point["objective"].is_null());
        assert!(point["dual_objective"].is_null());
    }
}

#[cfg(feature = "pmp")]
fn sampled_fixture_sdpxb<T: sdpx_arithmetic::Scalar + std::str::FromStr>(
    path: &std::path::Path,
) {
    let norm = sdpx_pmp::Normalization {
        constant: T::from_f64(3.0).unwrap(),
        rhs: vec![T::one()],
        pivot: 0,
        norm: vec![T::one(), T::zero()],
    };
    let two = T::from_f64(2.0).unwrap();
    let block = sdpx_pmp::SampledColumns {
        dim: 2,
        points: 1,
        width: 1,
        c: vec![T::one(), T::zero(), T::one()],
        b: vec![vec![(0, T::one())], vec![], vec![(0, T::one())]],
        bases: [vec![two], vec![]],
    };
    sdpx_pmp::write_sdpxb(&norm, &[block], path).unwrap();
}

#[cfg(feature = "pmp")]
#[test]
fn sdpxb_sampled_matches_trace_map_and_native_cli_results() {
    use sdpx_arithmetic::Bits256;
    use std::io::BufReader;
    let temp = tempfile::tempdir().unwrap();
    let sdpxb_f64 = temp.path().join("sampled_f64.sdpxb");
    let sdpxb_256 = temp.path().join("sampled_256.sdpxb");
    sampled_fixture_sdpxb::<f64>(&sdpxb_f64);
    sampled_fixture_sdpxb::<Bits256>(&sdpxb_256);

    let (problem, meta_json) =
        JsonProblem::<f64>::read_auto_with_meta(BufReader::new(fs::File::open(&sdpxb_f64).unwrap()))
            .unwrap();
    let meta: serde_json::Value = serde_json::from_slice(&meta_json).unwrap();
    assert_eq!(meta["objective_constant"], "3");
    assert_eq!(meta["num_equalities"], 1);
    assert_eq!(meta["grams"][0]["row_start"], 1);
    assert_eq!(meta["grams"][0]["side"], 2);
    let operator = SampledOperator::new(problem.A.clone(), problem.sampled.clone()).unwrap();
    let matrix = operator.materialize();
    let mut ax = vec![0.; 4];
    for (column, x) in [1., 2., 3.].iter().enumerate() {
        for i in matrix.colptr[column]..matrix.colptr[column + 1] {
            ax[matrix.rowval[i]] += matrix.nzval[i] * x;
        }
    }
    assert_eq!(ax[0], 4.);
    assert_eq!(ax[1], -4.);
    assert!((ax[2] + 4. * 2f64.sqrt()).abs() < 1e-14);
    assert_eq!(ax[3], -12.);
    for (precision, path) in [("53", &sdpxb_f64), ("256", &sdpxb_256)] {
        let output = Command::new(env!("CARGO_BIN_EXE_sdpx"))
            .arg(path)
            .args(["--precision", precision, "--threads", "1", "--quiet", "--summary-only"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let point: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(point["status"], "Solved");
        assert!(point["x"].as_array().unwrap().is_empty());
        let objective = &point["original_objective"];
        let value = objective
            .as_f64()
            .unwrap_or_else(|| objective.as_str().unwrap().parse().unwrap());
        assert!((value - 4.).abs() < 1e-8);
        assert_eq!(point["sampled_y"].as_array().unwrap().len(), 1);
    }
    // Auto-detect wire precision from `.sdpxb` header without `--precision`
    // (both from file path and from stdin `-`).
    let auto_file = Command::new(env!("CARGO_BIN_EXE_sdpx"))
        .arg(&sdpxb_256)
        .args(["--threads", "1", "--quiet", "--summary-only"])
        .output()
        .unwrap();
    assert!(
        auto_file.status.success(),
        "{}",
        String::from_utf8_lossy(&auto_file.stderr)
    );
    let auto_point: serde_json::Value = serde_json::from_slice(&auto_file.stdout).unwrap();
    assert_eq!(auto_point["status"], "Solved");
    assert_eq!(auto_point["precision_bits"], 256);

    let mut child = Command::new(env!("CARGO_BIN_EXE_sdpx"))
        .args(["-", "--threads", "1", "--quiet", "--summary-only"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&fs::read(&sdpxb_256).unwrap())
            .unwrap();
    }
    let auto_stdin = child.wait_with_output().unwrap();
    assert!(
        auto_stdin.status.success(),
        "{}",
        String::from_utf8_lossy(&auto_stdin.stderr)
    );
    let stdin_point: serde_json::Value = serde_json::from_slice(&auto_stdin.stdout).unwrap();
    assert_eq!(stdin_point["status"], "Solved");
    assert_eq!(stdin_point["precision_bits"], 256);

    // Explicit mismatched `--precision` against wire `.sdpxb` must still fail cleanly.
    let mismatch = Command::new(env!("CARGO_BIN_EXE_sdpx"))
        .arg(&sdpxb_256)
        .args(["--precision", "128", "--threads", "1", "--quiet"])
        .output()
        .unwrap();
    assert!(!mismatch.status.success());

    // Directories are cleanly rejected in v1.0
    let dir_out = Command::new(env!("CARGO_BIN_EXE_sdpx"))
        .arg(temp.path())
        .args(["--precision", "53", "--threads", "1", "--quiet"])
        .output()
        .unwrap();
    assert!(!dir_out.status.success());
}

#[cfg(feature = "pmp")]
#[test]
fn sampled_numeric_keeps_matrix_sample_and_parity_order() {
    use sdpx_solver::solver::sampled::sampled_from_numeric;
    let norm = sdpx_pmp::Normalization {
        constant: 3.0f64,
        rhs: vec![1.0],
        pivot: 0,
        norm: vec![1.0, 0.0],
    };
    let block = sdpx_pmp::SampledColumns {
        dim: 2,
        points: 2,
        width: 1,
        c: vec![1., 2., 3., 4., 5., 6.],
        b: vec![
            vec![(0, 1.)],
            vec![(0, 2.)],
            vec![(0, 3.)],
            vec![(0, 4.)],
            vec![(0, 5.)],
            vec![(0, 6.)],
        ],
        // Column-major: col 0 = [1, 3], col 1 = [2, 4] for even; col 0 = [5], col 1 = [6] for odd.
        bases: [vec![1., 3., 2., 4.], vec![5., 6.]],
    };
    let data = sampled_from_numeric(&norm, [block]).unwrap();
    assert_eq!(
        data.grams
            .iter()
            .map(|g| (g.parity, g.row_start, g.side))
            .collect::<Vec<_>>(),
        vec![(0, 1, 4), (1, 11, 2)]
    );
    let matrix = SampledOperator::new(data.problem.A, data.problem.sampled)
        .unwrap()
        .materialize();
    let column = |j: usize| {
        let mut values = vec![0.; matrix.m];
        for k in matrix.colptr[j]..matrix.colptr[j + 1] {
            values[matrix.rowval[k]] = matrix.nzval[k];
        }
        values
    };
    let cross = column(2);
    for (row, value) in [
        (0, 3.),
        (4, -1. / 2f64.sqrt()),
        (5, -3. / 2f64.sqrt()),
        (7, -3. / 2f64.sqrt()),
        (8, -9. / 2f64.sqrt()),
        (12, -25. / 2f64.sqrt()),
    ] {
        assert!((cross[row] - value).abs() < 1e-13);
    }
    assert_eq!(cross.iter().filter(|x| **x != 0.).count(), 6);
    let last = column(5);
    for (row, value) in [
        (0, 6.),
        (6, -4.),
        (9, -8. * 2f64.sqrt()),
        (10, -16.),
        (13, -36.),
    ] {
        assert!((last[row] - value).abs() < 1e-13);
    }
    assert_eq!(last.iter().filter(|x| **x != 0.).count(), 5);
}
