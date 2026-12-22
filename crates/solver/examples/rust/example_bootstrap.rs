//! Solve a canonical binary `.sdpxb` (v1.0) bootstrap problem at 512 bits.
use sdpx_arithmetic::Bits512;
use sdpx_solver::solver::*;
use std::fs::File;
use std::io::BufReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .expect("usage: example_bootstrap <problem.sdpxb>");
    let (mut problem, meta_json) =
        JsonProblem::<Bits512>::read_auto_with_meta(BufReader::with_capacity(
            4 << 20,
            File::open(path)?,
        ))?;
    let zero: Bits512 = "0".parse().unwrap();
    let objective_constant: Bits512 = if meta_json.is_empty() {
        zero
    } else {
        let v: serde_json::Value = serde_json::from_slice(&meta_json)?;
        v["objective_constant"]
            .as_str()
            .unwrap_or("0")
            .parse()
            .unwrap_or(zero)
    };

    let tol: Bits512 = "1e-30".parse().unwrap();
    problem.settings.tol_gap_abs = tol;
    problem.settings.tol_gap_rel = tol;
    problem.settings.tol_feas = tol;
    problem.settings.max_threads = 32;
    problem.settings.verbose = true;

    let mut solver = problem.into_solver()?;
    solver.solve();

    let objective = solver.solution.obj_val + objective_constant;
    println!(
        "{:?} after {} iterations",
        solver.solution.status, solver.solution.iterations
    );
    println!("objective = {}", objective.to_decimal(Some(50)));
    Ok(())
}
