//! Native half of benchmarks/bench.py. A single parsed, unequilibrated problem
//! feeds the writers, the Rust solver, and the independent KKT residual check.
use rayon::prelude::*;
use sdpx_arithmetic::{with_frontend_precisions, FRONTEND_PRECISION_HELP};
use sdpx_solver::{io::ConfigurablePrintTarget, receipt::peak_rss_bytes, solver::*};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    error::Error,
    fs::File,
    io::{self, BufReader},
    path::PathBuf,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    precision: usize,
    threads: u32,
    solve: bool,
    source: Option<PathBuf>,
    settings: Value,
    export: Vec<PathBuf>,
    point: Option<PathBuf>,
    return_x: bool,
    #[serde(default)]
    return_z: bool,
    flip: bool,
    metadata: Value,
    #[serde(default)]
    pmp: bool,
}

mod audit;
fn run<T: PrecompiledSolver + Serialize + DeserializeOwned + std::str::FromStr>(
    o: Request,
) -> Result<Value> {
    let now = Instant::now();
    let mut offset = match o.metadata.get("objective_offset") {
        Some(v) => serde_json::from_value::<T>(v.clone())?,
        None => T::zero(),
    };
    let mut pmp_s = 0.0;
    let mut p = match &o.source {
        Some(path) if path.is_dir() => {
            let s = read_sdpb_sampled::<T>(path)?;
            offset = s.objective_constant;
            s.problem
        }
        Some(path) if o.pmp => {
            let input = sdpx_pmp::PolynomialMatrixProgram::read(path).map_err(|e| e.to_string())?;
            let norm = input.normalization::<T>().map_err(|e| e.to_string())?;
            let blocks = input
                .matrices
                .par_iter()
                .enumerate()
                .map(|(i, m)| m.sample(&norm, true).map_err(|e| format!("block {i}: {e}")))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let s = sampled::sampled_from_numeric(&norm, blocks)?;
            offset = s.objective_constant;
            pmp_s = now.elapsed().as_secs_f64();
            s.problem
        }
        Some(path) => {
            JsonProblem::<T>::read_auto(BufReader::with_capacity(4 << 20, File::open(path)?))?
        }
        None => JsonProblem::<T>::read_auto(BufReader::with_capacity(4 << 20, io::stdin().lock()))?,
    };
    if !p.P.nzval.is_empty() {
        return Err("physics benchmarks require a linear objective".into());
    }
    if o.flip {
        // SDPB maximizes over functionals. Its objective becomes the
        // equality RHS in the sampled conic dual. q encodes the constraint
        // polynomials and must stay unchanged when minimizing instead.
        let target = if o.pmp { &mut p.b } else { &mut p.q };
        for v in target {
            *v = -*v;
        }
        offset = -offset;
    }
    // Preserve any user settings attached to the input, including the requested
    // precision-specific stopping rule. Serialization cannot encode infinity.
    if p.settings.time_limit.is_infinite() {
        p.settings.time_limit = f64::MAX;
    }
    let mut settings = serde_json::to_value(&p.settings)?;
    let opts = settings.as_object_mut().unwrap();
    for (k, v) in o.settings.as_object().ok_or("settings must be an object")? {
        opts.insert(k.clone(), v.clone());
    }
    opts.insert("max_threads".into(), json!(o.threads));
    opts.insert("verbose".into(), json!(false));
    p.settings = serde_json::from_value(settings.clone())?;
    p.settings.validate()?;
    let n = p.q.len();
    let m = p.b.len();
    if n == 0 || m == 0 || p.A.m != m || p.A.n != n {
        return Err("empty or inconsistent benchmark".into());
    }
    let mut out = json!({"n":n,"m":m,"nnz":p.A.nzval.len(),"cone_count":p.cones.len(),"sampled":p.sampled.len(),
        "objective_offset":offset,"precision":T::precision_bits(),"load_s":now.elapsed().as_secs_f64()-pmp_s,"pmp_s":pmp_s,
        "tol_feas":p.settings.tol_feas,"tol_gap_abs":p.settings.tol_gap_abs,"tol_gap_rel":p.settings.tol_gap_rel,
        "threads":o.threads,"status":"Generated","accepted":null,"iterations":null,"solve_s":null,
        "prep_s":null,"audit_s":null,"residuals":null});
    let now = Instant::now();
    for path in &o.export {
        let mut meta = o.metadata.clone();
        meta["objective_offset"] = json!(offset);
        audit::export(&p, path, meta).map_err(|err| err.to_string())?;
    }
    out["export_s"] = json!(now.elapsed().as_secs_f64());
    if !o.solve {
        out["peak_rss_bytes"] = json!(peak_rss_bytes());
        return Ok(out);
    }
    let now = Instant::now();
    // The independent check also bounds s'z, not just the objective gap.
    // A central iterate can have s'z of order nu times its gap. Use a
    // stricter internal stopping floor and report both sets of thresholds.
    let nu: usize = p
        .cones
        .iter()
        .map(|c| match c {
            ZeroConeT(_) => 0,
            NonnegativeConeT(n) | PSDTriangleConeT(n) => *n,
            OpRelEntropyConeT(n) | OpRelEntropyLimitConeT(n, _) => 3 * n,
            _ => 1,
        })
        .sum();
    let mut inner = p.settings.clone();
    let guard = T::from_usize(4 * (nu + 1)).unwrap();
    inner.tol_gap_abs /= guard;
    inner.tol_gap_rel /= guard;
    out["internal_tolerances"] =
        json!({"gap_abs":inner.tol_gap_abs,"gap_rel":inner.tol_gap_rel,"feas":inner.tol_feas});
    let mut solver = if p.sampled.is_empty() {
        T::precompiled_new(&p.P, &p.q, &p.A, &p.b, &p.cones, inner)?
    } else {
        T::precompiled_new_sampled(&p.P, &p.q, &p.A, &p.b, &p.cones, p.sampled.clone(), inner)?
    };
    // Use the strict original-data scaling for every physical benchmark.
    // The external audit still reconstructs both residuals independently.
    solver.data.data_scaled_residuals = true;
    out["residual_scaling"] = json!("data");
    solver.print_to_sink();
    out["prep_s"] = json!(now.elapsed().as_secs_f64());
    let now = Instant::now();
    T::precompiled_solve(&mut solver);
    out["solve_s"] = json!(now.elapsed().as_secs_f64());
    out["solver_peak_rss_bytes"] = json!(peak_rss_bytes());
    out["linear_solver"] = json!(solver.info.linsolver.name);
    out["matrix_free_ore"] = json!(solver.cones.has_free_ore());
    out["cone_threads"] = json!(solver.cones.cone_threads());
    out["backend_threads"] = json!(solver.info.linsolver.threads);
    let s = solver.solution;
    out["iterations"] = json!(s.iterations);
    out["status"] = json!(format!("{:?}", s.status));
    out["accepted"] = json!(false);
    let now = Instant::now();
    if s.x.iter().chain(&s.z).chain(&s.s).all(|v| v.is_finite()) {
        let a = audit::audit(&p, &s, offset)?;
        out.as_object_mut()
            .unwrap()
            .extend(a.as_object().unwrap().clone());
        if o.return_x {
            out["x"] = json!(s.x);
        }
        if o.return_z {
            out["z"] = json!(s.z);
        }
        out["audit_s"] = json!(now.elapsed().as_secs_f64());
        if let Some(path) = o.point {
            audit::write_point(&path, &s)?;
        }
    }
    out["peak_rss_bytes"] = json!(peak_rss_bytes());
    Ok(out)
}
macro_rules! dispatch {
    ([] $(($bits:literal, $variant:ident, $ty:ty),)*) => {
        fn execute(o:Request)->Result<Value>{
            match o.precision {
                $($bits => run::<$ty>(o),)*
                _=>Err(format!("unsupported precision; use {FRONTEND_PRECISION_HELP}").into()),
            }
        }
    };
}
with_frontend_precisions!(dispatch);

fn main() -> Result<()> {
    let req: Request =
        serde_json::from_str(&std::env::args().nth(1).ok_or("use benchmarks/bench.py")?)?;
    if req.threads == 0 {
        return Err("threads must be positive".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(req.threads as usize)
        .build_global()?;
    println!("{}", execute(req)?);
    Ok(())
}
