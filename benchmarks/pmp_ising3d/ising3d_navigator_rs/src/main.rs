//! 3D Ising mixed-correlator Σ navigator (free OPE ratio).
mod blocks;
mod jet;
#[derive(Clone, Copy)]
struct NavConfig {
    lambda: usize,
    k_max: usize,
    l_max: usize,
    m_max: usize,
    n_max: usize,
    n_odd: usize,
    n_even: usize,
    n_comp: usize,
}

impl NavConfig {
    fn from_lambda(lambda: usize) -> Self {
        let (k_max, l_max) = match lambda {
            11 => (14, 12),
            19 => (20, 24),
            27 => (26, 30),
            _ => panic!("Unsupported --lambda {lambda}; supported: 11, 19, 27"),
        };
        Self::with_cutoffs(lambda, k_max, l_max)
    }

    fn with_cutoffs(lambda: usize, k_max: usize, l_max: usize) -> Self {
        // A derivative (m,n) has total order m+2n. Include all of
        // Lambda, with the same spin and radial cutoffs at each point.
        let (m_max, n_max) = (lambda % 2, lambda / 2);
        let mut n_odd = 0usize;
        let mut n_even = 0usize;
        for n in 0..=n_max {
            for m in 0..=(2 * (n_max - n) + m_max) {
                if m % 2 == 1 {
                    n_odd += 1;
                } else {
                    n_even += 1;
                }
            }
        }
        let n_comp = 4 * n_odd + n_even;
        Self {
            lambda,
            k_max,
            l_max,
            m_max,
            n_max,
            n_odd,
            n_even,
            n_comp,
        }
    }
}

mod cache;
mod model;

#[path = "../../../audit.rs"]
mod audit;
use model::Model;
use sdpx_arithmetic::{Bits256, Bits512, Scalar};
use sdpx_pmp::Result;
use sdpx_solver::{
    algebra::FloatT, io::ConfigurablePrintTarget, receipt::peak_rss_bytes, solver::*,
};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use std::{str::FromStr, time::Instant};
mod certificate;
mod engine;
mod options;
use engine::{Engine, Evaluation};
use options::Options;

trait Number: FloatT + Serialize + DeserializeOwned + FromStr {}
impl<T: FloatT + Serialize + DeserializeOwned + FromStr> Number for T {}
fn scalar<S: Number>(text: &str) -> Result<S> {
    let v = S::from_str(text).map_err(|_| format!("invalid number {text}"))?;
    if !v.is_finite() {
        return Err("nonfinite number".into());
    }
    Ok(v)
}

fn solve_new<S: Number + PrecompiledSolver>(p: &JsonProblem<S>) -> Result<DefaultSolver<S>> {
    let mut s = S::precompiled_new_sampled(
        &p.P,
        &p.q,
        &p.A,
        &p.b,
        &p.cones,
        p.sampled.clone(),
        p.settings.clone(),
    )?;
    if !p.settings.verbose {
        s.print_to_sink();
    }
    Ok(s)
}

fn norm2<S: Scalar>(v: [S; 2]) -> S {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}
fn relative<S: Scalar>(a: [S; 2], b: [S; 2]) -> S {
    norm2([a[0] - b[0], a[1] - b[1]]) / norm2(b).max(S::epsilon())
}

fn verify_gradient<S: Number>(
    model: &mut Model<S>,
    pt: [S; 2],
    solver: &DefaultSolver<S>,
    gradient: [S; 2],
    step: S,
) -> Result<Value> {
    let start = Instant::now();
    let x = &solver.solution.x;
    let z = &solver.solution.z;
    let mut center = [S::zero(); 2];
    for i in 0..2 {
        let mut a = pt;
        let mut b = pt;
        a[i] += step;
        b[i] -= step;
        if a[i] == pt[i] || b[i] == pt[i] {
            return Err("finite difference is below working precision".into());
        }
        // Rebuild the two independent, directly recursed, normalized SDPs.
        let plus = model.build(a, false)?.lagrangian(x, z);
        let minus = model.build(b, false)?.lagrangian(x, z);
        center[i] = (plus - minus) / (a[i] - b[i]);
    }
    let cache = model.build(pt, true)?;
    let interp = cache.gradient(x, z)?;
    Ok(
        json!({"step":step,"analytic":gradient,"centered":center,"relative_error":relative(gradient,center),
        "cached":cache.cached,"cached_gradient":interp,"cached_relative_error":relative(interp,gradient),
        "finite_difference_s":start.elapsed().as_secs_f64()}),
    )
}
mod trace;
type Point = [f64; 2];

struct Scan<S: Number> {
    opts: Options,
    target: Engine<S>,
    cruise: Option<Engine<Bits256>>,
    history: Vec<Value>,
    boundary: Vec<[f64; 3]>,
    proofs: Vec<Value>,
    bfgs: Vec<[f64; 3]>,
    start: Instant,
}

impl<S: Number + PrecompiledSolver> Scan<S> {
    fn new(opts: Options) -> Result<Self> {
        let start = Instant::now();
        let cruise = if opts.cruise != opts.bits && opts.mode == "trace" {
            Some(Engine::new(&opts, true)?)
        } else {
            None
        };
        let target = Engine::new(&opts, cruise.is_none())?;
        Ok(Self {
            opts,
            target,
            cruise,
            history: vec![],
            boundary: vec![],
            proofs: vec![],
            bfgs: vec![],
            start,
        })
    }

    fn evaluate(
        &mut self,
        pt: Point,
        phase: &str,
        tag: &str,
        predict: bool,
        proof: bool,
    ) -> Result<Evaluation> {
        let fast = predict && self.opts.cascade;
        let cached = predict && self.opts.nodes > 0;
        let e = if let Some(engine) = self.cruise.as_mut().filter(|_| fast) {
            engine.evaluate(
                &self.opts,
                &mut self.history,
                pt,
                phase,
                tag,
                true,
                cached,
                false,
            )?
        } else {
            self.target.evaluate(
                &self.opts,
                &mut self.history,
                pt,
                phase,
                tag,
                fast,
                cached,
                proof,
            )?
        };
        if !e.accepted && (fast || cached) {
            return self.target.evaluate(
                &self.opts,
                &mut self.history,
                pt,
                phase,
                tag,
                false,
                false,
                proof,
            );
        }
        Ok(e)
    }
    fn report(&self, status: &str, accepted: bool) -> Value {
        let sum = |k: &str| {
            self.history
                .iter()
                .filter_map(|v| v[k].as_f64())
                .sum::<f64>()
        };
        let iters = self
            .history
            .iter()
            .filter_map(|v| v["iterations"].as_u64())
            .sum::<u64>();
        let count = |k: &str| self.history.iter().filter(|v| v[k] == true).count();
        let setup = self.target.setup + self.cruise.as_ref().map_or(0., |c| c.setup);
        let last = if self.opts.mode == "check" {
            self.history.first()
        } else {
            self.history.last()
        }
        .unwrap_or(&Value::Null);
        let mut out = json!({
            "schema":"sdpx.benchmark.v1","benchmark":"pmp_ising3d","variant":"navigator",
            "lambda":self.opts.cfg.lambda,"mode":self.opts.mode,"precision":self.opts.bits,
            "threads":self.opts.threads,"cruise_precision":self.opts.cruise,"status":status,
            "tol_gap":self.opts.gap,"tol_gap_abs":self.opts.gap,"tol_gap_rel":self.opts.gap_rel,
            "tol_feas":self.opts.feas,"nav_tol":self.opts.nav_tol,
            "accepted":accepted,"closed":status=="Closed",
            "gen_s":setup+sum("build_s"),"setup_s":setup,"build_s":sum("build_s"),
            "grad_s":sum("grad_s"),"prep_s":sum("prep_s"),"solve_s":sum("solve_s"),
            "warm_s":sum("warm_s"),"cold_s":sum("cold_s"),"audit_s":sum("audit_s"),
            "cert_s":sum("cert_s"),"export_s":sum("export_s"),"total_s":self.start.elapsed().as_secs_f64(),
            "iterations":iters,"evaluations":self.history.len(),"reused":count("reused"),
            "cached":count("cached"),"peak_rss_bytes":peak_rss_bytes(),
            "residuals":last["residuals"],"bfgs_path":self.bfgs,"boundary_pts":self.boundary,
            "certificates":self.proofs,"history":self.history
        });
        if matches!(self.opts.mode.as_str(), "point" | "check") {
            out["bound"] = json!("navigator");
            out["value"] = last["objective"].clone();
            out["dual_value"] = last["dual_objective"].clone();
            for key in [
                "n",
                "m",
                "nnz",
                "objective",
                "dual_objective",
                "objective_offset",
                "gradient",
                "proof",
                "gradient_check",
                "sampled",
            ] {
                out[key] = last[key].clone();
            }
        }
        if !self.opts.solve {
            for key in ["accepted", "solve_s", "warm_s", "iterations", "residuals"] {
                out[key] = Value::Null;
            }
        }
        out
    }
    fn write(&self, data: &Value) -> Result<()> {
        if let Some(ref path) = self.opts.out {
            let mut tmp = path.as_os_str().to_owned();
            tmp.push(format!(".{}.tmp", std::process::id()));
            let file = std::fs::File::create(&tmp)?;
            let mut writer = std::io::BufWriter::new(file);
            serde_json::to_writer(&mut writer, data)?;
            std::io::Write::flush(&mut writer)?;
            std::fs::rename(tmp, path)?;
        }
        Ok(())
    }
    fn run(&mut self) -> Result<Value> {
        let mut accepted = true;
        let mut status = if self.opts.solve {
            "Solved"
        } else {
            "Generated"
        };
        let (out, inside, ne) = self.opts.cfg.probes();
        match self.opts.mode.as_str() {
            "point" | "check" => {
                let check = self.opts.mode == "check";
                let pt = [self.opts.start[0].parse()?, self.opts.start[1].parse()?];
                let e = self.evaluate(
                    pt,
                    if check { "CHECK" } else { "POINT" },
                    "base",
                    false,
                    self.opts.certify,
                )?;
                accepted = e.accepted;
                if self.opts.certify {
                    accepted &= self.history.last().unwrap()["proof"]["certified"] == true;
                }
                if check && e.accepted {
                    let row = self.history.last().unwrap();
                    let error = |key: &str| {
                        row["gradient_check"][key]
                            .as_str()
                            .and_then(|s| s.parse::<f64>().ok())
                            .unwrap_or(f64::INFINITY)
                    };
                    accepted &=
                        error("relative_error") < if self.opts.bits == 512 { 1e-38 } else { 1e-20 };
                    if self.opts.nodes > 0 && row["gradient_check"]["cached"] == true {
                        accepted &=
                            error("cached_relative_error") < self.opts.feas.parse::<f64>()?;
                    }
                    if self.opts.check_optimum {
                        let (test, ok) = self.optimum_check(pt, e.grad)?;
                        self.history[0]["gradient_check"]["optimized"] = test;
                        accepted &= ok;
                    }
                }
            }
            "sanity" => {
                for (p, tag, sign) in [
                    (out, "outside", 1.),
                    (inside, "inside", -1.),
                    (ne, "northeast", 1.),
                ] {
                    let e = self.evaluate(p, "SANITY", tag, false, self.opts.certify)?;
                    accepted &= e.accepted && e.value * sign > 0.;
                    if self.opts.certify {
                        accepted &= self.history.last().unwrap()["proof"]["certified"] == true;
                    }
                }
            }
            "replay" => {
                let file = std::fs::File::open(self.opts.replay.as_ref().unwrap())?;
                let source: Value = serde_json::from_reader(file)?;
                if source
                    .get("lambda")
                    .and_then(Value::as_u64)
                    .is_some_and(|n| n as usize != self.opts.cfg.lambda)
                {
                    return Err("replay lambda mismatch".into());
                }
                let points = source["history"]
                    .as_array()
                    .ok_or("expected a navigator history")?;
                if points.is_empty() {
                    return Err("empty replay".into());
                }
                for (i, v) in points.iter().take(self.opts.max_steps).enumerate() {
                    let p = [
                        v["ds"].as_f64().ok_or("missing ds")?,
                        v["de"].as_f64().ok_or("missing de")?,
                    ];
                    let e = self.evaluate(
                        p,
                        "REPLAY",
                        &i.to_string(),
                        !self.opts.certify,
                        self.opts.certify,
                    )?;
                    accepted &= e.accepted;
                    if self.opts.certify {
                        accepted &= self.history.last().unwrap()["proof"]["certified"] == true;
                    }
                }
            }
            "trace" => {
                status = self.trace()?;
                if status == "Closed" && self.opts.certify {
                    self.recheck_pairs()?;
                }
                accepted = status == "Closed"
                    && (!self.opts.certify || self.proofs.iter().all(|v| v["certified"] == true));
            }
            _ => unreachable!(),
        }
        if !accepted && status == "Solved" {
            status = "Rejected";
        }
        Ok(self.report(status, accepted))
    }
    fn optimum_check(&mut self, pt: Point, _g: [f64; 2]) -> Result<(Value, bool)> {
        // A separate validation mode. Unlike the envelope check, this
        // reoptimizes four independently perturbed SDPs in working precision.
        let mut config = self.opts.clone();
        let base: [S; 2] = [scalar(&config.start[0])?, scalar(&config.start[1])?];
        let h: S = scalar(if self.opts.cfg.lambda == 11 {
            "1e-8"
        } else {
            "1e-9"
        })?;
        let mut central = [S::zero(); 2];
        let mut ok = true;
        let g: [S; 2] = serde_json::from_value(self.history[0]["gradient"].clone())?;
        if scalar::<S>(&config.gap)? > scalar("1e-24")? {
            config.gap = "1e-24".into();
        }
        if scalar::<S>(&config.feas)? > scalar("1e-31")? {
            config.feas = "1e-31".into();
        }
        for k in 0..2 {
            let mut pair = [S::zero(); 2];
            for (i, sign) in [S::one(), -S::one()].into_iter().enumerate() {
                let mut p = base;
                p[k] += sign * h;
                config.start = p.map(|s| s.decimal_string());
                let v = self.target.evaluate(
                    &config,
                    &mut self.history,
                    p.map(|x| x.to_f64().unwrap_or(pt[k])),
                    "OPTIMUM",
                    &format!("{k}_{i}"),
                    false,
                    false,
                    false,
                )?;
                if !v.accepted {
                    ok = false;
                    continue;
                }
                pair[i] =
                    serde_json::from_value(self.history.last().unwrap()["dual_objective"].clone())?;
            }
            central[k] = (pair[0] - pair[1]) / (h + h);
        }
        let err = relative(g, central);
        ok &= err.is_finite() && err < scalar("1e-4")?;
        Ok((
            json!({"step":h,"centered":central,"relative_error":err,"accepted":ok}),
            ok,
        ))
    }
}

fn execute<S: Number + PrecompiledSolver>(opts: Options) -> Result<bool> {
    let mut scan = Scan::<S>::new(opts)?;
    let report = match scan.run() {
        Ok(v) => v,
        Err(err) => {
            let mut v = scan.report("Error", false);
            v["error"] = json!(err.to_string());
            v
        }
    };
    scan.write(&report)?;
    serde_json::to_writer(std::io::stdout().lock(), &report)?;
    println!();
    if scan.opts.out.is_some() {
        eprintln!(
            "{} evaluations={} iterations={} total_s={:.3}",
            report["status"],
            report["evaluations"],
            report["iterations"],
            scan.start.elapsed().as_secs_f64()
        );
    }
    Ok(report["accepted"] != false && report["status"] != "Error")
}

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("--generate-single") => return blocks::single::run(std::env::args().skip(2)),
        Some("--generate-mixed") => return blocks::mixed::run(std::env::args().skip(2)),
        Some("--generate-stress-bench") => return blocks::stress::run(std::env::args().skip(2)),
        _ => (),
    }
    let opts = Options::parse()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(opts.threads)
        .build_global()?;
    let accepted = match opts.bits {
        256 => execute::<Bits256>(opts)?,
        512 => execute::<Bits512>(opts)?,
        _ => unreachable!(),
    };
    if !accepted {
        std::process::exit(2);
    }
    Ok(())
}
