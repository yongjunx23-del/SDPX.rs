use crate::jet::Field;
use crate::{
    audit, certificate, model::Model, options::Options, scalar, solve_new, verify_gradient, Number,
    Result,
};
use sdpx_solver::solver::{DefaultSolver, IPSolver, SolverStatus};
use serde_json::{json, Value};
use std::time::Instant;

#[derive(Clone, Copy)]
pub struct Evaluation {
    pub value: f64,
    pub grad: [f64; 2],
    pub accepted: bool,
}

pub struct Engine<S: Number> {
    model: Model<S>,
    solver: Option<DefaultSolver<S>>,
    anchor: Option<crate::model::Problem<S>>,
    pub setup: f64,
}
impl<S: Number> Engine<S> {
    pub fn new(opts: &Options, use_cache: bool) -> Result<Self> {
        let start = Instant::now();
        let mut model = Model::new(opts.cfg, if use_cache { opts.nodes } else { 0 });
        let p = opts.cfg.probes().0.map(S::f);
        // Anchor defines the fixed Σ weights, independently of scan order.
        let anchor = model.build(p, false)?;
        let setup = start.elapsed().as_secs_f64();
        Ok(Self {
            model,
            solver: None,
            anchor: Some(anchor),
            setup,
        })
    }

    pub fn reset_scaling(&mut self) {
        self.solver = None;
    }

    pub fn evaluate(
        &mut self,
        opts: &Options,
        history: &mut Vec<Value>,
        point: [f64; 2],
        phase: &str,
        tag: &str,
        fast: bool,
        interpolate: bool,
        proof: bool,
    ) -> Result<Evaluation> {
        if !point.iter().all(|x| x.is_finite()) || point[0] <= 0.5 || point[1] <= point[0] {
            return Err(format!("invalid scan point {point:?}").into());
        }
        let pt = if matches!(phase, "POINT" | "CHECK" | "OPTIMUM") {
            [scalar(&opts.start[0])?, scalar(&opts.start[1])?]
        } else {
            point.map(S::f)
        };
        let anchor = self.anchor.take();
        let from_anchor = anchor.is_some() && pt == opts.cfg.probes().0.map(S::f);
        let mut build = if from_anchor {
            anchor.unwrap()
        } else {
            drop(anchor);
            self.model.build(pt, interpolate)?
        };
        let build_s = if from_anchor { 0. } else { build.build_s };
        let p = &mut build.sdp.problem;
        p.settings = opts.settings(fast)?;
        let mut row = json!({"phase":phase,"tag":tag,"ds":point[0],"de":point[1],
            "point":pt,"piv":self.model.pivot,"precision":S::precision_bits(),
            "tol_feas":p.settings.tol_feas,"tol_gap":p.settings.tol_gap_abs,"cached":build.cached,
            "cruise":fast,"build_s":build_s,"n":p.q.len(),"m":p.b.len(),"nnz":p.A.nnz(),
            "objective_offset":build.sdp.objective_constant,"sampled":p.sampled.len()});
        if phase == "POINT" {
            let t = Instant::now();
            for path in &opts.export {
                audit::export(
                    p,
                    path,
                    json!({
                        "benchmark":"pmp_ising3d", "variant":"navigator","lambda":opts.cfg.lambda,
                        "bound":"navigator", "point":pt, "objective_offset":build.sdp.objective_constant,
                        "value_factor":1, "value_offset":0
                    }),
                )?;
            }
            row["export_s"] = json!(t.elapsed().as_secs_f64());
            if !opts.solve {
                row["status"] = json!("Generated");
                history.push(row);
                return Ok(Evaluation {
                    value: 0.,
                    grad: [0.; 2],
                    accepted: true,
                });
            }
        }
        let t = Instant::now();
        let mut reused = false;
        let mut warm = false;
        if let Some(previous) = self.solver.as_mut() {
            if previous.solution.status == SolverStatus::Solved && previous.try_update_sampled(p)? {
                previous.update_settings(p.settings.clone())?;
                reused = true;
                warm = previous.warm_start_from_self().is_ok();
                if !warm {
                    previous.clear_restart();
                }
            }
        }
        if !reused {
            let mut current = solve_new(p)?;
            if let Some(previous) = &self.solver {
                if previous.solution.status == SolverStatus::Solved {
                    warm = current.warm_start_from(previous).is_ok();
                }
            }
            self.solver = Some(current);
        }
        let mut prep_s = t.elapsed().as_secs_f64();
        let mut attempts = vec![];
        let (mut solve_s, mut audit_s, mut iters) = (0., 0., 0_u64);
        let solver = self.solver.as_mut().unwrap();
        let mut checked = Value::Null;
        // Never advance on a failed warm start. An otherwise solved point
        // can need a smaller gap to pass the independent s'z test. In that
        // case continue at tighter internal tolerances, keeping the gate.
        for attempt in 0..3 {
            let mut inner = p.settings.clone();
            if attempt > 0 || !warm {
                let guard = S::i(if attempt < 2 { 1024 } else { 1048576 });
                inner.tol_gap_abs /= guard;
                inner.tol_gap_rel /= guard;
            }
            if attempt > 0 {
                let reset = Instant::now();
                if solver.solution.status == SolverStatus::Solved && attempt == 1 {
                    inner.tol_feas /= S::i(16);
                    if solver.warm_start_from_self().is_err() {
                        solver.clear_restart();
                    }
                } else if attempt == 1 && warm {
                    solver.clear_restart();
                } else {
                    // Recompute Ruiz scales if the frozen scaling is no
                    // longer appropriate, e.g. after a long scan segment.
                    *solver = solve_new(p)?;
                }
                prep_s += reset.elapsed().as_secs_f64();
            }
            solver.update_settings(inner)?;
            let now = Instant::now();
            solver.solve();
            let elapsed = now.elapsed().as_secs_f64();
            solve_s += elapsed;
            let solution = &solver.solution;
            iters += u64::from(solution.iterations);
            let now = Instant::now();
            checked = audit::audit(p, solution, build.sdp.objective_constant)?;
            audit_s += now.elapsed().as_secs_f64();
            attempts.push(json!({"status":format!("{:?}",solution.status),"iterations":solution.iterations,
                "accepted":checked["accepted"],"solve_s":elapsed,"inner_gap":solver.settings().tol_gap_abs,
                "inner_feas":solver.settings().tol_feas,"residuals":checked["residuals"]}));
            if checked["accepted"] == true || (fast && opts.cruise != opts.bits) {
                break;
            }
            if solution.status != SolverStatus::Solved && !warm && !reused {
                break;
            }
        }
        let solution = &solver.solution;
        row.as_object_mut()
            .unwrap()
            .extend(checked.as_object().unwrap().clone());
        let mut accepted = checked["accepted"] == true;
        let mut nav = f64::NAN;
        let mut grad = [f64::NAN; 2];
        let mut grad_s = 0.;
        if accepted {
            nav = (build.sdp.objective_constant + solution.obj_val_dual)
                .to_f64()
                .unwrap();
            let start = Instant::now();
            let g = build.gradient(&solution.x, &solution.z)?;
            grad_s = start.elapsed().as_secs_f64();
            grad = g.map(|x| x.to_f64().unwrap());
            accepted = nav.is_finite() && grad.iter().all(|x| x.is_finite());
            row["gradient"] = json!(g);
            row["nav"] = json!(nav);
            row["grad"] = json!(grad);
            if phase == "CHECK" {
                let step = scalar(if S::precision_bits() >= 512 {
                    "1e-35"
                } else {
                    "1e-18"
                })?;
                row["gradient_check"] = verify_gradient(&mut self.model, pt, solver, g, step)?;
            }
            if proof {
                if fast || build.cached || S::precision_bits() != opts.bits {
                    return Err("certificate requires direct target-precision input".into());
                }
                let t = Instant::now();
                row["proof"] = certificate::sign(&build, solver);
                row["cert_s"] = json!(t.elapsed().as_secs_f64());
            }
        }
        let solution = &solver.solution;
        if phase == "POINT" {
            if let Some(path) = &opts.point {
                audit::write_point(path, solution).map_err(|err| err.to_string())?;
            }
        }
        if opts.compare && warm {
            let mut cold = solve_new(&build.sdp.problem)?;
            let t = Instant::now();
            cold.solve();
            row["cold_s"] = json!(t.elapsed().as_secs_f64());
            row["cold_iters"] = json!(cold.solution.iterations);
            row["cold_status"] = json!(format!("{:?}", cold.solution.status));
            row["cold_audit"] = audit::audit(
                &build.sdp.problem,
                &cold.solution,
                build.sdp.objective_constant,
            )?;
        }
        let status = format!("{:?}", solution.status);
        row.as_object_mut().unwrap().extend(
            json!({"accepted":accepted,"status":status,"warm_status":status,
            "prep_s":prep_s,"warm_s":solve_s,"solve_s":solve_s,"audit_s":audit_s,"grad_s":grad_s,
            "iterations":iters,"warm_iters":iters,"reused":reused,"warm_start":warm,
            "attempts":attempts,"backend":solver.info.linsolver.name})
            .as_object()
            .unwrap()
            .clone(),
        );
        if opts.verbose || opts.out.is_some() {
            eprintln!("{phase} {tag} ({:.11},{:.11}) {}b {status} accepted={accepted} N={nav:+.7e} build={build_s:.4} grad={grad_s:.4} solve={solve_s:.3} it={iters} reuse={reused} warm={warm}",point[0],point[1],S::precision_bits());
        }
        history.push(row);
        Ok(Evaluation {
            value: nav,
            grad,
            accepted,
        })
    }
}
