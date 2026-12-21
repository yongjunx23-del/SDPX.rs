//! Tangential prediction uses a scaled two-dimensional chart. A failed
//! solve never supplies a tangent or a point on the accepted boundary.
use crate::{json, Evaluation, Number, Point, Result, Scan};
fn vadd(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}
fn vsub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn vscale(s: f64, a: [f64; 2]) -> [f64; 2] {
    [s * a[0], s * a[1]]
}
fn vdot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn vnorm(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}
fn mv2(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [
        m[0][0] * v[0] + m[0][1] * v[1],
        m[1][0] * v[0] + m[1][1] * v[1],
    ]
}
fn mtv2(m: [[f64; 2]; 2], v: [f64; 2]) -> [f64; 2] {
    [
        m[0][0] * v[0] + m[1][0] * v[1],
        m[0][1] * v[0] + m[1][1] * v[1],
    ]
}
fn mm2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}
fn inv2(m: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [m[1][1] / det, -m[0][1] / det],
        [-m[1][0] / det, m[0][0] / det],
    ]
}

type Chart = [[f64; 2]; 2];
fn chart(lambda: usize) -> Chart {
    let (major, minor) = match lambda {
        11 => (0.018, 0.0006),
        19 => (0.0014, 0.000045),
        _ => (0.0042, 0.00014),
    };
    let axis = [0.001, 0.0082];
    let (a, b) = (major / vnorm(axis), minor / vnorm(axis));
    [[a * axis[0], -b * axis[1]], [a * axis[1], b * axis[0]]]
}
fn unit(x: Point) -> Option<Point> {
    let n = vnorm(x);
    (n > 0. && n.is_finite()).then(|| vscale(1. / n, x))
}

impl<S: Number + sdpx_solver::solver::PrecompiledSolver> Scan<S> {
    fn center(&mut self, m: Chart) -> Result<Option<(Point, Evaluation)>> {
        let (mut p, reference, _) = self.opts.cfg.probes();
        let mut val = self.evaluate(p, "BFGS", "0", true, false)?;
        if !val.accepted {
            return Ok(None);
        }
        self.bfgs.push([p[0], p[1], val.value]);
        let mut g = mtv2(m, val.grad);
        let mut inverse = None;
        for k in 1..=14 {
            if vnorm(g) < 1e-11 && val.value < 0. {
                break;
            }
            let Some(normal) = unit(g) else {
                break;
            };
            let mut d = inverse.map_or(vscale(-0.6, normal), |h| vscale(-1., mv2(h, g)));
            if vdot(d, g) >= 0. {
                d = vscale(-0.6, normal);
                inverse = None;
            }
            if vnorm(d) > 0.9 {
                d = vscale(0.9 / vnorm(d), d);
            }
            let mut accepted = None;
            let mut fraction = 1.;
            for j in 0..5 {
                let s = vscale(fraction, d);
                let q = vadd(p, mv2(m, s));
                fraction *= 0.45;
                if !(0.505..=0.535).contains(&q[0]) || !(1.33..=1.52).contains(&q[1]) {
                    continue;
                }
                let candidate = self.evaluate(q, "BFGS", &format!("{k}_{j}"), true, false)?;
                if candidate.accepted && candidate.value < val.value {
                    accepted = Some((q, s, candidate));
                    break;
                }
            }
            let Some((next, s, candidate)) = accepted else {
                break;
            };
            let gn = mtv2(m, candidate.grad);
            let y = vsub(gn, g);
            let sy = vdot(s, y);
            if sy > 1e-18 {
                let scale = (sy / vdot(y, y)).clamp(1e-4, 1e6);
                let h = inverse.unwrap_or([[scale, 0.], [0., scale]]);
                let a = [
                    [1. - s[0] * y[0] / sy, -s[0] * y[1] / sy],
                    [-s[1] * y[0] / sy, 1. - s[1] * y[1] / sy],
                ];
                let at = [[a[0][0], a[1][0]], [a[0][1], a[1][1]]];
                let mut next_h = mm2(mm2(a, h), at);
                for i in 0..2 {
                    for j in 0..2 {
                        next_h[i][j] += s[i] * s[j] / sy;
                    }
                }
                inverse = Some(next_h);
            }
            (p, g, val) = (next, gn, candidate);
            self.bfgs.push([p[0], p[1], val.value]);
            if vnorm(s) < 0.08 && val.value < 0. {
                break;
            }
        }
        if val.value >= 0. {
            val = self.evaluate(reference, "BFGS", "reference", false, false)?;
            p = reference;
        }
        Ok((val.accepted && val.value < 0.).then_some((p, val)))
    }

    // Only the first tangent prediction may use cruise tolerances. A point
    // must be re-evaluated by direct recursion at the requested precision
    // before recording it, even if the prediction looks numerically exact.
    fn correct(
        &mut self,
        m: Chart,
        mut p: Point,
        step: usize,
        ray: bool,
    ) -> Result<Option<(Point, Evaluation)>> {
        let phase = if ray { "RAY" } else { "TRACE" };
        let cap = match self.opts.cfg.lambda {
            11 => 0.002,
            19 => 0.00006,
            _ => 0.0006,
        };
        for j in 0..10 {
            let predict = !ray && j == 0;
            let eval = self.evaluate(p, phase, &format!("{step}_{j}"), predict, false)?;
            if !eval.accepted {
                return Ok(None);
            }
            let grad = mtv2(m, eval.grad);
            let Some(normal) = unit(grad) else {
                return Ok(None);
            };
            let err = eval.value / vnorm(grad);
            if eval.value.abs() <= self.opts.nav_tol && err.abs() <= 0.005 {
                if !predict || (!self.opts.cascade && self.opts.nodes == 0) {
                    return Ok(Some((p, eval)));
                }
                continue;
            }
            if ray && eval.grad[0] != 0. {
                p[0] += (-eval.value / eval.grad[0]).clamp(-cap, cap);
            } else {
                p = vadd(p, mv2(m, vscale(-err.clamp(-0.45, 0.45), normal)));
            }
            if p[0] <= 0.5 || !p.iter().all(|x| x.is_finite()) {
                return Ok(None);
            }
        }
        Ok(None)
    }

    fn probe_pair(&mut self, step: usize, pair: [Point; 2], replay: bool) -> Result<()> {
        let mut proof = if replay {
            self.proofs[step].clone()
        } else {
            json!({"index":step})
        };
        let phase = if replay { "CERT_REPLAY" } else { "CERT" };
        for (side, q) in ["inside", "outside"].into_iter().zip(pair) {
            let v = self.evaluate(q, phase, &format!("{step}_{side}"), false, true)?;
            let cert = &self.history.last().unwrap()["proof"];
            let good = v.accepted && cert["certified"] == true && cert["side"] == side;
            if good || proof[side]["accepted"] != true {
                proof[side] =
                    json!({"point":q,"nav":v.value,"proof":cert,"accepted":good,"replayed":replay});
            }
        }
        proof["certified"] =
            json!(proof["inside"]["accepted"] == true && proof["outside"]["accepted"] == true);
        if replay {
            self.proofs[step] = proof;
        } else {
            self.proofs.push(proof);
        }
        Ok(())
    }

    /// A long scan can leave the frozen Ruiz scaling poorly conditioned
    /// for an interior witness. Replay only unresolved pairs in a fresh
    /// scaling, after closure, at precisely the two recorded coordinates.
    pub(super) fn recheck_pairs(&mut self) -> Result<()> {
        if self.proofs.iter().all(|v| v["certified"] == true) {
            return Ok(());
        }
        self.target.reset_scaling();
        for step in 0..self.proofs.len() {
            let proof = &self.proofs[step];
            if proof["certified"] == true {
                continue;
            }
            let pair = ["inside", "outside"]
                .map(|side| serde_json::from_value(proof[side]["point"].clone()));
            let [a, b] = pair;
            self.probe_pair(step, [a?, b?], true)?;
        }
        Ok(())
    }

    fn record(&mut self, m: Chart, p: Point, e: Evaluation) -> Result<()> {
        let step = self.boundary.len();
        self.boundary.push([p[0], p[1], e.value]);
        if self.opts.certify {
            let g = mtv2(m, e.grad);
            let normal = unit(g).ok_or("degenerate normal")?;
            let span = (4. * e.value.abs() / vnorm(g)).max(0.0001);
            let shift = mv2(m, vscale(span, normal));
            self.probe_pair(step, [vsub(p, shift), vadd(p, shift)], false)?;
        }
        if self.opts.out.is_some() {
            self.write(&self.report("Tracing", false))?;
        }
        Ok(())
    }
    pub fn trace(&mut self) -> Result<&'static str> {
        let m = chart(self.opts.cfg.lambda);
        let inverse = inv2(m);
        let (center, seed) = if self.opts.trace_only {
            (
                self.opts.cfg.probes().1,
                [self.opts.start[0].parse()?, self.opts.start[1].parse()?],
            )
        } else {
            let Some((c, _)) = self.center(m)? else {
                return Ok("CenterFailed");
            };
            let offset = match self.opts.cfg.lambda {
                11 => 0.0008,
                19 => 0.00005,
                _ => 0.00025,
            };
            (c, [c[0] + offset, c[1]])
        };
        let Some((first, initial)) = self.correct(m, seed, 0, !self.opts.trace_only)? else {
            return Ok("InitialRootFailed");
        };
        self.record(m, first, initial)?;
        let z = |p| mv2(inverse, vsub(p, center));
        let (mut p, mut e) = (first, initial);
        let max_arc = 0.36;
        let mut arc = max_arc;
        let mut angle = 0.;
        let dir = self.opts.dir;
        for step in 1..=self.opts.max_steps {
            let normal = unit(mtv2(m, e.grad)).ok_or("degenerate tangent")?;
            let tangent = [-dir * normal[1], dir * normal[0]];
            let mut next = None;
            for _ in 0..6 {
                let predict = vadd(p, mv2(m, vscale(arc, tangent)));
                if predict[0] > 0.5 {
                    if let Some((q, v)) = self.correct(m, predict, step, false)? {
                        let moved = vsub(z(q), z(p));
                        if vdot(moved, tangent) > 0.25 * arc && vnorm(moved) < 2. * arc {
                            next = Some((q, v));
                            break;
                        }
                    }
                }
                arc *= 0.5;
            }
            let Some((q, v)) = next else {
                return Ok("CorrectionFailed");
            };
            let (u, w) = (z(p), z(q));
            angle += (u[0] * w[1] - u[1] * w[0]).atan2(vdot(u, w));
            p = q;
            e = v;
            self.record(m, p, e)?;
            let dist = vnorm(vsub(z(p), z(first)));
            if step >= 5 && dir * angle > 1.75 * std::f64::consts::PI && dist <= 1.15 * max_arc {
                let start = unit(mtv2(m, initial.grad)).unwrap();
                let last = unit(mtv2(m, e.grad)).unwrap();
                if vdot(start, last) > 0.65 {
                    return Ok("Closed");
                }
            }
            if p[0] > self.opts.max_ds {
                return Ok("WindowExit");
            }
            let turn = vdot(normal, unit(mtv2(m, e.grad)).unwrap());
            arc = if turn < 0.75 {
                (arc * 0.7).max(0.01)
            } else {
                (arc * 1.35).min(max_arc)
            };
        }
        Ok("StepLimit")
    }
}
