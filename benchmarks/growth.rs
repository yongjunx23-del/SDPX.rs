//! Continue a sequence of nested conic problems in memory. Keep a checkpoint,
//! not the old KKT factors. Every expanded problem is audited independently.
use super::*;
use sdpx_solver::algebra::{CscMatrix, FloatT, MatrixVectorMultiply};
use std::io::Write;

#[derive(Deserialize)]
pub(super) struct Plan {
    rounds: usize,
    #[serde(default)]
    compare: bool,
    #[serde(default)]
    columns: Vec<usize>,
    pub discs: Option<Grid>,
}

#[derive(Deserialize)]
pub(super) struct Grid {
    // Stride one denotes the original sparse spin schedule. A refined
    // grid contains every even spin and a separate threshold disc.
    pub spins: usize,
    pub stride: usize,
    pub cut: usize,
}

#[derive(Default)]
struct Stats {
    history: Vec<Value>,
    prep: f64,
    solve: f64,
    audit: f64,
    compare: f64,
    iterations: u64,
}

impl Stats {
    fn record<T: FloatT>(&mut self, step: &Step<T>, compare: bool) {
        let s = &step.info;
        if compare {
            self.compare += s["prep_s"].as_f64().unwrap()
                + s["solve_s"].as_f64().unwrap()
                + s["audit_s"].as_f64().unwrap();
        } else {
            self.prep += s["prep_s"].as_f64().unwrap();
            self.solve += s["solve_s"].as_f64().unwrap();
            self.audit += s["audit_s"].as_f64().unwrap();
            self.iterations += step.solution.iterations as u64;
        }
    }

    fn next<T: PrecompiledSolver + Serialize + DeserializeOwned>(
        &mut self,
        p: &JsonProblem<T>,
        offset: T,
        start: Option<Start<T>>,
        plan: &Plan,
        kind: &str,
    ) -> Result<Step<T>> {
        let warm = start.is_some();
        let mut s = optimize(p, offset, start, true)?;
        self.record(&s, false);
        let mut entry = s.info.clone();
        entry["phase"] = json!(kind);
        if warm && (plan.compare || s.info["accepted"] != true) {
            let cold = optimize(p, offset, None, s.info["accepted"] != true)?;
            let retry = s.info["accepted"] != true;
            self.record(&cold, !retry);
            entry["cold"] = cold.info.clone();
            entry["retry"] = json!(retry);
            if !retry && cold.info["accepted"] == true {
                entry["objective_delta"] =
                    json!((s.solution.obj_val - cold.solution.obj_val).abs());
            }
            if retry {
                s = cold;
            }
        }
        self.history.push(entry);
        Ok(s)
    }

    fn finish<T: FloatT>(self, mut step: Step<T>, p: &JsonProblem<T>) -> Step<T> {
        let o = &mut step.info;
        o["n"] = json!(p.q.len());
        o["m"] = json!(p.b.len());
        o["final_iterations"] = o["iterations"].clone();
        o["iterations"] = json!(self.iterations);
        o["solve_s"] = json!(self.solve);
        o["prep_s"] = json!(self.prep);
        o["audit_s"] = json!(self.audit);
        o["comparison_s"] = json!(self.compare);
        o["stages"] = Value::Array(self.history);
        step
    }
}

/// Each new homogeneous inequality is rᵀx >= rhs, transmitted as [rhs,r...].
/// The previous data and all Jacobi coefficients stay in this process.
fn append<T: FloatT>(p: &mut JsonProblem<T>, rows: Vec<Vec<T>>) -> Result<()> {
    let (n, m) = (p.q.len(), p.b.len());
    if rows
        .iter()
        .any(|r| r.len() != n + 1 || r.iter().any(|v| !v.is_finite()))
    {
        return Err("invalid linear cuts".into());
    }
    let Some(NonnegativeConeT(k)) = p.cones.last_mut() else {
        return Err("expected a final nonnegative block".into());
    };
    let mut a = CscMatrix::<T>::zeros((m + rows.len(), n));
    let reserve = p.A.nzval.len() + n * rows.len();
    a.rowval.reserve(reserve);
    a.nzval.reserve(reserve);
    for j in 0..n {
        let col = p.A.colptr[j]..p.A.colptr[j + 1];
        a.rowval.extend_from_slice(&p.A.rowval[col.clone()]);
        a.nzval.extend_from_slice(&p.A.nzval[col]);
        for (i, r) in rows.iter().enumerate() {
            if r[j + 1] != T::zero() {
                a.rowval.push(m + i);
                a.nzval.push(-r[j + 1]);
            }
        }
        a.colptr[j + 1] = a.rowval.len();
    }
    *k += rows.len();
    p.b.extend(rows.iter().map(|r| -r[0]));
    p.A = a;
    Ok(())
}

#[derive(Deserialize)]
struct Additions<T> {
    rows: Vec<Vec<T>>,
    guess: Option<Prediction<T>>,
}

fn linear<T: PrecompiledSolver + Serialize + DeserializeOwned>(
    p: &mut JsonProblem<T>,
    offset: T,
    plan: &Plan,
) -> Result<Step<T>> {
    let mut stats = Stats::default();
    let mut step = stats.next(p, offset, None, plan, "seed")?;
    for _ in 0..plan.rounds {
        if step.info["accepted"] != true {
            break;
        }
        println!("{}", json!({"separate":step.solution.x}));
        io::stdout().flush()?;
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        let Additions { rows, guess } = serde_json::from_str(&line)?;
        if rows.is_empty() {
            break;
        }
        let now = Instant::now();
        append(p, rows)?;
        stats.prep += now.elapsed().as_secs_f64();
        let start = guess
            .map(Start::Prediction)
            .or_else(|| step.checkpoint.take().map(Start::Snapshot));
        step = stats.next(p, offset, start, plan, "rows")?;
    }
    Ok(stats.finish(step, p))
}

// Build the subproblem in insertion order. Keeping each new cone at the end
// is what makes its predecessor a valid checkpoint prefix. Sort indices, not
// MPFR values, within each CSC column.
fn restrict<T: FloatT>(
    p: &JsonProblem<T>,
    head: usize,
    discs: &[usize],
    cols: &[usize],
) -> JsonProblem<T> {
    let n = cols.len();
    let m = head + 3 * discs.len();
    let mut map = vec![usize::MAX; p.b.len()];
    let mut b = p.b[..head].to_vec();
    for (i, v) in map.iter_mut().take(head).enumerate() {
        *v = i;
    }
    for &d in discs {
        let r = head + 3 * d;
        for i in r..r + 3 {
            map[i] = b.len();
            b.push(p.b[i]);
        }
    }
    let mut cones = Vec::with_capacity(discs.len() + 1);
    if head > 0 {
        cones.push(NonnegativeConeT(head));
    }
    cones.resize(cones.len() + discs.len(), SecondOrderConeT(3));
    let mut a = CscMatrix::zeros((m, n));
    let mut order = Vec::with_capacity(m);
    let count = cols
        .iter()
        .map(|&j| p.A.colptr[j + 1] - p.A.colptr[j])
        .sum::<usize>();
    let nnz = count * m / p.b.len();
    a.rowval.reserve(nnz);
    a.nzval.reserve(nnz);
    for (k, &j) in cols.iter().enumerate() {
        order.clear();
        for i in p.A.colptr[j]..p.A.colptr[j + 1] {
            let r = map[p.A.rowval[i]];
            if r != usize::MAX {
                order.push((r, i));
            }
        }
        order.sort_unstable_by_key(|v| v.0);
        for &(r, i) in &order {
            a.rowval.push(r);
            a.nzval.push(p.A.nzval[i]);
        }
        a.colptr[k + 1] = a.rowval.len();
    }
    JsonProblem {
        q: cols.iter().map(|&j| p.q[j]).collect(),
        A: a,
        b,
        cones,
        P: CscMatrix::zeros((n, n)),
        sampled: vec![],
        settings: p.settings.clone(),
    }
}

impl Grid {
    fn spin(&self, d: usize) -> usize {
        let l = 2 * (d % self.spins);
        if self.stride == 1 && l > self.cut {
            2 * l - self.cut
        } else {
            l
        }
    }
    fn seed(&self, d: usize, nd: usize) -> bool {
        if self.stride == 1 || d + 1 == nd {
            return true;
        }
        let l = self.spin(d);
        let old = l <= self.cut || (l <= 3 * self.cut && (l - self.cut) % 4 == 0);
        old && (d / self.spins) % self.stride == self.stride / 2
    }
}

fn discs<T: PrecompiledSolver + Serialize + DeserializeOwned>(
    p: &JsonProblem<T>,
    offset: T,
    plan: &Plan,
    g: &Grid,
) -> Result<Step<T>> {
    let head = if let Some(NonnegativeConeT(k)) = p.cones.first() {
        *k
    } else {
        0
    };
    let nd = p.cones.len() - usize::from(head > 0);
    let threshold = usize::from(g.stride > 1);
    if g.spins == 0
        || g.stride % 2 == 0
        || nd <= threshold
        || (nd - threshold) % g.spins != 0
        || g.cut % 2 != 0
        || p.b.len() != head + 3 * nd
        || p.cones
            .iter()
            .skip(usize::from(head > 0))
            .any(|c| !matches!(c, SecondOrderConeT(3)))
        || plan.columns.iter().any(|&j| j >= p.q.len())
    {
        return Err("invalid disc refinement layout".into());
    }
    let mut active = Vec::new();
    let mut taken = vec![false; nd];
    for (d, on) in taken.iter_mut().enumerate() {
        if g.seed(d, nd) {
            *on = true;
            active.push(d);
        }
    }
    if active.is_empty() {
        return Err("empty initial disc grid".into());
    }
    let cols: Vec<_> = (0..p.q.len()).collect();
    let mut stats = Stats::default();
    let mut start = None;
    if !plan.columns.is_empty() {
        let now = Instant::now();
        let sub = restrict(p, head, &active, &plan.columns);
        stats.prep += now.elapsed().as_secs_f64();
        let seed = stats.next(&sub, offset, None, plan, "seed")?;
        if seed.info["accepted"] == true {
            start = Some(
                seed.checkpoint
                    .unwrap()
                    .extend_columns(cols.len(), &plan.columns)?,
            );
        }
    }
    let mut log = Vec::new();
    let mut step;
    for round in 0..=plan.rounds {
        let now = Instant::now();
        let full = active.len() == nd && active.iter().copied().eq(0..nd);
        let sub = (!full).then(|| restrict(p, head, &active, &cols));
        stats.prep += now.elapsed().as_secs_f64();
        step = stats.next(
            sub.as_ref().unwrap_or(p),
            offset,
            start.take().map(Start::Snapshot),
            plan,
            if round > 0 {
                "rows"
            } else if plan.columns.is_empty() {
                "seed"
            } else {
                "columns"
            },
        )?;
        drop(sub);
        if step.info["accepted"] != true {
            // A restricted relaxation can be unbounded. It says nothing
            // about the complete grid. Solve that problem in its own order.
            if !full {
                step = stats.next(p, offset, None, plan, "full")?;
                active = (0..nd).collect();
                taken.fill(true);
            }
            if step.info["accepted"] != true {
                return Ok(stats.finish(step, p));
            }
        }
        let now = Instant::now();
        // Use Ax directly. Subtracting a tiny Im(f_l) from one and then
        // squaring discards the sign of a high-spin violation.
        let mut ax = vec![T::zero(); p.b.len()];
        p.A.gemv(&mut ax, &step.solution.x, T::one(), T::zero());
        let mut linear = T::zero();
        for (&a, &b) in ax[..head].iter().zip(&p.b) {
            if !a.is_finite() {
                return Err("nonfinite subtracted positivity row".into());
            }
            linear = T::max(linear, a - b);
        }
        let mut missing = Vec::new();
        let mut worst = T::zero();
        let mut largest_outside = T::zero();
        let mut worst_disc = 0;
        for (d, &in_set) in taken.iter().enumerate() {
            let r = head + 3 * d;
            let (v, u) = (ax[r + 1], ax[r + 2]);
            let leak = u.mul_add(u, v * (v - (T::one() + T::one())));
            if !leak.is_finite() {
                return Err("nonfinite disc oracle".into());
            }
            if leak > worst {
                worst = leak;
                worst_disc = d;
            }
            if !in_set && leak > T::zero() {
                largest_outside = T::max(largest_outside, leak);
                missing.push(d);
            }
        }
        let last = round == plan.rounds;
        let finish = missing.is_empty() || last;
        if !finish && round + 1 == plan.rounds {
            missing = (0..nd).filter(|&d| !taken[d]).collect();
        }
        let endpoint = threshold == 1 && worst_disc + 1 == nd;
        log.push(json!({"active_discs":active.len(),"max_disc_violation":worst,
            "threshold":endpoint,"max_linear_violation":linear,
            "energy_index":(!endpoint).then_some(worst_disc/g.spins),"spin":if endpoint{0}else{g.spin(worst_disc)},
            "withheld_violation":largest_outside,"added_discs":if finish{0}else{missing.len()}}));
        if finish {
            let s = &mut step.solution;
            let mut slack: Vec<T> = p.b.iter().zip(ax).map(|(&b, a)| b - a).collect();
            let mut z = vec![T::zero(); p.b.len()];
            slack[..head].copy_from_slice(&s.s[..head]);
            z[..head].copy_from_slice(&s.z[..head]);
            for (i, &d) in active.iter().enumerate() {
                let (r, j) = (head + 3 * d, head + 3 * i);
                slack[r..r + 3].copy_from_slice(&s.s[j..j + 3]);
                z[r..r + 3].copy_from_slice(&s.z[j..j + 3]);
            }
            s.s = slack;
            s.z = z;
            let checked = audit::audit(p, s, offset)?;
            step.info
                .as_object_mut()
                .unwrap()
                .extend(checked.as_object().unwrap().clone());
            let good =
                worst <= p.settings.tol_feas && linear <= p.settings.tol_feas && missing.is_empty();
            if !good {
                step.info["accepted"] = json!(false);
            }
            step.info["checks"] = json!({"finite_grid":true,"all_discs_checked":nd,"disc_ok":good,
                    "max_disc_violation":worst,"max_linear_violation":linear,
                    "subtracted_rows":head,"threshold_checked":threshold==1,"refinements":log});
            stats.audit += now.elapsed().as_secs_f64();
            return Ok(stats.finish(step, p));
        }
        stats.audit += now.elapsed().as_secs_f64();
        for d in missing {
            taken[d] = true;
            active.push(d);
        }
        start = step.checkpoint.take();
    }
    unreachable!()
}

pub(super) fn solve<T: PrecompiledSolver + Serialize + DeserializeOwned>(
    p: &mut JsonProblem<T>,
    offset: T,
    plan: &Plan,
) -> Result<Step<T>> {
    if !p.sampled.is_empty() {
        return Err("growth expects ordinary linear rows".into());
    }
    if let Some(g) = &plan.discs {
        discs(p, offset, plan, g)
    } else {
        linear(p, offset, plan)
    }
}
