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
            start = seed
                .checkpoint
                .and_then(|ck| ck.extend_columns(cols.len(), &plan.columns).ok());
        }
    }
    let mut log = Vec::new();
    let mut step;
    let base_gap = T::max(p.settings.tol_gap_abs, p.settings.tol_gap_rel);
    let tol_1e6 = T::from_f64(1e-6).unwrap();
    let tol_1e7 = T::from_f64(1e-7).unwrap();
    let tol_1e8 = T::from_f64(1e-8).unwrap();
    let scale_05 = T::from_f64(0.05).unwrap();
    let scale_01 = T::from_f64(1e-2).unwrap();
    let can_relax = T::IS_MPFR && base_gap < tol_1e8;
    let mut prev_outside = T::one();
    let mut round = 0usize;
    let mut force_exact = false;
    loop {
        let now = Instant::now();
        let full = active.len() == nd && active.iter().copied().eq(0..nd);
        let is_final_round = full || round >= plan.rounds;
        let use_relaxed = can_relax && !is_final_round && !force_exact;
        let mut sub = (!full).then(|| restrict(p, head, &active, &cols));
        if use_relaxed {
            let tol_gap = if round == 0 {
                T::max(base_gap, tol_1e7)
            } else {
                T::max(base_gap, T::min(tol_1e6, prev_outside * scale_05))
            };
            let tol_feas = T::max(p.settings.tol_feas, tol_gap * scale_01);
            if let Some(ref mut s) = sub {
                s.settings.tol_gap_abs = tol_gap;
                s.settings.tol_gap_rel = tol_gap;
                s.settings.tol_feas = tol_feas;
            }
        }
        stats.prep += now.elapsed().as_secs_f64();
        let phase_tag = if force_exact {
            "polish"
        } else if round > 0 {
            "rows"
        } else if plan.columns.is_empty() {
            "seed"
        } else {
            "columns"
        };
        let mut solved_relaxed = use_relaxed;
        step = stats.next(
            sub.as_ref().unwrap_or(p),
            offset,
            start.take().map(Start::Snapshot),
            plan,
            phase_tag,
        )?;
        drop(sub);
        if step.info["accepted"] != true {
            // A restricted relaxation can be unbounded. It says nothing
            // about the complete grid. Solve that problem in its own order.
            if !full {
                step = stats.next(p, offset, None, plan, "full")?;
                solved_relaxed = false;
                active = (0..nd).collect();
                taken.fill(true);
            }
            if step.info["accepted"] != true {
                return Ok(stats.finish(step, p));
            }
        }
        let now = Instant::now();
        // Use Ax directly together with row-wise absolute accumulation
        // `abs_ax[i] = Σ_j |A_{ij}| |x_j|` to form a rigorous Higham rounding
        // error bound `err_i = 2 (n + 1) ε · abs_ax[i]`. Any withheld disc
        // whose rigorous interval upper bound on `u² + v² - 2v` is positive is
        // conservatively treated as violated (catches both catastrophic
        // cancellation and 1-ULP boundary rounding at every precision).
        let mut ax = vec![T::zero(); p.b.len()];
        p.A.gemv(&mut ax, &step.solution.x, T::one(), T::zero());
        let mut abs_ax = vec![T::zero(); p.b.len()];
        let two = T::one() + T::one();
        let mut underflow_err = vec![T::zero(); p.b.len()];
        let two_min_pos = two * T::min_positive_value();
        for (j, &xj) in step.solution.x.iter().enumerate() {
            let axj = xj.abs();
            if axj == T::zero() {
                continue;
            }
            for k in p.A.colptr[j]..p.A.colptr[j + 1] {
                let aij = p.A.nzval[k].abs();
                if aij == T::zero() {
                    continue;
                }
                let row = p.A.rowval[k];
                let prod = aij * axj;
                // Account for both product underflow (zero/subnormal) and
                // sequential-addition flush-to-zero underflow in MPFR: each
                // nonzero term contributes at most `min_positive_value()` from
                // product underflow plus `min_positive_value()` from partial-sum
                // underflow.
                underflow_err[row] += two_min_pos;
                if prod >= T::min_positive_value() {
                    abs_ax[row] += prod;
                }
            }
        }
        let row_err_factor = T::epsilon() * T::from_usize(2 * (p.q.len() + 1)).unwrap();
        let mut linear = T::zero();
        for (&a, &b) in ax[..head].iter().zip(&p.b) {
            if !a.is_finite() {
                return Err("nonfinite subtracted positivity row".into());
            }
            linear = T::max(linear, a - b);
        }
        let neg_two = -two;
        let mut missing: Vec<(usize, T)> = Vec::new();
        let mut worst = T::zero();
        let mut largest_outside = T::zero();
        let mut worst_disc = 0;
        let eval_leak = |v: T, u: T, err_v: T, err_u: T| -> (T, T, bool) {
            let (leak_nom, pos_nom) = if T::IS_MPFR {
                let d_val = T::dot_slices(&[u, v, v], &[u, v, neg_two]);
                (d_val, d_val > T::zero())
            } else {
                use num_traits::{FromPrimitive, ToPrimitive, Zero};
                use sdpx_arithmetic::{Bits256, Scalar};
                let ub = Bits256::from_f64(u.to_f64().unwrap_or(f64::NAN))
                    .unwrap_or_else(Bits256::nan);
                let vb = Bits256::from_f64(v.to_f64().unwrap_or(f64::NAN))
                    .unwrap_or_else(Bits256::nan);
                let m2 = Bits256::from_f64(-2.0).unwrap();
                let d_exact = Bits256::dot_slices(&[ub, vb, vb], &[ub, vb, m2]);
                let pos = d_exact.is_finite() && d_exact > Bits256::zero();
                let mut d_t =
                    T::from_f64(d_exact.to_f64().unwrap_or(f64::NAN)).unwrap_or_else(T::nan);
                if pos && d_t <= T::zero() {
                    d_t = T::min_positive_value();
                }
                (d_t, pos)
            };
            // Rigorous interval upper bound on `(u ± err_u)^2 + (v ± err_v - 1)^2 - 1`:
            // = (u^2 + v^2 - 2v) + 2|u|err_u + err_u^2 + 2|v-1|err_v + err_v^2.
            // Any nonfinite error intermediate (e.g. `abs_ax == inf` under huge
            // cancellation) is conservatively treated as uncertifiable (`+inf`),
            // never silently masked as negative by `NaN > 0 == false`.
            if !(err_u.is_finite() && err_v.is_finite()) {
                return (leak_nom, T::infinity(), true);
            }
            // Guard linear and squared error terms against underflow to zero
            // when their operands are strictly positive.
            let au = u.abs();
            let lin_u = if au > T::zero() && err_u > T::zero() {
                T::max(two * au * err_u, T::min_positive_value())
            } else {
                T::zero()
            };
            let err_u_sq = if err_u > T::zero() {
                T::max(err_u * err_u, T::min_positive_value())
            } else {
                T::zero()
            };
            let dv = (v - T::one()).abs();
            let lin_v = if dv > T::zero() && err_v > T::zero() {
                T::max(two * dv * err_v, T::min_positive_value())
            } else {
                T::zero()
            };
            let err_v_sq = if err_v > T::zero() {
                T::max(err_v * err_v, T::min_positive_value())
            } else {
                T::zero()
            };
            let delta_u = lin_u + err_u_sq;
            let delta_v = lin_v + err_v_sq;
            let upper = leak_nom + delta_u + delta_v;
            if !(delta_u.is_finite() && delta_v.is_finite() && upper.is_finite()) {
                return (leak_nom, T::infinity(), true);
            }
            let pos_any = pos_nom || upper > T::zero();
            let cert_val = if pos_any {
                T::max(T::max(leak_nom, upper), T::min_positive_value())
            } else {
                leak_nom
            };
            (leak_nom, cert_val, pos_any)
        };
        let row_err = |row: usize| -> T {
            let abs_sum = abs_ax[row];
            let rel = if abs_sum > T::zero() {
                T::max(row_err_factor * abs_sum, T::min_positive_value())
            } else {
                T::zero()
            };
            rel + underflow_err[row]
        };
        for (d, &in_set) in taken.iter().enumerate() {
            let r = head + 3 * d;
            let (v, u) = (ax[r + 1], ax[r + 2]);
            let err_v = row_err(r + 1);
            let err_u = row_err(r + 2);
            let (leak, cert_val, pos) = eval_leak(v, u, err_v, err_u);
            if !leak.is_finite() {
                return Err("nonfinite disc oracle".into());
            }
            if !cert_val.is_finite() {
                if !in_set {
                    largest_outside = T::max(largest_outside, T::one());
                    missing.push((d, T::max_value()));
                    worst = T::max(worst, T::max_value());
                    worst_disc = d;
                    continue;
                }
                return Err("nonfinite disc certification error bound".into());
            }
            if cert_val > worst {
                worst = cert_val;
                worst_disc = d;
            }
            if !in_set && pos {
                largest_outside = T::max(largest_outside, cert_val);
                missing.push((d, cert_val));
            }
        }
        let last = round >= plan.rounds;
        // If we solved with relaxed intermediate tolerances and found no
        // violated discs, perform a warm-started full-tolerance polish before
        // certifying the finite-grid solution.
        if solved_relaxed && missing.is_empty() {
            let endpoint = threshold == 1 && worst_disc + 1 == nd;
            log.push(json!({"active_discs":active.len(),"max_disc_violation":worst,
                "threshold":endpoint,"max_linear_violation":linear,
                "energy_index":(!endpoint).then_some(worst_disc/g.spins),"spin":if endpoint{0}else{g.spin(worst_disc)},
                "withheld_violation":largest_outside,"added_discs":0,"relaxed":true}));
            stats.audit += now.elapsed().as_secs_f64();
            start = step.checkpoint.take();
            force_exact = true;
            continue;
        }
        let finish = missing.is_empty() || last;
        let added_ids: Vec<usize> = if finish {
            Vec::new()
        } else if round + 1 >= plan.rounds {
            (0..nd).filter(|&d| !taken[d]).collect()
        } else if force_exact {
            missing.into_iter().map(|(d, _)| d).collect()
        } else {
            // Prioritize the largest disc violations when many discs leak on
            // early rounds so the active set stays compact until the final round.
            const BATCH_CAP: usize = 256;
            if missing.len() > BATCH_CAP {
                missing.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let keep = BATCH_CAP.max(missing.len() / 2);
                missing.truncate(keep);
            }
            missing.into_iter().map(|(d, _)| d).collect()
        };
        let endpoint = threshold == 1 && worst_disc + 1 == nd;
        log.push(json!({"active_discs":active.len(),"max_disc_violation":worst,
            "threshold":endpoint,"max_linear_violation":linear,
            "energy_index":(!endpoint).then_some(worst_disc/g.spins),"spin":if endpoint{0}else{g.spin(worst_disc)},
            "withheld_violation":largest_outside,"added_discs":added_ids.len(),"relaxed":solved_relaxed}));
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
                worst <= p.settings.tol_feas && linear <= p.settings.tol_feas && added_ids.is_empty() && largest_outside <= T::zero();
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
        prev_outside = largest_outside;
        for d in added_ids {
            taken[d] = true;
            active.push(d);
        }
        start = step.checkpoint.take();
        force_exact = false;
        round += 1;
    }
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
