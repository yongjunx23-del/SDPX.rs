//! Sign certificates for the finite, directly sampled navigator.
//!
//! An inside point needs a feasible primal upper bound < 0. Correct its
//! equalities, then bound the remaining right-inverse correction by Weyl's
//! inequality on each Gram block. For the opposite sign the solver's
//! SDPB-style corrected dual Gram certificate gives a positive lower bound.
use crate::{jet::Field, Number};
use rayon::prelude::*;
use sdpx_arithmetic::{
    sampled_cert::{cholesky_spectral_lb, solve_gram_with_bound},
    Scalar,
};
use sdpx_solver::solver::{
    sampled::SampledJsonProblem, SampledBlock, SampledOperator, SolverStatus,
};
use serde_json::{json, Value};

// An optimum sits near a singular face. Use a correction in the local
// barrier metric when an unweighted Gram correction loses definiteness.
pub fn sign<S: Number>(
    problem: &crate::model::Problem<S>,
    solved: &mut sdpx_solver::solver::DefaultSolver<S>,
) -> Value {
    let sdp = &problem.sdp;
    let s = &solved.solution;
    if s.status != SolverStatus::Solved {
        return json!({"side":"unknown","certified":false,"reason":"termination"});
    }
    let positive = sdp.objective_constant + s.obj_val_dual > S::zero();
    let first = if positive {
        problem.polynomial_proof(&s.z)
    } else {
        certify(sdp, &s.x, &s.z, false)
    };
    if first["certified"] == true {
        return first;
    }
    let Some((x, z)) = solved.project_sampled_witness() else {
        return first;
    };
    let mut r = certify(sdp, &x, &z, positive);
    if positive && r["certified"] != true {
        let poly = problem.polynomial_proof(&z);
        if poly["certified"] == true {
            r = poly;
        } else {
            r["polynomial"] = poly;
        }
    }
    r["projected"] = json!(true);
    r["initial"] = first;
    r
}

fn objective<S: Scalar>(offset: S, coeff: &[S], u: &[S], sign: S) -> (S, S) {
    let mut v = offset;
    let mut mag = v.abs();
    for (&a, &x) in coeff.iter().zip(u) {
        v += sign * a * x;
        mag += (a * x).abs();
    }
    let error = S::u(8 * (coeff.len() + 1)) * S::epsilon() * mag;
    (v, error)
}

fn certify<S: Number>(sdp: &SampledJsonProblem<S>, xs: &[S], zs: &[S], positive: bool) -> Value {
    let unknown = |why: &str| json!({"side":"unknown","certified":false,"reason":why});
    let p = &sdp.problem;
    if positive {
        let Ok(op) = SampledOperator::new(p.A.clone(), p.sampled.clone()) else {
            return unknown("layout");
        };
        let Some(z) = op.dual_jump(&p.q, zs, &p.cones, p.settings.tol_feas) else {
            return unknown("dual Gram correction");
        };
        let (v, err) = objective(
            sdp.objective_constant,
            &p.b[..sdp.num_equalities],
            &z,
            -S::one(),
        );
        let lb = v - err;
        if !lb.is_finite() || lb <= S::zero() {
            return unknown("dual sign");
        }
        return json!({"side":"outside","certified":true,"lower":lb,"test":"dual_gram"});
    }
    let Some((x, d, radius)) = project(sdp, xs) else {
        return unknown("equality rank or projection");
    };
    let (v, err) = objective(sdp.objective_constant, &p.q, &x, S::one());
    let max_change =
        p.q.iter()
            .zip(&d)
            .fold(S::zero(), |z, (&q, &w)| z + q.abs() * w);
    let ub = v + err + S::i(2) * max_change * radius;
    if !ub.is_finite() || ub >= S::zero() {
        return unknown("primal sign");
    }
    let margins: Option<Vec<S>> = p
        .sampled
        .par_iter()
        .map(|b| spectral_margin(b, &x, &d, radius))
        .collect();
    let Some(margins) = margins else {
        return unknown("primal spectral margin");
    };
    let min = margins.into_iter().fold(S::infinity(), |u, v| u.min(v));
    if !min.is_finite() || min <= S::zero() {
        return unknown("primal margin lost");
    }
    json!({"side":"inside","certified":true,"upper":ub,"test":"primal_gram","scaled_min_margin":min,"correction_radius":radius})
}

// For W=R*Aeq*D, min ||du||₂ ≤ ||R*(b-Aeq*x)||₂ / σ_min(W).
// D weights the projection toward coordinates carrying actual spectral
// mass. R normalizes rows for the Gram test. Neither changes the input.
fn project<S: Number>(sdp: &SampledJsonProblem<S>, x: &[S]) -> Option<(Vec<S>, Vec<S>, S)> {
    let p = &sdp.problem;
    let m = sdp.num_equalities;
    let n = x.len();
    if m == 0 || m > n {
        return None;
    }
    let d: Vec<S> = x.iter().map(|a| a.abs()).collect();
    let mut w = vec![S::zero(); m * n];
    let mut r = vec![S::zero(); m];
    let mut residual = p.b[..m].to_vec();
    for (j, &v) in x.iter().enumerate() {
        for k in p.A.colptr[j]..p.A.colptr[j + 1] {
            let i = p.A.rowval[k];
            if i >= m {
                return None;
            }
            let a = p.A.nzval[k];
            w[i * n + j] = a * d[j];
            r[i] += w[i * n + j] * w[i * n + j];
            residual[i] -= a * v;
        }
    }
    for i in 0..m {
        if r[i] <= S::zero() {
            return None;
        }
        r[i] = r[i].sqrt().recip();
        residual[i] *= r[i];
        for v in &mut w[i * n..(i + 1) * n] {
            *v *= r[i];
        }
    }
    let mut gram = vec![S::zero(); m * m];
    gram.par_chunks_mut(m).enumerate().for_each(|(i, g)| {
        let row = &w[i * n..(i + 1) * n];
        for j in 0..=i {
            g[j] = S::dot_fma(row.iter().zip(&w[j * n..(j + 1) * n]));
        }
    });
    let (mult, lambda) = solve_gram_with_bound(&gram, m, &residual)?;
    // Unit row norms make each exact Gram entry ≤1. Account for forming
    // the scaled rows and their dot products, in addition to the factor test.
    let lambda = lambda - S::u(32 * m * (n + 1)) * S::epsilon();
    if !lambda.is_finite() || lambda <= S::zero() {
        return None;
    }
    let mut corrected = x.to_vec();
    corrected.par_iter_mut().enumerate().for_each(|(j, v)| {
        let t = S::dot_fma(mult.iter().enumerate().map(|(i, t)| (t, &w[i * n + j])));
        *v += t * d[j];
    });
    residual.copy_from_slice(&p.b[..m]);
    let mut magnitude: Vec<_> = residual.iter().map(|v| v.abs()).collect();
    for (j, &v) in corrected.iter().enumerate() {
        for k in p.A.colptr[j]..p.A.colptr[j + 1] {
            let i = p.A.rowval[k];
            let av = p.A.nzval[k] * v;
            residual[i] -= av;
            magnitude[i] += av.abs();
        }
    }
    let round = S::u(8 * (n + 1)) * S::epsilon();
    let mut norm = S::zero();
    for i in 0..m {
        let v = r[i] * (residual[i].abs() + round * magnitude[i]);
        norm += v * v;
    }
    let radius = S::i(2) * (norm / lambda).sqrt();
    if !radius.is_finite() {
        return None;
    }
    Some((corrected, d, radius))
}

// Build X directly from the unscaled factors (svec off-diagonal entries
// give a factor 1/2 on cross-channel blocks). After diagonal congruence,
// the maximum absolute row sum bounds the spectral norm of any remaining
// perturbation, including forming X at the working precision.
fn spectral_margin<S: Number>(b: &SampledBlock<S>, x: &[S], d: &[S], radius: S) -> Option<S> {
    let h = b.basis_rows;
    let n = h * b.dim;
    let mut a = vec![S::zero(); n * n];
    let mut error = vec![S::zero(); n * n];
    let gamma = S::u(16 * (b.basis_cols + 1)) * S::epsilon();
    let mut k = 0;
    for col in 0..b.dim {
        for row in 0..=col {
            let mult = if row == col {
                -S::one()
            } else {
                -S::one() / S::i(2)
            };
            for q in b.basis.chunks(h) {
                let u = b.column_start + k;
                let scale = mult * b.weights[k];
                let coeff = scale * x[u];
                let eps = scale.abs() * (radius * d[u] + gamma * x[u].abs());
                for j in 0..h {
                    let p = (col * h + j) * n + row * h;
                    for i in 0..if col == row { j + 1 } else { h } {
                        let value = q[i] * q[j];
                        a[p + i] += coeff * value;
                        error[p + i] += eps * value.abs();
                    }
                }
                k += 1;
            }
        }
    }
    let mut scales = Vec::with_capacity(n);
    for i in 0..n {
        let diag = a[i * n + i];
        if diag <= S::zero() || !diag.is_finite() {
            return None;
        }
        scales.push(diag.sqrt().recip());
    }
    let mut rows = vec![S::zero(); n];
    for i in 0..n {
        for j in 0..=i {
            let factor = scales[i] * scales[j];
            let index = i * n + j;
            let v = factor * a[index];
            a[index] = v;
            a[j * n + i] = v;
            let allowance = factor * error[index] + gamma * v.abs();
            rows[i] += allowance;
            if i != j {
                rows[j] += allowance;
            }
        }
    }
    let (_, lb) = cholesky_spectral_lb(&a, n)?;
    let loss = rows.into_iter().fold(S::zero(), |s, x| s.max(x));
    let bound = lb - S::i(4) * loss;
    (bound.is_finite() && bound > S::zero()).then_some(bound)
}

// The declared PMP lives on a half-line. A direct polynomial witness can
// succeed even when a nearly singular Gram representation cannot be repaired.
// Enclose each power coefficient by its absolute-product sum times gamma.
// The shift, binomial conversion and de Casteljau steps use nonnegative
// weights, so the same majorant propagates the error through cancellation.
#[derive(Clone, Copy)]
struct Control<S> {
    value: [S; 3],
    mag: [S; 3],
}
impl<S: Number> Control<S> {
    fn positive(&self, two: bool, gamma: S) -> bool {
        let a = self.value[0] - gamma * self.mag[0];
        if !(a.is_finite() && a > S::zero()) {
            return false;
        }
        if !two {
            return true;
        }
        let b = self.value[2] - gamma * self.mag[2];
        let c = self.value[1].abs() + gamma * self.mag[1];
        b.is_finite() && c.is_finite() && b > S::zero() && (S::one() - gamma) * a * b > c * c
    }
    fn midpoint(self, b: Self) -> Self {
        let half = |x: S, y: S| (x + y).scale_pow2(-1);
        Self {
            value: std::array::from_fn(|k| half(self.value[k], b.value[k])),
            mag: std::array::from_fn(|k| half(self.mag[k], b.mag[k])),
        }
    }
}

fn subdivision<S: Number>(
    mut a: Vec<Control<S>>,
    two: bool,
    gamma: S,
    depth: usize,
    count: &mut usize,
) -> bool {
    *count += 1;
    let n = a.len() - 1;
    if !a[0].positive(two, gamma) || !a[n].positive(two, gamma) {
        return false;
    }
    if a.iter().all(|v| v.positive(two, gamma)) {
        return true;
    }
    if depth == 0 || *count > 16384 {
        return false;
    }
    let mut left = Vec::with_capacity(n + 1);
    for h in (1..=n).rev() {
        left.push(a[0]);
        for j in 0..h {
            a[j] = a[j].midpoint(a[j + 1]);
        }
    }
    left.push(a[0]);
    subdivision(left, two, gamma, depth - 1, count) && subdivision(a, two, gamma, depth - 1, count)
}

impl<S: Number> crate::model::Problem<S> {
    // Check a in the physical functional coordinates, independently of
    // the SOS basis and the normalization pivot. Divide by a·Σ > 0 only
    // after all signs have been proved on the stored p-bit PMP.
    pub fn polynomial_proof(&self, z: &[S]) -> Value {
        let Ok(a) = self.objective.functional(z) else {
            return Value::Null;
        };
        let dot = |v: &[crate::jet::Jet<S>]| {
            let mut sum = S::zero();
            let mut mag = sum;
            for (&alpha, jet) in a.iter().zip(v) {
                let t = alpha * jet.v;
                sum += t;
                mag += t.abs();
            }
            (sum, mag * S::u(8 * (a.len() + 1)) * S::epsilon())
        };
        let (num, nerr) = dot(&self.unit);
        let (den, derr) = dot(&self.sigma);
        let lower = (num - nerr) / (den + derr) * (S::one() - S::i(8) * S::epsilon());
        if !(den > derr && lower.is_finite() && lower > S::zero()) {
            return Value::Null;
        }
        let depth = S::precision_bits() / 4;
        let results: Vec<_> = self
            .blocks
            .par_iter()
            .map(|b| {
                let n = b
                    .mat
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|p| p.0.len())
                    .max()
                    .unwrap_or(0);
                if n == 0 || b.delta_min.v < S::zero() {
                    return (false, 0);
                }
                let mut v = vec![
                    Control {
                        value: [S::zero(); 3],
                        mag: [S::zero(); 3]
                    };
                    n
                ];
                let gamma = S::u(32 * (a.len() + n * (depth + 4) + 1)) * S::epsilon();
                for (k, (i, j)) in [(0usize, 0usize), (0, 1), (1, 1)]
                    .into_iter()
                    .enumerate()
                    .take(if b.size == 2 { 3 } else { 1 })
                {
                    for (&alpha, p) in a.iter().zip(&b.mat[i][j]) {
                        for (t, coef) in v.iter_mut().zip(&p.0) {
                            let term = alpha * coef.v;
                            t.value[k] += term;
                            t.mag[k] += term.abs();
                        }
                    }
                }
                // For x >= 0, t=x/(1+x), evaluate (1-t)^(n-1) P(delta_min+x).
                for j in 0..n {
                    for i in (j..n - 1).rev() {
                        let rhs = v[i + 1];
                        for k in 0..3 {
                            v[i].value[k] += b.delta_min.v * rhs.value[k];
                            v[i].mag[k] += b.delta_min.v * rhs.mag[k];
                        }
                    }
                }
                let mut bin = S::one();
                for (i, c) in v.iter_mut().enumerate() {
                    if i > 0 {
                        bin = bin * S::u(n - i) / S::u(i);
                    }
                    for k in 0..3 {
                        c.value[k] /= bin;
                        c.mag[k] /= bin;
                    }
                }
                let mut count = 0;
                (subdivision(v, b.size == 2, gamma, depth, &mut count), count)
            })
            .collect();
        let failed: Vec<_> = results
            .iter()
            .enumerate()
            .filter_map(|(i, (ok, _))| (!ok).then_some(i))
            .collect();
        if !failed.is_empty() {
            return json!({"side":"unknown","certified":false,"reason":"polynomial margin","failed_blocks":failed});
        }
        json!({"side":"outside","certified":true,"test":"bernstein_pmp","lower":lower,
            "subintervals":results.iter().map(|r|r.1).sum::<usize>()})
    }
}
