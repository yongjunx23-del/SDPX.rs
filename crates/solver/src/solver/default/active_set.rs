//! Solver-internal certified automatic active-set / constraint-generation driver.
//!
//! For large conic problems with many `NonnegativeConeT` / `SecondOrderConeT`
//! constraints where only a small subset is active at optimality (e.g. Primal
//! S-Matrix unitarity grids with 50k–200k SOC3 discs), solving over a growing
//! working set `W` and certifying omitted cones with `s_i = b_i - A_i x, z_i = 0`
//! guarantees the **exact same full-problem optimality certificate**
//! (`p_W* = p_full*`, identical primal/dual residuals and duality gap) whenever
//! every omitted cone is primal feasible to `tol_feas`.

use crate::algebra::*;
use crate::solver::*;

/// Configuration for [`solve_active_set`].
#[derive(Clone, Debug)]
pub struct ActiveSetConfig {
    /// Initial fraction of non-equality cones included in round 0 (e.g. `0.10`).
    pub init_fraction: f64,
    /// Minimum initial non-equality cones in round 0.
    pub min_init_cones: usize,
    /// Maximum newly violated cones added per pricing round.
    pub max_add_per_round: usize,
    /// Maximum pricing rounds before falling back to including all remaining cones.
    pub max_rounds: usize,
}

impl Default for ActiveSetConfig {
    fn default() -> Self {
        Self {
            init_fraction: 0.10,
            min_init_cones: 64,
            max_add_per_round: 2048,
            max_rounds: 24,
        }
    }
}

/// Summary returned by [`solve_active_set`].
#[derive(Debug)]
pub struct ActiveSetResult<T: FloatT> {
    /// Full-problem certified solution (with extended `s` and `z`).
    pub solution: DefaultSolution<T>,
    /// Number of active-set pricing rounds executed.
    pub rounds: usize,
    /// Number of cones included in the final active working set.
    pub active_cones: usize,
    /// Total number of cones in the full input problem.
    pub total_cones: usize,
    /// Maximum primal violation across all omitted cones at termination.
    pub max_omitted_violation: T,
}

/// Extract a restricted CSC matrix containing only rows belonging to `selected_rows`
/// (in ascending order of original row indices).
fn restrict_rows<T: FloatT>(
    a: &CscMatrix<T>,
    selected_rows: &[usize],
) -> CscMatrix<T> {
    let mut map = vec![usize::MAX; a.m];
    for (new_r, &old_r) in selected_rows.iter().enumerate() {
        map[old_r] = new_r;
    }
    let mut colptr = Vec::with_capacity(a.n + 1);
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    colptr.push(0);
    for c in 0..a.n {
        for p in a.colptr[c]..a.colptr[c + 1] {
            let nr = map[a.rowval[p]];
            if nr != usize::MAX {
                rowval.push(nr);
                nzval.push(a.nzval[p]);
            }
        }
        colptr.push(rowval.len());
    }
    CscMatrix::new(selected_rows.len(), a.n, colptr, rowval, nzval)
}

/// Compute primal cone violation `v > 0` for an omitted cone slack `s = b - A x`.
/// Returns `Ok(Some(v))` for priceable cones (`v == 0` when feasible), `Ok(None)` for
/// always-active cones, and `Err(())` if any slack entry or norm is non-finite.
fn cone_primal_violation<T: FloatT>(cone: &SupportedConeT, s: &[T]) -> Result<Option<T>, ()> {
    if s.iter().any(|v| !v.is_finite()) {
        return Err(());
    }
    match *cone {
        SupportedConeT::ZeroConeT(_) => Ok(None),
        SupportedConeT::NonnegativeConeT(_) => {
            let mut worst = T::zero();
            for &si in s {
                if si < T::zero() {
                    let v = -si;
                    if !v.is_finite() {
                        return Err(());
                    }
                    if v > worst {
                        worst = v;
                    }
                }
            }
            Ok(Some(worst))
        }
        SupportedConeT::SecondOrderConeT(d) => {
            if d == 0 {
                return Ok(Some(T::zero()));
            }
            debug_assert_eq!(s.len(), d);
            let tail_sq = T::dot_fma(s[1..].iter().map(|v| (v, v)));
            if !tail_sq.is_finite() {
                return Err(());
            }
            let viol = tail_sq.sqrt() - s[0];
            if !viol.is_finite() {
                return Err(());
            }
            Ok(Some(if viol > T::zero() { viol } else { T::zero() }))
        }
        _ => Ok(None),
    }
}

/// Exact row-wise computation of `s = b - A * x` using `T::dot_fma` (exact MPFR accumulator
/// for MPFR scalars; FMA for f64) so omitted-cone pricing cannot suffer catastrophic
/// cancellation and certify an infeasible problem as `Solved`.
fn exact_full_slacks<T: FloatT>(a: &CscMatrix<T>, x: &[T], b: &[T], out_s: &mut [T]) {
    let mut row_counts = vec![0usize; a.m];
    for &r in &a.rowval {
        row_counts[r] += 1;
    }
    let mut row_ptr = vec![0usize; a.m + 1];
    for r in 0..a.m {
        row_ptr[r + 1] = row_ptr[r] + row_counts[r];
    }
    let mut cursor = row_ptr[..a.m].to_vec();
    let mut row_entries: Vec<(usize, usize)> = vec![(0, 0); a.nzval.len()];
    for c in 0..a.n {
        for p in a.colptr[c]..a.colptr[c + 1] {
            let r = a.rowval[p];
            row_entries[cursor[r]] = (c, p);
            cursor[r] += 1;
        }
    }
    for r in 0..a.m {
        let span = &row_entries[row_ptr[r]..row_ptr[r + 1]];
        // Exact dot product `b[r] - sum_j A[r, j] * x[j]` via negating `x` or subtracting exact dot.
        let ax = T::dot_fma(span.iter().map(|&(c, p)| (&a.nzval[p], &x[c])));
        out_s[r] = b[r] - ax;
    }
}

/// Solve a conic problem using certified solver-internal active-set pricing.
///
/// Equality (`ZeroConeT`) and matrix cones (`PSD`, `ORE`) are always retained.
/// Only `NonnegativeConeT` and `SecondOrderConeT` blocks are priced lazily.
/// Guarantees that any returned `SolverStatus::Solved` solution satisfies the
/// full-problem primal, dual, and complementarity optimality conditions.
#[allow(non_snake_case)]
pub fn solve_active_set<T: FloatT>(
    P: &CscMatrix<T>,
    q: &[T],
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT],
    settings: DefaultSettings<T>,
    cfg: ActiveSetConfig,
) -> Result<ActiveSetResult<T>, SolverError> {
    // Validate full problem dimensions and sparse structure upfront before any row restriction.
    P.check_format()
        .map_err(|_| SolverError::BadInputData("invalid P matrix in solve_active_set"))?;
    A.check_format()
        .map_err(|_| SolverError::BadInputData("invalid A matrix in solve_active_set"))?;
    if P.m != P.n || q.len() != P.n || A.n != P.n || A.m != b.len() {
        return Err(SolverError::BadInputData(
            "inconsistent problem dimensions in solve_active_set",
        ));
    }
    if q.iter().any(|v| !v.is_finite())
        || b.iter().any(|v| !v.is_finite())
        || P.nzval.iter().any(|v| !v.is_finite())
        || A.nzval.iter().any(|v| !v.is_finite())
    {
        return Err(SolverError::BadInputData(
            "non-finite input data in solve_active_set",
        ));
    }

    // Compute row ranges for every input cone and verify total cone dimension matches `b.len()`.
    let mut ranges = Vec::with_capacity(cones.len());
    let mut off = 0usize;
    let mut priceable = Vec::new();
    let mut active = vec![false; cones.len()];
    for (ci, cone) in cones.iter().enumerate() {
        let len = cone.nvars();
        ranges.push(off..off + len);
        off += len;
        match cone {
            SupportedConeT::NonnegativeConeT(d) | SupportedConeT::SecondOrderConeT(d) if *d > 0 => {
                priceable.push(ci);
            }
            _ => active[ci] = true,
        }
    }
    if off != b.len() {
        return Err(SolverError::BadInputData(
            "cone dimensions do not match b.len() in solve_active_set",
        ));
    }

    // If too few priceable cones exist, solve the full problem directly.
    if priceable.len() <= cfg.min_init_cones {
        let mut solver = DefaultSolver::new(P, q, A, b, cones, settings)?;
        solver.solve();
        return Ok(ActiveSetResult {
            solution: solver.solution,
            rounds: 1,
            active_cones: cones.len(),
            total_cones: cones.len(),
            max_omitted_violation: T::zero(),
        });
    }

    // Initial strided seed across priceable cones for uniform spatial coverage.
    let frac = if cfg.init_fraction.is_finite() {
        cfg.init_fraction.clamp(0.0, 1.0)
    } else {
        0.10
    };
    let n_init = ((priceable.len() as f64 * frac).ceil() as usize)
        .max(cfg.min_init_cones)
        .max(1)
        .min(priceable.len());
    let stride = (priceable.len() / n_init).max(1);
    for (k, &ci) in priceable.iter().enumerate() {
        if k % stride == 0 {
            active[ci] = true;
        }
    }

    let mut full_s = vec![T::zero(); b.len()];
    let mut rounds = 0usize;

    loop {
        rounds += 1;
        let mut sel_cones = Vec::new();
        let mut sel_rows = Vec::new();
        let mut active_count = 0usize;
        for (ci, cone) in cones.iter().enumerate() {
            if active[ci] {
                active_count += 1;
                sel_cones.push(cone.clone());
                sel_rows.extend(ranges[ci].clone());
            }
        }
        let a_sub = restrict_rows(A, &sel_rows);
        let b_sub: Vec<T> = sel_rows.iter().map(|&r| b[r]).collect();

        let mut solver = DefaultSolver::new(P, q, &a_sub, &b_sub, &sel_cones, settings.clone())?;
        solver.solve();

        // If the restricted problem failed or is infeasible/unbounded while cones are
        // still omitted, include all remaining cones on the next (final) round so
        // certificates are always computed on the true full problem.
        if solver.solution.status != SolverStatus::Solved && active_count < cones.len() {
            active.fill(true);
            continue;
        }

        // Full-problem exact pricing pass: compute s_full = b - A * x_W with exact dot accumulation.
        exact_full_slacks(A, &solver.solution.x, b, &mut full_s);

        let mut violated: Vec<(usize, T)> = Vec::new();
        let mut max_viol = T::zero();
        let mut nonfinite_omitted = false;
        for (ci, cone) in cones.iter().enumerate() {
            if active[ci] {
                continue;
            }
            match cone_primal_violation(cone, &full_s[ranges[ci].clone()]) {
                Ok(Some(v)) => {
                    if v > max_viol {
                        max_viol = v;
                    }
                    if v > settings.tol_feas {
                        violated.push((ci, v));
                    }
                }
                Ok(None) => {}
                Err(()) => {
                    nonfinite_omitted = true;
                    break;
                }
            }
        }
        if nonfinite_omitted {
            if active_count < cones.len() {
                active.fill(true);
                continue;
            }
            let mut sol = solver.solution;
            sol.status = SolverStatus::NumericalError;
            return Ok(ActiveSetResult {
                solution: sol,
                rounds,
                active_cones: active_count,
                total_cones: cones.len(),
                max_omitted_violation: T::infinity(),
            });
        }

        if violated.is_empty() || active_count == cones.len() {
            // Certified full-problem solution: extend (s, z) with s_O = b_O - A_O x, z_O = 0!
            let mut z_full = vec![T::zero(); b.len()];
            for (sub_i, &orig_r) in sel_rows.iter().enumerate() {
                full_s[orig_r] = solver.solution.s[sub_i];
                z_full[orig_r] = solver.solution.z[sub_i];
            }
            let mut sol = solver.solution;
            sol.s = full_s;
            sol.z = z_full;
            return Ok(ActiveSetResult {
                solution: sol,
                rounds,
                active_cones: active_count,
                total_cones: cones.len(),
                max_omitted_violation: max_viol,
            });
        }

        if rounds >= cfg.max_rounds {
            active.fill(true);
            continue;
        }

        // Add top violated cones (descending by violation).
        violated.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for &(ci, _) in violated.iter().take(cfg.max_add_per_round) {
            active[ci] = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::{FromPrimitive, Zero};
    use sdpx_arithmetic::{Bits256, Scalar};

    #[test]
    fn active_set_matches_full_solve_on_soc3_unitarity_grid() {
        // 2D primal unitarity-style problem: min -(x0 + 0.5*x1)
        // s.t. (1, 1 - (cos(theta_k)*x0 + sin(theta_k)*x1), 0.3*x0 - 0.2*x1) in SOC3
        // for 240 angles theta_k (only ~2-4 active at optimality!).
        let n = 2usize;
        let n_soc = 240usize;
        let m = 3 * n_soc;
        let mut cones = Vec::with_capacity(n_soc);
        let mut b = Vec::with_capacity(m);
        let mut col0_rows = Vec::new();
        let mut col0_vals = Vec::new();
        let mut col1_rows = Vec::new();
        let mut col1_vals = Vec::new();
        for k in 0..n_soc {
            cones.push(SupportedConeT::SecondOrderConeT(3));
            let theta = 2.0 * std::f64::consts::PI * (k as f64) / (n_soc as f64);
            let r_k = 1.0 + 0.5 * ((k % 17) as f64) / 17.0;
            let c = theta.cos() / r_k;
            let s = theta.sin() / r_k;
            // s_k = b_k - A_k x = [1, 1 - (c*x0 + s*x1), -(0.2*x0 - 0.1*x1)]
            b.push(Bits256::from_f64(1.0).unwrap());
            b.push(Bits256::from_f64(1.0).unwrap());
            b.push(Bits256::zero());
            col0_rows.push(3 * k + 1);
            col0_vals.push(Bits256::from_f64(c).unwrap());
            col0_rows.push(3 * k + 2);
            col0_vals.push(Bits256::from_f64(0.2).unwrap());
            col1_rows.push(3 * k + 1);
            col1_vals.push(Bits256::from_f64(s).unwrap());
            col1_rows.push(3 * k + 2);
            col1_vals.push(Bits256::from_f64(-0.1).unwrap());
        }
        let colptr = vec![0, col0_rows.len(), col0_rows.len() + col1_rows.len()];
        let mut rowval = col0_rows;
        rowval.extend(col1_rows);
        let mut nzval = col0_vals;
        nzval.extend(col1_vals);
        let a = CscMatrix::new(m, n, colptr, rowval, nzval);
        let p = CscMatrix::zeros((n, n));
        let q = vec![
            Bits256::from_f64(-1.0).unwrap(),
            Bits256::from_f64(-0.5).unwrap(),
        ];

        let mut settings = DefaultSettings::<Bits256>::default();
        settings.verbose = false;
        settings.tol_feas = "1e-30".parse().unwrap();
        settings.tol_gap_abs = "1e-30".parse().unwrap();
        settings.tol_gap_rel = "1e-30".parse().unwrap();

        let mut full = DefaultSolver::new(&p, &q, &a, &b, &cones, settings.clone()).unwrap();
        full.solve();
        assert_eq!(full.solution.status, SolverStatus::Solved);

        let as_res = solve_active_set(
            &p,
            &q,
            &a,
            &b,
            &cones,
            settings,
            ActiveSetConfig {
                init_fraction: 0.10,
                min_init_cones: 24,
                max_add_per_round: 32,
                max_rounds: 16,
            },
        )
        .unwrap();
        assert_eq!(as_res.solution.status, SolverStatus::Solved);
        assert!(
            as_res.active_cones < n_soc,
            "expected active set ({}) < full grid ({n_soc})",
            as_res.active_cones
        );
        let diff = (as_res.solution.obj_val - full.solution.obj_val).abs();
        let tol: Bits256 = "1e-26".parse().unwrap();
        assert!(
            diff < tol,
            "active-set optimum mismatch vs full solve: diff={diff:?}"
        );
    }
}
