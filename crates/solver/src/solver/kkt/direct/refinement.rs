//! Multi-RHS stationary IR, restarted GMRES-IR, and exact-row residuals for
//! [`DirectLDLKKTSolver`].
#![allow(non_snake_case)]

use super::DirectLDLKKTSolver;
use crate::algebra::sparse_parallel::SparseParallel;
use crate::algebra::*;
use crate::solver::core::CoreSettings;
use crate::solver::kkt::refinement::{step_outcome, Hessenberg, StepOutcome};

impl<T: FloatT> DirectLDLKKTSolver<T> {
    pub(super) fn iterative_refinement(&mut self, settings: &CoreSettings<T>) -> bool {
        let (mut x, b) = (std::mem::take(&mut self.x), std::mem::take(&mut self.b));
        let ok = self.refine(&mut x, &b, 1, settings)[0];
        (self.x, self.b) = (x, b);
        ok
    }

    /// Iterative refinement of `cols` right-hand sides (column-major, KKT
    /// dimension each). Every column keeps its own residual, tolerance and
    /// stop-ratio decisions; columns share only the passes over the KKT
    /// matrix and over the factor. "Success" means a finite result.
    pub(super) fn refine(
        &mut self,
        x: &mut [T],
        b: &[T],
        cols: usize,
        settings: &CoreSettings<T>,
    ) -> Vec<bool> {
        if settings.iterative_refinement_gmres {
            return self.refine_gmres(x, b, cols, settings);
        }
        let reltol = settings.iterative_refinement_reltol;
        let abstol = settings.iterative_refinement_abstol;
        let maxiter = settings.iterative_refinement_max_iter;
        let stopratio = settings.iterative_refinement_stop_ratio;
        let full = self.KKT.n;
        let (mut e, mut dx) = (
            std::mem::take(&mut self.work1),
            std::mem::take(&mut self.work2),
        );
        e.resize(cols * full, T::zero());
        dx.resize(cols * full, T::zero());
        let column = |c: usize| c * full..(c + 1) * full;

        let normb: Vec<T> = (0..cols).map(|c| b[column(c)].norm_inf()).collect();
        let all: Vec<usize> = (0..cols).collect();
        let mut norme = self.refine_residual(&mut e, Some(b), x, &all, cols);
        let mut ok: Vec<bool> = norme.iter().map(|n| n.is_finite()).collect();
        let mut active = ok.clone();
        let mut error_valid = vec![true; cols];

        for _ in 0..maxiter {
            for c in 0..cols {
                if active[c] && norme[c] <= abstol + reltol * normb[c] {
                    active[c] = false;
                }
            }
            let act: Vec<usize> = (0..cols).filter(|&c| active[c]).collect();
            if act.is_empty() {
                break;
            }
            let last = norme.clone();
            self.counters.linear_solves += act.len() as u64;
            self.counters.refinements += act.len() as u64;
            let timer = crate::receipt::start();
            if act.len() == cols && cols > 1 {
                self.ldlsolver.solve_many(&self.KKT, &mut dx, &mut e, cols);
            } else {
                for &c in &act {
                    let r = column(c);
                    self.ldlsolver
                        .solve(&self.KKT, &mut dx[r.clone()], &mut e[r]);
                }
            }
            crate::receipt::finish("ir.solve", timer);
            // The prospective solution x + dx is checked before acceptance.
            for &c in &act {
                let r = column(c);
                dx[r.clone()].axpby(T::one(), &x[r], T::one());
            }
            let timer = crate::receipt::start();
            let trial = self.refine_residual(&mut e, Some(b), &mut dx, &act, cols);
            crate::receipt::finish("ir.residual", timer);
            for &c in &act {
                norme[c] = trial[c];
                if !norme[c].is_finite() {
                    (ok[c], active[c], error_valid[c]) = (false, false, false);
                    continue;
                }
                match step_outcome(last[c], norme[c], stopratio) {
                    StepOutcome::Reject => {
                        active[c] = false;
                        norme[c] = last[c];
                        error_valid[c] = false;
                    }
                    StepOutcome::AcceptStop => {
                        active[c] = false;
                        error_valid[c] = true;
                        let r = column(c);
                        x[r.clone()].copy_from_slice(&dx[r.clone()]);
                    }
                    StepOutcome::AcceptContinue => {
                        error_valid[c] = true;
                        let r = column(c);
                        x[r.clone()].copy_from_slice(&dx[r.clone()]);
                    }
                }
            }
        }
        (self.work1, self.work2) = (e, dx);
        // Binary64: columns whose stationary refinement stalled above their
        // tolerance continue together in one batched GMRES-IR pass, reusing
        // already-valid residual vectors.
        if !T::IS_MPFR && settings.iterative_refinement_gmres_fallback {
            let stalled: Vec<bool> = (0..cols)
                .map(|c| ok[c] && norme[c] > abstol + reltol * normb[c])
                .collect();
            if stalled.iter().any(|&s| s) {
                let res = self.refine_gmres_seeded(
                    x,
                    b,
                    cols,
                    settings,
                    Some((&norme, &stalled, &error_valid)),
                );
                for c in 0..cols {
                    if stalled[c] {
                        ok[c] = res[c];
                    }
                }
            }
        }
        ok
    }

    /// Solve and certify `cols` right-hand sides using the equilibrated `f64`
    /// preconditioner with exact working-precision residuals (stationary IR +
    /// short right-preconditioned GMRES-IR fallback). Returns `Some(flags)` only
    /// when every column reaches working-precision tolerance; returns `None` if
    /// any column fails certification so the caller transparently promotes to
    /// full-precision factorization.
    pub(super) fn solve_mixed_certified(
        &mut self,
        x: &mut [T],
        b: &[T],
        cols: usize,
        settings: &CoreSettings<T>,
    ) -> Option<Vec<bool>> {
        let mut precond = self.mixed_precond.take()?;
        let res = self.solve_mixed_certified_inner(&mut precond, x, b, cols, settings);
        self.mixed_precond = Some(precond);
        res
    }

    fn solve_mixed_certified_inner(
        &mut self,
        precond: &mut super::mixed_precond::MixedF64Precond<T>,
        x: &mut [T],
        b: &[T],
        cols: usize,
        settings: &CoreSettings<T>,
    ) -> Option<Vec<bool>> {
        let full = self.KKT.n;
        let column = |c: usize| c * full..(c + 1) * full;
        if !precond.solve_many(x, b, cols) {
            return None;
        }
        let reltol = settings.iterative_refinement_reltol;
        let abstol = settings.iterative_refinement_abstol;
        let four = T::from_f64(4.0).unwrap();
        let (mut e, mut dx) = (
            std::mem::take(&mut self.work1),
            std::mem::take(&mut self.work2),
        );
        e.resize(cols * full, T::zero());
        dx.resize(cols * full, T::zero());

        let normb: Vec<T> = (0..cols).map(|c| b[column(c)].norm_inf()).collect();
        let tol: Vec<T> = normb.iter().map(|&nb| abstol + reltol * nb).collect();
        let all: Vec<usize> = (0..cols).collect();
        let mut norme = self.refine_residual(&mut e, Some(b), x, &all, cols);
        if norme.iter().any(|n| !n.is_finite()) {
            (self.work1, self.work2) = (e, dx);
            return None;
        }
        let mut target = vec![T::zero(); cols];
        self.mixed_targets(&tol, x, &all, four, &mut target);
        if target.iter().any(|t| !t.is_finite()) {
            (self.work1, self.work2) = (e, dx);
            return None;
        }

        // Phase 1: Stationary IR with 1-limb incremental residuals (`e_next = e - K*dx`).
        // Because `precond.solve_many` emits 1-limb `dx` (`limbs[0..N-1] == 0`), each
        // intermediate `K * dx` uses the `N×1` sparse-limb fast path in `exactdot`
        // (4×–16× fewer multiplies). Every converged column is strictly certified
        // against the fresh full-precision residual `b - K * x` in Phase 3 below.
        let max_steps = (T::precision_bits() as usize / 16).clamp(12, 48);
        let mut active: Vec<bool> = (0..cols).map(|c| norme[c] > target[c]).collect();
        let mut used_incremental = vec![false; cols];
        let mut e_next = if active.iter().any(|&a| a) {
            vec![T::zero(); cols * full]
        } else {
            Vec::new()
        };
        let mut step = 0usize;
        let mut act = Vec::with_capacity(cols);
        while step < max_steps && active.iter().any(|&a| a) {
            act.clear();
            act.extend((0..cols).filter(|&c| active[c]));
            step += 1;
            self.counters.linear_solves += act.len() as u64;
            self.counters.refinements += act.len() as u64;
            if act.len() == cols {
                if !precond.solve_many(&mut dx, &e, cols) {
                    (self.work1, self.work2) = (e, dx);
                    return None;
                }
            } else {
                for &c in &act {
                    let r = column(c);
                    if !precond.solve_many(&mut dx[r.clone()], &e[r], 1) {
                        (self.work1, self.work2) = (e, dx);
                        return None;
                    }
                }
            }
            let trial = self.refine_residual(&mut e_next, Some(&e), &mut dx, &act, cols);
            for &c in &act {
                let tnorm = trial[c];
                if !tnorm.is_finite() || tnorm >= norme[c] {
                    active[c] = false;
                    continue;
                }
                let prev = norme[c];
                let r = column(c);
                x[r.clone()].axpby(T::one(), &dx[r.clone()], T::one());
                e[r.clone()].copy_from_slice(&e_next[r.clone()]);
                norme[c] = tnorm;
                used_incremental[c] = true;
                if norme[c] <= target[c] {
                    active[c] = false;
                } else if tnorm * four > prev {
                    // Contraction slower than 4x/step: hand off to short GMRES cycle.
                    active[c] = false;
                }
            }
        }

        // Phase 2: Short right-preconditioned GMRES-IR cycle if any column stalled
        // above target (e.g. a few outlier eigenvalues in the equilibrated spectrum).
        let need_gmres: Vec<usize> = (0..cols).filter(|&c| norme[c] > target[c]).collect();
        if !need_gmres.is_empty() {
            // Recompute exact `b - K*x` from scratch before GMRES so Krylov starts
            // from an un-drifted working-precision residual.
            let fresh = self.refine_residual(&mut e, Some(b), x, &need_gmres, cols);
            for &c in &need_gmres {
                norme[c] = fresh[c];
                used_incremental[c] = false;
            }
            const GMRES_STEPS: usize = 8;
            for &c in &need_gmres {
                if !norme[c].is_finite() || norme[c] <= target[c] {
                    continue;
                }
                let r_slice = &e[column(c)];
                let beta = r_slice.norm();
                if !(beta.is_finite() && beta > T::zero()) {
                    continue;
                }
                let mut v_basis: Vec<Vec<T>> = Vec::with_capacity(GMRES_STEPS + 1);
                let mut z_dirs: Vec<Vec<T>> = Vec::with_capacity(GMRES_STEPS);
                let mut v0 = r_slice.to_vec();
                v0.scale(T::recip(beta));
                v_basis.push(v0);
                let mut hess = Hessenberg::new(beta);
                let mut z_buf = vec![T::zero(); full];
                let mut w_buf = vec![T::zero(); full];
                for _ in 0..GMRES_STEPS {
                    self.counters.linear_solves += 1;
                    self.counters.refinements += 1;
                    let v_last = v_basis.last().unwrap();
                    if !precond.solve_many(&mut z_buf, v_last, 1) {
                        break;
                    }
                    // w = K * z_buf via exact residual with rhs = None (returns -K*z).
                    // The exact row path restores its input before returning.
                    let wnorm = self.refine_residual(&mut w_buf, None, &mut z_buf, &[0], 1)[0];
                    if !wnorm.is_finite() {
                        break;
                    }
                    w_buf.negate();
                    z_dirs.push(z_buf.clone());
                    let (h_next, est) = arnoldi_mgs2_step(&mut w_buf, &v_basis, &mut hess);
                    if h_next == T::zero() || !h_next.is_finite() || est <= target[c] {
                        break;
                    }
                    w_buf.scale(T::recip(h_next));
                    v_basis.push(w_buf.clone());
                }
                if !z_dirs.is_empty() {
                    let y = hess.solve();
                    let r = column(c);
                    dx[r.clone()].copy_from_slice(&x[r.clone()]);
                    for (yi, zi) in y.iter().zip(&z_dirs) {
                        if yi.is_finite() {
                            dx[r.clone()].axpby(*yi, zi, T::one());
                        }
                    }
                    let trial = self.refine_residual(&mut e, Some(b), &mut dx, &[c], cols)[c];
                    if trial.is_finite() && trial < norme[c] {
                        x[r.clone()].copy_from_slice(&dx[r.clone()]);
                        norme[c] = trial;
                        self.mixed_targets(&tol, x, &[c], four, &mut target);
                    }
                }
            }
        }

        // Phase 3: Strict full-residual certification gate for every column that
        // converged via incremental residual updates (`e = b - K * x` from scratch).
        let need_cert: Vec<usize> = (0..cols)
            .filter(|&c| {
                used_incremental[c]
                    && norme[c].is_finite()
                    && target[c].is_finite()
                    && norme[c] <= target[c]
            })
            .collect();
        if !need_cert.is_empty() {
            let cert = self.refine_residual(&mut e, Some(b), x, &need_cert, cols);
            self.mixed_targets(&tol, x, &need_cert, four, &mut target);
            let mut polish = Vec::new();
            for &c in &need_cert {
                norme[c] = cert[c];
                if norme[c].is_finite() && target[c].is_finite() && norme[c] > target[c] {
                    polish.push(c);
                }
            }
            // Rare 1-ulp drift across many incremental updates: one fresh 1-limb
            // correction from the exact residual `e = b - K*x`, then re-certify.
            if !polish.is_empty() {
                for &c in &polish {
                    let r = column(c);
                    if precond.solve_many(&mut dx[r.clone()], &e[r.clone()], 1) {
                        dx[r.clone()].axpby(T::one(), &x[r], T::one());
                    } else {
                        norme[c] = T::infinity();
                    }
                }
                let ok_polish: Vec<usize> = polish
                    .into_iter()
                    .filter(|&c| norme[c].is_finite())
                    .collect();
                if !ok_polish.is_empty() {
                    let recert = self.refine_residual(&mut e, Some(b), &mut dx, &ok_polish, cols);
                    for &c in &ok_polish {
                        if recert[c].is_finite() && recert[c] < norme[c] {
                            let r = column(c);
                            x[r.clone()].copy_from_slice(&dx[r.clone()]);
                            norme[c] = recert[c];
                            self.mixed_targets(&tol, x, &[c], four, &mut target);
                        }
                    }
                }
            }
        }

        (self.work1, self.work2) = (e, dx);
        let certified = (0..cols)
            .all(|c| norme[c].is_finite() && target[c].is_finite() && norme[c] <= target[c]);
        if certified {
            Some(vec![true; cols])
        } else {
            None
        }
    }

    fn refine_gmres(
        &mut self,
        x: &mut [T],
        b: &[T],
        cols: usize,
        settings: &CoreSettings<T>,
    ) -> Vec<bool> {
        self.refine_gmres_seeded(x, b, cols, settings, None)
    }

    /// GMRES-IR (Carson & Higham): each cycle solves the correction equation
    /// `K d = r` by GMRES right-preconditioned with the factorization, then
    /// recomputes the true residual exactly. Arnoldi products `K z` use the
    /// same exact rows as the residual. Columns run in lockstep so every
    /// pass over the factor and the matrix serves all active columns. A
    /// cycle's update is accepted only if it lowers the true residual; the
    /// stop ratio and step budget are those of stationary refinement.
    fn refine_gmres_seeded(
        &mut self,
        x: &mut [T],
        b: &[T],
        cols: usize,
        settings: &CoreSettings<T>,
        seeded: Option<(&[T], &[bool], &[bool])>,
    ) -> Vec<bool> {
        let reltol = settings.iterative_refinement_reltol;
        let abstol = settings.iterative_refinement_abstol;
        let maxiter = settings.iterative_refinement_max_iter as usize;
        let stopratio = settings.iterative_refinement_stop_ratio;
        let full = self.KKT.n;
        let column = |c: usize| c * full..(c + 1) * full;
        let (mut e, mut work) = (
            std::mem::take(&mut self.work1),
            std::mem::take(&mut self.work2),
        );
        e.resize(cols * full, T::zero());
        work.resize(cols * full, T::zero());
        let normb: Vec<T> = (0..cols).map(|c| b[column(c)].norm_inf()).collect();
        let tol: Vec<T> = normb.iter().map(|&n| abstol + reltol * n).collect();
        // With an exact residual the attainable residual is the rounding of
        // the update, about u·‖|K||x|‖∞: the first Arnoldi cycle aims there
        // (or at `tol`). Later cycles take one step each, as stationary
        // refinement does, until a step gains less than the stop ratio.
        let (mut norme, mut ok, mut active) = match seeded {
            Some((prev_norme, run_mask, err_valid)) => {
                let mut norme = prev_norme.to_vec();
                let recompute: Vec<usize> = (0..cols)
                    .filter(|&c| run_mask[c] && !err_valid[c])
                    .collect();
                if !recompute.is_empty() {
                    let fresh = self.refine_residual(&mut e, Some(b), x, &recompute, cols);
                    for &c in &recompute {
                        norme[c] = fresh[c];
                    }
                }
                let ok: Vec<bool> = (0..cols)
                    .map(|c| !run_mask[c] || norme[c].is_finite())
                    .collect();
                let active: Vec<bool> = (0..cols)
                    .map(|c| run_mask[c] && ok[c] && norme[c] > tol[c])
                    .collect();
                (norme, ok, active)
            }
            None => {
                let all: Vec<usize> = (0..cols).collect();
                let norme = self.refine_residual(&mut e, Some(b), x, &all, cols);
                let ok: Vec<bool> = norme.iter().map(|n| n.is_finite()).collect();
                let active: Vec<bool> = (0..cols).map(|c| ok[c] && norme[c] > tol[c]).collect();
                (norme, ok, active)
            }
        };
        let target: Vec<T> = (0..cols)
            .map(|c| {
                if active[c] {
                    let floor = self.rounding_floor(&x[column(c)]);
                    if floor.is_finite() {
                        T::max(tol[c], floor)
                    } else {
                        tol[c]
                    }
                } else {
                    tol[c]
                }
            })
            .collect();
        let mut cap = vec![usize::MAX; cols];
        let mut steps = 0usize;
        // Per column: Arnoldi basis V, preconditioned directions Z, and
        // upper-Hessenberg QR factor.
        struct Arnoldi<T> {
            v: Vec<Vec<T>>,
            z: Vec<Vec<T>>,
            hess: Hessenberg<T>,
            done: bool,
        }
        while steps < maxiter && active.iter().any(|&a| a) {
            let mut arn: Vec<Option<Arnoldi<T>>> = (0..cols)
                .map(|c| {
                    active[c].then(|| {
                        let r = &e[column(c)];
                        let beta = r.norm();
                        let mut v0 = r.to_vec();
                        v0.scale(T::recip(beta));
                        Arnoldi {
                            v: vec![v0],
                            z: Vec::new(),
                            hess: Hessenberg::new(beta),
                            done: false,
                        }
                    })
                })
                .collect();
            let budget = maxiter - steps;
            for _ in 0..budget {
                let act: Vec<usize> = (0..cols)
                    .filter(|&c| arn[c].as_ref().is_some_and(|a| !a.done))
                    .collect();
                if act.is_empty() {
                    break;
                }
                steps += 1;
                self.counters.linear_solves += act.len() as u64;
                self.counters.refinements += act.len() as u64;
                // z_j = M⁻¹ v_j for every active column (one factor pass).
                for &c in &act {
                    let a = arn[c].as_ref().unwrap();
                    e[column(c)].copy_from_slice(a.v.last().unwrap());
                }
                let timer = crate::receipt::start();
                if act.len() == cols && cols > 1 {
                    self.ldlsolver
                        .solve_many(&self.KKT, &mut work, &mut e, cols);
                } else {
                    for &c in &act {
                        let r = column(c);
                        self.ldlsolver
                            .solve(&self.KKT, &mut work[r.clone()], &mut e[r]);
                    }
                }
                crate::receipt::finish("ir.solve", timer);
                for &c in &act {
                    arn[c].as_mut().unwrap().z.push(work[column(c)].to_vec());
                }
                // w = K z_j by exact rows: e = 0 − K z.
                let timer = crate::receipt::start();
                self.refine_residual(&mut e, None, &mut work, &act, cols);
                crate::receipt::finish("ir.residual", timer);
                for &c in &act {
                    let a = arn[c].as_mut().unwrap();
                    let mut w: Vec<T> = e[column(c)].iter().map(|&v| -v).collect();
                    let (hnext, estimate) = arnoldi_mgs2_step(&mut w, &a.v, &mut a.hess);
                    // The 2-norm estimate bounds the infinity norm the
                    // stationary test uses.
                    if !estimate.is_finite()
                        || hnext == T::zero()
                        || estimate <= target[c]
                        || a.z.len() >= cap[c]
                    {
                        a.done = true;
                    } else {
                        w.scale(T::recip(hnext));
                        a.v.push(w);
                    }
                }
            }
            // d = Z y with H y = g (upper triangular); trial x + d.
            let cycle: Vec<usize> = (0..cols).filter(|&c| arn[c].is_some()).collect();
            for &c in &cycle {
                let a = arn[c].as_ref().unwrap();
                let y = a.hess.solve();
                let dst = &mut work[column(c)];
                dst.copy_from_slice(&x[column(c)]);
                for (zi, &yi) in a.z.iter().zip(&y) {
                    dst.axpby(yi, zi, T::one());
                }
            }
            let timer = crate::receipt::start();
            let trial = self.refine_residual(&mut e, Some(b), &mut work, &cycle, cols);
            crate::receipt::finish("ir.residual", timer);
            for &c in &cycle {
                if !trial[c].is_finite() {
                    (ok[c], active[c]) = (false, false);
                    continue;
                }
                match step_outcome(norme[c], trial[c], stopratio) {
                    StepOutcome::Reject => {
                        active[c] = false;
                    }
                    StepOutcome::AcceptStop => {
                        x[column(c)].copy_from_slice(&work[column(c)]);
                        norme[c] = trial[c];
                        active[c] = false;
                    }
                    StepOutcome::AcceptContinue => {
                        x[column(c)].copy_from_slice(&work[column(c)]);
                        norme[c] = trial[c];
                        if trial[c] <= tol[c] {
                            active[c] = false;
                        } else {
                            cap[c] = 1;
                        }
                    }
                }
            }
            // Columns that keep refining need e = b − Kx of the accepted x.
            let stale: Vec<usize> = cycle
                .iter()
                .copied()
                .filter(|&c| active[c] && norme[c] != trial[c])
                .collect();
            if !stale.is_empty() {
                self.refine_residual(&mut e, Some(b), x, &stale, cols);
            }
        }
        (self.work1, self.work2) = (e, work);
        ok
    }

    /// Recompute each target from its current iterate. The usual IPM pair
    /// shares a matrix scan, never a norm, threshold or acceptance decision.
    fn mixed_targets(&mut self, tol: &[T], x: &[T], cols: &[usize], mult: T, target: &mut [T]) {
        let full = self.KKT.n;
        let col = |c: usize| &x[c * full..(c + 1) * full];
        let mut set = |c: usize, floor: T| {
            let scaled = floor * mult;
            target[c] = if tol[c].is_finite() && floor.is_finite() && scaled.is_finite() {
                T::max(tol[c], scaled)
            } else {
                T::nan()
            };
        };
        if let &[a, b] = cols {
            let [u, v] = self.rounding_floors([col(a), col(b)]);
            set(a, u);
            set(b, v);
        } else {
            for &c in cols {
                set(c, self.rounding_floor(col(c)));
            }
        }
    }

    /// `4u·‖|K||x|‖∞`: the residual level below which rounding the refined `x`
    /// stops further progress. Uses a fast binary64 pass and converts the finite
    /// maximum to `T` before multiplying by `4` (avoiding `f64::MAX / 4` overflow),
    /// falling back to exact `T`-precision accumulation when binary64 overflows.
    fn rounding_floor(&mut self, x: &[T]) -> T {
        self.rounding_floors([x])[0]
    }

    fn rounding_floors<const C: usize>(&mut self, xs: [&[T]; C]) -> [T; C] {
        let kkt = &self.KKT;
        let abs = self.abs_kkt.get_or_insert_with(|| {
            kkt.nzval
                .iter()
                .map(|v| v.to_f64().unwrap_or(f64::INFINITY).abs())
                .collect()
        });
        let maxima = crate::algebra::scratch::with_scratch(
            |(xa, acc): &mut (Vec<[f64; C]>, Vec<[f64; C]>)| {
                xa.clear();
                xa.extend(
                    (0..kkt.n).map(|j| xs.map(|x| x[j].to_f64().unwrap_or(f64::INFINITY).abs())),
                );
                acc.clear();
                acc.resize(kkt.n, [0.0; C]);
                // Each accumulator sees exactly the original (j, p) order.
                for j in 0..kkt.n {
                    for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                        let i = kkt.rowval[p];
                        for c in 0..C {
                            acc[i][c] += abs[p] * xa[j][c];
                            if i != j {
                                acc[j][c] += abs[p] * xa[i][c];
                            }
                        }
                    }
                }
                let mut maxima = [0.0f64; C];
                for row in acc.iter() {
                    for c in 0..C {
                        maxima[c] = maxima[c].max(row[c]);
                    }
                }
                maxima
            },
        );
        std::array::from_fn(|c| {
            let (max, x) = (maxima[c], xs[c]);
            let four: T = (4.0).as_T();
            let max_t = if max.is_finite() {
                T::from_f64(max).unwrap()
            } else {
                // Recompute || |K| |x| ||_inf in working precision `T` for extreme exponents.
                let mut acc_t = vec![T::zero(); kkt.n];
                for j in 0..kkt.n {
                    let xj = x[j].abs();
                    for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                        let i = kkt.rowval[p];
                        let aij = kkt.nzval[p].abs();
                        acc_t[i] += aij * xj;
                        if i != j {
                            acc_t[j] += aij * x[i].abs();
                        }
                    }
                }
                acc_t.into_iter().fold(T::zero(), T::max)
            };
            if !max_t.is_finite() {
                return T::nan();
            }
            let floor = (max_t * four) * T::epsilon();
            if floor.is_finite() {
                floor
            } else {
                T::nan()
            }
        })
    }

    /// `e = b − K·x` (or `−K·x` when `b` is `None`) and its infinity norm for
    /// the listed columns. MPFR uses exact rows; a backend may provide its own
    /// residual; otherwise the symmetric row plan (two columns share one pass)
    /// or a dense cache.
    fn refine_residual(
        &mut self,
        e: &mut [T],
        b: Option<&[T]>,
        x: &mut [T],
        cols: &[usize],
        count: usize,
    ) -> Vec<T> {
        let full = self.KKT.n;
        let mut norms = vec![T::zero(); count];
        let column = |c: usize| c * full..(c + 1) * full;
        if T::IS_MPFR && self.exact_rows.is_none() {
            self.exact_rows = Some(ExactRows::new(&self.KKT, self.packed_primal));
        }
        let (kkt, pool, world) = (&self.KKT, &self.residual_pool, self.residual_world);
        if let Some(rows) = &self.exact_rows {
            if cols.len() == 1 {
                let c = cols[0];
                let xc = &mut x[column(c)];
                xc.negate();
                norms[c] = rows.residual_negated(
                    &mut e[column(c)],
                    b.map(|b| &b[column(c)]),
                    kkt,
                    xc,
                    pool.as_deref(),
                    world,
                );
                xc.negate();
            } else if !cols.is_empty() {
                for &c in cols {
                    x[column(c)].negate();
                }
                rows.residual_negated_many(
                    e,
                    b,
                    kkt,
                    x,
                    cols,
                    full,
                    pool.as_deref(),
                    world,
                    &mut norms,
                );
                for &c in cols {
                    x[column(c)].negate();
                }
            }
            return norms;
        }
        let mut generic = Vec::with_capacity(cols.len());
        for &c in cols {
            match self.ldlsolver.residual(
                kkt,
                &mut e[column(c)],
                b.map(|b| &b[column(c)]),
                &x[column(c)],
            ) {
                Some(norm) => norms[c] = norm,
                None => generic.push(c),
            }
        }
        if generic.is_empty() {
            return norms;
        }
        let dense = self.residual_dense.as_ref();
        if dense.is_none() && self.residual_plan.is_none() && pool.is_some() {
            let mut rows = SparseParallel::new_symmetric(kkt, self.packed_primal);
            rows.configure(kkt, pool.clone());
            self.residual_plan = Some(rows);
        }
        let ksym = kkt.sym(self.KKTuplo);
        if let ([c0, c1], None, Some(plan)) = (generic.as_slice(), dense, &self.residual_plan) {
            let (e0, e1) = e.split_at_mut(column(*c1).start);
            let (e0, e1) = (&mut e0[column(*c0)], &mut e1[..full]);
            let beta = if let Some(b) = b {
                e0.copy_from(&b[column(*c0)]);
                e1.copy_from(&b[column(*c1)]);
                T::one()
            } else {
                T::zero()
            };
            plan.symv_pair(
                kkt,
                self.KKTuplo,
                [&mut *e0, &mut *e1],
                [&x[column(*c0)], &x[column(*c1)]],
                -T::one(),
                beta,
            );
            norms[*c0] = e0.norm_inf();
            norms[*c1] = e1.norm_inf();
            return norms;
        }
        for &c in &generic {
            norms[c] = _get_refine_error_dense(
                &mut e[column(c)],
                b.map(|b| &b[column(c)]),
                &ksym,
                &x[column(c)],
                self.residual_plan.as_ref(),
                &self.residual_runs,
                dense,
            );
        }
        norms
    }
}

/// Row lists of a symmetric KKT stored as one CSC triangle, for residuals
/// `b - K x` accumulated exactly and rounded once per row (Wilkinson
/// refinement with an extra-precise residual). A per-product rounding leaves
/// an error of eps·Σ|K_ij x_j|, which for badly scaled bootstrap systems
/// (|x| up to 1e80+) exceeds the residual itself and stalls refinement; the
/// exact residual keeps the error at eps·|e_i|.
/// Twice-applied Modified Gram–Schmidt orthogonalization of `w` against
/// `v_basis`, appending the resulting Arnoldi column to `hess` and returning
/// `(h_next, residual_estimate)`.
fn arnoldi_mgs2_step<T: FloatT>(
    w: &mut [T],
    v_basis: &[Vec<T>],
    hess: &mut Hessenberg<T>,
) -> (T, T) {
    let j = hess.len();
    let mut h = vec![T::zero(); j + 2];
    for _ in 0..2 {
        for (i, vi) in v_basis.iter().enumerate() {
            let hij = w.dot(vi);
            h[i] += hij;
            w.axpby(-hij, vi, T::one());
        }
    }
    let hnext = w.norm();
    h[j + 1] = hnext;
    let estimate = hess.push_column(h);
    (hnext, estimate)
}

pub(super) struct ExactRows {
    packed: usize,
    ptr: Vec<usize>,
    /// (nz position, column) for off-diagonal entries incoming from CSC columns.
    entries: Vec<(u32, u32)>,
    /// Full row work: own CSC column plus incoming mirrors.
    work_offsets: Vec<usize>,
    /// Cached MPI rank partitions `(offset, len)` for `gather_subslice`.
    mpi_ranges: std::sync::OnceLock<Vec<(usize, usize)>>,
}

impl ExactRows {
    pub(super) fn new<T>(k: &CscMatrix<T>, packed: usize) -> Self {
        let n = k.n;
        let base = k.colptr[packed];
        let mut count = vec![0usize; n + 1];
        for j in packed..n {
            for p in k.colptr[j]..k.colptr[j + 1] {
                let r = k.rowval[p];
                if r != j {
                    count[r + 1] += 1;
                }
            }
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let ptr = count.clone();
        let work_offsets = ptr
            .iter()
            .zip(&k.colptr)
            .enumerate()
            .map(|(i, (a, b))| {
                let r = i.min(packed);
                let mirrors = base - k.colptr[packed - r] - r;
                a + b + mirrors
            })
            .collect();
        let mut fill = count;
        // Wide types only: 2³² of their entries exceed a node's memory.
        assert!(k.nzval.len() - base <= u32::MAX as usize);
        let mut entries = vec![(0u32, 0u32); ptr[n]];
        for j in packed..n {
            for p in k.colptr[j]..k.colptr[j + 1] {
                let r = k.rowval[p];
                if r != j {
                    entries[fill[r]] = ((p - base) as u32, j as u32);
                    fill[r] += 1;
                }
            }
        }
        Self {
            packed,
            ptr,
            entries,
            work_offsets,
            mpi_ranges: std::sync::OnceLock::new(),
        }
    }

    #[inline(always)]
    fn row_dot<T: FloatT>(&self, k: &CscMatrix<T>, i: usize, neg: &[T], b_i: Option<&T>) -> T {
        let one = T::one();
        let incoming = &self.entries[self.ptr[i]..self.ptr[i + 1]];
        let tail = &k.nzval[k.colptr[self.packed]..];
        if i < self.packed {
            let own_vals = &k.nzval[k.colptr[i]..k.colptr[i + 1]];
            let terms = own_vals
                .iter()
                .zip(&neg[..=i])
                .chain((i + 1..self.packed).map(|j| (&k.nzval[k.colptr[j] + i], &neg[j])))
                .chain(
                    incoming
                        .iter()
                        .map(|&(p, j)| (&tail[p as usize], &neg[j as usize])),
                );
            match b_i {
                Some(bi) => T::dot_fma(std::iter::once((bi, &one)).chain(terms)),
                None => T::dot_fma(terms),
            }
        } else {
            let terms = (k.colptr[i]..k.colptr[i + 1])
                .map(|p| (&k.nzval[p], &neg[k.rowval[p]]))
                .chain(
                    incoming
                        .iter()
                        .map(|&(p, j)| (&tail[p as usize], &neg[j as usize])),
                );
            match b_i {
                Some(bi) => T::dot_fma(std::iter::once((bi, &one)).chain(terms)),
                None => T::dot_fma(terms),
            }
        }
    }

    #[inline(always)]
    fn row_dot_pair<T: FloatT>(
        &self,
        k: &CscMatrix<T>,
        i: usize,
        neg0: &[T],
        neg1: &[T],
        b0_i: Option<&T>,
        b1_i: Option<&T>,
    ) -> (T, T) {
        let one = T::one();
        let incoming = &self.entries[self.ptr[i]..self.ptr[i + 1]];
        if i < self.packed {
            let own_vals = &k.nzval[k.colptr[i]..k.colptr[i + 1]];
            let upper =
                (i + 1..self.packed).map(|j| (&k.nzval[k.colptr[j] + i], &neg0[j], &neg1[j]));
            let own = own_vals
                .iter()
                .enumerate()
                .map(|(j, a)| (a, &neg0[j], &neg1[j]));
            if incoming.is_empty() {
                let terms = own.chain(upper);
                match (b0_i, b1_i) {
                    (Some(b0), Some(b1)) => {
                        T::dot_fma_pair(std::iter::once((&one, b0, b1)).chain(terms))
                    }
                    _ => T::dot_fma_pair(terms),
                }
            } else {
                let tail = &k.nzval[k.colptr[self.packed]..];
                let terms = own.chain(upper).chain(
                    incoming
                        .iter()
                        .map(|&(p, j)| (&tail[p as usize], &neg0[j as usize], &neg1[j as usize])),
                );
                match (b0_i, b1_i) {
                    (Some(b0), Some(b1)) => {
                        T::dot_fma_pair(std::iter::once((&one, b0, b1)).chain(terms))
                    }
                    _ => T::dot_fma_pair(terms),
                }
            }
        } else {
            let tail = &k.nzval[k.colptr[self.packed]..];
            let terms = (k.colptr[i]..k.colptr[i + 1])
                .map(|p| {
                    let r = k.rowval[p];
                    (&k.nzval[p], &neg0[r], &neg1[r])
                })
                .chain(
                    incoming
                        .iter()
                        .map(|&(p, j)| (&tail[p as usize], &neg0[j as usize], &neg1[j as usize])),
                );
            match (b0_i, b1_i) {
                (Some(b0), Some(b1)) => {
                    T::dot_fma_pair(std::iter::once((&one, b0, b1)).chain(terms))
                }
                _ => T::dot_fma_pair(terms),
            }
        }
    }

    fn mpi_row_range(
        &self,
        n: usize,
        world: Option<crate::mpi::World>,
    ) -> (usize, usize, Option<&[(usize, usize)]>) {
        match world {
            Some(w) => {
                let ranges = self.mpi_ranges.get_or_init(|| {
                    let total = self.work_offsets[n];
                    let boundary = |part: usize| {
                        self.work_offsets
                            .partition_point(|&v| v < total * part / w.size())
                            .min(n)
                    };
                    (0..w.size())
                        .map(|r| {
                            let a = if r == 0 { 0 } else { boundary(r) };
                            let z = if r + 1 == w.size() {
                                n
                            } else {
                                boundary(r + 1)
                            };
                            (a, z - a)
                        })
                        .collect()
                });
                let (a, len) = ranges[w.rank()];
                (a, a + len, Some(ranges.as_slice()))
            }
            None => (0, n, None),
        }
    }

    fn for_each_work_chunk(
        &self,
        lo: usize,
        hi: usize,
        pool: Option<&rayon::ThreadPool>,
        f: impl Fn(std::ops::Range<usize>) + Sync + Send,
    ) {
        use rayon::prelude::*;
        match pool {
            Some(pool) => {
                // Border rows hold ~10x the entries of leaf rows; split by
                // entry count (about four tasks per worker) so no task
                // collects a run of long rows. Every row is unchanged.
                let parts = (4 * pool.current_num_threads()).clamp(1, (hi - lo).max(1));
                let (base, top) = (self.work_offsets[lo], self.work_offsets[hi]);
                let mut chunks: Vec<std::ops::Range<usize>> = Vec::with_capacity(parts);
                let mut start = lo;
                for p in 1..=parts {
                    let end = if p == parts {
                        hi
                    } else {
                        self.work_offsets
                            .partition_point(|&v| v < base + (top - base) * p / parts)
                            .clamp(lo, hi)
                    };
                    if end > start {
                        chunks.push(start..end);
                        start = end;
                    }
                }
                pool.install(|| chunks.into_par_iter().for_each(f));
            }
            None => f(lo..hi),
        }
    }

    fn residual_negated<T: FloatT>(
        &self,
        e: &mut [T],
        b: Option<&[T]>,
        k: &CscMatrix<T>,
        neg: &[T],
        pool: Option<&rayon::ThreadPool>,
        world: Option<crate::mpi::World>,
    ) -> T {
        let mut norm = [T::zero()];
        self.residual_negated_many(e, b, k, neg, &[0], e.len(), pool, world, &mut norm);
        norm[0]
    }

    /// Multi-RHS exact residual: visits each row of `k` once for all active
    /// `cols` (sharing `k.nzval` and `self.entries` in cache) and performs a
    /// single MPI gather across all columns. Every entry is bitwise identical
    /// to calling [`Self::residual_negated`] per column.
    #[allow(clippy::too_many_arguments)]
    fn residual_negated_many<T: FloatT>(
        &self,
        e: &mut [T],
        b: Option<&[T]>,
        k: &CscMatrix<T>,
        neg: &[T],
        cols: &[usize],
        full: usize,
        pool: Option<&rayon::ThreadPool>,
        world: Option<crate::mpi::World>,
        norms: &mut [T],
    ) {
        let n = full;
        let (lo, hi, ranges) = self.mpi_row_range(n, world);
        // SAFETY: row chunks partition `lo..hi` into disjoint indices, so
        // `c * full + i` is unique to one chunk.
        use crate::algebra::Base;
        let e_base = Base(e.as_mut_ptr());
        self.for_each_work_chunk(lo, hi, pool, |range| {
            let e_base = &e_base;
            if let [c0, c1] = *cols {
                let (off0, off1) = (c0 * full, c1 * full);
                let (neg0, neg1) = (&neg[off0..off0 + full], &neg[off1..off1 + full]);
                for i in range {
                    let (v0, v1) = self.row_dot_pair(
                        k,
                        i,
                        neg0,
                        neg1,
                        b.map(|b| &b[off0 + i]),
                        b.map(|b| &b[off1 + i]),
                    );
                    // SAFETY: `off0 + i` and `off1 + i` are in bounds and owned by row `i`.
                    unsafe {
                        *e_base.0.add(off0 + i) = v0;
                        *e_base.0.add(off1 + i) = v1;
                    }
                }
            } else {
                for i in range {
                    let mut idx = 0;
                    while idx + 1 < cols.len() {
                        let (c0, c1) = (cols[idx], cols[idx + 1]);
                        let (off0, off1) = (c0 * full, c1 * full);
                        let (v0, v1) = self.row_dot_pair(
                            k,
                            i,
                            &neg[off0..off0 + full],
                            &neg[off1..off1 + full],
                            b.map(|b| &b[off0 + i]),
                            b.map(|b| &b[off1 + i]),
                        );
                        unsafe {
                            *e_base.0.add(off0 + i) = v0;
                            *e_base.0.add(off1 + i) = v1;
                        }
                        idx += 2;
                    }
                    if idx < cols.len() {
                        let c = cols[idx];
                        let off = c * full;
                        let val = self.row_dot(k, i, &neg[off..off + full], b.map(|b| &b[off + i]));
                        // SAFETY: `off + i` is in bounds and owned by row `i`.
                        unsafe { *e_base.0.add(off + i) = val };
                    }
                }
            }
        });
        if let (Some(w), Some(ranges)) = (world, ranges) {
            if cols.len() == 1 {
                let off = cols[0] * full;
                w.gather_subslice(&mut e[off..off + full], lo..hi, ranges);
            } else {
                let kcols = cols.len();
                let local_len = hi - lo;
                let mut local = Vec::with_capacity(kcols * local_len);
                for &c in cols {
                    local.extend_from_slice(&e[c * full + lo..c * full + hi]);
                }
                let mut gathered = vec![T::zero(); kcols * n];
                let mut gather_ranges = Vec::with_capacity(ranges.len());
                let mut off = 0usize;
                for &(_, len) in ranges {
                    let seg = len * kcols;
                    gather_ranges.push((off, seg));
                    off += seg;
                }
                w.gather_slice(&local, &gather_ranges, &mut gathered);
                let mut pos = 0usize;
                for &(row_off, len) in ranges {
                    for &c in cols {
                        e[c * full + row_off..c * full + row_off + len]
                            .copy_from_slice(&gathered[pos..pos + len]);
                        pos += len;
                    }
                }
            }
        }
        for &c in cols {
            let norm = e[c * full..(c + 1) * full].norm_inf();
            norms[c] = if norm.is_finite() {
                norm
            } else {
                T::infinity()
            };
        }
    }
}

pub(super) fn _get_refine_error<T: FloatT>(
    e: &mut [T],
    b: &[T],
    KKTsym: &Symmetric<CscMatrix<T>>,
    ξ: &[T],
    plan: Option<&SparseParallel>,
    runs: &crate::algebra::SymvRuns,
) -> T {
    _get_refine_error_opt(e, Some(b), KKTsym, ξ, plan, runs)
}

fn _get_refine_error_opt<T: FloatT>(
    e: &mut [T],
    b: Option<&[T]>,
    KKTsym: &Symmetric<CscMatrix<T>>,
    ξ: &[T],
    plan: Option<&SparseParallel>,
    runs: &crate::algebra::SymvRuns,
) -> T {
    // Note that K is only triu data, so need to
    // be careful when computing the residual here
    let beta = if let Some(b) = b {
        e.copy_from(b);
        T::one()
    } else {
        T::zero()
    };
    if let Some(plan) = plan {
        plan.symv(KKTsym.src, KKTsym.uplo, e, ξ, -T::one(), beta);
    } else {
        crate::algebra::csc_symv_runs(KKTsym.src, runs, e, ξ, -T::one(), beta);
    }

    e.norm_inf()
}

fn _get_refine_error_dense<T: FloatT>(
    e: &mut [T],
    b: Option<&[T]>,
    KKTsym: &Symmetric<CscMatrix<T>>,
    ξ: &[T],
    plan: Option<&SparseParallel>,
    runs: &crate::algebra::SymvRuns,
    dense: Option<&Matrix<T>>,
) -> T {
    if let Some(dense) = dense {
        let beta = if let Some(b) = b {
            e.copy_from(b);
            T::one()
        } else {
            T::zero()
        };
        dense.sym(KKTsym.uplo).symv(ξ, e, -T::one(), beta);
        return e.norm_inf();
    }
    _get_refine_error_opt(e, b, KKTsym, ξ, plan, runs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::cones::CompositeCone;
    use crate::solver::core::CoreSettings;
    use crate::solver::kkt::KKTSolver;
    use num_traits::{One, Zero};
    use sdpx_arithmetic::{Bits256, Scalar};

    #[test]
    fn mixed_refinement_handles_extreme_exponents_around_f64_max_over_4() {
        // Review Finding 5 counterexample:
        // K = I_128 at 256 bits, b_0 = 2^1023 + 2^963 (above f64::MAX / 4),
        // plus a second column below f64::MAX / 4 (2^1021 + 2^961) and a third
        // above f64::MAX (2^1500 + 2^1440). The rounding floor must never
        // overflow to +inf and every column must be refined to full 256-bit precision.
        type T = Bits256;
        let n = 128usize;
        let p = CscMatrix::<T>::identity(n);
        let a = CscMatrix::<T>::zeros((0, n));
        let cones = CompositeCone::<T>::new(&[]);
        let mut settings = CoreSettings::<T>::default();
        settings.direct_solve_method = "qdldl".to_string();
        let mut solver = DirectLDLKKTSolver::<T>::new(&p, &a, &cones, 0, n, &settings);
        assert!(solver.update(&cones, &settings));

        let two = T::one() + T::one();
        let b_vals = [
            two.powi(1023) + two.powi(963), // > f64::MAX / 4 (4.0 * max overflows f64!)
            two.powi(1021) + two.powi(961), // < f64::MAX / 4
            two.powi(1500) + two.powi(1440), // > f64::MAX (f64 pass overflows)
        ];
        // Verify rounding_floor directly on x = [2^1023, 0, ...] and [2^1500, 0, ...].
        for &bv in &b_vals {
            let mut x_probe = vec![T::zero(); n];
            x_probe[0] = bv;
            let floor = solver.rounding_floor(&x_probe);
            let second = vec![two; n];
            let second_floor = solver.rounding_floor(&second);
            assert_eq!(
                solver.rounding_floors([&x_probe, &second]),
                [floor, second_floor]
            );
            assert_eq!(
                solver.rounding_floors([&second, &x_probe]),
                [second_floor, floor]
            );
            assert!(
                floor.is_finite() && floor > T::zero(),
                "rounding_floor must be finite and positive for extreme exponent {bv}, got {floor}"
            );
            assert!(
                floor < bv * (1e-60).as_T(),
                "rounding_floor too loose: {floor} vs {bv}"
            );
        }

        // Test every column via KKTSolver::solve (which invokes try_solve_mixed_precond
        // and falls back to full-precision LDL when needed).
        for (c, &bv) in b_vals.iter().enumerate() {
            let mut rhs = vec![T::zero(); n];
            rhs[0] = bv;
            let mut x = vec![T::zero(); n];
            solver.setrhs(&rhs, &[]);
            let ok = solver.solve(Some(&mut x), None, &settings);
            assert!(ok, "solve failed for column {c}");
            let rel_err = (x[0] - bv).abs() / bv.abs();
            assert!(
                rel_err < (1e-60).as_T(),
                "column {c} was not refined accurately (rel_err={rel_err}, expected < 1e-60)"
            );
        }
    }
}
