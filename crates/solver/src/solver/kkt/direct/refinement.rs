//! Multi-RHS stationary IR, restarted GMRES-IR, and exact-row residuals for
//! [`DirectLDLKKTSolver`].
#![allow(non_snake_case)]

use super::DirectLDLKKTSolver;
use crate::algebra::sparse_parallel::SparseParallel;
use crate::algebra::*;
use crate::solver::core::CoreSettings;
use crate::solver::kkt::refinement::{step_outcome, Hessenberg, StepOutcome};

impl<T: FloatT> DirectLDLKKTSolver<T> {
    /// A single factor serves the initial solve, stationary IR and right
    /// preconditioned GMRES. Only columns still above tolerance are touched.
    fn apply_active(&mut self, dx: &mut [T], e: &mut [T], act: &[usize], cols: usize) -> bool {
        let n = self.KKT.n;
        self.counters.linear_solves += act.len() as u64;
        self.counters.refinements += act.len() as u64;
        let timer = crate::receipt::start();
        let ok = if act.len() == cols {
            self.apply_factor(dx, e, cols)
        } else {
            act.iter().all(|&c| {
                let r = c * n..(c + 1) * n;
                self.apply_factor(&mut dx[r.clone()], &mut e[r], 1)
            })
        };
        crate::receipt::finish("ir.solve", timer);
        ok
    }

    fn rhs_tolerance(&self, b: &[T], settings: &CoreSettings<T>) -> T {
        let norm = b.norm_inf();
        // A tiny RHS can satisfy the absolute tolerance after just one
        // binary64 solve, even with no accurate low limbs. Also require
        // the configured test in units of that RHS before accepting it.
        let mut abs = settings.iterative_refinement_abstol;
        if self.mixed_active && norm < T::one() {
            abs *= norm;
        }
        abs + settings.iterative_refinement_reltol * norm
    }

    /// Stationary refinement. Only a freshly evaluated, unshifted b − Kx
    /// can certify a column or seed GMRES. Both phases share one budget.
    pub(super) fn refine(
        &mut self,
        x: &mut [T],
        b: &[T],
        cols: usize,
        settings: &CoreSettings<T>,
    ) -> Vec<bool> {
        let maxiter = if settings.iterative_refinement_enable {
            settings.iterative_refinement_max_iter as usize
        } else {
            0
        };
        if settings.iterative_refinement_gmres && maxiter != 0 {
            return self.refine_gmres_seeded(x, b, cols, settings, None, maxiter);
        }
        let n = self.KKT.n;
        let col = |c: usize| c * n..(c + 1) * n;
        let (mut e, mut dx) = (
            std::mem::take(&mut self.work1),
            std::mem::take(&mut self.work2),
        );
        e.resize(cols * n, T::zero());
        dx.resize(cols * n, T::zero());
        let tol: Vec<T> = (0..cols)
            .map(|c| self.rhs_tolerance(&b[col(c)], settings))
            .collect();
        let mut act: Vec<_> = (0..cols).collect();
        let mut norme = self.refine_residual(&mut e, Some(b), x, &act, cols);
        let mut ok: Vec<_> = (0..cols)
            .map(|c| norme[c].is_finite() && tol[c].is_finite())
            .collect();
        let mut active = ok.clone();
        let mut valid = vec![true; cols];
        let mut remaining = 0;
        let mut previous = if self.mixed_active && T::precision_bits() >= 256 && maxiter > 1 {
            vec![T::zero(); cols * n]
        } else {
            Vec::new()
        };
        let mut correction_ratio = if previous.is_empty() {
            Vec::new()
        } else {
            vec![T::one(); cols]
        };
        for step in 0..maxiter {
            act.retain(|&c| active[c] && norme[c] > tol[c]);
            if act.is_empty() {
                break;
            }
            if !self.apply_active(&mut dx, &mut e, &act, cols) {
                ok.fill(false);
                break;
            }
            // An f64 solve returns a one-limb correction. Multiplying K by
            // (x + dx) first would force a full N×N product on every pass.
            // Use an exact N×1 dot with the previous p-bit residual as its
            // addend. This estimate may steer IR but cannot certify a step.
            // On a likely final correction go straight to the full check.
            // The observed reduction only controls the cost of this trial.
            let incremental = !previous.is_empty()
                && step + 1 < maxiter
                && act
                    .iter()
                    .all(|&c| norme[c] * correction_ratio[c] > tol[c] * (8.0).as_T());
            let estimate = if incremental {
                let timer = crate::receipt::start();
                std::mem::swap(&mut previous, &mut e);
                let v = self.refine_residual(&mut e, Some(&previous), &mut dx, &act, cols);
                crate::receipt::finish("ir.increment", timer);
                Some(v)
            } else {
                None
            };
            for &c in &act {
                dx[col(c)].axpby(T::one(), &x[col(c)], T::one());
            }
            // Before any acceptance, rejection, Krylov hand-off or budget
            // exit, re-evaluate b-K*x for the rounded candidate. Refresh all
            // active columns together so GMRES never inherits a stale seed.
            let trial = match estimate {
                Some(v)
                    if act.iter().all(|&c| {
                        v[c].is_finite()
                            && v[c] > tol[c]
                            && v[c] < norme[c]
                            && step_outcome(
                                norme[c],
                                v[c],
                                settings.iterative_refinement_stop_ratio,
                            ) == StepOutcome::AcceptContinue
                    }) =>
                {
                    v
                }
                _ => {
                    let timer = crate::receipt::start();
                    let v = self.refine_residual(&mut e, Some(b), &mut dx, &act, cols);
                    crate::receipt::finish("ir.residual", timer);
                    v
                }
            };
            let mut slow = false;
            for &c in &act {
                if !trial[c].is_finite() {
                    (ok[c], active[c]) = (false, false);
                    continue;
                }
                let outcome =
                    step_outcome(norme[c], trial[c], settings.iterative_refinement_stop_ratio);
                if outcome == StepOutcome::Reject || (self.mixed_active && trial[c] >= norme[c]) {
                    // Never bootstrap GMRES from a non-decreasing mixed trial.
                    active[c] = false;
                    valid[c] = false;
                    if self.mixed_active {
                        ok[c] = false;
                    }
                    continue;
                }
                x[col(c)].copy_from_slice(&dx[col(c)]);
                if !previous.is_empty() {
                    correction_ratio[c] = trial[c] / norme[c];
                }
                norme[c] = trial[c];
                if outcome == StepOutcome::AcceptStop {
                    active[c] = false;
                    slow |= trial[c] > tol[c];
                }
            }
            if self.mixed_active {
                if ok.contains(&false) {
                    break;
                }
                if slow {
                    remaining = maxiter - step - 1;
                    break;
                }
            }
        }
        (self.work1, self.work2) = (e, dx);
        // A mixed solve may switch to GMRES-IR on slow monotone progress with
        // budget remaining.
        if remaining > 0 {
            let stalled: Vec<bool> = (0..cols).map(|c| ok[c] && norme[c] > tol[c]).collect();
            if stalled.contains(&true) {
                let timer = crate::receipt::start();
                let res = self.refine_gmres_seeded(
                    x,
                    b,
                    cols,
                    settings,
                    Some((&norme, &stalled, &valid)),
                    remaining,
                );
                crate::receipt::finish("ir.gmres", timer);
                for (pass, certified) in ok.iter_mut().zip(res) {
                    *pass &= certified;
                }
                return ok;
            }
        }
        self.certify(&mut ok, x, &norme, &tol);
        ok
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
        maxiter: usize,
    ) -> Vec<bool> {
        let stopratio = settings.iterative_refinement_stop_ratio;
        let full = self.KKT.n;
        let column = |c: usize| c * full..(c + 1) * full;
        let (mut e, mut work) = (
            std::mem::take(&mut self.work1),
            std::mem::take(&mut self.work2),
        );
        e.resize(cols * full, T::zero());
        work.resize(cols * full, T::zero());
        let tol: Vec<T> = (0..cols)
            .map(|c| self.rhs_tolerance(&b[column(c)], settings))
            .collect();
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
        let sharded_world = self.sharded_rounding_world();
        let target: Vec<T> = (0..cols)
            .map(|c| {
                let any_active = match sharded_world {
                    Some(w) => w.allreduce_max_f64(if active[c] { 1.0 } else { 0.0 }) > 0.0,
                    None => active[c],
                };
                if any_active {
                    let floor = self.rounding_floor(&x[column(c)]);
                    if active[c] && floor.is_finite() {
                        T::max(tol[c], floor)
                    } else {
                        tol[c]
                    }
                } else {
                    tol[c]
                }
            })
            .collect();
        let mut cap = vec![if self.mixed_active { 8 } else { usize::MAX }; cols];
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
                // z_j = M⁻¹ v_j for every active column (one factor pass).
                for &c in &act {
                    let a = arn[c].as_ref().unwrap();
                    e[column(c)].copy_from_slice(a.v.last().unwrap());
                }
                if !self.apply_active(&mut work, &mut e, &act, cols) {
                    (self.work1, self.work2) = (e, work);
                    return vec![false; cols];
                }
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
                    let (hnext, estimate) = a.hess.arnoldi_mgs2_step(&mut w, &a.v);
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
                if !trial[c].is_finite() || (self.mixed_active && trial[c] >= norme[c]) {
                    (ok[c], active[c]) = (false, false);
                    continue;
                }
                match step_outcome(norme[c], trial[c], stopratio) {
                    StepOutcome::Reject => {
                        active[c] = false;
                        if self.mixed_active {
                            ok[c] = false;
                        }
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
        }
        (self.work1, self.work2) = (e, work);
        self.certify(&mut ok, x, &norme, &tol);
        ok
    }

    fn sharded_rounding_world(&self) -> Option<crate::mpi::World> {
        self.exact_rows.as_ref().filter(|r| r.packed == 0)?;
        self.residual_world.filter(|w| w.size() > 1)
    }

    /// MPFR and shifted dense directions need an explicit residual for the current
    /// iterate. Only compute the rounding floor when the configured tolerance
    /// is exceeded. A failed Float64 trial can never pass this gate.
    fn certify(&mut self, ok: &mut [bool], x: &[T], norme: &[T], tol: &[T]) {
        let check_here = T::IS_MPFR || self.ldlsolver.requires_residual_check();
        let sharded_world = self.sharded_rounding_world();
        let any_check = match sharded_world {
            Some(w) => w.allreduce_max_f64(if check_here { 1.0 } else { 0.0 }) > 0.0,
            None => check_here,
        };
        if !any_check {
            return;
        }
        let n = self.KKT.n;
        for (c, pass) in ok.iter_mut().enumerate() {
            let xc = &x[c * n..(c + 1) * n];
            if check_here {
                *pass &= norme[c].is_finite() && tol[c].is_finite() && xc.is_finite();
            }
            let want = check_here && *pass && norme[c] > tol[c];
            let any_want = match sharded_world {
                Some(w) => w.allreduce_max_f64(if want { 1.0 } else { 0.0 }) > 0.0,
                None => want,
            };
            if any_want {
                let floor = self.rounding_floor(xc);
                if want {
                    *pass = floor.is_finite() && norme[c] <= floor;
                }
            }
        }
    }

    /// 4 eps(T) ‖ |K| |x| ‖∞. Compute the scale in T, including the
    /// symmetric mirrors, without keeping a binary64 copy of K.
    /// Sharded across MPI ranks over `ExactRows::mpi_row_range` when active.
    fn rounding_floor(&mut self, x: &[T]) -> T {
        if let (Some(rows), Some(world)) = (
            self.exact_rows.as_ref().filter(|r| r.packed == 0),
            self.residual_world.filter(|w| w.size() > 1),
        ) {
            let kkt = &self.KKT;
            let (lo, hi, _) = rows.mpi_row_range(kkt.n, Some(world));
            let row_val = |i: usize| -> T {
                let mut sum = T::zero();
                for p in kkt.colptr[i]..kkt.colptr[i + 1] {
                    sum += kkt.nzval[p].abs() * x[kkt.rowval[p]].abs();
                }
                for &(p, j) in &rows.entries[rows.ptr[i]..rows.ptr[i + 1]] {
                    sum += kkt.nzval[p as usize].abs() * x[j as usize].abs();
                }
                sum
            };
            let local_max = match self.residual_pool.as_deref() {
                Some(pool) => {
                    use rayon::prelude::*;
                    pool.install(|| {
                        (lo..hi)
                            .into_par_iter()
                            .map(row_val)
                            .reduce(T::zero, |a, b| {
                                if !a.is_finite() || !b.is_finite() {
                                    T::nan()
                                } else {
                                    a.max(b)
                                }
                            })
                    })
                }
                None => (lo..hi).map(row_val).fold(T::zero(), |a, b| {
                    if !a.is_finite() || !b.is_finite() {
                        T::nan()
                    } else {
                        a.max(b)
                    }
                }),
            };
            let ranges: Vec<(usize, usize)> = (0..world.size()).map(|r| (r, 1)).collect();
            let mut all_max = vec![T::zero(); world.size()];
            world.gather_slice(&[local_max], &ranges, &mut all_max);
            if !all_max.is_finite() {
                return T::nan();
            }
            return all_max.norm_inf() * (T::epsilon() * (4.0).as_T());
        }
        let mut acc = vec![T::zero(); self.KKT.n];
        self.absolute_product(x, &mut acc);
        if !acc.is_finite() {
            return T::nan();
        }
        acc.norm_inf() * (T::epsilon() * (4.0).as_T())
    }

    fn absolute_product(&mut self, x: &[T], acc: &mut [T]) {
        let kkt = &self.KKT;
        if let (Some(rows), Some(pool)) = (
            self.exact_rows.as_ref().filter(|r| r.packed == 0),
            self.residual_pool.as_deref(),
        ) {
            // The upper CSC scatter visits each row's own column first,
            // then incoming mirrors in increasing column order. Keep that
            // rounding order while assigning independent rows to workers.
            use rayon::prelude::*;
            pool.install(|| {
                acc.par_iter_mut().enumerate().for_each(|(i, sum)| {
                    for p in kkt.colptr[i]..kkt.colptr[i + 1] {
                        *sum += kkt.nzval[p].abs() * x[kkt.rowval[p]].abs();
                    }
                    for &(p, j) in &rows.entries[rows.ptr[i]..rows.ptr[i + 1]] {
                        *sum += kkt.nzval[p as usize].abs() * x[j as usize].abs();
                    }
                });
            });
            return;
        }
        let mut start = 0;
        if let Some((ptr, values)) = self.ldlsolver.packed_schur_mut() {
            start = ptr.len() - 1;
            for j in 0..start {
                for (i, a) in values[ptr[j]..ptr[j + 1]].iter().enumerate() {
                    acc[i] += a.abs() * x[j].abs();
                    if i != j {
                        acc[j] += a.abs() * x[i].abs();
                    }
                }
            }
        }
        for j in start..kkt.n {
            let xj = x[j].abs();
            for p in kkt.colptr[j]..kkt.colptr[j + 1] {
                let i = kkt.rowval[p];
                let a = kkt.nzval[p].abs();
                acc[i] += a * xj;
                if i != j {
                    acc[j] += a * x[i].abs();
                }
            }
        }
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
        let ksym = kkt.sym(MatrixTriangle::Triu);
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
                MatrixTriangle::Triu,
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
    fn parallel_rounding_floor_preserves_csc_order() {
        type T = Bits256;
        let n = 4;
        let half = T::one() / (T::one() + T::one());
        let small = half * T::epsilon();
        let p = CscMatrix::new(
            n,
            n,
            vec![0, 1, 3, 5, 7],
            vec![0, 0, 1, 1, 2, 1, 3],
            vec![half, -half, half, small, -half, -small, half],
        );
        let a = CscMatrix::zeros((0, n));
        let cones = CompositeCone::new(&[]);
        let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &CoreSettings::default());
        solver.exact_rows = Some(ExactRows::new(&solver.KKT, 0));
        let pool = std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        );
        // Row 1 adds two half-ulp terms after reaching one. Regrouping
        // the mirrors would change the sum by one ulp.
        let mut x = vec![-T::one(), T::one(), T::one(), -T::one()];
        for scale in [T::one(), half.powi(-1500), half.powi(1500)] {
            x[0] = -scale;
            solver.residual_pool = None;
            let mut serial = vec![T::zero(); n];
            solver.absolute_product(&x, &mut serial);
            let expected = solver.rounding_floor(&x);
            solver.residual_pool = Some(pool.clone());
            let mut parallel = vec![T::zero(); n];
            solver.absolute_product(&x, &mut parallel);
            assert_eq!(serial, parallel);
            assert_eq!(expected, solver.rounding_floor(&x));
        }
        x[2] = T::nan();
        assert!(solver.rounding_floor(&x).is_nan());
    }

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
        let settings = CoreSettings::<T>::default();
        let mut solver = DirectLDLKKTSolver::<T>::new(&p, &a, &cones, 0, n, &settings);
        assert!(solver.update(&cones, &settings) && solver.mixed_active);

        let two = T::one() + T::one();
        let b_vals = [
            two.powi(1023) + two.powi(963), // > f64::MAX / 4 (4.0 * max overflows f64!)
            two.powi(1021) + two.powi(961), // < f64::MAX / 4
            two.powi(1500) + two.powi(1440), // > f64::MAX
            (T::one() + two.powi(-100)) * two.powi(-1500), // below binary64 subnormals
        ];
        // Verify rounding_floor directly on x = [2^1023, 0, ...] and [2^1500, 0, ...].
        for &bv in &b_vals {
            let mut x_probe = vec![T::zero(); n];
            x_probe[0] = bv;
            let floor = solver.rounding_floor(&x_probe);
            assert_eq!(floor, bv * T::epsilon() * (4.0).as_T());
            assert!(
                floor.is_finite() && floor > T::zero(),
                "rounding_floor must be finite and positive for extreme exponent {bv}, got {floor}"
            );
            assert!(
                floor < bv * (1e-60).as_T(),
                "rounding_floor too loose: {floor} vs {bv}"
            );
        }

        // Both tails must survive conversion and target-precision correction.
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
