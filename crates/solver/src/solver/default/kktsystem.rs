use super::*;
use crate::solver::{
    cones::{CompositeCone, Cone},
    core::StepDirection,
    kkt::{direct::*, *},
};

use crate::algebra::sparse_parallel::SparseParallel;
use crate::algebra::*;
use crate::mpi::all_succeeded;
use std::iter::zip;

// We require Send/Sync here to allow pyo3 builds to share
// solver objects between threads.

type BoxedKKTSolver<T> = Box<dyn KKTSolver<T> + Send + Sync>;

/// KKT linear system wrapper for standard-form conic programs.
pub struct DefaultKKTSystem<T> {
    kktsolver: BoxedKKTSolver<T>,

    // work vector for the homogeneous scalar equation
    workx: Vec<T>,
    // Two RHS columns; after a batch, their conic slices also hold step scratch.
    batch_rhs: Vec<T>,
    // Constant (x2,z2), then affine/corrector (x1,z1), in RHS column order.
    batch_out: Vec<T>,
    affine_ready: Option<bool>,
    hs2: Vec<T>,
    // The constant column's W·z pre-images and the blocks they cover.
    pre2: (Vec<T>, Vec<bool>),
    // Fixed-τ phase: the constant column (−q, b) is not solved and the
    // prepared affine output is batch column 0 instead of 1.
    fixed_tau: bool,
    // The constant column's HSD terms, kept until the next factorization.
    const_terms: Option<HsdTerms<T>>,
    // Operator relative entropy rows of A and a row plan over the cone
    // workers, built at the first solve that takes their Δs from AΔx.
    ore_rows: Option<(Vec<usize>, SparseParallel)>,
    // Parallel forward plan on A for binary64 condensed Δs recovery.
    linear_plan: Option<SparseParallel>,
    // Cached non-ORE cone mask and retained row indices for binary64 condensed Δs recovery.
    f64_retained_needed: Option<(Vec<bool>, Vec<usize>)>,
}

impl<T> DefaultKKTSystem<T>
where
    T: FloatT,
{
    /// Estimate assembly/solve cost once per solve. With w active columns
    /// per row the Gram work grows as w², while a backsolve touches A
    /// linearly. Keep the original budget on sparse or augmented systems.
    pub(crate) fn corrector_budget(&self, data: &DefaultProblemData<T>) -> u32 {
        use crate::solver::SupportedConeT::*;
        if T::IS_MPFR
            && self.kktsolver.retained_rows().is_some()
            && data.m > data.n
            && data.A.nnz() / data.m >= 384
            && data
                .cones
                .iter()
                .all(|c| matches!(c, ZeroConeT(_) | NonnegativeConeT(_) | SecondOrderConeT(_)))
        {
            4
        } else {
            2
        }
    }

    pub(crate) fn uses_condensed(
        data: &DefaultProblemData<T>,
        cones: &CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> bool {
        Self::form(data, cones, settings).0
    }

    fn form(
        data: &DefaultProblemData<T>,
        cones: &CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> (bool, Option<usize>) {
        // A matrix-free ORE cone has no dense Hs for the augmented form.
        if cones.has_free_ore() {
            return (true, None);
        }
        match settings.kkt_form.as_str() {
            "condensed" => (data.n > 0, None),
            "augmented" => (false, None),
            _ => CondensedKKTSolver::auto_plan(&data.P, &data.A, cones, settings),
        }
    }
    /// Create a new KKT system solver
    pub fn new(
        data: &DefaultProblemData<T>,
        cones: &CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> Self {
        let (m, n) = (data.m, data.n);

        // Both formulations share the embedding and recovery.
        let (use_condensed, border) = Self::form(data, cones, settings);
        let augmented = || -> BoxedKKTSolver<T> {
            let mut solver = DirectLDLKKTSolver::<T>::new(&data.P, &data.A, cones, m, n, settings);
            solver.set_world(crate::mpi::World::get());
            Box::new(solver)
        };
        let mut kktsolver: BoxedKKTSolver<T> = if use_condensed {
            let fully_sampled = data
                .sampled
                .as_ref()
                .is_some_and(|op| op.covers_all_psd(&data.cones));
            Box::new(CondensedKKTSolver::new_with_values(
                &data.P,
                &data.A,
                &data.cones,
                cones,
                settings,
                !fully_sampled,
                border,
            ))
        } else {
            augmented()
        };

        crate::receipt::memory_mark("kkt built");
        if let Some(operator) = &data.sampled {
            kktsolver.set_sampled_operator(std::sync::Arc::clone(operator));
            crate::receipt::memory_mark("kkt sampled installed");
        }

        Self {
            kktsolver,
            workx: vec![T::zero(); n],
            batch_rhs: vec![T::zero(); 2 * (n + m)],
            batch_out: vec![T::zero(); 2 * (n + m)],
            affine_ready: None,
            hs2: Vec::new(),
            pre2: (Vec::new(), Vec::new()),
            fixed_tau: false,
            const_terms: None,
            ore_rows: None,
            linear_plan: None,
            f64_retained_needed: None,
        }
    }
}

impl<T> HasLinearSolverInfo for DefaultKKTSystem<T>
where
    T: FloatT,
{
    fn linear_solver_info(&self) -> LinearSolverInfo {
        self.kktsolver.linear_solver_info()
    }
}

impl<T: FloatT> DefaultKKTSystem<T> {
    /// Per-solve factorization/RHS accounting for execution receipts.
    pub fn counters(&self) -> SolveCounters {
        self.kktsolver.counters()
    }
}

impl<T> DefaultKKTSystem<T>
where
    T: FloatT,
{
    /// A successful refined condensed solve supplies Hs * dz for its own
    /// factorization. Direct and unrefined solves use the current cone scaling.
    pub(crate) fn has_refined_metric(&self) -> bool {
        self.kktsolver.scaled_solution(0).is_some()
    }

    #[cfg(feature = "serde")]
    pub(super) fn refresh_sampled(
        &mut self,
        operator: std::sync::Arc<crate::solver::SampledOperator<T>>,
        new_basis: bool,
    ) -> bool {
        self.kktsolver.refresh_sampled(operator, new_basis)
    }

    pub(crate) fn reset_solve(&mut self) {
        self.kktsolver.reset_solve();
        self.affine_ready = None;
        self.const_terms = None;
        self.fixed_tau = false;
    }

    pub(crate) fn refine_further(&mut self) {
        self.kktsolver.refine_further();
    }

    pub(crate) fn update(
        &mut self,
        data: &DefaultProblemData<T>,
        cones: &CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> bool {
        self.affine_ready = None;
        self.const_terms = None;
        // Update the linear solver with new cones and solve for the constant
        // terms.  On failure escalate the static regularization and retry:
        // unpivoted elimination can overflow pivots on degenerate quasidef
        // systems even though the shifted matrix is benign, and iterative
        // refinement still runs against the unshifted matrix.
        loop {
            let updated = all_succeeded(self.kktsolver.update(cones, settings));
            let is_success = updated
                && (self.fixed_tau || all_succeeded(self.solve_constant_rhs(data, settings)));
            if is_success
                || !settings.static_regularization_enable
                || !all_succeeded(self.kktsolver.escalate_regularization())
            {
                return is_success;
            }
        }
    }

    pub(crate) fn update_affine(
        &mut self,
        data: &DefaultProblemData<T>,
        cones: &CompositeCone<T>,
        rhs: &DefaultVariables<T>,
        variables: &DefaultVariables<T>,
        settings: &DefaultSettings<T>,
    ) -> bool {
        self.affine_ready = None;
        self.const_terms = None;
        let (n, m) = (data.n, data.m);
        let width = n + m;
        self.fixed_tau = variables.fixed_tau;
        if self.fixed_tau {
            // Δτ = 0: only the affine column, prepared as batch column 0.
            self.hs2.clear();
            self.pre2.0.clear();
            loop {
                let updated = all_succeeded(self.kktsolver.update(cones, settings));
                let mut affine_ok = false;
                if updated {
                    let (rhs_x, rhs_z) = self.batch_rhs[width..].split_at_mut(n);
                    rhs_x.copy_from_slice(&rhs.x);
                    rhs_z.waxpby(T::one(), &variables.s, -T::one(), &rhs.z);
                    let ok = self.kktsolver.solve_many(
                        n,
                        &self.batch_rhs[width..],
                        &mut self.batch_out[width..],
                        1,
                        settings,
                    );
                    affine_ok = all_succeeded(ok[0]);
                    if affine_ok {
                        self.affine_ready = Some(true);
                    }
                }
                if affine_ok
                    || !settings.static_regularization_enable
                    || !all_succeeded(self.kktsolver.escalate_regularization())
                {
                    return affine_ok;
                }
            }
        }
        loop {
            let updated = all_succeeded(self.kktsolver.update(cones, settings));
            let mut constant_ok = false;
            if updated {
                for (v, &q) in self.batch_rhs[..n].iter_mut().zip(&data.q) {
                    *v = -q;
                }
                self.batch_rhs[n..width].copy_from_slice(&data.b);
                self.batch_rhs[width..width + n].copy_from_slice(&rhs.x);
                self.batch_rhs[width + n..].waxpby(T::one(), &variables.s, -T::one(), &rhs.z);
                let ok =
                    self.kktsolver
                        .solve_many(n, &self.batch_rhs, &mut self.batch_out, 2, settings);
                constant_ok = all_succeeded(ok[0]);
                let affine_ok = all_succeeded(ok[1]);
                if constant_ok {
                    take_scaled(&mut *self.kktsolver, 0, &mut self.hs2);
                    self.kktsolver.take_scaled_preimage(0, &mut self.pre2);
                    self.affine_ready = Some(affine_ok);
                }
            }
            // Match the existing retry policy: only factor/constant failure
            // escalates regularization; affine failure remains a failed step.
            if constant_ok
                || !settings.static_regularization_enable
                || !all_succeeded(self.kktsolver.escalate_regularization())
            {
                return constant_ok;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve(
        &mut self,
        lhs: &mut DefaultVariables<T>,
        rhs: &DefaultVariables<T>,
        data: &DefaultProblemData<T>,
        variables: &DefaultVariables<T>,
        cones: &mut CompositeCone<T>,
        step_direction: StepDirection,
        settings: &DefaultSettings<T>,
    ) -> bool {
        let (constant, variable) = self.batch_out.split_at_mut(data.n + data.m);
        let (x2, z2) = constant.split_at(data.n);
        let (x1, z1) = variable.split_at_mut(data.n);
        let (constant_rhs, variable_rhs) = self.batch_rhs.split_at_mut(data.n + data.m);
        let workx = &mut self.workx;
        let workz = &mut variable_rhs[data.n..];
        let Δs_const_term = &mut constant_rhs[data.n..];

        // solve for (x1,z1)
        // -----------
        let cached = self.affine_ready.take();
        let prepared = match step_direction {
            StepDirection::Affine => cached,
            StepDirection::Combined => None,
        };

        // compute the vector c in the step equation HₛΔz + Δs = -c,
        // with shortcut in affine case (avoids copying variables.s).
        if step_direction == StepDirection::Combined {
            cones.Δs_from_Δz_offset(Δs_const_term, &rhs.s, &mut lhs.z, &variables.z);
        }
        let Δs_const: &[T] = match step_direction {
            StepDirection::Affine => &variables.s,
            StepDirection::Combined => Δs_const_term,
        };

        let is_success = prepared.unwrap_or_else(|| {
            workx.copy_from(&rhs.x);
            workz.waxpby(T::one(), Δs_const, -T::one(), &rhs.z);
            if step_direction == StepDirection::Combined {
                shift_ore_rhs(&data.A, cones, Δs_const, &rhs.z, workx, workz, &mut lhs.z);
            }
            self.kktsolver.setrhs(workx, workz);
            self.kktsolver
                .solve(Some(&mut *x1), Some(&mut *z1), settings)
        });
        if !all_succeeded(is_success) {
            return false;
        }
        if step_direction == StepDirection::Combined {
            unshift_ore_duals(cones, Δs_const, z1);
        }

        // One shared homogeneous scalar formula, independent of storage layout.
        if variables.fixed_tau {
            lhs.τ = T::zero();
            lhs.x.copy_from(x1);
            lhs.z.copy_from(z1);
        } else {
            let pool = cones.thread_pool();
            let constant = &mut self.const_terms;
            let terms = hsd_terms_reusing(
                workx,
                &variables.x,
                variables.τ,
                data,
                (x1, z1, x2, z2),
                constant,
                pool.as_deref(),
            );
            lhs.τ = hsd_tau(terms, rhs.τ, rhs.κ, variables.τ, variables.κ);
            lhs.x.waxpby(T::one(), x1, lhs.τ, x2);
            lhs.z.waxpby(T::one(), z1, lhs.τ, z2);
        }

        // solve for Δs
        // -------------
        //  compute the linear term HₛΔz, where Hs = WᵀW for symmetric
        //  cones and Hs = μH(z) for asymmetric cones
        // Cached affine output is batch column 1; a fresh solve is column 0.
        let column = usize::from(prepared.is_some() && !variables.fixed_tau);
        // W·Δz = W·z1 + Δτ·W·z2 from the recovery pre-images, for the step
        // bounds (`PSDTriangleCone::kkt_bounds`).
        let (pre2, blocks2) = (&self.pre2.0, &self.pre2.1);
        cones.set_scaled_dz(
            self.kktsolver
                .scaled_preimage(column)
                .and_then(|(p1, blocks)| match variables.fixed_tau {
                    true => Some((p1, None, blocks)),
                    false => (pre2.len() == p1.len() && blocks2 == blocks).then_some((
                        p1,
                        Some((lhs.τ, &pre2[..])),
                        blocks,
                    )),
                }),
        );
        let hs1 = self
            .kktsolver
            .scaled_solution(column)
            .filter(|_| T::IS_MPFR)
            .unwrap_or(&[]);
        let has_ore = cones.iter().any(|c| c.is_ore());
        let f64_condensed_retained = if !T::IS_MPFR && data.sampled.is_none() {
            self.kktsolver.retained_rows()
        } else {
            None
        };
        if let Some(retained) = f64_condensed_retained {
            // Binary64 condensed rows: eliminated rows and ORE rows take Δs
            // from the linear row AΔx + Δs − bΔτ = −r_z; only retained non-ORE
            // cones need Hs·Δz.
            let (needed, needed_rows) = self.f64_retained_needed.get_or_insert_with(|| {
                let needed: Vec<bool> = cones
                    .iter()
                    .zip(&cones.rng_cones)
                    .map(|(cone, rng)| {
                        if cone.is_ore() {
                            return false;
                        }
                        let pos = retained.partition_point(|&r| r < rng.start);
                        pos < retained.len() && retained[pos] < rng.end
                    })
                    .collect();
                let mut needed_rows = Vec::new();
                for (i, rng) in cones.rng_cones.iter().enumerate() {
                    if needed[i] {
                        let lo = retained.partition_point(|&r| r < rng.start);
                        let hi = retained.partition_point(|&r| r < rng.end);
                        needed_rows.extend_from_slice(&retained[lo..hi]);
                    }
                }
                (needed, needed_rows)
            });
            if !needed_rows.is_empty() {
                cones.mul_Hs_selected(&mut lhs.s, &lhs.z, workz, needed);
                for &row in needed_rows.iter() {
                    lhs.s[row] = -(lhs.s[row] + Δs_const[row]);
                }
            }
            workz.waxpby(-T::one(), &rhs.z, lhs.τ, &data.b);
            let pool = cones.thread_pool();
            if pool.as_ref().is_some_and(|p| p.current_num_threads() > 1)
                && crate::algebra::sparse_parallel::worthwhile(&data.A)
            {
                let plan = self.linear_plan.get_or_insert_with(|| {
                    let mut p = SparseParallel::new(&data.A);
                    p.configure(&data.A, pool);
                    p
                });
                plan.product_local(&data.A, false, workz, &lhs.x, -T::one(), T::one());
            } else {
                data.A.gemv(workz, &lhs.x, -T::one(), T::one());
            }
            for &row in needed_rows.iter() {
                workz[row] = lhs.s[row];
            }
            lhs.s.copy_from(workz);
        } else {
            if hs1.len() == data.m && variables.fixed_tau {
                lhs.s.copy_from(hs1);
            } else if hs1.len() == data.m && self.hs2.len() == data.m {
                // Linearity: reuse original-operator products from the two accepted
                // KKT solutions. No product from a rejected refinement is reused.
                lhs.s.waxpby(T::one(), hs1, lhs.τ, &self.hs2);
            } else if has_ore {
                // ORE rows are overwritten from AΔx below, so skip their O(n⁴) Hs·Δz.
                let needed: Vec<bool> = cones.iter().map(|c| !c.is_ore()).collect();
                cones.mul_Hs_selected(&mut lhs.s, &lhs.z, workz, &needed);
            } else {
                cones.mul_Hs(&mut lhs.s, &lhs.z, workz);
            }
            lhs.s.axpby(-T::one(), Δs_const, -T::one()); // lhs.s = -(lhs.s+Δs_const);
        }

        // Operator relative entropy rows: Hs = N·D·Nᵀ with N as ill-conditioned
        // as the cone point, so Hs·Δz misses the KKT row it was solved from
        // by cond(N)·eps (two_matrix_L6 at 128 bits: primal residual 7e-23 →
        // 1e-15 over the last eight iterations). Take Δs from the linear row
        // as the binary64 condensed rows above do.
        if has_ore && f64_condensed_retained.is_none() {
            workz.waxpby(-T::one(), &rhs.z, lhs.τ, &data.b);
            // Only these rows are read: each equals the full product's, and
            // the workers take them (BFSS L13 t5: 1.5 s serial per solve).
            let (rows, plan) = self.ore_rows.get_or_insert_with(|| {
                let ranges = zip(cones.iter(), cones.rng_cones.iter());
                let rows = ranges
                    .filter(|(cone, _)| cone.is_ore())
                    .flat_map(|(_, rng)| rng.clone())
                    .collect();
                let mut plan = SparseParallel::new(&data.A);
                let pool = cones.thread_pool();
                plan.configure(&data.A, pool);
                (rows, plan)
            });
            plan.forward_rows_local(&data.A, rows, workz, &lhs.x, -T::one(), T::one());
            for (cone, rng) in cones.iter().zip(cones.rng_cones.iter()) {
                if cone.is_ore() {
                    lhs.s[rng.clone()].copy_from(&workz[rng.clone()]);
                }
            }
        }

        // solve for Δκ
        // --------------
        lhs.κ = if variables.fixed_tau {
            T::zero()
        } else {
            -(rhs.κ + variables.κ * lhs.τ) / variables.τ
        };

        // we don't check the validity of anything
        // after the KKT solve, so just return is_success
        // without further validation
        is_success
    }

    pub(crate) fn solve_initial_point(
        &mut self,
        variables: &mut DefaultVariables<T>,
        data: &DefaultProblemData<T>,
        settings: &DefaultSettings<T>,
    ) -> bool {
        let mut is_success;
        let workx = &mut self.workx;
        let workz = &mut self.batch_rhs[2 * data.n + data.m..];

        if data.P.nnz() == 0 {
            // LP initialization
            // solve with [0;b] as a RHS to get (x,-s) initializers
            // zero out any sparse cone variables at end
            workx.fill(T::zero());
            workz.copy_from(&data.b);
            self.kktsolver.setrhs(workx, workz);
            is_success =
                self.kktsolver
                    .solve(Some(&mut variables.x), Some(&mut variables.s), settings);
            variables.s.negate();

            if !all_succeeded(is_success) {
                return false;
            }

            // solve with [-q;0] as a RHS to get z initializer
            // zero out any sparse cone variables at end
            workx.axpby(-T::one(), &data.q, T::zero());
            workz.fill(T::zero());

            self.kktsolver.setrhs(workx, workz);
            is_success = self.kktsolver.solve(None, Some(&mut variables.z), settings);
        } else {
            //QP initialization
            workx.scalarop_from(|q| -q, &data.q);
            workz.copy_from(&data.b);
            self.kktsolver.setrhs(workx, workz);
            is_success =
                self.kktsolver
                    .solve(Some(&mut variables.x), Some(&mut variables.z), settings);
            variables.s.scalarop_from(|z| -z, &variables.z);
        }
        all_succeeded(is_success && !initial_point_degenerate(variables, data))
    }
}

/// Contributions to the HSD tau equation before global scalar reduction.
#[derive(Clone, Copy)]
pub(crate) struct HsdTerms<T> {
    pub q1: T,
    pub b1: T,
    pub quad1: T,
    pub q2: T,
    pub b2: T,
    pub delta: T,
    pub quad2: T,
}

/// Contributions to the HSD tau equation. The constant column's terms (q2,
/// b2, delta, quad2) depend on x, τ and that column only, so later directions
/// after the same factorization reuse them; a fresh evaluation runs its two
/// long dots side by side on `pool`, each in its serial order. Same values.
fn hsd_terms_reusing<T: FloatT>(
    xi: &mut [T],
    x: &[T],
    tau: T,
    data: &DefaultProblemData<T>,
    (x1, z1, x2, z2): (&[T], &[T], &[T], &[T]),
    constant: &mut Option<HsdTerms<T>>,
    pool: Option<&rayon::ThreadPool>,
) -> HsdTerms<T> {
    let has_p = data.P.nnz() > 0;
    let q1 = data.q.dot(x1);
    let quad1 = if has_p {
        xi.axpby(T::recip(tau), x, T::zero());
        data.P.sym_up().quad_form(xi, x1)
    } else {
        T::zero()
    };
    let b = &data.b[..];
    let (b1, mut terms) = match *constant {
        Some(terms) => (b.dot(z1), terms),
        None => {
            if has_p {
                xi.axpby(-T::one(), x2, T::one());
            }
            let dots = || rayon::join(|| b.dot(z1), || b.dot(z2));
            let (b1, b2) = match pool {
                Some(pool) => pool.install(dots),
                None => (b.dot(z1), b.dot(z2)),
            };
            let terms = HsdTerms {
                q1,
                b1,
                quad1,
                q2: data.q.dot(x2),
                b2,
                delta: if has_p {
                    data.P.sym_up().quad_form(xi, xi)
                } else {
                    T::zero()
                },
                quad2: if has_p {
                    data.P.sym_up().quad_form(x2, x2)
                } else {
                    T::zero()
                },
            };
            *constant = Some(terms);
            (b1, terms)
        }
    };
    (terms.q1, terms.b1, terms.quad1) = (q1, b1, quad1);
    terms
}

pub(crate) fn hsd_tau<T: FloatT>(v: HsdTerms<T>, rt: T, rk: T, tau: T, kappa: T) -> T {
    let numerator = rt - rk / tau + v.q1 + v.b1 + T::from_f64(2.).unwrap() * v.quad1;
    let mut denominator = kappa / tau - v.q2 - v.b2;
    denominator += v.delta - v.quad2;
    numerator / denominator
}

/// The solver's `H·z` for a solution column, used for `Δs` in place of
/// `mul_Hs`. Only above binary64: the solver's `H·z` is rounded along a
/// different path than the cones' `Wᵀ(W·z)`, and near convergence (an
/// ill-conditioned `W`) the gap is amplified by cond(W)²: measured up to 1e-2
/// in binary64 with a squared `G = WᵀW`, enough to corrupt `Δs`. At MPFR
/// precision it is negligible, and the reuse saves a full-precision product
/// per block; in binary64 `mul_Hs` is cheap.
fn take_scaled<T: FloatT>(solver: &mut dyn KKTSolver<T>, column: usize, out: &mut Vec<T>) {
    if T::IS_MPFR {
        solver.take_scaled_solution(column, out);
    } else {
        out.clear();
    }
}

/// True when the initial KKT solve returned a point whose magnitude
/// dwarfs the problem data by orders of magnitude.  Direct solves on
/// severely ill-conditioned systems can produce components along
/// near-null directions that make every relative residual measure
/// meaningless; such a point is not a usable initializer.
fn initial_point_degenerate<T: FloatT>(
    variables: &DefaultVariables<T>,
    data: &DefaultProblemData<T>,
) -> bool {
    let scale = data
        .b
        .norm_inf()
        .max(data.q.norm_inf())
        .max(data.constraint_norm_inf())
        .max(T::one());
    let bound = T::from_f64(1e12).unwrap() * scale;
    !(variables.x.norm_inf() <= bound && variables.z.norm_inf() <= bound)
}

impl<T> DefaultKKTSystem<T>
where
    T: FloatT,
{
    fn solve_constant_rhs(
        &mut self,
        data: &DefaultProblemData<T>,
        settings: &DefaultSettings<T>,
    ) -> bool {
        self.const_terms = None;
        let workx = &mut self.workx;
        let workz = &mut self.batch_rhs[2 * data.n + data.m..];
        workx.axpby(-T::one(), &data.q, T::zero()); //workx .= -q
        workz.copy_from_slice(&data.b);
        self.kktsolver.setrhs(workx, workz);
        let (x2, z2) = self.batch_out[..data.n + data.m].split_at_mut(data.n);
        let is_success = self.kktsolver.solve(Some(x2), Some(z2), settings);

        take_scaled(&mut *self.kktsolver, 0, &mut self.hs2);
        self.kktsolver.take_scaled_preimage(0, &mut self.pre2);
        is_success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{CoreSettings, SupportedConeT::NonnegativeConeT};

    #[derive(Default)]
    struct Calls {
        updates: usize,
        singles: usize,
        batches: usize,
        retries: usize,
    }
    struct BatchProbe {
        calls: std::sync::Arc<std::sync::Mutex<Calls>>,
        fail_constant_once: bool,
        affine_ok: bool,
    }
    impl HasLinearSolverInfo for BatchProbe {
        fn linear_solver_info(&self) -> LinearSolverInfo {
            LinearSolverInfo::default()
        }
    }
    impl KKTSolver<f64> for BatchProbe {
        fn update(&mut self, _: &CompositeCone<f64>, _: &CoreSettings<f64>) -> bool {
            self.calls.lock().unwrap().updates += 1;
            true
        }
        fn setrhs(&mut self, _: &[f64], _: &[f64]) {}
        fn solve(
            &mut self,
            _: Option<&mut [f64]>,
            _: Option<&mut [f64]>,
            _: &CoreSettings<f64>,
        ) -> bool {
            self.calls.lock().unwrap().singles += 1;
            false
        }
        fn solve_many(
            &mut self,
            n: usize,
            rhs: &[f64],
            out: &mut [f64],
            cols: usize,
            _: &CoreSettings<f64>,
        ) -> Vec<bool> {
            assert_eq!((n, cols), (1, 2));
            assert_eq!(rhs, &[-1., 2., 3., 3.]);
            self.calls.lock().unwrap().batches += 1;
            out.fill(0.);
            vec![
                !std::mem::take(&mut self.fail_constant_once),
                self.affine_ok,
            ]
        }
        fn escalate_regularization(&mut self) -> bool {
            self.calls.lock().unwrap().retries += 1;
            true
        }
    }
    #[test]
    fn affine_batch_retry_and_cache_lifetime() {
        let settings = DefaultSettings::<f64>::default();
        let kinds = vec![NonnegativeConeT(1)];
        let data = DefaultProblemData::new(
            &CscMatrix::zeros((1, 1)),
            &[1.],
            &CscMatrix::identity(1),
            &[2.],
            &kinds,
            &settings,
        );
        let mut cones = CompositeCone::new(&kinds);
        let mut v = DefaultVariables::new(1, 1);
        v.s[0] = 5.;
        v.τ = 1.;
        v.κ = 1.;
        let mut rhs = DefaultVariables::new(1, 1);
        rhs.x[0] = 3.;
        rhs.z[0] = 2.;
        let mut lhs = DefaultVariables::new(1, 1);
        for affine_ok in [false, true] {
            let calls = std::sync::Arc::new(std::sync::Mutex::new(Calls::default()));
            let mut kkt = DefaultKKTSystem::new(&data, &cones, &settings);
            kkt.kktsolver = Box::new(BatchProbe {
                calls: calls.clone(),
                fail_constant_once: affine_ok,
                affine_ok,
            });
            assert!(kkt.update_affine(&data, &cones, &rhs, &v, &settings));
            assert_eq!(
                kkt.solve(
                    &mut lhs,
                    &rhs,
                    &data,
                    &v,
                    &mut cones,
                    StepDirection::Affine,
                    &settings
                ),
                affine_ok
            );
            let count = calls.lock().unwrap();
            assert_eq!(count.singles, 0);
            assert_eq!(count.retries, usize::from(affine_ok));
            assert_eq!(count.batches, 1 + usize::from(affine_ok));
            assert_eq!(count.updates, count.batches);
            drop(count);
            // The cached affine solve is consumed once, including a failed one.
            assert!(!kkt.solve(
                &mut lhs,
                &rhs,
                &data,
                &v,
                &mut cones,
                StepDirection::Affine,
                &settings
            ));
            assert_eq!(calls.lock().unwrap().singles, 1);
            assert!(kkt.update_affine(&data, &cones, &rhs, &v, &settings));
            kkt.reset_solve();
            assert!(kkt.affine_ready.is_none());
        }
    }

    /// Run alone under a two-rank launcher with --ignored --test-threads=1.
    /// The mock uses a real, separate collective stream: a missing agreement
    /// before retry/solve either mismatches an event or hits the launch timeout.
    #[test]
    #[ignore]
    fn mpi_probe_two_rank_kkt_failure_retry() {
        use std::sync::{Arc, Mutex};

        struct FaultProbe {
            calls: Arc<Mutex<Vec<u32>>>,
            fail_update_once: bool,
            fail_constant_once: bool,
            retries: usize,
        }
        impl FaultProbe {
            fn event(&self, event: u32) {
                let world = crate::mpi::World::get().unwrap();
                let mut received = [0.0; 2];
                world.gather_slice(&[f64::from(event)], &[(0, 1), (1, 1)], &mut received);
                if received != [f64::from(event); 2] {
                    world.abort("KKT fault probe observed different call sequences");
                }
                self.calls.lock().unwrap().push(event);
            }
        }
        impl HasLinearSolverInfo for FaultProbe {
            fn linear_solver_info(&self) -> LinearSolverInfo {
                LinearSolverInfo::default()
            }
        }
        impl KKTSolver<f64> for FaultProbe {
            fn update(&mut self, _: &CompositeCone<f64>, _: &CoreSettings<f64>) -> bool {
                self.event(1);
                !std::mem::take(&mut self.fail_update_once)
            }
            fn setrhs(&mut self, _: &[f64], _: &[f64]) {}
            fn solve(
                &mut self,
                x: Option<&mut [f64]>,
                z: Option<&mut [f64]>,
                _: &CoreSettings<f64>,
            ) -> bool {
                self.event(2);
                if let Some(x) = x {
                    x.fill(0.0);
                }
                if let Some(z) = z {
                    z.fill(0.0);
                }
                !std::mem::take(&mut self.fail_constant_once)
            }
            fn solve_many(
                &mut self,
                _: usize,
                _: &[f64],
                out: &mut [f64],
                cols: usize,
                _: &CoreSettings<f64>,
            ) -> Vec<bool> {
                self.event(3);
                assert_eq!(cols, 2);
                out.fill(0.0);
                vec![!std::mem::take(&mut self.fail_constant_once), true]
            }
            fn escalate_regularization(&mut self) -> bool {
                self.event(4);
                self.retries += 1;
                self.retries <= 2
            }
        }

        let mpi = crate::MpiContext::initialize();
        assert_eq!(mpi.size(), 2, "launch exactly this test on two ranks");
        let settings = DefaultSettings::<f64>::default();
        assert!(settings.static_regularization_enable);
        let kinds = vec![NonnegativeConeT(1)];
        let data = DefaultProblemData::new(
            &CscMatrix::zeros((1, 1)),
            &[1.],
            &CscMatrix::identity(1),
            &[2.],
            &kinds,
            &settings,
        );
        let cones = CompositeCone::new(&kinds);
        let variables = DefaultVariables::new(1, 1);
        let rhs = DefaultVariables::new(1, 1);
        let install = |fail_factor: bool, fail_constant: bool| {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let mut kkt = DefaultKKTSystem::new(&data, &cones, &settings);
            kkt.kktsolver = Box::new(FaultProbe {
                calls: calls.clone(),
                fail_update_once: mpi.rank() == 0 && fail_factor,
                fail_constant_once: mpi.rank() == 0 && fail_constant,
                retries: 0,
            });
            (kkt, calls)
        };
        // Exercise both public update paths. Only rank zero fails; both ranks
        // must skip the same solve or retry the same constant RHS exactly once.
        for batched in [false, true] {
            for factor_failure in [true, false] {
                let (mut kkt, calls) = install(factor_failure, !factor_failure);
                let ok = if batched {
                    kkt.update_affine(&data, &cones, &rhs, &variables, &settings)
                } else {
                    kkt.update(&data, &cones, &settings)
                };
                let solve_event = if batched { 3 } else { 2 };
                let expected = if factor_failure {
                    vec![1, 4, 1, solve_event]
                } else {
                    vec![1, solve_event, 4, 1, solve_event]
                };
                let matches = ok
                    && *calls.lock().unwrap() == expected
                    && (!batched || kkt.affine_ready == Some(true));
                if !mpi.all_succeeded(matches) {
                    mpi.abort("KKT fault probe retry count or affine cache mismatch");
                }
            }
        }
        // LP initialization has two sequential solves. A first-solve failure
        // on rank zero must suppress the second solve on BOTH ranks.
        let (mut kkt, calls) = install(false, true);
        let mut point = DefaultVariables::new(1, 1);
        let ok = kkt.solve_initial_point(&mut point, &data, &settings);
        if !mpi.all_succeeded(!ok && *calls.lock().unwrap() == [2]) {
            mpi.abort("KKT fault probe entered second initializer after peer failure");
        }
        // Confirm that the non-failing initializer still performs both solves.
        let (mut kkt, calls) = install(false, false);
        let ok = kkt.solve_initial_point(&mut point, &data, &settings);
        if !mpi.all_succeeded(ok && *calls.lock().unwrap() == [2, 2]) {
            mpi.abort("KKT fault probe changed successful initialization");
        }
        mpi.finish();
    }

    #[test]
    fn degenerate_initial_point_detected() {
        let P = CscMatrix::<f64>::identity(2);
        let q = vec![1.0, 0.0];
        let A = CscMatrix::<f64>::identity(2);
        let b = vec![1.0, 1.0];
        let cones = vec![NonnegativeConeT(2)];
        let settings = DefaultSettings::default();
        let data = DefaultProblemData::new(&P, &q, &A, &b, &cones, &settings);

        let mut v = DefaultVariables::new(2, 2);
        v.x.fill(1.0);
        v.z.fill(1.0);
        assert!(!initial_point_degenerate(&v, &data));

        // a KKT initializer with components ~1e20 on unit-scale data
        // is numerically meaningless and must be rejected
        v.x[0] = 1e20;
        assert!(initial_point_degenerate(&v, &data));

        v.x[0] = 1.0;
        v.z[1] = -1e20;
        assert!(initial_point_degenerate(&v, &data));

        // NaN / non-finite initializers are equally unusable
        v.z[1] = 1.0;
        v.x[0] = f64::NAN;
        assert!(initial_point_degenerate(&v, &data));
    }

    #[test]
    fn f64_condensed_ore_preserves_linear_ds_recovery() {
        // Minimize t_00 + t_11 + u subject to u >= 0 and (T, X, Y) in K_ore(2),
        // X = diag(2, 1), Y = I, forcing binary64 condensed KKT where Nonnegative
        // is eliminated and ORE is retained. Optimal value = 2 ln 2.
        use crate::solver::cones::SupportedConeT::{NonnegativeConeT, OpRelEntropyConeT};
        use crate::solver::core::{IPSolver, SolverStatus};
        let n = 4;
        let m = 10;
        let P = CscMatrix::<f64>::zeros((n, n));
        let q = vec![1.0, 0.0, 1.0, 1.0];
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        rows.push(0);
        cols.push(3);
        vals.push(-1.0);
        for k in 0..3 {
            rows.push(1 + k);
            cols.push(k);
            vals.push(-1.0);
        }
        let A = CscMatrix::new_from_triplets(m, n, rows, cols, vals);
        let b = vec![0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        let cones = vec![NonnegativeConeT(1), OpRelEntropyConeT(2)];
        let settings = DefaultSettings::<f64> {
            verbose: false,
            kkt_form: "condensed".to_string(),
            presolve_enable: false,
            max_threads: 2,
            ..DefaultSettings::default()
        };
        let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved);
        let expected = 2.0 * 2.0_f64.ln();
        assert!(
            (solver.solution.obj_val - expected).abs() < 1e-7,
            "got {} expected {}",
            solver.solution.obj_val,
            expected
        );
        assert!(solver.solution.r_prim < 1e-8);
        assert!(solver.solution.r_dual < 1e-8);
    }
}

/// Free ORE's combined offset is in dual coordinates, `c = Hs⁻¹ Δs`.
/// Solve for `z + c` on those rows by moving `Aᵀ c` into the primal RHS.
pub(crate) fn shift_ore_rhs<T: FloatT>(
    a: &CscMatrix<T>,
    cones: &CompositeCone<T>,
    offset: &[T],
    rz: &[T],
    x: &mut [T],
    z: &mut [T],
    scratch: &mut [T],
) {
    let mut ranges = cones.free_ore_ranges().peekable();
    if ranges.peek().is_none() {
        return;
    }
    scratch.fill(T::zero());
    for rows in ranges {
        scratch[rows.clone()].copy_from_slice(&offset[rows.clone()]);
        z[rows.clone()].axpby(-T::one(), &rz[rows.clone()], T::zero());
    }
    a.t().gemv(x, scratch, T::one(), T::one());
}

pub(crate) fn unshift_ore_duals<T: FloatT>(cones: &CompositeCone<T>, offset: &[T], z: &mut [T]) {
    for rows in cones.free_ore_ranges() {
        z[rows.clone()].axpby(-T::one(), &offset[rows.clone()], T::one());
    }
}
