#![allow(non_snake_case)]

use super::*;
use crate::algebra::*;
use crate::solver::cones::{CompositeCone, Cone, SupportedCone};
use crate::solver::SupportedConeT;

use crate::solver::sampled::SampledOperator;

// ---------------
// Data type for default problem format
// ---------------

/// Problem data in standard conic program form.
pub struct DefaultProblemData<T> {
    /// The matrix P in the quadratic objective term
    pub P: CscMatrix<T>,
    /// The vector q in the quadratic objective term
    pub q: Vec<T>,
    /// The explicit matrix A in the constraints. For sampled solvers this
    /// holds only the linear component after KKT construction; use
    /// [`Self::materialize_A`] to obtain all coefficients.
    pub A: CscMatrix<T>,
    pub(crate) sampled_matrix_stats: Option<(T, usize)>,
    pub(crate) sampled: Option<std::sync::Arc<SampledOperator<T>>>,
    pub(crate) sampled_input: bool,
    /// Normalize feasibility by the input data alone. Set before solving when
    /// the audit must be independent of the size of the primal and dual
    /// iterates. High-precision sampled and boosted problems already do this.
    pub data_scaled_residuals: bool,
    /// The vector b in the constraints
    pub b: Vec<T>,
    /// Retain the pre-boost original problem data when a Q3 transformation was
    /// used. Stores exact `(A, P, q, b)` for normal matrices (`<= 512 MiB` or
    /// `< 256`-bit precision), and falls back to `(P, q, b)` plus rigorous
    /// backward-rounding error bounds on multi-GB high-precision matrices to
    /// avoid a second multi-GB copy of `A` in RAM without weakening certification.
    pub(crate) boost_input: Option<Box<BoostUnscaledInput<T>>>,
    /// Vector of cones in the problem
    pub cones: Vec<SupportedConeT>,
    /// Number of variables
    pub n: usize,
    /// Number of constraints
    pub m: usize,
    /// Equilibration data for the problem
    pub equilibration: DefaultEquilibrationData<T>,

    // unscaled inf norms of linear terms.  Set to "None"
    // during data updating to allow for multiple updates, and
    // then recalculated during solve if needed
    pub(crate) normq: Option<T>,
    pub(crate) normb: Option<T>,
    /// Unscaled copies of `q` and `b` retained when in-place data updates are
    /// allowed (`!is_presolved() && !is_dropped_zeros()`), so `get_normq()` and
    /// `get_normb()` never reconstruct original norms from rounded scaled data.
    pub(crate) unscaled_q: Option<Vec<T>>,
    pub(crate) unscaled_b: Option<Vec<T>>,
    /// Original uncollapsed input cone layout retained when in-place data
    /// updates are allowed, so `update_b` enforces the exact constructor RHS
    /// policy (rejecting `+inf` on originally singleton SOC/PSD rows).
    pub(crate) orig_cones: Vec<SupportedConeT>,

    pub(crate) presolver: Option<Presolver<T>>,
    pub(crate) dropped_zeros: usize, // number of eliminated structural zeros

    /// Input q, original cones, and original sampled operator for `find_dual_feasible`.
    pub(crate) jump: Option<(
        Vec<T>,
        Vec<SupportedConeT>,
        std::sync::Arc<SampledOperator<T>>,
    )>,
    /// Shared immutable CSR row graph of `A` (lazily built once for residual
    /// products, condensed KKT SpMVs, and cone-block row scans).
    pub(crate) sparse_graph:
        std::sync::OnceLock<std::sync::Arc<crate::algebra::sparse_parallel::SparseGraph>>,
}

#[derive(Debug)]
pub(crate) enum BoostUnscaledInput<T> {
    /// Exact pre-boost original data (`<= 512 MiB` or `< 256`-bit precision).
    Exact(UnscaledInput<T>),
    /// Memory-saving representation for multi-GB `>= 256`-bit boosted matrices:
    /// `A_orig` is reconstructed from `self.A` and `(dinv, einv, soc3_boosts,
    /// lin_shifts)` with rigorous entrywise backward-rounding error bounds.
    Reconstructed {
        P: CscMatrix<T>,
        q: Vec<T>,
        b: Vec<T>,
        lossy_entry: bool,
    },
}

impl<T> BoostUnscaledInput<T> {
    pub(crate) fn q(&self) -> &[T] {
        match self {
            Self::Exact(raw) => &raw.q,
            Self::Reconstructed { q, .. } => q,
        }
    }

    pub(crate) fn q_mut(&mut self) -> &mut Vec<T> {
        match self {
            Self::Exact(raw) => &mut raw.q,
            Self::Reconstructed { q, .. } => q,
        }
    }

    pub(crate) fn b(&self) -> &[T] {
        match self {
            Self::Exact(raw) => &raw.b,
            Self::Reconstructed { b, .. } => b,
        }
    }

    pub(crate) fn b_mut(&mut self) -> &mut Vec<T> {
        match self {
            Self::Exact(raw) => &mut raw.b,
            Self::Reconstructed { b, .. } => b,
        }
    }
}

#[derive(Debug)]
pub(crate) struct UnscaledInput<T> {
    pub(super) A: CscMatrix<T>,
    pub(super) P: CscMatrix<T>,
    pub(super) q: Vec<T>,
    pub(super) b: Vec<T>,
}

impl<T: FloatT> UnscaledInput<T> {
    /// Verify the point in the coordinates of the retained problem data using
    /// exact dot products (`T::dot_slices` superaccumulation for MPFR, Shewchuk
    /// expansions for binary64) and intermediate rounding bounds for `P * x`.
    pub(crate) fn measure_point(
        &self,
        x: &[T],
        s: &[T],
        z: &[T],
        info: &mut DefaultInfo<T>,
    ) -> bool {
        let (zero, one) = (T::zero(), T::one());
        let h = T::min_positive_value();
        let eps = T::epsilon();
        // Keep the same data units used to terminate boosted solves.
        // In particular, recovered z can be many orders larger than q.
        let sp = self.b.norm_inf();
        let sd = self.q.norm_inf();
        if !sp.is_finite() || !sd.is_finite() {
            return false;
        }
        crate::algebra::scratch::with_scratch(|(r, px): &mut (Vec<T>, Vec<T>)| {
            r.clear();
            r.resize(self.b.len(), zero);
            if !gemv_exact_primal(&self.A, x, s, &self.b, r) {
                return false;
            }
            info.res_primal = r.norm() / T::max(one, sp);

            px.clear();
            px.resize(x.len(), zero);
            let quad_err = if self.P.nnz() == 0 {
                zero
            } else {
                if !symv_exact(&self.P, x, px) {
                    return false;
                }
                // Intermediate rounding of `px = RN(P * x)` introduces at most
                // `eps * |px_j| + h` error per component, bounding the error in
                // `x' (P x)` by `sum_j |x_j| * (eps * |px_j| + h)`.
                let mut qerr = zero;
                for (&xj, &pxj) in x.iter().zip(px.iter()) {
                    qerr += xj.abs() * (eps * pxj.abs() + h);
                }
                if !qerr.is_finite() {
                    return false;
                }
                qerr
            };

            r.clear();
            r.resize(x.len(), zero);
            if !gemv_exact_dual(
                &self.A,
                z,
                &self.q,
                if self.P.nnz() == 0 { None } else { Some(px) },
                r,
            ) {
                return false;
            }
            if self.P.nnz() > 0 {
                for (rj, &pxj) in r.iter_mut().zip(px.iter()) {
                    let perr = eps * pxj.abs() + h;
                    if !perr.is_finite() {
                        return false;
                    }
                    *rj = rj.abs() + perr;
                }
            }
            info.res_dual = r.norm() / T::max(one, sd);
            // Evaluate primal objective, dual objective, and objective gap each
            // as a single exact dot accumulation (including `objective_offset`
            // and `x' Px`) so cancellation between `q'x`, `b'z`, `0.5 x'Px`, and
            // `objective_offset` cannot hide a nonzero duality gap.
            let px_opt = (self.P.nnz() > 0).then_some(px.as_slice());
            if !exact_objectives_and_gap(
                &self.q,
                &self.b,
                x,
                z,
                px_opt,
                quad_err,
                info,
            ) {
                return false;
            }
            info.res_primal.is_finite()
                && info.res_dual.is_finite()
                && info.cost_primal.is_finite()
                && info.cost_dual.is_finite()
                && info.gap_abs.is_finite()
                && info.gap_rel.is_finite()
        })
    }
}

impl<T> DefaultProblemData<T>
where
    T: FloatT,
{
    /// Projected equalities retain the full unprojected `UnscaledInput`.
    pub(crate) fn audit_input(&self) -> Option<&UnscaledInput<T>> {
        let (_, input) = self.presolver.as_ref()?.projection.as_ref()?;
        Some(input.as_ref())
    }

    /// Whether final original-coordinate witness verification is required
    /// (either via Q3 boost reconstruction or projected-equality `UnscaledInput`).
    pub(crate) fn has_audit_input(&self) -> bool {
        self.boost_input.is_some() || self.audit_input().is_some()
    }

    /// Verify a point in pre-boost original coordinates.
    ///
    /// - For `BoostUnscaledInput::Exact`, evaluates against the exact retained
    ///   original `(A, P, q, b)`.
    /// - For `BoostUnscaledInput::Reconstructed` (multi-GB `>= 256`-bit matrices),
    ///   reconstructs `A_orig` from `self.A` and adds rigorous entrywise
    ///   backward-rounding error bounds `err_factor * |row_inv[i]| * (|A| |x_scaled|)_i`
    ///   and `err_factor * |dinv[j]| * (|A|^T |z_eff|)_j`, guaranteeing that a
    ///   rounded scaled system can never falsely certify an infeasible point.
    pub(crate) fn measure_boost_input(
        &self,
        x: &[T],
        s: &[T],
        z: &[T],
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
        info: &mut DefaultInfo<T>,
    ) -> bool {
        let Some(input) = self.boost_input.as_deref() else {
            return false;
        };
        let (P, q, b, lossy_entry) = match input {
            BoostUnscaledInput::Exact(raw) => return raw.measure_point(x, s, z, info),
            BoostUnscaledInput::Reconstructed {
                P,
                q,
                b,
                lossy_entry,
            } => (P, q, b, *lossy_entry),
        };
        // Reconstructed mode is strictly reserved for linear-objective (`P == 0`)
        // multi-GB boosted problems; quadratic problems retain exact `UnscaledInput`.
        if lossy_entry || P.nnz() != 0 {
            return false;
        }
        let (zero, one) = (T::zero(), T::one());
        let h = T::min_positive_value();
        // Strict normal-range floor well above MPFR's minimum positive value
        // so round-to-nearest cannot underflow any nonzero factor/product to
        // `min_positive_value` with >u relative error.
        let min_normal = h.scale_pow2(8);
        let sp = b.norm_inf();
        let sd = q.norm_inf();
        if !sp.is_finite() || !sd.is_finite() {
            return false;
        }
        let eq = &self.equilibration;
        if eq.d.iter().any(|&v| !(v.is_finite() && v >= min_normal))
            || eq.dinv.iter().any(|&v| !(v.is_finite() && v >= min_normal))
            || eq.e.iter().any(|&v| !(v.is_finite() && v >= min_normal))
            || eq.einv.iter().any(|&v| !(v.is_finite() && v >= min_normal))
        {
            return false;
        }
        let half = T::from_f64(0.5).unwrap();
        let mut row_inv = eq.einv.clone();
        let mut is_apex = vec![false; self.m];
        for boost in &eq.soc3_boosts {
            let p = boost.shift as i64;
            let ck = one.scale_pow2(2 * p - 1) + half;
            if !(ck.is_finite() && ck >= min_normal) {
                return false;
            }
            let rk = boost.r0 + boost.axis as usize;
            let rj = boost.r0 + (3 - boost.axis) as usize;
            // Synthetic apex row: A_orig[r0, :] == 0 identically.
            row_inv[boost.r0] = zero;
            is_apex[boost.r0] = true;
            row_inv[rk] = eq.einv[rk] / ck;
            row_inv[rj] = eq.einv[rj].scale_pow2(-p);
        }
        for &(r, sh) in &eq.lin_shifts {
            row_inv[r] = eq.einv[r].scale_pow2(-sh);
        }
        for (i, &ri) in row_inv.iter().enumerate() {
            if !ri.is_finite() || (!is_apex[i] && !(ri >= min_normal)) {
                return false;
            }
        }

        // Entrywise backward-rounding factor covering boost `ck`, Ruiz scaling
        // `(e_i * d_j)`, inverse factors, `x * dinv` / `z * row_inv`, and SpMV
        // accumulation rounding (plus rounding in the bound sum itself).
        let err_factor = T::epsilon() * ((64usize.saturating_add(2 * self.n.max(self.m))) as f64).as_T();
        let active_pool = pool
            .as_deref()
            .filter(|p| p.current_num_threads() > 1 && self.A.nnz() >= (1 << 16));
        let graph = if active_pool.is_some() {
            self.shared_sparse_graph_with_pool(active_pool)
        } else {
            None
        };

        crate::algebra::scratch::with_scratch(
            |(r, r_abs, x_scaled, z_eff): &mut (Vec<T>, Vec<T>, Vec<T>, Vec<T>)| {
                x_scaled.clear();
                x_scaled.reserve(x.len());
                for (&xi, &di) in x.iter().zip(&eq.dinv) {
                    let xs = xi * di;
                    if !xs.is_finite() || (xi != zero && xs.abs() < min_normal) {
                        return false;
                    }
                    x_scaled.push(xs);
                }

                r.clear();
                r.resize(self.m, zero);
                r_abs.clear();
                r_abs.resize(self.m, zero);
                let spmv_lossy = std::sync::atomic::AtomicBool::new(false);
                if let (Some(p), Some(g)) = (active_pool, graph.as_deref()) {
                    use rayon::prelude::*;
                    let nzval = &self.A.nzval;
                    p.install(|| {
                        r.par_iter_mut()
                            .zip(r_abs.par_iter_mut())
                            .enumerate()
                            .for_each(|(i, (ri, ra))| {
                                let mut sum = zero;
                                let mut sum_abs = zero;
                                let mut local_lossy = false;
                                for e in g.row_entries(i) {
                                    let a = nzval[e.position as usize];
                                    let xs = x_scaled[e.column as usize];
                                    if a != zero && xs != zero {
                                        let prod = a * xs;
                                        if !prod.is_finite() || prod.abs() < min_normal {
                                            local_lossy = true;
                                        }
                                        sum += prod;
                                        sum_abs += prod.abs();
                                    }
                                }
                                if local_lossy {
                                    spmv_lossy.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                *ri = sum;
                                *ra = sum_abs;
                            });
                    });
                } else {
                    let mut local_lossy = false;
                    for j in 0..self.n {
                        let xs = x_scaled[j];
                        if xs == zero {
                            continue;
                        }
                        for p in self.A.colptr[j]..self.A.colptr[j + 1] {
                            let row = self.A.rowval[p];
                            let a = self.A.nzval[p];
                            if a != zero {
                                let prod = a * xs;
                                if !prod.is_finite() || prod.abs() < min_normal {
                                    local_lossy = true;
                                }
                                r[row] += prod;
                                r_abs[row] += prod.abs();
                            }
                        }
                    }
                    if local_lossy {
                        spmv_lossy.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                if spmv_lossy.load(std::sync::atomic::Ordering::Relaxed) {
                    return false;
                }
                let neg_one = -one;
                let nh = h * ((2 * self.n.max(1)) as f64).as_T();
                for i in 0..self.m {
                    if !r[i].is_finite() || !r_abs[i].is_finite() {
                        return false;
                    }
                    // Compute both the relative bound `err_factor * |row_inv[i]| * r_abs[i]`
                    // and the additive underflow bound `2*n*h * |row_inv[i]|` via
                    // exponent-separated arithmetic so intermediate factors cannot
                    // underflow before multiplying by a large compensating factor.
                    let Some(rel_p) =
                        safe_triple_upper(err_factor, row_inv[i].abs(), r_abs[i], min_normal)
                    else {
                        return false;
                    };
                    let Some(underflow_p) =
                        safe_triple_upper(one, nh, row_inv[i].abs(), min_normal)
                    else {
                        return false;
                    };
                    let err_p = rel_p + underflow_p;
                    if !err_p.is_finite()
                        || (r_abs[i] > zero && row_inv[i] != zero && err_p < min_normal)
                    {
                        return false;
                    }
                    // Exact 3-term accumulation `s[i] + row_inv[i] * r[i] - b[i]`
                    // prevents slack/RHS cancellation from hiding `row_inv[i] * r[i]`.
                    let res_i =
                        exact_dot_slice(&[one, row_inv[i], neg_one], &[s[i], r[i], b[i]]);
                    if !res_i.is_finite() {
                        return false;
                    }
                    r[i] = res_i.abs() + err_p;
                }
                info.res_primal = r.norm() / T::max(one, sp);

                z_eff.clear();
                z_eff.reserve(z.len());
                for (&zi, &ri) in z.iter().zip(&row_inv) {
                    let ze = zi * ri;
                    if !ze.is_finite() || (zi != zero && ri != zero && ze.abs() < min_normal) {
                        return false;
                    }
                    z_eff.push(ze);
                }

                r.resize(x.len(), zero);
                r.fill(zero);
                x_scaled.resize(x.len(), zero);
                r_abs.resize(x.len(), zero);
                if let Some(p) = active_pool {
                    use rayon::prelude::*;
                    let (colptr, rowval, nzval) = (&self.A.colptr, &self.A.rowval, &self.A.nzval);
                    p.install(|| {
                        x_scaled
                            .par_iter_mut()
                            .zip(r_abs.par_iter_mut())
                            .enumerate()
                            .for_each(|(j, (dst, dst_abs))| {
                                let mut sum = zero;
                                let mut sum_abs = zero;
                                let mut local_lossy = false;
                                for idx in colptr[j]..colptr[j + 1] {
                                    let a = nzval[idx];
                                    let ze = z_eff[rowval[idx]];
                                    if a != zero && ze != zero {
                                        let prod = a * ze;
                                        if !prod.is_finite() || prod.abs() < min_normal {
                                            local_lossy = true;
                                        }
                                        sum += prod;
                                        sum_abs += prod.abs();
                                    }
                                }
                                if local_lossy {
                                    spmv_lossy.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                *dst = sum;
                                *dst_abs = sum_abs;
                            });
                    });
                } else {
                    let mut local_lossy = false;
                    for j in 0..x.len() {
                        let mut sum = zero;
                        let mut sum_abs = zero;
                        for idx in self.A.colptr[j]..self.A.colptr[j + 1] {
                            let a = self.A.nzval[idx];
                            let ze = z_eff[self.A.rowval[idx]];
                            if a != zero && ze != zero {
                                let prod = a * ze;
                                if !prod.is_finite() || prod.abs() < min_normal {
                                    local_lossy = true;
                                }
                                sum += prod;
                                sum_abs += prod.abs();
                            }
                        }
                        x_scaled[j] = sum;
                        r_abs[j] = sum_abs;
                    }
                    if local_lossy {
                        spmv_lossy.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                if spmv_lossy.load(std::sync::atomic::Ordering::Relaxed) {
                    return false;
                }
                let mh = h * ((2 * self.m.max(1)) as f64).as_T();
                for j in 0..x.len() {
                    if !x_scaled[j].is_finite() || !r_abs[j].is_finite() {
                        return false;
                    }
                    let Some(rel_d) =
                        safe_triple_upper(err_factor, eq.dinv[j].abs(), r_abs[j], min_normal)
                    else {
                        return false;
                    };
                    let Some(underflow_d) =
                        safe_triple_upper(one, mh, eq.dinv[j].abs(), min_normal)
                    else {
                        return false;
                    };
                    let err_d = rel_d + underflow_d;
                    if !err_d.is_finite() || (r_abs[j] > zero && err_d < min_normal) {
                        return false;
                    }
                    let res_j = exact_dot_slice(&[one, eq.dinv[j]], &[q[j], x_scaled[j]]);
                    if !res_j.is_finite() {
                        return false;
                    }
                    r[j] = res_j.abs() + err_d;
                }
                info.res_dual = r.norm() / T::max(one, sd);
                if !exact_objectives_and_gap(q, b, x, z, None, zero, info) {
                    return false;
                }
                info.res_primal.is_finite()
                    && info.res_dual.is_finite()
                    && info.cost_primal.is_finite()
                    && info.cost_dual.is_finite()
                    && info.gap_abs.is_finite()
                    && info.gap_rel.is_finite()
            },
        )
    }

    /// Checkpoint identity of the internal (presolved, equilibrated) problem.
    pub(crate) fn checkpoint_identity(&self) -> crate::solver::core::checkpoint::Identity {
        self.checkpoint_identity_with_pool(None)
    }

    /// Checkpoint identity using an optional thread pool.
    /// Always hashes the live matrices in parallel (never caching across
    /// potentially mutated public `A`/`P`/`cones` fields).
    pub(crate) fn checkpoint_identity_with_pool(
        &self,
        pool: Option<&rayon::ThreadPool>,
    ) -> crate::solver::core::checkpoint::Identity {
        use crate::solver::core::checkpoint::Identity;
        let (structure, mut values) = self.compute_matrix_identity_prefix(pool);
        values.scalars_parallel(&self.q, pool);
        values.scalars_parallel(&self.b, pool);
        if let Some(op) = &self.sampled {
            for b in op.blocks() {
                values.scalars_parallel(&b.basis, pool);
                values.scalars_parallel(&b.weights, pool);
            }
        }
        Identity {
            structure,
            values: values.finish(),
        }
    }

    /// Lazily build and share the CSR row graph of `A` when indices fit `u32`.
    /// Builds outside `OnceLock` so callers can pass their solver pool without
    /// risking deadlock while still publishing at most one shared graph.
    pub(crate) fn shared_sparse_graph_with_pool(
        &self,
        pool: Option<&rayon::ThreadPool>,
    ) -> Option<std::sync::Arc<crate::algebra::sparse_parallel::SparseGraph>> {
        use crate::algebra::sparse_parallel::SparseGraph;
        if !SparseGraph::fits_u32(&self.A) {
            return None;
        }
        if let Some(g) = self.sparse_graph.get() {
            return Some(std::sync::Arc::clone(g));
        }
        let built = std::sync::Arc::new(SparseGraph::new_with_pool(&self.A, pool));
        Some(std::sync::Arc::clone(
            self.sparse_graph.get_or_init(|| built),
        ))
    }

    /// Authoritative linear constraint CSC matrix: returns `operator.linear()`
    /// when a sampled operator is present (even after `compact_sampled_matrix`
    /// drops the duplicate `self.A`), and `&self.A` otherwise.
    #[inline]
    pub(crate) fn linear_constraint_matrix(&self) -> &CscMatrix<T> {
        self.sampled.as_ref().map_or(&self.A, |op| op.linear())
    }

    fn compute_matrix_identity_prefix(
        &self,
        pool: Option<&rayon::ThreadPool>,
    ) -> (u64, crate::solver::core::checkpoint::Fnv) {
        use crate::solver::core::checkpoint::Fnv;
        let (mut shape, mut values) = (Fnv::new(), Fnv::new());
        shape.words(&[self.n, self.m]);
        for m in [self.linear_constraint_matrix(), &self.P] {
            shape.words_parallel(&m.colptr, pool);
            shape.words_parallel(&m.rowval, pool);
            values.scalars_parallel(&m.nzval, pool);
        }
        for cone in &self.cones {
            let tag = match cone {
                SupportedConeT::ZeroConeT(_) => 0,
                SupportedConeT::NonnegativeConeT(_) => 1,
                SupportedConeT::SecondOrderConeT(_) => 2,
                SupportedConeT::PSDTriangleConeT(_) => 6,
                SupportedConeT::OpRelEntropyConeT(_) => 7,
                SupportedConeT::OpRelEntropyLimitConeT(n, m) => {
                    shape.word(*n as u64);
                    shape.word(*m as u64);
                    8
                }
                SupportedConeT::HermitianOpRelEntropyConeT(_) => 9,
            };
            shape.words(&[tag, cone.nvars()]);
        }
        if let Some(op) = &self.sampled {
            for b in op.blocks() {
                shape.words(&[
                    b.row_start,
                    b.column_start,
                    b.dim,
                    b.basis_rows,
                    b.basis_cols,
                ]);
            }
        }
        (shape.finish(), values)
    }

    /// Create a new `DefaultProblemData` object
    pub fn new(
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT],
        settings: &DefaultSettings<T>,
    ) -> Self {
        Self::new_cow(
            std::borrow::Cow::Borrowed(P),
            std::borrow::Cow::Borrowed(q),
            std::borrow::Cow::Borrowed(A),
            std::borrow::Cow::Borrowed(b),
            cones,
            settings,
            None,
        )
    }

    /// Move already-owned inputs when preprocessing leaves them unchanged.
    pub(crate) fn new_cow(
        P_in: std::borrow::Cow<'_, CscMatrix<T>>,
        q_in: std::borrow::Cow<'_, [T]>,
        A_in: std::borrow::Cow<'_, CscMatrix<T>>,
        b_in: std::borrow::Cow<'_, [T]>,
        cones: &[SupportedConeT],
        settings: &DefaultSettings<T>,
        sampled: Option<&SampledOperator<T>>,
    ) -> Self {
        use std::borrow::Cow;
        let (mut P, mut q, mut A, mut b) = (P_in, q_in, A_in, b_in);
        // The infinity sentinel applies only to input orthant bounds. Delay
        // singleton collapse when it could turn a finite structured-cone RHS
        // into an unbounded orthant row during presolve.
        let infbound: T = crate::get_infinity().as_T();
        let presolve_infbound = (T::one() - T::epsilon() * (10.).as_T()) * infbound;
        let mut rhs = b.iter();
        let preserve_cones = cones.iter().any(|cone| {
            let rows = rhs.by_ref().take(cone.nvars());
            let large = rows.fold(false, |large, &v| large || v > presolve_infbound);
            !matches!(cone, SupportedConeT::NonnegativeConeT(_)) && large
        });
        let input_cones = cones;
        let mut cones = if preserve_cones {
            cones.to_vec()
        } else {
            SupportedConeT::new_collapsed(cones, sampled.is_none())
        };
        if !P.is_triu() {
            P = Cow::Owned(P.to_triu());
        }
        let jump = sampled.filter(|_| settings.find_dual_feasible).map(|op| {
            (
                q.to_vec(),
                input_cones.to_vec(),
                std::sync::Arc::new(op.clone()),
            )
        });

        // Cap only declared orthant bounds, before presolve can create new
        // orthant rows from SOC tails. Finite matrix and equality entries
        // must retain their values, even above the infinity sentinel.
        let mut offset = 0;
        for cone in input_cones {
            let rows = offset..offset + cone.nvars();
            offset = rows.end;
            if matches!(cone, SupportedConeT::NonnegativeConeT(_))
                && b[rows.clone()].iter().any(|&v| v > infbound)
            {
                for v in &mut b.to_mut()[rows] {
                    *v = T::min(*v, infbound);
                }
            }
        }

        // Each stage replaces only what it changes, so borrowed API data is
        // copied at most once.
        let presolver = try_presolver(&P, &q, &A, &b, &cones, settings, sampled);
        if let Some(presolver) = &presolver {
            let (A_new, b_new, cones_new, objective) = presolver.presolve(&P, &q, &A, &b, &cones);
            (A, b, cones) = (Cow::Owned(A_new), Cow::Owned(b_new), cones_new);
            if let Some((P_new, q_new)) = objective {
                (P, q) = (Cow::Owned(P_new), Cow::Owned(q_new));
            }
        }

        if preserve_cones {
            cones = SupportedConeT::new_collapsed(&cones, sampled.is_none());
        }

        // Scaling owns its inputs; borrowed API data is copied only here.
        let (mut P_new, q_new, mut A_new, b_new) = (
            P.into_owned(),
            q.into_owned(),
            A.into_owned(),
            b.into_owned(),
        );
        let cones_new = cones;

        // this ensures m is the *reduced* size m
        let (m, n) = A_new.size();

        // explicitly dropzeros on the copied data, since dropzeros
        // operates in place. Revisit this order of operations
        // once a proper presolver is implemented, since it might
        // be preferable to dropzeros then presolve
        let mut dropped_zeros = 0;
        if settings.input_sparse_dropzeros {
            dropped_zeros += P_new.dropzeros() + A_new.dropzeros();
        }

        let equilibration = DefaultEquilibrationData::<T>::new(n, m);

        let normq = Some(q_new.norm_inf());
        let normb = Some(b_new.norm_inf());
        let (unscaled_q, unscaled_b, orig_cones) = if presolver.is_none() && dropped_zeros == 0 {
            (
                Some(q_new.clone()),
                Some(b_new.clone()),
                input_cones.to_vec(),
            )
        } else {
            (None, None, Vec::new())
        };

        Self {
            P: P_new,
            q: q_new,
            A: A_new,
            sampled_matrix_stats: None,
            sampled: None,
            // install_sampled runs *after* equilibration. A boost on the
            // temporary CSC would be lost when installing its linear rows.
            sampled_input: sampled.is_some(),
            data_scaled_residuals: false,
            b: b_new,
            boost_input: None,
            cones: cones_new,
            n,
            m,
            equilibration,
            normq,
            normb,
            unscaled_q,
            unscaled_b,
            orig_cones,
            dropped_zeros,
            presolver,
            jump,
            sparse_graph: std::sync::OnceLock::new(),
        }
    }

    /// Materialize the equilibrated constraint matrix, including sampled rows.
    /// This may allocate a large matrix; solver products use the factors directly.
    #[allow(non_snake_case)]
    pub fn materialize_A(&self) -> Result<CscMatrix<T>, String> {
        if let Some(operator) = &self.sampled {
            return operator.materialize_checked();
        }
        Ok(self.A.clone())
    }

    pub(crate) fn constraint_norm_inf(&self) -> T {
        self.sampled_matrix_stats
            .map_or_else(|| self.A.nzval.norm_inf(), |s| s.0)
    }

    pub(crate) fn constraint_nnz(&self) -> usize {
        self.sampled_matrix_stats
            .map_or_else(|| self.A.nnz(), |s| s.1)
    }

    pub(crate) fn compact_sampled_matrix(&mut self, drop_linear: bool) {
        if let Some(operator) = &self.sampled {
            // Drop the old `setup_matrix` copy first so peak memory never overlaps
            // two copies of `A_linear`. When the KKT backend is pure sampled
            // condensed (`drop_linear`), `operator.linear()` already serves all
            // residual/KKT/audit reads and `self.A` can stay empty.
            self.A = CscMatrix::zeros((self.m, self.n));
            if !drop_linear {
                self.A = operator.linear().clone();
            }
            self.sparse_graph = std::sync::OnceLock::new();
        }
    }

    pub(crate) fn get_normq(&mut self) -> T {
        if let Some(norm) = self.normq {
            norm
        } else {
            let norm = self
                .unscaled_q
                .as_deref()
                .or_else(|| self.boost_input.as_ref().map(|raw| raw.q()))
                .map_or_else(
                    || {
                        let dinv = &self.equilibration.dinv;
                        let cinv = T::recip(self.equilibration.c);
                        self.q
                            .iter()
                            .zip(dinv.iter())
                            .fold(T::zero(), |acc, (&qi, &di)| {
                                T::max(acc, mul_scaled_3(qi, di, cinv).abs())
                            })
                    },
                    |raw| raw.norm_inf(),
                );
            self.normq = Some(norm);
            norm
        }
    }

    pub(crate) fn get_normb(&mut self) -> T {
        if let Some(norm) = self.normb {
            norm
        } else {
            let norm = self
                .unscaled_b
                .as_deref()
                .or_else(|| self.boost_input.as_ref().map(|raw| raw.b()))
                .map_or_else(
                    || self.equilibration.unscaled_primal_row_norm_inf(&self.b),
                    |raw| raw.norm_inf(),
                );
            self.normb = Some(norm);
            norm
        }
    }

    pub(crate) fn clear_normq(&mut self) {
        self.normq = None;
    }

    pub(crate) fn clear_normb(&mut self) {
        self.normb = None;
    }

    pub(crate) fn install_sampled(
        &mut self,
        mut operator: SampledOperator<T>,
        pool: Option<&rayon::ThreadPool>,
        skip_rematerialize: bool,
        mut omitted: usize,
    ) -> Result<(), SolverError> {
        self.sampled_input = true;
        self.sparse_graph = std::sync::OnceLock::new();
        if let Some(presolver) = &self.presolver {
            let keep = &presolver.reduce_map.as_ref().unwrap().keep_logical;
            debug_assert!(operator.blocks().iter().all(|b| {
                keep[b.row_start..b.row_start + b.row_count()]
                    .iter()
                    .all(|&v| v)
            }));
            let mut prefix = vec![0; keep.len() + 1];
            for (i, &retained) in keep.iter().enumerate() {
                prefix[i + 1] = prefix[i] + usize::from(retained);
            }
            let mut blocks = operator.blocks().to_vec();
            for block in &mut blocks {
                block.row_start = prefix[block.row_start];
            }
            let mut linear = operator.linear().select_rows(keep);
            if let Some(keep) = &presolver.keep_columns {
                let mut prefix = vec![0; keep.len() + 1];
                for (i, &retained) in keep.iter().enumerate() {
                    prefix[i + 1] = prefix[i] + usize::from(retained);
                }
                for block in &mut blocks {
                    debug_assert!(keep
                        [block.column_start..block.column_start + block.column_count()]
                        .iter()
                        .all(|&v| v));
                    block.column_start = prefix[block.column_start];
                }
                linear = super::presolver::select_columns(&linear, keep);
            }
            operator = SampledOperator::new(linear, blocks)
                .expect("presolve retains complete sampled blocks");
        }
        // Every sampled block covers one complete PSD cone, and Ruiz
        // equilibration fills each PSD cone with its uniform block maximum
        // on every iteration (and leaves identity scaling when disabled).
        let (d, e) = (&self.equilibration.d, &self.equilibration.e);
        debug_assert!(operator.blocks().iter().all(|b| {
            let sigma = e[b.row_start];
            e[b.row_start..b.row_start + b.row_count()]
                .iter()
                .all(|&v| v == sigma)
        }));
        let peak = operator
            .scale_checked_with(d, e, |linear| {
                lrscale_pooled(linear, e, Some(d), pool).1
            })
            .map_err(|msg| SolverError::SampledInput(msg.to_string()))?;
        // The condensed sampled solver only needs PSD column incidence.
        // Other forms must see real coefficients, including after rescaling.
        if !skip_rematerialize {
            self.A = CscMatrix::zeros((0, 0));
            self.A = operator.materialize_pooled(pool);
            omitted = 0;
            self.sampled_matrix_stats = Some((self.A.nzval.norm_inf(), self.A.nnz() + omitted));
        } else {
            self.sampled_matrix_stats = Some((peak, self.A.nnz() + omitted));
        }
        self.sampled = Some(std::sync::Arc::new(operator));
        Ok(())
    }

    // data updating not supported following presolve reduction
    pub(crate) fn is_presolved(&self) -> bool {
        self.presolver.is_some()
    }

    // data updating not supported if structural zeros
    // have been eliminated
    pub(crate) fn is_dropped_zeros(&self) -> bool {
        self.dropped_zeros != 0
    }
}

/// [`ProblemData::unit_start_tau`] from the largest column scale `dmax` this
/// process holds: replicated ranks and column owners agree on the global one.
pub(crate) fn unit_start_tau<T: FloatT>(dmax: T) -> T {
    let global = crate::mpi::max_all_f64(dmax.to_f64().unwrap_or(f64::INFINITY));
    let dmax = if global.is_finite() {
        T::from_f64(global).unwrap()
    } else {
        dmax
    };
    T::min(T::one(), T::recip(dmax))
}

impl<T> DefaultProblemData<T>
where
    T: FloatT,
{
    /// `min(1, 1/max(d))`: the largest column equilibration scale. A column
    /// scaled up by `d` carries data `d` times below the unit start, and
    /// the slacks balancing it reach that scale (Λ27: max d 7.5e27, final
    /// τ 5.5e-29; Λ19 6.1e25; ising11 2.2). Overshooting the solution scale
    /// costs about one iteration per decade, undershooting about ten.
    pub(crate) fn unit_start_tau(&self, disc_gap: Option<T>) -> T {
        let unit = unit_start_tau(self.equilibration.d.iter().copied().fold(T::one(), T::max));
        // A rejected primal KKT start still sees the same boosted rows.
        // Keep any smaller scale already required by equilibration.
        disc_gap
            .and_then(|gap| self.disc_start_tau(gap))
            .map_or(unit, |disc| unit.min(disc))
    }

    /// A Lorentz boost can make the KKT start look balanced even when a
    /// light-cone coordinate in the original disc was below working epsilon.
    pub(crate) fn has_wide_disc_boost(&self) -> bool {
        T::IS_MPFR
            && self.P.nnz() == 0
            && self
                .equilibration
                .soc3_boosts
                .iter()
                .any(|b| 2 * i64::from(b.shift) >= T::precision_bits() as i64)
            && self
                .cones
                .iter()
                .all(|k| matches!(k, SupportedConeT::SecondOrderConeT(3)))
    }

    /// Give the primal start headroom, keeping at least 3/4 of the bits.
    pub(crate) fn disc_start_tau(&self, gap: T) -> Option<T> {
        if !self.has_wide_disc_boost() || !(gap > T::zero() && gap < T::one()) {
            return None;
        }
        let bits = T::precision_bits() as i64;
        let (_, e) = gap.frexp_f64()?;
        Some(T::one().scale_pow2((e - 1).max(-bits / 4)))
    }

    #[cfg(test)]
    pub(crate) fn equilibrate(&mut self, cones: &CompositeCone<T>, settings: &DefaultSettings<T>) {
        self.equilibrate_with_sampled(cones, settings, None);
    }

    pub(crate) fn equilibrate_with_sampled(
        &mut self,
        cones: &CompositeCone<T>,
        settings: &DefaultSettings<T>,
        sampled_op: Option<&crate::solver::SampledOperator<T>>,
    ) {
        let data = self;

        // if equilibration is disabled, just return.  Note that
        // the default equilibration structure initializes with
        // identity scaling already.
        if !settings.equilibrate_enable {
            return;
        }
        data.sparse_graph = std::sync::OnceLock::new();

        let pool = cones.thread_pool();
        let _vpool = crate::algebra::VectorPoolGuard::install(pool.clone());

        // Exact power-of-two SO^+(1,1) Lorentz boost for light-cone-aligned
        // unitarity Q_3 cones (e.g. partial-wave unitarity discs with tiny
        // high-spin cross sections). Applied before Ruiz so `E` and `L` commute.
        let mut seed_norms = data.apply_soc3_lorentz_boosts(cones, pool.as_deref());

        let equil = &mut data.equilibration;
        // references to scaling matrices from workspace
        let (d, e) = (&mut equil.d, &mut equil.e);

        // use the inverse scalings as work vectors
        let dwork = &mut equil.dinv;
        let ework = &mut equil.einv;

        // references to problem data
        // note that P may be triu, but it shouldn't matter
        let (P, A, q, b) = (&mut data.P, &mut data.A, &mut data.q, &mut data.b);

        let scale_min = settings.equilibrate_min_scaling;
        let scale_max = settings.equilibrate_max_scaling;
        let early_lo = T::from_f64(0.99).unwrap();
        let early_hi = T::from_f64(1.01).unwrap();
        let early_exit_enabled = A.nnz() >= (1 << 16);

        // Collapse rows of scalar-scaled cones (PSD, SOC, ORE, ...) onto one
        // shared slot per cone during Ruiz row-norm scans: each iteration
        // replaces every such cone's `ework[rng]` with its block max, so
        // per-slot tracking is bitwise identical while shrinking `m` from
        // millions of rows to a few thousand L2-resident slots (avoiding
        // hundreds of striped Rayon passes on wide MPFR problems).
        let slot_plan: Option<(Vec<u32>, usize, Vec<(usize, std::ops::Range<usize>, bool)>)> =
            if pool.as_deref().is_some_and(|p| p.current_num_threads() > 1)
                && A.nnz() >= (1 << 16)
                && A.m > 0
            {
                let mut next_slot = 0usize;
                let mut slot_cones = Vec::with_capacity(cones.len());
                for (cone, rng) in izip!(cones.iter(), &cones.rng_cones) {
                    if matches!(
                        cone,
                        SupportedCone::ZeroCone(_) | SupportedCone::NonnegativeCone(_)
                    ) {
                        slot_cones.push((next_slot, rng.clone(), false));
                        next_slot += rng.len();
                    } else if !rng.is_empty() {
                        slot_cones.push((next_slot, rng.clone(), true));
                        next_slot += 1;
                    }
                }
                let workers = pool.as_deref().unwrap().current_num_threads().min(A.n.max(1));
                let elem_bytes = std::mem::size_of::<T>() + std::mem::size_of::<Mag>();
                let slot_budget = if workers > 8 { 256usize << 20 } else { 64usize << 20 };
                let fits_single_pass = next_slot > 0
                    && next_slot < A.m
                    && next_slot <= u32::MAX as usize
                    && workers
                        .saturating_mul(next_slot)
                        .saturating_mul(elem_bytes)
                        <= slot_budget;
                if fits_single_pass {
                    let mut row_slots = vec![0u32; A.m];
                    for &(s0, ref rng, uniform) in &slot_cones {
                        if uniform {
                            row_slots[rng.clone()].fill(s0 as u32);
                        } else {
                            for (off, r) in rng.clone().enumerate() {
                                row_slots[r] = (s0 + off) as u32;
                            }
                        }
                    }
                    Some((row_slots, next_slot, slot_cones))
                } else {
                    None
                }
            } else {
                None
            };
        let mut slot_work = slot_plan
            .as_ref()
            .map(|&(_, n_slots, _)| vec![T::zero(); n_slots]);
        let mut slot_e_buf = slot_plan.as_ref().map(|&(_, n_slots, ref slot_cones)| {
            let mut se = vec![T::one(); n_slots];
            for &(s0, ref rng, uniform) in slot_cones {
                if uniform {
                    se[s0] = e[rng.start];
                } else {
                    se[s0..s0 + rng.len()].copy_from_slice(&e[rng.clone()]);
                }
            }
            se
        });

        // Virtual read-only Ruiz loop: keep `A` and `P` untouched while
        // accumulating `(d, e, c)` across passes, then apply a single final
        // scaling pass (eliminating 9/10 write passes over multi-GB `A`).
        // When `slot_plan` is active, keep row updates (`rsqrt`, clipping,
        // `hadamard`, convergence check) in compact cone-slot coordinates and
        // expand `slot_e -> e` once after the loop.
        for iter in 0..settings.equilibrate_max_iter {
            let using_slots = slot_plan.is_some();
            if let Some((row_slots, n_slots, slot_cones)) = slot_plan.as_ref() {
                let swork = slot_work.as_mut().unwrap();
                let se = slot_e_buf.as_mut().unwrap();
                if let Some((sd, seed_e)) = seed_norms.take() {
                    dwork.copy_from_slice(&sd);
                    for &(s0, ref rng, uniform) in slot_cones {
                        if uniform {
                            swork[s0] = seed_e[rng.clone()].norm_inf();
                        } else {
                            swork[s0..s0 + rng.len()].copy_from_slice(&seed_e[rng.clone()]);
                        }
                    }
                } else if iter == 0 {
                    kkt_col_norms_pooled_slotted(
                        P,
                        A,
                        row_slots,
                        *n_slots,
                        dwork,
                        swork,
                        pool.as_deref().unwrap(),
                    );
                } else {
                    kkt_col_norms_pooled_scaled_slotted(
                        P,
                        A,
                        row_slots,
                        *n_slots,
                        d,
                        se,
                        equil.c,
                        dwork,
                        swork,
                        pool.as_deref().unwrap(),
                    );
                }
            } else if let Some((sd, se)) = seed_norms.take() {
                dwork.copy_from_slice(&sd);
                ework.copy_from_slice(&se);
            } else if iter == 0 {
                kkt_col_norms_pooled(P, A, dwork, ework, pool.as_deref());
            } else {
                kkt_col_norms_pooled_scaled(
                    P,
                    A,
                    d,
                    e,
                    equil.c,
                    dwork,
                    ework,
                    pool.as_deref(),
                );
            }

            // Scalar-scaled cones (SOC, PSD, ORE) cannot
            // use elementwise row scaling: scaling rows independently and
            // averaging afterwards lets a tiny row blow up O(1) rows in the
            // same cone to O(scale_max). Using the cone block's infinity norm
            // inside Ruiz keeps all rows <= O(1) and equilibrates `d` against
            // the true cone scaling.
            if !using_slots {
                for (cone, rng) in izip!(cones.iter(), &cones.rng_cones) {
                    if !matches!(
                        cone,
                        SupportedCone::ZeroCone(_) | SupportedCone::NonnegativeCone(_)
                    ) {
                        let block_max = ework[rng.clone()].norm_inf();
                        ework[rng.clone()].fill(block_max);
                    }
                }
            }

            let (rw, rcur): (&mut [T], &mut [T]) = if using_slots {
                (
                    slot_work.as_mut().unwrap().as_mut_slice(),
                    slot_e_buf.as_mut().unwrap().as_mut_slice(),
                )
            } else {
                (ework.as_mut_slice(), e.as_mut_slice())
            };

            //zero rows or columns should not get scaled
            dwork.scalarop(|x| if x == T::zero() { T::one() } else { x });
            rw.scalarop(|x| if x == T::zero() { T::one() } else { x });

            dwork.rsqrt();
            rw.rsqrt();

            // bound the cumulative scaling
            let bound = |w: &mut [T], s: &[T]| {
                for (w, &s) in izip!(w.iter_mut(), s.iter()) {
                    *w = T::clip(w, scale_min / s, scale_max / s);
                }
            };
            match pool.as_deref() {
                Some(p) if rw.len() >= POOLED_RUIZ_MIN || dwork.len() >= POOLED_RUIZ_MIN => p
                    .install(|| {
                        use rayon::prelude::*;
                        rayon::join(
                            || {
                                dwork
                                    .par_chunks_mut(RUIZ_CHUNK)
                                    .zip(d.par_chunks(RUIZ_CHUNK))
                                    .for_each(|(w, s)| bound(w, s))
                            },
                            || {
                                rw.par_chunks_mut(RUIZ_CHUNK)
                                    .zip(rcur.par_chunks(RUIZ_CHUNK))
                                    .for_each(|(w, s)| bound(w, s))
                            },
                        );
                    }),
                _ => {
                    bound(dwork, d);
                    bound(rw, rcur);
                }
            }

            d.hadamard(dwork);
            rcur.hadamard(rw);

            // Capture column-scale convergence BEFORE `p_col_norms_sym_scaled`
            // reuses `dwork` as scratch for the cost-scaling norms.
            let d_converged = early_exit_enabled
                && iter >= 1
                && dwork.iter().all(|&v| v >= early_lo && v <= early_hi);

            // Virtual cost scaling for (c * D * P * D, c * D * q).
            let mut ctmp = T::one();
            let mean_col_norm_P = if P.nnz() == 0 {
                T::zero()
            } else {
                p_col_norms_sym_scaled(P, d, equil.c, dwork);
                dwork.mean()
            };
            if mean_col_norm_P != T::zero() {
                let mut inf_norm_q = T::zero();
                for (&qi, &di) in q.iter().zip(d.iter()) {
                    let v = mul_scaled_3(qi, di, equil.c).abs();
                    if v > inf_norm_q {
                        inf_norm_q = v;
                    }
                }
                if inf_norm_q != T::zero() {
                    let scale_cost = T::max(inf_norm_q, mean_col_norm_P);
                    let raw_c = T::recip(scale_cost);
                    ctmp = T::clip(&raw_c, scale_min / equil.c, scale_max / equil.c);
                    equil.c *= ctmp;
                }
            }

            if d_converged
                && ctmp >= early_lo
                && ctmp <= early_hi
                && rw.iter().all(|&v| v >= early_lo && v <= early_hi)
            {
                break;
            }
        } //end Ruiz scaling loop

        if let Some((_, _, ref slot_cones)) = slot_plan {
            let se = slot_e_buf.as_ref().unwrap();
            for &(s0, ref rng, uniform) in slot_cones {
                if uniform {
                    e[rng.clone()].fill(se[s0]);
                } else {
                    e[rng.clone()].copy_from_slice(&se[s0..s0 + rng.len()]);
                }
            }
        }

        // Fix scalings in cones for which elementwise scaling can't be applied
        // BEFORE the single final matrix scaling pass so `A` is written once.
        let rectified = cones.rectify_equilibration(ework, e);
        if rectified {
            e.hadamard(ework);
        }

        // Before mutating `(P, A, q, b)` in place, guard against Ruiz scaling
        // silently zeroing out or overflowing any finite nonzero coefficient
        // (including MPFR `min_positive_value` entries and sampled operator
        // coefficients when maxima-only setup hides smaller sampled entries).
        // If destructive, keep unscaled matrices and reset scaling to identity.
        let sampled_lossy = sampled_op.is_some_and(|op| {
            let (keep_rows, row_prefix, keep_cols, col_prefix) =
                if let Some(presolver) = &data.presolver {
                    let kr = presolver.reduce_map.as_ref().map(|m| m.keep_logical.as_slice());
                    let rp = kr.map(|keep| {
                        let mut p = vec![0usize; keep.len() + 1];
                        for (i, &ret) in keep.iter().enumerate() {
                            p[i + 1] = p[i] + usize::from(ret);
                        }
                        p
                    });
                    let kc = presolver.keep_columns.as_deref();
                    let cp = kc.map(|keep| {
                        let mut p = vec![0usize; keep.len() + 1];
                        for (i, &ret) in keep.iter().enumerate() {
                            p[i + 1] = p[i] + usize::from(ret);
                        }
                        p
                    });
                    (kr, rp, kc, cp)
                } else {
                    (None, None, None, None)
                };
            op.would_lose_under_scaling(
                d,
                e,
                keep_rows,
                row_prefix.as_deref(),
                keep_cols,
                col_prefix.as_deref(),
                pool.as_deref(),
            )
        });
        if sampled_lossy || would_lose_nonzero(P, A, q, b, d, e, equil.c, pool.as_deref()) {
            d.fill(T::one());
            e.fill(T::one());
            equil.dinv.fill(T::one());
            equil.einv.fill(T::one());
            equil.c = T::one();
            return;
        }

        // Single final in-place scaling pass over `(P, A, q, b)` applying
        // `(d, e, c)` together so finite `c * d_i * q_i` / `c * d_i * P_ij * d_j`
        // cannot overflow on an intermediate unscaled `d_i * q_i`.
        let ruiz_lossy = scale_data(P, A, q, b, Some(d), e, equil.c, pool.as_deref());

        // update the inverse scaling data
        equil.dinv.scalarop_from(T::recip, d);
        if !rectified {
            if let Some((_, _, ref slot_cones)) = slot_plan {
                let se = slot_e_buf.as_ref().unwrap();
                for &(s0, ref rng, uniform) in slot_cones {
                    if uniform {
                        equil.einv[rng.clone()].fill(T::recip(se[s0]));
                    } else {
                        equil.einv[rng.clone()].scalarop_from(T::recip, &se[s0..s0 + rng.len()]);
                    }
                }
            } else {
                equil.einv.scalarop_from(T::recip, e);
            }
        } else {
            equil.einv.scalarop_from(T::recip, e);
        }

        if ruiz_lossy {
            if let Some(BoostUnscaledInput::Reconstructed { lossy_entry, .. }) =
                data.boost_input.as_deref_mut()
            {
                *lossy_entry = true;
            }
        }
    }

    /// Detect light-cone-aligned `Q_3` cones whose apex row is constant
    /// (`A[r0, :] == 0`, `b[r0] > 0`, `b[r0 + axis] == ±b[r0]`, `b[r0 + other] == 0`)
    /// with tiny spatial row norm `‖A[r0+1..r0+3, :]‖_∞ ≪ b[r0]`, and apply an
    /// power-of-two Lorentz boost `L` (`g = 2^(2p)`) to `(A, b)`.
    /// This balances `s_0 ± s_axis` at the working precision and keeps
    /// `A[r0, :]` proportional to `A[r0 + axis, :]` for automatic 2-row compression.
    /// Returns `(dwork, row_max)` when `A` was scanned and no boosts were needed,
    /// so `equilibrate()` can reuse pass-0 norms without rescanning `A`.
    fn apply_soc3_lorentz_boosts(
        &mut self,
        cones: &CompositeCone<T>,
        pool: Option<&rayon::ThreadPool>,
    ) -> Option<(Vec<T>, Vec<T>)> {
        if !T::IS_MPFR
            || self.sampled_input
            || std::env::var("SDPX_SOC3_AUTO_BOOST").as_deref() == Ok("0")
        {
            return None;
        }
        // Pre-filter candidate `Q_3` cones by light-cone `b` before scanning `A`.
        let has_candidate = cones.iter().zip(&cones.rng_cones).any(|(cone, rng)| {
            if !matches!(cone, SupportedCone::SecondOrderCone(_)) || rng.len() != 3 {
                return false;
            }
            let r0 = rng.start;
            let b0 = self.b[r0];
            if !(b0 > T::zero()) {
                return false;
            }
            let (b1, b2) = (self.b[r0 + 1], self.b[r0 + 2]);
            (b2.is_zero() && b1.abs() == b0) || (b1.is_zero() && b2.abs() == b0)
        });
        if !has_candidate {
            return None;
        }
        // No artificial boost cap below working precision: for ultra-small discs
        // (`2p > prec_bits`, where `v < 2^(-prec_bits)`), `(g ± 1)/2` rounds to
        // `g/2`, matching rotated-cone / `scone` evaluation `v(2 - v) - u^2 = 2v - u^2`
        // to within `v^2 < 2^(-2*prec_bits)` while keeping full O(1) conditioning.
        let mut dwork = vec![T::zero(); self.n];
        let mut row_max = vec![T::zero(); self.m];
        kkt_col_norms_pooled(&self.P, &self.A, &mut dwork, &mut row_max, pool);

        let mut boosts: Vec<Soc3Boost> = Vec::new();
        for (cone, rng) in cones.iter().zip(&cones.rng_cones) {
            if !matches!(cone, SupportedCone::SecondOrderCone(_)) || rng.len() != 3 {
                continue;
            }
            let r0 = rng.start;
            let b0 = self.b[r0];
            if !row_max[r0].is_zero() || !(b0 > T::zero()) {
                continue;
            }
            let b1 = self.b[r0 + 1];
            let b2 = self.b[r0 + 2];
            let axis = if b2.is_zero() && b1.abs() == b0 {
                1u8
            } else if b1.is_zero() && b2.abs() == b0 {
                2u8
            } else {
                continue;
            };
            let rk = r0 + axis as usize;
            let rj = r0 + (3 - axis) as usize;
            let (m_axis, m_other) = (row_max[rk], row_max[rj]);
            if !(m_axis > T::zero() || m_other > T::zero()) {
                continue;
            }
            // Under L(p), the aligned spatial row `rk` scales by ~(2^(2p-1)) while
            // the transverse row `rj` scales by 2^p. Bound `p` independently on each
            // nonzero spatial row so parabolic near-threshold discs (`m_axis ~ eps^2`,
            // `m_other ~ eps`) boost both rows to O(b0) without over-boosting `rj`.
            let p_axis = if m_axis > T::zero() {
                let Some((_, exp2)) = (m_axis / b0).frexp_f64() else {
                    continue;
                };
                ((-exp2) / 2).max(0)
            } else {
                i64::MAX
            };
            let p_other = if m_other > T::zero() {
                let Some((_, exp2)) = (m_other / b0).frexp_f64() else {
                    continue;
                };
                (-exp2).max(0)
            } else {
                i64::MAX
            };
            let p_raw = p_axis.min(p_other);
            if p_raw < 2 || p_raw == i64::MAX {
                continue;
            }
            let shift = p_raw.clamp(0, 1024) as u32;
            let sign_pos = self.b[r0 + axis as usize] > T::zero();
            boosts.push(Soc3Boost {
                r0,
                axis,
                sign_pos,
                shift,
            });
        }
        if boosts.is_empty() {
            return Some((dwork, row_max));
        }

        // Companion exact power-of-two normalization for homogeneous (`b[r] == 0`)
        // `NonnegativeCone` rows so extreme high-spin linear inequalities match O(1)
        // boosted `Q_3` rows without hitting Ruiz's `equilibrate_max_scaling` cap.
        let mut lin_shifts: Vec<(usize, i64)> = Vec::new();
        let mut row_lin_shift = vec![0i64; self.m];
        for (cone, rng) in cones.iter().zip(&cones.rng_cones) {
            if !matches!(cone, SupportedCone::NonnegativeCone(_)) {
                continue;
            }
            for r in rng.clone() {
                if self.b[r].is_zero() && row_max[r] > T::zero() {
                    if let Some((_, exp2)) = row_max[r].frexp_f64() {
                        if exp2 <= -8 || exp2 >= 8 {
                            let sh = -exp2;
                            lin_shifts.push((r, sh));
                            row_lin_shift[r] = sh;
                        }
                    }
                }
            }
        }

        // Guard pre-Ruiz companion row shifts against zeroing out, overflowing,
        // or rounding any finite nonzero entry of `A` (require an exact
        // lossless power-of-two round trip `s.scale_pow2(-sh) == val`).
        if !lin_shifts.is_empty() {
            for (&r, &val) in self.A.rowval.iter().zip(self.A.nzval.iter()) {
                let sh = row_lin_shift[r];
                if sh != 0 && !val.is_zero() && val.is_finite() {
                    let s = val.scale_pow2(sh);
                    if s.is_zero() || !s.is_finite() || s.scale_pow2(-sh) != val {
                        row_lin_shift[r] = 0;
                    }
                }
            }
            lin_shifts.retain(|&(r, _)| row_lin_shift[r] != 0);
        }

        // Map spatial rows of boosted cones to `(boost_idx, is_axis)` and rebuild `A`
        // column-by-column in parallel while preserving strictly sorted row indices.
        const NONE: usize = usize::MAX;
        let mut row_to_boost = vec![NONE; self.m];
        for (idx, boost) in boosts.iter().enumerate() {
            row_to_boost[boost.r0 + 1] = idx;
            row_to_boost[boost.r0 + 2] = idx;
        }
        let half = T::from_f64(0.5).unwrap();
        let coeffs: Vec<(T, T, T)> = boosts
            .iter()
            .map(|boost| {
                let g = T::one().scale_pow2(2 * i64::from(boost.shift));
                let half_gp = (g + T::one()) * half;
                let half_gm = (g - T::one()) * half;
                let s = T::one().scale_pow2(i64::from(boost.shift));
                let c0 = if boost.sign_pos { -half_gm } else { half_gm };
                (c0, half_gp, s)
            })
            .collect();
        // Verify no SOC3 boost overflows any finite nonzero coefficient of `A`.
        let mut keep_boost = vec![true; boosts.len()];
        for (&r, &val) in self.A.rowval.iter().zip(self.A.nzval.iter()) {
            let idx = row_to_boost[r];
            if idx != NONE && keep_boost[idx] && !val.is_zero() && val.is_finite() {
                let boost = &boosts[idx];
                let (c0, ck, cj) = coeffs[idx];
                let bad = if r == boost.r0 + boost.axis as usize {
                    !(c0 * val).is_finite()
                        || (c0 * val).is_zero()
                        || !(ck * val).is_finite()
                        || (ck * val).is_zero()
                } else {
                    !(cj * val).is_finite() || (cj * val).is_zero()
                };
                if bad {
                    keep_boost[idx] = false;
                }
            }
        }
        if keep_boost.iter().any(|&k| !k) {
            let mut next_boosts = Vec::with_capacity(boosts.len());
            for (b, keep) in boosts.into_iter().zip(keep_boost) {
                if keep {
                    next_boosts.push(b);
                }
            }
            boosts = next_boosts;
            if boosts.is_empty() {
                return Some((dwork, row_max));
            }
            row_to_boost.fill(NONE);
            for (idx, boost) in boosts.iter().enumerate() {
                row_to_boost[boost.r0 + 1] = idx;
                row_to_boost[boost.r0 + 2] = idx;
            }
        }
        let coeffs: Vec<(T, T, T)> = boosts
            .iter()
            .map(|boost| {
                let p = boost.shift as i64;
                let half_g = T::one().scale_pow2(2 * p - 1);
                let c0 = if boost.sign_pos {
                    -(half_g - half)
                } else {
                    half_g - half
                };
                let ck = half_g + half;
                let cj = T::one().scale_pow2(p);
                (c0, ck, cj)
            })
            .collect();

        let (m, n) = self.A.size();
        let (colptr, rowval, nzval) = (&self.A.colptr, &self.A.rowval, &self.A.nzval);
        // The axial coefficient creates an apex entry. In sorted CSC it
        // follows the apex (possibly stored as zero) by at most two slots.
        // Place it before the transverse entry when the axis is 2.
        let apex = |p: usize, first: usize, boost: &Soc3Boost| {
            let back = usize::from(boost.axis == 2 && p > first && rowval[p - 1] == boost.r0 + 1);
            let stored = p - back > first && rowval[p - back - 1] == boost.r0;
            (back, stored)
        };
        let col_counts: Vec<usize> = if let Some(p) =
            pool.filter(|p| p.current_num_threads() > 1 && n >= 64 && self.A.nnz() >= (1 << 16))
        {
            use rayon::prelude::*;
            p.install(|| {
                (0..n)
                    .into_par_iter()
                    .map(|j| {
                        let first = colptr[j];
                        let mut c = colptr[j + 1] - first;
                        for idx in first..colptr[j + 1] {
                            let row = rowval[idx];
                            if let Some(boost) = boosts.get(row_to_boost[row]) {
                                if row == boost.r0 + boost.axis as usize
                                    && !apex(idx, first, boost).1
                                {
                                    c += 1;
                                }
                            }
                        }
                        c
                    })
                    .collect()
            })
        } else {
            (0..n)
                .map(|j| {
                    let first = colptr[j];
                    let mut c = colptr[j + 1] - first;
                    for idx in first..colptr[j + 1] {
                        let row = rowval[idx];
                        if let Some(boost) = boosts.get(row_to_boost[row]) {
                            if row == boost.r0 + boost.axis as usize && !apex(idx, first, boost).1 {
                                c += 1;
                            }
                        }
                    }
                    c
                })
                .collect()
        };
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut nnz = 0;
        for c in col_counts {
            nnz += c;
            offsets.push(nnz);
        }
        let mut rows = vec![0; nnz];
        let mut values = vec![T::zero(); nnz];
        let min_normal = T::min_positive_value().scale_pow2(8);
        let boost_lossy = std::sync::atomic::AtomicBool::new(false);
        let fill = |(start, end, rows, values): (usize, usize, &mut [usize], &mut [T])| {
            let mut out = 0;
            let mut local_lossy = false;
            for j in start..end {
                let first = colptr[j];
                for p in first..colptr[j + 1] {
                    let (row, val) = (rowval[p], nzval[p]);
                    let idx = row_to_boost[row];
                    let value = if idx == NONE {
                        let sh = row_lin_shift[row];
                        if sh == 0 {
                            val
                        } else {
                            val.scale_pow2(sh)
                        }
                    } else {
                        let boost = &boosts[idx];
                        let (c0, ck, cj) = coeffs[idx];
                        if row == boost.r0 + boost.axis as usize {
                            let (back, stored) = apex(p, first, boost);
                            let at = out - back;
                            let apex_val = c0 * val;
                            if val != T::zero()
                                && (!apex_val.is_finite() || apex_val.abs() < min_normal)
                            {
                                local_lossy = true;
                            }
                            if stored {
                                values[at - 1] = apex_val;
                            } else {
                                if back != 0 {
                                    rows[out] = rows[at];
                                    values[out] = values[at];
                                }
                                rows[at] = boost.r0;
                                values[at] = apex_val;
                                out += 1;
                            }
                            ck * val
                        } else {
                            cj * val
                        }
                    };
                    if val != T::zero() && (!value.is_finite() || value.abs() < min_normal) {
                        local_lossy = true;
                    }
                    rows[out] = row;
                    values[out] = value;
                    out += 1;
                }
            }
            if local_lossy {
                boost_lossy.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            debug_assert_eq!(out, rows.len());
        };
        // Disjoint contiguous column ranges. No per-column buffers or
        // concatenation pass. Avoid waking the pool for small matrices.
        if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1 && n >= 8 && nnz >= 8192) {
            use rayon::prelude::*;
            let width = n.div_ceil((2 * pool.current_num_threads()).min(nnz / 4096));
            let mut jobs = Vec::with_capacity(n.div_ceil(width));
            let (mut r, mut v) = (&mut rows[..], &mut values[..]);
            for start in (0..n).step_by(width) {
                let end = (start + width).min(n);
                let count = offsets[end] - offsets[start];
                let (r0, r1) = r.split_at_mut(count);
                let (v0, v1) = v.split_at_mut(count);
                jobs.push((start, end, r0, v0));
                (r, v) = (r1, v1);
            }
            pool.install(|| jobs.into_par_iter().for_each(fill));
        } else {
            fill((0, n, &mut rows, &mut values));
        }
        // L b = b on every selected block and b = 0 on shifted orthant rows.
        // Retain exact original `A` whenever it fits within 512 MiB or when
        // precision is below 256 bits; for multi-GB `>= 256`-bit matrices, drop
        // the old CSC immediately and use rigorous backward-rounding error
        // bounds during final audit.
        let boosted = CscMatrix::new(m, n, offsets, rows, values);
        let retain_exact = self.P.nnz() > 0
            || self.A.nnz().saturating_mul(std::mem::size_of::<T>()) <= (512usize << 20)
            || T::precision_bits() < 256;
        let orig_a = std::mem::replace(&mut self.A, boosted);
        self.boost_input = Some(Box::new(if retain_exact {
            BoostUnscaledInput::Exact(UnscaledInput {
                A: orig_a,
                P: self.P.clone(),
                q: self.q.clone(),
                b: self.b.clone(),
            })
        } else {
            drop(orig_a);
            BoostUnscaledInput::Reconstructed {
                P: self.P.clone(),
                q: self.q.clone(),
                b: self.b.clone(),
                lossy_entry: boost_lossy.load(std::sync::atomic::Ordering::Relaxed),
            }
        }));
        self.equilibration.soc3_boosts = boosts;
        self.equilibration.lin_shifts = lin_shifts;
        None
    }
}

// ---------------
// utilities
// ---------------

fn kkt_col_norms<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    norm_LHS: &mut [T],
    norm_RHS: &mut [T],
) {
    P.col_norms_sym(norm_LHS); // P can be triu
    A.col_norms_no_reset(norm_LHS); // incrementally from P norms
    A.row_norms(norm_RHS); // same as column norms of A'
}

/// Rows from which the Ruiz norm and bound passes run on the pool (mixed
/// Λ27/1024, 544k rows and 61M entries: about 3.9 s per serial pass).
const POOLED_RUIZ_MIN: usize = 1 << 14;
const RUIZ_CHUNK: usize = 1 << 12;

/// Compact exact-exponent magnitude (`mant * 2^exp`, `mant in [0.5, 1.0)`),
/// used strictly as a mathematically sufficient upper-bound screen for MPFR
/// Ruiz infinity norms. Any candidate within `1e-12` relative of the running
/// maximum (or non-finite) is evaluated and compared in full working precision
/// `T`, so the resulting norms are bit-for-bit identical to full-precision scans
/// while skipping >99% of multi-limb multiplies.
#[derive(Clone, Copy)]
struct Mag {
    exp: i64,
    mant: f64,
}

impl Mag {
    const ZERO: Self = Self {
        exp: i64::MIN,
        mant: 0.0,
    };
    const UNKNOWN: Self = Self {
        exp: i64::MAX,
        mant: f64::INFINITY,
    };
    #[inline]
    fn from_scalar<T: FloatT>(v: T) -> Self {
        if v == T::zero() {
            return Self::ZERO;
        }
        if let Some((m, e)) = v.frexp_f64() {
            let am = m.abs();
            if am.is_finite() && am > 0.0 {
                return Self { exp: e, mant: am };
            }
        }
        Self::UNKNOWN
    }
    #[inline]
    fn mul_bounded(self, rhs: Self, min_exp: i64, max_exp: i64) -> Self {
        if self.mant == 0.0 || rhs.mant == 0.0 {
            return Self::ZERO;
        }
        if !self.mant.is_finite() || !rhs.mant.is_finite() {
            return Self::UNKNOWN;
        }
        let mut m = self.mant * rhs.mant;
        let Some(mut e) = self.exp.checked_add(rhs.exp) else {
            return Self::UNKNOWN;
        };
        if m < 0.5 {
            m *= 2.0;
            let Some(e2) = e.checked_sub(1) else {
                return Self::UNKNOWN;
            };
            e = e2;
        }
        // If an intermediate product can approach `T`'s overflow/underflow
        // boundary (e.g. `e[r] * dj` overflowing even if `a * e[r] * dj` would
        // not), fall back to exact working-precision evaluation.
        if e >= max_exp.saturating_sub(4) || e <= min_exp.saturating_add(4) {
            return Self::UNKNOWN;
        }
        Self { exp: e, mant: m }
    }
    /// Returns `true` ONLY when `cand` is provably strictly smaller than `best`
    /// even under worst-case `f64` mantissa rounding of three factors and two
    /// products (`<= 6 * 2^-53 << 1e-12`).
    #[inline]
    fn definitely_less(cand: Self, best: Self) -> bool {
        if cand.mant == 0.0 {
            return true;
        }
        if !cand.mant.is_finite() || !best.mant.is_finite() || best.mant == 0.0 {
            return false;
        }
        let diff = i128::from(cand.exp) - i128::from(best.exp);
        if diff <= -2 {
            return true;
        }
        if diff >= 2 {
            return false;
        }
        let scale = match diff {
            -1 => 0.5,
            0 => 1.0,
            _ => 2.0,
        };
        cand.mant * scale < best.mant * (1.0 - 1e-12)
    }
}

/// Exponent-safe triple product `a * b * c`: avoids intermediate overflow AND
/// intermediate subnormal underflow/double rounding while keeping a fast path
/// for strictly normal ranges.
#[inline]
pub(crate) fn mul_scaled_3<T: FloatT>(a: T, b: T, c: T) -> T {
    let zero = T::zero();
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return (a * b) * c;
    }
    if a == zero || b == zero || c == zero {
        return zero;
    }
    let min_normal = T::min_positive_value().scale_pow2(4);
    let max_safe = T::max_value().scale_pow2(-4);
    let ab = a * b;
    let ab_abs = ab.abs();
    if ab.is_finite() && ab_abs >= min_normal && ab_abs <= max_safe {
        let res = ab * c;
        let res_abs = res.abs();
        if res.is_finite() && res_abs >= min_normal && res_abs <= max_safe {
            return res;
        }
    }
    T::exact_mul3(a, b, c)
}

/// Exponent-safe four-factor product `a * b * c * d` (for quadratic Ruiz scaling
/// `c * d_i * P_ij * d_j`), avoiding intermediate overflow and subnormal double
/// rounding even when `c == 1` or `d_i * c` would underflow.
#[inline]
pub(crate) fn mul_scaled_4<T: FloatT>(a: T, b: T, c: T, d: T) -> T {
    mul_scaled_4_shifted(a, b, c, d, 0)
}

/// Exponent-safe four-factor product `a * b * c * d * 2^extra_shift` avoiding
/// intermediate overflow, `Inf * 0 = NaN`, and subnormal double rounding.
#[inline]
pub(crate) fn mul_scaled_4_shifted<T: FloatT>(a: T, b: T, c: T, d: T, extra_shift: i64) -> T {
    let zero = T::zero();
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        return ((a * b) * c) * d;
    }
    if a == zero || b == zero || c == zero || d == zero {
        return zero;
    }
    if extra_shift == 0 {
        let min_normal = T::min_positive_value().scale_pow2(4);
        let max_safe = T::max_value().scale_pow2(-4);
        let ab = a * b;
        let ab_abs = ab.abs();
        if ab.is_finite() && ab_abs >= min_normal && ab_abs <= max_safe {
            let abc = ab * c;
            let abc_abs = abc.abs();
            if abc.is_finite() && abc_abs >= min_normal && abc_abs <= max_safe {
                let res = abc * d;
                let res_abs = res.abs();
                if res.is_finite() && res_abs >= min_normal && res_abs <= max_safe {
                    return res;
                }
            }
        }
    }
    T::exact_mul4_shifted(a, b, c, d, extra_shift)
}

/// Exponent-safe half-sum `0.5 * (wp * wq * a1 * b1 * 2^s1 + wp * wq * a2 * b2 * 2^s2)`
/// avoiding intermediate overflow, `Inf * 0 = NaN`, and premature subnormal rounding.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn half_sum_mul4_shifted2<T: FloatT>(
    wp: T,
    wq: T,
    a1: T,
    b1: T,
    s1: i64,
    a2: T,
    b2: T,
    s2: i64,
) -> T {
    let zero = T::zero();
    if !wp.is_finite()
        || !wq.is_finite()
        || !a1.is_finite()
        || !b1.is_finite()
        || !a2.is_finite()
        || !b2.is_finite()
    {
        return ((wp * wq) * ((a1 * b1).scale_pow2(s1) + (a2 * b2).scale_pow2(s2))).scale_pow2(-1);
    }
    let z1 = wp == zero || wq == zero || a1 == zero || b1 == zero;
    let z2 = wp == zero || wq == zero || a2 == zero || b2 == zero;
    if z1 && z2 {
        return zero;
    }
    if s1 == 0 && s2 == 0 && !z1 && !z2 {
        let min_normal = T::min_positive_value().scale_pow2(4);
        let max_safe = T::max_value().scale_pow2(-4);
        let ww = wp * wq;
        let k1 = a1 * b1;
        let k2 = a2 * b2;
        if ww.is_finite()
            && ww.abs() >= min_normal
            && ww.abs() <= max_safe
            && k1.is_finite()
            && k1.abs() >= min_normal
            && k1.abs() <= max_safe
            && k2.is_finite()
            && k2.abs() >= min_normal
            && k2.abs() <= max_safe
            && ((k1 > zero) == (k2 > zero))
        {
            let ks = k1 + k2;
            if ks.is_finite() && ks.abs() >= min_normal && ks.abs() <= max_safe {
                let prod = ww * ks;
                if prod.is_finite() && prod.abs() >= min_normal && prod.abs() <= max_safe {
                    return prod.scale_pow2(-1);
                }
            }
        }
    }
    T::exact_half_sum_mul4_shifted2(wp, wq, a1, b1, s1, a2, b2, s2)
}

/// Column infinity norms of `c * D * P * D` (symmetric upper `P`).
fn p_col_norms_sym_scaled<T: FloatT>(
    P: &CscMatrix<T>,
    d: &[T],
    c: T,
    out: &mut [T],
) {
    out.fill(T::zero());
    for j in 0..P.n {
        let dj = d[j];
        for p in P.colptr[j]..P.colptr[j + 1] {
            let i = P.rowval[p];
            let v = mul_scaled_4(P.nzval[p], d[i], dj, c).abs();
            if v > out[j] {
                out[j] = v;
            }
            if i != j && v > out[i] {
                out[i] = v;
            }
        }
    }
}

/// Virtual read-only column/row infinity norms of `(c * D * P * D, E * A * D)`.
/// For MPFR, screens candidates with exact-exponent `Mag` and evaluates every
/// potential maximum or tie in full working precision `T` (exact full-precision
/// norms, matching `lrscale`'s `nzval[p] * (e[r] * d[j])` product order).
/// Single-pass parallel Ruiz column and cone-slot row infinity norms (`iter == 0`).
/// Every row `r` maps to `row_slots[r] < n_slots`, collapsing scalar-scaled cones
/// (PSD, SOC, ORE, ...) onto a single L2-resident slot per cone.
fn kkt_col_norms_pooled_slotted<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    row_slots: &[u32],
    n_slots: usize,
    norm_LHS: &mut [T],
    norm_slots: &mut [T],
    pool: &rayon::ThreadPool,
) {
    use rayon::prelude::*;
    P.col_norms_sym(norm_LHS);
    norm_slots.fill(T::zero());
    let (colptr, rowval, nzval) = (&A.colptr, &A.rowval, &A.nzval);
    let (n, nnz) = (A.n, A.nnz());
    if nnz == 0 || n_slots == 0 {
        return;
    }
    let workers = pool.current_num_threads();
    let parts = workers.min(n.max(1));
    let target = nnz.div_ceil(parts).max(1);
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(parts);
    let mut col = 0usize;
    while col < n {
        let first = colptr[col];
        let mut end = col + 1;
        while end < n && colptr[end] - first < target {
            end += 1;
        }
        ranges.push(col..end);
        col = end;
    }
    let mut lhs_slices: Vec<(std::ops::Range<usize>, &mut [T])> = Vec::with_capacity(ranges.len());
    let mut rest = &mut norm_LHS[..];
    for r in &ranges {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(r.len());
        lhs_slices.push((r.clone(), head));
        rest = tail;
    }
    let locals: Vec<Vec<T>> = pool.install(|| {
        lhs_slices
            .into_par_iter()
            .map(|(cols, lhs)| {
                let mut slot_max = vec![T::zero(); n_slots];
                for (local_j, j) in cols.enumerate() {
                    let mut cmax = lhs[local_j];
                    for p in colptr[j]..colptr[j + 1] {
                        let a = T::abs(nzval[p]);
                        if a > cmax {
                            cmax = a;
                        }
                        let s = row_slots[rowval[p]] as usize;
                        if a > slot_max[s] {
                            slot_max[s] = a;
                        }
                    }
                    lhs[local_j] = cmax;
                }
                slot_max
            })
            .collect()
    });
    if let Some((first, rest_locs)) = locals.split_first() {
        pool.install(|| {
            norm_slots
                .par_chunks_mut(RUIZ_CHUNK.min(n_slots).max(64))
                .enumerate()
                .for_each(|(k, out)| {
                    let chunk_sz = RUIZ_CHUNK.min(n_slots).max(64);
                    let s0 = k * chunk_sz;
                    let len = out.len();
                    out.copy_from_slice(&first[s0..s0 + len]);
                    for loc in rest_locs {
                        for (dst, &v) in out.iter_mut().zip(&loc[s0..s0 + len]) {
                            if v > *dst {
                                *dst = v;
                            }
                        }
                    }
                });
        });
    }
}

/// Single-pass parallel virtual scaled Ruiz column and cone-slot row infinity norms.
/// Uses per-slot `slot_e[s]` (constant on every scalar-scaled cone) so both
/// `slot_e` and `slot_max` stay L2/L3-cache resident with zero stripe barriers.
#[allow(clippy::too_many_arguments)]
fn kkt_col_norms_pooled_scaled_slotted<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    row_slots: &[u32],
    n_slots: usize,
    d: &[T],
    slot_e: &[T],
    c: T,
    norm_LHS: &mut [T],
    norm_slots: &mut [T],
    pool: &rayon::ThreadPool,
) {
    use rayon::prelude::*;
    if P.nnz() == 0 {
        norm_LHS.fill(T::zero());
    } else {
        p_col_norms_sym_scaled(P, d, c, norm_LHS);
    }
    norm_slots.fill(T::zero());
    let (colptr, rowval, nzval) = (&A.colptr, &A.rowval, &A.nzval);
    let (n, nnz) = (A.n, A.nnz());
    if nnz == 0 || n_slots == 0 {
        return;
    }
    let workers = pool.current_num_threads();
    let parts = workers.min(n.max(1));
    let target = nnz.div_ceil(parts).max(1);
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(parts);
    let mut col = 0usize;
    while col < n {
        let first = colptr[col];
        let mut end = col + 1;
        while end < n && colptr[end] - first < target {
            end += 1;
        }
        ranges.push(col..end);
        col = end;
    }
    let mut lhs_slices: Vec<(std::ops::Range<usize>, &mut [T])> = Vec::with_capacity(ranges.len());
    let mut rest = &mut norm_LHS[..];
    for r in &ranges {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(r.len());
        lhs_slices.push((r.clone(), head));
        rest = tail;
    }
    if T::IS_MPFR {
        let min_exp = T::min_positive_value()
            .frexp_f64()
            .map_or(i64::MIN / 2, |(_, e)| e);
        let max_exp = T::max_value()
            .frexp_f64()
            .map_or(i64::MAX / 2, |(_, e)| e);
        let dm: Vec<Mag> = d.iter().map(|&v| Mag::from_scalar(v)).collect();
        let sem: Vec<Mag> = slot_e.iter().map(|&v| Mag::from_scalar(v)).collect();
        let locals: Vec<Vec<T>> = pool.install(|| {
            lhs_slices
                .into_par_iter()
                .map(|(cols, lhs)| {
                    let mut slot_max = vec![T::zero(); n_slots];
                    let mut slot_mag = vec![Mag::ZERO; n_slots];
                    for (local_j, j) in cols.enumerate() {
                        let dj = d[j];
                        let djm = dm[j];
                        let mut cmax = lhs[local_j];
                        let mut cmag = Mag::from_scalar(cmax);
                        for p in colptr[j]..colptr[j + 1] {
                            let s = row_slots[rowval[p]] as usize;
                            let ed = sem[s].mul_bounded(djm, min_exp, max_exp);
                            let cand =
                                Mag::from_scalar(nzval[p]).mul_bounded(ed, min_exp, max_exp);
                            let need_col = !Mag::definitely_less(cand, cmag);
                            let need_slot = !Mag::definitely_less(cand, slot_mag[s]);
                            if need_col || need_slot {
                                let a = mul_scaled_3(nzval[p], slot_e[s], dj).abs();
                                if need_col && a > cmax {
                                    cmax = a;
                                    cmag = Mag::from_scalar(a);
                                }
                                if need_slot && a > slot_max[s] {
                                    slot_max[s] = a;
                                    slot_mag[s] = Mag::from_scalar(a);
                                }
                            }
                        }
                        lhs[local_j] = cmax;
                    }
                    slot_max
                })
                .collect()
        });
        if let Some((first, rest_locs)) = locals.split_first() {
            pool.install(|| {
                let chunk_sz = RUIZ_CHUNK.min(n_slots).max(64);
                norm_slots
                    .par_chunks_mut(chunk_sz)
                    .enumerate()
                    .for_each(|(k, out)| {
                        let s0 = k * chunk_sz;
                        let len = out.len();
                        out.copy_from_slice(&first[s0..s0 + len]);
                        for loc in rest_locs {
                            for (dst, &v) in out.iter_mut().zip(&loc[s0..s0 + len]) {
                                if v > *dst {
                                    *dst = v;
                                }
                            }
                        }
                    });
            });
        }
    } else {
        let locals: Vec<Vec<T>> = pool.install(|| {
            lhs_slices
                .into_par_iter()
                .map(|(cols, lhs)| {
                    let mut slot_max = vec![T::zero(); n_slots];
                    for (local_j, j) in cols.enumerate() {
                        let dj = d[j];
                        let mut cmax = lhs[local_j];
                        for p in colptr[j]..colptr[j + 1] {
                            let s = row_slots[rowval[p]] as usize;
                            let a = mul_scaled_3(nzval[p], slot_e[s], dj).abs();
                            if a > cmax {
                                cmax = a;
                            }
                            if a > slot_max[s] {
                                slot_max[s] = a;
                            }
                        }
                        lhs[local_j] = cmax;
                    }
                    slot_max
                })
                .collect()
        });
        if let Some((first, rest_locs)) = locals.split_first() {
            pool.install(|| {
                let chunk_sz = RUIZ_CHUNK.min(n_slots).max(64);
                norm_slots
                    .par_chunks_mut(chunk_sz)
                    .enumerate()
                    .for_each(|(k, out)| {
                        let s0 = k * chunk_sz;
                        let len = out.len();
                        out.copy_from_slice(&first[s0..s0 + len]);
                        for loc in rest_locs {
                            for (dst, &v) in out.iter_mut().zip(&loc[s0..s0 + len]) {
                                if v > *dst {
                                    *dst = v;
                                }
                            }
                        }
                    });
            });
        }
    }
}

fn kkt_col_norms_pooled_scaled<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    d: &[T],
    e: &[T],
    c: T,
    norm_LHS: &mut [T],
    norm_RHS: &mut [T],
    pool: Option<&rayon::ThreadPool>,
) {
    use rayon::prelude::*;
    if P.nnz() == 0 {
        norm_LHS.fill(T::zero());
    } else {
        p_col_norms_sym_scaled(P, d, c, norm_LHS);
    }
    norm_RHS.fill(T::zero());

    let (colptr, rowval, nzval) = (&A.colptr, &A.rowval, &A.nzval);
    let (m, n) = (A.m, A.n);
    let nnz = A.nnz();
    if nnz == 0 {
        return;
    }

    if T::IS_MPFR {
        let min_exp = T::min_positive_value()
            .frexp_f64()
            .map_or(i64::MIN / 2, |(_, e)| e);
        let max_exp = T::max_value()
            .frexp_f64()
            .map_or(i64::MAX / 2, |(_, e)| e);
        let dm: Vec<Mag> = d.iter().map(|&v| Mag::from_scalar(v)).collect();
        let em: Vec<Mag> = e.iter().map(|&v| Mag::from_scalar(v)).collect();

        let active_pool = pool.filter(|p| p.current_num_threads() > 1 && nnz >= (1 << 16));
        if let Some(pool) = active_pool {
            let workers = pool.current_num_threads();
            let parts = workers.min(n.max(1));
            if parts > 1 {
                let target = nnz.div_ceil(parts).max(1);
                let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(parts);
                let mut col = 0usize;
                while col < n {
                    let first = colptr[col];
                    let mut end = col + 1;
                    while end < n && colptr[end] - first < target {
                        end += 1;
                    }
                    ranges.push(col..end);
                    col = end;
                }
                let active_parts = ranges.len();
                let elem_bytes = std::mem::size_of::<T>() + std::mem::size_of::<Mag>();
                let budget = if workers > 8 { 128usize << 20 } else { 64usize << 20 };
                let full_bytes = active_parts.saturating_mul(m.max(1)).saturating_mul(elem_bytes);
                let mut lhs_slices: Vec<(std::ops::Range<usize>, &mut [T])> =
                    Vec::with_capacity(active_parts);
                let mut rest = &mut norm_LHS[..];
                for r in &ranges {
                    let (head, tail) = std::mem::take(&mut rest).split_at_mut(r.len());
                    lhs_slices.push((r.clone(), head));
                    rest = tail;
                }
                if full_bytes <= budget {
                    let locals: Vec<Vec<T>> = pool.install(|| {
                        lhs_slices
                            .into_par_iter()
                            .map(|(cols, lhs)| {
                                let mut row_max = vec![T::zero(); m];
                                let mut row_mag = vec![Mag::ZERO; m];
                                for (local_j, j) in cols.enumerate() {
                                    let dj = d[j];
                                    let djm = dm[j];
                                    let mut cmax = lhs[local_j];
                                    let mut cmag = Mag::from_scalar(cmax);
                                    for p in colptr[j]..colptr[j + 1] {
                                        let r = rowval[p];
                                        let ed = em[r].mul_bounded(djm, min_exp, max_exp);
                                        let cand = Mag::from_scalar(nzval[p])
                                            .mul_bounded(ed, min_exp, max_exp);
                                        let need_col = !Mag::definitely_less(cand, cmag);
                                        let need_row = !Mag::definitely_less(cand, row_mag[r]);
                                        if need_col || need_row {
                                            let a = mul_scaled_3(nzval[p], e[r], dj).abs();
                                            if need_col && a > cmax {
                                                cmax = a;
                                                cmag = Mag::from_scalar(a);
                                            }
                                            if need_row && a > row_max[r] {
                                                row_max[r] = a;
                                                row_mag[r] = Mag::from_scalar(a);
                                            }
                                        }
                                    }
                                    lhs[local_j] = cmax;
                                }
                                row_max
                            })
                            .collect()
                    });
                    pool.install(|| {
                        norm_RHS
                            .par_chunks_mut(RUIZ_CHUNK)
                            .enumerate()
                            .for_each(|(k, out)| {
                                let r0 = k * RUIZ_CHUNK;
                                let len = out.len();
                                out.copy_from_slice(&locals[0][r0..r0 + len]);
                                for loc in &locals[1..] {
                                    for (dst, &v) in out.iter_mut().zip(&loc[r0..r0 + len]) {
                                        if v > *dst {
                                            *dst = v;
                                        }
                                    }
                                }
                            });
                    });
                } else {
                    let stripe_rows =
                        (budget / (active_parts * elem_bytes).max(1)).clamp(1, m.max(1));
                    let n_stripes = m.div_ceil(stripe_rows).max(1);
                    let mut cursors: Vec<Vec<usize>> = ranges
                        .iter()
                        .map(|cols| cols.clone().map(|j| colptr[j]).collect())
                        .collect();
                    let mut stripe_lists: Vec<(Vec<usize>, Vec<usize>)> = ranges
                        .iter()
                        .map(|cols| {
                            let mut heads = vec![usize::MAX; n_stripes];
                            let mut next = vec![usize::MAX; cols.len()];
                            for (local_j, j) in cols.clone().enumerate() {
                                let p = colptr[j];
                                if p < colptr[j + 1] {
                                    let s = (rowval[p] / stripe_rows).min(n_stripes - 1);
                                    next[local_j] = heads[s];
                                    heads[s] = local_j;
                                }
                            }
                            (heads, next)
                        })
                        .collect();
                    let mut col_mags: Vec<Vec<Mag>> = lhs_slices
                        .iter()
                        .map(|(_, lhs)| lhs.iter().map(|&v| Mag::from_scalar(v)).collect())
                        .collect();
                    let mut locals: Vec<(Vec<T>, Vec<Mag>)> = (0..active_parts)
                        .map(|_| (vec![T::zero(); stripe_rows], vec![Mag::ZERO; stripe_rows]))
                        .collect();
                    for (stripe_idx, r0) in (0..m).step_by(stripe_rows).enumerate() {
                        let r1 = (r0 + stripe_rows).min(m);
                        let len = r1 - r0;
                        pool.install(|| {
                            lhs_slices
                                .par_iter_mut()
                                .zip(col_mags.par_iter_mut())
                                .zip(cursors.par_iter_mut())
                                .zip(stripe_lists.par_iter_mut())
                                .zip(locals.par_iter_mut())
                                .for_each(
                                    |(
                                        ((((cols, lhs), cmags), cur), (heads, next)),
                                        (row_max, row_mag),
                                    )| {
                                        row_max[..len].fill(T::zero());
                                        row_mag[..len].fill(Mag::ZERO);
                                        let mut local_j = heads[stripe_idx];
                                        while local_j != usize::MAX {
                                            let next_j = next[local_j];
                                            let j = cols.start + local_j;
                                            let dj = d[j];
                                            let djm = dm[j];
                                            let end = colptr[j + 1];
                                            let mut p = cur[local_j];
                                            let mut cmax = lhs[local_j];
                                            let mut cmag = cmags[local_j];
                                            while p < end {
                                                let r = rowval[p];
                                                if r >= r1 {
                                                    break;
                                                }
                                                let ed = em[r].mul_bounded(djm, min_exp, max_exp);
                                                let cand = Mag::from_scalar(nzval[p])
                                                    .mul_bounded(ed, min_exp, max_exp);
                                                let need_col = !Mag::definitely_less(cand, cmag);
                                                let in_stripe = r >= r0;
                                                let need_row = in_stripe
                                                    && !Mag::definitely_less(cand, row_mag[r - r0]);
                                                if need_col || need_row {
                                                    let a =
                                                        mul_scaled_3(nzval[p], e[r], dj).abs();
                                                    if need_col && a > cmax {
                                                        cmax = a;
                                                        cmag = Mag::from_scalar(a);
                                                    }
                                                    if need_row {
                                                        let idx = r - r0;
                                                        if a > row_max[idx] {
                                                            row_max[idx] = a;
                                                            row_mag[idx] = Mag::from_scalar(a);
                                                        }
                                                    }
                                                }
                                                p += 1;
                                            }
                                            cur[local_j] = p;
                                            lhs[local_j] = cmax;
                                            cmags[local_j] = cmag;
                                            if p < end {
                                                let next_s = (rowval[p] / stripe_rows)
                                                    .max(stripe_idx + 1);
                                                if next_s < n_stripes {
                                                    next[local_j] = heads[next_s];
                                                    heads[next_s] = local_j;
                                                }
                                            }
                                            local_j = next_j;
                                        }
                                    },
                                );
                            norm_RHS[r0..r1]
                                .par_chunks_mut(RUIZ_CHUNK)
                                .enumerate()
                                .for_each(|(k, out)| {
                                    let s0 = k * RUIZ_CHUNK;
                                    let slen = out.len();
                                    out.copy_from_slice(&locals[0].0[s0..s0 + slen]);
                                    for (loc, _) in &locals[1..] {
                                        for (dst, &v) in out.iter_mut().zip(&loc[s0..s0 + slen]) {
                                            if v > *dst {
                                                *dst = v;
                                            }
                                        }
                                    }
                                });
                        });
                    }
                }
                return;
            }
        }
        let mut row_mag = vec![Mag::ZERO; m];
        for j in 0..n {
            let dj = d[j];
            let djm = dm[j];
            let mut cmax = norm_LHS[j];
            let mut cmag = Mag::from_scalar(cmax);
            for p in colptr[j]..colptr[j + 1] {
                let r = rowval[p];
                let ed = em[r].mul_bounded(djm, min_exp, max_exp);
                let cand = Mag::from_scalar(nzval[p]).mul_bounded(ed, min_exp, max_exp);
                let need_col = !Mag::definitely_less(cand, cmag);
                let need_row = !Mag::definitely_less(cand, row_mag[r]);
                if need_col || need_row {
                    let a = mul_scaled_3(nzval[p], e[r], dj).abs();
                    if need_col && a > cmax {
                        cmax = a;
                        cmag = Mag::from_scalar(a);
                    }
                    if need_row && a > norm_RHS[r] {
                        norm_RHS[r] = a;
                        row_mag[r] = Mag::from_scalar(a);
                    }
                }
            }
            norm_LHS[j] = cmax;
        }
        return;
    }

    // Native f64 virtual scaled norms.
    let active_pool = pool.filter(|p| p.current_num_threads() > 1 && nnz >= (1 << 16));
    if let Some(pool) = active_pool {
        let workers = pool.current_num_threads();
        let parts = workers.min(n.max(1));
        if parts > 1 {
            let target = nnz.div_ceil(parts).max(1);
            let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(parts);
            let mut col = 0usize;
            while col < n {
                let first = colptr[col];
                let mut end = col + 1;
                while end < n && colptr[end] - first < target {
                    end += 1;
                }
                ranges.push(col..end);
                col = end;
            }
            let active_parts = ranges.len();
            let elem_bytes = std::mem::size_of::<T>().max(1);
            let budget = if workers > 8 { 128usize << 20 } else { 64usize << 20 };
            let full_bytes = active_parts.saturating_mul(m.max(1)).saturating_mul(elem_bytes);
            if full_bytes <= budget {
                let mut lhs_slices: Vec<(std::ops::Range<usize>, &mut [T])> =
                    Vec::with_capacity(active_parts);
                let mut rest = &mut norm_LHS[..];
                for r in &ranges {
                    let (head, tail) = std::mem::take(&mut rest).split_at_mut(r.len());
                    lhs_slices.push((r.clone(), head));
                    rest = tail;
                }
                let locals: Vec<Vec<T>> = pool.install(|| {
                    lhs_slices
                        .into_par_iter()
                        .map(|(cols, lhs)| {
                            let mut row_max = vec![T::zero(); m];
                            for (local_j, j) in cols.enumerate() {
                                let dj = d[j];
                                let mut cmax = lhs[local_j];
                                for p in colptr[j]..colptr[j + 1] {
                                    let r = rowval[p];
                                    let a = mul_scaled_3(nzval[p], e[r], dj).abs();
                                    if a > cmax {
                                        cmax = a;
                                    }
                                    if a > row_max[r] {
                                        row_max[r] = a;
                                    }
                                }
                                lhs[local_j] = cmax;
                            }
                            row_max
                        })
                        .collect()
                });
                pool.install(|| {
                    norm_RHS
                        .par_chunks_mut(RUIZ_CHUNK)
                        .enumerate()
                        .for_each(|(k, out)| {
                            let r0 = k * RUIZ_CHUNK;
                            let len = out.len();
                            out.copy_from_slice(&locals[0][r0..r0 + len]);
                            for loc in &locals[1..] {
                                for (dst, &v) in out.iter_mut().zip(&loc[r0..r0 + len]) {
                                    if v > *dst {
                                        *dst = v;
                                    }
                                }
                            }
                        });
                });
                return;
            }
        }
    }
    for j in 0..n {
        let dj = d[j];
        let mut cmax = norm_LHS[j];
        for p in colptr[j]..colptr[j + 1] {
            let r = rowval[p];
            let a = mul_scaled_3(nzval[p], e[r], dj).abs();
            if a > cmax {
                cmax = a;
            }
            if a > norm_RHS[r] {
                norm_RHS[r] = a;
            }
        }
        norm_LHS[j] = cmax;
    }
}

/// [`kkt_col_norms`] on the pool for large `A`: single-pass O(nnz) fused
/// column-partitioned scan (eliminating repeated binary searches over every
/// column). Each partition computes its own column norms and thread-local
/// row maxima, followed by a parallel row-wise reduction. Maxima are
/// order-independent, so results are bitwise identical to the serial path.
fn kkt_col_norms_pooled<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    norm_LHS: &mut [T],
    norm_RHS: &mut [T],
    pool: Option<&rayon::ThreadPool>,
) {
    use rayon::prelude::*;
    let Some(pool) = pool.filter(|p| p.current_num_threads() > 1 && A.nnz() >= (1 << 16)) else {
        return kkt_col_norms(P, A, norm_LHS, norm_RHS);
    };
    let (colptr, rowval, nzval) = (&A.colptr, &A.rowval, &A.nzval);
    let m = A.m;
    let n = A.n;
    let workers = pool.current_num_threads();
    let elem_bytes = std::mem::size_of::<T>().max(1);
    let parts = workers.min(n.max(1));
    if parts <= 1 {
        return kkt_col_norms(P, A, norm_LHS, norm_RHS);
    }
    P.col_norms_sym(norm_LHS);
    let nnz = A.nnz();
    let target = nnz.div_ceil(parts).max(1);
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(parts);
    let mut col = 0usize;
    while col < n {
        let first = colptr[col];
        let mut end = col + 1;
        while end < n && colptr[end] - first < target {
            end += 1;
        }
        ranges.push(col..end);
        col = end;
    }
    let active_parts = ranges.len();
    let budget = if workers > 8 { 128usize << 20 } else { 64usize << 20 };
    let full_bytes = active_parts.saturating_mul(m.max(1)).saturating_mul(elem_bytes);
    if full_bytes <= budget {
        let mut lhs_slices: Vec<(std::ops::Range<usize>, &mut [T])> =
            Vec::with_capacity(active_parts);
        let mut rest = &mut norm_LHS[..];
        for r in &ranges {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(r.len());
            lhs_slices.push((r.clone(), head));
            rest = tail;
        }
        let locals: Vec<Vec<T>> = pool.install(|| {
            lhs_slices
                .into_par_iter()
                .map(|(cols, lhs)| {
                    let mut row_max = vec![T::zero(); m];
                    for (local_j, j) in cols.enumerate() {
                        let mut cmax = lhs[local_j];
                        for p in colptr[j]..colptr[j + 1] {
                            let a = T::abs(nzval[p]);
                            if a > cmax {
                                cmax = a;
                            }
                            let r = rowval[p];
                            if a > row_max[r] {
                                row_max[r] = a;
                            }
                        }
                        lhs[local_j] = cmax;
                    }
                    row_max
                })
                .collect()
        });
        pool.install(|| {
            norm_RHS
                .par_chunks_mut(RUIZ_CHUNK)
                .enumerate()
                .for_each(|(k, out)| {
                    let r0 = k * RUIZ_CHUNK;
                    let len = out.len();
                    out.copy_from_slice(&locals[0][r0..r0 + len]);
                    for loc in &locals[1..] {
                        for (dst, &v) in out.iter_mut().zip(&loc[r0..r0 + len]) {
                            if v > *dst {
                                *dst = v;
                            }
                        }
                    }
                });
        });
        return;
    }
    // Large m / wide scalars: tile rows into bounded stripes with per-partition
    // intrusive stripe buckets so every column is visited only in stripes where
    // it actually has nonzeros (strict O(nnz + m + n) work within <= 128 MiB).
    let stripe_rows = (budget / (active_parts * elem_bytes).max(1)).clamp(1, m.max(1));
    let n_stripes = m.div_ceil(stripe_rows).max(1);
    let mut cursors: Vec<Vec<usize>> = ranges
        .iter()
        .map(|cols| cols.clone().map(|j| colptr[j]).collect())
        .collect();
    let mut stripe_lists: Vec<(Vec<usize>, Vec<usize>)> = ranges
        .iter()
        .map(|cols| {
            let mut heads = vec![usize::MAX; n_stripes];
            let mut next = vec![usize::MAX; cols.len()];
            for (local_j, j) in cols.clone().enumerate() {
                let p = colptr[j];
                if p < colptr[j + 1] {
                    let s = (rowval[p] / stripe_rows).min(n_stripes - 1);
                    next[local_j] = heads[s];
                    heads[s] = local_j;
                }
            }
            (heads, next)
        })
        .collect();
    let mut lhs_slices: Vec<(std::ops::Range<usize>, &mut [T])> = Vec::with_capacity(active_parts);
    let mut rest = &mut norm_LHS[..];
    for r in &ranges {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(r.len());
        lhs_slices.push((r.clone(), head));
        rest = tail;
    }
    let mut locals: Vec<Vec<T>> = (0..active_parts)
        .map(|_| vec![T::zero(); stripe_rows])
        .collect();
    for (stripe_idx, r0) in (0..m).step_by(stripe_rows).enumerate() {
        let r1 = (r0 + stripe_rows).min(m);
        let len = r1 - r0;
        pool.install(|| {
            lhs_slices
                .par_iter_mut()
                .zip(cursors.par_iter_mut())
                .zip(stripe_lists.par_iter_mut())
                .zip(locals.par_iter_mut())
                .for_each(|((((cols, lhs), cur), (heads, next)), row_max)| {
                    row_max[..len].fill(T::zero());
                    let mut local_j = heads[stripe_idx];
                    while local_j != usize::MAX {
                        let next_j = next[local_j];
                        let j = cols.start + local_j;
                        let end = colptr[j + 1];
                        let mut p = cur[local_j];
                        let mut cmax = lhs[local_j];
                        while p < end {
                            let r = rowval[p];
                            if r >= r1 {
                                break;
                            }
                            let a = T::abs(nzval[p]);
                            if a > cmax {
                                cmax = a;
                            }
                            if r >= r0 {
                                let idx = r - r0;
                                if a > row_max[idx] {
                                    row_max[idx] = a;
                                }
                            }
                            p += 1;
                        }
                        cur[local_j] = p;
                        lhs[local_j] = cmax;
                        if p < end {
                            let next_s = (rowval[p] / stripe_rows).max(stripe_idx + 1);
                            if next_s < n_stripes {
                                next[local_j] = heads[next_s];
                                heads[next_s] = local_j;
                            }
                        }
                        local_j = next_j;
                    }
                });
            norm_RHS[r0..r1]
                .par_chunks_mut(RUIZ_CHUNK)
                .enumerate()
                .for_each(|(k, out)| {
                    let s0 = k * RUIZ_CHUNK;
                    let slen = out.len();
                    out.copy_from_slice(&locals[0][s0..s0 + slen]);
                    for loc in &locals[1..] {
                        for (dst, &v) in out.iter_mut().zip(&loc[s0..s0 + slen]) {
                            if v > *dst {
                                *dst = v;
                            }
                        }
                    }
                });
        });
    }
}

fn scale_data<T: FloatT>(
    P: &mut CscMatrix<T>,
    A: &mut CscMatrix<T>,
    q: &mut [T],
    b: &mut [T],
    d: Option<&[T]>,
    e: &[T],
    c: T,
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    let lossy = match d {
        Some(d) => {
            for j in 0..P.n {
                let dj = d[j];
                for idx in P.colptr[j]..P.colptr[j + 1] {
                    let i = P.rowval[idx];
                    P.nzval[idx] = mul_scaled_4(P.nzval[idx], d[i], dj, c);
                }
            }
            if c == T::one() {
                q.hadamard(d);
            } else {
                for (qi, &di) in q.iter_mut().zip(d.iter()) {
                    *qi = mul_scaled_3(*qi, di, c);
                }
            }
            lrscale_pooled(A, e, Some(d), pool).0
        }
        None => lrscale_pooled(A, e, None, pool).0, // A[:,:] = Es*A
    };
    b.hadamard(e);
    lossy
}

/// Returns `true` if applying Ruiz scaling `(d, e, c)` would turn any finite
/// nonzero entry of `(P, A, q, b)` into zero or non-finite.
///
/// Uses an exponent-range fast guard so well-interior entries (away from
/// `min_positive_value` and `max_value`) skip multi-precision products while
/// boundary entries invoke exact `mul_scaled_3` / `mul_scaled_4`.
fn would_lose_nonzero<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    q: &[T],
    b: &[T],
    d: &[T],
    e: &[T],
    c: T,
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    let one = T::one();
    if c == one && d.iter().all(|&v| v == one) && e.iter().all(|&v| v == one) {
        return false;
    }
    let zero = T::zero();
    let safe_lo = T::min_positive_value()
        .frexp_f64()
        .map_or(i128::MAX, |(_, ex)| i128::from(ex) + 8);
    let safe_hi = T::max_value()
        .frexp_f64()
        .map_or(i128::MIN, |(_, ex)| i128::from(ex) - 8);
    let c_exp = c.frexp_f64().map(|(_, ex)| i128::from(ex));
    let d_exp: Vec<Option<i128>> = d
        .iter()
        .map(|&v| v.frexp_f64().map(|(_, ex)| i128::from(ex)))
        .collect();
    let e_exp: Vec<Option<i128>> = e
        .iter()
        .map(|&v| v.frexp_f64().map(|(_, ex)| i128::from(ex)))
        .collect();

    for (&qi, (&di, &de)) in q.iter().zip(d.iter().zip(d_exp.iter())) {
        if qi != zero && qi.is_finite() {
            let safe = match (qi.frexp_f64(), de, c_exp) {
                (Some((_, qe)), Some(de), Some(ce)) => {
                    let s = i128::from(qe) + de + ce;
                    s >= safe_lo && s <= safe_hi
                }
                _ => false,
            };
            if !safe {
                let s = mul_scaled_3(qi, di, c);
                if s == zero || !s.is_finite() {
                    return true;
                }
            }
        }
    }
    for (&bi, (&ei, &ee)) in b.iter().zip(e.iter().zip(e_exp.iter())) {
        if bi != zero && bi.is_finite() {
            let safe = match (bi.frexp_f64(), ee) {
                (Some((_, be)), Some(ee)) => {
                    let s = i128::from(be) + ee;
                    s >= safe_lo && s <= safe_hi
                }
                _ => false,
            };
            if !safe {
                let s = bi * ei;
                if s == zero || !s.is_finite() {
                    return true;
                }
            }
        }
    }
    for j in 0..P.n {
        let dj = d[j];
        let dje = d_exp[j];
        for idx in P.colptr[j]..P.colptr[j + 1] {
            let v = P.nzval[idx];
            if v != zero && v.is_finite() {
                let i = P.rowval[idx];
                let safe = match (v.frexp_f64(), d_exp[i], dje, c_exp) {
                    (Some((_, ve)), Some(die), Some(dje), Some(ce)) => {
                        let s = i128::from(ve) + die + dje + ce;
                        s >= safe_lo && s <= safe_hi
                    }
                    _ => false,
                };
                if !safe {
                    let s = mul_scaled_4(v, d[i], dj, c);
                    if s == zero || !s.is_finite() {
                        return true;
                    }
                }
            }
        }
    }
    let check_col = |j: usize| -> bool {
        let dj = d[j];
        let dje = d_exp[j];
        for idx in A.colptr[j]..A.colptr[j + 1] {
            let v = A.nzval[idx];
            if v != zero && v.is_finite() {
                let r = A.rowval[idx];
                let safe = match (v.frexp_f64(), e_exp[r], dje) {
                    (Some((_, ve)), Some(ee), Some(dje)) => {
                        let s = i128::from(ve) + ee + dje;
                        s >= safe_lo && s <= safe_hi
                    }
                    _ => false,
                };
                if !safe {
                    let s = mul_scaled_3(v, e[r], dj);
                    if s == zero || !s.is_finite() {
                        return true;
                    }
                }
            }
        }
        false
    };
    if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1 && A.nnz() >= (1 << 16)) {
        use rayon::prelude::*;
        pool.install(|| (0..A.n).into_par_iter().any(check_col))
    } else {
        (0..A.n).any(check_col)
    }
}

// Ruiz rescaling of a large high-precision A is O(nnz) independent entry
// updates per pass. Uses exponent-safe `mul_scaled_3` so finite scaled entries
// cannot overflow or underflow on intermediate `l[row] * r[c]`. Returns
// `(subnormal_or_nonfinite, zero_or_nonfinite)` for nonzero input entries.
pub(crate) fn lrscale_pooled<T: FloatT>(
    A: &mut CscMatrix<T>,
    l: &[T],
    r: Option<&[T]>,
    pool: Option<&rayon::ThreadPool>,
) -> (bool, bool) {
    use rayon::prelude::*;
    let nnz = A.nzval.len();
    let min_normal = T::min_positive_value().scale_pow2(8);
    let workers = pool.map_or(1, |p| p.current_num_threads());
    // Below this size the serial loop is cheaper than dispatch.
    if workers <= 1 || nnz < 1 << 16 {
        let mut lossy = false;
        let mut zero_or_nonfinite = false;
        for c in 0..A.n {
            for idx in A.colptr[c]..A.colptr[c + 1] {
                let row = A.rowval[idx];
                let prev = A.nzval[idx];
                let next = match r {
                    Some(r) => mul_scaled_3(prev, l[row], r[c]),
                    None => prev * l[row],
                };
                if prev != T::zero() {
                    if !next.is_finite() || next.abs() < min_normal {
                        lossy = true;
                    }
                    if !next.is_finite() || next == T::zero() {
                        zero_or_nonfinite = true;
                    }
                }
                A.nzval[idx] = next;
            }
        }
        return (lossy, zero_or_nonfinite);
    }
    let target = nnz.div_ceil(4 * workers).max(1);
    let mut parts = Vec::with_capacity(4 * workers + 1);
    let (colptr, rowval) = (&A.colptr, &A.rowval);
    let mut rest: &mut [T] = &mut A.nzval;
    let mut col = 0;
    while col < A.n {
        let (first, mut end) = (colptr[col], col + 1);
        while end < A.n && colptr[end] - first < target {
            end += 1;
        }
        let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(colptr[end] - first);
        rest = tail;
        parts.push((col..end, chunk));
        col = end;
    }
    let any_lossy = std::sync::atomic::AtomicBool::new(false);
    let any_zero_or_nf = std::sync::atomic::AtomicBool::new(false);
    pool.unwrap().install(|| {
        parts.into_par_iter().for_each(|(cols, vals)| {
            let base = colptr[cols.start];
            let mut local_lossy = false;
            let mut local_zero_or_nf = false;
            for c in cols {
                let range = colptr[c] - base..colptr[c + 1] - base;
                let rows = &rowval[colptr[c]..colptr[c + 1]];
                match r {
                    Some(r) => {
                        for (val, row) in vals[range].iter_mut().zip(rows) {
                            let prev = *val;
                            let next = mul_scaled_3(prev, l[*row], r[c]);
                            if prev != T::zero() {
                                if !next.is_finite() || next.abs() < min_normal {
                                    local_lossy = true;
                                }
                                if !next.is_finite() || next == T::zero() {
                                    local_zero_or_nf = true;
                                }
                            }
                            *val = next;
                        }
                    }
                    None => {
                        for (val, row) in vals[range].iter_mut().zip(rows) {
                            let prev = *val;
                            let next = prev * l[*row];
                            if prev != T::zero() {
                                if !next.is_finite() || next.abs() < min_normal {
                                    local_lossy = true;
                                }
                                if !next.is_finite() || next == T::zero() {
                                    local_zero_or_nf = true;
                                }
                            }
                            *val = next;
                        }
                    }
                }
            }
            if local_lossy {
                any_lossy.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            if local_zero_or_nf {
                any_zero_or_nf.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
    });
    (
        any_lossy.load(std::sync::atomic::Ordering::Relaxed),
        any_zero_or_nf.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Exact primal linear residual `out[i] = s[i] + (A * x)[i] - b[i]` using
/// `exact_dot_slice` per row in dynamically entry-budgeted stripes (`<= 16 MiB`
/// transient scalar buffers even under skewed row density).
fn gemv_exact_primal<T: FloatT>(
    A: &CscMatrix<T>,
    x: &[T],
    s: &[T],
    b: &[T],
    out: &mut [T],
) -> bool {
    let m = b.len();
    if m == 0 {
        return true;
    }
    let (one, neg_one) = (T::one(), -T::one());
    let mut row_nnz = vec![2usize; m];
    for j in 0..A.n {
        for idx in A.colptr[j]..A.colptr[j + 1] {
            row_nnz[A.rowval[idx]] += 1;
        }
    }
    let pair_bytes = (2 * std::mem::size_of::<T>()).max(1);
    let max_entries = ((16usize << 20) / pair_bytes).max(1);
    // Pre-partition rows into entry-budgeted stripes and bucket active columns
    // via an intrusive singly-linked list (`stripe_head`, `col_next`) so total
    // traversal work is strictly O(nnz + m + n), never O(stripes * n).
    let mut stripes: Vec<(usize, usize, usize)> = Vec::new();
    let mut row_to_stripe = vec![0usize; m];
    {
        let mut r0 = 0usize;
        while r0 < m {
            let s_idx = stripes.len();
            if row_nnz[r0] > max_entries {
                row_to_stripe[r0] = s_idx;
                stripes.push((r0, r0 + 1, row_nnz[r0]));
                r0 += 1;
            } else {
                let mut r1 = r0 + 1;
                let mut total = row_nnz[r0];
                row_to_stripe[r0] = s_idx;
                while r1 < m && (r1 - r0) < 4096 && total.saturating_add(row_nnz[r1]) <= max_entries
                {
                    row_to_stripe[r1] = s_idx;
                    total += row_nnz[r1];
                    r1 += 1;
                }
                stripes.push((r0, r1, total));
                r0 = r1;
            }
        }
    }
    let mut stripe_head = vec![usize::MAX; stripes.len()];
    let mut col_next = vec![usize::MAX; A.n];
    let mut cursors: Vec<usize> = A.colptr[..A.n].to_vec();
    for j in 0..A.n {
        let p = cursors[j];
        if p < A.colptr[j + 1] {
            let s_idx = row_to_stripe[A.rowval[p]];
            col_next[j] = stripe_head[s_idx];
            stripe_head[s_idx] = j;
        }
    }
    let mut rowptr: Vec<usize> = Vec::new();
    let mut curs: Vec<usize> = Vec::new();
    let mut vals: Vec<T> = Vec::new();
    let mut xs: Vec<T> = Vec::new();

    for (s_idx, &(r0, r1, total)) in stripes.iter().enumerate() {
        let head = stripe_head[s_idx];
        if total > max_entries {
            // Stream oversized single row directly over only the columns active
            // in this stripe (O(row_nnz[r0]) work, zero `(vals, xs)` allocation).
            let row_pairs = LinkedCols {
                cur: head,
                next: &col_next,
            }
            .filter_map(|j| {
                let p = cursors[j];
                if p < A.colptr[j + 1] && A.rowval[p] == r0 {
                    Some((&A.nzval[p], &x[j]))
                } else {
                    None
                }
            })
            .chain([(&one, &s[r0]), (&neg_one, &b[r0])]);
            let v = exact_dot_iter(row_pairs);
            if !v.is_finite() {
                return false;
            }
            out[r0] = v;
            let mut j = head;
            while j != usize::MAX {
                let nxt = col_next[j];
                let mut p = cursors[j];
                if p < A.colptr[j + 1] && A.rowval[p] == r0 {
                    p += 1;
                }
                cursors[j] = p;
                if p < A.colptr[j + 1] {
                    let ns = row_to_stripe[A.rowval[p]];
                    col_next[j] = stripe_head[ns];
                    stripe_head[ns] = j;
                }
                j = nxt;
            }
            continue;
        }
        let len = r1 - r0;
        rowptr.clear();
        rowptr.reserve(len + 1);
        let mut acc = 0usize;
        rowptr.push(0);
        for &c in &row_nnz[r0..r1] {
            acc += c;
            rowptr.push(acc);
        }
        vals.clear();
        if vals.capacity() < total {
            vals.reserve_exact(total);
        }
        vals.resize(total, T::zero());
        xs.clear();
        if xs.capacity() < total {
            xs.reserve_exact(total);
        }
        xs.resize(total, T::zero());
        curs.clear();
        curs.extend_from_slice(&rowptr[..len]);
        let mut j = head;
        while j != usize::MAX {
            let nxt = col_next[j];
            let xj = x[j];
            let end = A.colptr[j + 1];
            let mut p = cursors[j];
            while p < end {
                let r = A.rowval[p];
                if r >= r1 {
                    break;
                }
                if r >= r0 {
                    let lr = r - r0;
                    let dst = curs[lr];
                    curs[lr] = dst + 1;
                    vals[dst] = A.nzval[p];
                    xs[dst] = xj;
                }
                p += 1;
            }
            cursors[j] = p;
            if p < end {
                let ns = row_to_stripe[A.rowval[p]];
                col_next[j] = stripe_head[ns];
                stripe_head[ns] = j;
            }
            j = nxt;
        }
        for lr in 0..len {
            let i = r0 + lr;
            let dst = curs[lr];
            vals[dst] = one;
            xs[dst] = s[i];
            vals[dst + 1] = neg_one;
            xs[dst + 1] = b[i];
            let rng = rowptr[lr]..rowptr[lr + 1];
            let v = exact_dot_slice(&vals[rng.clone()], &xs[rng]);
            if !v.is_finite() {
                return false;
            }
            out[i] = v;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct LinkedCols<'a> {
    cur: usize,
    next: &'a [usize],
}

impl Iterator for LinkedCols<'_> {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.cur == usize::MAX {
            None
        } else {
            let c = self.cur;
            self.cur = self.next[c];
            Some(c)
        }
    }
}

/// Exact dual residual `out[j] = (A^T * z)[j] + q[j] (+ px[j])` streamed
/// directly per column with O(1) transient memory.
fn gemv_exact_dual<T: FloatT>(
    A: &CscMatrix<T>,
    z: &[T],
    q: &[T],
    px: Option<&[T]>,
    out: &mut [T],
) -> bool {
    let one = T::one();
    for j in 0..A.n {
        let col_pairs = (A.colptr[j]..A.colptr[j + 1])
            .map(|idx| (&A.nzval[idx], &z[A.rowval[idx]]))
            .chain(std::iter::once((&one, &q[j])))
            .chain(px.map(|p| (&one, &p[j])));
        let v = exact_dot_iter(col_pairs);
        if !v.is_finite() {
            return false;
        }
        out[j] = v;
    }
    true
}

/// Exact symmetric matrix-vector product `out = P * x` (for upper-triangular
/// stored CSC `P`) using dynamically entry-budgeted row stripes (`<= 16 MiB`
/// transient scalar buffers even under skewed row density).
fn symv_exact<T: FloatT>(P: &CscMatrix<T>, x: &[T], out: &mut [T]) -> bool {
    let n = x.len();
    out.fill(T::zero());
    if P.nnz() == 0 || n == 0 {
        return true;
    }
    let mut row_nnz = vec![0usize; n];
    for j in 0..P.n {
        for idx in P.colptr[j]..P.colptr[j + 1] {
            let i = P.rowval[idx];
            row_nnz[i] += 1;
            if i != j {
                row_nnz[j] += 1;
            }
        }
    }
    let pair_bytes = (2 * std::mem::size_of::<T>()).max(1);
    let max_entries = ((16usize << 20) / pair_bytes).max(1);
    let mut stripes: Vec<(usize, usize, usize)> = Vec::new();
    let mut row_to_stripe = vec![0usize; n];
    {
        let mut r0 = 0usize;
        while r0 < n {
            let s_idx = stripes.len();
            if row_nnz[r0] > max_entries {
                row_to_stripe[r0] = s_idx;
                stripes.push((r0, r0 + 1, row_nnz[r0]));
                r0 += 1;
            } else {
                let mut r1 = r0 + 1;
                let mut total = row_nnz[r0];
                row_to_stripe[r0] = s_idx;
                while r1 < n && (r1 - r0) < 4096 && total.saturating_add(row_nnz[r1]) <= max_entries
                {
                    row_to_stripe[r1] = s_idx;
                    total += row_nnz[r1];
                    r1 += 1;
                }
                stripes.push((r0, r1, total));
                r0 = r1;
            }
        }
    }
    let mut stripe_head = vec![usize::MAX; stripes.len()];
    let mut col_next = vec![usize::MAX; P.n];
    let mut cursors: Vec<usize> = P.colptr[..P.n].to_vec();
    for j in 0..P.n {
        let p = cursors[j];
        if p < P.colptr[j + 1] {
            let s_idx = row_to_stripe[P.rowval[p]];
            col_next[j] = stripe_head[s_idx];
            stripe_head[s_idx] = j;
        }
    }
    let mut rowptr: Vec<usize> = Vec::new();
    let mut curs: Vec<usize> = Vec::new();
    let mut vals: Vec<T> = Vec::new();
    let mut xs: Vec<T> = Vec::new();

    for (s_idx, &(r0, r1, total)) in stripes.iter().enumerate() {
        let head = stripe_head[s_idx];
        if total > max_entries {
            let upper_pairs = LinkedCols {
                cur: head,
                next: &col_next,
            }
            .filter_map(|j| {
                let p = cursors[j];
                if j >= r0 && p < P.colptr[j + 1] && P.rowval[p] == r0 {
                    Some((&P.nzval[p], &x[j]))
                } else {
                    None
                }
            });
            let lower_pairs = (P.colptr[r0]..P.colptr[r0 + 1]).filter_map(|idx| {
                let j = P.rowval[idx];
                if j < r0 {
                    Some((&P.nzval[idx], &x[j]))
                } else {
                    None
                }
            });
            let s = exact_dot_iter(upper_pairs.chain(lower_pairs));
            if !s.is_finite() {
                return false;
            }
            out[r0] = s;
            let mut j = head;
            while j != usize::MAX {
                let nxt = col_next[j];
                let mut p = cursors[j];
                if p < P.colptr[j + 1] && P.rowval[p] == r0 {
                    p += 1;
                }
                cursors[j] = p;
                if p < P.colptr[j + 1] {
                    let ns = row_to_stripe[P.rowval[p]];
                    col_next[j] = stripe_head[ns];
                    stripe_head[ns] = j;
                }
                j = nxt;
            }
            continue;
        }
        let len = r1 - r0;
        rowptr.clear();
        rowptr.reserve(len + 1);
        let mut acc = 0usize;
        rowptr.push(0);
        for &c in &row_nnz[r0..r1] {
            acc += c;
            rowptr.push(acc);
        }
        vals.clear();
        if vals.capacity() < total {
            vals.reserve_exact(total);
        }
        vals.resize(total, T::zero());
        xs.clear();
        if xs.capacity() < total {
            xs.reserve_exact(total);
        }
        xs.resize(total, T::zero());
        curs.clear();
        curs.extend_from_slice(&rowptr[..len]);

        let mut j = head;
        while j != usize::MAX {
            let nxt = col_next[j];
            let xj = x[j];
            let end = P.colptr[j + 1];
            let mut p = cursors[j];
            while p < end {
                let i = P.rowval[p];
                if i >= r1 {
                    break;
                }
                if i >= r0 && j >= i {
                    let li = i - r0;
                    let dst = curs[li];
                    curs[li] = dst + 1;
                    vals[dst] = P.nzval[p];
                    xs[dst] = xj;
                }
                p += 1;
            }
            cursors[j] = p;
            if p < end {
                let ns = row_to_stripe[P.rowval[p]];
                col_next[j] = stripe_head[ns];
                stripe_head[ns] = j;
            }
            j = nxt;
        }
        for i in r0..r1 {
            let li = i - r0;
            for idx in P.colptr[i]..P.colptr[i + 1] {
                let j = P.rowval[idx];
                if j < i {
                    let dst = curs[li];
                    curs[li] = dst + 1;
                    vals[dst] = P.nzval[idx];
                    xs[dst] = x[j];
                }
            }
        }
        for li in 0..len {
            let rng = rowptr[li]..rowptr[li + 1];
            if rng.is_empty() {
                continue;
            }
            let s = exact_dot_slice(&vals[rng.clone()], &xs[rng]);
            if !s.is_finite() {
                return false;
            }
            out[r0 + li] = s;
        }
    }
    true
}

#[inline]
fn exact_dot_slice<T: FloatT>(a: &[T], b: &[T]) -> T {
    if T::IS_MPFR {
        T::dot_slices(a, b)
    } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: checked `T == f64`.
        let af = unsafe { std::slice::from_raw_parts(a.as_ptr().cast::<f64>(), a.len()) };
        let bf = unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f64>(), b.len()) };
        T::from_f64(exact_dot_f64(af, bf)).unwrap_or_else(T::nan)
    } else {
        a.dot(b)
    }
}

#[inline]
fn exact_dot_iter<'a, T: FloatT, I>(pairs: I) -> T
where
    I: IntoIterator<Item = (&'a T, &'a T)>,
    I::IntoIter: Clone,
{
    if T::IS_MPFR {
        T::dot_fma_repeatable(pairs)
    } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: checked `T == f64`.
        let v = exact_dot_f64_iter(pairs.into_iter().map(|(a, b)| unsafe {
            (
                *((a as *const T).cast::<f64>()),
                *((b as *const T).cast::<f64>()),
            )
        }));
        T::from_f64(v).unwrap_or_else(T::nan)
    } else {
        T::dot_fma(pairs)
    }
}

/// Compute a mathematically proven upper bound on `a * b * c` for finite
/// nonnegative scalars without intermediate underflow or overflow (using exact
/// `i64` exponent addition on `frexp_f64` mantissas). Returns `None` on
/// overflow/non-finite inputs and conservatively floors tiny nonzero bounds at
/// `min_normal`.
fn safe_triple_upper<T: FloatT>(a: T, b: T, c: T, min_normal: T) -> Option<T> {
    let zero = T::zero();
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return None;
    }
    if a == zero || b == zero || c == zero {
        return Some(zero);
    }
    let (ma, ea) = a.frexp_f64()?;
    let (mb, eb) = b.frexp_f64()?;
    let (mc, ec) = c.frexp_f64()?;
    // Strict upper-bound mantissa covering 53-bit truncation on all 3 factors.
    let m = ma.abs() * mb.abs() * mc.abs() * (1.0 + 1e-11);
    let e = ea.checked_add(eb)?.checked_add(ec)?;
    let (_, min_e) = min_normal.frexp_f64()?;
    if e < min_e.saturating_sub(4) {
        return Some(min_normal);
    }
    let val = T::from_f64(m)?.scale_pow2(e);
    if !val.is_finite() {
        return None;
    }
    Some(if val < min_normal { min_normal } else { val })
}

/// Evaluate `cost_primal`, `cost_dual`, `gap_abs`, and `gap_rel` each via a
/// single exact dot accumulation so large `objective_offset` or `q'x` / `b'z` /
/// `x'Px` cancellations cannot hide a nonzero duality gap.
fn exact_objectives_and_gap<T: FloatT>(
    q: &[T],
    b: &[T],
    x: &[T],
    z: &[T],
    px: Option<&[T]>,
    quad_err: T,
    info: &mut DefaultInfo<T>,
) -> bool {
    let (zero, one) = (T::zero(), T::one());
    let half = T::from_f64(0.5).unwrap();
    let neg_half = -half;
    let extra = px.map_or(0, |p| p.len());

    let mut lhs = Vec::with_capacity(q.len() + b.len() + extra + 1);
    let mut rhs = Vec::with_capacity(q.len() + b.len() + extra + 1);

    // cost_primal = q'x + 0.5 * x'px + objective_offset
    lhs.extend_from_slice(q);
    rhs.extend_from_slice(x);
    if let Some(px) = px {
        for (&xj, &pxj) in x.iter().zip(px.iter()) {
            let hx = half * xj;
            if !hx.is_finite() || (hx + hx) != xj {
                return false;
            }
            lhs.push(hx);
            rhs.push(pxj);
        }
    }
    lhs.push(one);
    rhs.push(info.objective_offset);
    info.cost_primal = exact_dot_slice(&lhs, &rhs);

    // cost_dual = -b'z - 0.5 * x'px + objective_offset
    lhs.clear();
    rhs.clear();
    for (&bi, &zi) in b.iter().zip(z.iter()) {
        lhs.push(-bi);
        rhs.push(zi);
    }
    if let Some(px) = px {
        for (&xj, &pxj) in x.iter().zip(px.iter()) {
            let nhx = neg_half * xj;
            if !nhx.is_finite() || -(nhx + nhx) != xj {
                return false;
            }
            lhs.push(nhx);
            rhs.push(pxj);
        }
    }
    lhs.push(one);
    rhs.push(info.objective_offset);
    info.cost_dual = exact_dot_slice(&lhs, &rhs);

    // gap_abs = |q'x + b'z + x'px| + quad_err (independent of objective_offset)
    lhs.clear();
    rhs.clear();
    lhs.extend_from_slice(q);
    rhs.extend_from_slice(x);
    lhs.extend_from_slice(b);
    rhs.extend_from_slice(z);
    if let Some(px) = px {
        lhs.extend_from_slice(x);
        rhs.extend_from_slice(px);
    }
    let raw_gap = exact_dot_slice(&lhs, &rhs);
    if !raw_gap.is_finite() {
        return false;
    }
    info.gap_abs = raw_gap.abs() + quad_err;
    let denom = T::max(one, T::min(info.cost_primal.abs(), info.cost_dual.abs()));
    info.gap_rel = info.gap_abs / denom;
    info.cost_primal.is_finite()
        && info.cost_dual.is_finite()
        && info.gap_abs.is_finite()
        && info.gap_rel.is_finite()
        && quad_err >= zero
}

/// Exact Kulisch-style binary64 superaccumulator returning the **correctly
/// rounded** (single IEEE-754 round-to-nearest-even) dot product of `a` and `b`,
/// handling arbitrary cancellations, midpoints, and subnormal products without
/// double rounding or intermediate underflow.
fn exact_dot_f64(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return f64::NAN;
    }
    exact_dot_f64_iter(a.iter().copied().zip(b.iter().copied()))
}

fn exact_dot_f64_iter<I>(pairs: I) -> f64
where
    I: IntoIterator<Item = (f64, f64)>,
{
    const BIAS: i32 = 2148; // min finite f64 product exponent is 2 * (-1074) = -2148
    const WORDS: usize = 68; // 4352 bits > 1942 + 106 + 2148 = 4196 bits, with 156 bits headroom

    #[inline]
    fn decode_f64(v: f64) -> (bool, u64, i32) {
        let bits = v.to_bits();
        let neg = (bits >> 63) != 0;
        let raw_e = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        if raw_e == 0 {
            (neg, frac, -1074)
        } else {
            (neg, (1u64 << 52) | frac, raw_e - 1075)
        }
    }

    #[inline]
    fn add_limbs(acc: &mut [u64; WORDS], w: usize, limbs: [u64; 3]) {
        let mut carry = 0u128;
        for (k, &limb) in limbs.iter().enumerate() {
            let idx = w + k;
            let sum = (acc[idx] as u128) + (limb as u128) + carry;
            acc[idx] = sum as u64;
            carry = sum >> 64;
        }
        let mut idx = w + 3;
        while carry != 0 && idx < WORDS {
            let sum = (acc[idx] as u128) + carry;
            acc[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
    }

    #[inline]
    fn sub_limbs(acc: &mut [u64; WORDS], w: usize, limbs: [u64; 3]) {
        let mut borrow = 0u128;
        for (k, &limb) in limbs.iter().enumerate() {
            let idx = w + k;
            let cur = acc[idx] as u128;
            let rhs = (limb as u128) + borrow;
            if cur >= rhs {
                acc[idx] = (cur - rhs) as u64;
                borrow = 0;
            } else {
                acc[idx] = ((1u128 << 64) + cur - rhs) as u64;
                borrow = 1;
            }
        }
        let mut idx = w + 3;
        while borrow != 0 && idx < WORDS {
            let cur = acc[idx];
            if cur >= 1 {
                acc[idx] = cur - 1;
                borrow = 0;
            } else {
                acc[idx] = u64::MAX;
                borrow = 1;
            }
            idx += 1;
        }
    }

    #[inline]
    fn extract_u64(acc: &[u64; WORDS], bit_idx: usize) -> u64 {
        let w = bit_idx / 64;
        let sh = bit_idx % 64;
        if w >= WORDS {
            return 0;
        }
        let lo = acc[w] >> sh;
        let hi = if sh > 0 && w + 1 < WORDS {
            acc[w + 1] << (64 - sh)
        } else {
            0
        };
        lo | hi
    }

    #[inline]
    fn get_bit(acc: &[u64; WORDS], bit_idx: usize) -> bool {
        let w = bit_idx / 64;
        let sh = bit_idx % 64;
        w < WORDS && ((acc[w] >> sh) & 1) != 0
    }

    #[inline]
    fn any_bit_below(acc: &[u64; WORDS], bit_idx: usize) -> bool {
        let w = bit_idx / 64;
        let sh = bit_idx % 64;
        for &word in &acc[..w.min(WORDS)] {
            if word != 0 {
                return true;
            }
        }
        if w < WORDS && sh > 0 {
            let mask = (1u64 << sh) - 1;
            return (acc[w] & mask) != 0;
        }
        false
    }

    let mut acc = [0u64; WORDS];
    for (x, y) in pairs {
        if !x.is_finite() || !y.is_finite() {
            return f64::NAN;
        }
        if x == 0.0 || y == 0.0 {
            continue;
        }
        let (xn, xm, xe) = decode_f64(x);
        let (yn, ym, ye) = decode_f64(y);
        let p_mant = (xm as u128) * (ym as u128);
        let bit_pos = (xe + ye + BIAS) as usize;
        let w = bit_pos / 64;
        let sh = bit_pos % 64;
        let limbs = if sh == 0 {
            [p_mant as u64, (p_mant >> 64) as u64, 0]
        } else {
            [
                (p_mant << sh) as u64,
                (p_mant >> (64 - sh)) as u64,
                (p_mant >> (128 - sh)) as u64,
            ]
        };
        if xn ^ yn {
            sub_limbs(&mut acc, w, limbs);
        } else {
            add_limbs(&mut acc, w, limbs);
        }
    }

    let neg = (acc[WORDS - 1] >> 63) != 0;
    if neg {
        let mut carry = 1u128;
        for word in &mut acc {
            let sum = (!*word as u128) + carry;
            *word = sum as u64;
            carry = sum >> 64;
        }
    }

    let Some(top_w) = (0..WORDS).rev().find(|&w| acc[w] != 0) else {
        return 0.0;
    };
    let msb = top_w * 64 + (63 - acc[top_w].leading_zeros() as usize);
    let mut exp2 = (msb as i32) - BIAS;
    if exp2 > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }

    let lsb_bit = if exp2 >= -1022 {
        msb - 52
    } else {
        (BIAS - 1074) as usize
    };
    let mut sig = extract_u64(&acc, lsb_bit) & ((1u64 << 53) - 1);
    if lsb_bit > 0 {
        let guard = get_bit(&acc, lsb_bit - 1);
        let sticky = any_bit_below(&acc, lsb_bit - 1);
        if guard && (sticky || (sig & 1) != 0) {
            sig += 1;
        }
    }

    let bits = if exp2 >= -1022 {
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp2 += 1;
            if exp2 > 1023 {
                return if neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }
        let raw_e = (exp2 + 1023) as u64;
        ((neg as u64) << 63) | (raw_e << 52) | (sig & ((1u64 << 52) - 1))
    } else {
        // Subnormal (if `sig` rounded up to `1 << 52`, this cleanly yields
        // `raw_e = 1, frac = 0` = smallest positive normal `2^-1022`).
        ((neg as u64) << 63) | sig
    };
    f64::from_bits(bits)
}

fn try_presolver<T>(
    P: &CscMatrix<T>,
    q: &[T],
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT],
    settings: &DefaultSettings<T>,
    sampled: Option<&SampledOperator<T>>,
) -> Option<Presolver<T>>
where
    T: FloatT,
{
    if !settings.presolve_enable {
        return None;
    }

    let presolver = Presolver::new(P, q, A, b, cones, sampled);

    if !presolver.is_reduced() {
        return None;
    }

    Some(presolver)
}

#[cfg(test)]
mod start_tau_tests {
    use super::*;

    #[test]
    fn sampled_input_skips_boost_before_operator_installation() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Bits256 as F;
        let (one, zero) = (F::one(), F::zero());
        let a = CscMatrix::from(&[
            [zero],
            [one.scale_pow2(-80)],
            [zero],
            [zero],
            [zero],
            [zero],
        ]);
        let block = SampledBlock {
            row_start: 3,
            column_start: 0,
            dim: 1,
            basis_rows: 2,
            basis_cols: 1,
            basis: vec![one, one],
            weights: vec![one],
        };
        let cones = [
            SupportedConeT::SecondOrderConeT(3),
            SupportedConeT::PSDTriangleConeT(2),
        ];
        let solver = DefaultSolver::new_sampled(
            &CscMatrix::zeros((1, 1)),
            &[-one],
            &a,
            &[one, one, zero, one, zero, one],
            &cones,
            vec![block],
            DefaultSettings {
                verbose: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(solver.data.sampled_input);
        assert!(solver.data.boost_input.is_none());
        assert!(!solver.data.equilibration.has_row_automorphisms());
    }

    #[test]
    fn q3_boost_reuses_stored_apex_zeros_and_preserves_csc_order() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Bits256 as F;
        use SupportedConeT::*;
        let (one, zero) = (F::one(), F::zero());
        let n = 1321;
        let cones = [
            SecondOrderConeT(3),
            SecondOrderConeT(3),
            NonnegativeConeT(1),
        ];
        let b = [one, one, zero, one, zero, -one, zero];
        let (x, y) = (one.scale_pow2(-80), one.scale_pow2(-40));
        let mut ptr = vec![0];
        let mut rows = Vec::new();
        let mut nz = Vec::new();
        let column = |j: usize| [zero, x, if j % 3 == 0 { zero } else { y }, zero, y, -x, x];
        for j in 0..n {
            for (i, v) in column(j).into_iter().enumerate() {
                // Alternate between stored and absent apex rows.
                if v != zero || (i + j) % 2 == 0 {
                    rows.push(i);
                    nz.push(v);
                }
            }
            ptr.push(nz.len());
        }
        let a = CscMatrix::new(7, n, ptr, rows, nz);
        let p = CscMatrix::zeros((n, n));
        let settings = DefaultSettings {
            presolve_enable: false,
            ..Default::default()
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for pool in [None, Some(&pool)] {
            let mut data = DefaultProblemData::new(&p, &vec![one; n], &a, &b, &cones, &settings);
            data.apply_soc3_lorentz_boosts(&CompositeCone::new(&cones), pool);
            assert_eq!(data.equilibration.soc3_boosts.len(), 2);
            assert!(data.A.nnz() >= 8192);
            assert!(data.A.check_format().is_ok());
            for j in 0..n {
                let mut expected = column(j);
                data.equilibration.apply_row_boost(&mut expected);
                let mut actual = [zero; 7];
                for k in data.A.colptr[j]..data.A.colptr[j + 1] {
                    actual[data.A.rowval[k]] = data.A.nzval[k];
                }
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn disc_start_requires_a_wide_boost_and_clamps_the_power() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Bits256 as F;
        let (one, zero) = (F::one(), F::zero());
        let p = CscMatrix::zeros((1, 1));
        let a = CscMatrix::new(
            3,
            1,
            vec![0, 2],
            vec![1, 2],
            vec![one.scale_pow2(-401), one.scale_pow2(-201)],
        );
        let cones = [SupportedConeT::SecondOrderConeT(3)];
        let mut data = DefaultProblemData::new(
            &p,
            &[one],
            &a,
            &[one, one, zero],
            &cones,
            &DefaultSettings::default(),
        );
        let gap: F = "1e-12".parse().unwrap();
        assert!(data.disc_start_tau(gap).is_none());
        data.apply_soc3_lorentz_boosts(&CompositeCone::new(&cones), None);
        assert_eq!(data.disc_start_tau(gap), Some(one.scale_pow2(-40)));
        assert_eq!(data.unit_start_tau(None), one);
        assert_eq!(data.unit_start_tau(Some(gap)), one.scale_pow2(-40));
        data.equilibration.d[0] = one.scale_pow2(50);
        assert_eq!(data.unit_start_tau(Some(gap)), one.scale_pow2(-50));
        assert_eq!(
            data.disc_start_tau(one.scale_pow2(-200)),
            Some(one.scale_pow2(-64))
        );
        assert!(data.disc_start_tau(zero).is_none());
        data.cones.push(SupportedConeT::NonnegativeConeT(1));
        assert!(data.disc_start_tau(gap).is_none());
    }

    fn tau_for(scale: f64) -> f64 {
        // One well-scaled column and one scaled by `scale`.
        let A = CscMatrix::new(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1.0, 0.5, 0.25 * scale, scale],
        );
        let P = CscMatrix::zeros((2, 2));
        let cones = [SupportedConeT::NonnegativeConeT(2)];
        let settings = DefaultSettings::<f64>::default();
        let mut data = DefaultProblemData::new(&P, &[1.0, 1.0], &A, &[1.0, 1.0], &cones, &settings);
        let composite = CompositeCone::new(&cones);
        data.equilibrate(&composite, &settings);
        let tau = data.unit_start_tau(None);
        let dmax = data.equilibration.d.iter().copied().fold(1.0, f64::max);
        assert_eq!(tau, f64::min(1.0, 1.0 / dmax));
        tau
    }

    #[test]
    fn unit_start_tau_follows_largest_column_scale() {
        // Balanced data keeps the unit start.
        assert_eq!(tau_for(1.0), 1.0);
        // A tiny column is scaled up (to the binary64 bound 1e4 here) and the
        // unit start moves out by the same factor.
        let tau = tau_for(1e-12);
        assert!(tau < 1e-3 && tau >= 1e-4, "tau {tau}");
    }

    #[test]
    fn reconstructed_boost_audit_rejects_cancelling_rounding_counterexample() {
        use num_traits::{FromPrimitive, One, Zero};
        use sdpx_arithmetic::Bits256 as F;
        use SupportedConeT::*;

        let (zero, one) = (F::zero(), F::one());
        let u = one.scale_pow2(-252);
        let s16 = one.scale_pow2(4);
        let a_orig = CscMatrix::from(&[
            [zero, zero, zero],
            [zero, zero, one.scale_pow2(-8)],
            [zero, zero, zero],
            [s16 - u, s16 - (u + u), zero],
        ]);
        let p = CscMatrix::zeros((3, 3));
        let q = vec![zero; 3];
        let b = vec![one, one, zero, zero];
        let cones = [SecondOrderConeT(3), NonnegativeConeT(1)];
        let settings = DefaultSettings {
            presolve_enable: false,
            equilibrate_max_iter: 1,
            equilibrate_min_scaling: F::from_f64(0.75).unwrap(),
            ..Default::default()
        };
        let mut data = DefaultProblemData::new(&p, &q, &a_orig, &b, &cones, &settings);
        data.equilibrate(&CompositeCone::new(&cones), &settings);
        // Force the multi-GB `Reconstructed` variant to verify its rigorous
        // backward-rounding error bound rejects the cancelling point.
        data.boost_input = Some(Box::new(BoostUnscaledInput::Reconstructed {
            P: p,
            q,
            b: b.clone(),
            lossy_entry: false,
        }));
        let x = vec![one / u, -(one / u), zero];
        let s = b;
        let z = vec![zero; 4];
        let mut info = DefaultInfo::new();
        assert!(data.measure_boost_input(&x, &s, &z, None, &mut info));
        assert!(
            info.res_primal > one,
            "reconstructed bound must reject cancelling residual, got {}",
            info.res_primal
        );
    }

    #[test]
    fn mpfr_ruiz_norms_preserve_full_precision_beyond_f64() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Bits256 as F;

        let (zero, one) = (F::zero(), F::one());
        let delta = one.scale_pow2(-80);
        let v1 = one;
        let v2 = one + delta;
        let a = CscMatrix::from(&[[v1, v2], [v2, v1]]);
        let p = CscMatrix::zeros((2, 2));
        let d = [one, one];
        let e = [one, one];
        let mut lhs = vec![zero; 2];
        let mut rhs = vec![zero; 2];
        kkt_col_norms_pooled_scaled(&p, &a, &d, &e, one, &mut lhs, &mut rhs, None);
        assert_eq!(lhs, vec![v2, v2]);
        assert_eq!(rhs, vec![v2, v2]);
    }

    #[test]
    fn symv_exact_prevents_quadratic_cancellation_in_audit() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Bits256 as F;

        let (zero, one) = (F::zero(), F::one());
        let big = one.scale_pow2(260);
        let p = CscMatrix::from(&[
            [one, one, one],
            [zero, one, one],
            [zero, zero, one],
        ]);
        let raw = UnscaledInput {
            A: CscMatrix::zeros((0, 3)),
            P: p,
            q: vec![zero; 3],
            b: vec![],
        };
        let x = [big, one, -big];
        let mut info = DefaultInfo::new();
        assert!(raw.measure_point(&x, &[], &[], &mut info));
        assert!(
            info.res_dual > one,
            "exact symv must preserve Px=(1,1,1) residual, got {}",
            info.res_dual
        );
        assert_eq!(info.cost_primal, one.scale_pow2(-1));
    }

    #[test]
    fn reconstructed_boost_audit_rejects_nonzero_underflow_to_min_positive() {
        use num_traits::{FromPrimitive, One, Zero};
        use sdpx_arithmetic::{Bits256 as F, Scalar};
        use SupportedConeT::*;

        let (zero, one) = (F::zero(), F::one());
        let h = F::min_positive_value();
        let (_, e_min) = h.frexp_f64().unwrap();
        // e_min is negative (~ -2^30); a_0 = 2^(-e_min - 3), a_1 = 3/16
        let a0 = one.scale_pow2((-e_min) - 3);
        let a1 = F::from_f64(0.1875).unwrap();
        let a_orig = CscMatrix::from(&[
            [zero, zero, zero],
            [zero, zero, one.scale_pow2(-8)],
            [zero, zero, zero],
            [a0, a1, zero],
        ]);
        let p = CscMatrix::zeros((3, 3));
        let q = vec![zero; 3];
        let b = vec![one, one, zero, zero];
        let cones = [SecondOrderConeT(3), NonnegativeConeT(1)];
        let settings = DefaultSettings {
            presolve_enable: false,
            equilibrate_max_iter: 0,
            ..Default::default()
        };
        let mut data = DefaultProblemData::new(&p, &q, &a_orig, &b, &cones, &settings);
        data.equilibrate(&CompositeCone::new(&cones), &settings);
        // Simulate Reconstructed mode checking `lossy_entry` from boost/lin_shifts.
        // In apply_soc3_lorentz_boosts, row 3 shifts `3/16` down to `h` -> below
        // `min_normal`, so forcing Reconstructed must reject.
        let min_normal = F::min_positive_value().scale_pow2(8);
        let row3_shifted_tiny = data
            .A
            .nzval
            .iter()
            .any(|v| *v != zero && v.abs() < min_normal);
        assert!(row3_shifted_tiny, "expected row 3 entry to hit near-min_positive");
        data.boost_input = Some(Box::new(BoostUnscaledInput::Reconstructed {
            P: p,
            q,
            b: b.clone(),
            lossy_entry: row3_shifted_tiny,
        }));
        let x = [h + h, -one, zero];
        let mut info = DefaultInfo::new();
        assert!(!data.measure_boost_input(&x, &b, &[zero; 4], None, &mut info));
    }

    #[test]
    fn exact_dot_f64_is_correctly_rounded_on_midpoints_and_subnormals() {
        let a = [1.0, 2.0f64.powi(-53), 2.0f64.powi(-107)];
        let b = [1.0, 1.0, 1.0];
        assert_eq!(exact_dot_f64(&a, &b), 1.0 + 2.0f64.powi(-52));

        let min_sub = f64::from_bits(1);
        assert_eq!(exact_dot_f64(&[min_sub, min_sub], &[0.5, 0.5]), min_sub);

        // Exact single-rounded f64 scaling products at overflow and subnormal boundaries.
        let t = 9.0 * 2.0f64.powi(-30);
        let a = (1.0 + t) * 2.0f64.powi(1023);
        let d = 3.0 * (1.0 - t);
        let c = 2.0 / 3.0;
        assert_eq!(mul_scaled_3(a, d, c), f64::MAX);
        assert_eq!(mul_scaled_4(a, d, 1.0, c), f64::MAX);
        assert_eq!(mul_scaled_3(5.0 * min_sub, 0.1, 1.0), min_sub);
        assert_eq!(mul_scaled_4(5.0 * min_sub, 0.1, 1.0, 1.0), min_sub);
    }

    #[test]
    fn exact_objectives_and_gap_resist_offset_cancellation() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Bits256 as F;

        let (zero, one) = (F::zero(), F::one());
        let big = one.scale_pow2(260);
        let q = [big, one];
        let b = [one];
        let x = [one, one];
        let z = [-big];
        let px = [zero, one + one];
        let mut info = DefaultInfo::new();
        info.objective_offset = -big;
        assert!(exact_objectives_and_gap(
            &q,
            &b,
            &x,
            &z,
            Some(&px),
            zero,
            &mut info,
        ));
        assert_eq!(info.cost_primal, one + one);
        assert_eq!(info.cost_dual, -one);
        assert_eq!(info.gap_abs, one + one + one);
    }
}
