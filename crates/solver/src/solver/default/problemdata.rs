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
    /// Retain the pre-boost problem only when a Q3 transformation was used.
    pub(crate) boost_input: Option<Box<UnscaledInput<T>>>,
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
    /// Cached matrix-only FNV-1a prefix (`(structure_hash, values_after_A_P)`).
    /// `q`, `b`, and `sampled` are hashed on demand on top of this prefix so
    /// direct mutations of `pub q`/`pub b` are always reflected while avoiding
    /// repeated multi-GB scans of `A` and `P`.
    cached_matrix_identity: std::sync::OnceLock<(u64, crate::solver::core::checkpoint::Fnv)>,
}

#[derive(Debug)]
pub(crate) struct UnscaledInput<T> {
    pub(super) A: CscMatrix<T>,
    pub(super) P: CscMatrix<T>,
    pub(super) q: Vec<T>,
    pub(super) b: Vec<T>,
}

impl<T: FloatT> UnscaledInput<T> {
    /// Use the unscaled iterate before undoing presolve for a Q3 boost.
    pub(crate) fn measure(&self, v: &DefaultVariables<T>, info: &mut DefaultInfo<T>) -> bool {
        self.measure_point(&v.x, &v.s, &v.z, info)
    }

    /// Verify the point in the coordinates of the retained problem data.
    pub(crate) fn measure_point(
        &self,
        x: &[T],
        s: &[T],
        z: &[T],
        info: &mut DefaultInfo<T>,
    ) -> bool {
        let (zero, one) = (T::zero(), T::one());
        // Keep the same data units used to terminate boosted solves.
        // In particular, recovered z can be many orders larger than q.
        let sp = self.b.norm_inf();
        let sd = self.q.norm_inf();
        if !sp.is_finite() || !sd.is_finite() {
            return false;
        }
        crate::algebra::scratch::with_scratch(|r: &mut Vec<T>| {
            r.clear();
            r.extend_from_slice(s);
            self.A.gemv(r, x, one, one);
            r.axpby(-one, &self.b, one);
            info.res_primal = r.norm() / T::max(one, sp);

            r.resize(x.len(), zero);
            let quad = if self.P.nnz() == 0 {
                r.fill(zero);
                zero
            } else {
                self.P.sym_up().symv(r, x, one, zero);
                x.dot(r) / (one + one)
            };
            r.axpby(one, &self.q, one);
            self.A.t().gemv(r, z, one, one);
            info.res_dual = r.norm() / T::max(one, sd);
            info.cost_primal = self.q.dot(x) + quad + info.objective_offset;
            info.cost_dual = -self.b.dot(z) - quad + info.objective_offset;
            info.update_gaps();
            info.cost_primal.is_finite() && info.cost_dual.is_finite()
        })
    }
}

impl<T> DefaultProblemData<T>
where
    T: FloatT,
{
    /// Boosted rows are checked before lifting. Projected equalities are
    /// checked after lifting, in the full original matrix.
    pub(crate) fn audit_input(&self) -> Option<&UnscaledInput<T>> {
        self.boost_input.as_deref().or_else(|| {
            let (_, input) = self.presolver.as_ref()?.projection.as_ref()?;
            Some(input.as_ref())
        })
    }

    /// Checkpoint identity of the internal (presolved, equilibrated) problem.
    pub(crate) fn checkpoint_identity(&self) -> crate::solver::core::checkpoint::Identity {
        use crate::solver::core::checkpoint::Identity;
        let &(structure, mut values) = self
            .cached_matrix_identity
            .get_or_init(|| self.compute_matrix_identity_prefix());
        values.scalars(&self.q);
        values.scalars(&self.b);
        if let Some(op) = &self.sampled {
            for b in op.blocks() {
                values.scalars(&b.basis);
                values.scalars(&b.weights);
            }
        }
        Identity {
            structure,
            values: values.finish(),
        }
    }

    #[cfg(feature = "serde")]
    pub(crate) fn clear_checkpoint_identity(&mut self) {
        self.cached_matrix_identity = std::sync::OnceLock::new();
    }

    /// Lazily build and share the CSR row graph of `A` when indices fit `u32`.
    pub(crate) fn shared_sparse_graph(
        &self,
    ) -> Option<std::sync::Arc<crate::algebra::sparse_parallel::SparseGraph>> {
        use crate::algebra::sparse_parallel::SparseGraph;
        if !SparseGraph::fits_u32(&self.A) {
            return None;
        }
        Some(std::sync::Arc::clone(
            self.sparse_graph
                .get_or_init(|| std::sync::Arc::new(SparseGraph::new(&self.A))),
        ))
    }

    fn compute_matrix_identity_prefix(&self) -> (u64, crate::solver::core::checkpoint::Fnv) {
        use crate::solver::core::checkpoint::Fnv;
        let (mut shape, mut values) = (Fnv::new(), Fnv::new());
        shape.words(&[self.n, self.m]);
        for m in [&self.A, &self.P] {
            shape.words(&m.colptr);
            shape.words(&m.rowval);
            values.scalars(&m.nzval);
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
            dropped_zeros,
            presolver,
            jump,
            sparse_graph: std::sync::OnceLock::new(),
            cached_matrix_identity: std::sync::OnceLock::new(),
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

    pub(crate) fn compact_sampled_matrix(&mut self) {
        if let Some(operator) = &self.sampled {
            self.A = operator.linear().clone();
            self.sparse_graph = std::sync::OnceLock::new();
            self.cached_matrix_identity = std::sync::OnceLock::new();
        }
    }

    pub(crate) fn get_normq(&mut self) -> T {
        if let Some(norm) = self.normq {
            norm
        } else {
            let dinv = &self.equilibration.dinv;
            let cinv = T::recip(self.equilibration.c);
            let norm = self.q.norm_inf_scaled(dinv) * cinv;
            self.normq = Some(norm);
            norm
        }
    }

    pub(crate) fn get_normb(&mut self) -> T {
        if let Some(norm) = self.normb {
            norm
        } else {
            let norm = self.boost_input.as_ref().map_or_else(
                || self.equilibration.unscaled_primal_row_norm_inf(&self.b),
                |raw| raw.b.norm_inf(),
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
    ) {
        self.sampled_input = true;
        self.sparse_graph = std::sync::OnceLock::new();
        self.cached_matrix_identity = std::sync::OnceLock::new();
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
        // Each sampled block takes its first row's scale; blocks own disjoint
        // rows, so they are rescaled in parallel (one division per row).
        let e_changed = {
            let eq = &mut self.equilibration;
            let mut spans: Vec<(usize, usize, T)> = operator
                .blocks()
                .iter()
                .map(|b| (b.row_start, b.row_count(), eq.e[b.row_start]))
                .collect();
            spans.sort_unstable_by_key(|s| s.0);
            let mut rest = (&mut self.b[..], &mut eq.e[..], &mut eq.einv[..]);
            let mut offset = 0;
            let mut parts = Vec::with_capacity(spans.len());
            for &(start, len, sigma) in &spans {
                let (_, b) = std::mem::take(&mut rest.0).split_at_mut(start - offset);
                let (_, e) = std::mem::take(&mut rest.1).split_at_mut(start - offset);
                let (_, einv) = std::mem::take(&mut rest.2).split_at_mut(start - offset);
                let (b, b_rest) = b.split_at_mut(len);
                let (e, e_rest) = e.split_at_mut(len);
                let (einv, einv_rest) = einv.split_at_mut(len);
                rest = (b_rest, e_rest, einv_rest);
                offset = start + len;
                parts.push((b, e, einv, sigma));
            }
            let changed = std::sync::atomic::AtomicBool::new(false);
            let rescale = |(b, e, einv, sigma): (&mut [T], &mut [T], &mut [T], T)| {
                let mut local_changed = false;
                for ((b, e), einv) in b.iter_mut().zip(e.iter_mut()).zip(einv.iter_mut()) {
                    if *e != sigma {
                        *b *= sigma / *e;
                        *e = sigma;
                        *einv = sigma.recip();
                        local_changed = true;
                    }
                }
                if local_changed {
                    changed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            };
            match pool {
                Some(p) if p.current_num_threads() > 1 => {
                    use rayon::prelude::*;
                    p.install(|| parts.into_par_iter().for_each(rescale))
                }
                _ => parts.into_iter().for_each(rescale),
            }
            changed.into_inner()
        };
        let (d, e) = (&self.equilibration.d, &self.equilibration.e);
        operator.scale_with(d, e, |linear| lrscale_pooled(linear, e, Some(d), pool));
        // The condensed sampled solver only needs PSD column incidence.
        // Other forms must see real coefficients, including after rescaling.
        if !skip_rematerialize || e_changed {
            self.A = CscMatrix::zeros((0, 0));
            self.A = operator.materialize_pooled(pool);
            omitted = 0;
        }
        self.sampled_matrix_stats = Some((self.A.nzval.norm_inf(), self.A.nnz() + omitted));
        self.sampled = Some(std::sync::Arc::new(operator));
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

    pub(crate) fn equilibrate(&mut self, cones: &CompositeCone<T>, settings: &DefaultSettings<T>) {
        let data = self;

        // if equilibration is disabled, just return.  Note that
        // the default equilibration structure initializes with
        // identity scaling already.
        if !settings.equilibrate_enable {
            return;
        }
        data.sparse_graph = std::sync::OnceLock::new();
        data.cached_matrix_identity = std::sync::OnceLock::new();

        let pool = cones.thread_pool();
        let _vpool = crate::algebra::VectorPoolGuard::install(pool.clone());

        // Exact power-of-two SO^+(1,1) Lorentz boost for light-cone-aligned
        // unitarity Q_3 cones (e.g. partial-wave unitarity discs with tiny
        // high-spin cross sections). Applied before Ruiz so `E` and `L` commute.
        data.apply_soc3_lorentz_boosts(cones, pool.as_deref());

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

        // perform scaling operations for a fixed number of steps
        for _ in 0..settings.equilibrate_max_iter {
            kkt_col_norms_pooled(P, A, dwork, ework, pool.as_deref());

            // Scalar-scaled cones (SOC, PSD, ORE) cannot
            // use elementwise row scaling: scaling rows independently and
            // averaging afterwards lets a tiny row blow up O(1) rows in the
            // same cone to O(scale_max). Using the cone block's infinity norm
            // inside Ruiz keeps all rows <= O(1) and equilibrates `d` against
            // the true cone scaling.
            for (cone, rng) in izip!(cones.iter(), &cones.rng_cones) {
                if !matches!(
                    cone,
                    SupportedCone::ZeroCone(_) | SupportedCone::NonnegativeCone(_)
                ) {
                    let block_max = ework[rng.clone()].norm_inf();
                    ework[rng.clone()].fill(block_max);
                }
            }

            //zero rows or columns should not get scaled
            dwork.scalarop(|x| if x == T::zero() { T::one() } else { x });
            ework.scalarop(|x| if x == T::zero() { T::one() } else { x });

            dwork.rsqrt();
            ework.rsqrt();

            // bound the cumulative scaling
            let bound = |w: &mut [T], s: &[T]| {
                for (w, &s) in izip!(w.iter_mut(), s.iter()) {
                    *w = T::clip(w, scale_min / s, scale_max / s);
                }
            };
            match pool.as_deref() {
                Some(p) if ework.len() >= POOLED_RUIZ_MIN => p.install(|| {
                    use rayon::prelude::*;
                    rayon::join(
                        || {
                            dwork
                                .par_chunks_mut(RUIZ_CHUNK)
                                .zip(d.par_chunks(RUIZ_CHUNK))
                                .for_each(|(w, s)| bound(w, s))
                        },
                        || {
                            ework
                                .par_chunks_mut(RUIZ_CHUNK)
                                .zip(e.par_chunks(RUIZ_CHUNK))
                                .for_each(|(w, s)| bound(w, s))
                        },
                    );
                }),
                _ => {
                    bound(dwork, d);
                    bound(ework, e);
                }
            }

            // Scale the problem data and update the
            // equilibration matrices
            scale_data(P, A, q, b, Some(dwork), ework, pool.as_deref());
            d.hadamard(dwork);
            e.hadamard(ework);

            // Reuse Dwork for the newly scaled P column norms when present.
            let mean_col_norm_P = if P.nnz() == 0 {
                T::zero()
            } else {
                P.col_norms(dwork);
                dwork.mean()
            };
            let inf_norm_q = q.norm_inf();

            if mean_col_norm_P != T::zero() && inf_norm_q != T::zero() {
                let scale_cost = T::max(inf_norm_q, mean_col_norm_P);
                let ctmp = T::recip(scale_cost);
                let ctmp = T::clip(&ctmp, scale_min / equil.c, scale_max / equil.c);

                // scale the penalty terms and overall scaling
                P.scale(ctmp);
                q.scale(ctmp);
                equil.c *= ctmp;
            }
        } //end Ruiz scaling loop

        // fix scalings in cones for which elementwise
        // scaling can't be applied. Rectification should
        //either do nothing or take a convex combination of
        //scalings over a cone, so shouldn't need to check
        //bounds on the scalings here
        if cones.rectify_equilibration(ework, e) {
            // only rescale again if some cones were rectified
            scale_data(P, A, q, b, None, ework, pool.as_deref());
            e.hadamard(ework);
        }

        // update the inverse scaling data
        equil.dinv.scalarop_from(T::recip, d);
        equil.einv.scalarop_from(T::recip, e);
    }

    /// Detect light-cone-aligned `Q_3` cones whose apex row is constant
    /// (`A[r0, :] == 0`, `b[r0] > 0`, `b[r0 + axis] == ±b[r0]`, `b[r0 + other] == 0`)
    /// with tiny spatial row norm `‖A[r0+1..r0+3, :]‖_∞ ≪ b[r0]`, and apply an
    /// power-of-two Lorentz boost `L` (`g = 2^(2p)`) to `(A, b)`.
    /// This balances `s_0 ± s_axis` at the working precision and keeps
    /// `A[r0, :]` proportional to `A[r0 + axis, :]` for automatic 2-row compression.
    fn apply_soc3_lorentz_boosts(
        &mut self,
        cones: &CompositeCone<T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        if !T::IS_MPFR
            || self.sampled_input
            || std::env::var("SDPX_SOC3_AUTO_BOOST").as_deref() == Ok("0")
        {
            return;
        }
        let has_soc3 = cones
            .iter()
            .zip(&cones.rng_cones)
            .any(|(cone, rng)| matches!(cone, SupportedCone::SecondOrderCone(_)) && rng.len() == 3);
        if !has_soc3 {
            return;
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
            return;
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
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut nnz = 0;
        for j in 0..n {
            let first = colptr[j];
            nnz += colptr[j + 1] - first;
            for p in first..colptr[j + 1] {
                let row = rowval[p];
                if let Some(boost) = boosts.get(row_to_boost[row]) {
                    if row == boost.r0 + boost.axis as usize && !apex(p, first, boost).1 {
                        nnz += 1;
                    }
                }
            }
            offsets.push(nnz);
        }
        let mut rows = vec![0; nnz];
        let mut values = vec![T::zero(); nnz];
        let fill = |(start, end, rows, values): (usize, usize, &mut [usize], &mut [T])| {
            let mut out = 0;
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
                            if stored {
                                values[at - 1] = c0 * val;
                            } else {
                                if back != 0 {
                                    rows[out] = rows[at];
                                    values[out] = values[at];
                                }
                                rows[at] = boost.r0;
                                values[at] = c0 * val;
                                out += 1;
                            }
                            ck * val
                        } else {
                            cj * val
                        }
                    };
                    rows[out] = row;
                    values[out] = value;
                    out += 1;
                }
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
        // L b = b on every selected block and b = 0 on shifted orthant
        // rows. Move the old CSC directly into the final certificate.
        let boosted = CscMatrix::new(m, n, offsets, rows, values);
        self.boost_input = Some(Box::new(UnscaledInput {
            A: std::mem::replace(&mut self.A, boosted),
            P: self.P.clone(),
            q: self.q.clone(),
            b: self.b.clone(),
        }));
        self.equilibration.soc3_boosts = boosts;
        self.equilibration.lin_shifts = lin_shifts;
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
    // Large m / wide scalars: tile rows into bounded stripes while keeping a
    // per-column CSC cursor so every nonzero of A is still read exactly once,
    // using all `workers` within <= 128 MiB transient scratch.
    let stripe_rows = (budget / (active_parts * elem_bytes).max(1)).clamp(1024, m.max(1));
    let mut cursors: Vec<Vec<usize>> = ranges
        .iter()
        .map(|cols| cols.clone().map(|j| colptr[j]).collect())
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
    for r0 in (0..m).step_by(stripe_rows) {
        let r1 = (r0 + stripe_rows).min(m);
        let len = r1 - r0;
        pool.install(|| {
            lhs_slices
                .par_iter_mut()
                .zip(cursors.par_iter_mut())
                .zip(locals.par_iter_mut())
                .for_each(|(((cols, lhs), cur), row_max)| {
                    row_max[..len].fill(T::zero());
                    for (local_j, j) in cols.clone().enumerate() {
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
    pool: Option<&rayon::ThreadPool>,
) {
    match d {
        Some(d) => {
            P.lrscale(d, d); // P[:,:] = Ds*P*Ds
            lrscale_pooled(A, e, Some(d), pool);
            q.hadamard(d);
        }
        None => {
            lrscale_pooled(A, e, None, pool); // A[:,:] = Es*A
        }
    }
    b.hadamard(e);
}

// Ruiz rescaling of a large high-precision A is O(nnz) independent entry
// updates per pass. Column ranges of equal nnz run on the cone pool with the
// same per-entry expression as `lrscale`/`lscale`, so results are bitwise
// identical to the serial path.
fn lrscale_pooled<T: FloatT>(
    A: &mut CscMatrix<T>,
    l: &[T],
    r: Option<&[T]>,
    pool: Option<&rayon::ThreadPool>,
) {
    use rayon::prelude::*;
    let nnz = A.nzval.len();
    let workers = pool.map_or(1, |p| p.current_num_threads());
    // Below this size the serial loop is cheaper than dispatch.
    if workers <= 1 || nnz < 1 << 16 {
        match r {
            Some(r) => A.lrscale(l, r),
            None => A.lscale(l),
        }
        return;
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
    pool.unwrap().install(|| {
        parts.into_par_iter().for_each(|(cols, vals)| {
            let base = colptr[cols.start];
            for c in cols {
                let range = colptr[c] - base..colptr[c + 1] - base;
                let rows = &rowval[colptr[c]..colptr[c + 1]];
                match r {
                    Some(r) => {
                        for (val, row) in vals[range].iter_mut().zip(rows) {
                            *val *= l[*row] * r[c];
                        }
                    }
                    None => {
                        for (val, row) in vals[range].iter_mut().zip(rows) {
                            *val *= l[*row];
                        }
                    }
                }
            }
        });
    });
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
}
