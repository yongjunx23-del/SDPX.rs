//! Forward/adjoint operator application, MPI block sharding, and per-caller
//! [`SampledWorkspace`] scratch for [`SampledOperator`].
use super::*;

#[cfg(feature = "serde")]
impl<T: FloatT> JsonProblem<T> {
    /// Accumulate `y += A*x` and `w += A'*z` for an already validated input.
    /// Borrow the unscaled matrix and use just one block's scratch at a time.
    /// Intended for a final audit, not repeated Newton products.
    pub fn accumulate_products(&self, y: &mut [T], w: &mut [T], x: &[T], z: &[T]) {
        self.A.gemv(y, x, T::one(), T::one());
        self.A.t().gemv(w, z, T::one(), T::one());
        for b in &self.sampled {
            let mut temp = SampledBlockWorkspace::new(b, Arc::new(SampledBlockConstants::new(b)));
            temp.forward_terms(b, x, T::one(), |i, v| y[b.row_start + i] += v);
            temp.adjoint_terms(b, block_rows(b, z), T::one(), |i, v| {
                w[b.column_start + i] += v
            });
        }
    }
}

impl<T: FloatT> SampledOperator<T> {
    /// y <- alpha*A*x + beta*y, using persistent per-block scratch.
    pub fn apply(&self, y: &mut [T], x: &[T], alpha: T, beta: T, work: &mut SampledWorkspace<T>) {
        assert_eq!(y.len(), self.linear.m);
        assert_eq!(x.len(), self.linear.n);
        assert_eq!(work.blocks.len(), self.blocks.len());
        self.linear.gemv(y, x, alpha, beta);
        if alpha == T::zero() {
            return;
        }
        for (b, w) in self.blocks.iter().zip(&mut work.blocks) {
            w.forward_terms(b, x, alpha, |i, term| y[b.row_start + i] += term);
        }
    }

    /// y <- alpha*A'*x + beta*y. Shared columns accumulate in block order.
    pub fn apply_transpose(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        work: &mut SampledWorkspace<T>,
    ) {
        assert_eq!(y.len(), self.linear.n);
        assert_eq!(x.len(), self.linear.m);
        assert_eq!(work.blocks.len(), self.blocks.len());
        self.linear.t().gemv(y, x, alpha, beta);
        if alpha == T::zero() {
            return;
        }
        for (b, w) in self.blocks.iter().zip(&mut work.blocks) {
            w.adjoint_terms(b, block_rows(b, x), alpha, |i, term| {
                y[b.column_start + i] += term
            });
        }
    }
    pub(crate) fn apply_with_pool(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) {
        self.apply_forward(y, x, alpha, beta, work, pool, true);
    }

    /// `apply_with_pool` that, under MPI, leaves only this rank's sampled
    /// block rows (and the linear rows) valid in `y`, skipping the exchange;
    /// the caller gathers its own combined result over the same partition.
    pub(crate) fn apply_owned_with_pool(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) {
        self.apply_forward(y, x, alpha, beta, work, pool, false);
    }

    /// Per-rank `(first block, count)` for the sharded products: the
    /// workspace's assigned partition (shared with the caller's scaling)
    /// or an even split.
    fn rank_parts(
        &self,
        work: &SampledWorkspace<T>,
        world: crate::mpi::World,
    ) -> Vec<(usize, usize)> {
        work.parts.clone().unwrap_or_else(|| {
            let costs: Vec<u64> = self
                .blocks
                .iter()
                .map(|b| b.scheduled_work().min(u64::MAX as u128).max(1) as u64)
                .collect();
            crate::mpi::cost_ranges(&costs, world.size())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_forward(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
        gather: bool,
    ) {
        if !work.parallel_eligible(self, pool) || alpha == T::zero() {
            return self.apply(y, x, alpha, beta, work);
        }
        assert_eq!(y.len(), self.linear.m);
        assert_eq!(x.len(), self.linear.n);
        assert_eq!(work.blocks.len(), self.blocks.len());
        work.linear_product_in_pool(self, false, y, x, alpha, beta, pool, "sampled.linear.fwd");
        self.forward_blocks(y, x, alpha, work, pool, gather);
    }

    /// Whether the pooled products apply (`apply_with_pool` and
    /// `apply_transpose_with_pool` otherwise take the serial route), so a
    /// caller may run their linear and sampled halves separately:
    /// [`SampledWorkspace::linear_product_in_pool`] first, then
    /// [`Self::forward_blocks_with_pool`] / [`Self::adjoint_blocks_with_pool`].
    pub(crate) fn pooled_halves_apply(
        &self,
        work: &SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) -> bool {
        self.mpi_world().is_none() && work.parallel_eligible(self, pool)
    }

    /// The sampled half of `apply_with_pool` (`alpha != 0`), after the
    /// caller applied the linear half with the same `alpha` and `beta`.
    pub(crate) fn forward_blocks_with_pool(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) {
        debug_assert!(self.pooled_halves_apply(work, pool) && alpha != T::zero());
        self.forward_blocks(y, x, alpha, work, pool, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_blocks(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
        gather: bool,
    ) {
        let workers = pool.map_or(1, |p| p.current_num_threads());
        if self.ordered_rows {
            if let Some(world) = self.mpi_world() {
                // Rank-sharded forward pass. Each rank evaluates a contiguous
                // block range on its own row segment directly in `y` and
                // gathers via zero-copy `gather_subslice`.
                let parts = self.rank_parts(work, world);
                let (b0, len) = parts[world.rank()];
                let block_range = b0..b0 + len;
                let chunks = block_chunks(&self.blocks[block_range.clone()], pool);
                assign_block_ways(&mut work.blocks[block_range.clone()], 0, workers);
                let (row_begin, row_end) = block_row_span(&self.blocks[block_range.clone()]);
                let timer = crate::receipt::start();
                if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1) {
                    pool.install(|| {
                        forward_disjoint(
                            &self.blocks[block_range.clone()],
                            &mut work.blocks[block_range],
                            &mut y[row_begin..row_end],
                            row_begin,
                            x,
                            alpha,
                            chunks,
                        );
                    });
                } else {
                    for (b, w) in self.blocks[block_range.clone()]
                        .iter()
                        .zip(&mut work.blocks[block_range])
                    {
                        let offset = b.row_start - row_begin;
                        forward_leaf(
                            b,
                            w,
                            &mut y[row_begin + offset..row_begin + offset + b.row_count()],
                            x,
                            alpha,
                            1,
                        );
                    }
                }
                crate::receipt::finish("sampled.fwd.local", timer);
                if gather {
                    let gather_ranges: Vec<(usize, usize)> = parts
                        .iter()
                        .map(|&(b0, len)| {
                            if len == 0 {
                                (0, 0)
                            } else {
                                let (begin, end) = block_row_span(&self.blocks[b0..b0 + len]);
                                (begin, end - begin)
                            }
                        })
                        .collect();
                    world.gather_subslice(y, row_begin..row_end, &gather_ranges);
                }
                return;
            }
            let chunks = block_chunks(&self.blocks, pool);
            assign_block_ways(&mut work.blocks, 0, workers);
            pool.unwrap().install(|| {
                forward_disjoint(&self.blocks, &mut work.blocks, y, 0, x, alpha, chunks);
            });
            return;
        }
        let world = self.mpi_world();
        let parts = world.map(|w| self.rank_parts(work, w));
        let active = match (&parts, world) {
            (Some(parts), Some(w)) => parts[w.rank()].0..parts[w.rank()].0 + parts[w.rank()].1,
            _ => 0..self.blocks.len(),
        };
        let chunks = block_chunks(&self.blocks[active.clone()], pool);
        let local_timer = crate::receipt::start();
        assign_block_ways(&mut work.blocks[active.clone()], 0, workers);
        let run_block = |(b, w): (&SampledBlock<T>, &mut SampledBlockWorkspace<T>)| {
            if b.basis_cols == 0 {
                return;
            }
            let (ways, start) = (w.ways[0], std::time::Instant::now());
            with_split_hint(ways, || {
                let mut terms = std::mem::take(&mut w.forward);
                terms.resize(b.row_count(), T::zero());
                if chunks > 1 {
                    // `forward_leaf` accumulates into the slice, so the reused
                    // workspace buffer must start from zero on every call.
                    terms.fill(T::zero());
                    forward_leaf(b, w, &mut terms[..], x, alpha, chunks);
                } else {
                    w.forward_terms(b, x, alpha, |i, term| terms[i] = term);
                }
                w.forward = terms;
            });
            // Work, not wall time, so a split block keeps its ways.
            w.cost[0] = start.elapsed().as_secs_f64() * ways as f64;
        };
        if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1) {
            pool.install(|| {
                self.blocks[active.clone()]
                    .par_iter()
                    .zip(work.blocks[active.clone()].par_iter_mut())
                    .for_each(run_block)
            });
        } else {
            self.blocks[active.clone()]
                .iter()
                .zip(work.blocks[active.clone()].iter_mut())
                .for_each(run_block);
        }
        crate::receipt::finish("sampled.fwd.local", local_timer);
        if world.is_some() && !gather {
            for (b, w) in self.blocks[active.clone()].iter().zip(&work.blocks[active]) {
                if b.basis_cols == 0 {
                    continue;
                }
                for (i, term) in w.forward[..b.row_count()].iter().enumerate() {
                    y[b.row_start + i] += *term;
                }
            }
            return;
        }
        if let Some(world) = world {
            // Gather per-block terms in block order; column ranges may
            // overlap, so the exchange layout is a per-block concatenation.
            let offsets = term_offsets(&self.blocks, SampledBlock::row_count);
            let gather_ranges: Vec<(usize, usize)> = parts
                .as_ref()
                .unwrap()
                .iter()
                .map(|&(b0, len)| (offsets[b0], offsets[b0 + len] - offsets[b0]))
                .collect();
            let (t0, t1) = (offsets[active.start], offsets[active.end]);
            let mut local = Vec::with_capacity(t1 - t0);
            for (b, w) in self.blocks[active.clone()].iter().zip(&work.blocks[active]) {
                let n = b.row_count();
                if b.basis_cols == 0 {
                    local.resize(local.len() + n, T::zero());
                } else {
                    local.extend_from_slice(&w.forward[..n]);
                }
            }
            debug_assert_eq!(local.len(), t1 - t0);
            let mut all = vec![T::zero(); *offsets.last().unwrap()];
            world.gather_slice(&local, &gather_ranges, &mut all);
            for (b, off) in self.blocks.iter().zip(&offsets) {
                if b.basis_cols == 0 {
                    continue;
                }
                for (i, &term) in all[*off..*off + b.row_count()].iter().enumerate() {
                    y[b.row_start + i] += term;
                }
            }
            return;
        }
        for (b, w) in self.blocks.iter().zip(&work.blocks) {
            if b.basis_cols == 0 {
                continue;
            }
            for (i, term) in w.forward.iter().enumerate() {
                y[b.row_start + i] += *term;
            }
        }
    }

    pub(crate) fn apply_transpose_with_pool(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) {
        if !work.parallel_eligible(self, pool) || alpha == T::zero() {
            return self.apply_transpose(y, x, alpha, beta, work);
        }
        assert_eq!(y.len(), self.linear.n);
        assert_eq!(x.len(), self.linear.m);
        assert_eq!(work.blocks.len(), self.blocks.len());
        work.linear_product_in_pool(self, true, y, x, alpha, beta, pool, "sampled.linear.adj");
        self.adjoint_blocks(y, x, alpha, work, pool);
    }

    /// The sampled half of `apply_transpose_with_pool` (`alpha != 0`), after
    /// the caller applied the linear half with the same `alpha` and `beta`.
    pub(crate) fn adjoint_blocks_with_pool(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) {
        debug_assert!(self.pooled_halves_apply(work, pool) && alpha != T::zero());
        self.adjoint_blocks(y, x, alpha, work, pool);
    }

    fn adjoint_blocks(
        &self,
        y: &mut [T],
        x: &[T],
        alpha: T,
        work: &mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) {
        let world = self.mpi_world();
        let parts = world.map(|w| self.rank_parts(work, w));
        let active = match (&parts, world) {
            (Some(parts), Some(w)) => parts[w.rank()].0..parts[w.rank()].0 + parts[w.rank()].1,
            _ => 0..self.blocks.len(),
        };
        let workers = pool.map_or(1, |p| p.current_num_threads());
        let chunks = block_chunks(&self.blocks[active.clone()], pool);
        let local_timer = crate::receipt::start();
        assign_block_ways(&mut work.blocks[active.clone()], 1, workers);
        let run_block = |(b, w): (&SampledBlock<T>, &mut SampledBlockWorkspace<T>)| {
            if b.basis_cols == 0 {
                return;
            }
            let (ways, start) = (w.ways[1], std::time::Instant::now());
            with_split_hint(ways, || {
                adjoint_leaf(b, w, block_rows(b, x), alpha, chunks);
            });
            // Work, not wall time, so a split block keeps its ways.
            w.cost[1] = start.elapsed().as_secs_f64() * ways as f64;
        };
        if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1) {
            pool.install(|| {
                self.blocks[active.clone()]
                    .par_iter()
                    .zip(work.blocks[active.clone()].par_iter_mut())
                    .for_each(run_block)
            });
        } else {
            self.blocks[active.clone()]
                .iter()
                .zip(work.blocks[active.clone()].iter_mut())
                .for_each(run_block);
        }
        crate::receipt::finish("sampled.adj.local", local_timer);
        self.add_block_adjoints(y, work);
    }

    /// Add terms in descriptor order, including shared variable ranges.
    /// Complete all local jobs before the MPI thread exchanges the terms.
    pub(crate) fn add_block_adjoints(&self, y: &mut [T], work: &SampledWorkspace<T>) {
        if let Some(world) = self.mpi_world() {
            let parts = self.rank_parts(work, world);
            let (b0, len) = parts[world.rank()];
            let offsets = term_offsets(&self.blocks, SampledBlock::column_count);
            let mut all = Vec::new();
            world.gather_blocks(&parts, &offsets, &mut all, |local| {
                for i in b0..b0 + len {
                    let b = &self.blocks[i];
                    let n = b.column_count();
                    let slot = &mut local[offsets[i]..offsets[i + 1]];
                    if b.basis_cols == 0 {
                        slot.fill(T::zero());
                    } else {
                        slot.copy_from_slice(&work.blocks[i].adjoint[..n]);
                    }
                }
            });
            for (b, off) in self.blocks.iter().zip(&offsets) {
                if b.basis_cols != 0 {
                    for (i, &term) in all[*off..*off + b.column_count()].iter().enumerate() {
                        y[b.column_start + i] += term;
                    }
                }
            }
            return;
        }
        for (b, w) in self.blocks.iter().zip(&work.blocks) {
            if b.basis_cols == 0 {
                continue;
            }
            for (i, term) in w.adjoint.iter().enumerate() {
                y[b.column_start + i] += *term;
            }
        }
    }

    pub(crate) fn aligned_jobs(&self, work: &SampledWorkspace<T>) -> bool {
        self.ordered_rows && work.parts.is_some()
    }

    /// The sampled halves of a pooled residual's two products as one job per
    /// block, for the caller's queue: job `i` evaluates block `i`'s adjoint
    /// terms of `adjoint_alpha·Aᵀz` (added to `y` afterwards by
    /// [`Self::add_block_adjoints`]) and adds its terms of `forward_alpha·Ax`
    /// to its own rows of `ez`. Each block's arithmetic is that of
    /// `adjoint_blocks_with_pool` and `forward_blocks_with_pool`; jobs carry
    /// their last measured seconds and row count for ordering. `None` where
    /// those take another path (unaligned ranks, unordered rows, serial pool).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn block_product_jobs<'a>(
        &'a self,
        ez: &'a mut [T],
        x: &'a [T],
        z: &'a [T],
        adjoint_alpha: T,
        forward_alpha: T,
        work: &'a mut SampledWorkspace<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) -> Option<Vec<crate::algebra::Job<'a>>> {
        if !self.ordered_rows
            || adjoint_alpha == T::zero()
            || forward_alpha == T::zero()
            || !(self.aligned_jobs(work) || self.pooled_halves_apply(work, pool))
        {
            return None;
        }
        let active = if let Some(world) = self.mpi_world() {
            let (i, len) = work.parts.as_ref()?[world.rank()];
            i..i + len
        } else {
            0..self.blocks.len()
        };
        let blocks = &self.blocks[active.clone()];
        let work = &mut work.blocks[active];
        let chunks = block_chunks(blocks, pool);
        let workers = pool?.current_num_threads();
        assign_block_ways(work, 0, workers);
        assign_block_ways(work, 1, workers);
        let mut jobs = Vec::with_capacity(blocks.len());
        let mut rest = ez;
        let mut at = 0;
        for (b, w) in blocks.iter().zip(work) {
            if b.basis_cols == 0 {
                continue;
            }
            let tail = std::mem::take(&mut rest).split_at_mut(b.row_start - at).1;
            let (rows, tail) = tail.split_at_mut(b.row_count());
            rest = tail;
            at = b.row_start + b.row_count();
            let (seconds, len) = (w.residual_cost, rows.len());
            let job = move || {
                let start = std::time::Instant::now();
                let ways1 = w.ways[1];
                with_split_hint(ways1, || {
                    adjoint_leaf(b, w, block_rows(b, z), adjoint_alpha, chunks)
                });
                // Work, not wall time, so a split block keeps its ways.
                let t_adj = start.elapsed().as_secs_f64();
                w.cost[1] = t_adj * ways1 as f64;
                let t_fwd0 = std::time::Instant::now();
                let ways0 = w.ways[0];
                with_split_hint(ways0, || forward_leaf(b, w, rows, x, forward_alpha, chunks));
                w.cost[0] = t_fwd0.elapsed().as_secs_f64() * ways0 as f64;
                w.residual_cost = start.elapsed().as_secs_f64();
            };
            jobs.push((seconds, len, Box::new(job) as Box<dyn FnOnce() + Send + 'a>));
        }
        Some(jobs)
    }

    /// |A| |x| for this block. Use the ordinary forward kernel at T
    /// precision with nonnegative factors and no signed basis cache.
    pub(crate) fn block_forward_abs(&self, block: usize, x: &[T]) -> Vec<T> {
        let mut b = self.blocks[block].clone();
        let mut out = vec![T::zero(); b.row_count()];
        for v in b.basis.iter_mut().chain(&mut b.weights) {
            *v = v.abs();
        }
        let values: Vec<T> = x[b.column_start..b.column_start + b.column_count()]
            .iter()
            .map(|v| v.abs())
            .collect();
        b.column_start = 0;
        let extreme = compute_extreme_basis_cols(&b);
        SampledBlockWorkspace::forward_cached(&b, &extreme, &values, T::one(), None, |i, term| {
            out[i] = term
        });
        out
    }
}

/// Block `b`'s adjoint terms `alpha·A_bᵀ·x` into `w.adjoint`, where `x` are
/// the block's own rows: the pooled transpose leaf.
pub(super) fn adjoint_leaf<T: FloatT>(
    b: &SampledBlock<T>,
    w: &mut SampledBlockWorkspace<T>,
    x: &[T],
    alpha: T,
    chunks: usize,
) {
    if b.basis_cols == 0 {
        return;
    }
    let mut terms = std::mem::take(&mut w.adjoint);
    terms.resize(b.column_count(), T::zero());
    let x_extreme = slice_has_extreme_operand(x);
    if exact_adjoint_applies(b)
        && w.constants.extreme_cols(b).is_empty()
        && !block_has_extreme_weights(b)
        && !x_extreme
        && !scalar_is_extreme_weight(alpha)
    {
        if chunks > 1 && b.dim > 1 {
            w.adjoint_terms_exact_parallel(b, x, alpha, &mut terms[..]);
        } else {
            w.adjoint_terms(b, x, alpha, |i, term| terms[i] = term);
        }
        w.adjoint = terms;
        return;
    }
    if chunks > 1 {
        // The split writer assigns into a reused workspace
        // buffer, so clear the previous call's contents first.
        terms.fill(T::zero());
        let h = b.basis_rows;
        let kmax = b.basis_cols;
        let inv_sqrt2 = if h > 0 && (h > 1 || b.dim > 1) {
            T::FRAC_1_SQRT_2()
        } else {
            T::zero()
        };
        let q = BorrowedMatrix {
            size: (h, kmax),
            data: b.basis.as_slice(),
            phantom: std::marker::PhantomData,
        };
        let (wdiag, extreme) = w.constants.wdiag_and_extreme(b);
        with_panels(h, kmax, |square, panel| {
            adjoint_split_chunks(
                b,
                &q,
                wdiag,
                extreme,
                x,
                alpha,
                0..b.dim,
                &mut terms[..],
                inv_sqrt2,
                chunks,
                square,
                panel,
            )
        });
    } else {
        w.adjoint_terms(b, x, alpha, |i, term| terms[i] = term);
    }
    w.adjoint = terms;
}

pub(super) struct SampledBlockWorkspace<T> {
    /// Last measured work (seconds × ways) of the pooled forward [0] and
    /// adjoint [1] product, and the ways granted for the next call
    /// (measured load balancing, see `assign_block_ways`).
    pub(super) cost: [f64; 2],
    pub(super) ways: [usize; 2],
    /// Last measured seconds of this block's residual job (adjoint then
    /// forward, [`SampledOperator::block_product_jobs`]).
    residual_cost: f64,
    // Lazy contribution storage: validated disjoint row ranges bound all
    // forward slices by m; adjoint slices total the primitive column counts.
    pub(super) forward: Vec<T>,
    pub(super) adjoint: Vec<T>,
    /// Immutable basis-derived coefficients shared by every workspace for the
    /// same operator. Mutable panels and all input-dependent residue state stay
    /// in this workspace.
    pub(super) constants: Arc<SampledBlockConstants<T>>,
    /// Exact-quadratic outputs or one weighted basis column for absolute terms.
    dvec: Vec<T>,
    /// Residues of the basis `Q` for the forward `panel·Qᵀ` and the exact
    /// adjoint; `Q` is fixed per solve. Only the KKT's workspace enables them
    /// (`enable_basis_caches`), so short-lived workspaces stay small.
    pub(super) q_fwd_cache: Option<ResidueCache>,
    pub(super) q_adj_cache: Option<ResidueCache>,
}
impl<T: FloatT> SampledBlockWorkspace<T> {
    fn new(b: &SampledBlock<T>, constants: Arc<SampledBlockConstants<T>>) -> Self {
        if !exact_adjoint_applies(b) {
            let _ = constants.wdiag_and_extreme(b);
        }
        SampledBlockWorkspace {
            forward: Vec::new(),
            adjoint: Vec::new(),
            constants,
            dvec: Vec::new(),
            q_fwd_cache: None,
            q_adj_cache: None,
            cost: [0.0; 2],
            residual_cost: 0.0,
            ways: [1; 2],
        }
    }

    pub(super) fn forward_terms(
        &mut self,
        b: &SampledBlock<T>,
        x: &[T],
        alpha: T,
        store: impl FnMut(usize, T),
    ) {
        let extreme = self.constants.extreme_cols(b);
        Self::forward_cached(b, extreme, x, alpha, self.q_fwd_cache.as_mut(), store);
    }

    fn forward_cached(
        b: &SampledBlock<T>,
        extreme: &[bool],
        x: &[T],
        alpha: T,
        mut cache: Option<&mut ResidueCache>,
        mut store: impl FnMut(usize, T),
    ) {
        let h = b.basis_rows;
        let kmax = b.basis_cols;
        if kmax == 0 {
            return;
        }
        let sqrt2 = if h > 1 { T::SQRT_2() } else { T::zero() };
        let inv_sqrt2 = if h > 0 && b.dim > 1 {
            T::FRAC_1_SQRT_2()
        } else {
            T::zero()
        };
        let q = BorrowedMatrix {
            size: (h, kmax),
            data: b.basis.as_slice(),
            phantom: std::marker::PhantomData,
        };
        with_panels(h, kmax, |square: &mut Matrix<T>, panel: &mut Matrix<T>| {
            for s in 0..b.dim {
                for r in 0..=s {
                    forward_pair(
                        b,
                        &q,
                        extreme,
                        x,
                        alpha,
                        s,
                        r,
                        sqrt2,
                        inv_sqrt2,
                        square,
                        panel,
                        cache.as_deref_mut(),
                        &mut store,
                    );
                }
            }
        });
    }
    /// Exact RNS quadratic adjoint for a single `(s, r)` pair (`r <= s`),
    /// sharing `self.q_adj_cache` across all pairs of the block.
    fn adjoint_exact_pair(
        &mut self,
        b: &SampledBlock<T>,
        x: &[T],
        alpha: T,
        s: usize,
        r: usize,
        inv_sqrt2: T,
        mut store: impl FnMut(usize, T),
    ) -> bool {
        let p = (triangular_number(s) + r) * b.basis_cols;
        adjoint_exact_pair_with_cache(
            b,
            x,
            alpha,
            s,
            r,
            inv_sqrt2,
            &mut self.dvec,
            self.q_adj_cache.as_mut(),
            |k, v| store(p + k, v),
        )
    }

    /// Parallel exact RNS adjoint across all `(s, r)` pairs when `b.dim > 1`
    /// and workers are available (`chunks > 1`). Warms `self.q_adj_cache` on
    /// pair `(0, 0)` first so workers clone the `Arc`-backed cache handle
    /// without re-encoding `Q`.
    fn adjoint_terms_exact_parallel(
        &mut self,
        b: &SampledBlock<T>,
        x: &[T],
        alpha: T,
        out: &mut [T],
    ) {
        let (h, kmax) = (b.basis_rows, b.basis_cols);
        if kmax == 0 {
            return;
        }
        let inv_sqrt2 = if h > 0 && (h > 1 || b.dim > 1) {
            T::FRAC_1_SQRT_2()
        } else {
            T::zero()
        };
        // Pair (0, 0) populates `q_adj_cache` before workers share it.
        if !adjoint_exact_pair_with_cache(
            b,
            x,
            alpha,
            0,
            0,
            inv_sqrt2,
            &mut self.dvec,
            self.q_adj_cache.as_mut(),
            |k, v| out[k] = v,
        ) {
            let (wdiag, extreme) = self.constants.wdiag_and_extreme(b);
            for k in 0..kmax {
                out[k] = diag_adjoint_term(b, wdiag, extreme, x, alpha, 0, 0, k);
            }
        }
        let pairs: Vec<(usize, usize)> = (1..b.dim)
            .flat_map(|s| (0..=s).map(move |r| (s, r)))
            .collect();
        let cache_proto = self.q_adj_cache.clone();
        let constants = &self.constants;
        out[kmax..]
            .par_chunks_exact_mut(kmax)
            .zip(pairs.par_iter())
            .for_each_init(
                || (Vec::<T>::with_capacity(kmax), cache_proto.clone()),
                |(dvec, cache), (slice, &(s, r))| {
                    if !adjoint_exact_pair_with_cache(
                        b,
                        x,
                        alpha,
                        s,
                        r,
                        inv_sqrt2,
                        dvec,
                        cache.as_mut(),
                        |k, v| slice[k] = v,
                    ) {
                        let p = (triangular_number(s) + r) * kmax;
                        if r == s {
                            let (wdiag, extreme) = constants.wdiag_and_extreme(b);
                            for k in 0..kmax {
                                slice[k] = diag_adjoint_term(b, wdiag, extreme, x, alpha, s, p, k);
                            }
                        } else {
                            let extreme = constants.extreme_cols(b);
                            let q = BorrowedMatrix {
                                size: (h, kmax),
                                data: b.basis.as_slice(),
                                phantom: std::marker::PhantomData,
                            };
                            with_panels(
                                h,
                                kmax,
                                |square: &mut Matrix<T>, panel: &mut Matrix<T>| {
                                    offdiag_pair_dots(
                                        b,
                                        &q,
                                        extreme,
                                        x,
                                        alpha,
                                        h,
                                        s,
                                        r,
                                        p,
                                        inv_sqrt2,
                                        square,
                                        panel,
                                        |k, v| slice[k] = v,
                                    );
                                },
                            );
                        }
                    }
                },
            );
    }

    pub(super) fn adjoint_terms(
        &mut self,
        b: &SampledBlock<T>,
        x: &[T],
        alpha: T,
        mut store: impl FnMut(usize, T),
    ) {
        let h = b.basis_rows;
        let kmax = b.basis_cols;
        if kmax == 0 {
            return;
        }
        let inv_sqrt2 = if h > 0 && (h > 1 || b.dim > 1) {
            T::FRAC_1_SQRT_2()
        } else {
            T::zero()
        };
        let x_extreme = slice_has_extreme_operand(x);
        if exact_adjoint_applies(b)
            && self.constants.extreme_cols(b).is_empty()
            && !block_has_extreme_weights(b)
            && !x_extreme
            && !scalar_is_extreme_weight(alpha)
        {
            let mut missed_diag = Vec::new();
            let mut missed_offdiag = Vec::new();
            for s in 0..b.dim {
                for r in 0..=s {
                    if !self.adjoint_exact_pair(b, x, alpha, s, r, inv_sqrt2, &mut store) {
                        if r == s {
                            missed_diag.push(s);
                        } else {
                            missed_offdiag.push((s, r));
                        }
                    }
                }
            }
            if missed_diag.is_empty() && missed_offdiag.is_empty() {
                return;
            }
            if !missed_diag.is_empty() {
                let (wdiag, extreme) = self.constants.wdiag_and_extreme(b);
                for s in missed_diag {
                    let p = (triangular_number(s) + s) * kmax;
                    for k in 0..kmax {
                        store(
                            p + k,
                            diag_adjoint_term(b, wdiag, extreme, x, alpha, s, p, k),
                        );
                    }
                }
            }
            if !missed_offdiag.is_empty() {
                let extreme = self.constants.extreme_cols(b);
                let q = BorrowedMatrix {
                    size: (h, kmax),
                    data: b.basis.as_slice(),
                    phantom: std::marker::PhantomData,
                };
                with_panels(h, kmax, |square: &mut Matrix<T>, panel: &mut Matrix<T>| {
                    for (s, r) in missed_offdiag {
                        let p = (triangular_number(s) + r) * kmax;
                        offdiag_pair_dots(
                            b,
                            &q,
                            extreme,
                            x,
                            alpha,
                            h,
                            s,
                            r,
                            p,
                            inv_sqrt2,
                            square,
                            panel,
                            |k, v| store(p + k, v),
                        );
                    }
                });
            }
            return;
        }
        let q = BorrowedMatrix {
            size: (h, kmax),
            data: b.basis.as_slice(),
            phantom: std::marker::PhantomData,
        };
        let (wdiag, extreme) = self.constants.wdiag_and_extreme(b);
        if b.dim == 1 {
            // Scalar blocks have only the diagonal pair: no panel scratch.
            for k in 0..kmax {
                store(k, diag_adjoint_term(b, wdiag, extreme, x, alpha, 0, 0, k));
            }
            return;
        }
        with_panels(h, kmax, |square: &mut Matrix<T>, panel: &mut Matrix<T>| {
            for s in 0..b.dim {
                adjoint_pairs(
                    b,
                    &q,
                    wdiag,
                    extreme,
                    x,
                    alpha,
                    s,
                    0..=s,
                    inv_sqrt2,
                    square,
                    panel,
                    &mut store,
                );
            }
        });
    }
}
/// Exact RNS quadratic adjoint helper for one `(s, r)` pair (`r <= s`).
#[allow(clippy::too_many_arguments)]
fn adjoint_exact_pair_with_cache<T: FloatT>(
    b: &SampledBlock<T>,
    x: &[T],
    alpha: T,
    s: usize,
    r: usize,
    inv_sqrt2: T,
    dvec: &mut Vec<T>,
    cache: Option<&mut ResidueCache>,
    mut store: impl FnMut(usize, T),
) -> bool {
    let (h, kmax) = (b.basis_rows, b.basis_cols);
    let p = (triangular_number(s) + r) * kmax;
    dvec.resize(kmax, T::zero());
    if r == s {
        let ok = if b.dim == 1 {
            T::xsvec_quadratic_exact(
                h,
                kmax,
                &b.basis,
                false,
                &x[..triangular_number(h)],
                T::SQRT_2(),
                None,
                &mut dvec[..kmax],
                cache,
            )
        } else {
            crate::algebra::scratch::with_scratch(|x_sub: &mut Vec<T>| {
                let trih = triangular_number(h);
                x_sub.resize(trih, T::zero());
                let mut idx = 0usize;
                for j in 0..h {
                    let col = triangular_number(s * h + j) + s * h;
                    x_sub[idx..idx + j + 1].copy_from_slice(&x[col..col + j + 1]);
                    idx += j + 1;
                }
                T::xsvec_quadratic_exact(
                    h,
                    kmax,
                    &b.basis,
                    false,
                    &x_sub[..trih],
                    T::SQRT_2(),
                    None,
                    &mut dvec[..kmax],
                    cache,
                )
            })
        };
        if !ok {
            return false;
        }
        for k in 0..kmax {
            store(k, alpha * b.weights[p + k] * dvec[k]);
        }
        true
    } else {
        // Off-diagonal (r < s): q_k^T S_rs q_k = inv_sqrt2 * [Σ_i x_ii q_ik^2
        // + Σ_{i<j} (x_ij + x_ji) q_ik q_jk]. Passing 0.5*(x_ij + x_ji) with
        // scale = 2 hits the exact integer_two fast path with zero extra rounding.
        let half: T = (0.5).as_T();
        let two = T::one() + T::one();
        let ok = crate::algebra::scratch::with_scratch(|x_sym: &mut Vec<T>| {
            let trih = triangular_number(h);
            x_sym.resize(trih, T::zero());
            let mut idx = 0usize;
            for j in 0..h {
                let col_sj = triangular_number(s * h + j) + r * h;
                for i in 0..j {
                    let col_si = triangular_number(s * h + i) + r * h;
                    x_sym[idx] = (x[col_sj + i] + x[col_si + j]) * half;
                    idx += 1;
                }
                x_sym[idx] = x[col_sj + j];
                idx += 1;
            }
            T::xsvec_quadratic_exact(
                h,
                kmax,
                &b.basis,
                false,
                &x_sym[..trih],
                two,
                None,
                &mut dvec[..kmax],
                cache,
            )
        });
        if !ok {
            return false;
        }
        let a_scale = alpha * inv_sqrt2;
        for k in 0..kmax {
            store(k, a_scale * b.weights[p + k] * dvec[k]);
        }
        true
    }
}

/// Mutable scratch is owned by one caller, independently of shared metadata.
pub struct SampledWorkspace<T> {
    pub(super) blocks: Vec<SampledBlockWorkspace<T>>,
    // Row/column lanes for the ordinary CSC part. The plan is built once from
    // the immutable pattern and reconfigured only when the pool width changes.
    pub(super) linear_plan: SparseParallel,
    pub(super) linear_plan_workers: usize,
    // Rows of the linear part holding entries.
    linear_active: Option<Vec<usize>>,
    // Rank block partition shared with the caller's scaling (MPI).
    parts: Option<Vec<(usize, usize)>>,
}

/// Construct the immutable diagonal table using the historical operation
/// order.  The result is installed in the operator's per-block `OnceLock` by
/// the first workspace and then borrowed by all later workspaces.
/// Whether a block's adjoint pairs use the exact residue quadratic form
/// (sharing `q_adj_cache` across all pairs; no `wdiag` table needed).
pub(super) fn exact_adjoint_applies<T: FloatT>(b: &SampledBlock<T>) -> bool {
    T::residue_blas_applies(b.basis_rows, b.basis_cols, b.basis_rows)
}

/// Measured load balancing (SDPB 2.0 §2.2.2): a block whose last measured
/// work for product `slot` exceeds a worker's share gets `floor(work/share)`
/// ways (at most 8) for its residue products; the others stay serial.
pub(super) fn assign_block_ways<T>(
    work: &mut [SampledBlockWorkspace<T>],
    slot: usize,
    workers: usize,
) {
    let total: f64 = work.iter().map(|w| w.cost[slot]).sum();
    if workers <= 1 || total <= 0.0 {
        return;
    }
    let share = total / workers as f64;
    for w in work.iter_mut() {
        w.ways[slot] = measured_ways(w.cost[slot], share);
    }
}

/// Identify basis columns containing any entry whose unweighted intermediate
/// (`q_i * q_j * z`) risks overflow or underflow. Depends ONLY on the immutable
/// `b.basis` (never on mutable `b.weights` or runtime vectors), so caching in
/// `SampledBlockConstants::extreme_cols` can never go stale across scaling or
/// weight-only sampled refreshes. Returns an empty `Vec` on normal blocks.
pub(super) fn compute_extreme_basis_cols<T: FloatT>(b: &SampledBlock<T>) -> Vec<bool> {
    let h = b.basis_rows;
    let kmax = b.basis_cols;
    let max_safe_q = T::max_value().cbrt().scale_pow2(-8);
    let min_safe_q = T::min_positive_value().cbrt().scale_pow2(8);
    let mut extreme: Vec<bool> = Vec::new();
    for k in 0..kmax {
        let basis_extreme = b.basis[k * h..(k + 1) * h].iter().any(|&v| {
            let av = v.abs();
            av.is_finite() && av > T::zero() && (av > max_safe_q || av < min_safe_q)
        });
        if basis_extreme {
            if extreme.is_empty() {
                extreme.resize(kmax, false);
            }
            extreme[k] = true;
        }
    }
    extreme
}

/// True if a live weight or scalar multiplier `v` risks intermediate overflow
/// or underflow when multiplied outside `mul_scaled_4`.
#[inline]
pub(super) fn scalar_is_extreme_weight<T: FloatT>(v: T) -> bool {
    let av = v.abs();
    if !av.is_finite() || av.is_zero() {
        return false;
    }
    let max_safe_w = T::max_value().sqrt().scale_pow2(-8);
    let min_safe_w = T::min_positive_value().sqrt().scale_pow2(8);
    av > max_safe_w || av < min_safe_w
}

/// True if any weight in `b.weights` is outside the safe unweighted range.
#[inline]
pub(super) fn block_has_extreme_weights<T: FloatT>(b: &SampledBlock<T>) -> bool {
    b.weights.iter().any(|&v| scalar_is_extreme_weight(v))
}

/// True if any runtime vector entry in `x` risks `q_i * q_j * x` overflow or
/// underflow even when `q` itself is in the normal `cbrt` range.
#[inline]
pub(super) fn slice_has_extreme_operand<T: FloatT>(x: &[T]) -> bool {
    let max_safe_x = T::max_value().cbrt().scale_pow2(-8);
    let min_safe_x = T::min_positive_value().cbrt().scale_pow2(8);
    x.iter().any(|&v| {
        let av = v.abs();
        av.is_finite() && av > T::zero() && (av > max_safe_x || av < min_safe_x)
    })
}

/// True if forward evaluation of pair `p` cannot safely form `w * x` and
/// `(w * x) * q_i * q_j` without risking intermediate overflow or underflow.
#[inline]
pub(super) fn forward_pair_needs_extreme<T: FloatT>(
    b: &SampledBlock<T>,
    extreme_basis: &[bool],
    x: &[T],
    alpha: T,
    p: usize,
) -> bool {
    if !extreme_basis.is_empty() || scalar_is_extreme_weight(alpha) {
        return true;
    }
    let kmax = b.basis_cols;
    let max_safe_wx = T::max_value().cbrt().scale_pow2(-8);
    let min_safe_wx = T::min_positive_value().cbrt().scale_pow2(8);
    for k in 0..kmax {
        let w = b.weights[p + k];
        let xk = x[b.column_start + p + k];
        if w.is_zero() || xk.is_zero() || !w.is_finite() || !xk.is_finite() {
            continue;
        }
        let wx = w * xk;
        let awx = wx.abs();
        if !wx.is_finite() || awx > max_safe_wx || awx < min_safe_wx {
            return true;
        }
    }
    false
}

/// Evaluate `alpha * (coefs · xvals)` with exact dot accumulation:
/// unconditionally uses exact shifted Kulisch accumulation on finite binary64
/// (preventing cancellation sign loss) and exact `T::dot_slices_shifted_parts`
/// + `mul_scaled_4_shifted` on MPFR.
#[inline]
pub(super) fn exact_scaled_dot<T: FloatT>(alpha: T, coefs: &[T], xvals: &[T]) -> T {
    if alpha.is_zero() || coefs.is_empty() {
        return T::zero();
    }
    if alpha.is_finite()
        && coefs.iter().all(|v| v.is_finite())
        && xvals.iter().all(|v| v.is_finite())
    {
        let (dv, sh) = T::dot_slices_shifted_parts(coefs, xvals);
        return crate::solver::default::mul_scaled_4_shifted(alpha, dv, T::one(), T::one(), sh);
    }
    alpha * T::dot_slices(coefs, xvals)
}

#[cold]
#[inline(never)]
fn diag_extreme_term<T: FloatT>(b: &SampledBlock<T>, x: &[T], alpha: T, s: usize, w: T, k: usize) -> T {
    if w.is_zero() || alpha.is_zero() {
        return T::zero();
    }
    let h = b.basis_rows;
    let sqrt2 = if h > 1 { T::SQRT_2() } else { T::one() };
    let q_col = &b.basis[k * h..(k + 1) * h];
    let trih = triangular_number(h);
    let mut coefs = Vec::with_capacity(trih);
    let mut xvals = Vec::with_capacity(trih);
    for j in 0..h {
        let qj = q_col[j];
        if qj.is_zero() {
            continue;
        }
        let col_x = triangular_number(s * h + j) + s * h;
        for i in 0..=j {
            let qi = q_col[i];
            if qi.is_zero() {
                continue;
            }
            let c = if i == j { T::one() } else { sqrt2 };
            coefs.push(crate::solver::default::mul_scaled_4(w, qi, qj, c));
            xvals.push(x[col_x + i]);
        }
    }
    exact_scaled_dot(alpha, &coefs, &xvals)
}

/// Evaluate diagonal adjoint term `alpha * b.weights[p + k] * (q_kᵀ S_ss q_k)`.
/// Normal columns with normal weights and operands use the precomputed `wdiag`
/// flat dot; extreme basis columns, live extreme weights, extreme `alpha`, or
/// extreme runtime `x` compute each weighted coefficient `mul_scaled_4(w, q_ik,
/// q_jk, c_ij)` directly and accumulate via exact dot (`exact_scaled_dot`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn diag_adjoint_term<T: FloatT>(
    b: &SampledBlock<T>,
    wdiag: &[T],
    extreme: &[bool],
    x: &[T],
    alpha: T,
    s: usize,
    p: usize,
    k: usize,
) -> T {
    let h = b.basis_rows;
    let w = b.weights[p + k];
    let use_extreme = extreme.get(k).copied().unwrap_or(false)
        || scalar_is_extreme_weight(w)
        || scalar_is_extreme_weight(alpha)
        || diag_block_has_extreme_x(x, h, s);
    if !use_extreme {
        let dot = diag_pair_dot(x, wdiag, h, s, k);
        let res = alpha * w * dot;
        let min_normal = T::min_positive_value().scale_pow2(4);
        if res.is_finite()
            && (res.abs() >= min_normal || dot.is_zero() || w.is_zero() || alpha.is_zero())
        {
            return res;
        }
    }
    diag_extreme_term(b, x, alpha, s, w, k)
}

#[inline]
fn diag_block_has_extreme_x<T: FloatT>(x: &[T], h: usize, s: usize) -> bool {
    let max_safe_x = T::max_value().cbrt().scale_pow2(-8);
    let min_safe_x = T::min_positive_value().cbrt().scale_pow2(8);
    for j in 0..h {
        let col_x = triangular_number(s * h + j) + s * h;
        for &v in &x[col_x..col_x + j + 1] {
            let av = v.abs();
            if av.is_finite() && av > T::zero() && (av > max_safe_x || av < min_safe_x) {
                return true;
            }
        }
    }
    false
}

pub(super) fn build_wdiag<T: FloatT>(b: &SampledBlock<T>) -> Vec<T> {
    let h = b.basis_rows;
    let trih = triangular_number(h);
    let kmax = b.basis_cols;
    let sqrt2 = if h > 1 { T::SQRT_2() } else { T::zero() };
    let mut wdiag = vec![T::zero(); kmax * trih];
    for k in 0..kmax {
        for j in 0..h {
            for i in 0..=j {
                let c = if i == j { T::one() } else { sqrt2 };
                wdiag[k * trih + triangular_number(j) + i] =
                    c * b.basis[i + k * h] * b.basis[j + k * h];
            }
        }
    }
    wdiag
}

impl<T: FloatT> SampledWorkspace<T> {
    /// Assign the per-rank block partition of the sharded products (MPI);
    /// `None` restores the even split.
    pub(crate) fn set_rank_parts(&mut self, parts: Option<Vec<(usize, usize)>>) {
        self.parts = parts;
    }

    /// Configure the ordinary-product plan for the current pool width. Called
    /// on every pooled product; the lane plan is rebuilt only on width changes.
    #[allow(clippy::too_many_arguments)]
    fn linear_product(
        &mut self,
        operator: &SampledOperator<T>,
        transpose: bool,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        pool: Option<&Arc<rayon::ThreadPool>>,
        site: &'static str,
    ) {
        if self.linear_plan_workers == 0 && crate::receipt::profile_requested() {
            let a = &operator.linear;
            let mut seen = vec![false; a.m];
            for &r in &a.rowval {
                seen[r] = true;
            }
            eprintln!(
                "SAMPLED_LINEAR m={} n={} nnz={} active_rows={}",
                a.m,
                a.n,
                a.nnz(),
                seen.iter().filter(|&&v| v).count()
            );
        }
        let timer = crate::receipt::start();
        let site_timer = crate::receipt::start();
        self.linear_product_inner(operator, transpose, y, x, alpha, beta, pool);
        crate::receipt::finish(site, site_timer);
        crate::receipt::finish("sampled.linear", timer);
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_product_inner(
        &mut self,
        operator: &SampledOperator<T>,
        transpose: bool,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) {
        let workers = pool.map_or(1, |p| p.current_num_threads());
        if workers != self.linear_plan_workers {
            self.linear_plan
                .configure(&operator.linear, pool.map(Arc::clone));
            self.linear_plan_workers = workers;
        }
        if let Some(world) = operator.mpi_world() {
            // Ranks split the outputs (columns, or the leading rows that
            // carry entries) with the same arithmetic as the pooled product.
            if transpose {
                self.linear_plan
                    .product_sharded(&operator.linear, true, y, x, alpha, beta, world);
            } else {
                if self.linear_active.is_none() {
                    self.linear_active = Some(self.linear_plan.active_rows());
                }
                let rows = self.linear_active.as_ref().unwrap();
                self.linear_plan.forward_sharded_active(
                    &operator.linear,
                    y,
                    x,
                    alpha,
                    beta,
                    world,
                    rows,
                );
            }
            return;
        }
        if self.linear_plan_workers > 1 && self.linear_plan.has_lanes() {
            self.linear_plan
                .product(&operator.linear, transpose, y, x, alpha, beta);
            return;
        }
        if transpose {
            operator.linear.t().gemv(y, x, alpha, beta);
        } else {
            operator.linear.gemv(y, x, alpha, beta);
        }
    }

    /// `linear_product` inside `pool` (its lanes split with `rayon::join`,
    /// which must run on the solver's workers, not the global pool).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_product_in_pool(
        &mut self,
        operator: &SampledOperator<T>,
        transpose: bool,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        pool: Option<&Arc<rayon::ThreadPool>>,
        site: &'static str,
    ) {
        // When MPI sharding is active, `product_sharded` / `forward_sharded_active`
        // install only their local compute into `linear_plan`'s Rayon pool and
        // execute MPI collectives on the calling control thread.
        if operator.mpi_world().is_some() {
            self.linear_product(operator, transpose, y, x, alpha, beta, pool, site);
            return;
        }
        match pool {
            Some(pool) if pool.current_num_threads() > 1 => pool.install(|| {
                self.linear_product(operator, transpose, y, x, alpha, beta, Some(pool), site)
            }),
            _ => self.linear_product(operator, transpose, y, x, alpha, beta, None, site),
        }
    }

    pub(crate) fn parallel_eligible(
        &self,
        operator: &SampledOperator<T>,
        pool: Option<&Arc<rayon::ThreadPool>>,
    ) -> bool {
        let mut active = 0;
        let mut max_dim = 0;
        let mut work = 0u128;
        for b in &operator.blocks {
            if b.basis_cols > 0 {
                active += 1;
                max_dim = max_dim.max(b.dim);
                work += b.scheduled_work();
            }
        }
        if operator.mpi_world().is_some() {
            return active > 0;
        }
        if pool.map_or(1, |p| p.current_num_threads()) < 2 {
            return false;
        }
        (active > 1 || (active == 1 && max_dim > 1)) && work >= 8192
    }
    /// Keep residue encodings of every block's basis across calls; for the
    /// long-lived workspace that applies the operator every refinement pass.
    pub(crate) fn enable_basis_caches(&mut self) {
        for w in &mut self.blocks {
            w.q_fwd_cache
                .get_or_insert_with(|| w.constants.basis_residues[0].clone());
            w.q_adj_cache
                .get_or_insert_with(|| w.constants.basis_residues[1].clone());
        }
    }
    /// Allocate reusable product scratch for the supplied operator, reusing
    /// (or building in parallel on `pool`) the operator's shared CSR row graph.
    pub(crate) fn new_with_pool(
        operator: &SampledOperator<T>,
        pool: Option<&rayon::ThreadPool>,
    ) -> Self {
        let linear_plan = match operator.linear_graph(pool) {
            Some(graph) => SparseParallel::from_graph(graph),
            None => SparseParallel::new(&operator.linear),
        };
        Self {
            blocks: operator
                .blocks
                .iter()
                .zip(&operator.constants)
                .map(|(b, constants)| SampledBlockWorkspace::new(b, Arc::clone(constants)))
                .collect(),
            linear_plan,
            linear_plan_workers: 0,
            linear_active: None,
            parts: None,
        }
    }
    /// Allocate reusable product scratch for the supplied operator.
    pub fn new(operator: &SampledOperator<T>) -> Self {
        Self::new_with_pool(operator, None)
    }
}
