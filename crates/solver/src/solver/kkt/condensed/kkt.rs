use super::super::refinement::{step_outcome, Hessenberg, StepOutcome};
use super::*;

impl<T: FloatT> HasLinearSolverInfo for CondensedKKTSolver<T> {
    fn linear_solver_info(&self) -> LinearSolverInfo {
        let mut info = self.reduced.linear_solver_info();
        if let Some(pool) = &self.pool {
            let parallel_kkt = self.sampled.is_some()
                || self
                    .blocks
                    .iter()
                    .any(|b| matches!(b.scaling, Scaling::OreElim(_)))
                || (self.parallel_assembly
                    && (self.n >= 128
                        || self
                            .blocks
                            .iter()
                            .filter(|b| matches!(b.scaling, Scaling::Psd(_)))
                            .count()
                            >= 2));
            if parallel_kkt {
                info.threads = info.threads.max(pool.current_num_threads());
            }
        }
        info.name = if self.sampled.is_some() {
            format!("condensed_sampled_{}", info.name)
        } else {
            format!("condensed_{}", info.name)
        };
        info
    }
}

impl<T: FloatT> KKTSolver<T> for CondensedKKTSolver<T> {
    #[cfg(feature = "serde")]
    fn refresh_sampled(&mut self, operator: Arc<SampledOperator<T>>, new_basis: bool) -> bool {
        if self.sampled.is_none()
            || self.mpi_world().is_some()
            || !self.blocks.iter().all(|b| match &b.scaling {
                Scaling::Psd(p) => p.sampled.is_some(),
                Scaling::Zero => true,
                _ => false,
            })
        {
            return false;
        }
        // All retained rows are equalities, in their original order. Their
        // CSC offsets agree with the equality-only linear operator.
        if !self.reduced.replace_border(&operator.linear().nzval) {
            return false;
        }
        if new_basis {
            // Duplicate-column maps and cached residues depend on Q.
            self.set_sampled_operator(operator);
        } else {
            for b in &mut self.blocks {
                if let Scaling::Psd(p) = &mut b.scaling {
                    p.sampled.as_mut().unwrap().operator = Arc::clone(&operator);
                }
            }
            self.sampled.as_mut().unwrap().0 = operator;
        }
        true
    }
    fn set_sampled_operator(&mut self, operator: Arc<SampledOperator<T>>) {
        self.matching_psd = None;
        // Condense and recover through Rinv and apply H through G. The
        // rank that updates the basis also consumes both inverse products.
        let sparse_schur = self.schur_nnz != triangular_number(self.n);
        for (bi, sampled_block) in operator.blocks().iter().enumerate() {
            if let Some(block) = self
                .blocks
                .iter_mut()
                .find(|b| b.rows.start == sampled_block.row_start)
            {
                if let Scaling::Psd2Elim { rows, .. } = &mut block.scaling {
                    // Upgrade an eliminated 2×2 PSD block back to `Scaling::Psd`
                    // so the sampled operator owns it.
                    let mut union: Vec<usize> = rows.iter().flatten().map(|&(j, _)| j).collect();
                    union.sort_unstable();
                    union.dedup();
                    let mut columns: Vec<Column> = union
                        .into_iter()
                        .map(|index| Column {
                            index,
                            entries: Vec::new(),
                            sparse: false,
                            schur_start: 0,
                            schur_positions: Vec::new(),
                        })
                        .collect();
                    if sparse_schur {
                        let kkt = self.reduced.kkt_matrix();
                        let mut pos_of = vec![0u32; self.n];
                        let index: Vec<usize> = columns.iter().map(|c| c.index).collect();
                        let mut positions: Vec<Vec<u32>> =
                            (0..index.len()).map(|b| vec![0; b + 1]).collect();
                        let mut order: Vec<usize> = (0..index.len()).collect();
                        order.sort_unstable_by_key(|&c| index[c]);
                        for (t, &c) in order.iter().enumerate() {
                            let j = index[c];
                            for (offset, &row) in kkt.rowval[kkt.colptr[j]..kkt.colptr[j + 1]]
                                .iter()
                                .enumerate()
                            {
                                pos_of[row] = offset as u32;
                            }
                            for &m in &order[..=t] {
                                positions[c.max(m)][c.min(m)] = pos_of[index[m]];
                            }
                        }
                        for (col, pos) in columns.iter_mut().zip(positions) {
                            col.schur_start = kkt.colptr[col.index];
                            col.schur_positions = pos;
                        }
                    }
                    block.scaling =
                        Scaling::Psd(Box::new(PsdBlock::from_columns(2, 3, columns, false)));
                    self.eliminated = None;
                }
                if let Scaling::Psd(p) = &mut block.scaling {
                    // Sampled Schur values come from the Gram workspace; the
                    // per-column A entry lists (one record per nonzero) are
                    // only read by the materialized paths.
                    for column in &mut p.columns {
                        column.entries = Vec::new();
                    }
                    // Also release generic plans for partially sampled problems.
                    p.axpy_plans = Vec::new();
                    p.column_groups = Vec::new();
                    p.dense_indices = Vec::new();
                    p.dense_representatives = Vec::new();
                    p.dense_column_map = Vec::new();
                    p.dense_row_first = Vec::new();
                    p.wide_prefix_reads = Vec::new();
                    p.dense_row_offsets = Vec::new();
                    p.dense_vectors = Vec::new();
                    p.dense_acc = Vec::new();
                    p.transform_lanes = Vec::new();
                    p.coefficient_support = Vec::new();
                    p.mpfr_a_blk = Vec::new();
                    p.mpfr_a_cache = ResidueCache::default();
                    p.mpfr_a_ready = false;
                    p.mpfr_v_blk = Vec::new();
                    p.mpfr_gram = Vec::new();
                    p.mat3c = Matrix::zeros(p.Rinv.size());
                    p.Ginv = Matrix::zeros((0, 0));
                    p.ginv_cache = ResidueCache::default();
                    p.sampled = Some(SampledPsd {
                        work: SampledSchurWorkspace::new(sampled_block),
                        pair_lanes: Vec::new(),
                        adjoint: Vec::new(),
                        operator: Arc::clone(&operator),
                        block: bi,
                    });
                }
            }
        }
        let mut work = SampledWorkspace::new(&operator);
        work.enable_basis_caches();
        self.sampled = Some((Arc::clone(&operator), work));
        // Every product now uses the factor operator, including its linear rows.
        self.a_panel = None;
        // With every PSD block sampled and only retained (zero-cone) rows
        // besides, products use the operator's factors and never read this
        // copy's values; keep its structure and release the values.
        let values_needed = self.blocks.iter().any(|b| match &b.scaling {
            Scaling::Psd(p) => p.sampled.is_none(),
            Scaling::Zero => false,
            _ => true,
        });
        if !values_needed {
            self.A.nzval = Vec::new();
            // Single-process products never read the pattern either; only
            // the MPI path shards products over it.
            if self.mpi_world().is_none() {
                self.A.colptr = vec![0; self.A.n + 1];
                self.A.rowval = Vec::new();
            }
        } else {
            assert!(
                !self.A.nzval.is_empty() || self.A.rowval.is_empty(),
                "condensed KKT built without A values needs every PSD block sampled"
            );
        }
        self.prepare_shared_pool();
        self.refresh_parallel_plan();
    }
    fn update(&mut self, cones: &CompositeCone<T>, settings: &CoreSettings<T>) -> bool {
        self.update_partition(cones, settings, true)
    }

    fn setrhs(&mut self, x: &[T], z: &[T]) {
        self.b[..self.n].copy_from_slice(x);
        self.b[self.n..].copy_from_slice(z);
    }

    fn counters(&self) -> crate::solver::kkt::SolveCounters {
        let mut counters = self.reduced.counters();
        counters.rhs_applied = self.counters.rhs_applied;
        counters.batches = self.counters.batches;
        counters.outer_refinements = self.counters.outer_refinements;
        counters
    }

    fn reset_solve(&mut self) {
        self.gmres_continuation = false;
        self.scaled_valid.fill(false);
        self.preimage_valid.fill(false);
        self.counters = Default::default();
        self.reduced.reset_solve();
    }

    fn scaled_solution(&self, column: usize) -> Option<&[T]> {
        self.scaled_valid
            .get(column)
            .copied()
            .unwrap_or(false)
            .then(|| {
                // The final accepted product stays in refinement workspace;
                // earlier columns must survive the next right-hand side.
                if column + 1 == self.scaled_valid.len() {
                    &self.workh
                } else {
                    &self.scaled_solutions[column * self.A.m..(column + 1) * self.A.m]
                }
            })
    }

    fn scaled_preimage(&self, column: usize) -> Option<(&[T], &[bool])> {
        (*self.preimage_valid.get(column)?)
            .then(|| (&self.preimages[column][..], &self.preimage_blocks[..]))
    }

    fn take_scaled_solution(&mut self, column: usize, out: &mut Vec<T>) {
        // Of two columns, the first is the whole of `scaled_solutions`.
        if self.scaled_valid.len() == 2 && column == 0 && self.scaled_valid[0] {
            std::mem::swap(&mut self.scaled_solutions, out);
            self.scaled_valid[0] = false;
            return;
        }
        out.clear();
        if let Some(values) = self.scaled_solution(column) {
            out.extend_from_slice(values);
        }
    }

    fn take_scaled_preimage(&mut self, column: usize, out: &mut (Vec<T>, Vec<bool>)) {
        out.1.clear();
        if self.preimage_valid.get(column).copied().unwrap_or(false) {
            std::mem::swap(&mut self.preimages[column], &mut out.0);
            out.1.extend_from_slice(&self.preimage_blocks);
            self.preimage_valid[column] = false;
        } else {
            out.0.clear();
        }
    }

    fn solve_many(
        &mut self,
        n: usize,
        rhs: &[T],
        out: &mut [T],
        cols: usize,
        settings: &CoreSettings<T>,
    ) -> Vec<bool> {
        assert_eq!(n, self.n);
        let width = self.A.m + n;
        assert_eq!(rhs.len(), cols * width);
        assert_eq!(out.len(), rhs.len());
        if cols == 0 {
            return Vec::new();
        }
        self.scaled_valid.clear();
        self.scaled_valid.resize(cols, false);
        self.preimage_valid.clear();
        self.preimage_valid.resize(cols, false);
        self.scaled_solutions
            .resize((cols - 1) * self.A.m, T::zero());
        self.counters.batches += 1;
        self.counters.rhs_applied += cols as u64;
        let reduced_width = n + self.retained_rows.len();
        let per_column: usize = if self.fused_sampled() {
            self.blocks
                .iter()
                .filter(|b| matches!(&b.scaling, Scaling::Psd(p) if p.sampled.is_some()))
                .count()
        } else {
            0
        };
        let mut b = std::mem::take(&mut self.batch_rhs);
        let mut reduced_out = std::mem::take(&mut self.batch_out);
        let mut saved = std::mem::take(&mut self.batch_mats);
        b.resize(cols * reduced_width, T::zero());
        reduced_out.resize(b.len(), T::zero());
        saved.resize_with(cols * per_column, || Matrix::zeros((0, 0)));
        let valid: Vec<bool> = rhs
            .chunks(width)
            .map(|b| crate::mpi::all_succeeded(b.is_finite()))
            .collect();
        for c in 0..cols {
            let dest = &mut b[c * reduced_width..(c + 1) * reduced_width];
            if !valid[c] {
                dest.fill(T::zero());
                continue;
            }
            self.prepare_rhs(&rhs[c * width..(c + 1) * width]);
            dest[..n].copy_from_slice(&self.workx);
            dest[n..].copy_from_slice(&self.retained_rhs);
            // Keep this column's condensed blocks until its recovery.
            self.swap_rhs_mats(&mut saved[c * per_column..(c + 1) * per_column]);
        }
        let mut flags = self
            .reduced
            .solve_many(n, &b, &mut reduced_out, cols, settings);
        let batch_mixed = self.reduced.mixed_active;
        let mut x = std::mem::take(&mut self.x);
        for c in 0..cols {
            flags[c] = crate::mpi::all_succeeded(flags[c]) && valid[c];
            if !flags[c] {
                continue;
            }
            let rhs = &rhs[c * width..(c + 1) * width];
            let corrections = self.counters.outer_refinements;
            let recovered = if batch_mixed && !self.reduced.mixed_active {
                // An earlier column promoted the factor after recovery.
                // Do not reuse reduced columns computed by the old factor.
                self.solve_raw(&mut x, rhs, settings)
            } else {
                let r = &reduced_out[c * reduced_width..(c + 1) * reduced_width];
                x[..n].copy_from_slice(&r[..n]);
                self.retained_rhs.copy_from_slice(&r[n..]);
                self.swap_rhs_mats(&mut saved[c * per_column..(c + 1) * per_column]);
                crate::mpi::all_succeeded(self.recover_rhs(&mut x, rhs))
            };
            flags[c] = recovered && self.refine_solution(&mut x, rhs, settings);
            if !flags[c] && batch_mixed && !self.reduced.mixed_active {
                flags[c..].fill(false);
                break;
            }
            if flags[c] {
                self.keep_preimage(c, corrections);
                if settings.iterative_refinement_enable {
                    let m = self.A.m;
                    self.scaled_product();
                    if c + 1 != cols {
                        self.scaled_solutions[c * m..(c + 1) * m].copy_from_slice(&self.workh);
                    }
                    self.scaled_valid[c] = true;
                }
                out[c * width..(c + 1) * width].copy_from_slice(&x);
            }
        }
        self.x = x;
        self.batch_rhs = b;
        self.batch_out = reduced_out;
        self.batch_mats = saved;
        flags
    }

    fn solve(
        &mut self,
        lhsx: Option<&mut [T]>,
        lhsz: Option<&mut [T]>,
        settings: &CoreSettings<T>,
    ) -> bool {
        // Move reusable buffers to keep operator scratch and refinement storage
        // disjoint. Sampled operator caches initialize on their first pooled use;
        // subsequent calls reuse them without precision conversion.
        self.scaled_valid.clear();
        self.scaled_valid.push(false);
        self.preimage_valid.clear();
        self.preimage_valid.push(false);
        self.counters.rhs_applied += 1;
        let b = std::mem::take(&mut self.b);
        let mut x = std::mem::take(&mut self.x);
        let success = (|| {
            let corrections = self.counters.outer_refinements;
            if !crate::mpi::all_succeeded(b.is_finite())
                || !crate::mpi::all_succeeded(self.solve_raw(&mut x, &b, settings))
                || !self.refine_solution(&mut x, &b, settings)
            {
                return false;
            }
            self.keep_preimage(0, corrections);
            if settings.iterative_refinement_enable {
                self.scaled_product();
                self.scaled_valid[0] = true;
            }
            if let Some(v) = lhsx {
                v.copy_from_slice(&x[..self.n]);
            }
            if let Some(v) = lhsz {
                v.copy_from_slice(&x[self.n..]);
            }
            true
        })();

        self.b = b;
        self.x = x;
        success
    }

    fn escalate_regularization(&mut self) -> bool {
        self.reduced.escalate_regularization()
    }

    fn retained_rows(&self) -> Option<&[usize]> {
        Some(&self.retained_rows)
    }

    fn refine_further(&mut self) {
        self.gmres_continuation = !T::IS_MPFR;
    }
}

impl<T: FloatT> CondensedKKTSolver<T> {
    /// Gather column `column`'s recovery pre-images W·z above binary64
    /// when the accepted z is that recovery's: refinement
    /// made no correction since `corrections`.
    fn keep_preimage(&mut self, column: usize, corrections: u64) {
        if !T::IS_MPFR || !self.fused_sampled() || self.counters.outer_refinements != corrections {
            return;
        }
        let m = self.A.m;
        if self.preimages.len() < self.preimage_valid.len() {
            self.preimages
                .resize_with(self.preimage_valid.len(), Vec::new);
        }
        self.preimages[column].resize(m, T::zero());
        self.preimage_blocks.resize(self.blocks.len(), false);
        let offset = self.blocks.first().map_or(0, |b| b.rows.start);
        let (mut rest, mut at) = (&mut self.preimages[column][..], 0);
        let mut parts = Vec::with_capacity(self.blocks.len());
        for (block, keep) in self.blocks.iter().zip(&mut self.preimage_blocks) {
            let (start, end) = (block.rows.start - offset, block.rows.end - offset);
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(start - at);
            let (rows, tail) = tail.split_at_mut(end - start);
            (rest, at) = (tail, end);
            *keep = match &block.scaling {
                Scaling::Psd(p) if p.sampled.is_some() && p.preimage.len() == rows.len() => {
                    parts.push((rows, &p.preimage[..]));
                    true
                }
                _ => false,
            };
        }
        let copy = |(rows, values): (&mut [T], &[T])| rows.copy_from_slice(values);
        match &self.pool {
            Some(pool) => pool.install(|| parts.into_par_iter().for_each(copy)),
            None => parts.into_iter().for_each(copy),
        }
        if let Some(world) = self.mpi_world() {
            // Recovery and the following step bounds may have different
            // owners. Only the recovery owner's slice is current.
            let (_, mut ranges) = rank_rows(&self.blocks, world);
            for (start, n) in &mut ranges {
                if *n != 0 {
                    *start -= offset;
                }
            }
            let (lo, n) = ranges[world.rank()];
            world.gather_subslice(&mut self.preimages[column], lo..lo + n, &ranges);
            for (b, valid) in self.blocks.iter().zip(&mut self.preimage_blocks) {
                *valid = matches!(&b.scaling, Scaling::Psd(p) if p.sampled.is_some());
            }
        }
        self.preimage_valid[column] = true;
    }

    fn refine_solution(&mut self, x: &mut Vec<T>, b: &[T], settings: &CoreSettings<T>) -> bool {
        let mut error = std::mem::take(&mut self.error);
        let mut candidate = std::mem::take(&mut self.candidate);
        let mut local = LocalRefinement {
            kernel: self,
            x,
            b,
            error: &mut error,
            candidate: &mut candidate,
            continued: false,
            basis: Vec::new(),
            directions: Vec::new(),
        };
        let success = local.refine(settings)
            || (local.kernel.reduced.promote_if_mixed()
                && local.kernel.solve_raw(local.x, b, settings)
                && local.refine(settings));
        self.error = error;
        self.candidate = candidate;
        success
    }
}

/// Check the augmented operator in the working type. The scale is needed
/// only on rows where rounding x or z could already exceed the tolerance.
fn rows_at_floor<'a, T: FloatT>(
    block: &Block<T>,
    e: &[T],
    z: &[T],
    b: &[T],
    x: &[T],
    tol: T,
    linear: impl FnOnce() -> &'a [T],
) -> bool {
    if e.iter().all(|v| v.abs() <= tol) {
        return true;
    }
    let within = |i: usize, h: T, a: T| {
        let floor = T::epsilon() * (h + a + b[i].abs());
        e[i].abs() <= tol || (floor.is_finite() && e[i].abs() <= floor)
    };
    match &block.scaling {
        Scaling::Zero => {
            let ax = linear();
            (0..e.len()).all(|i| within(i, T::zero(), ax[i]))
        }
        Scaling::Orthant { w, .. } => {
            let ax = linear();
            (0..e.len()).all(|i| within(i, w[i] * w[i] * z[i].abs(), ax[i]))
        }
        Scaling::SocElim { w, eta, .. } | Scaling::Soc { w, eta } => {
            let ax = linear();
            let wz = w
                .iter()
                .zip(z)
                .fold(T::zero(), |s, (&wi, &zi)| s + wi.abs() * zi.abs());
            let eta2 = *eta * *eta;
            (0..e.len()).all(|i| {
                let h = eta2 * (z[i].abs() + w[i].abs() * (wz + wz));
                within(i, h, ax[i])
            })
        }
        Scaling::Psd2Elim { r, .. } => {
            let ax = linear();
            let m = psd2_map(r[0], r[2], r[1], r[3], T::SQRT_2());
            (0..3).all(|i| {
                let mut h = T::zero();
                for j in 0..3 {
                    let hij = (0..3).fold(T::zero(), |s, k| s + m[k][i] * m[k][j]);
                    h += hij.abs() * z[j].abs();
                }
                within(i, h, ax[i])
            })
        }
        Scaling::Psd(p) => {
            let sampled;
            let ax = match &p.sampled {
                Some(s) => {
                    sampled = s.operator.block_forward_abs(s.block, x);
                    &sampled[..]
                }
                None => linear(),
            };
            let mut g = p.G.clone();
            for v in g.data_mut() {
                *v = v.abs();
            }
            let dims = (g.nrows(), g.ncols());
            let mut zm = Matrix::zeros(dims);
            svec_to_mat(&mut zm, z);
            for v in zm.data_mut() {
                *v = v.abs();
            }
            let mut work = Matrix::zeros(dims);
            work.mul(&g, &zm, T::one(), T::zero());
            zm.mul(&work, &g, T::one(), T::zero());
            let mut h = vec![T::zero(); e.len()];
            mat_to_svec(&mut h, &zm);
            (0..e.len()).all(|i| within(i, h[i], ax[i]))
        }
        Scaling::Ore(_) | Scaling::OreLimit(_) | Scaling::OreElim(_) => {
            // The packed ORE factor uses a different basis. A coordinate
            // product of the symmetric, untransformed Hs gives the *row*
            // needed here, without ever materializing its full matrix.
            let ax = linear();
            let mut u = vec![T::zero(); z.len()];
            let mut row = vec![T::zero(); z.len()];
            (0..e.len()).all(|i| {
                if e[i].abs() <= tol {
                    return true;
                }
                u[i] = T::one();
                match &block.scaling {
                    Scaling::Ore(c) => c.hs_prod(&mut row, &u),
                    Scaling::OreLimit(c) => c.hs_prod(&mut row, &u),
                    Scaling::OreElim(o) if o.cone.matrix_free() => {
                        // Both the equation and RHS are scaled by Hs⁻¹.
                        // The floor therefore uses |Hs⁻¹| (|A||x|+|b|)
                        // plus |z|, not the scale of the unscaled row.
                        o.cone.hess_mul(&mut row, &u);
                        u[i] = T::zero();
                        let scale = (0..row.len())
                            .fold(z[i].abs(), |s, j| s + row[j].abs() * (ax[j] + b[j].abs()));
                        let floor = T::epsilon() * scale;
                        return floor.is_finite() && e[i].abs() <= floor;
                    }
                    Scaling::OreElim(o) => o.cone.hs_prod(&mut row, &u),
                    _ => unreachable!(),
                }
                u[i] = T::zero();
                let h = row
                    .iter()
                    .zip(z)
                    .fold(T::zero(), |s, (&a, &v)| s + a.abs() * v.abs());
                within(i, h, ax[i])
            })
        }
        #[cfg(feature = "extra-cones")]
        _ => false,
    }
}

/// Ordinary rows of |A| |x|, sharing one traversal per residual check.
fn abs_product<T: FloatT>(a: &CscMatrix<T>, x: &[T]) -> Vec<T> {
    let mut acc = vec![T::zero(); a.m];
    for (j, &xj) in x.iter().enumerate() {
        let v = xj.abs();
        for p in a.colptr[j]..a.colptr[j + 1] {
            acc[a.rowval[p]] += a.nzval[p].abs() * v;
        }
    }
    acc
}

impl<T: FloatT> CondensedKKTSolver<T> {
    fn linear_rows(&self) -> &CscMatrix<T> {
        self.sampled.as_ref().map_or(&self.A, |(op, _)| op.linear())
    }

    /// Whether the original residual `error` of `point` for `rhs` is at its
    /// rounding floor: the x rows meet `tol` and every eliminated block's
    /// rows pass [`rows_at_floor`]. Local to this kernel's rows.
    pub(crate) fn at_floor(&self, error: &[T], point: &[T], rhs: &[T], tol: T) -> bool {
        let n = self.n;
        if error[..n].norm_inf() > tol {
            return false;
        }
        let timer = crate::receipt::start();
        let (x, z) = point.split_at(n);
        let (e, b) = (&error[n..], &rhs[n..]);
        let offset = self.blocks.first().map_or(0, |b| b.rows.start);
        let a = self.linear_rows();
        let linear = std::sync::OnceLock::new();
        let check = |block: &Block<T>| {
            let r = block.rows.start - offset..block.rows.end - offset;
            let zero = || &linear.get_or_init(|| abs_product(a, x))[r.clone()];
            let (e, z, b) = (&e[r.clone()], &z[r.clone()], &b[r.clone()]);
            rows_at_floor(block, e, z, b, x, tol, zero)
        };
        let blocks = &self.blocks;
        let floor = match &self.pool {
            Some(pool) => pool.install(|| blocks.par_iter().all(check)),
            None => blocks.iter().all(check),
        };
        crate::receipt::finish("refine.floor", timer);
        floor
    }
}

struct LocalRefinement<'a, T: FloatT> {
    kernel: &'a mut CondensedKKTSolver<T>,
    x: &'a mut Vec<T>,
    b: &'a [T],
    error: &'a mut Vec<T>,
    candidate: &'a mut Vec<T>,
    /// GMRES-IR continues a stalled stationary refinement; the forward
    /// product of the raw solve no longer matches `x`.
    continued: bool,
    basis: Vec<Vec<T>>,
    directions: Vec<Vec<T>>,
}
impl<T: FloatT> LocalRefinement<'_, T> {
    fn refine(&mut self, settings: &CoreSettings<T>) -> bool {
        if !settings.iterative_refinement_enable && !T::IS_MPFR {
            return true;
        }
        if !T::IS_MPFR && settings.iterative_refinement_gmres && self.continued {
            return self.refine_gmres(settings, None);
        }
        let normb = self.b.norm_inf();
        let tol =
            settings.iterative_refinement_abstol + settings.iterative_refinement_reltol * normb;
        let mut norme = self.residual(false, true, Some(tol));
        if !norme.is_finite() || !tol.is_finite() {
            return false;
        }
        let mut error_valid = true;
        let mut converged = norme <= tol || self.at_floor(tol);
        if settings.iterative_refinement_enable {
            for _ in 0..settings.iterative_refinement_max_iter {
                if converged {
                    break;
                }
                let previous = norme;
                self.kernel.counters.outer_refinements += 1;
                if !self.correct(settings) {
                    return false;
                }
                crate::algebra::add_assign(self.candidate, self.x);
                norme = self.residual(true, false, Some(tol));
                if !norme.is_finite() {
                    return false;
                }
                let outcome =
                    step_outcome(previous, norme, settings.iterative_refinement_stop_ratio);
                if T::IS_MPFR {
                    // A large, already rounded PSD row can dominate the
                    // infinity norm while smaller rows still need work.
                    // A stalled mixed factor is discarded immediately. At
                    // full precision use the remaining correction budget,
                    // but publish only a componentwise certified iterate.
                    if self.kernel.reduced.mixed_active && norme >= previous {
                        return false;
                    }
                    std::mem::swap(self.x, self.candidate);
                    converged = norme <= tol || self.at_floor(tol);
                    if !converged
                        && self.kernel.reduced.mixed_active
                        && outcome != StepOutcome::AcceptContinue
                    {
                        return false;
                    }
                    continue;
                }
                match outcome {
                    StepOutcome::Reject => {
                        self.kernel.restore_scaled_product(self.x);
                        norme = previous;
                        error_valid = false;
                        break;
                    }
                    outcome => {
                        std::mem::swap(self.x, self.candidate);
                        error_valid = true;
                        converged = norme <= tol;
                        if outcome == StepOutcome::AcceptStop {
                            break;
                        }
                    }
                }
            }
        }
        // In binary64, once the driver sees a residual norm grow (`refine_further`),
        // a stalled stationary refinement continues with GMRES-IR here: late in
        // the solve the static shift and the Schur rounding leave a few slowly
        // contracting directions. Above binary64 only the reduced DirectLDL level
        // runs GMRES-IR.
        if !T::IS_MPFR && norme > tol && self.kernel.gmres_continuation {
            self.continued = true;
            return self.refine_gmres(settings, error_valid.then_some(norme));
        }
        !T::IS_MPFR || converged
    }

    fn correct(&mut self, settings: &CoreSettings<T>) -> bool {
        // For a scaled residual s = Hs⁻¹(bz − Ax) + z, solve for dz' =
        // dz + s with zero block RHS and ex + Aᵀs. This avoids applying
        // Hs⁻¹ twice, and leaves every other cone in its own coordinates.
        let n = self.kernel.n;
        let mut shift = Vec::new();
        if T::IS_MPFR {
            let (ex, ez) = self.error.split_at_mut(n);
            for block in &self.kernel.blocks {
                if matches!(&block.scaling, Scaling::OreElim(o) if o.cone.matrix_free()) {
                    shift.resize(ez.len(), T::zero());
                    shift[block.rows.clone()].swap_with_slice(&mut ez[block.rows.clone()]);
                }
            }
            if !shift.is_empty() {
                self.kernel
                    .linear_rows()
                    .t()
                    .gemv(ex, &shift, T::one(), T::one());
            }
        }
        if !self.kernel.solve_raw(self.candidate, self.error, settings) {
            return false;
        }
        if !shift.is_empty() {
            self.candidate[n..].axpby(-T::one(), &shift, T::one());
        }
        true
    }

    fn refine_gmres(&mut self, settings: &CoreSettings<T>, initial_norme: Option<T>) -> bool {
        let normb = self.b.norm_inf();
        let tol =
            settings.iterative_refinement_abstol + settings.iterative_refinement_reltol * normb;
        let mut norme = match initial_norme {
            Some(n) => n,
            None => self.residual(false, true, None),
        };
        if !norme.is_finite() {
            return false;
        }
        let maxiter = settings.iterative_refinement_max_iter as usize;
        let mut cap = usize::MAX;
        let mut steps = 0;
        while steps < maxiter && norme > tol {
            self.basis.clear();
            self.directions.clear();
            let beta = self.error.norm();
            if !(beta.is_finite() && beta > T::zero()) {
                return false;
            }
            let mut v0 = self.error.clone();
            v0.scale(T::recip(beta));
            self.basis.push(v0);
            let mut hess = Hessenberg::new(beta);
            while steps < maxiter {
                steps += 1;
                self.kernel.counters.outer_refinements += 1;
                let v = self.basis.last().unwrap();
                let mut z = vec![T::zero(); v.len()];
                if !self.kernel.solve_raw(&mut z, v, settings) {
                    return false;
                }
                let norm = self
                    .kernel
                    .refinement_residual(self.error, None, &z, false, None);
                self.error.negate();
                self.directions.push(z);
                if !norm.is_finite() {
                    return false;
                }
                // Classical Gram–Schmidt applied twice for working-precision orthogonality.
                let j = hess.len();
                let mut col = vec![T::zero(); j + 2];
                for _ in 0..2 {
                    let c: Vec<T> = self.basis.iter().map(|v| self.error.dot(v)).collect();
                    if c.len() != j + 1 || !c.iter().all(|v| v.is_finite()) {
                        return false;
                    }
                    for (v, &a) in self.basis.iter().zip(&c) {
                        self.error.axpby(-a, v, T::one());
                    }
                    for (dst, v) in col.iter_mut().zip(c) {
                        *dst += v;
                    }
                }
                let hnext = self.error.norm();
                col[j + 1] = hnext;
                let estimate = hess.push_column(col);
                if !estimate.is_finite()
                    || hnext == T::zero()
                    || estimate <= tol
                    || hess.len() >= cap
                {
                    break;
                }
                let mut vk = self.error.clone();
                vk.scale(T::recip(hnext));
                self.basis.push(vk);
            }
            let y = hess.solve();
            if !y.iter().all(|v| v.is_finite()) {
                return false;
            }
            self.candidate.copy_from_slice(self.x);
            for (z, &yi) in self.directions.iter().zip(&y) {
                self.candidate.axpby(yi, z, T::one());
            }
            let trial = self.residual(true, false, None);
            if !trial.is_finite() {
                return false;
            }
            let ratio = norme / trial;
            if ratio <= T::one() {
                self.kernel.restore_scaled_product(self.x);
                break;
            }
            std::mem::swap(self.x, self.candidate);
            norme = trial;
            if trial <= tol || ratio < settings.iterative_refinement_stop_ratio {
                break;
            }
            cap = 1;
        }
        true
    }

    fn residual(&mut self, candidate: bool, reuse: bool, threshold: Option<T>) -> T {
        self.kernel.refinement_residual(
            self.error,
            Some(self.b),
            if candidate { self.candidate } else { self.x },
            reuse && !self.continued,
            threshold,
        )
    }

    fn at_floor(&self, tol: T) -> bool {
        // Use the same per-row roundoff check regardless of rank count.
        T::IS_MPFR
            && crate::mpi::all_succeeded(self.kernel.at_floor(self.error, self.x, self.b, tol))
    }
}

#[cfg(test)]
mod gmres_tests {
    use super::*;
    use crate::solver::core::ScalingStrategy;

    #[test]
    fn recovered_mpfr_rhs_requires_an_original_operator_certificate() {
        use num_traits::{One, Zero};
        type T = sdpx_arithmetic::Bits256;
        let kinds = [SupportedConeT::NonnegativeConeT(3)];
        let mut cones = CompositeCone::<T>::new(&kinds);
        let unit = vec![T::one(); 3];
        assert!(cones.update_scaling(&unit, &unit, T::one(), ScalingStrategy::PrimalDual));
        let a = CscMatrix::<T>::identity(3);
        let mut s = CoreSettings::<T>::default();
        let mut kkt = CondensedKKTSolver::new(&a, &a, &kinds, &cones, &s);
        assert!(kkt.update(&cones, &s));
        let rhs = vec![T::one(); 12];
        let mut out = vec![T::zero(); 12];
        assert_eq!(kkt.solve_many(3, &rhs, &mut out, 2, &s), [true, true]);
        let mut x = out[6..].to_vec();
        s.iterative_refinement_max_iter = 0;
        assert!(kkt.refine_solution(&mut x, &rhs[6..], &s));
        // The reduced coordinates are untouched, only recovery is wrong.
        x[4] += T::one();
        assert!(!kkt.refine_solution(&mut x, &rhs[6..], &s));
        s.iterative_refinement_enable = false;
        assert!(!kkt.refine_solution(&mut x, &rhs[6..], &s));
    }

    /// GMRES-IR on the condensed original system reaches the stationary
    /// refinement's accuracy on a small PSD KKT.
    fn condensed_gmres<T: FloatT>() {
        let kinds = vec![SupportedConeT::PSDTriangleConeT(3); 2];
        let mut cones = CompositeCone::<T>::new(&kinds);
        let (mut slack, mut dual) = (vec![T::zero(); 12], vec![T::zero(); 12]);
        cones.unit_initialization(&mut dual, &mut slack);
        for (i, v) in slack.iter_mut().enumerate() {
            *v += T::from_f64(0.01 * (i % 5) as f64).unwrap();
        }
        assert!(cones.update_scaling(&slack, &dual, T::one(), ScalingStrategy::PrimalDual));
        let p = CscMatrix::identity(12);
        let a = CscMatrix::identity(12);
        let rhs: Vec<T> = (0..24)
            .map(|i| T::from_f64(((i * 7) % 11) as f64 - 5.0).unwrap())
            .collect();
        let mut results = Vec::new();
        for gmres in [false, true] {
            let mut settings = CoreSettings::<T>::default();
            settings.iterative_refinement_gmres = gmres;
            let mut kkt = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
            assert!(kkt.update(&cones, &settings));
            let mut out = vec![T::zero(); 24];
            assert_eq!(kkt.solve_many(12, &rhs, &mut out, 1, &settings), [true]);
            let mut error = vec![T::zero(); 24];
            let norm = kkt.residual(&mut error, &rhs, &out, false);
            results.push((norm, out));
        }
        let tol = T::from_f64(1e-30).unwrap();
        assert!(results[1].0 <= T::max(results[0].0 * T::from_f64(10.0).unwrap(), tol));
        for (a, b) in results[0].1.iter().zip(&results[1].1) {
            assert!(T::abs(*a - *b) <= tol * (T::one() + T::abs(*a)));
        }
    }

    #[test]
    fn condensed_gmres_matches_stationary_f64_tolerance_mpfr256() {
        condensed_gmres::<sdpx_arithmetic::Bits256>();
    }
}

#[cfg(test)]
mod mpi_tests {
    use super::*;
    use crate::solver::core::ScalingStrategy;

    fn rank_local_rhs_failure<T: FloatT>(rank: usize) {
        let kinds = vec![SupportedConeT::PSDTriangleConeT(2); 2];
        let mut cones = CompositeCone::<T>::new(&kinds);
        let (mut slack, mut dual) = (vec![T::zero(); 6], vec![T::zero(); 6]);
        cones.unit_initialization(&mut dual, &mut slack);
        assert!(cones.update_scaling(&slack, &dual, T::one(), ScalingStrategy::PrimalDual));
        let p = CscMatrix::identity(6);
        let a = CscMatrix::identity(6);
        let settings = CoreSettings::<T>::default();
        let mut kkt = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
        assert!(kkt.update(&cones, &settings));
        let mut rhs = vec![T::one(); 24];
        if rank == 0 {
            rhs[0] = T::nan();
        }
        let mut out = vec![T::zero(); rhs.len()];
        // A single-rank bad column must skip preparation/recovery on all
        // ranks, while the next independent column still solves normally.
        assert_eq!(
            kkt.solve_many(6, &rhs, &mut out, 2, &settings),
            [false, true]
        );
        assert!(out[12..].is_finite());
        kkt.setrhs(&rhs[..6], &rhs[6..12]);
        assert!(!kkt.solve(None, None, &settings));
        rhs.fill(T::one());
        assert_eq!(
            kkt.solve_many(6, &rhs, &mut out, 2, &settings),
            [true, true]
        );
        let mut error = vec![T::zero(); 12];
        for c in 0..2 {
            let norm = kkt.residual(
                &mut error,
                &rhs[c * 12..(c + 1) * 12],
                &out[c * 12..(c + 1) * 12],
                false,
            );
            assert!(norm < T::from_f64(1e-7).unwrap());
        }
    }

    #[test]
    #[ignore]
    fn mpi_probe_two_rank_condensed_rhs_failure() {
        let mpi = crate::MpiContext::initialize();
        assert_eq!(mpi.size(), 2);
        rank_local_rhs_failure::<f64>(mpi.rank());
        rank_local_rhs_failure::<sdpx_arithmetic::Bits256>(mpi.rank());
        mpi.finish();
    }

    #[test]
    #[ignore]
    fn mpi_probe_two_rank_sampled_rhs() {
        use crate::solver::SampledBlock;
        use num_traits::{FromPrimitive, One, Zero};
        use sdpx_arithmetic::Scalar;
        type T = sdpx_arithmetic::Bits256;
        let mpi = crate::MpiContext::initialize();
        assert_eq!(mpi.size(), 2);
        // Serial fallback, aligned pooled blocks, mixed ordinary rows with
        // linear entries (full exchange) and without (aligned). All have an
        // empty arrow border, which must remain valid under MPI.
        for (h, threads, orthant, coupled) in [
            (2, 1, false, false),
            (16, 2, false, false),
            (16, 2, true, true),
            (16, 2, true, false),
        ] {
            let offset = usize::from(orthant);
            let rows = triangular_number(h);
            let (m, n) = (offset + 2 * rows, 2 * h);
            let mut kinds = Vec::new();
            if orthant {
                kinds.push(SupportedConeT::NonnegativeConeT(1));
            }
            kinds.extend(vec![SupportedConeT::PSDTriangleConeT(h); 2]);
            let linear = if coupled {
                CscMatrix::new(m, n, (0..=n).collect(), vec![0; n], vec![T::one(); n])
            } else {
                CscMatrix::zeros((m, n))
            };
            let blocks = (0..2)
                .map(|b| SampledBlock {
                    row_start: offset + b * rows,
                    column_start: b * h,
                    dim: 1,
                    basis_rows: h,
                    basis_cols: h,
                    basis: Matrix::<T>::identity(h).data().to_vec(),
                    weights: vec![T::one(); h],
                })
                .collect();
            let operator = Arc::new(SampledOperator::new(linear, blocks).unwrap());
            let mut cones = CompositeCone::<T>::new(&kinds);
            cones.configure_threads(threads).unwrap();
            let (mut slack, mut dual) = (vec![T::zero(); m], vec![T::zero(); m]);
            cones.unit_initialization(&mut dual, &mut slack);
            assert!(cones.update_scaling(&slack, &dual, T::one(), ScalingStrategy::PrimalDual));
            let settings = CoreSettings {
                max_threads: threads as u32,
                ..CoreSettings::default()
            };
            let mut kkt = CondensedKKTSolver::new(
                &CscMatrix::identity(n),
                &operator.materialize(),
                &kinds,
                &cones,
                &settings,
            );
            kkt.set_sampled_operator(operator);
            assert!(kkt.update(&cones, &settings));
            assert!(kkt.linear_solver_info().name.ends_with("arrow"));
            let point = vec![T::one(); n + m];
            let zero = vec![T::zero(); n + m];
            let mut rhs = zero.clone();
            let norm = kkt.residual(&mut rhs, &zero, &point, false);
            let mut scratch = zero.clone();
            for threshold in [norm, T::zero()] {
                let result = kkt.refinement_residual(
                    &mut scratch,
                    Some(&zero),
                    &point,
                    false,
                    Some(threshold),
                );
                assert_eq!(result, norm);
                if threshold < norm {
                    assert_eq!(scratch, rhs);
                }
            }
            rhs.negate();
            kkt.setrhs(&rhs[..n], &rhs[n..]);
            let mut actual = zero.clone();
            let (x, z) = actual.split_at_mut(n);
            assert!(kkt.solve(Some(x), Some(z), &settings));
            actual.axpby(-T::one(), &point, T::one());
            assert!(actual.norm_inf() < T::from_f64(1e-30).unwrap());

            // Each column must recover its own cached matrix. The two signs
            // expose a stale second RHS even when both ranks own tiny blocks.
            let both: Vec<T> = rhs.iter().copied().chain(rhs.iter().map(|v| -*v)).collect();
            actual.resize(both.len(), T::zero());
            assert_eq!(
                kkt.solve_many(n, &both, &mut actual, 2, &settings),
                [true, true]
            );
            for (c, result) in actual.chunks_mut(n + m).enumerate() {
                let sign = if c == 0 { T::one() } else { -T::one() };
                if let Some((values, mask)) = kkt.scaled_preimage(c) {
                    assert!(mask[offset..].iter().all(|&keep| keep));
                    assert!(values[offset..]
                        .iter()
                        .all(|&v| { (v - sign).abs() < T::from_f64(1e-30).unwrap() }));
                }
                result.axpby(-sign, &point, T::one());
                assert!(result.norm_inf() < T::from_f64(1e-30).unwrap());
            }
        }
        mpi.finish();
    }
}

impl<T: FloatT> CondensedKKTSolver<T> {
    pub(crate) fn update_partition(
        &mut self,
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
        factor: bool,
    ) -> bool {
        self.update_partition_with_pool(cones, settings, factor, cones.thread_pool())
    }

    /// Update on an externally owned pool. None explicitly restores serial
    /// execution; no cone pool is created or implicitly substituted.
    pub(crate) fn update_partition_with_pool(
        &mut self,
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
        factor: bool,
        pool: Option<Arc<rayon::ThreadPool>>,
    ) -> bool {
        self.scaled_valid.fill(false);
        self.preimage_valid.fill(false);
        assert_eq!(self.blocks.len(), cones.len());
        // Follow this update's actual pool, including removal/replacement.
        self.pool = pool;
        self.reduced.set_residual_pool(self.pool.clone());
        self.reduced.set_factor_pool(self.pool.clone());
        self.refresh_parallel_plan();
        // Without a world, A's products run on this pool's output lanes. The
        // plan keeps the CSC gemv arithmetic, so every output is unchanged.
        if self.mpi_world().is_none() && self.a_panel.is_none() && self.sampled.is_none() {
            use crate::algebra::sparse_parallel::{worthwhile, SparseParallel};
            let lanes = self.pool.as_ref().map_or(1, |p| p.current_num_threads());
            if self.sparse_products.is_none() && lanes > 1 && worthwhile(&self.A) {
                self.sparse_products = Some(SparseParallel::new(&self.A));
            }
            if let Some(plan) = &mut self.sparse_products {
                plan.configure(&self.A, self.pool.clone());
            }
        }
        let mut active_psd = false;
        self.parallel_assembly = self.pool.is_some()
            && self.blocks.iter().all(|block| match &block.scaling {
                Scaling::Psd(p) => {
                    active_psd |= !p.columns.is_empty();
                    p.schur_values.len() == triangular_number(p.columns.len())
                }
                _ => true,
            })
            && active_psd;
        let inner_sampled = self.inner_sampled;
        let pool = &self.pool;
        let world = self.mpi_world();
        let sync = |(block, cone, owned): (&mut Block<T>, &SupportedCone<T>, bool)| {
            match (&mut block.scaling, cone) {
                (Scaling::Psd(p), SupportedCone::PSDTriangleCone(c)) => {
                    p.set_factors(c.scaling_R(), c.scaling_Rinv());
                    if let Some(sampled) = &mut p.sampled {
                        // One parallel level only. Fine inner lanes are reserved
                        // for the single dominant block; handing the pool to every
                        // block multiplies tiny GEMM/SYRK tiles and pair lanes by
                        // the block count, which measured slower than the outer
                        // block level it competes with. Under MPI the Gram
                        // update runs on the owning rank only; the gathered
                        // Gram below republishes it to every rank.
                        if owned {
                            sampled.work.update_with_pool(
                                &sampled.operator.blocks()[sampled.block],
                                &p.Rinv,
                                if inner_sampled == Some(block.rows.start) {
                                    pool.as_deref()
                                } else {
                                    None
                                },
                            );
                        }
                    }
                    // Wide arithmetic reads this Gram; binary64 applies H
                    // through R. Cone scaling already formed the product.
                    let gram = c.scaling_gram().data();
                    if !p.G.data().is_empty() {
                        for j in 0..c.n {
                            let start = j * c.n;
                            p.G.data_mut()[start..start + j + 1]
                                .copy_from_slice(&gram[start..start + j + 1]);
                        }
                        for j in 0..c.n {
                            for i in j + 1..c.n {
                                p.G[(i, j)] = p.G[(j, i)];
                            }
                        }
                    }
                    // A released Ginv (fused sampled block) is never read.
                    if !p.Ginv.data().is_empty() {
                        p.Ginv
                            .syrk(&p.Rinv.t(), T::one(), T::zero(), MatrixTriangle::Triu);
                        for j in 0..c.n {
                            for i in j + 1..c.n {
                                p.Ginv[(i, j)] = p.Ginv[(j, i)];
                            }
                        }
                    }
                    if !p.R.data().is_finite()
                        || !p.Rinv.data().is_finite()
                        || !(0..c.n).all(|j| {
                            let start = j * c.n;
                            gram[start..start + j + 1].is_finite()
                        })
                        || !p.Ginv.data().is_finite()
                    {
                        return false;
                    }
                }
                (Scaling::Psd2Elim { r, rinv, .. }, SupportedCone::PSDTriangleCone(c)) => {
                    r.copy_from_slice(c.scaling_R().data());
                    rinv.copy_from_slice(c.scaling_Rinv().data());
                    if !r.is_finite() || !rinv.is_finite() {
                        return false;
                    }
                }
                (Scaling::Orthant { w, .. }, SupportedCone::NonnegativeCone(c)) => {
                    w.copy_from_slice(&c.w);
                    if !w.iter().all(|v| v.is_finite() && *v > T::zero()) {
                        return false;
                    }
                }
                (Scaling::Zero, SupportedCone::ZeroCone(_)) => {}
                (Scaling::Soc { w, eta }, SupportedCone::SecondOrderCone(c))
                | (Scaling::SocElim { w, eta, .. }, SupportedCone::SecondOrderCone(c)) => {
                    w.copy_from_slice(&c.w);
                    *eta = c.η;
                }
                #[cfg(feature = "extra-cones")]
                (Scaling::Dense3(h), SupportedCone::ExponentialCone(_))
                | (Scaling::Dense3(h), SupportedCone::PowerCone(_)) => cone.get_Hs(h),
                (Scaling::Ore(o), SupportedCone::OpRelEntropyCone(c)) => o.copy_scaling_from(c),
                (Scaling::OreElim(b), SupportedCone::OpRelEntropyCone(c)) => {
                    b.cone.copy_scaling_from(c)
                }
                (Scaling::OreLimit(o), SupportedCone::OpRelEntropyLimitCone(c)) => {
                    o.as_mut().clone_from(c)
                }
                #[cfg(feature = "extra-cones")]
                (
                    Scaling::GenPower {
                        p,
                        q,
                        r,
                        d1,
                        d2,
                        mu,
                    },
                    SupportedCone::GenPowerCone(c),
                ) => {
                    p.copy_from_slice(&c.data.p);
                    q.copy_from_slice(&c.data.q);
                    r.copy_from_slice(&c.data.r);
                    d1.copy_from_slice(&c.data.d1);
                    *d2 = c.data.d2;
                    *mu = c.data.μ;
                }
                _ => panic!("condensed KKT cone structure changed"),
            }
            true
        };
        let sync_timer = crate::receipt::start();
        // Rank split follows block update cost (Gram entries for sampled
        // blocks, ~n^3 proxy otherwise), not block count — a count split
        // turns size skew into allgatherv wait on every collective.
        let block_costs: Vec<u64> = self
            .blocks
            .iter()
            .map(|b| {
                let rows = (b.rows.end - b.rows.start) as f64;
                match &b.scaling {
                    Scaling::Psd(p) => p
                        .sampled
                        .as_ref()
                        .map(|s| {
                            let sb = &s.operator.blocks()[s.block];
                            let h = sb.basis_rows as u64;
                            let side = sb.side() as u64;
                            let rank = sb.basis_cols.max(1) as u64;
                            side.saturating_mul(rank)
                                .saturating_mul(h.saturating_add(rank / 2).max(1))
                                .max(s.work.gram_len() as u64)
                                .max(1)
                        })
                        .unwrap_or_else(|| rows.powf(1.5).max(1.0) as u64),
                    Scaling::Ore(_) | Scaling::OreElim(_) | Scaling::OreLimit(_) => {
                        rows.powf(1.5).max(1.0) as u64
                    }
                    _ => rows.max(1.0) as u64,
                }
            })
            .collect();
        // Keep transformed basis data on the condensation/recovery owner.
        let owners = world.map(|w| scaling_parts(&self.blocks, w.size()));
        let owned_range = world
            .map(|w| {
                let (b0, len) = owners.as_ref().unwrap()[w.rank()];
                b0..b0 + len
            })
            .unwrap_or(0..self.blocks.len());
        let owned = |i: usize| owned_range.contains(&i);
        let heavy_sync = self.blocks.iter().any(|b| {
            matches!(
                b.scaling,
                Scaling::Psd(_) | Scaling::Ore(_) | Scaling::OreElim(_) | Scaling::OreLimit(_)
            )
        });
        let valid = if let Some(pool) = self.pool.as_ref().filter(|_| heavy_sync) {
            // Queued: the longest updates (last measured) start first. Grant
            // split hints based on measured sync work so RNS-BLAS kernels in
            // dominant blocks parallelize across idle pool workers.
            let mut ok = vec![true; self.blocks.len()];
            let workers = pool.current_num_threads();
            let sync_costs: Vec<f64> = self
                .blocks
                .iter()
                .enumerate()
                .map(|(i, b)| {
                    if !owned(i) {
                        0.0
                    } else if b.sync_cost > 0.0 {
                        b.sync_cost
                    } else {
                        block_costs[i] as f64
                    }
                })
                .collect();
            let total_sync: f64 = sync_costs.iter().sum();
            let share = if total_sync > 0.0 && workers > 0 {
                total_sync / workers as f64
            } else {
                0.0
            };
            let mut sync_ways: Vec<usize> = sync_costs
                .iter()
                .map(|&c| {
                    if share > 0.0 {
                        crate::algebra::measured_ways(c, share)
                    } else {
                        1
                    }
                })
                .collect();
            for (i, b) in self.blocks.iter().enumerate() {
                if inner_sampled == Some(b.rows.start) && owned(i) {
                    sync_ways[i] = sync_ways[i].max(workers.min(8));
                }
            }
            let jobs = self
                .blocks
                .iter_mut()
                .zip(cones.iter())
                .zip(ok.iter_mut())
                .enumerate()
                .map(|(i, ((b, c), ok))| {
                    let is_owned = owned(i);
                    let (seconds, len, ways) = (
                        if is_owned { b.sync_cost } else { 0.0 },
                        b.rows.len(),
                        if is_owned { sync_ways[i] } else { 1 },
                    );
                    let sync = &sync;
                    let job = move || {
                        let start = std::time::Instant::now();
                        *ok =
                            crate::algebra::with_split_hint(ways, || sync((&mut *b, c, is_owned)));
                        if is_owned {
                            // Keep sync_cost grounded to wall-clock time when
                            // ways == 1, and smooth split timings to avoid
                            // runaway amplification on sub-millisecond blocks.
                            let elapsed = start.elapsed().as_secs_f64();
                            b.sync_cost = if ways <= 1 {
                                elapsed
                            } else {
                                elapsed * (ways as f64).min(2.0)
                            };
                        }
                    };
                    (seconds, len, Box::new(job) as Box<dyn FnOnce() + Send + '_>)
                })
                .collect();
            pool.install(|| crate::algebra::run_queue(jobs, workers));
            ok.iter().all(|&v| v)
        } else {
            self.blocks
                .iter_mut()
                .zip(cones.iter())
                .enumerate()
                .map(|(i, (b, c))| sync((b, c, owned(i))))
                .fold(true, |a, b| a & b)
        };
        if let Some(world) = world {
            // Republish each block's Gram to every rank. Only the owning
            // rank ran `update_with_pool`; the concatenated block-ordered
            // exchange reproduces the serial Grams bitwise. Ownership and
            // layout both follow the `owned_range` block partition above.
            let gram_lens: Vec<usize> = self
                .blocks
                .iter()
                .map(|b| match &b.scaling {
                    Scaling::Psd(p) => p.sampled.as_ref().map_or(0, |s| s.work.gram_len()),
                    _ => 0,
                })
                .collect();
            let mut offsets = Vec::with_capacity(self.blocks.len() + 1);
            offsets.push(0usize);
            for &n in &gram_lens {
                offsets.push(offsets.last().unwrap() + n);
            }
            crate::algebra::scratch::with_scratch(|all: &mut Vec<T>| {
                let parts = owners.as_ref().unwrap();
                world.gather_blocks(parts, &offsets, all, |local| {
                    for i in owned_range.clone() {
                        let block = &self.blocks[i];
                        if let Scaling::Psd(p) = &block.scaling {
                            if let Some(s) = &p.sampled {
                                s.work.pack_gram(&mut local[offsets[i]..offsets[i + 1]]);
                            }
                        }
                    }
                });
                let unpack = |(i, block): (usize, &mut Block<T>)| {
                    if gram_lens[i] > 0 && !owned_range.contains(&i) {
                        if let Scaling::Psd(p) = &mut block.scaling {
                            p.sampled
                                .as_mut()
                                .unwrap()
                                .work
                                .set_gram(&all[offsets[i]..offsets[i + 1]]);
                        }
                    }
                };
                match pool {
                    Some(p) => {
                        p.install(|| self.blocks.par_iter_mut().enumerate().for_each(unpack))
                    }
                    None => self.blocks.iter_mut().enumerate().for_each(unpack),
                }
            });
        }
        crate::receipt::finish("sync", sync_timer);
        // `valid` folds this rank's owned blocks only; a failing owner
        // returning early while peers proceed would hang the next
        // collective. Merge the flag before any rank leaves the call.
        let valid = match world {
            // Every rank must enter the collective, including a failing owner.
            Some(w) => w.allreduce_max_f64(if valid { 0.0 } else { 1.0 }) == 0.0,
            None => valid,
        };
        if !valid {
            return false;
        }
        let timer = crate::receipt::start();
        if !self.assemble() {
            return false;
        }
        crate::receipt::finish("assemble", timer);
        self.reduced.publish_P();
        let retained = &self.retained_indices;
        let timer = crate::receipt::start();
        let retained_cones = cones
            .iter()
            .enumerate()
            .filter(|(i, _)| retained.binary_search(i).is_ok())
            .map(|(_, c)| c);
        let result = if factor {
            self.reduced.update_from_cones(retained_cones, settings)
        } else {
            self.reduced.assemble_from_cones(retained_cones);
            true
        };
        crate::receipt::finish("cones_schur", timer);
        result
    }
}
