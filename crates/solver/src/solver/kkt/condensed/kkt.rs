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
    fn set_sampled_operator(&mut self, operator: Arc<SampledOperator<T>>) {
        self.matching_psd = None;
        // Fused sampled solves condense and recover through Rinv and apply H
        // through G; only the MPI path's inverse application reads Ginv.
        let fused = self.mpi_world().is_none();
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
                    if fused {
                        p.mat3c = Matrix::zeros(p.Rinv.size());
                        p.Ginv = Matrix::zeros((0, 0));
                        p.ginv_cache = ResidueCache::default();
                    }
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
        // The affine predictor only sets σ and the second-order term of the
        // combined right-hand side, which is refined in full. Above binary64
        // its first solve is accurate far beyond that (Λ35-rs: within 2e-230
        // of its right-hand side, about tenfold over the refinement tolerance
        // in 69 of 372 iterations); its residual and corrections cost about
        // 0.08 s of a 1.95 s iteration.
        let unrefined = self
            .unrefined
            .take()
            .filter(|_| T::IS_MPFR && settings.iterative_refinement_enable);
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
        let mut x = std::mem::take(&mut self.x);
        for c in 0..cols {
            flags[c] = crate::mpi::all_succeeded(flags[c]) && valid[c];
            if !flags[c] {
                continue;
            }
            let rhs = &rhs[c * width..(c + 1) * width];
            let r = &reduced_out[c * reduced_width..(c + 1) * reduced_width];
            x[..n].copy_from_slice(&r[..n]);
            self.retained_rhs.copy_from_slice(&r[n..]);
            self.swap_rhs_mats(&mut saved[c * per_column..(c + 1) * per_column]);
            let corrections = self.counters.outer_refinements;
            flags[c] = crate::mpi::all_succeeded(self.recover_rhs(&mut x, rhs))
                && if let Some((_, prepared)) = unrefined.filter(|&(u, _)| u == c) {
                    self.scale_solution(&x, prepared)
                } else {
                    self.refine_solution(&mut x, rhs, settings)
                };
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
            // As in upstream DirectLDL, refinement may stop at a finite
            // stalled approximation; ordinary solver convergence is unchanged.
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

    fn skip_refinement(&mut self, column: usize, prepared: bool) {
        self.unrefined = Some((column, prepared));
    }

    fn retained_rows(&self) -> Option<&[usize]> {
        Some(&self.retained_rows)
    }

    fn refine_further(&mut self) {
        self.gmres_continuation = !T::IS_MPFR;
    }
}

impl<T: FloatT> CondensedKKTSolver<T> {
    /// Gather column `column`'s recovery pre-images W·z (above binary64,
    /// single process) when the accepted z is that recovery's: refinement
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
        self.preimage_valid[column] = true;
    }

    /// `workh = Hs·z` of an unrefined solution, as its residual would leave
    /// it for `scaled_product`. With `prepared` step bounds the PSD rows stay
    /// zero: the bounds rebuild those rows of Δs from W·Δz (`kkt_bounds`) and
    /// never read their Hs·z, a congruence per block (about 0.04 s per
    /// Λ35-rs iteration).
    fn scale_solution(&mut self, x: &[T], prepared: bool) -> bool {
        let z = &x[self.n..];
        let has_psd = self
            .blocks
            .iter()
            .any(|b| matches!(b.scaling, Scaling::Psd(_)));
        if prepared && has_psd {
            self.workh.fill(T::zero());
            let offset = self.blocks.first().map_or(0, |b| b.rows.start);
            for block in self.blocks.iter_mut() {
                if !matches!(block.scaling, Scaling::Psd(_)) {
                    let rows = block.rows.start - offset..block.rows.end - offset;
                    let y = &mut self.workh[rows.clone()];
                    apply_block(block, y, &z[rows], ScalingAction::Apply(false), None);
                }
            }
        } else {
            apply_scaling_pool_with_world(
                None,
                &self.pool,
                &self.scaling_lanes,
                self.scaling_tiles,
                self.scaling_workers,
                &mut self.blocks,
                &mut self.workh,
                z,
                false,
            );
        }
        self.workh_partial = false;
        x.is_finite() && self.workh.is_finite()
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
        let success = local.refine(settings);
        self.error = error;
        self.candidate = candidate;
        success
    }
}

/// True when every row of `block` above `tol` lies within its componentwise
/// rounding floor eps·(|G||Z||G| + |A||x| + |b_z|) (Arioli–Demmel–Duff).
/// Corrections cannot lower such rows: rounding x to working precision moves
/// A·x by up to eps·|A||x| (Ising: |A||x| ≫ |A·x|), and the correction that
/// absorbs it in z moves it to the x rows as S·δx. Only sampled PSD blocks
/// and zero-cone rows (no G; `linear` gives their |A||x|) have the floor;
/// other rows must meet `tol` itself.
fn rows_at_floor<'a, T: FloatT>(
    block: &Block<T>,
    e: &[T],
    z: &[T],
    b: &[T],
    x: &[T],
    tol: T,
    linear: impl FnOnce() -> (T, &'a [f64]),
) -> bool {
    if e.iter().all(|v| v.abs() <= tol) {
        return true;
    }
    let Some(floor) = RowFloor::new(block, z, x, linear) else {
        return false;
    };
    e.iter().enumerate().all(|(i, v)| {
        let v = v.abs();
        v <= tol || v <= floor.at(i, b)
    })
}

/// The componentwise floor of a sampled PSD or zero block's rows
/// ([`rows_at_floor`]).
struct RowFloor<T> {
    ug: T,
    ua: T,
    f: Vec<f64>,
    ax: Vec<f64>,
}

impl<T: FloatT> RowFloor<T> {
    /// `None` for blocks without a floor (all but sampled PSD and zero
    /// blocks); `linear` runs for zero blocks only.
    fn new<'a>(
        block: &Block<T>,
        z: &[T],
        x: &[T],
        linear: impl FnOnce() -> (T, &'a [f64]),
    ) -> Option<Self> {
        let p = match &block.scaling {
            Scaling::Psd(p) => p,
            Scaling::Zero => {
                let (ua, ax) = linear();
                let (f, ax) = (vec![0f64; ax.len()], ax.to_vec());
                return Some(Self {
                    ug: T::zero(),
                    ua,
                    f,
                    ax,
                });
            }
            Scaling::Orthant { w, .. } => {
                let (ua, ax) = linear();
                let ax = ax.to_vec();
                let wmax = w.iter().fold(T::zero(), |m, &v| T::max(m, v.abs()));
                let zmax = z.iter().fold(T::zero(), |m, &v| T::max(m, v.abs()));
                let mut f = vec![0f64; z.len()];
                if wmax > T::zero() && zmax > T::zero() {
                    let conv = |v: T| v.to_f64().unwrap_or(0.0);
                    for (fi, (&wi, &zi)) in f.iter_mut().zip(w.iter().zip(z.iter())) {
                        let wf = conv(wi.abs() / wmax);
                        let zf = conv(zi.abs() / zmax);
                        *fi = wf * wf * zf;
                    }
                }
                return Some(Self {
                    ug: wmax * wmax * zmax,
                    ua,
                    f,
                    ax,
                });
            }
            Scaling::SocElim { w, eta, .. } => {
                let (ua, ax) = linear();
                let ax = ax.to_vec();
                let wmax = w.iter().fold(T::zero(), |m, &v| T::max(m, v.abs()));
                let zmax = z.iter().fold(T::zero(), |m, &v| T::max(m, v.abs()));
                let mut f = vec![0f64; z.len()];
                let eta2 = *eta * *eta;
                let w_scale = T::max(T::one(), wmax);
                if eta2 > T::zero() && zmax > T::zero() {
                    let conv = |v: T| v.to_f64().unwrap_or(0.0);
                    let mut wz = 0.0f64;
                    let w_inv_scale = T::recip(w_scale);
                    let z_inv = T::recip(zmax);
                    for (&wi, &zi) in w.iter().zip(z.iter()) {
                        wz += conv(wi.abs() * w_inv_scale) * conv(zi.abs() * z_inv);
                    }
                    let inv_ws2 = conv(w_inv_scale * w_inv_scale);
                    for (fi, (&wi, &zi)) in f.iter_mut().zip(w.iter().zip(z.iter())) {
                        let wf = conv(wi.abs() * w_inv_scale);
                        let zf = conv(zi.abs() * z_inv);
                        *fi = zf * inv_ws2 + 2.0 * wf * wz;
                    }
                }
                return Some(Self {
                    ug: eta2 * (w_scale * w_scale) * zmax,
                    ua,
                    f,
                    ax,
                });
            }
            _ => return None,
        };
        let sampled = p.sampled.as_ref()?;
        let (ua, ax) = sampled.operator.block_forward_abs(sampled.block, x);
        // F = |G||Z||G| in binary64 units of gmax²·zmax.
        let k = p.G.nrows();
        let gmax =
            p.G.data()
                .iter()
                .fold(T::zero(), |m, &v| T::max(m, v.abs()));
        let zmax = z.iter().fold(T::zero(), |m, &v| T::max(m, v.abs()));
        let mut f = vec![0f64; z.len()];
        if gmax > T::zero() && zmax > T::zero() {
            let conv = |v: T| v.to_f64().unwrap_or(0.0);
            let g: Vec<f64> = p.G.data().iter().map(|&v| conv(v.abs() / gmax)).collect();
            let mut zm = vec![0f64; k * k];
            let mut idx = 0;
            for col in 0..k {
                for row in 0..=col {
                    let v = conv(z[idx].abs() / zmax);
                    let v = if row == col {
                        v
                    } else {
                        v * std::f64::consts::FRAC_1_SQRT_2
                    };
                    (zm[row + col * k], zm[col + row * k]) = (v, v);
                    idx += 1;
                }
            }
            let mut t = vec![0f64; k * k];
            crate::algebra::gemm_f64_ab(b'N', b'N', k, k, k, 1.0, &g, k, &zm, k, 0.0, &mut t, k);
            let mut prod = vec![0f64; k * k];
            crate::algebra::gemm_f64_ab(b'N', b'N', k, k, k, 1.0, &t, k, &g, k, 0.0, &mut prod, k);
            let mut idx = 0;
            for col in 0..k {
                for row in 0..=col {
                    let s = prod[row + col * k];
                    f[idx] = if row == col {
                        s
                    } else {
                        s * std::f64::consts::SQRT_2
                    };
                    idx += 1;
                }
            }
        }
        let ug = gmax * gmax * zmax;
        Some(Self { ug, ua, f, ax })
    }

    /// eps·(|G||Z||G| + |A||x| + |b_z|) of row `i`.
    fn at(&self, i: usize, b: &[T]) -> T {
        T::epsilon()
            * (self.ug * T::from_f64(self.f[i]).unwrap()
                + self.ua * T::from_f64(self.ax[i]).unwrap()
                + b[i].abs())
    }
}

/// `Σ_p |A[r,p] x[p]|` for every row r of `a`, in binary64 units of the
/// returned scale; terms that underflow there drop out. `abs` caches |A| in
/// units of its largest entry.
fn abs_product<T: FloatT>(
    a: &CscMatrix<T>,
    abs: &std::sync::OnceLock<(T, Vec<f64>)>,
    x: &[T],
) -> (T, Vec<f64>) {
    let (amax, abs) = abs.get_or_init(|| {
        let amax = a.nzval.iter().fold(T::zero(), |m, &v| T::max(m, v.abs()));
        let unit = |v: T| (v.abs() / amax).to_f64().unwrap_or(0.0);
        let abs = if amax > T::zero() {
            a.nzval.iter().map(|&v| unit(v)).collect()
        } else {
            Vec::new()
        };
        (amax, abs)
    });
    let mut acc = vec![0f64; a.m];
    let xmax = x.iter().fold(T::zero(), |m, &v| T::max(m, v.abs()));
    if *amax == T::zero() || xmax == T::zero() {
        return (T::zero(), acc);
    }
    for (col, &v) in x.iter().enumerate() {
        let v = (v.abs() / xmax).to_f64().unwrap_or(0.0);
        for p in a.colptr[col]..a.colptr[col + 1] {
            acc[a.rowval[p]] += abs[p] * v;
        }
    }
    (*amax * xmax, acc)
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
        let (a, abs) = (self.linear_rows(), &self.linear_abs);
        let linear = std::sync::OnceLock::new();
        let check = |block: &Block<T>| {
            let r = block.rows.start - offset..block.rows.end - offset;
            let zero = || {
                let (scale, acc) = linear.get_or_init(|| abs_product(a, abs, x));
                (*scale, &acc[r.clone()])
            };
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
        if !settings.iterative_refinement_enable {
            return true;
        }
        if settings.iterative_refinement_gmres && self.continued {
            return self.refine_gmres(settings, None);
        }
        let normb = self.b.norm_inf();
        let tol =
            settings.iterative_refinement_abstol + settings.iterative_refinement_reltol * normb;
        let mut norme = self.residual(false, true);
        if !norme.is_finite() {
            return false;
        }
        let mut error_valid = true;
        if settings.iterative_refinement_max_iter > 0 {
            let mut converged = norme <= tol || self.at_floor(false, tol);
            for _ in 0..settings.iterative_refinement_max_iter {
                if converged {
                    break;
                }
                let previous = norme;
                self.kernel.counters.outer_refinements += 1;
                if !self.kernel.solve_raw(self.candidate, self.error, settings) {
                    return false;
                }
                crate::algebra::add_assign(self.candidate, self.x);
                norme = self.residual(true, false);
                if !norme.is_finite() {
                    return false;
                }
                match step_outcome(previous, norme, settings.iterative_refinement_stop_ratio) {
                    StepOutcome::Reject => {
                        self.kernel.restore_scaled_product(self.x);
                        norme = previous;
                        error_valid = false;
                        break;
                    }
                    StepOutcome::AcceptStop => {
                        std::mem::swap(self.x, self.candidate);
                        error_valid = true;
                        break;
                    }
                    StepOutcome::AcceptContinue => {
                        std::mem::swap(self.x, self.candidate);
                        error_valid = true;
                        converged = norme <= tol || self.at_floor(true, tol);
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
        true
    }

    fn refine_gmres(&mut self, settings: &CoreSettings<T>, initial_norme: Option<T>) -> bool {
        let normb = self.b.norm_inf();
        let tol =
            settings.iterative_refinement_abstol + settings.iterative_refinement_reltol * normb;
        let mut norme = match initial_norme {
            Some(n) => n,
            None => self.residual(false, true),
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
                let norm = self.kernel.residual_zero_rhs(self.error, &z);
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
            let trial = self.residual(true, false);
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

    fn residual(&mut self, candidate: bool, reuse: bool) -> T {
        self.kernel.residual(
            self.error,
            self.b,
            if candidate { self.candidate } else { self.x },
            reuse && !self.continued,
        )
    }

    fn at_floor(&mut self, candidate: bool, tol: T) -> bool {
        // Binary64 keeps the upstream rule; MPI ranks would need to agree.
        if !T::IS_MPFR || crate::mpi::World::get().is_some() {
            return false;
        }
        let point: &[T] = if candidate { self.candidate } else { self.x };
        self.kernel.at_floor(self.error, point, self.b, tol)
    }
}

#[cfg(test)]
mod gmres_tests {
    use super::*;
    use crate::solver::core::ScalingStrategy;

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
            kkt.residual(&mut rhs, &zero, &point, false);
            rhs.negate();
            kkt.setrhs(&rhs[..n], &rhs[n..]);
            let mut actual = zero.clone();
            let (x, z) = actual.split_at_mut(n);
            assert!(kkt.solve(Some(x), Some(z), &settings));
            actual.axpby(-T::one(), &point, T::one());
            assert!(actual.norm_inf() < T::from_f64(1e-30).unwrap());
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
                    if !p.R.data().is_empty() {
                        p.R.copy_from_slice(c.scaling_R().data());
                    }
                    p.Rinv.copy_from_slice(c.scaling_Rinv().data());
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
        let owned_range = world
            .map(|w| {
                let (b0, len) = crate::mpi::cost_ranges(&block_costs, w.size())[w.rank()];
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
            let gather_ranges: Vec<(usize, usize)> =
                crate::mpi::cost_ranges(&block_costs, world.size())
                    .iter()
                    .map(|&(b0, len)| (offsets[b0], offsets[b0 + len] - offsets[b0]))
                    .collect();
            let (g0, g1) = (offsets[owned_range.start], offsets[owned_range.end]);
            let mut local = Vec::with_capacity(g1 - g0);
            for i in owned_range.clone() {
                if let Scaling::Psd(p) = &self.blocks[i].scaling {
                    if let Some(s) = &p.sampled {
                        s.work.pack_gram(&mut local);
                    }
                }
            }
            debug_assert_eq!(local.len(), g1 - g0);
            let mut all = vec![T::zero(); *offsets.last().unwrap()];
            world.gather_slice(&local, &gather_ranges, &mut all);
            for (i, block) in self.blocks.iter_mut().enumerate() {
                let n = gram_lens[i];
                if n == 0 {
                    continue;
                }
                if let Scaling::Psd(p) = &mut block.scaling {
                    p.sampled
                        .as_mut()
                        .unwrap()
                        .work
                        .set_gram(&all[offsets[i]..offsets[i] + n]);
                }
            }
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
