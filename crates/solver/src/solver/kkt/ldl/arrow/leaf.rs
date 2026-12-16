//! Arrow leaf data, Schur contribution assembly, and MPI leaf-rank partitioning.

use super::*;

/// The values an arrow factors, read from the KKT at each refactor (negated
/// for [`Negated`]): generic leaves and their border keep no copy.
pub(super) struct Source<'a, T> {
    pub(super) kkt: &'a CscMatrix<T>,
    pub(super) owner: &'a [usize],
    pub(super) local: &'a [usize],
    pub(super) trunk: &'a [usize],
    pub(super) negate: bool,
}

impl<T: FloatT> Source<'_, T> {
    pub(super) fn value(&self, q: usize) -> T {
        let v = self.kkt.nzval[q];
        if self.negate {
            -v
        } else {
            v
        }
    }
}

pub(super) struct Leaf<T> {
    pub(super) ids: Vec<usize>,
    pub(super) signs: Vec<i8>,
    // Structurally zero prefix of the border coupling.
    pub(super) coupling_start: usize,
    // Border columns with a structural B entry; B and Y hold `coupled` columns
    // packed (column c of the suffix at `c * width`).
    pub(super) coupled: Vec<usize>,
    pub(super) couples: Vec<bool>,
    // Local cone leaves only: generic leaves load H into the factor and B
    // into Y from the KKT at each refactor ([`Self::load`]).
    pub(super) h: Vec<T>,
    pub(super) b: Vec<T>,
    pub(super) factor: DenseLeaf<T>,
    pub(super) y: Vec<T>,
    pub(super) w: Vec<T>,
    // Only the coupled suffix needs a diagonally scaled forward value.
    pub(super) v: Vec<T>,
    pub(super) batch_w: Vec<T>,
    pub(super) batch_v: Vec<T>,
    // `contribution_product`, formed in the leaf phase (empty otherwise).
    pub(super) product: Vec<T>,
}

impl<T: FloatT> Leaf<T> {
    pub(super) fn new(ids: Vec<usize>) -> Self {
        let g = ids.len();
        Self {
            ids,
            signs: Vec::new(),
            coupling_start: 0,
            coupled: Vec::new(),
            couples: Vec::new(),
            h: Vec::new(),
            b: Vec::new(),
            factor: DenseLeaf::new(g, LEAF_BLOCK),
            y: Vec::new(),
            w: Vec::new(),
            v: Vec::new(),
            batch_w: Vec::new(),
            batch_v: Vec::new(),
            product: Vec::new(),
        }
    }

    /// Storage column of border column `col`.
    pub(super) fn column(&self, col: usize) -> usize {
        self.coupled.binary_search(&col).unwrap()
    }

    /// Raw coupling entry of a local-cone leaf: the suffix's first row
    /// (L = 1) stays raw in Y and `b` holds the remaining rows.
    pub(super) fn raw_coupling(&mut self, row: usize, col: usize) -> &mut T {
        let width = self.ids.len() - self.coupling_start;
        let (r, c) = (row - self.coupling_start, self.column(col));
        if r == 0 {
            &mut self.y[c * width]
        } else {
            &mut self.b[r - 1 + c * (width - 1)]
        }
    }

    /// Write `value(q)` to each `(q, slot)` in order.
    pub(super) fn write_slots(
        &mut self,
        slots: &[(u32, LeafSlot)],
        value: &(dyn Fn(u32) -> T + Sync),
    ) {
        for &(q, slot) in slots {
            let v = value(q);
            match slot {
                LeafSlot::H(at, mirror) => {
                    self.h[at as usize] = v;
                    self.h[mirror as usize] = v;
                }
                LeafSlot::Coupling(row, col) => {
                    *self.raw_coupling(row as usize, col as usize) = v;
                }
            }
        }
    }

    /// Load a generic leaf from the `Triu` KKT: H into the factor (its upper
    /// triangle and diagonal, then mirrored) and the raw couplings B into Y.
    /// A coupling to a lower border id sits in the leaf's column, to a
    /// higher one in the border's. `split`: over the ambient pool.
    pub(super) fn load(&mut self, source: &Source<'_, T>, split: bool) {
        let g = self.ids.len();
        let (kkt, owner, local) = (source.kkt, source.owner, source.local);
        let (first, last, me) = (self.ids[0], self.ids[g - 1], owner[self.ids[0]]);
        let (ids, coupled) = (&self.ids, &self.coupled);
        // Each border column clears its column of Y and fills its entries
        // from the leaf's rows.
        let border = |(p, y): (usize, &mut [T])| {
            y.fill(T::zero());
            let col = source.trunk[coupled[p]];
            if col < first {
                return;
            }
            let span = kkt.colptr[col]..kkt.colptr[col + 1];
            let rows = &kkt.rowval[span.clone()];
            let begin = rows.partition_point(|&i| i < first);
            let end = begin + rows[begin..].partition_point(|&i| i <= last);
            for (q, &i) in (span.start + begin..).zip(&rows[begin..end]) {
                if owner[i] == me {
                    y[local[i]] = source.value(q);
                }
            }
        };
        if split {
            self.y
                .par_chunks_mut(g)
                .enumerate()
                .with_min_len(64)
                .for_each(border);
        } else {
            self.y.chunks_mut(g).enumerate().for_each(border);
        }
        let (l, y) = (Base(self.factor.l.as_mut_ptr()), Base(self.y.as_mut_ptr()));
        let column = |lj: usize| {
            let (l, y) = (&l, &y);
            let col = ids[lj];
            // SAFETY: leaf column lj alone writes entries (i ≤ lj, lj) of the
            // factor and row lj of Y. Entries outside the pattern are 0: the
            // last factor staged −L rows in the strict upper triangle.
            unsafe { std::slice::from_raw_parts_mut(l.0.add(lj * g), lj + 1) }.fill(T::zero());
            let mut p = 0;
            for q in kkt.colptr[col]..kkt.colptr[col + 1] {
                let i = kkt.rowval[q];
                if owner[i] == me {
                    debug_assert!(local[i] <= lj);
                    unsafe { *l.0.add(local[i] + lj * g) = source.value(q) };
                } else {
                    // Border rows ascend, and each is a coupled column.
                    while coupled[p] < local[i] {
                        p += 1;
                    }
                    unsafe { *y.0.add(lj + p * g) = source.value(q) };
                }
            }
        };
        if split {
            (0..g).into_par_iter().with_min_len(64).for_each(column);
        } else {
            (0..g).for_each(column);
        }
        mirror_upper(&mut self.factor.l, g, split);
    }

    /// H = LDLᵀ and Y = L⁻¹B; the border Schur S = C - ΣYᵀD⁻¹Y is formed by
    /// `subtract_contribution`. `split`: the pool has more threads than
    /// leaves, so the border columns of Y also run in parallel (each column's
    /// arithmetic is unchanged, so results are bitwise identical).
    pub(super) fn refactor(
        &mut self,
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        split: bool,
        split_factor: bool,
        source: Option<&Source<'_, T>>,
    ) -> Result<(), &'static str> {
        let g = self.ids.len();
        let start = self.coupling_start;
        let width = g - start;
        // Large panels copy and scale over the pool (BFSS L13 t5: 5e7
        // entries per ORE leaf ran serially on the leaf phase's tail).
        let wide = split && width > 0 && self.y.len() >= 1 << 16;
        // Split leaves are the few that dominate the leaf phase.
        let timer = split_factor.then(crate::receipt::start).flatten();
        if let Some(source) = source {
            self.load(source, split_factor || wide);
            self.factor
                .factor_loaded(None, &self.signs, reg, regularize_count, split_factor)?;
        } else {
            self.factor
                .factor_leaf(&self.h, &self.signs, reg, regularize_count, split_factor)?;
            // The suffix's first row has L=1 and stays raw in Y.
            if width > 1 {
                for (column, raw) in self.y.chunks_mut(width).zip(self.b.chunks(width - 1)) {
                    column[1..].copy_from_slice(raw);
                }
            }
        }
        crate::receipt::finish("arrow.leaf_factor", timer);
        if self.y.is_empty() {
            return Ok(());
        }
        let timer = split_factor.then(crate::receipt::start).flatten();
        // Exactly accumulated types solve Y by rows: one exact dot per entry,
        // or one rounding per level of a wide leaf's panel solve. Binary64
        // large leaves use fixed 32-column BLAS-3 `dtrsm` panels (identical
        // panel boundaries serially and in parallel -> bitwise invariant).
        let rows = T::IS_MPFR;
        #[cfg(feature = "cuda")]
        if rows && width >= 384 && self.coupled.len() >= 64 {
            let n_limbs = T::precision_bits() / 64;
            if n_limbs >= 2
                && n_limbs <= 16
                && std::mem::size_of::<T>() == n_limbs * 8 + 8
                && sdpx_cuda::available()
            {
                // SAFETY: verified T::IS_MPFR && size_of::<T>() == n_limbs * 8 + 8.
                if unsafe {
                    sdpx_cuda::mpfr_trsm_lower_raw(
                        n_limbs,
                        width,
                        self.coupled.len(),
                        &self.factor.l[start + start * g..],
                        g,
                        &mut self.y,
                        width,
                        false,
                        true,
                    )
                } {
                    crate::receipt::finish("arrow.leaf_y", timer);
                    return Ok(());
                }
            }
        }
        if rows {
            self.factor.stage_rows(start);
        }
        let f64_trsm = !rows
            && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
            && width >= 32
            && self.coupled.len() >= 8;
        #[cfg(feature = "cuda")]
        if f64_trsm && width >= 1024 && self.coupled.len() >= 256 && self.factor.gpu_ldl_valid {
            if let Some(gpu_ldl) = self.factor.gpu_ldl.as_mut() {
                // SAFETY: checked `T == f64`.
                let y_f64 = unsafe {
                    std::slice::from_raw_parts_mut(self.y.as_mut_ptr().cast::<f64>(), self.y.len())
                };
                if gpu_ldl.trsm_lower_unit(start, width, self.coupled.len(), y_f64) {
                    crate::receipt::finish("arrow.leaf_y", timer);
                    return Ok(());
                }
            }
        }
        let factor = &self.factor;
        const F64_TRSM_BLOCK: usize = 16;
        let block = if rows {
            Y_BLOCK
        } else if f64_trsm {
            F64_TRSM_BLOCK
        } else {
            1
        };
        let solve = |columns: &mut [T]| {
            if rows {
                factor.forward_suffix_rows(columns, start)
            } else if f64_trsm {
                let cols = columns.len() / width;
                // SAFETY: checked `T == f64`.
                let (l_f64, y_f64) = unsafe {
                    (
                        std::slice::from_raw_parts(factor.l.as_ptr().cast::<f64>(), g * g),
                        std::slice::from_raw_parts_mut(
                            columns.as_mut_ptr().cast::<f64>(),
                            columns.len(),
                        ),
                    )
                };
                unsafe {
                    blas::dtrsm(
                        b'L',
                        b'L',
                        b'N',
                        b'U',
                        width as i32,
                        cols as i32,
                        1.0,
                        &l_f64[start + start * g..],
                        g as i32,
                        y_f64,
                        width as i32,
                    );
                }
            } else {
                factor.forward_suffix(columns, start)
            }
        };
        // Posting pays from one grain of work per extra item: the board is
        // one lock, which thousands of small leaves would contend for (csdr3,
        // 4200 SOC leaves at 4 threads: +2.3%).
        let posted = sdpx_arithmetic::inner_parallel::board::offered() && {
            use sdpx_arithmetic::inner_parallel as ip;
            let columns = self.coupled.len();
            let work =
                ip::weight(T::precision_bits() as usize) * (width * width / 2 * columns) as u128;
            ip::tasks_if(true, work, columns) > 1
        };
        if rows && width >= rec_factor_min::<T>() {
            // Per-column dots read the whole factor once per coupled column;
            // a panel reads it once. Panels run in turn, with the pool's
            // workers for a split leaf (as the factor's own products) or
            // alone. A column's bits depend on neither its panel nor the
            // workers, so the choice is by width alone: Y keeps its bits at
            // every thread count.
            let ways = if split_factor {
                rayon::current_num_threads()
            } else {
                1
            };
            // The largest recursive update overwrites this many entries.
            // Every row split and every RHS panel can reuse the same storage.
            let mut product = zeros(width.div_ceil(2) * self.coupled.len().min(Y_PANEL), ways);
            for (panel, columns) in self.coupled.chunks(Y_PANEL).enumerate() {
                let first = panel * Y_PANEL;
                let y = &mut self.y[first * width..(first + columns.len()) * width];
                factor.forward_panel_rows(y, start, 0..width, ways, &mut product);
            }
        } else if split && width > 0 && posted {
            // One posted item per column block, so idle workers of the leaf
            // phase help the longest Y first and no worker waits in a join.
            let columns: Vec<std::sync::Mutex<&mut [T]>> = self
                .y
                .chunks_mut(width * block)
                .map(std::sync::Mutex::new)
                .collect();
            sdpx_arithmetic::inner_parallel::board::run(columns.len(), &|i| {
                solve(&mut columns[i].lock().unwrap())
            });
        } else if split && width > 0 {
            self.y.par_chunks_mut(width * block).for_each(solve);
        } else {
            for columns in self.y.chunks_mut(width * block) {
                solve(columns);
            }
        }
        crate::receipt::finish("arrow.leaf_y", timer);
        Ok(())
    }

    /// `s -= YᵀD⁻¹Y` for a factored generic leaf (`t × t`, both triangles).
    /// Each entry is the dot of a Y column with the rounded column
    /// `z_j = y_j ⊙ dinv`, as one exact accumulation; entry (r, c) is owned by
    /// column max(r, c), so columns update disjoint entries in parallel.
    pub(super) fn first_many(
        &mut self,
        rhs: &[T],
        n: usize,
        cols: usize,
        chunks: usize,
        split: bool,
    ) {
        let g = self.ids.len();
        self.batch_w.resize(g * cols, T::zero());
        if self.batch_v.is_empty() {
            self.batch_v.reserve_exact((g - self.coupling_start) * cols);
        }
        self.batch_v
            .resize((g - self.coupling_start) * cols, T::zero());
        for (i, &id) in self.ids.iter().enumerate() {
            for c in 0..cols {
                self.batch_w[i * cols + c] = rhs[c * n + id];
            }
        }
        if chunks > 1 {
            self.factor
                .chunked(&mut self.batch_w, cols, chunks, DenseLeaf::forward_many);
        } else if split && self.factor.n >= f64_scaled::<T>(LEAF_SPLIT_MIN, 16) {
            // Too few columns to split them (the constant and affine pair):
            // rows split instead, each column in the serial order.
            self.factor
                .forward_blocked(&mut self.batch_w, cols, LEAF_BLOCK);
        } else {
            self.factor.forward_many(&mut self.batch_w, cols);
        }
        for i in self.coupling_start..g {
            for c in 0..cols {
                self.batch_v[(i - self.coupling_start) * cols + c] =
                    self.batch_w[i * cols + c] * self.factor.dinv[i];
            }
        }
    }
    pub(super) fn second_many(&mut self, xt: &[T], cols: usize, chunks: usize, split: bool) {
        let g = self.ids.len();
        let start = self.coupling_start;
        let width = g - start;
        let values = &self.y;
        let (coupled, dinv) = (&self.coupled, &self.factor.dinv);
        let update = |(i, row): (usize, &mut [T])| {
            for (c, v) in row.iter_mut().enumerate() {
                let s = if i < start {
                    T::zero()
                } else {
                    T::dot_fma(
                        coupled
                            .iter()
                            .enumerate()
                            .map(|(p, &j)| (&values[i - start + p * width], &xt[j * cols + c])),
                    )
                };
                *v = (*v - s) * dinv[i];
            }
        };
        if rayon::current_thread_index().is_some()
            && g * coupled.len() * cols >= f64_scaled::<T>(1 << 14, 16)
        {
            self.batch_w
                .par_chunks_mut(cols)
                .enumerate()
                .with_min_len(8)
                .for_each(update);
        } else {
            self.batch_w.chunks_mut(cols).enumerate().for_each(update);
        }
        if chunks > 1 {
            self.factor
                .chunked(&mut self.batch_w, cols, chunks, DenseLeaf::backward_many);
        } else if split && self.factor.n >= f64_scaled::<T>(LEAF_SPLIT_MIN, 16) {
            self.factor.backward_blocked(&mut self.batch_w, cols);
        } else {
            self.factor.backward_many(&mut self.batch_w, cols);
        }
    }

    /// Whether a single-RHS solve of this leaf can use pool workers.
    pub(super) fn solve_splits(&self) -> bool {
        self.factor.n >= f64_scaled::<T>(LEAF_SPLIT_MIN, 16)
            || self.ids.len() * self.coupled.len() >= f64_scaled::<T>(1 << 14, 16)
    }

    /// `split`: the pool has spare workers beyond the leaves, so a large
    /// leaf's forward sweep runs blocked over them (bitwise identical).
    pub(super) fn first_solve(&mut self, rhs: &[T], split: bool) {
        if self.w.is_empty() {
            let g = self.ids.len();
            self.w.resize(g, T::zero());
            self.v = vec![T::zero(); g - self.coupling_start];
        }
        for (w, &id) in self.w.iter_mut().zip(&self.ids) {
            *w = rhs[id];
        }
        if split && self.factor.n >= f64_scaled::<T>(LEAF_SPLIT_MIN, 16) {
            self.factor.forward_blocked(&mut self.w, 1, LEAF_BLOCK);
        } else {
            self.factor.forward(&mut self.w);
        }
        for i in self.coupling_start..self.ids.len() {
            self.v[i - self.coupling_start] = self.w[i] * self.factor.dinv[i];
        }
    }

    pub(super) fn second_solve(&mut self, xt: &[T], split: bool) {
        let g = self.ids.len();
        let start = self.coupling_start;
        let width = g - start;
        let values = &self.y;
        let (coupled, dinv) = (&self.coupled, &self.factor.dinv);
        let update = |(i, v): (usize, &mut T)| {
            let s = if i < start {
                T::zero()
            } else {
                T::dot_fma(
                    coupled
                        .iter()
                        .enumerate()
                        .map(|(p, &j)| (&values[i - start + p * width], &xt[j])),
                )
            };
            *v = (*v - s) * dinv[i];
        };
        // Only on a pool worker: a serial caller must not reach the global pool.
        if rayon::current_thread_index().is_some()
            && g * coupled.len() >= f64_scaled::<T>(1 << 14, 16)
        {
            self.w
                .par_iter_mut()
                .enumerate()
                .with_min_len(8)
                .for_each(update);
        } else {
            self.w.iter_mut().enumerate().for_each(update);
        }
        if split && self.factor.n >= f64_scaled::<T>(LEAF_SPLIT_MIN, 16) {
            self.factor.backward_blocked(&mut self.w, 1);
        } else {
            self.factor.backward(&mut self.w);
        }
    }
}

/// `s -= Σ_leaves YᵀD⁻¹Y` on the upper triangle of the `t × t` border Schur
/// (the caller mirrors it). One task per border column walks the leaves in
/// order, so every entry receives the leaf contributions in leaf order (the
/// serial arithmetic) with no per-leaf barrier. Each term is the dot of a Y
/// column with the rounded `z_j = y_j ⊙ dinv`, one exact accumulation.
/// Columns run longest-first: later columns carry more pairs.
/// Column chunks per leaf for a batched solve of `cols` columns on
/// `workers`: one wave of pieces, each extra chunk going to the leaf whose
/// piece (`g·(g + coupled)` work per column) is largest, at least four
/// columns per chunk. The even `⌈workers/leaves⌉` left an owner's 3 leaves
/// on 16 workers as 18 pieces, a second wave, and ignored leaf sizes.
/// Columns are independent, so the chunks change timing only.
pub(super) fn leaf_chunks<T: FloatT>(
    leaves: &[Leaf<T>],
    workers: usize,
    cols: usize,
) -> Vec<usize> {
    let work: Vec<f64> = leaves
        .iter()
        .map(|l| (l.ids.len() * (l.ids.len() + l.coupled.len())) as f64)
        .collect();
    one_wave_chunks(&work, workers, (cols / 4).max(1))
}

/// Chunks per item, at most `cap` each and `workers` in all (at least one
/// each): every extra chunk goes to the item with the largest piece
/// `work / chunks`, ties to the earlier item.
pub(super) fn one_wave_chunks(work: &[f64], workers: usize, cap: usize) -> Vec<usize> {
    let mut chunks = vec![1; work.len()];
    for _ in work.len()..workers {
        let next = (0..work.len())
            .filter(|&i| chunks[i] < cap)
            .max_by(|&a, &b| {
                let piece = |i: usize| work[i] / chunks[i] as f64;
                piece(a).total_cmp(&piece(b)).then(b.cmp(&a))
            });
        let Some(i) = next else {
            break;
        };
        chunks[i] += 1;
    }
    chunks
}

/// Leaves whose `YᵀD⁻¹Y` is one residue product ([`contribution_product`]):
/// substantial products. Batches bound their result storage, so a product
/// may exceed Y (BFSS L13 t5: the leaves a `q² ≤ 8gt` storage gate left to
/// exact dots took 86% of the phase).
pub(super) fn residue_contribution<T: FloatT>(leaf: &Leaf<T>) -> bool {
    let (g, q) = (leaf.ids.len(), leaf.coupled.len());
    T::residue_product_applies(q, q, g) && g * q * q >= 1 << 21
}

/// Multiply-adds of a leaf's [`contribution_product`].
pub(super) fn product_work<T: FloatT>(leaf: &Leaf<T>) -> f64 {
    (leaf.ids.len() * leaf.coupled.len().pow(2)) as f64
}

/// A product that eight ways cannot balance against `total` work on
/// `workers` (more than an eighth of it) splits over the whole pool instead.
pub(super) fn wide_product(work: f64, total: f64, workers: usize) -> bool {
    workers > 1 && work * workers as f64 > 8.0 * total
}

/// Working-precision storage of one [`contribution_product`]: Y, Z and the
/// product (its residues are transient).
pub(super) fn contribution_bytes<T: FloatT>(leaf: &Leaf<T>) -> usize {
    let (g, q) = (leaf.ids.len(), leaf.coupled.len());
    (2 * g * q + q * q) * std::mem::size_of::<T>()
}

/// Upper triangle of a factored leaf's `YᵀD⁻¹Y` over its coupled columns,
/// each entry one exact sum rounded once (Z = D⁻¹Y rounded entrywise).
/// `pool`: a call from outside it splits the residue product over all of
/// its workers.
pub(super) fn contribution_product<T: FloatT>(
    leaf: &Leaf<T>,
    pool: Option<&rayon::ThreadPool>,
) -> Vec<T> {
    let (g, q) = (leaf.ids.len(), leaf.coupled.len());
    debug_assert!(leaf.y.len() == g * q);
    let (y, dinv) = (&leaf.y[..], &leaf.factor.dinv);
    let (mut z, mut product) = (Vec::new(), Vec::new());
    match pool {
        // Z and the cleared product of a wide product also take the pool.
        Some(pool) => pool.install(|| {
            (0..g * q)
                .into_par_iter()
                .with_min_len(g)
                .map(|e| y[e] * dinv[e % g])
                .collect_into_vec(&mut z);
            (0..triangular_number(q))
                .into_par_iter()
                .map(|_| T::zero())
                .collect_into_vec(&mut product);
        }),
        None => {
            z.reserve_exact(g * q);
            for source in y.chunks(g) {
                z.extend(source.iter().zip(dinv).map(|(&a, &d)| a * d));
            }
            product = vec![T::zero(); triangular_number(q)];
        }
    }
    let timer = crate::receipt::start();
    let exact = T::xgemm_upper_exact(b'T', b'N', q, q, g, y, g, &z, g, &mut product, pool, None);
    crate::receipt::finish("arrow.residue_contribution", timer);
    if !exact {
        for c in 0..q {
            for r in 0..=c {
                product[r + triangular_number(c)] =
                    T::dot_slices(&y[r * g..(r + 1) * g], &z[c * g..(c + 1) * g]);
            }
        }
    }
    product
}

/// Batched contribution driver shared by the binary64 BLAS-3 path and the
/// wide-precision residue-product path: groups contiguous `eligible` leaves,
/// bounds per-batch workspace to `BATCH_WORK_BYTES`, runs `build_batch`, and
/// column-scatters upper-triangle subtractions in leaf order.
fn subtract_batched<T: FloatT, P: Sync>(
    leaves: &mut [Leaf<T>],
    s: &mut [T],
    t: usize,
    pool: Option<&rayon::ThreadPool>,
    eligible: impl Fn(&Leaf<T>) -> bool,
    build_batch: impl Fn(&mut [Leaf<T>]) -> Vec<P>,
    entry: impl Fn(&Leaf<T>, &P, usize, usize) -> T + Sync,
) {
    let width = pool.map_or(1, |p| p.current_num_threads());
    for group in leaves.chunk_by_mut(|a, b| eligible(a) == eligible(b)) {
        if !eligible(&group[0]) {
            subtract_contributions_columns(group, s, t, pool);
            continue;
        }
        let bytes: usize = group.iter().map(contribution_bytes).sum();
        let count = group
            .len()
            .div_ceil(width)
            .max(bytes.div_ceil(BATCH_WORK_BYTES))
            .min(group.len());
        let size = group.len().div_ceil(count);
        for batch in group.chunks_mut(size) {
            let products = build_batch(batch);
            let batch = &*batch;
            let scatter = |(j, col): (usize, &mut [T])| {
                for (leaf, product) in batch.iter().zip(&products) {
                    if !leaf.couples[j] {
                        continue;
                    }
                    let c = leaf.coupled.binary_search(&j).unwrap();
                    for (r, &i) in leaf.coupled[..=c].iter().enumerate() {
                        col[i] -= entry(leaf, product, c, r);
                    }
                }
            };
            match pool {
                Some(p) if t > 1 => p.install(|| {
                    s.par_chunks_mut(t)
                        .enumerate()
                        .with_max_len(1)
                        .for_each(scatter)
                }),
                _ => s.chunks_mut(t).enumerate().for_each(scatter),
            }
        }
    }
}

/// True when multiple densely coupled MPFR leaves should be stacked into one
/// single GPU `RNS14` symmetric `GramAcc` (`W_all^T W_all`) instead of per-leaf
/// GPU calls that contend on the global CUDA context mutex and repeat CRT/D2H.
pub(super) fn can_stack_gpu_contributions<T: FloatT>(leaves: &[Leaf<T>], t: usize) -> bool {
    #[cfg(feature = "cuda")]
    {
        if !T::IS_MPFR || leaves.len() < 4 || t < 128 || !sdpx_cuda::available() {
            return false;
        }
        let total_rows: usize = leaves.iter().map(|l| l.ids.len() - l.coupling_start).sum();
        let total_coupled: usize = leaves
            .iter()
            .map(|l| (l.ids.len() - l.coupling_start) * l.coupled.len())
            .sum();
        let mat_bytes = total_rows
            .saturating_mul(t)
            .saturating_mul(std::mem::size_of::<T>());
        total_rows >= 256
            && 2 * total_coupled >= total_rows * t
            && mat_bytes <= (1 << 30)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (leaves, t);
        false
    }
}

/// Stack all SPD leaves into one `(k_tot × t)` matrix `W_all = diag(sqrt(dinv)) Y`
/// and subtract `W_all^T W_all` from the upper triangle of `s` via a single
/// symmetric `RNS14` Tensor-Core `GramAcc` call.
#[cfg(feature = "cuda")]
fn subtract_stacked_gpu_leaves<T: FloatT>(
    leaves: &[Leaf<T>],
    s: &mut [T],
    t: usize,
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    if !leaves.iter().all(|l| {
        l.factor.dinv[l.coupling_start..]
            .iter()
            .all(|d| *d > T::zero())
    }) {
        return false;
    }
    let mut offsets = Vec::with_capacity(leaves.len());
    let mut k_tot = 0usize;
    for l in leaves {
        offsets.push(k_tot);
        k_tot += l.ids.len() - l.coupling_start;
    }
    if k_tot == 0 {
        return true;
    }
    let mut w_all = vec![T::zero(); k_tot * t];
    let w_base = super::Base(w_all.as_mut_ptr());
    let w_ref = &w_base;
    let fill_leaf = |(idx, leaf): (usize, &Leaf<T>)| {
        let start = leaf.coupling_start;
        let w = leaf.ids.len() - start;
        if w == 0 {
            return;
        }
        let r0 = offsets[idx];
        let scales: Vec<T> = leaf.factor.dinv[start..].iter().map(|d| d.sqrt()).collect();
        for (c, &j) in leaf.coupled.iter().enumerate() {
            let src = &leaf.y[c * w..(c + 1) * w];
            // SAFETY: each leaf owns disjoint row range `[r0..r0+w)` within every column `j`.
            let dst = unsafe {
                let p = { w_ref }.0;
                std::slice::from_raw_parts_mut(p.add(j * k_tot + r0), w)
            };
            for i in 0..w {
                dst[i] = src[i] * scales[i];
            }
        }
    };
    match pool {
        Some(p) => p.install(|| leaves.par_iter().enumerate().for_each(fill_leaf)),
        None => leaves.iter().enumerate().for_each(fill_leaf),
    }

    let mut product = vec![T::zero(); triangular_number(t)];
    let timer = crate::receipt::start();
    let ok = T::xgemm_upper_exact(
        b'T',
        b'N',
        t,
        t,
        k_tot,
        &w_all,
        k_tot,
        &w_all,
        k_tot,
        &mut product,
        pool,
        None,
    );
    crate::receipt::finish("arrow.stacked_gpu_contribution", timer);
    if !ok {
        return false;
    }
    let sub_col = |(c, scol): (usize, &mut [T])| {
        let base = triangular_number(c);
        for r in 0..=c {
            scol[r] -= product[base + r];
        }
    };
    match pool {
        Some(p) => p.install(|| s.par_chunks_mut(t).enumerate().for_each(sub_col)),
        None => s.chunks_mut(t).enumerate().for_each(sub_col),
    }
    true
}

pub(super) fn subtract_contributions<T: FloatT>(
    leaves: &mut [Leaf<T>],
    s: &mut [T],
    t: usize,
    pool: Option<&rayon::ThreadPool>,
) {
    if t == 0 {
        return;
    }
    let width = pool.map_or(1, |p| p.current_num_threads());
    // Binary64 BLAS-3 path: for substantial leaves, evaluate upper-triangle
    // `Yᵀ (D⁻¹ Y)` in fixed 32-column `dgemm` panels (half the flops of full
    // `dgemm`, bitwise identical across thread counts) and scatter-subtract
    // in leaf order.
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        let blas3 = |leaf: &Leaf<T>| {
            let (g, q) = (leaf.ids.len(), leaf.coupled.len());
            g >= 16 && q >= 16 && (g as u128) * (q as u128) * (q as u128) >= (1u128 << 16)
        };
        if leaves.iter().any(blas3) {
            subtract_batched(
                leaves,
                s,
                t,
                pool,
                blas3,
                |batch| {
                    let build = |leaf: &Leaf<T>| -> Vec<f64> {
                        let (g, q) = (leaf.ids.len(), leaf.coupled.len());
                        // SAFETY: checked `T == f64`.
                        let y = unsafe {
                            std::slice::from_raw_parts(leaf.y.as_ptr().cast::<f64>(), g * q)
                        };
                        let dinv = unsafe {
                            std::slice::from_raw_parts(leaf.factor.dinv.as_ptr().cast::<f64>(), g)
                        };
                        let mut prod = vec![0.0f64; q * q];
                        #[cfg(feature = "cuda")]
                        if g.saturating_mul(q).saturating_mul(q) >= sdpx_cuda::MIN_F64_WORK
                            && sdpx_cuda::available()
                            && sdpx_cuda::weighted_gram_f64(g, q, y, dinv, &mut prod)
                        {
                            return prod;
                        }
                        let mut z = vec![0.0f64; g * q];
                        for c in 0..q {
                            let ycol = &y[c * g..(c + 1) * g];
                            let zcol = &mut z[c * g..(c + 1) * g];
                            for ((dst, &yv), &dv) in zcol.iter_mut().zip(ycol).zip(dinv) {
                                *dst = yv * dv;
                            }
                        }
                        const PANEL: usize = 32;
                        let run_panel = |(p, slab): (usize, &mut [f64])| {
                            let j0 = p * PANEL;
                            let jb = slab.len() / q;
                            let j1 = j0 + jb;
                            crate::algebra::concurrent_f64_gemm(
                                b'T',
                                b'N',
                                j1,
                                jb,
                                g,
                                1.0,
                                y,
                                g,
                                &z[j0 * g..],
                                g,
                                0.0,
                                slab,
                                q,
                            );
                        };
                        if batch.len() == 1 && q >= 2 * PANEL {
                            if let Some(p) = pool.filter(|p| p.current_num_threads() > 1) {
                                p.install(|| {
                                    prod.par_chunks_mut(PANEL * q)
                                        .enumerate()
                                        .for_each(run_panel);
                                });
                                return prod;
                            }
                        }
                        prod.chunks_mut(PANEL * q).enumerate().for_each(run_panel);
                        prod
                    };
                    match pool.filter(|_| batch.len() > 1) {
                        Some(p) => p.install(|| batch.par_iter().map(build).collect()),
                        None => batch.iter().map(build).collect(),
                    }
                },
                |leaf, product, c, r| T::from_f64(product[c * leaf.coupled.len() + r]).unwrap(),
            );
            return;
        }
    }
    // Scalar leaves over a densely coupled border (the singleton subtrees of
    // an elimination-tree arrow): one exact Gram `Yᵀdiag(d⁻¹)Y`, each entry
    // rounded once, replaces a rounded term per leaf and entry.
    if T::IS_MPFR
        && leaves.len() > 1
        && leaves
            .iter()
            .all(|l| l.ids.len() == 1 && l.product.is_empty())
    {
        let coupled: usize = leaves.iter().map(|l| l.coupled.len()).sum();
        if 2 * coupled >= leaves.len() * t {
            return subtract_scalar_leaves(leaves, s, t, pool);
        }
    }
    #[cfg(feature = "cuda")]
    if can_stack_gpu_contributions(leaves, t) && leaves.iter().all(|l| l.product.is_empty()) {
        if subtract_stacked_gpu_leaves(leaves, s, t, pool) {
            return;
        }
    }
    // Wide-precision residue products: each entry rounds its exact sum once.
    if leaves.iter().any(residue_contribution) {
        subtract_batched(
            leaves,
            s,
            t,
            pool,
            residue_contribution,
            |batch| {
                let pending: f64 = batch
                    .iter()
                    .filter(|l| l.product.is_empty())
                    .map(product_work)
                    .sum();
                for leaf in batch.iter_mut() {
                    if leaf.product.is_empty() && wide_product(product_work(leaf), pending, width) {
                        leaf.product = crate::algebra::with_split_hint(width, || {
                            contribution_product(leaf, pool)
                        });
                    }
                }
                let narrow = batch.iter().filter(|l| l.product.is_empty()).count();
                let ways = width.div_ceil(narrow.max(1)).clamp(1, 8);
                let build = |leaf: &mut Leaf<T>| {
                    if leaf.product.is_empty() {
                        crate::algebra::with_split_hint(ways, || contribution_product(leaf, None))
                    } else {
                        std::mem::take(&mut leaf.product)
                    }
                };
                match pool {
                    Some(p) => p.install(|| batch.par_iter_mut().map(build).collect()),
                    None => batch.iter_mut().map(build).collect(),
                }
            },
            |_leaf, product, c, r| product[r + triangular_number(c)],
        );
        return;
    }
    subtract_contributions_columns(leaves, s, t, pool);
}

/// `s -= YᵀD⁻¹Y` over scalar leaves through [`exact_gram_upper`]: column `j`
/// of the `k × t` operand holds each leaf's coupling to border column `j`.
fn subtract_scalar_leaves<T: FloatT>(
    leaves: &[Leaf<T>],
    s: &mut [T],
    t: usize,
    pool: Option<&rayon::ThreadPool>,
) {
    let k = leaves.len();
    let mut y = vec![T::zero(); k * t];
    for (r, leaf) in leaves.iter().enumerate() {
        for (c, &j) in leaf.coupled.iter().enumerate() {
            y[r + j * k] = leaf.y[c];
        }
    }
    let dinv: Vec<T> = leaves.iter().map(|l| l.factor.dinv[0]).collect();
    let mut gram = vec![T::zero(); t * t];
    exact_gram_upper(
        t,
        k,
        &y,
        GramLayout::Columns,
        Some(&dinv[..]),
        &mut gram,
        pool,
        None,
    );
    for j in 0..t {
        for i in 0..=j {
            s[i + j * t] -= gram[i + j * t];
        }
    }
}

/// Column-parallel `s -= Σ YᵀD⁻¹Y`, one exact dot per entry.
pub(super) fn subtract_contributions_columns<T: FloatT>(
    leaves: &[Leaf<T>],
    s: &mut [T],
    t: usize,
    pool: Option<&rayon::ThreadPool>,
) {
    let column = |j: usize, col: &mut [T]| {
        for leaf in leaves {
            if !leaf.couples[j] {
                continue;
            }
            let g = leaf.ids.len();
            let (y, dinv) = (&leaf.y, &leaf.factor.dinv);
            let c = leaf.coupled.binary_search(&j).unwrap();
            crate::algebra::scratch::with_scratch(|z: &mut Vec<T>| {
                z.clear();
                z.extend(
                    y[c * g..(c + 1) * g]
                        .iter()
                        .zip(dinv)
                        .map(|(&yk, &dk)| yk * dk),
                );
                for (r, &i) in leaf.coupled[..=c].iter().enumerate() {
                    col[i] -= T::dot_slices(&y[r * g..(r + 1) * g], z);
                }
            });
        }
    };
    if let Some(pool) = pool.filter(|p| t > 1 && p.current_num_threads() > 1) {
        return queued_contribution_columns(leaves, s, t, pool);
    }
    let mut cols: Vec<(usize, &mut [T])> = s.chunks_mut(t).enumerate().collect();
    match pool {
        Some(pool) if t > 1 => {
            cols.reverse();
            pool.install(|| {
                cols.par_iter_mut()
                    .with_max_len(1)
                    .for_each(|(j, col)| column(*j, col))
            });
        }
        _ => cols.into_iter().for_each(|(j, col)| column(j, col)),
    }
}

/// [`subtract_contributions_columns`] as largest-first queue jobs: each
/// column's exact dot count is known, so the queue packs them in LPT order,
/// and a column above an eighth of a worker's share splits into row ranges.
/// Every entry still subtracts its leaves in order, so the bits are those of
/// the column path.
pub(super) fn queued_contribution_columns<T: FloatT>(
    leaves: &[Leaf<T>],
    s: &mut [T],
    t: usize,
    pool: &rayon::ThreadPool,
) {
    let workers = pool.current_num_threads();
    // Dot terms of column j: Σ over coupling leaves of (rows ≤ j)·g.
    let work: Vec<usize> = (0..t)
        .map(|j| {
            leaves
                .iter()
                .filter(|l| l.couples[j])
                .map(|l| (l.coupled.partition_point(|&i| i <= j) + 1) * l.ids.len())
                .sum()
        })
        .collect();
    let grain = (work.iter().sum::<usize>() / (8 * workers)).max(1);
    let mut jobs: Vec<crate::algebra::Job<'_>> = Vec::new();
    for (j, col) in s.chunks_mut(t).enumerate() {
        if work[j] == 0 {
            continue;
        }
        let pieces = work[j].div_ceil(grain).clamp(1, j + 1);
        let rows = (j + 1).div_ceil(pieces);
        for (p, part) in col[..=j].chunks_mut(rows).enumerate() {
            let (r0, len) = (p * rows, part.len());
            let r1 = r0 + len;
            let est = (work[j] * len) as f64 / (j + 1) as f64;
            let job = move || {
                for leaf in leaves.iter().filter(|l| l.couples[j]) {
                    let coupled = &leaf.coupled;
                    let c = coupled.binary_search(&j).unwrap();
                    let lo = coupled.partition_point(|&i| i < r0);
                    let hi = coupled[..=c].partition_point(|&i| i < r1);
                    if lo >= hi {
                        continue;
                    }
                    let g = leaf.ids.len();
                    let (y, dinv) = (&leaf.y, &leaf.factor.dinv);
                    crate::algebra::scratch::with_scratch(|z: &mut Vec<T>| {
                        z.clear();
                        z.extend(
                            y[c * g..(c + 1) * g]
                                .iter()
                                .zip(dinv)
                                .map(|(&yk, &dk)| yk * dk),
                        );
                        for (r, &i) in (lo..hi).zip(&coupled[lo..hi]) {
                            part[i - r0] -= T::dot_slices(&y[r * g..(r + 1) * g], z);
                        }
                    });
                }
            };
            jobs.push((est, j, Box::new(job)));
        }
    }
    pool.install(|| crate::algebra::run_queue(jobs, workers));
}

/// Generic leaves shared over MPI ranks. Each rank factors and solves one
/// contiguous, cost-balanced range of leaves; border partial sums are added
/// in rank order, so one rank reproduces the serial arithmetic exactly and a
/// fixed rank count is deterministic.
pub(super) struct LeafRanks {
    pub(super) world: crate::mpi::World,
    /// `(first leaf, count)` per rank.
    pub(super) parts: Vec<(usize, usize)>,
    /// Prefix sums of leaf sizes, for gathering leaf solution values.
    pub(super) offsets: Vec<usize>,
}

impl LeafRanks {
    pub(super) fn owned(&self) -> std::ops::Range<usize> {
        let (first, len) = self.parts[self.world.rank()];
        first..first + len
    }

    pub(super) fn is_root(&self) -> bool {
        self.world.rank() == 0
    }

    /// `out = Σ_ranks local` (equal lengths), added in rank order via
    /// deterministic reduce-scatter + allgather (`O(2·N)` bandwidth).
    pub(super) fn sum<T: FloatT>(
        &self,
        local: &[T],
        out: &mut [T],
        pool: Option<&rayon::ThreadPool>,
    ) {
        self.world.allreduce_sum_ordered(local, out, pool);
    }

    /// Gather every rank's leaf values (`cols` per leaf entry, in leaf order).
    pub(super) fn gather_leaves<T: FloatT>(&self, local: &[T], cols: usize, out: &mut [T]) {
        let ranges: Vec<(usize, usize)> = self
            .parts
            .iter()
            .map(|&(first, len)| {
                let begin = self.offsets[first];
                (begin * cols, (self.offsets[first + len] - begin) * cols)
            })
            .collect();
        self.world.gather_slice(local, &ranges, out);
    }
}

/// Coupling terms of border column `j` over local leaves: each leaf's
/// suffix rows against `value(leaf, row)`, class by class in leaf order.
pub(super) fn class_terms<'a, T: FloatT>(
    classes: &'a [CouplingClass],
    leaves: &'a [Leaf<T>],
    j: usize,
    value: impl Fn(&'a Leaf<T>, usize) -> &'a T + Copy + 'a,
) -> impl Iterator<Item = (&'a T, &'a T)> + Clone + 'a {
    classes
        .iter()
        .filter(move |class| class.position[j] != usize::MAX)
        .flat_map(move |class| {
            let p = class.position[j];
            class.leaves.iter().flat_map(move |&l| {
                let leaf = &leaves[l];
                let width = leaf.ids.len() - leaf.coupling_start;
                (0..width).map(move |i| (&leaf.y[i + p * width], value(leaf, i)))
            })
        })
}

/// Local leaves sharing one list of border columns.
pub(super) struct CouplingClass {
    /// Storage column of each border column (`usize::MAX` when absent).
    pub(super) position: Vec<usize>,
    pub(super) leaves: Vec<usize>,
}
