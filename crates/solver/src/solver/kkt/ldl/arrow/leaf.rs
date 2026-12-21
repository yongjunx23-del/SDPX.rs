//! Arrow leaf data, Schur contribution assembly, and MPI leaf-rank partitioning.

use super::*;

/// The values an arrow factors, read from the KKT at each refactor (negated
/// when `negate` is set): generic leaves and their border keep no copy.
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
    // packed (column c of the suffix at `c * width`). `col_pos[j]` maps global
    // border column `j` to its packed index (`u32::MAX` when uncoupled).
    pub(super) coupled: Vec<usize>,
    pub(super) col_pos: Vec<u32>,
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

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
unsafe fn border_sums<T: FloatT, const C: usize>(
    sums: &mut [T],
    y: &[T],
    coupled: &[usize],
    xt: &[T],
) {
    sums.fill(T::zero());
    for (&j, col) in coupled.iter().zip(y.chunks_exact(sums.len() / C)) {
        let rhs = &xt[j * C..(j + 1) * C];
        for (&a, row) in col.iter().zip(sums.chunks_exact_mut(C)) {
            for c in 0..C {
                row[c] = a.mul_add(rhs[c], row[c]);
            }
        }
    }
}

impl<T: FloatT> Leaf<T> {
    pub(super) fn new(ids: Vec<usize>) -> Self {
        let g = ids.len();
        Self {
            ids,
            signs: Vec::new(),
            coupling_start: 0,
            coupled: Vec::new(),
            col_pos: Vec::new(),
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

    /// Storage column of border column `col` (`None` if uncoupled), in O(1).
    #[inline(always)]
    pub(super) fn column_opt(&self, col: usize) -> Option<usize> {
        let p = self.col_pos[col];
        (p != u32::MAX).then_some(p as usize)
    }

    /// Storage column of border column `col`.
    #[inline(always)]
    pub(super) fn column(&self, col: usize) -> usize {
        let p = self.col_pos[col];
        debug_assert_ne!(p, u32::MAX);
        p as usize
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
                    debug_assert_eq!(owner[i], usize::MAX);
                    // Border rows ascend, and each is a coupled column.
                    while coupled[p] < local[i] {
                        p += 1;
                    }
                    debug_assert_eq!(coupled[p], local[i]);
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
        if rows {
            self.factor.stage_rows(start);
        }
        let f64_trsm = !rows
            && std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
            && width >= 32
            && self.coupled.len() >= 8;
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
        let use_panel = rows
            && (width >= rec_factor_min::<T>()
                || (width >= y_panel_min::<T>()
                    && self.coupled.len() >= 32
                    && T::residue_product_applies(
                        width / 2,
                        self.coupled.len().min(Y_PANEL),
                        width / 2,
                    )));
        if use_panel {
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
    // After the trunk solve the forward values are dead. Reuse them for
    // contiguous row-interleaved sums, in exactly the original FMA order.
    fn subtract_border(&mut self, xt: &[T], cols: usize, batched: bool) {
        let g = self.ids.len();
        let start = self.coupling_start;
        let width = g - start;
        let (w, sums) = if batched {
            (&mut self.batch_w, &mut self.batch_v)
        } else {
            (&mut self.w, &mut self.v)
        };
        let (y, coupled, dinv) = (&self.y, &self.coupled, &self.factor.dinv);
        let parallel = rayon::current_thread_index().is_some()
            && g * coupled.len() * cols >= f64_scaled::<T>(1 << 14, 16);
        let lanes = !T::IS_MPFR && !parallel && width >= 8 && cols <= 2;
        #[cfg(target_arch = "x86_64")]
        let lanes = lanes && crate::algebra::has_avx2_fma();
        if lanes {
            // SAFETY: CPU support checked above. Each lane retains the
            // source order of dot_fma, with no intermediate reductions.
            unsafe {
                if cols == 1 {
                    border_sums::<T, 1>(sums, y, coupled, xt);
                } else {
                    border_sums::<T, 2>(sums, y, coupled, xt);
                }
            }
        }
        let update = |(i, row): (usize, &mut [T])| {
            if !lanes && cols == 2 && i >= start && T::IS_MPFR {
                let (s0, s1) = T::dot_fma_pair(
                    coupled
                        .iter()
                        .enumerate()
                        .map(|(p, &j)| (&y[i - start + p * width], &xt[j * 2], &xt[j * 2 + 1])),
                );
                let d = dinv[i];
                row[0] = (row[0] - s0) * d;
                row[1] = (row[1] - s1) * d;
                return;
            }
            for (c, v) in row.iter_mut().enumerate() {
                let s = if i < start {
                    T::zero()
                } else if lanes {
                    sums[(i - start) * cols + c]
                } else {
                    T::dot_fma(
                        coupled
                            .iter()
                            .enumerate()
                            .map(|(p, &j)| (&y[i - start + p * width], &xt[j * cols + c])),
                    )
                };
                *v = (*v - s) * dinv[i];
            }
        };
        if parallel {
            w.par_chunks_mut(cols)
                .enumerate()
                .with_min_len(8)
                .for_each(update);
        } else {
            w.chunks_mut(cols).enumerate().for_each(update);
        }
    }
    pub(super) fn second_many(&mut self, xt: &[T], cols: usize, chunks: usize, split: bool) {
        self.subtract_border(xt, cols, true);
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
        self.subtract_border(xt, 1, false);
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
    let min_ops = if T::precision_bits() >= 512 {
        1 << 19
    } else {
        1 << 21
    };
    T::residue_product_applies(q, q, g) && g * q * q >= min_ops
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
    let mut product = Vec::new();
    match pool {
        // Z and the cleared product of a wide product also take the pool.
        Some(pool) => {
            crate::algebra::scratch::with_scratch(|z: &mut Vec<T>| {
                z.resize(g * q, T::zero());
                product.resize(triangular_number(q), T::zero());
                pool.install(|| {
                    z[..g * q]
                        .par_chunks_exact_mut(g)
                        .zip(y.par_chunks_exact(g))
                        .for_each(|(dst, src)| {
                            for ((o, &a), &d) in dst.iter_mut().zip(src).zip(dinv) {
                                *o = a * d;
                            }
                        });
                });
                let timer = crate::receipt::start();
                let exact = T::xgemm_upper_exact(
                    b'T',
                    b'N',
                    q,
                    q,
                    g,
                    y,
                    g,
                    &z[..g * q],
                    g,
                    &mut product,
                    Some(pool),
                    None,
                );
                crate::receipt::finish("arrow.residue_contribution", timer);
                if !exact {
                    for c in 0..q {
                        for r in 0..=c {
                            product[r + triangular_number(c)] =
                                T::dot_slices(&y[r * g..(r + 1) * g], &z[c * g..(c + 1) * g]);
                        }
                    }
                }
            });
        }
        None => {
            product = vec![T::zero(); triangular_number(q)];
            crate::algebra::scratch::with_scratch(|z: &mut Vec<T>| {
                z.resize(g * q, T::zero());
                for (dst, source) in z[..g * q].chunks_exact_mut(g).zip(y.chunks_exact(g)) {
                    for ((o, &a), &d) in dst.iter_mut().zip(source).zip(dinv) {
                        *o = a * d;
                    }
                }
                let timer = crate::receipt::start();
                let exact = T::xgemm_upper_exact(
                    b'T',
                    b'N',
                    q,
                    q,
                    g,
                    y,
                    g,
                    &z[..g * q],
                    g,
                    &mut product,
                    None,
                    None,
                );
                crate::receipt::finish("arrow.residue_contribution", timer);
                if !exact {
                    for c in 0..q {
                        for r in 0..=c {
                            product[r + triangular_number(c)] =
                                T::dot_slices(&y[r * g..(r + 1) * g], &z[c * g..(c + 1) * g]);
                        }
                    }
                }
            });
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
                    let Some(c) = leaf.column_opt(j) else {
                        continue;
                    };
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

pub(super) fn subtract_contributions<T: FloatT>(
    leaves: &mut [Leaf<T>],
    all_scalar: bool,
    s: &mut [T],
    t: usize,
    pool: Option<&rayon::ThreadPool>,
    panel: &mut Vec<T>,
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
                        let mut z = vec![0.0f64; g * q];
                        for c in 0..q {
                            let ycol = &y[c * g..(c + 1) * g];
                            let zcol = &mut z[c * g..(c + 1) * g];
                            for ((dst, &yv), &dv) in zcol.iter_mut().zip(ycol).zip(dinv) {
                                *dst = yv * dv;
                            }
                        }
                        let mut prod = vec![0.0f64; q * q];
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
    if all_scalar {
        let coupled = leaves.iter().map(|l| l.coupled.len() as u128).sum();
        if dense_scalar_panel(leaves.len(), t, coupled) {
            debug_assert!(leaves.iter().all(|l| l.product.is_empty()));
            return subtract_scalar_leaves(leaves, s, t, pool, panel);
        }
    }
    // Wide-precision residue products: first batch positive-definite leaves
    // sharing identical `coupled` column sets into a single streamed
    // `xsyrk_row_panels_exact` (`W_i = sqrt(D_i⁻¹) Y_i`), collapsing dozens
    // of separate CRT passes + 2× operand encodings into one paired-AVX2 SYRK
    // per coupling class. Remaining leaves fall through to `subtract_batched`.
    if T::IS_MPFR && leaves.iter().any(residue_contribution) {
        let mut handled = vec![false; leaves.len()];
        let mut classes: std::collections::BTreeMap<Vec<usize>, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (idx, leaf) in leaves.iter().enumerate() {
            if leaf.product.is_empty()
                && leaf.coupling_start == 0
                && leaf.coupled.len() >= 48
                && leaf.y.len() == leaf.ids.len() * leaf.coupled.len()
                && residue_contribution(leaf)
                && leaf.factor.dinv.iter().all(|d| *d > T::zero())
            {
                classes.entry(leaf.coupled.clone()).or_default().push(idx);
            }
        }
        for (coupled, indices) in classes {
            let total_g: usize = indices.iter().map(|&idx| leaves[idx].ids.len()).sum();
            let q = coupled.len();
            if indices.len() < 2 || total_g < 64 {
                continue;
            }
            let mut row_map: Vec<(usize, usize)> = Vec::with_capacity(total_g);
            let mut sqrt_dinv: Vec<T> = Vec::with_capacity(total_g);
            for &idx in &indices {
                let g = leaves[idx].ids.len();
                for r in 0..g {
                    row_map.push((idx, r));
                    sqrt_dinv.push(leaves[idx].factor.dinv[r].sqrt());
                }
            }
            let max_tile_rows =
                ((64usize << 20) / (q * std::mem::size_of::<T>()).max(1)).clamp(64, total_g);
            panel.resize(max_tile_rows * q, T::zero());
            let mut gram = vec![T::zero(); q * q];
            let leaves_ro: &[Leaf<T>] = &*leaves;
            let timer = crate::receipt::start();
            let ok = T::xsyrk_row_panels_exact(
                q,
                total_g,
                0..q,
                &mut panel[..max_tile_rows * q],
                &mut gram,
                pool,
                &mut |start, dst| {
                    let rows = (dst.len() / q).min(total_g - start);
                    let fill_row = |(local_r, row_out): (usize, &mut [T])| {
                        let global_r = start + local_r;
                        let (lidx, lr) = row_map[global_r];
                        let leaf = &leaves_ro[lidx];
                        let g = leaf.ids.len();
                        let scale = sqrt_dinv[global_r];
                        for c in 0..q {
                            row_out[c] = leaf.y[c * g + lr] * scale;
                        }
                    };
                    match pool.filter(|p| p.current_num_threads() > 1 && rows >= 8) {
                        Some(p) => p.install(|| {
                            dst[..rows * q]
                                .par_chunks_exact_mut(q)
                                .enumerate()
                                .for_each(fill_row);
                        }),
                        None => dst[..rows * q]
                            .chunks_exact_mut(q)
                            .enumerate()
                            .for_each(fill_row),
                    }
                    rows
                },
            );
            crate::receipt::finish("arrow.residue_contribution", timer);
            if ok {
                let s_base = crate::algebra::Base(s.as_mut_ptr());
                let scatter_col = |c: usize| {
                    let j = coupled[c];
                    let gcol = &gram[c * q..c * q + c + 1];
                    // SAFETY: each `c` maps to a unique border column `j = coupled[c]`.
                    let scol = unsafe { std::slice::from_raw_parts_mut(s_base.ptr(j * t), t) };
                    for (r, &v) in gcol.iter().enumerate() {
                        scol[coupled[r]] -= v;
                    }
                };
                match pool.filter(|p| p.current_num_threads() > 1 && q >= 32) {
                    Some(p) => p.install(|| (0..q).into_par_iter().for_each(scatter_col)),
                    None => (0..q).for_each(scatter_col),
                }
                for idx in indices {
                    handled[idx] = true;
                }
            }
        }
        if handled.iter().all(|&h| h) {
            return;
        }
        // Scatter any remaining unhandled leaves via existing paths.
        let mut cursor = 0usize;
        while cursor < leaves.len() {
            if handled[cursor] {
                cursor += 1;
                continue;
            }
            let start = cursor;
            while cursor < leaves.len() && !handled[cursor] {
                cursor += 1;
            }
            let slice = &mut leaves[start..cursor];
            if slice.iter().any(residue_contribution) {
                subtract_batched(
                    slice,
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
                            if leaf.product.is_empty()
                                && wide_product(product_work(leaf), pending, width)
                            {
                                leaf.product = crate::algebra::with_split_hint(width, || {
                                    contribution_product(leaf, pool)
                                });
                            }
                        }
                        let narrow = batch.iter().filter(|l| l.product.is_empty()).count();
                        let ways = width.div_ceil(narrow.max(1)).clamp(1, 8);
                        let build = |leaf: &mut Leaf<T>| {
                            if leaf.product.is_empty() {
                                crate::algebra::with_split_hint(ways, || {
                                    contribution_product(leaf, None)
                                })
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
            } else {
                subtract_contributions_columns(slice, s, t, pool);
            }
        }
        return;
    }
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
    y: &mut Vec<T>,
) {
    let k = leaves.len();
    // The structural pattern is fixed. Column tiles give each worker
    // exclusive output and keep each short leaf input contiguous.
    let timer = crate::receipt::start();
    y.resize(k * t, T::zero());
    let tile = pool.map_or(t, |p| t.div_ceil(p.current_num_threads()).max(1));
    let fill = |(b, dst): (usize, &mut [T])| {
        let lo = b * tile;
        let hi = lo + dst.len() / k;
        for (r, leaf) in leaves.iter().enumerate() {
            let mut i = leaf.coupled.partition_point(|&c| c < lo);
            while let Some(&col) = leaf.coupled.get(i).filter(|&&c| c < hi) {
                dst[(col - lo) * k + r] = leaf.y[i];
                i += 1;
            }
        }
    };
    match pool {
        Some(p) => p.install(|| y.par_chunks_mut(k * tile).enumerate().for_each(fill)),
        None => fill((0, y)),
    }
    crate::receipt::finish("arrow.scalar_pack", timer);
    let dinv: Vec<T> = leaves.iter().map(|l| l.factor.dinv[0]).collect();
    let mut gram = vec![T::zero(); t * t];
    exact_gram_upper(
        t,
        k,
        y,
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
            let Some(c) = leaf.column_opt(j) else {
                continue;
            };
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
                .filter_map(|l| l.column_opt(j).map(|c| (c + 2) * l.ids.len()))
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
                for leaf in leaves {
                    let Some(c) = leaf.column_opt(j) else {
                        continue;
                    };
                    let coupled = &leaf.coupled;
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
/// contiguous, cost-balanced range of leaves. Apply the contributions to
/// the running border in leaf order, independent of rank count.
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

    /// Apply each contiguous leaf range to the preceding rank's accumulator.
    /// Leaf factors and precomputed Gram products stay parallel.
    pub(super) fn ordered<T: FloatT>(
        ranks: Option<&Self>,
        values: &mut [T],
        apply_local: impl FnOnce(&mut [T]),
    ) {
        let Some(ranks) = ranks.filter(|_| !values.is_empty()) else {
            return apply_local(values);
        };
        let w = ranks.world;
        for r in 0..w.rank() {
            w.broadcast(r, values);
        }
        apply_local(values);
        for r in w.rank()..w.size() {
            w.broadcast(r, values);
        }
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
