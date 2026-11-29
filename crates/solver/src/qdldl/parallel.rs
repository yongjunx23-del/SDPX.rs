//! Parallel LDLᵀ factorisation and triangular solves over the elimination
//! tree.
//!
//! The QDLDL elimination tree partitions the columns into a *trunk* (every
//! node that is, or is an ancestor of, a junction with two or more children)
//! and *leaf groups* (the subtrees hanging below the trunk).  Rows belonging
//! to different leaf groups share no ancestor below the trunk, so their
//! numeric work is independent and can run on the shared solver thread pool.
//! For the condensed Schur systems used with sampled inputs the trunk is the
//! small retained-equality border and the leaf groups are the dense
//! block-diagonal cone blocks, which is where most of the work sits.
//!
//! Bitwise reproducibility is preserved:
//! * Leaf rows only read and write columns of their own group, so running
//!   groups concurrently performs exactly the serial operations in serial
//!   order within each group.
//! * Each group computes its coefficients for all dependent rows together.
//!   A trunk row replays leaf products and pivot corrections in serial order.
//! * The triangular solves use the same split; trunk-position contributions
//!   of the forward solve are replayed in global column order.
//!
//! If the symbolic pattern ever violates these invariants (for example an
//! ordering that interleaves subtrees) the plan is rejected and the serial
//! kernels run instead.

use super::{recorded_columns, sweep_columns, QDLDLError, QDLDLWorkspace, QDLDL_UNKNOWN};
use crate::algebra::{CscMatrix, FloatT};
use rayon::prelude::*;
use std::iter::zip;

/// Column-indexed CSC storage holding one disjoint piece of the L factor.
#[derive(Debug)]
struct ColStore<T> {
    /// Global column index owned at each local slot.
    cols: Vec<usize>,
    /// Local colptr over `cols`.
    lp: Vec<usize>,
    /// Row indices of the owned columns, same layout as the global factor.
    li: Vec<usize>,
    /// Values of the owned columns.
    lx: Vec<T>,
    /// Next free slot per owned column.
    next: Vec<usize>,
}

impl<T: FloatT> ColStore<T> {
    fn new(cols: Vec<usize>, lnz: &[usize]) -> Self {
        let mut lp = Vec::with_capacity(cols.len() + 1);
        lp.push(0);
        let mut acc = 0;
        for &c in &cols {
            acc += lnz[c];
            lp.push(acc);
        }
        Self {
            lp,
            li: vec![0; acc],
            lx: vec![T::zero(); acc],
            next: vec![0; cols.len()],
            cols,
        }
    }

    fn reset(&mut self) {
        self.next.copy_from_slice(&self.lp[..self.lp.len() - 1]);
    }
}

/// Per-group reusable scratch.  Dense vectors are indexed by the column's
/// slot in its group (`rank_of`): a leaf column's rows lie in its own group
/// or the trunk, so a group never touches another group's positions.
#[derive(Debug)]
struct GroupWs<T> {
    y_vals: Vec<T>,
    d: Vec<T>,
    dinv: Vec<T>,
    pos_count: usize,
    reg_count: usize,
    err: bool,
    /// End offsets of each leaf column in the packed leaf-to-trunk block.
    border_ptr: Vec<usize>,
    /// Pre-division coefficients during factorization, products during forward solve.
    border_values: Vec<T>,
    /// (Trunk row, end in border_cols), in the factor's row order.
    border_rows: Vec<(usize, usize)>,
    /// (Local leaf column, input value offset or usize::MAX for fill).
    border_cols: Vec<(usize, usize)>,
}

impl<T: FloatT> GroupWs<T> {
    fn new(cols: &[usize], lp: &[usize], li: &[usize], group_of: &[usize]) -> Self {
        let size = cols.len();
        let mut border_ptr = Vec::with_capacity(size + 1);
        border_ptr.push(0);
        let mut edges = 0;
        for &c in cols {
            let rows = &li[lp[c]..lp[c + 1]];
            // Nonzeros of L(:,c) follow c's ancestors. Once the trunk is
            // reached all remaining entries in the column are trunk rows.
            edges += rows.len() - rows.partition_point(|&k| group_of[k] != NO_GROUP);
            border_ptr.push(edges);
        }
        Self {
            y_vals: vec![T::zero(); size],
            d: vec![T::zero(); size],
            dinv: vec![T::zero(); size],
            pos_count: 0,
            reg_count: 0,
            err: false,
            border_ptr,
            border_values: vec![T::zero(); edges],
            border_rows: Vec::new(),
            border_cols: Vec::with_capacity(edges),
        }
    }

    fn border(&self, r: usize) -> std::ops::Range<usize> {
        self.border_ptr[r]..self.border_ptr[r + 1]
    }

    /// All RHS rows depend only on this group's leaf factor. Preserve each
    /// row's elimination order and keep y before multiplication by the inverse pivot.
    fn factor_border(&mut self, ax: &[T], rank_of: &[usize], store: &mut ColStore<T>) {
        let mut begin = 0;
        for &(k, end) in &self.border_rows {
            let cols = &self.border_cols[begin..end];
            for &(r, source) in cols {
                if source != usize::MAX {
                    self.y_vals[r] = ax[source];
                }
            }
            for &(r, _) in cols {
                let border = self.border(r);
                let first = store.lp[r + 1] - border.len();
                let pos = store.next[r];
                let y = self.y_vals[r];
                for p in store.lp[r]..first {
                    self.y_vals[rank_of[store.li[p]]] -= store.lx[p] * y;
                }
                self.border_values[border.start + (pos - first)] = y;
                store.lx[pos] = y * self.dinv[r];
                store.li[pos] = k;
                store.next[r] += 1;
                self.y_vals[r] = T::zero();
            }
            begin = end;
        }
        // Replay starts at the first trunk coefficient in every leaf column.
        for (r, next) in store.next.iter_mut().enumerate() {
            *next = store.lp[r + 1] - self.border(r).len();
        }
    }
}

/// Elimination-tree schedule for a pool-based factorisation/solve.
#[derive(Debug)]
pub(super) struct ParallelPlan<T> {
    /// Leaf groups as sorted global column lists.
    groups: Vec<Vec<usize>>,
    /// Owning group per column, or `usize::MAX` for trunk columns.
    group_of: Vec<usize>,
    /// Local slot of a column inside its owner's [`ColStore`].
    rank_of: Vec<usize>,
    /// Trunk columns in ascending order.
    trunk: Vec<usize>,
    /// Column storage for each leaf group.
    stores: Vec<ColStore<T>>,
    /// Column storage for the trunk columns.
    trunk_store: ColStore<T>,
    /// Per-group scratch.
    ws: Vec<GroupWs<T>>,
    /// Values scattered into trunk rows during refactorization.
    trunk_y: Vec<T>,
}

const NO_GROUP: usize = usize::MAX;

impl<T: FloatT> ParallelPlan<T> {
    /// Build the elimination-tree schedule from the symbolic factorisation.
    /// Returns `None` when the pattern does not admit the grouped parallel
    /// scheme or `threads` would not repay it; the caller then keeps using
    /// the serial kernels.
    pub(super) fn build(
        symbolic: &QDLDLWorkspace<T>,
        factor: &CscMatrix<T>,
        threads: usize,
    ) -> Option<Self> {
        let n = factor.n;
        let (etree, lnz) = (&symbolic.etree, &symbolic.Lnz);
        let (lp, li) = (&factor.colptr, &factor.rowval);
        if n == 0 {
            return None;
        }
        // Trunk = junction nodes (two or more etree children) and every
        // ancestor of a junction.
        let mut children = vec![0usize; n];
        for &p in etree.iter().take(n) {
            if p != QDLDL_UNKNOWN {
                children[p] += 1;
            }
        }
        let mut is_trunk = vec![false; n];
        for k in 0..n {
            if children[k] >= 2 {
                let mut j = k;
                while j != QDLDL_UNKNOWN && !is_trunk[j] {
                    is_trunk[j] = true;
                    j = etree[j];
                }
            }
        }

        // Group id = the non-trunk root of each leaf subtree.
        let mut group_of = vec![NO_GROUP; n];
        let mut roots: Vec<usize> = Vec::new();
        let mut root_id = vec![NO_GROUP; n];
        for k in 0..n {
            if is_trunk[k] {
                continue;
            }
            let mut j = k;
            while etree[j] != QDLDL_UNKNOWN && !is_trunk[etree[j]] {
                j = etree[j];
            }
            if root_id[j] == NO_GROUP {
                root_id[j] = roots.len();
                roots.push(j);
            }
            group_of[k] = root_id[j];
        }

        let mut groups = vec![Vec::new(); roots.len()];
        for k in 0..n {
            if group_of[k] != NO_GROUP {
                groups[group_of[k]].push(k);
            }
        }

        // Distinct leaf groups can run concurrently.
        if groups.len() < 2 {
            return None;
        }

        let trunk: Vec<usize> = (0..n).filter(|&k| is_trunk[k]).collect();

        // Validate the disjointness invariant on the symbolic L pattern:
        // leaf columns may only be written by rows of their own group or by
        // trunk rows; trunk columns only by trunk rows. Meanwhile estimate
        // the work: a column with l entries costs ~l² (the j-th row using it
        // updates its j earlier entries). Trunk columns, and a leaf column's
        // updates of trunk rows (replayed in order), are
        // serial; the rest runs per group.
        let mut serial = 0f64;
        let mut work = vec![0f64; groups.len()];
        for (c, g) in group_of.iter().enumerate() {
            let mut b = 0f64;
            for &r in &li[lp[c]..lp[c + 1]] {
                if *g == NO_GROUP {
                    if group_of[r] != NO_GROUP {
                        return None;
                    }
                } else if group_of[r] == NO_GROUP {
                    b += 1.0;
                } else if group_of[r] != *g {
                    return None;
                }
            }
            let l = (lp[c + 1] - lp[c]) as f64;
            if *g == NO_GROUP {
                serial += l * l;
            } else {
                serial += b * b;
                work[*g] += l * l - b * b;
            }
        }
        // Auto mode weighs the serial trunk replay and the slowest leaf group.
        let (max, sum) = work
            .iter()
            .fold((0f64, 0f64), |(m, s), &w| (m.max(w), s + w));
        // A pattern without off-diagonal work estimates zero, not 0/0.
        let speedup = (serial + sum) / (serial + max.max(sum / threads as f64)).max(1.0);
        if crate::receipt::profile_requested() {
            eprintln!(
                "QDLDLPLAN groups={} trunk={} speedup={speedup:.2}",
                groups.len(),
                trunk.len()
            );
        }
        if speedup < 2.0 {
            return None;
        }

        // Owner-local column storage.
        let mut rank_of = vec![0usize; n];
        let mut stores = Vec::with_capacity(groups.len());
        for cols in &groups {
            for (r, &c) in cols.iter().enumerate() {
                rank_of[c] = r;
            }
            stores.push(ColStore::new(cols.clone(), lnz));
        }
        for (r, &c) in trunk.iter().enumerate() {
            rank_of[c] = r;
        }
        let trunk_store = ColStore::new(trunk.clone(), lnz);

        let mut ws: Vec<_> = groups
            .iter()
            .map(|g| GroupWs::new(g, lp, li, &group_of))
            .collect();
        let mut source = vec![usize::MAX; n];
        let a = &symbolic.triuA;
        for &k in &trunk {
            // A junction has children and therefore cannot be column zero.
            for p in a.colptr[k]..a.colptr[k + 1] {
                source[a.rowval[p]] = p;
            }
            let words = &symbolic.row_cols[symbolic.row_ptr[k - 1]..symbolic.row_ptr[k]];
            for (c, _) in recorded_columns(words, n) {
                let g = group_of[c];
                if g != NO_GROUP {
                    let w = &mut ws[g];
                    w.border_cols
                        .push((rank_of[c], std::mem::replace(&mut source[c], usize::MAX)));
                    let end = w.border_cols.len();
                    match w.border_rows.last_mut() {
                        Some((row, last)) if *row == k => *last = end,
                        _ => w.border_rows.push((k, end)),
                    }
                }
            }
        }

        Some(Self {
            groups,
            group_of,
            rank_of,
            trunk,
            stores,
            trunk_store,
            ws,
            trunk_y: vec![T::zero(); n],
        })
    }

    pub(super) fn parallelisable(&self) -> bool {
        self.groups.len() > 1
    }

    /// (leaf group count, trunk size) for diagnostics.
    pub(super) fn shape(&self) -> (usize, usize) {
        (self.groups.len(), self.trunk.len())
    }

    /// Numeric LDLᵀ factorisation on `pool`.  Produces bit-identical results
    /// to `_factor_inner`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn factor(
        &mut self,
        pool: &rayon::ThreadPool,
        ap: &[usize],
        ai: &[usize],
        ax: &[T],
        lp: &mut [usize],
        li: &mut [usize],
        lx: &mut [T],
        d: &mut [T],
        dinv: &mut [T],
        lnz: &[usize],
        row_ptr: &[usize],
        row_cols: &[u32],
        dsigns: &[i8],
        regularize_enable: bool,
        regularize_eps: T,
        regularize_delta: T,
        regularize_count: &mut usize,
    ) -> Result<usize, QDLDLError> {
        // Global colptr, identical to the serial preamble.
        lp[0] = 0;
        let mut acc = 0;
        for (lp, l) in zip(&mut lp[1..], lnz) {
            acc += l;
            *lp = acc;
        }
        for store in &mut self.stores {
            store.reset();
        }
        self.trunk_store.reset();
        d.fill(T::zero());
        for w in &mut self.ws {
            w.y_vals[..w.d.len()].fill(T::zero());
            w.d.fill(T::zero());
            w.dinv.fill(T::zero());
            w.pos_count = 0;
            w.reg_count = 0;
            w.err = false;
        }
        *regularize_count = 0;

        // Row 0 diagonal, exactly as the serial path.
        d[0] = ax[0];
        if regularize_enable {
            let sign = T::from_i8(dsigns[0]).unwrap();
            if d[0] * sign < regularize_eps {
                d[0] = regularize_delta * sign;
                *regularize_count += 1;
            }
        }
        if d[0].is_zero() {
            return Err(QDLDLError::ZeroPivot);
        }
        let mut pos_count = (d[0] > T::zero()) as usize;
        dinv[0] = T::recip(d[0]);
        // Column 0 is consumed by the preamble even when it belongs to a
        // leaf group; mirror the seed values into the owner's workspace.
        if self.group_of[0] != NO_GROUP {
            let (w, r) = (&mut self.ws[self.group_of[0]], self.rank_of[0]);
            w.d[r] = d[0];
            w.dinv[r] = dinv[0];
        }

        let params = (dsigns, regularize_enable, regularize_eps, regularize_delta);
        let path = |k: usize| recorded_columns(&row_cols[row_ptr[k - 1]..row_ptr[k]], lnz.len());

        // Phase A: leaf groups are independent; each runs the serial row
        // loop restricted to its own columns on private storage.
        let group_of = &self.group_of;
        let rank_of = &self.rank_of;
        pool.install(|| {
            self.ws
                .par_iter_mut()
                .zip(self.stores.par_iter_mut())
                .zip(self.groups.par_iter())
                .for_each(|((w, store), cols)| {
                    for &k in cols {
                        if k == 0 {
                            continue; // handled by the preamble
                        }
                        leaf_row(k, ap, ai, ax, path(k), group_of, w, store, rank_of, params);
                        if w.err {
                            return;
                        }
                    }
                    w.factor_border(ax, rank_of, store);
                })
        });
        for (cols, w) in self.groups.iter().zip(self.ws.iter()) {
            for (r, &k) in cols.iter().enumerate() {
                if k != 0 {
                    d[k] = w.d[r];
                    dinv[k] = w.dinv[r];
                }
            }
            pos_count += w.pos_count;
            *regularize_count += w.reg_count;
        }
        if self.ws.iter().any(|w| w.err) {
            return Err(QDLDLError::ZeroPivot);
        }

        // All leaf-to-trunk coefficients are ready. Only the dependent
        // trunk pivots remain, with leaf updates replayed in original order.
        for t in 0..self.trunk.len() {
            let k = self.trunk[t];
            self.trunk_row(k, ap, ai, ax, path(k), d, dinv, params, regularize_count);
            if d[k].is_zero() {
                return Err(QDLDLError::ZeroPivot);
            }
            if d[k] > T::zero() {
                pos_count += 1;
            }
            dinv[k] = T::recip(d[k]);
        }

        // Assemble the global factor from the per-owner stores.
        for store in &self.stores {
            for (r, &c) in store.cols.iter().enumerate() {
                let (f, l) = (store.lp[r], store.lp[r] + lnz[c]);
                li[lp[c]..lp[c] + lnz[c]].copy_from_slice(&store.li[f..l]);
                lx[lp[c]..lp[c] + lnz[c]].copy_from_slice(&store.lx[f..l]);
            }
        }
        let ts = &self.trunk_store;
        for (r, &c) in ts.cols.iter().enumerate() {
            let (f, l) = (ts.lp[r], ts.lp[r] + lnz[c]);
            li[lp[c]..lp[c] + lnz[c]].copy_from_slice(&ts.li[f..l]);
            lx[lp[c]..lp[c] + lnz[c]].copy_from_slice(&ts.lx[f..l]);
        }

        Ok(pos_count)
    }

    /// Replay the leaf and trunk columns in the original row order.
    #[allow(clippy::too_many_arguments)]
    fn trunk_row(
        &mut self,
        k: usize,
        ap: &[usize],
        ai: &[usize],
        ax: &[T],
        mut path: impl Iterator<Item = (usize, usize)>,
        d: &mut [T],
        dinv: &[T],
        params: (&[i8], bool, T, T),
        regularize_count: &mut usize,
    ) {
        let (dsigns, regularize_enable, regularize_eps, regularize_delta) = params;

        let mut dk = T::zero();
        for i in ap[k]..ap[k + 1] {
            let col = ai[i];
            if col == k {
                dk = ax[i];
            } else if self.group_of[col] == NO_GROUP {
                self.trunk_y[col] = ax[i];
            }
        }

        while let Some((cidx, run)) = path.next() {
            let g = self.group_of[cidx];
            let r = self.rank_of[cidx];
            if g == NO_GROUP {
                // Each next column in the run is the previous column's
                // parent, so a run starting on the trunk stays on the trunk.
                debug_assert!((cidx..cidx + run).all(|c| self.group_of[c] == NO_GROUP));
                for _ in 1..run {
                    path.next();
                }
                let store = &mut self.trunk_store;
                for &slot in &store.next[r..r + run] {
                    store.li[slot] = k;
                }
                sweep_columns(
                    run,
                    cidx,
                    &mut self.trunk_y,
                    &store.lp[r..],
                    &store.li,
                    &mut store.lx,
                    &mut store.next[r..],
                    dinv,
                    &mut dk,
                );
            } else {
                let w = &self.ws[g];
                let store = &mut self.stores[g];
                let border = w.border(r);
                let first = store.lp[r + 1] - border.len();
                let pos = store.next[r];
                let y = w.border_values[border.start + (pos - first)];
                for p in first..pos {
                    self.trunk_y[store.li[p]] -= store.lx[p] * y;
                }
                dk -= y * store.lx[pos];
                store.next[r] += 1;
            }
        }

        d[k] = dk;
        if regularize_enable {
            let sign = T::from_i8(dsigns[k]).unwrap();
            if d[k] * sign < regularize_eps {
                d[k] = regularize_delta * sign;
                *regularize_count += 1;
            }
        }
    }

    /// Parallel `x = L⁻ᵀ D⁻¹ L⁻¹ x` for K row-interleaved right-hand sides.
    pub(super) fn solve<const K: usize>(
        &mut self,
        pool: &rayon::ThreadPool,
        lp: &[usize],
        li: &[usize],
        lx: &[T],
        dinv: &[T],
        x: &mut [T],
    ) {
        // Forward solve (L+I)x = b.  Leaf columns scatter into their own
        // group and into trunk positions; the latter are replayed in global
        // column order afterwards.
        let (group_of, rank_of) = (&self.group_of, &self.rank_of);
        let xr: &[T] = x;
        pool.install(|| {
            self.ws
                .par_iter_mut()
                .zip(self.groups.par_iter())
                .for_each(|(w, cols)| {
                    if K > 1 && w.y_vals.len() < K * cols.len() {
                        w.y_vals.resize(K * cols.len(), T::zero());
                        w.border_values
                            .resize(K * w.border_ptr[cols.len()], T::zero());
                    }
                    for (b, &c) in w.y_vals.chunks_exact_mut(K).zip(cols) {
                        b.copy_from_slice(rhs_row::<T, K>(xr, c));
                    }
                    for (r, &i) in cols.iter().enumerate() {
                        let xi = *rhs_row::<T, K>(&w.y_vals, r);
                        let border = w.border(r);
                        let first = lp[i + 1] - border.len();
                        for p in lp[i]..first {
                            let y = rhs_row_mut::<T, K>(&mut w.y_vals, rank_of[li[p]]);
                            for c in 0..K {
                                y[c] -= lx[p] * xi[c];
                            }
                        }
                        for (delta, &l) in w.border_values[K * border.start..K * border.end]
                            .chunks_exact_mut(K)
                            .zip(&lx[first..lp[i + 1]])
                        {
                            for c in 0..K {
                                delta[c] = l * xi[c];
                            }
                        }
                    }
                });
        });
        // Trunk columns have only trunk rows. Leaf values can stay with their group
        // until back substitution; replay their updates in global column order.
        for (i, &g) in self.group_of.iter().enumerate() {
            if g == NO_GROUP {
                let xi = *rhs_row::<T, K>(x, i);
                for idx in lp[i]..lp[i + 1] {
                    let y = rhs_row_mut::<T, K>(x, li[idx]);
                    for c in 0..K {
                        y[c] -= lx[idx] * xi[c];
                    }
                }
            } else {
                let w = &self.ws[g];
                let border = w.border(rank_of[i]);
                let end = lp[i + 1];
                for (&row, delta) in li[end - border.len()..end]
                    .iter()
                    .zip(w.border_values[K * border.start..K * border.end].chunks_exact(K))
                {
                    let y = rhs_row_mut::<T, K>(x, row);
                    for c in 0..K {
                        y[c] -= delta[c];
                    }
                }
            }
        }

        // Combined D⁻¹Lᵀ solve: trunk columns first (they only depend on
        // trunk values), then leaf groups in parallel.
        for &i in self.trunk.iter().rev() {
            let mut s = [T::zero(); K];
            for idx in lp[i]..lp[i + 1] {
                let xj = rhs_row::<T, K>(x, li[idx]);
                for c in 0..K {
                    s[c] += lx[idx] * xj[c];
                }
            }
            let xi = rhs_row_mut::<T, K>(x, i);
            for c in 0..K {
                xi[c] *= dinv[i];
                xi[c] -= s[c];
            }
        }
        let xr: &[T] = x;
        pool.install(|| {
            self.ws
                .par_iter_mut()
                .zip(self.groups.par_iter())
                .for_each(|(w, cols)| {
                    for (r, &i) in cols.iter().enumerate().rev() {
                        let mut s = [T::zero(); K];
                        for idx in lp[i]..lp[i + 1] {
                            let lij = li[idx];
                            let xj = if group_of[lij] != NO_GROUP {
                                rhs_row::<T, K>(&w.y_vals, rank_of[lij])
                            } else {
                                rhs_row::<T, K>(xr, lij)
                            };
                            for c in 0..K {
                                s[c] += lx[idx] * xj[c];
                            }
                        }
                        let xi = rhs_row_mut::<T, K>(&mut w.y_vals, r);
                        for c in 0..K {
                            xi[c] *= dinv[i];
                            xi[c] -= s[c];
                        }
                    }
                });
        });
        for (w, cols) in self.ws.iter().zip(&self.groups) {
            for (b, &i) in w.y_vals.chunks_exact(K).zip(cols) {
                rhs_row_mut::<T, K>(x, i).copy_from_slice(b);
            }
        }
    }
}

#[inline]
fn rhs_row<T, const K: usize>(x: &[T], i: usize) -> &[T; K] {
    x[K * i..].first_chunk().unwrap()
}

#[inline]
fn rhs_row_mut<T, const K: usize>(x: &mut [T], i: usize) -> &mut [T; K] {
    x[K * i..].first_chunk_mut().unwrap()
}

/// The leaf-row elimination for one group, identical in order and arithmetic
/// to the serial `_factor_inner` loop restricted to `cols`.
#[allow(clippy::too_many_arguments)]
fn leaf_row<T: FloatT>(
    k: usize,
    ap: &[usize],
    ai: &[usize],
    ax: &[T],
    path: impl Iterator<Item = (usize, usize)>,
    group_of: &[usize],
    ws: &mut GroupWs<T>,
    store: &mut ColStore<T>,
    rank_of: &[usize],
    params: (&[i8], bool, T, T),
) {
    let (dsigns, regularize_enable, regularize_eps, regularize_delta) = params;
    let y_vals = &mut ws.y_vals;

    // Every column on the path lies below `k` in its leaf subtree.
    let rk = rank_of[k];
    for i in ap[k]..ap[k + 1] {
        let bidx = ai[i];
        if bidx == k {
            ws.d[rk] = ax[i];
            continue;
        }
        debug_assert_eq!(group_of[bidx], group_of[k]);
        y_vals[rank_of[bidx]] = ax[i];
    }

    for (cidx, _) in path {
        debug_assert_eq!(group_of[cidx], group_of[k]);
        let r = rank_of[cidx];
        let tmp = store.next[r];
        let y_c = y_vals[r];
        for idx in store.lp[r]..tmp {
            let lxj = store.lx[idx];
            let lij = store.li[idx];
            debug_assert_eq!(group_of[lij], group_of[k]);
            y_vals[rank_of[lij]] -= lxj * y_c;
        }
        let ltmp = y_c * ws.dinv[r];
        store.lx[tmp] = ltmp;
        store.li[tmp] = k;
        store.next[r] += 1;
        ws.d[rk] -= y_c * ltmp;
        y_vals[r] = T::zero();
    }

    if regularize_enable {
        let sign = T::from_i8(dsigns[k]).unwrap();
        if ws.d[rk] * sign < regularize_eps {
            ws.d[rk] = regularize_delta * sign;
            ws.reg_count += 1;
        }
    }
    if ws.d[rk].is_zero() {
        ws.err = true;
        return;
    }
    if ws.d[rk] > T::zero() {
        ws.pos_count += 1;
    }
    ws.dinv[rk] = T::recip(ws.d[rk]);
}

#[cfg(test)]
mod tests {
    use crate::algebra::CscMatrix;
    use crate::qdldl::{QDLDLFactorisation, QDLDLSettingsBuilder};
    use rayon::ThreadPoolBuilder;
    use std::sync::Arc;

    /// Dense-block arrow matrix: `nblocks` dense diagonal blocks of size
    /// `bs` followed by `ntr` dense border columns.  With the identity
    /// permutation each leaf subtree is one block and the border is the
    /// trunk — the same shape as the condensed Schur systems of sampled
    /// problems.
    fn arrow_matrix(nblocks: usize, bs: usize, ntr: usize) -> CscMatrix<f64> {
        let nleaf = nblocks * bs;
        let n = nleaf + ntr;
        let mut colptr = Vec::with_capacity(n + 1);
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        colptr.push(0);
        for c in 0..n {
            let bs_of = c / bs;
            let start = if c < nleaf { bs_of * bs } else { 0 };
            for r in start..=c {
                rowval.push(r);
                // Non-dyadic values: accumulation-order differences show up
                // in the last bits, so the test detects ordering mistakes.
                let v = if r == c {
                    8.0 + (c % 7) as f64 * 0.3
                } else {
                    let s = ((r * 3 + c * 5) % 4) as f64 - 1.5;
                    s * 0.13 + 0.007
                };
                nzval.push(v);
            }
            colptr.push(rowval.len());
        }
        CscMatrix {
            m: n,
            n,
            colptr,
            rowval,
            nzval,
        }
    }

    fn assert_factors_equal(fa: &QDLDLFactorisation<f64>, fb: &QDLDLFactorisation<f64>) {
        assert_eq!(fa.L.colptr, fb.L.colptr);
        assert_eq!(fa.L.rowval, fb.L.rowval);
        assert_eq!(fa.L.nzval, fb.L.nzval);
        assert_eq!(fa.D, fb.D);
        assert_eq!(fa.Dinv, fb.Dinv);
        assert_eq!(fa.positive_inertia(), fb.positive_inertia());
        assert_eq!(fa.regularize_count(), fb.regularize_count());
    }

    fn pool(threads: usize) -> Arc<rayon::ThreadPool> {
        Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn parallel_factor_solve_bitwise_identical() {
        let a = arrow_matrix(5, 6, 3);
        let n = a.n;
        let opts = QDLDLSettingsBuilder::default()
            .perm((0..n).collect())
            .build()
            .unwrap();

        // serial factorisation (no pool)
        let mut serial = QDLDLFactorisation::new(&a, Some(opts.clone())).unwrap();
        serial.refactor().unwrap();
        assert_eq!(serial.threads(), 1);

        // parallel factorisation
        let mut par = QDLDLFactorisation::new(&a, Some(opts)).unwrap();
        par.set_pool(Some(pool(4)));
        assert!(par.threads() > 1);
        // A pool attached to an existing factor may solve before its first
        // parallel refactor. Both operations reuse the same border storage.
        let mut x = vec![1.; n];
        let mut y = x.clone();
        serial.solve(&mut x);
        par.solve(&mut y);
        assert_eq!(x, y);
        // A pair and an odd tail reuse the scratch before the next refactor.
        let rhs: Vec<_> = (0..3 * n).map(|i| ((11 * i) % 23) as f64 - 10.).collect();
        let mut expected = rhs.clone();
        for column in expected.chunks_exact_mut(n) {
            serial.solve(column);
        }
        let mut actual = vec![0.; rhs.len()];
        par.solve_many(&mut actual, &rhs, 3);
        assert_eq!(actual, expected);
        par.refactor().unwrap();

        assert_factors_equal(&serial, &par);

        // a second refactor through update_values must stay identical too
        let idx: Vec<usize> = (0..a.nnz()).collect();
        let vals: Vec<f64> = a.nzval.iter().map(|v| *v * 0.5 + 0.125).collect();
        serial.update_values(&idx, &vals);
        serial.refactor().unwrap();
        par.update_values(&idx, &vals);
        par.refactor().unwrap();
        assert_factors_equal(&serial, &par);

        // solves must be bitwise identical
        let b0: Vec<f64> = (0..n).map(|i| ((i * 11) % 9) as f64 - 4.0).collect();
        let (mut b1, mut b2) = (b0.clone(), b0.clone());
        serial.solve(&mut b1);
        par.solve(&mut b2);
        assert_eq!(b1, b2);
    }

    /// A fork-join sparse structure (four chains merging) exercises the
    /// parallel plan outside the pure arrow case; a trunk-heavy arrow and a
    /// plain chain exercise the serial fallback when the plan would not pay
    /// or finds no parallelism.
    #[test]
    fn parallel_fallback_and_fork() {
        // fork: columns 0..31 form four chains of eight joining the trunk
        // columns 32..33 (dense border); then a 12-column border over two
        // pairs holds nearly all the work and stays serial
        for (blocks, bs, border, parallel) in [(4, 8, 2, true), (2, 2, 12, false)] {
            let a = arrow_matrix(blocks, bs, border);
            let n = a.n;
            let opts = QDLDLSettingsBuilder::default()
                .perm((0..n).collect())
                .build()
                .unwrap();
            let mut serial = QDLDLFactorisation::new(&a, Some(opts.clone())).unwrap();
            serial.refactor().unwrap();
            let mut par = QDLDLFactorisation::new(&a, Some(opts)).unwrap();
            par.set_pool(Some(pool(3)));
            assert_eq!(par.threads() > 1, parallel);
            par.refactor().unwrap();
            assert_factors_equal(&serial, &par);
        }

        // tridiagonal chain: single group, serial path still exact
        let n = 8;
        let mut colptr = vec![0usize];
        let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
        for c in 0..n {
            if c > 0 {
                rowval.push(c - 1);
                nzval.push(0.5);
            }
            rowval.push(c);
            nzval.push(4.0);
            colptr.push(rowval.len());
        }
        let tri = CscMatrix {
            m: n,
            n,
            colptr,
            rowval,
            nzval,
        };
        let mut f = QDLDLFactorisation::new(&tri, None).unwrap();
        f.set_pool(Some(pool(2)));
        f.refactor().unwrap();
        let mut b = vec![1.0f64; n];
        f.solve(&mut b);
        assert!(b.iter().all(|v| (*v).is_finite()));
    }
}
