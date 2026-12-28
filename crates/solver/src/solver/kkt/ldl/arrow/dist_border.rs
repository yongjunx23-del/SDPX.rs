//! True 2D block-cyclic distributed MPI border factorization and triangular solve
//! (`DistBorder2D<T>`) for large multi-node MPFR arrow borders (`t >= DIST2D_MIN`, `P >= 2`).
//!
//! Architecture:
//! - Maps `P` MPI ranks onto a near-square 2D process grid `(pr, pc)` with dedicated
//!   row (`row_comm`, size `pc`) and column (`col_comm`, size `pr`) communicators.
//! - Stores ONLY the lower-triangle tiles `(I, J)` (`I >= J`) owned by `(I % pr, J % pc)`,
//!   cutting border memory per rank from `O(t^2)` (replicated) to `O(t^2 / (2 P))`.
//! - Assembles the border directly from owned leaves in slabs bounded on BOTH outgoing
//!   and incoming MPI buffers (`<= 192 MiB / rank`, always `<< INT_MAX`), using a
//!   single-stage `MPI_Alltoallv` + deterministic rank-order sum (`0..P`). Pending
//!   residue leaves compute only the rectangular sub-block needed by each slab so
//!   intermediate memory never scales with `O(Σ q_l^2)`.
//! - Factors with right-looking 2D block-cyclic blocked LDLᵀ: each `nb x nb` panel step
//!   broadcasts `O(t * nb / pr)` across `row_comm` and gathers `O(t * nb / pc)` along
//!   `col_comm` (`O(t^2 / sqrt(P))` total communication), followed by 100% local
//!   RNS-GEMM trailing updates (`1/P` flops per rank).
//! - Solves both single-RHS and multi-RHS systems (`L D L^T x = b`) in distributed 2D
//!   with `O(t * cols)` total communication.
//! - Single-node (`P == 1`) never constructs `DistBorder2D<T>` (0% overhead).

use super::dense_leaf::{exact_product, ldl_dots, run_on_pool, solve_unit_lower_t, zeros};
use super::leaf::{contribution_product, residue_contribution, Leaf};
use super::{triangular_number, Source};
use crate::algebra::FloatT;
use crate::mpi::Grid2D;
use rayon::prelude::*;

/// Minimum border order `t` at which multi-rank MPFR arrows switch to 2D
/// block-cyclic distributed storage and factorization. Smaller borders
/// (e.g. `t < 2048`, `< 320 MiB`) stay on the contiguous `DenseLeaf` path where
/// recursive `factor_rec_mpi` has lower CRT overhead.
pub(super) const DIST2D_MIN: usize = 2048;

/// Maximum per-rank contiguous dense fallback border size (`4 GiB`).
/// Above this threshold, `DistBorder2D` refuses to materialize a replicated
/// `t x t` fallback in `self.tf` (avoiding 100+ GiB/rank OOM on huge borders)
/// and enables distributed storage even on `1 x P` prime-rank grids.
pub(super) const DIST2D_DENSE_FALLBACK_MAX_BYTES: usize = 4usize << 30;

/// Returns `true` when `(t, p_size)` qualifies for 2D block-cyclic distributed
/// storage: large border (`t >= DIST2D_MIN`) on a true 2D process grid
/// (`pr >= 2 && pc >= 2`, avoiding degenerate 1D `1 x P` grids at `P = 2` or
/// prime `P` where panel TRSM has zero row parallelism).
pub(super) fn qualifies(t: usize, p_size: usize) -> bool {
    if t < DIST2D_MIN || p_size < 4 {
        return false;
    }
    let (pr, pc) = Grid2D::dims(p_size);
    pr >= 2 && pc >= 2
}

/// Type-aware admission for distributed border storage: accepts all 2D grids
/// from [`qualifies`], plus ANY multi-rank grid (`p_size >= 2`, including prime
/// `P` or `P = 2`) whenever a replicated `t x t` dense border would exceed
/// [`DIST2D_DENSE_FALLBACK_MAX_BYTES`].
pub(super) fn qualifies_for<T: FloatT>(t: usize, p_size: usize) -> bool {
    if qualifies(t, p_size) {
        return true;
    }
    if t < DIST2D_MIN || p_size < 2 {
        return false;
    }
    t.saturating_mul(t)
        .saturating_mul(std::mem::size_of::<T>())
        > DIST2D_DENSE_FALLBACK_MAX_BYTES
}

/// Maximum per-rank send or receive byte budget for one assembly slab.
/// Keeps every MPI count/displacement well below `INT_MAX` even on wide
/// 1024-bit portable-wire grids.
const MAX_ASSEMBLY_SLAB_BYTES: usize = 192 << 20;

/// Coupled index subranges `(ra0, ra1, cb0, cb1)` of a leaf intersecting the
/// lower-triangle tile `[r0..r0+m_i] × [c0..c0+n_j]`.
#[inline]
fn tile_coupled_range(
    coupled: &[usize],
    r0: usize,
    m_i: usize,
    c0: usize,
    n_j: usize,
) -> Option<(usize, usize, usize, usize)> {
    let ra0 = coupled.partition_point(|&x| x < c0);
    let ra1 = coupled.partition_point(|&x| x < c0 + n_j);
    if ra0 >= ra1 {
        return None;
    }
    let cb0 = coupled.partition_point(|&x| x < r0.max(c0));
    let cb1 = coupled.partition_point(|&x| x < r0 + m_i);
    (cb0 < cb1 && ra0 < cb1).then_some((ra0, ra1, cb0, cb1))
}

/// Visit every lower-triangle `C` entry `(lr, lc, value)` in tile
/// `[r0..r0+m_i] × [c0..c0+n_j]`. Stops early and returns `true` when `f`
/// returns `true`.
#[inline]
fn for_each_c_entry_in_tile<T: FloatT>(
    src: &Source<'_, T>,
    r0: usize,
    m_i: usize,
    c0: usize,
    n_j: usize,
    mut f: impl FnMut(usize, usize, T) -> bool,
) -> bool {
    let (kkt, owner, local) = (src.kkt, src.owner, src.local);
    let first_row_id = src.trunk[c0];
    let last_row_id = src.trunk[c0 + n_j - 1];
    for lr in 0..m_i {
        let b = r0 + lr;
        let j = src.trunk[b];
        let p0 = kkt.colptr[j];
        let p1 = kkt.colptr[j + 1];
        let col_rows = &kkt.rowval[p0..p1];
        let start_q = p0 + col_rows.partition_point(|&rid| rid < first_row_id);
        for q in start_q..p1 {
            let rid = kkt.rowval[q];
            if rid > last_row_id {
                break;
            }
            if owner[rid] == usize::MAX {
                let a = local[rid];
                if a >= c0 && a < c0 + n_j && a <= b && f(lr, a - c0, src.value(q)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Split `sbuf` into disjoint per-destination slices matching `send_counts`
/// and apply `f(&dest_tiles[dest], dst_slice)` across destinations (in parallel
/// when `split_pool` is present and `p_size > 1`).
fn scatter_into_dests<T: FloatT>(
    sbuf: &mut [T],
    send_counts: &[usize],
    dest_tiles: &[Vec<(usize, usize)>],
    split_pool: Option<&rayon::ThreadPool>,
    f: impl Fn(&[(usize, usize)], &mut [T]) + Sync,
) {
    let p_size = send_counts.len();
    let mut dest_slices: Vec<(usize, &mut [T])> = Vec::with_capacity(p_size);
    let mut srest = sbuf;
    for (dest, &cnt) in send_counts.iter().enumerate() {
        let (head, tail) = srest.split_at_mut(cnt);
        dest_slices.push((dest, head));
        srest = tail;
    }
    let run = |(dest, dst): &mut (usize, &mut [T])| f(&dest_tiles[*dest], dst);
    match split_pool.filter(|_| p_size > 1) {
        Some(p) => p.install(|| dest_slices.par_iter_mut().for_each(run)),
        None => dest_slices.iter_mut().for_each(run),
    }
}

#[inline]
fn alloc_zeros<T: FloatT>(len: usize, pool: Option<&rayon::ThreadPool>) -> Vec<T> {
    match pool.filter(|p| p.current_num_threads() > 1 && len >= 4096) {
        Some(p) => {
            let ways = p.current_num_threads();
            p.install(|| zeros(len, ways))
        }
        None => vec![T::zero(); len],
    }
}

/// Validate every pivot in a diagonal block: finite and strictly matching its
/// expected sign in `signs`. A wrong-sign pivot under `reg == None` (which can
/// arise from cancellation across separately rounded trailing Schur updates) is
/// rejected so all ranks collectively fall through to exact-dot recovery.
#[inline]
fn block_pivots_match_signs<T: FloatT>(
    d_k: &[T],
    sign_fn: &(dyn Fn(usize) -> T + Sync),
) -> bool {
    d_k.iter()
        .enumerate()
        .all(|(i, &di)| di.is_finite() && di * sign_fn(i) > T::zero())
}

/// Choose a block size `nb` (starting from 256 for `n >= 2048` or 128 otherwise)
/// shrunk by powers of two down to `1` if needed so that even a SINGLE tile
/// fits strictly within `max_slab_bytes` for all `p_size` ranks and `unit_bytes`
/// wire/native size. Returns `None` if not even a `1 x 1` tile can fit within
/// `max_slab_bytes`.
fn choose_block_size(
    n: usize,
    p_size: usize,
    unit_bytes: usize,
    max_slab_bytes: usize,
) -> Option<usize> {
    if n == 0 || p_size == 0 || unit_bytes == 0 || max_slab_bytes == 0 {
        return None;
    }
    let mut nb: usize = if n >= 2048 { 256 } else { 128 };
    let tile_recv = |b: usize| {
        b.saturating_mul(b)
            .saturating_mul(p_size)
            .saturating_mul(unit_bytes)
    };
    while nb > 1 && tile_recv(nb) > max_slab_bytes {
        nb /= 2;
    }
    if tile_recv(nb) <= max_slab_bytes {
        Some(nb)
    } else {
        None
    }
}

/// Upper bound for caching a single pending residue leaf's symmetric `SYRK`
/// upper-triangle product across the adjacent slabs that intersect it.
const MAX_SINGLE_TEMP_SYRK_BYTES: usize = 256 << 20;

/// Aggregate cap for live temporary `SYRK` products during assembly (precomputed
/// concurrently across all MPI ranks before the collective slab loop and freed
/// immediately after each leaf's final intersecting slab).
const MAX_TEMP_SYRK_BYTES: usize = 1024 << 20;

/// Partition all lower-triangle tiles `(br, bc)` (`0 <= bc <= br < nt`) into
/// balanced 2D-wave slabs such that for EVERY slab (assuming `choose_block_size`
/// succeeded, so every single tile fits within `max_slab_bytes`):
/// 1. Total outgoing bytes `<= max_slab_bytes` (and `<< INT_MAX`),
/// 2. Worst-case receiver incoming bytes `max_dest * P * unit_bytes <= max_slab_bytes`,
/// 3. Tiles are walked in `pr x pc` process-grid waves across `pc`-wide column
///    groups so every slab spreads traffic evenly across ALL `P = pr * pc`
///    receivers (avoiding `P -> pr` incast congestion and cutting slab count by
///    `~pc`-fold while keeping each slab's bounding rectangle compact).
/// 4. Each slab's tiles are sorted in ascending `(bc, br)` order.
fn plan_assembly_slabs(
    n: usize,
    nb: usize,
    pr: usize,
    pc: usize,
    unit_bytes: usize,
    max_slab_bytes: usize,
) -> Vec<Vec<(usize, usize)>> {
    let nt = n.div_ceil(nb);
    let p_size = pr * pc;
    let blen = |b: usize| nb.min(n - b * nb);
    let owner = |br: usize, bc: usize| (br % pr) * pc + (bc % pc);
    let mut slabs: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut cur: Vec<(usize, usize)> = Vec::new();
    let mut dest_elems = vec![0usize; p_size];
    let mut wave_dest_elems = vec![0usize; p_size];
    let mut wave_tiles: Vec<(usize, usize)> = Vec::with_capacity(p_size);
    let mut total_elems = 0usize;

    let flush = |cur: &mut Vec<(usize, usize)>,
                 dest_elems: &mut [usize],
                 total_elems: &mut usize,
                 slabs: &mut Vec<Vec<(usize, usize)>>| {
        if !cur.is_empty() {
            cur.sort_unstable_by_key(|&(br, bc)| (bc, br));
            slabs.push(std::mem::take(cur));
            dest_elems.fill(0);
            *total_elems = 0;
        }
    };

    for cg in (0..nt).step_by(pc) {
        let bc_end = (cg + pc).min(nt);
        for rw in (cg..nt).step_by(pr) {
            let br_end = (rw + pr).min(nt);
            // Collect one `pr x pc` wave (at most 1 tile per MPI rank).
            wave_tiles.clear();
            wave_dest_elems.fill(0);
            let mut wave_total_elems = 0usize;
            for bc in cg..bc_end {
                let nj = blen(bc);
                for br in rw.max(bc)..br_end {
                    let elems = blen(br) * nj;
                    wave_tiles.push((br, bc));
                    wave_total_elems = wave_total_elems.saturating_add(elems);
                    wave_dest_elems[owner(br, bc)] =
                        wave_dest_elems[owner(br, bc)].saturating_add(elems);
                }
            }
            if wave_tiles.is_empty() {
                continue;
            }

            // Check whether the entire wave fits appended to `cur`
            // (including the gathered sparsity-mask buffer `n_tiles * P`).
            let appended_tiles = cur.len().saturating_add(wave_tiles.len());
            let appended_mask = appended_tiles.saturating_mul(p_size);
            let appended_send = total_elems
                .saturating_add(wave_total_elems)
                .saturating_mul(unit_bytes);
            let mut appended_max_dest = 0usize;
            for d in 0..p_size {
                let sum_d = dest_elems[d].saturating_add(wave_dest_elems[d]);
                if sum_d > appended_max_dest {
                    appended_max_dest = sum_d;
                }
            }
            let appended_recv = appended_max_dest
                .saturating_mul(p_size)
                .saturating_mul(unit_bytes);

            if appended_send <= max_slab_bytes
                && appended_recv <= max_slab_bytes
                && appended_mask <= max_slab_bytes
            {
                cur.extend_from_slice(&wave_tiles);
                for d in 0..p_size {
                    dest_elems[d] += wave_dest_elems[d];
                }
                total_elems += wave_total_elems;
                continue;
            }

            // Flush `cur` before starting this wave so whole waves stay intact.
            flush(&mut cur, &mut dest_elems, &mut total_elems, &mut slabs);

            let wave_mask = wave_tiles.len().saturating_mul(p_size);
            let wave_send = wave_total_elems.saturating_mul(unit_bytes);
            let wave_max_dest = wave_dest_elems.iter().copied().max().unwrap_or(0);
            let wave_recv = wave_max_dest
                .saturating_mul(p_size)
                .saturating_mul(unit_bytes);

            if wave_send <= max_slab_bytes
                && wave_recv <= max_slab_bytes
                && wave_mask <= max_slab_bytes
            {
                cur.extend_from_slice(&wave_tiles);
                dest_elems.copy_from_slice(&wave_dest_elems);
                total_elems = wave_total_elems;
            } else {
                // Single wave alone exceeds `max_slab_bytes` (only at very large P):
                // pack tile-by-tile within budget and flush at wave end.
                for &(br, bc) in &wave_tiles {
                    let elems = blen(br) * blen(bc);
                    let dest = owner(br, bc);
                    let next_tiles = cur.len().saturating_add(1);
                    let next_mask = next_tiles.saturating_mul(p_size);
                    let next_total = total_elems.saturating_add(elems);
                    let next_dest = dest_elems[dest].saturating_add(elems);
                    let send_bytes = next_total.saturating_mul(unit_bytes);
                    let recv_bytes = next_dest
                        .saturating_mul(p_size)
                        .saturating_mul(unit_bytes);
                    if !cur.is_empty()
                        && (send_bytes > max_slab_bytes
                            || recv_bytes > max_slab_bytes
                            || next_mask > max_slab_bytes)
                    {
                        flush(&mut cur, &mut dest_elems, &mut total_elems, &mut slabs);
                    }
                    cur.push((br, bc));
                    dest_elems[dest] += elems;
                    total_elems += elems;
                }
                flush(&mut cur, &mut dest_elems, &mut total_elems, &mut slabs);
            }
        }
        // Never wrap a slab across disconnected column-groups `cg` so
        // rectangular fallback bounding boxes stay tightly bounded inside one
        // contiguous `pc`-wide strip.
        flush(&mut cur, &mut dest_elems, &mut total_elems, &mut slabs);
    }
    flush(&mut cur, &mut dest_elems, &mut total_elems, &mut slabs);
    slabs
}

pub(super) struct DistBorder2D<T: FloatT> {
    grid: Grid2D,
    n: usize,
    nb: usize,
    nt: usize,
    local_rows: Vec<usize>,
    local_cols: Vec<usize>,
    /// Owned lower-triangle tiles `(I, J)` (`I >= J`, `I % pr == my_r`, `J % pc == my_c`),
    /// indexed by `li * local_cols.len() + lj` in column-major `m_I x n_J` layout.
    tiles: Vec<Option<Vec<T>>>,
    /// Replicated inverse diagonal `D^{-1}` of length `n` (tiny: `8192 x 64B = 512 KiB`).
    dinv: Vec<T>,
}

impl<T: FloatT> DistBorder2D<T> {
    pub(super) fn try_new(
        n: usize,
        world: crate::mpi::World,
        pool: Option<&rayon::ThreadPool>,
    ) -> Option<Self> {
        let unit_bytes = std::mem::size_of::<T>()
            .max(T::wire_size().unwrap_or(0))
            .max(8);
        let nb = choose_block_size(n, world.size(), unit_bytes, MAX_ASSEMBLY_SLAB_BYTES)?;
        Some(Self::with_block_size(n, nb, world, pool))
    }

    pub(super) fn with_block_size(
        n: usize,
        nb: usize,
        world: crate::mpi::World,
        pool: Option<&rayon::ThreadPool>,
    ) -> Self {
        let grid = Grid2D::new(world);
        let nt = n.div_ceil(nb);
        let local_rows: Vec<usize> = (grid.my_r..nt).step_by(grid.pr).collect();
        let local_cols: Vec<usize> = (grid.my_c..nt).step_by(grid.pc).collect();
        let nlr = local_rows.len();
        let nlc = local_cols.len();
        let mut tiles = Vec::with_capacity(nlr * nlc);
        for &br in &local_rows {
            let m_i = nb.min(n - br * nb);
            for &bc in &local_cols {
                if br >= bc {
                    let n_j = nb.min(n - bc * nb);
                    let len = m_i * n_j;
                    let buf = pool
                        .and_then(|p| crate::algebra::scratch::spread_vec(len, |_| T::zero(), p))
                        .unwrap_or_else(|| vec![T::zero(); len]);
                    tiles.push(Some(buf));
                } else {
                    tiles.push(None);
                }
            }
        }
        Self {
            grid,
            n,
            nb,
            nt,
            local_rows,
            local_cols,
            tiles,
            dinv: vec![T::zero(); n],
        }
    }

    #[inline]
    fn block_len(&self, b: usize) -> usize {
        self.nb.min(self.n - b * self.nb)
    }

    #[inline]
    fn tile_slot(&self, br: usize, bc: usize) -> usize {
        debug_assert_eq!(br % self.grid.pr, self.grid.my_r);
        debug_assert_eq!(bc % self.grid.pc, self.grid.my_c);
        debug_assert!(br >= bc);
        let li = br / self.grid.pr;
        let lj = bc / self.grid.pc;
        li * self.local_cols.len() + lj
    }

    #[inline]
    fn tile(&self, br: usize, bc: usize) -> &[T] {
        let slot = self.tile_slot(br, bc);
        self.tiles[slot]
            .as_deref()
            .expect("owned lower-triangle tile must be allocated")
    }

    #[inline]
    fn tile_mut(&mut self, br: usize, bc: usize) -> &mut [T] {
        let slot = self.tile_slot(br, bc);
        self.tiles[slot]
            .as_deref_mut()
            .expect("owned lower-triangle tile must be allocated")
    }

    /// 1-stage slabbed direct 2D border assembly from owned leaves and rank-0 `C`:
    /// `S_{lower} = C_{lower} - Σ_{leaves} (Y_l D_l^{-1} Y_l^T)_{lower}`.
    ///
    /// Both outgoing and worst-case incoming slab buffers are strictly bounded
    /// by `MAX_ASSEMBLY_SLAB_BYTES` (`<= 192 MiB`, safely `<< INT_MAX`), and
    /// pending residue leaves compute only the rectangular sub-block needed for
    /// each slab (bounded memory, zero full `O(Σ q_l^2)` blowup).
    pub(super) fn assemble_from_leaves(
        &mut self,
        source: Option<&Source<'_, T>>,
        leaves: &mut [Leaf<T>],
        pool: Option<&rayon::ThreadPool>,
    ) {
        let timer = crate::receipt::start();
        let n = self.n;
        let nb = self.nb;
        let pr = self.grid.pr;
        let pc = self.grid.pc;
        let p_size = self.grid.world.size();
        let my_rank = self.grid.world.rank();
        let is_root = my_rank == 0;
        let ways = pool.map_or(1, |p| p.current_num_threads());

        // Zero all owned lower-triangle tiles inside the solver pool.
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(p) => p.install(|| {
                self.tiles.par_iter_mut().for_each(|t| {
                    if let Some(buf) = t.as_mut() {
                        buf.fill(T::zero());
                    }
                });
            }),
            None => {
                for t in &mut self.tiles {
                    if let Some(buf) = t.as_mut() {
                        buf.fill(T::zero());
                    }
                }
            }
        }

        // Compute balanced 2D-wave slabs respecting both native and portable-wire sizes.
        let unit_bytes = std::mem::size_of::<T>()
            .max(T::wire_size().unwrap_or(0))
            .max(8);
        let slabs = plan_assembly_slabs(n, nb, pr, pc, unit_bytes, MAX_ASSEMBLY_SLAB_BYTES);
        let split_pool = pool.filter(|p| p.current_num_threads() > 1);

        // Precompute the last slab index each pending residue leaf intersects so
        // bounded symmetric `SYRK` products can be computed ONCE and freed
        // immediately after their final slab.
        // Track each leaf's final intersecting slab so BOTH precomputed
        // admitted `leaf.product` buffers and temporary `temp_prods` buffers
        // are released incrementally as soon as their last slab is packed.
        let mut last_slab_for_leaf: Vec<Option<usize>> = vec![None; leaves.len()];
        for (l_idx, leaf) in leaves.iter().enumerate() {
            if leaf.product.is_empty() && !residue_contribution(leaf) {
                continue;
            }
            for (s_idx, slab) in slabs.iter().enumerate() {
                let touches = slab.iter().any(|&(br, bc)| {
                    tile_coupled_range(
                        &leaf.coupled,
                        br * nb,
                        self.block_len(br),
                        bc * nb,
                        self.block_len(bc),
                    )
                    .is_some()
                });
                if touches {
                    last_slab_for_leaf[l_idx] = Some(s_idx);
                }
            }
        }
        let mut temp_prods: Vec<Vec<T>> = vec![Vec::new(); leaves.len()];
        let mut temp_bytes = 0usize;
        // Per-leaf temporary RNS residue cache for huge leaves (`tri(q) > 256 MiB`)
        // spanning multiple 2D vertical slabs: avoids re-encoding `b_mat` across
        // slabs and drops immediately once `last_slab_for_leaf[l_idx]` finishes.
        let mut leaf_b_caches: Vec<Option<crate::algebra::ResidueCache>> =
            (0..leaves.len()).map(|_| None).collect();

        // Precompute bounded pending residue `SYRK` products concurrently across
        // ALL MPI ranks BEFORE entering the collective slab loop, so ranks with
        // pending leaves on different border column-groups never serialize
        // behind each other at `alltoall_tiles` barriers.
        for (l_idx, leaf) in leaves.iter().enumerate() {
            if !leaf.product.is_empty()
                || !residue_contribution(leaf)
                || last_slab_for_leaf[l_idx].is_none()
            {
                continue;
            }
            let prod_bytes = triangular_number(leaf.coupled.len()) * std::mem::size_of::<T>();
            if prod_bytes <= MAX_SINGLE_TEMP_SYRK_BYTES
                && temp_bytes.saturating_add(prod_bytes) <= MAX_TEMP_SYRK_BYTES
            {
                temp_prods[l_idx] = contribution_product(leaf, split_pool);
                temp_bytes += prod_bytes;
            }
        }

        // Reusable slab send/recv buffers (eliminates repeated OS page faults).
        let mut send_buf: Vec<T> = Vec::new();
        let mut recv_buf: Vec<T> = Vec::new();
        let mut local_mask: Vec<u8> = Vec::new();
        let mut all_masks: Vec<u8> = Vec::new();

        for (slab_idx, slab) in slabs.iter().enumerate() {
            let n_tiles = slab.len();
            local_mask.clear();
            local_mask.resize(n_tiles, 0u8);

            // Identify exactly which tiles in this slab are non-zero on this rank
            // (either seeded from rank-0 `C` or touched by any owned leaf).
            for (t_idx, &(br, bc)) in slab.iter().enumerate() {
                let r0 = br * nb;
                let c0 = bc * nb;
                let m_i = self.block_len(br);
                let n_j = self.block_len(bc);
                let mut touched = is_root
                    && source.is_some_and(|src| {
                        for_each_c_entry_in_tile(src, r0, m_i, c0, n_j, |_, _, _| true)
                    });
                if !touched {
                    touched = leaves
                        .iter()
                        .any(|leaf| tile_coupled_range(&leaf.coupled, r0, m_i, c0, n_j).is_some());
                }
                if touched {
                    local_mask[t_idx] = 1u8;
                }
            }

            // Exchange tiny `1 byte / tile` sparsity mask across all ranks so
            // untouched all-zero tiles are never packed, sent, or added.
            all_masks.resize(p_size * n_tiles, 0u8);
            self.grid.world.allgather_bytes(&local_mask, &mut all_masks);

            // Collective fast-skip when every rank agrees this slab is empty.
            if all_masks.iter().all(|&m| m == 0) {
                continue;
            }

            // Group ONLY locally touched slab tiles by 2D owner and compute exact packed counts.
            let mut dest_tiles: Vec<Vec<(usize, usize)>> = vec![Vec::new(); p_size];
            let mut send_counts = vec![0usize; p_size];
            for (t_idx, &(br, bc)) in slab.iter().enumerate() {
                if local_mask[t_idx] != 0 {
                    let dest = self.grid.owner(br, bc);
                    dest_tiles[dest].push((br, bc));
                    send_counts[dest] += self.block_len(br) * self.block_len(bc);
                }
            }
            let total_send: usize = send_counts.iter().sum();

            // Exact receive counts from each source rank for tiles owned by `my_rank`.
            let mut recv_counts = vec![0usize; p_size];
            for src in 0..p_size {
                let row = &all_masks[src * n_tiles..(src + 1) * n_tiles];
                let mut cnt = 0usize;
                for (t_idx, &(br, bc)) in slab.iter().enumerate() {
                    if row[t_idx] != 0 && self.grid.owner(br, bc) == my_rank {
                        cnt += self.block_len(br) * self.block_len(bc);
                    }
                }
                recv_counts[src] = cnt;
            }
            let total_recv: usize = recv_counts.iter().sum();

            if send_buf.len() < total_send {
                send_buf.resize(total_send, T::zero());
            }
            if total_send > 0 {
                let sbuf = &mut send_buf[..total_send];
                match split_pool.filter(|_| total_send >= 4096) {
                    Some(p) => p.install(|| {
                        sbuf.par_chunks_mut(4096).for_each(|c| c.fill(T::zero()));
                    }),
                    None => sbuf.fill(T::zero()),
                }

                // Map locally touched tiles in ascending `(bc, br)` order into `send_buf`.
                let mut dest_base = vec![0usize; p_size];
                let mut acc_off = 0usize;
                for dest in 0..p_size {
                    dest_base[dest] = acc_off;
                    acc_off += send_counts[dest];
                }
                let mut slab_tile_info: Vec<(usize, usize, usize, usize, usize)> =
                    Vec::with_capacity(n_tiles);
                let mut dest_cursor = dest_base;
                let (mut bc_min, mut bc_max) = (usize::MAX, 0usize);
                let (mut br_min, mut br_max) = (usize::MAX, 0usize);
                for (t_idx, &(br, bc)) in slab.iter().enumerate() {
                    if local_mask[t_idx] == 0 {
                        continue;
                    }
                    let dest = self.grid.owner(br, bc);
                    let m_i = self.block_len(br);
                    let n_j = self.block_len(bc);
                    let off = dest_cursor[dest];
                    dest_cursor[dest] += m_i * n_j;
                    slab_tile_info.push((br, bc, off, m_i, n_j));
                    bc_min = bc_min.min(bc);
                    bc_max = bc_max.max(bc);
                    br_min = br_min.min(br);
                    br_max = br_max.max(br);
                }
                let col_lo = bc_min * nb;
                let col_hi = ((bc_max + 1) * nb).min(n);
                let row_lo = br_min * nb;
                let row_hi = ((br_max + 1) * nb).min(n);

                // Rank 0 seeds `C` entries for locally touched tiles in this slab.
                if is_root {
                    if let Some(src) = source {
                        for &(br, bc, off, m_i, n_j) in &slab_tile_info {
                            for_each_c_entry_in_tile(src, br * nb, m_i, bc * nb, n_j, |lr, lc, v| {
                                sbuf[off + lc * m_i + lr] = v;
                                false
                            });
                        }
                    }
                }

                // Helper: scatter a symmetric upper-triangle product `prod` of `leaf`
                // into disjoint per-destination slices of `sbuf` in parallel.
                let scatter_upper = |leaf: &Leaf<T>, prod: &[T], sbuf: &mut [T]| {
                    scatter_into_dests(sbuf, &send_counts, &dest_tiles, split_pool, |tiles, dst| {
                        let mut off = 0usize;
                        for &(br, bc) in tiles {
                            let m_i = self.block_len(br);
                            let n_j = self.block_len(bc);
                            let r0 = br * nb;
                            let c0 = bc * nb;
                            if let Some((ra0, ra1, cb0, cb1)) =
                                tile_coupled_range(&leaf.coupled, r0, m_i, c0, n_j)
                            {
                                let tile_dst = &mut dst[off..off + m_i * n_j];
                                for r in ra0..ra1 {
                                    let lc = leaf.coupled[r] - c0;
                                    let c_start = cb0.max(r);
                                    for cc in c_start..cb1 {
                                        let lr = leaf.coupled[cc] - r0;
                                        tile_dst[lc * m_i + lr] -=
                                            prod[r + triangular_number(cc)];
                                    }
                                }
                            }
                            off += m_i * n_j;
                        }
                    });
                };

                // Subtract ALL owned leaves in strict original ascending leaf order
                // `0..leaves.len()` (preserving deterministic rounding order).
                for (l_idx, leaf) in leaves.iter_mut().enumerate() {
                    let Some((ra_slab0, ra_slab1, cb_slab0, cb_slab1)) = tile_coupled_range(
                        &leaf.coupled,
                        row_lo,
                        row_hi - row_lo,
                        col_lo,
                        col_hi - col_lo,
                    ) else {
                        continue;
                    };

                    if !leaf.product.is_empty() {
                        scatter_upper(leaf, &leaf.product, sbuf);
                        if last_slab_for_leaf[l_idx] == Some(slab_idx) {
                            leaf.product = Vec::new();
                        }
                    } else if residue_contribution(leaf) {
                        let prod_bytes =
                            triangular_number(leaf.coupled.len()) * std::mem::size_of::<T>();
                        if !temp_prods[l_idx].is_empty() {
                            scatter_upper(leaf, &temp_prods[l_idx], sbuf);
                        } else if prod_bytes <= MAX_SINGLE_TEMP_SYRK_BYTES
                            && temp_bytes.saturating_add(prod_bytes) <= MAX_TEMP_SYRK_BYTES
                        {
                            // Compute symmetric `SYRK` ONCE (half flops, single RNS
                            // encode + CRT) and reuse across this leaf's remaining slabs.
                            let prod = contribution_product(leaf, split_pool);
                            scatter_upper(leaf, &prod, sbuf);
                            if last_slab_for_leaf[l_idx].is_some_and(|last| last > slab_idx) {
                                temp_prods[l_idx] = prod;
                                temp_bytes += prod_bytes;
                            }
                        } else {
                            // Huge leaf (`tri(q) > 256 MiB` or temp cache full):
                            // compute ONLY this slab's tight rectangle and scatter
                            // in parallel across `dest_slices`.
                            let q_a = ra_slab1 - ra_slab0;
                            let q_b = cb_slab1 - cb_slab0;
                            let g = leaf.ids.len();
                            let (y, dinv) = (&leaf.y[..], &leaf.factor.dinv);
                            let all_pos = T::IS_MPFR && dinv.iter().all(|d| *d >= T::zero());
                            let all_neg =
                                !all_pos && T::IS_MPFR && dinv.iter().all(|d| *d <= T::zero());
                            let homogeneous = all_pos || all_neg;
                            let scales: Vec<T> = if homogeneous {
                                if all_pos {
                                    dinv.iter().map(|d| d.sqrt()).collect()
                                } else {
                                    dinv.iter().map(|d| (-*d).sqrt()).collect()
                                }
                            } else {
                                Vec::new()
                            };
                            let diag_same =
                                homogeneous && ra_slab0 == cb_slab0 && ra_slab1 == cb_slab1;
                            let mut a_mat = alloc_zeros(g * q_b, pool);
                            let mut b_mat = if diag_same {
                                Vec::new()
                            } else {
                                alloc_zeros(g * q_a, pool)
                            };
                            if homogeneous {
                                let scale_a = |(ib, dst): (usize, &mut [T])| {
                                    let src = &y[(cb_slab0 + ib) * g..(cb_slab0 + ib + 1) * g];
                                    for ((o, &v), &s) in dst.iter_mut().zip(src).zip(&scales) {
                                        *o = v * s;
                                    }
                                };
                                let scale_b = |(ia, dst): (usize, &mut [T])| {
                                    let src = &y[(ra_slab0 + ia) * g..(ra_slab0 + ia + 1) * g];
                                    for ((o, &v), &s) in dst.iter_mut().zip(src).zip(&scales) {
                                        *o = v * s;
                                    }
                                };
                                match split_pool {
                                    Some(p) => p.install(|| {
                                        a_mat.par_chunks_exact_mut(g).enumerate().for_each(scale_a);
                                        if !diag_same {
                                            b_mat
                                                .par_chunks_exact_mut(g)
                                                .enumerate()
                                                .for_each(scale_b);
                                        }
                                    }),
                                    None => {
                                        a_mat.chunks_exact_mut(g).enumerate().for_each(scale_a);
                                        if !diag_same {
                                            b_mat
                                                .chunks_exact_mut(g)
                                                .enumerate()
                                                .for_each(scale_b);
                                        }
                                    }
                                }
                            } else {
                                // Preserve `Y_r^T · round(D^{-1} Y_c)` orientation.
                                let scale_a = |(ib, dst): (usize, &mut [T])| {
                                    let src = &y[(cb_slab0 + ib) * g..(cb_slab0 + ib + 1) * g];
                                    for ((o, &v), &d) in dst.iter_mut().zip(src).zip(dinv) {
                                        *o = v * d;
                                    }
                                };
                                match split_pool {
                                    Some(p) => p.install(|| {
                                        a_mat.par_chunks_exact_mut(g).enumerate().for_each(scale_a);
                                    }),
                                    None => {
                                        a_mat.chunks_exact_mut(g).enumerate().for_each(scale_a);
                                    }
                                }
                                b_mat.copy_from_slice(&y[ra_slab0 * g..ra_slab1 * g]);
                            }
                            let b_ref: &[T] = if diag_same { &a_mat } else { &b_mat };
                            let mut slab_prod = alloc_zeros(q_b * q_a, pool);
                            let cache_b = leaf_b_caches[l_idx]
                                .get_or_insert_with(crate::algebra::ResidueCache::default);
                            let used_rns = T::xgemm_exact(
                                b'T',
                                b'N',
                                q_b,
                                q_a,
                                g,
                                &a_mat,
                                g,
                                b_ref,
                                g,
                                &mut slab_prod,
                                split_pool,
                                Some(cache_b),
                            );
                            if !used_rns {
                                run_on_pool(split_pool, || {
                                    exact_product(
                                        (b'T', b'N'),
                                        (q_b, q_a, g),
                                        (&a_mat, g),
                                        (b_ref, g),
                                        &mut slab_prod,
                                        if split_pool.is_some() { ways } else { 1 },
                                    );
                                });
                            }
                            drop(a_mat);
                            drop(b_mat);

                            scatter_into_dests(
                                sbuf,
                                &send_counts,
                                &dest_tiles,
                                split_pool,
                                |tiles, dst| {
                                    let mut off = 0usize;
                                    for &(br, bc) in tiles {
                                        let m_i = self.block_len(br);
                                        let n_j = self.block_len(bc);
                                        let r0 = br * nb;
                                        let c0 = bc * nb;
                                        if let Some((ra0, ra1, cb0, cb1)) =
                                            tile_coupled_range(&leaf.coupled, r0, m_i, c0, n_j)
                                        {
                                            let tile_dst = &mut dst[off..off + m_i * n_j];
                                            for r in ra0..ra1 {
                                                let lc = leaf.coupled[r] - c0;
                                                let col = &slab_prod[(r - ra_slab0) * q_b
                                                    ..(r - ra_slab0 + 1) * q_b];
                                                let c_start = cb0.max(r);
                                                for cc in c_start..cb1 {
                                                    let lr = leaf.coupled[cc] - r0;
                                                    let v = col[cc - cb_slab0];
                                                    if all_neg {
                                                        tile_dst[lc * m_i + lr] += v;
                                                    } else {
                                                        tile_dst[lc * m_i + lr] -= v;
                                                    }
                                                }
                                            }
                                        }
                                        off += m_i * n_j;
                                    }
                                },
                            );
                            drop(slab_prod);
                        }
                        if last_slab_for_leaf[l_idx] == Some(slab_idx) {
                            if !temp_prods[l_idx].is_empty() {
                                temp_prods[l_idx] = Vec::new();
                                temp_bytes = temp_bytes.saturating_sub(prod_bytes);
                            }
                            leaf_b_caches[l_idx] = None;
                        }
                    } else {
                        // Non-residue small leaf: preserve exact `Y_r^T · round(D^{-1} Y_{cc})`
                        // rounding orientation (matching `leaf.rs:999-1016` bitwise).
                        let g = leaf.ids.len();
                        let (y, dinv) = (&leaf.y, &leaf.factor.dinv);
                        scatter_into_dests(
                            sbuf,
                            &send_counts,
                            &dest_tiles,
                            split_pool,
                            |tiles, dst| {
                                let mut off = 0usize;
                                crate::algebra::scratch::with_scratch(|z: &mut Vec<T>| {
                                    for &(br, bc) in tiles {
                                        let m_i = self.block_len(br);
                                        let n_j = self.block_len(bc);
                                        let r0 = br * nb;
                                        let c0 = bc * nb;
                                        if let Some((ra0, ra1, cb0, cb1)) =
                                            tile_coupled_range(&leaf.coupled, r0, m_i, c0, n_j)
                                        {
                                            let tile_dst = &mut dst[off..off + m_i * n_j];
                                            for cc in cb0..cb1 {
                                                let b = leaf.coupled[cc];
                                                let lr = b - r0;
                                                let r_end = ra1.min(cc + 1);
                                                if ra0 >= r_end {
                                                    continue;
                                                }
                                                z.clear();
                                                z.extend(
                                                    y[cc * g..(cc + 1) * g]
                                                        .iter()
                                                        .zip(dinv)
                                                        .map(|(&yk, &dk)| yk * dk),
                                                );
                                                for r in ra0..r_end {
                                                    let lc = leaf.coupled[r] - c0;
                                                    tile_dst[lc * m_i + lr] -=
                                                        T::dot_slices(&y[r * g..(r + 1) * g], z);
                                                }
                                            }
                                        }
                                        off += m_i * n_j;
                                    }
                                });
                            },
                        );
                    }
                }
            }

            // 1-stage MPI_Alltoallv exchanging ONLY non-zero tiles directly to
            // each tile's unique 2D owner.
            if recv_buf.len() < total_recv {
                recv_buf.resize(total_recv, T::zero());
            }
            self.grid.world.alltoall_tiles(
                &send_buf[..total_send],
                &send_counts,
                &recv_counts,
                &mut recv_buf[..total_recv],
            );

            // Deterministic rank-order sum `0..P` directly into owned `self.tiles`.
            if total_recv > 0 {
                let mut src_cursor = vec![0usize; p_size];
                let mut acc = 0usize;
                for src in 0..p_size {
                    src_cursor[src] = acc;
                    acc += recv_counts[src];
                }
                let rbuf = &recv_buf[..total_recv];
                let mut in_offs: Vec<usize> = Vec::with_capacity(p_size);
                for (t_idx, &(br, bc)) in slab.iter().enumerate() {
                    if self.grid.owner(br, bc) != my_rank {
                        continue;
                    }
                    let len = self.block_len(br) * self.block_len(bc);
                    in_offs.clear();
                    for src in 0..p_size {
                        if all_masks[src * n_tiles + t_idx] != 0 {
                            in_offs.push(src_cursor[src]);
                            src_cursor[src] += len;
                        }
                    }
                    if in_offs.is_empty() {
                        continue;
                    }
                    let dst = self.tile_mut(br, bc);
                    debug_assert_eq!(dst.len(), len);
                    let offs = &in_offs[..];
                    let sum_elem = |(i, out): (usize, &mut T)| {
                        let mut acc_v = rbuf[offs[0] + i];
                        for &o in &offs[1..] {
                            acc_v += rbuf[o + i];
                        }
                        *out = acc_v;
                    };
                    match split_pool.filter(|_| len >= 2048) {
                        Some(p) => p.install(|| dst.par_iter_mut().enumerate().for_each(sum_elem)),
                        None => dst.iter_mut().enumerate().for_each(sum_elem),
                    }
                }
            }
        }
        drop(temp_prods);
        drop(send_buf);
        drop(recv_buf);

        // Release any precomputed admitted leaf products now that assembly is complete.
        for leaf in leaves.iter_mut() {
            leaf.product = Vec::new();
        }
        crate::receipt::finish("arrow.border_sum", timer);
    }

    /// Right-looking 2D block-cyclic blocked LDLᵀ factorization.
    /// Returns `true` iff all diagonal blocks factored cleanly across all ranks
    /// (collectively agreed via `world.bcast_bool`).
    /// Note: `*regularize_count` accumulates this rank's owned diagonal blocks
    /// (matching leaf-phase rank-local diagnostic semantics).
    pub(super) fn factor(
        &mut self,
        signs: &[i8],
        reg: Option<(T, T)>,
        regularize_count: &mut usize,
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        let timer = crate::receipt::start();
        let nb = self.nb;
        let nt = self.nt;
        let pr = self.grid.pr;
        let pc = self.grid.pc;
        let my_r = self.grid.my_r;
        let my_c = self.grid.my_c;
        let ways = pool.map_or(1, |p| p.current_num_threads());
        let split = ways > 1;

        for k in 0..nt {
            let kb = self.block_len(k);
            let diag_r = self.grid.row_owner(k);
            let diag_c = self.grid.col_owner(k);
            let diag_owner = self.grid.owner(k, k);

            // 1. Diagonal block `A_{k,k}` factorization on its unique owner.
            let mut l_kk = vec![T::zero(); kb * kb];
            let mut d_k = vec![T::zero(); kb];
            let mut local_ok = true;
            if my_r == diag_r && my_c == diag_c {
                let tile_kk = self.tile_mut(k, k);
                let first: Vec<usize> = (0..kb)
                    .map(|i| (0..i).find(|&c| !tile_kk[i + c * kb].is_zero()).unwrap_or(i))
                    .collect();
                let sign_fn = |i: usize| {
                    let g = k * nb + i;
                    T::from_i8(signs[if signs.len() == 1 { 0 } else { g }]).unwrap()
                };
                let mut local_reg = 0usize;
                let res = match pool.filter(|_| split) {
                    Some(p) => p.install(|| {
                        ldl_dots(
                            tile_kk,
                            kb,
                            kb,
                            &first,
                            &sign_fn,
                            reg,
                            &mut local_reg,
                            true,
                            &mut d_k,
                        )
                    }),
                    None => ldl_dots(
                        tile_kk,
                        kb,
                        kb,
                        &first,
                        &sign_fn,
                        reg,
                        &mut local_reg,
                        false,
                        &mut d_k,
                    ),
                };
                *regularize_count += local_reg;
                local_ok = res.is_ok() && block_pivots_match_signs(&d_k, &sign_fn);
                if local_ok {
                    l_kk.copy_from_slice(tile_kk);
                }
            }
            if !self.grid.world.bcast_bool(diag_owner, local_ok) {
                crate::receipt::finish("arrow.border_factor", timer);
                return false;
            }
            self.grid.world.broadcast(diag_owner, &mut d_k);
            self.dinv[k * nb..k * nb + kb].copy_from_slice(&d_k);

            if k + 1 == nt {
                break;
            }

            // Broadcast `L_{k,k}` down column `diag_c` so all ranks in that column
            // can TRSM their owned panel tiles `A_{I,k}`.
            if my_c == diag_c && pr > 1 {
                self.grid.col_comm.broadcast(diag_r, &mut l_kk);
            }

            // Determine homogeneous pivot sign (identical on all ranks from `d_k`).
            let all_pos = d_k.iter().all(|d| *d > T::zero());
            let all_neg = !all_pos && d_k.iter().all(|d| *d < T::zero());
            let homogenous = all_pos || all_neg;
            let add_sign = homogenous && all_neg;

            // 2. Panel TRSM (`W_{I,k} = A_{I,k} L_{k,k}^{-T}`, `L_{I,k} = W_{I,k} D_k^{-1}`)
            //    on ranks in column `diag_c`.
            let row_blocks: Vec<usize> = self
                .local_rows
                .iter()
                .copied()
                .filter(|&br| br > k)
                .collect();
            let mut row_offs = Vec::with_capacity(row_blocks.len() + 1);
            row_offs.push(0usize);
            for &br in &row_blocks {
                row_offs.push(row_offs.last().unwrap() + self.block_len(br));
            }
            let m_p = *row_offs.last().unwrap();

            // `row_panel`:
            // - if homogenous: `U_{I,k} = W_{I,k} sqrt(|D_k^{-1}|)` (`m_p x kb` column-major)
            // - if mixed-sign: `[L_{I,k} (m_p x kb), W_{I,k} (m_p x kb)]`
            let mut row_panel = alloc_zeros(if homogenous { m_p * kb } else { 2 * m_p * kb }, pool);
            if my_c == diag_c && m_p > 0 {
                let mut w_panel = alloc_zeros(m_p * kb, pool);
                for (bi, &br) in row_blocks.iter().enumerate() {
                    let m_i = self.block_len(br);
                    let r0 = row_offs[bi];
                    let src = self.tile(br, k);
                    for c in 0..kb {
                        w_panel[c * m_p + r0..c * m_p + r0 + m_i]
                            .copy_from_slice(&src[c * m_i..(c + 1) * m_i]);
                    }
                }
                let low = vec![0usize; m_p];
                match pool.filter(|_| split) {
                    Some(p) => p.install(|| {
                        solve_unit_lower_t(m_p, kb, &l_kk, kb, &mut w_panel, m_p, &low, ways);
                    }),
                    None => {
                        solve_unit_lower_t(m_p, kb, &l_kk, kb, &mut w_panel, m_p, &low, 1);
                    }
                }
                // Write `L_{I,k} = W_{I,k} D_k^{-1}` back into owned tiles `(I, k)`.
                for (bi, &br) in row_blocks.iter().enumerate() {
                    let m_i = self.block_len(br);
                    let r0 = row_offs[bi];
                    let dst = self.tile_mut(br, k);
                    for c in 0..kb {
                        let dc = d_k[c];
                        let src_col = &w_panel[c * m_p + r0..c * m_p + r0 + m_i];
                        let dst_col = &mut dst[c * m_i..(c + 1) * m_i];
                        for (d, &w) in dst_col.iter_mut().zip(src_col) {
                            *d = w * dc;
                        }
                    }
                }
                if homogenous {
                    let scales: Vec<T> = d_k.iter().map(|d| d.abs().sqrt()).collect();
                    let scale_col = |(c, col): (usize, &mut [T])| {
                        let sc = scales[c];
                        for v in col.iter_mut() {
                            *v *= sc;
                        }
                    };
                    match pool.filter(|_| split && m_p >= 64) {
                        Some(p) => p.install(|| {
                            w_panel
                                .par_chunks_exact_mut(m_p)
                                .enumerate()
                                .for_each(scale_col);
                        }),
                        None => w_panel
                            .chunks_exact_mut(m_p)
                            .enumerate()
                            .for_each(scale_col),
                    }
                    row_panel = w_panel;
                } else {
                    let (l_half, w_half) = row_panel.split_at_mut(m_p * kb);
                    for c in 0..kb {
                        let dc = d_k[c];
                        let src_col = &w_panel[c * m_p..(c + 1) * m_p];
                        let l_col = &mut l_half[c * m_p..(c + 1) * m_p];
                        for (d, &w) in l_col.iter_mut().zip(src_col) {
                            *d = w * dc;
                        }
                    }
                    w_half.copy_from_slice(&w_panel);
                }
            }

            // 3a. Broadcast `row_panel` across `row_comm` (`O(t * nb / pr)`).
            //     All ranks in `row_comm` share `my_r`, hence identical `m_p`.
            if m_p > 0 && pc > 1 {
                self.grid.row_comm.broadcast(diag_c, &mut row_panel);
            }

            // 3b. Gather column-panel `W_{J,k}` (or `U_{J,k}`) for owned `J > k`
            //     along `col_comm` (`O(t * nb / pc)`).
            //     All ranks in `col_comm` share `my_c`, hence identical `n_p`.
            //     IMPORTANT: Ranks with `m_p == 0` MUST still participate in
            //     `col_comm.gather_slice` (sending an empty slice) when `n_p > 0`!
            let col_blocks: Vec<usize> = self
                .local_cols
                .iter()
                .copied()
                .filter(|&bc| bc > k)
                .collect();
            let mut col_offs = Vec::with_capacity(col_blocks.len() + 1);
            col_offs.push(0usize);
            for &bc in &col_blocks {
                col_offs.push(col_offs.last().unwrap() + self.block_len(bc));
            }
            let n_p = *col_offs.last().unwrap();
            if n_p == 0 {
                continue;
            }

            // Source slice in `row_panel` for `W` (or `U` if homogeneous).
            let row_w_slice: &[T] = if homogenous {
                &row_panel
            } else {
                &row_panel[m_p * kb..]
            };
            let row_l_slice: &[T] = &row_panel[..m_p * kb];

            // Build per-`r` list of blocks `J in col_blocks` with `J % pr == r`.
            let mut col_by_r: Vec<Vec<(usize, usize)>> = vec![Vec::new(); pr];
            let mut gather_ranges = Vec::with_capacity(pr);
            let mut goff = 0usize;
            for r in 0..pr {
                let mut rlen = 0usize;
                for (ci, &bc) in col_blocks.iter().enumerate() {
                    if bc % pr == r {
                        let len_j = self.block_len(bc);
                        col_by_r[r].push((ci, bc));
                        rlen += len_j * kb;
                    }
                }
                gather_ranges.push((goff, rlen));
                goff += rlen;
            }
            let mut my_col_send = Vec::with_capacity(gather_ranges[my_r].1);
            for &(_ci, bc) in &col_by_r[my_r] {
                let bi = row_blocks
                    .binary_search(&bc)
                    .expect("block with bc % pr == my_r must exist in row_blocks");
                let r0 = row_offs[bi];
                let len_j = self.block_len(bc);
                for c in 0..kb {
                    my_col_send.extend_from_slice(&row_w_slice[c * m_p + r0..c * m_p + r0 + len_j]);
                }
            }
            let mut gathered_cols = alloc_zeros(goff, pool);
            if pr > 1 {
                self.grid
                    .col_comm
                    .gather_slice(&my_col_send, &gather_ranges, &mut gathered_cols);
            } else {
                gathered_cols.copy_from_slice(&my_col_send);
            }
            drop(my_col_send);

            // Safe to skip local trailing update now that `col_comm` gather finished.
            if m_p == 0 {
                continue;
            }

            // Unpack `gathered_cols` into contiguous column-major `col_panel` (`n_p x kb`).
            let mut col_panel = alloc_zeros(n_p * kb, pool);
            for r in 0..pr {
                let mut pos = gather_ranges[r].0;
                for &(ci, bc) in &col_by_r[r] {
                    let c0 = col_offs[ci];
                    let len_j = self.block_len(bc);
                    for c in 0..kb {
                        col_panel[c * n_p + c0..c * n_p + c0 + len_j]
                            .copy_from_slice(&gathered_cols[pos..pos + len_j]);
                        pos += len_j;
                    }
                }
            }
            drop(gathered_cols);

            // 4. Local trailing update: `A_{I,J} -= (±) row_l · col_panel^T` for
            //    all owned `(I, J)` with `I >= J > k`. Process `col_blocks` in
            //    strips of up to 4 tile-columns to halve `a_sub` RNS encodings
            //    while skipping strict-upper rows `I < J_min`.
            const COL_STRIP: usize = 4;
            let mut jb_lo = 0usize;
            while jb_lo < col_blocks.len() {
                let jb_hi = (jb_lo + COL_STRIP).min(col_blocks.len());
                let j_min = col_blocks[jb_lo];
                let ib_lo = row_blocks.partition_point(|&br| br < j_min);
                if ib_lo < row_blocks.len() {
                    let r_start = row_offs[ib_lo];
                    let m_s = m_p - r_start;
                    let c_start = col_offs[jb_lo];
                    let n_s = col_offs[jb_hi] - c_start;

                    let mut a_sub = alloc_zeros(m_s * kb, pool);
                    let mut b_sub = alloc_zeros(n_s * kb, pool);
                    for c in 0..kb {
                        a_sub[c * m_s..(c + 1) * m_s]
                            .copy_from_slice(&row_l_slice[c * m_p + r_start..c * m_p + m_p]);
                        b_sub[c * n_s..(c + 1) * n_s]
                            .copy_from_slice(&col_panel[c * n_p + c_start..c * n_p + c_start + n_s]);
                    }
                    let mut prod = alloc_zeros(m_s * n_s, pool);
                    match pool.filter(|_| split) {
                        Some(p) => p.install(|| {
                            exact_product(
                                (b'N', b'T'),
                                (m_s, n_s, kb),
                                (&a_sub, m_s),
                                (&b_sub, n_s),
                                &mut prod,
                                ways,
                            );
                        }),
                        None => {
                            exact_product(
                                (b'N', b'T'),
                                (m_s, n_s, kb),
                                (&a_sub, m_s),
                                (&b_sub, n_s),
                                &mut prod,
                                1,
                            );
                        }
                    }
                    drop(a_sub);
                    drop(b_sub);

                    // Parallel scatter-update of owned lower-triangle tiles `(I, J)` from `prod`.
                    let nlc = self.local_cols.len();
                    let local_rows = &self.local_rows;
                    let local_cols = &self.local_cols;
                    let nb_v = self.nb;
                    let n_v = self.n;
                    let blen = |b: usize| nb_v.min(n_v - b * nb_v);
                    let update_tile = |(slot, opt_tile): (usize, &mut Option<Vec<T>>)| {
                        let Some(dst) = opt_tile.as_mut() else {
                            return;
                        };
                        let li = slot / nlc;
                        let lj = slot % nlc;
                        let br = local_rows[li];
                        let bc = local_cols[lj];
                        if br < bc || bc < j_min || bc > col_blocks[jb_hi - 1] {
                            return;
                        }
                        let Ok(jb) = col_blocks[jb_lo..jb_hi].binary_search(&bc) else {
                            return;
                        };
                        let Ok(ib) = row_blocks[ib_lo..].binary_search(&br) else {
                            return;
                        };
                        let m_i = blen(br);
                        let n_j = blen(bc);
                        let p_c0 = col_offs[jb_lo + jb] - c_start;
                        let p_r0 = row_offs[ib_lo + ib] - r_start;
                        if add_sign {
                            for lc in 0..n_j {
                                let r_from = if br == bc { lc } else { 0 };
                                let src_col = &prod[(p_c0 + lc) * m_s + p_r0 + r_from
                                    ..(p_c0 + lc) * m_s + p_r0 + m_i];
                                let dst_col = &mut dst[lc * m_i + r_from..(lc + 1) * m_i];
                                for (d, &v) in dst_col.iter_mut().zip(src_col) {
                                    *d += v;
                                }
                            }
                        } else {
                            for lc in 0..n_j {
                                let r_from = if br == bc { lc } else { 0 };
                                let src_col = &prod[(p_c0 + lc) * m_s + p_r0 + r_from
                                    ..(p_c0 + lc) * m_s + p_r0 + m_i];
                                let dst_col = &mut dst[lc * m_i + r_from..(lc + 1) * m_i];
                                for (d, &v) in dst_col.iter_mut().zip(src_col) {
                                    *d -= v;
                                }
                            }
                        }
                    };
                    match pool.filter(|_| split) {
                        Some(p) => p.install(|| {
                            self.tiles.par_iter_mut().enumerate().for_each(update_tile);
                        }),
                        None => self.tiles.iter_mut().enumerate().for_each(update_tile),
                    }
                }
                jb_lo = jb_hi;
            }
        }
        crate::receipt::finish("arrow.border_factor", timer);
        true
    }

    /// Distributed 2D forward (`L y = b`), diagonal (`y = D^{-1} y`), and
    /// backward (`L^T x = y`) solve for `cols >= 1` right-hand sides stored
    /// row-major in `tx[i * cols + c]`.
    pub(super) fn solve_many(
        &self,
        tx: &mut [T],
        cols: usize,
        pool: Option<&rayon::ThreadPool>,
    ) {
        if self.n == 0 || cols == 0 {
            return;
        }
        let nb = self.nb;
        let nt = self.nt;
        let pr = self.grid.pr;
        let pc = self.grid.pc;
        let my_r = self.grid.my_r;
        let my_c = self.grid.my_c;
        let nlr = self.local_rows.len();
        let split = pool.is_some_and(|p| p.current_num_threads() > 1);

        // 1. Forward solve: L y = b
        //    Column 0 initializes `rhs_acc[li]` from `tx`; other columns start at 0.
        let mut rhs_acc: Vec<Vec<T>> = self
            .local_rows
            .iter()
            .map(|&br| {
                let m_i = self.block_len(br);
                let mut v = vec![T::zero(); m_i * cols];
                if my_c == 0 {
                    let row_base = br * nb;
                    v.copy_from_slice(&tx[row_base * cols..(row_base + m_i) * cols]);
                }
                v
            })
            .collect();
        let mut y_diag: Vec<Option<Vec<T>>> = vec![None; nt];

        for k in 0..nt {
            let kb = self.block_len(k);
            let diag_r = self.grid.row_owner(k);
            let diag_c = self.grid.col_owner(k);
            let mut y_k = vec![T::zero(); kb * cols];

            if my_r == diag_r {
                let li = k / pr;
                if pc > 1 {
                    self.grid
                        .row_comm
                        .allreduce_sum_ordered(&rhs_acc[li], &mut y_k, None);
                } else {
                    y_k.copy_from_slice(&rhs_acc[li]);
                }
                if my_c == diag_c {
                    // Solve unit lower `L_{k,k} y_k = y_k` in place (exact dot per entry).
                    let l_kk = self.tile(k, k);
                    for i in 1..kb {
                        for c in 0..cols {
                            let dot = T::dot_fma(
                                (0..i).map(|j| (&l_kk[i + j * kb], &y_k[j * cols + c])),
                            );
                            y_k[i * cols + c] -= dot;
                        }
                    }
                    // Save scaled `D_k^{-1} y_k` for backward solve.
                    let mut yd = vec![T::zero(); kb * cols];
                    for i in 0..kb {
                        let di = self.dinv[k * nb + i];
                        for c in 0..cols {
                            yd[i * cols + c] = y_k[i * cols + c] * di;
                        }
                    }
                    y_diag[k] = Some(yd);
                }
            }

            if my_c == diag_c {
                if pr > 1 {
                    self.grid.col_comm.broadcast(diag_r, &mut y_k);
                }
                // Update `rhs_acc[li] -= L_{I,k} y_k` for owned `I > k`.
                // Transpose each tile row-major (or pack contiguous row slices)
                // so `dot_slices` / `dot_fma_pair` avoid 18 KB strided loads.
                let first_li = self.local_rows.partition_point(|&br| br <= k);
                if first_li < nlr {
                    let y_ref = &y_k;
                    let update_tile = |l_ik: &[T], m_i: usize, acc: &mut [T]| {
                        let mut row_buf = vec![T::zero(); kb];
                        for (i, row_out) in acc.chunks_exact_mut(cols).enumerate() {
                            for j in 0..kb {
                                row_buf[j] = l_ik[i + j * m_i];
                            }
                            if cols == 1 {
                                row_out[0] -= T::dot_slices(&row_buf, y_ref);
                            } else if cols == 2 {
                                let (d0, d1) = T::dot_fma_pair(
                                    row_buf.iter().zip(y_ref.chunks_exact(2)).map(|(lv, yv)| {
                                        (lv, &yv[0], &yv[1])
                                    }),
                                );
                                row_out[0] -= d0;
                                row_out[1] -= d1;
                            } else {
                                for c in 0..cols {
                                    let dot = T::dot_fma(
                                        row_buf
                                            .iter()
                                            .enumerate()
                                            .map(|(j, lv)| (lv, &y_ref[j * cols + c])),
                                    );
                                    row_out[c] -= dot;
                                }
                            }
                        }
                    };
                    match pool.filter(|_| split) {
                        Some(p) => p.install(|| {
                            rhs_acc[first_li..]
                                .par_iter_mut()
                                .enumerate()
                                .for_each(|(offset_li, acc)| {
                                    let li = first_li + offset_li;
                                    let br = self.local_rows[li];
                                    let m_i = self.block_len(br);
                                    let l_ik = self.tile(br, k);
                                    let mut y_col = Vec::new();
                                    if cols == 1 {
                                        acc.par_chunks_exact_mut(1)
                                            .enumerate()
                                            .for_each_init(
                                                || vec![T::zero(); kb],
                                                |row_buf, (i, row_out)| {
                                                    for j in 0..kb {
                                                        row_buf[j] = l_ik[i + j * m_i];
                                                    }
                                                    row_out[0] -= T::dot_slices(row_buf, y_ref);
                                                },
                                            );
                                    } else if cols == 2 {
                                        acc.par_chunks_exact_mut(2)
                                            .enumerate()
                                            .for_each_init(
                                                || vec![T::zero(); kb],
                                                |row_buf, (i, row_out)| {
                                                    for j in 0..kb {
                                                        row_buf[j] = l_ik[i + j * m_i];
                                                    }
                                                    let (d0, d1) = T::dot_fma_pair(
                                                        row_buf
                                                            .iter()
                                                            .zip(y_ref.chunks_exact(2))
                                                            .map(|(lv, yv)| (lv, &yv[0], &yv[1])),
                                                    );
                                                    row_out[0] -= d0;
                                                    row_out[1] -= d1;
                                                },
                                            );
                                    } else {
                                        y_col.resize(kb * cols, T::zero());
                                        for j in 0..kb {
                                            for c in 0..cols {
                                                y_col[c * kb + j] = y_ref[j * cols + c];
                                            }
                                        }
                                        let y_col_ref = &y_col;
                                        acc.par_chunks_exact_mut(cols)
                                            .enumerate()
                                            .for_each_init(
                                                || vec![T::zero(); kb],
                                                |row_buf, (i, row_out)| {
                                                    for j in 0..kb {
                                                        row_buf[j] = l_ik[i + j * m_i];
                                                    }
                                                    for c in 0..cols {
                                                        row_out[c] -= T::dot_slices(
                                                            row_buf,
                                                            &y_col_ref[c * kb..(c + 1) * kb],
                                                        );
                                                    }
                                                },
                                            );
                                    }
                                });
                        }),
                        None => {
                            for (offset_li, acc) in rhs_acc[first_li..].iter_mut().enumerate() {
                                let li = first_li + offset_li;
                                let br = self.local_rows[li];
                                let m_i = self.block_len(br);
                                let l_ik = self.tile(br, k);
                                update_tile(l_ik, m_i, acc);
                            }
                        }
                    }
                }
            }
        }
        drop(rhs_acc);

        // 2. Backward solve: L^T x = D^{-1} y
        let mut back_acc: Vec<Vec<T>> = self
            .local_cols
            .iter()
            .map(|&bc| vec![T::zero(); self.block_len(bc) * cols])
            .collect();
        let mut x_diag: Vec<Option<Vec<T>>> = vec![None; nt];

        for k in (0..nt).rev() {
            let kb = self.block_len(k);
            let diag_r = self.grid.row_owner(k);
            let diag_c = self.grid.col_owner(k);
            let mut x_k = vec![T::zero(); kb * cols];

            if my_c == diag_c {
                let lj = k / pc;
                let mut sum_k = vec![T::zero(); kb * cols];
                if pr > 1 {
                    self.grid
                        .col_comm
                        .allreduce_sum_ordered(&back_acc[lj], &mut sum_k, None);
                } else {
                    sum_k.copy_from_slice(&back_acc[lj]);
                }
                if my_r == diag_r {
                    let yd = y_diag[k]
                        .as_deref()
                        .expect("diagonal owner must hold y_diag[k]");
                    for idx in 0..kb * cols {
                        x_k[idx] = yd[idx] - sum_k[idx];
                    }
                    // Solve unit upper `L_{k,k}^T x_k = x_k` in place.
                    let l_kk = self.tile(k, k);
                    for j in (0..kb).rev() {
                        for c in 0..cols {
                            let dot = T::dot_fma(
                                (j + 1..kb).map(|i| (&l_kk[i + j * kb], &x_k[i * cols + c])),
                            );
                            x_k[j * cols + c] -= dot;
                        }
                    }
                    x_diag[k] = Some(x_k.clone());
                }
            }

            if my_r == diag_r {
                if pc > 1 {
                    self.grid.row_comm.broadcast(diag_c, &mut x_k);
                }
                // Update `back_acc[lj] += L_{k,J}^T x_k` for owned `J < k`.
                let end_lj = self.local_cols.partition_point(|&bc| bc < k);
                if end_lj > 0 {
                    let x_ref = &x_k;
                    match pool.filter(|_| split) {
                        Some(p) => p.install(|| {
                            back_acc[..end_lj]
                                .par_iter_mut()
                                .enumerate()
                                .for_each(|(lj, acc)| {
                                    let bc = self.local_cols[lj];
                                    let l_kj = self.tile(k, bc);
                                    acc.par_chunks_exact_mut(cols)
                                        .enumerate()
                                        .for_each(|(j, col_out)| {
                                            let lcol = &l_kj[j * kb..(j + 1) * kb];
                                            if cols == 1 {
                                                col_out[0] += T::dot_slices(lcol, x_ref);
                                            } else if cols == 2 {
                                                let (d0, d1) = T::dot_fma_pair(
                                                    lcol.iter()
                                                        .zip(x_ref.chunks_exact(2))
                                                        .map(|(lv, xv)| (lv, &xv[0], &xv[1])),
                                                );
                                                col_out[0] += d0;
                                                col_out[1] += d1;
                                            } else {
                                                for c in 0..cols {
                                                    let dot = T::dot_fma((0..kb).map(|i| {
                                                        (&lcol[i], &x_ref[i * cols + c])
                                                    }));
                                                    col_out[c] += dot;
                                                }
                                            }
                                        });
                                });
                        }),
                        None => {
                            for (lj, acc) in back_acc[..end_lj].iter_mut().enumerate() {
                                let bc = self.local_cols[lj];
                                let l_kj = self.tile(k, bc);
                                for (j, col_out) in acc.chunks_exact_mut(cols).enumerate() {
                                    let lcol = &l_kj[j * kb..(j + 1) * kb];
                                    if cols == 1 {
                                        col_out[0] += T::dot_slices(lcol, x_ref);
                                    } else if cols == 2 {
                                        let (d0, d1) = T::dot_fma_pair(
                                            lcol.iter()
                                                .zip(x_ref.chunks_exact(2))
                                                .map(|(lv, xv)| (lv, &xv[0], &xv[1])),
                                        );
                                        col_out[0] += d0;
                                        col_out[1] += d1;
                                    } else {
                                        for c in 0..cols {
                                            let dot = T::dot_fma((0..kb).map(|i| {
                                                (&lcol[i], &x_ref[i * cols + c])
                                            }));
                                            col_out[c] += dot;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        drop(back_acc);

        // 3. Gather diagonal owners' `x_k` blocks across `world` into `tx`.
        let p_size = self.grid.world.size();
        let my_rank = self.grid.world.rank();
        let mut by_owner: Vec<Vec<usize>> = vec![Vec::new(); p_size];
        let mut gather_ranges = Vec::with_capacity(p_size);
        let mut off = 0usize;
        for k in 0..nt {
            by_owner[self.grid.owner(k, k)].push(k);
        }
        for r in 0..p_size {
            let rlen: usize = by_owner[r].iter().map(|&k| self.block_len(k) * cols).sum();
            gather_ranges.push((off, rlen));
            off += rlen;
        }
        let mut my_send = Vec::with_capacity(gather_ranges[my_rank].1);
        for &k in &by_owner[my_rank] {
            my_send.extend_from_slice(
                x_diag[k]
                    .as_deref()
                    .expect("diagonal owner must hold x_diag[k]"),
            );
        }
        let mut all_x = vec![T::zero(); off];
        self.grid
            .world
            .gather_slice(&my_send, &gather_ranges, &mut all_x);
        for r in 0..p_size {
            let mut pos = gather_ranges[r].0;
            for &k in &by_owner[r] {
                let len = self.block_len(k) * cols;
                let dst_off = k * nb * cols;
                tx[dst_off..dst_off + len].copy_from_slice(&all_x[pos..pos + len]);
                pos += len;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::{FromPrimitive, ToPrimitive, Zero};
    use sdpx_arithmetic::Scalar;

    #[test]
    fn plan_assembly_slabs_covers_lower_triangle_and_bounds_send_recv() {
        // Extreme rank count where even a 1x1 tile exceeds the 192 MiB recv cap:
        // `choose_block_size` must return `None` cleanly (falling back to DenseLeaf).
        assert_eq!(
            choose_block_size(1024, 2_000_000, 140, MAX_ASSEMBLY_SLAB_BYTES),
            None
        );

        for &(n, p, unit_bytes, budget) in &[
            (1024usize, 2usize, 72usize, MAX_ASSEMBLY_SLAB_BYTES),
            (1755, 8, 72, MAX_ASSEMBLY_SLAB_BYTES),
            (3072, 2, 76, MAX_ASSEMBLY_SLAB_BYTES),
            (8192, 8, 72, MAX_ASSEMBLY_SLAB_BYTES),
            (8192, 16, 144, MAX_ASSEMBLY_SLAB_BYTES),
            (8192, 17, 72, MAX_ASSEMBLY_SLAB_BYTES),
            (13156, 64, 144, MAX_ASSEMBLY_SLAB_BYTES),
            // Large rank counts testing both recv cap and gathered mask cap (`n_tiles * P <= budget`):
            (1024, 8192, 140, MAX_ASSEMBLY_SLAB_BYTES),
            (1024, 65536, 140, MAX_ASSEMBLY_SLAB_BYTES),
            // Small budget forcing whole-column flush AND dedicated oversized-column split.
            (3072, 2, 76, 16 * 1024 * 1024),
            (3072, 2, 76, 120 * 1024 * 1024),
        ] {
            let (pr, pc) = Grid2D::dims(p);
            let nb = choose_block_size(n, p, unit_bytes, budget)
                .expect("test configuration must admit a valid block size");
            let nt = n.div_ceil(nb);
            let blen = |b: usize| nb.min(n - b * nb);
            let slabs = plan_assembly_slabs(n, nb, pr, pc, unit_bytes, budget);
            let mut seen = std::collections::HashSet::new();
            for slab in &slabs {
                assert!(!slab.is_empty());
                let mut send_elems = 0usize;
                let mut dest_elems = vec![0usize; p];
                for &(br, bc) in slab {
                    assert!(br >= bc && br < nt);
                    assert!(seen.insert((br, bc)), "duplicate tile ({br}, {bc})");
                    let elems = blen(br) * blen(bc);
                    send_elems += elems;
                    dest_elems[(br % pr) * pc + (bc % pc)] += elems;
                }
                let max_dest = *dest_elems.iter().max().unwrap();
                let max_recv_bytes = max_dest * p * unit_bytes;
                let send_bytes = send_elems * unit_bytes;
                assert!(
                    send_bytes <= budget,
                    "send {send_bytes} exceeded budget {budget} for n={n} p={p} nb={nb}"
                );
                assert!(
                    max_recv_bytes <= budget,
                    "recv {max_recv_bytes} exceeded budget {budget} for n={n} p={p} nb={nb}"
                );
                let mask_bytes = slab.len() * p;
                assert!(
                    mask_bytes <= budget,
                    "mask {mask_bytes} exceeded budget {budget} for n={n} p={p} nb={nb}"
                );
                assert!(mask_bytes < (i32::MAX as usize), "mask > INT_MAX");
                assert!(send_bytes < (i32::MAX as usize), "send > INT_MAX");
                assert!(max_recv_bytes < (i32::MAX as usize), "recv > INT_MAX");

                // Every slab must stay within a single contiguous `pc`-wide
                // column group so rectangular fallback bounding boxes never span
                // disconnected waves.
                let first_cg = slab[0].1 / pc;
                for &(_, bc) in slab {
                    assert_eq!(bc / pc, first_cg, "slab crossed column-group boundary");
                }

                // Every slab must be sorted in ascending `(bc, br)` order.
                for w in slab.windows(2) {
                    assert!(
                        (w[0].1, w[0].0) < (w[1].1, w[1].0),
                        "slab not sorted in ascending (bc, br) order"
                    );
                }
            }
            assert_eq!(seen.len(), nt * (nt + 1) / 2);
            // Verify balanced 2D wave slabbing eliminates `P -> pr` incast on
            // stress8192 (`8192, P=8`): `<= 25` slabs (down from 101!).
            if n == 8192 && p == 8 && unit_bytes == 72 && budget == MAX_ASSEMBLY_SLAB_BYTES {
                assert!(
                    slabs.len() <= 25,
                    "expected <= 25 balanced slabs for stress8192, got {}",
                    slabs.len()
                );
            }
        }
    }

    /// Verify Codex H5 exact-dot recovery and distributed pivot-sign guard:
    /// 1. Above `rec_factor_min::<Bits128>()` (`n = 256 >= 256`), the recursive
    ///    control path (`exact_dots_only = false`) rounds the exact `+6u^2`
    ///    pivot to `-u^2` (wrong sign!), whereas `exact_dots_only = true`
    ///    recovers the exact positive pivot `+6u^2`.
    /// 2. The distributed diagonal-block guard `block_pivots_match_signs`
    ///    rejects the wrong-sign pivot (for both `+1` and negated `-1`
    ///    inertia) so all ranks collectively fall through to exact-dot recovery.
    #[test]
    fn exact_dots_only_fallback_and_pivot_sign_guard() {
        type T = sdpx_arithmetic::Bits128;

        // Counterexample on Bits128 (`u = 2^{-66}`, `n = 256 >= rec_factor_min`):
        // A = I with symmetric off-diagonals A[255, 0] = 1 + 5u, A[255, 128] = u,
        // and A[255, 255] = 1 + 10u + 32u^2.
        // Separately rounded Schur updates give 0 after panel 0 and -u^2 after
        // panel 1, whereas exact dots give +6u^2 > 0.
        let n = 256usize;
        let one = T::from_f64(1.0).unwrap();
        let u = T::from_f64(2.0_f64.powi(-66)).unwrap();
        let five_u = u * T::from_f64(5.0).unwrap();
        let ten_u = u * T::from_f64(10.0).unwrap();
        let u2 = u * u;
        let a_last_0 = one + five_u;
        let a_last_128 = u;
        let a_last_last = one + ten_u + u2 * T::from_f64(32.0).unwrap();

        let make_leaf = |negate: bool| {
            let mut leaf = super::super::DenseLeaf::<T>::new(n, 32);
            let s = if negate { -one } else { one };
            for i in 0..n {
                leaf.l[i * n + i] = s;
            }
            leaf.l[255] = s * a_last_0;
            leaf.l[255 * n] = s * a_last_0;
            leaf.l[128 * n + 255] = s * a_last_128;
            leaf.l[255 * n + 128] = s * a_last_128;
            leaf.l[255 * n + 255] = s * a_last_last;
            leaf
        };

        for &negate in &[false, true] {
            let sign_i8 = if negate { -1i8 } else { 1i8 };
            let signs = vec![sign_i8; n];
            let s = T::from_i8(sign_i8).unwrap();

            // Control: recursive path (`exact_dots_only = false`) accepts the
            // wrong-sign `-s * u^2` pivot, and `block_pivots_match_signs` MUST
            // reject it!
            let mut rec_leaf = make_leaf(negate);
            let mut reg_count = 0usize;
            rec_leaf
                .factor_loaded_mpi(None, &signs, None, &mut reg_count, false, None, None, false)
                .expect("recursive control accepts nonzero wrong-sign pivot");
            let rec_piv = one / rec_leaf.dinv[255];
            assert!(
                rec_piv * s < T::zero(),
                "expected recursive control to flip pivot sign (negate={negate})"
            );
            let sign_fn = |i: usize| T::from_i8(signs[128 + i]).unwrap();
            assert!(
                !block_pivots_match_signs(&rec_leaf.dinv[128..256], &sign_fn),
                "distributed pivot-sign guard must reject wrong-sign pivot (negate={negate})"
            );

            // Exact-dot fallback (`exact_dots_only = true`) recovers the true
            // exact pivot `s * 6u^2` with matching sign.
            let mut exact_leaf = make_leaf(negate);
            let mut reg_count = 0usize;
            exact_leaf
                .factor_loaded_mpi(None, &signs, None, &mut reg_count, false, None, None, true)
                .expect("exact-dot fallback must succeed with true pivot sign");
            assert!(
                block_pivots_match_signs(&exact_leaf.dinv[128..256], &sign_fn),
                "exact-dot pivots must satisfy expected sign (negate={negate})"
            );
            let exact_piv = one / exact_leaf.dinv[255];
            let expected = s * u2 * T::from_f64(6.0).unwrap();
            let rel_err = ((exact_piv - expected) / expected).abs().to_f64().unwrap();
            assert!(
                exact_piv * s > T::zero() && rel_err < 1e-20,
                "expected exact pivot {expected:?}, got rel_err={rel_err:e}"
            );
        }
    }

    #[test]
    fn col_comm_gather_participation_is_uniform_across_all_grids() {
        for p in 2..=16usize {
            let (pr, pc) = Grid2D::dims(p);
            for nt in 1..=20usize {
                for k in 0..nt.saturating_sub(1) {
                    for my_c in 0..pc {
                        let col_blocks: Vec<usize> =
                            (my_c..nt).step_by(pc).filter(|&bc| bc > k).collect();
                        let n_p_col = !col_blocks.is_empty();
                        // Every rank in process column `my_c` computes the same `n_p == 0`
                        // skip decision before entering `col_comm.gather_slice`.
                        let mut total_sent = 0usize;
                        for my_r in 0..pr {
                            let row_blocks: Vec<usize> =
                                (my_r..nt).step_by(pr).filter(|&br| br > k).collect();
                            let sent: usize = col_blocks
                                .iter()
                                .filter(|&&bc| bc % pr == my_r)
                                .inspect(|&&bc| {
                                    assert!(row_blocks.binary_search(&bc).is_ok());
                                })
                                .count();
                            total_sent += sent;
                        }
                        if n_p_col {
                            assert_eq!(total_sent, col_blocks.len());
                        } else {
                            assert_eq!(total_sent, 0);
                        }
                    }
                }
            }
        }
    }

    /// Reference single-process right-looking tiled LDLᵀ + triangular solve
    /// using the exact same tile-level math as `DistBorder2D` (verifies
    /// diagonal `ldl_dots`, panel `solve_unit_lower_t`, homogeneous/mixed
    /// trailing `exact_product`, and tiled forward/diagonal/backward solves
    /// across non-multiple-of-NB dimensions and both single and multi-RHS).
    #[test]
    fn tiled_2d_ldl_and_solve_match_direct_mpfr() {
        type T = sdpx_arithmetic::Bits256;

        for &(n, nb, mixed) in &[(43usize, 16usize, false), (57, 16, true), (64, 16, false)] {
            let signs: Vec<i8> = (0..n)
                .map(|i| if mixed && i % 3 == 0 { -1 } else { 1 })
                .collect();
            let mut a_full = vec![T::zero(); n * n];
            for j in 0..n {
                let sgn = T::from_i8(signs[j]).unwrap();
                a_full[j + j * n] = sgn * T::from_f64(20.0 + (j % 7) as f64).unwrap();
                for i in j + 1..n {
                    let v =
                        T::from_f64((((i * 13 + j * 7 + 3) % 19) as f64 - 9.0) * 0.05).unwrap();
                    a_full[i + j * n] = v;
                    a_full[j + i * n] = v;
                }
            }

            let nt = n.div_ceil(nb);
            let blen = |b: usize| nb.min(n - b * nb);
            let mut tiles: Vec<Vec<Option<Vec<T>>>> = vec![vec![None; nt]; nt];
            for j in 0..nt {
                let nj = blen(j);
                for i in j..nt {
                    let mi = blen(i);
                    let mut buf = vec![T::zero(); mi * nj];
                    for lc in 0..nj {
                        let r0 = if i == j { lc } else { 0 };
                        for lr in r0..mi {
                            buf[lr + lc * mi] = a_full[(i * nb + lr) + (j * nb + lc) * n];
                        }
                    }
                    tiles[i][j] = Some(buf);
                }
            }
            let mut dinv = vec![T::zero(); n];

            for k in 0..nt {
                let kb = blen(k);
                let tile_kk = tiles[k][k].as_mut().unwrap();
                let first: Vec<usize> = (0..kb)
                    .map(|i| (0..i).find(|&c| !tile_kk[i + c * kb].is_zero()).unwrap_or(i))
                    .collect();
                let sign_fn = |i: usize| T::from_i8(signs[k * nb + i]).unwrap();
                let mut reg_cnt = 0;
                let mut d_k = vec![T::zero(); kb];
                ldl_dots(
                    tile_kk,
                    kb,
                    kb,
                    &first,
                    &sign_fn,
                    None,
                    &mut reg_cnt,
                    false,
                    &mut d_k,
                )
                .expect("diagonal block factor");
                dinv[k * nb..k * nb + kb].copy_from_slice(&d_k);
                if k + 1 == nt {
                    break;
                }
                let l_kk = tile_kk.clone();
                let all_pos = d_k.iter().all(|d| *d > T::zero());
                let all_neg = !all_pos && d_k.iter().all(|d| *d < T::zero());
                let homogenous = all_pos || all_neg;
                let add_sign = homogenous && all_neg;

                let rem_rows = n - (k + 1) * nb;
                let mut w_panel = vec![T::zero(); rem_rows * kb];
                for i in k + 1..nt {
                    let mi = blen(i);
                    let r0 = (i - k - 1) * nb;
                    let src = tiles[i][k].as_ref().unwrap();
                    for c in 0..kb {
                        w_panel[c * rem_rows + r0..c * rem_rows + r0 + mi]
                            .copy_from_slice(&src[c * mi..(c + 1) * mi]);
                    }
                }
                let low = vec![0usize; rem_rows];
                solve_unit_lower_t(rem_rows, kb, &l_kk, kb, &mut w_panel, rem_rows, &low, 1);

                let mut l_panel = vec![T::zero(); rem_rows * kb];
                for i in k + 1..nt {
                    let mi = blen(i);
                    let r0 = (i - k - 1) * nb;
                    let dst = tiles[i][k].as_mut().unwrap();
                    for c in 0..kb {
                        let dc = d_k[c];
                        for lr in 0..mi {
                            let lv = w_panel[c * rem_rows + r0 + lr] * dc;
                            dst[c * mi + lr] = lv;
                            l_panel[c * rem_rows + r0 + lr] = lv;
                        }
                    }
                }
                let (a_op, b_op) = if homogenous {
                    let scales: Vec<T> = d_k.iter().map(|d| d.abs().sqrt()).collect();
                    for c in 0..kb {
                        for lr in 0..rem_rows {
                            w_panel[c * rem_rows + lr] *= scales[c];
                        }
                    }
                    (&w_panel, &w_panel)
                } else {
                    (&l_panel, &w_panel)
                };
                let mut prod = vec![T::zero(); rem_rows * rem_rows];
                exact_product(
                    (b'N', b'T'),
                    (rem_rows, rem_rows, kb),
                    (a_op, rem_rows),
                    (b_op, rem_rows),
                    &mut prod,
                    1,
                );
                for j in k + 1..nt {
                    let nj = blen(j);
                    let c0 = (j - k - 1) * nb;
                    for i in j..nt {
                        let mi = blen(i);
                        let r0 = (i - k - 1) * nb;
                        let dst = tiles[i][j].as_mut().unwrap();
                        for lc in 0..nj {
                            let r_from = if i == j { lc } else { 0 };
                            for lr in r_from..mi {
                                let v = prod[(c0 + lc) * rem_rows + r0 + lr];
                                if add_sign {
                                    dst[lc * mi + lr] += v;
                                } else {
                                    dst[lc * mi + lr] -= v;
                                }
                            }
                        }
                    }
                }
            }

            // Verify both single-RHS (`cols = 1`) and multi-RHS (`cols = 2`).
            for cols in [1usize, 2usize] {
                let mut b_rhs = vec![T::zero(); n * cols];
                for i in 0..n {
                    for c in 0..cols {
                        b_rhs[i * cols + c] =
                            T::from_f64(((i * 5 + c * 11 + 1) % 17) as f64 - 8.0).unwrap();
                    }
                }
                let mut y = b_rhs.clone();
                for k in 0..nt {
                    let kb = blen(k);
                    let l_kk = tiles[k][k].as_ref().unwrap();
                    for i in 1..kb {
                        for c in 0..cols {
                            let dot = T::dot_fma(
                                (0..i).map(|j| (&l_kk[i + j * kb], &y[(k * nb + j) * cols + c])),
                            );
                            y[(k * nb + i) * cols + c] -= dot;
                        }
                    }
                    for i in k + 1..nt {
                        let mi = blen(i);
                        let l_ik = tiles[i][k].as_ref().unwrap();
                        for lr in 0..mi {
                            for c in 0..cols {
                                let dot = T::dot_fma((0..kb).map(|j| {
                                    (&l_ik[lr + j * mi], &y[(k * nb + j) * cols + c])
                                }));
                                y[(i * nb + lr) * cols + c] -= dot;
                            }
                        }
                    }
                }
                for i in 0..n {
                    for c in 0..cols {
                        y[i * cols + c] *= dinv[i];
                    }
                }
                let mut x = y;
                for k in (0..nt).rev() {
                    let kb = blen(k);
                    let l_kk = tiles[k][k].as_ref().unwrap();
                    for j in (0..kb).rev() {
                        for c in 0..cols {
                            let dot = T::dot_fma((j + 1..kb).map(|i| {
                                (&l_kk[i + j * kb], &x[(k * nb + i) * cols + c])
                            }));
                            x[(k * nb + j) * cols + c] -= dot;
                        }
                    }
                    for j in 0..k {
                        let nj = blen(j);
                        let l_kj = tiles[k][j].as_ref().unwrap();
                        for lc in 0..nj {
                            for c in 0..cols {
                                let dot = T::dot_fma((0..kb).map(|i| {
                                    (&l_kj[i + lc * kb], &x[(k * nb + i) * cols + c])
                                }));
                                x[(j * nb + lc) * cols + c] -= dot;
                            }
                        }
                    }
                }

                let mut max_err = 0.0f64;
                for c in 0..cols {
                    for i in 0..n {
                        let ax =
                            T::dot_fma((0..n).map(|j| (&a_full[i + j * n], &x[j * cols + c])));
                        let diff = (ax - b_rhs[i * cols + c]).abs();
                        assert!(diff.is_finite(), "non-finite residual at ({i}, {c})");
                        let err = diff.to_f64().unwrap();
                        assert!(err.is_finite(), "non-finite f64 residual at ({i}, {c})");
                        max_err = max_err.max(err);
                    }
                }
                assert!(
                    max_err < 1e-65,
                    "tiled 2D LDL residual too large (n={n}, nb={nb}, mixed={mixed}, cols={cols}): {max_err:e}"
                );
            }
        }
    }
}
