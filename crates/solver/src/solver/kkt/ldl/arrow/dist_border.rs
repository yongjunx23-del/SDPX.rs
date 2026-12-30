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

use super::dense_leaf::{
    exact_product, exact_product_add, ldl_dots, ldl_rec, run_on_pool, solve_unit_lower_t, zeros,
};
use super::leaf::{contribution_product, residue_contribution, Leaf};
use super::{rec_factor_min, triangular_number, Source};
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
const MAX_ASSEMBLY_SLAB_BYTES: usize = 384 << 20;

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

/// Split `sbuf` into disjoint per-tile slices matching `dest_tiles` and apply
/// `f(br, bc, m_i, n_j, tile_dst)` across ALL tiles in parallel (using all
/// solver threads instead of only `p_size` destination slices).
fn scatter_into_tiles<T: FloatT>(
    sbuf: &mut [T],
    dest_tiles: &[Vec<(usize, usize)>],
    blen: impl Fn(usize) -> usize,
    split_pool: Option<&rayon::ThreadPool>,
    f: impl Fn(usize, usize, usize, usize, &mut [T]) + Sync,
) {
    let mut slices: Vec<(usize, usize, usize, usize, &mut [T])> = Vec::new();
    let mut srest = sbuf;
    for tiles in dest_tiles {
        for &(br, bc) in tiles {
            let m_i = blen(br);
            let n_j = blen(bc);
            let (head, tail) = srest.split_at_mut(m_i * n_j);
            slices.push((br, bc, m_i, n_j, head));
            srest = tail;
        }
    }
    debug_assert!(srest.is_empty());
    let run = |(br, bc, m_i, n_j, dst): &mut (usize, usize, usize, usize, &mut [T])| {
        f(*br, *bc, *m_i, *n_j, dst);
    };
    match split_pool.filter(|_| slices.len() > 1) {
        Some(p) => p.install(|| slices.par_iter_mut().for_each(run)),
        None => slices.iter_mut().for_each(run),
    }
}

/// Reusable slab GEMM workspace shared across all slabs and exponent batches
/// in one `DistBorder2D::assemble_from_leaves` call, avoiding hundreds of
/// large `mmap`/page-fault/`munmap` TLB-shootdown cycles per IPM iteration.
struct SlabScratch<T> {
    a_mat: Vec<T>,
    b_mat: Vec<T>,
    slab_prod: Vec<T>,
    packed: Vec<T>,
}

impl<T> Default for SlabScratch<T> {
    fn default() -> Self {
        Self {
            a_mat: Vec::new(),
            b_mat: Vec::new(),
            slab_prod: Vec::new(),
            packed: Vec::new(),
        }
    }
}

#[inline]
fn ensure_buf_len<T: FloatT>(
    buf: &mut Vec<T>,
    len: usize,
    split_pool: Option<&rayon::ThreadPool>,
) {
    if buf.len() < len {
        *buf = alloc_zeros(len, split_pool);
    }
}

/// Precomputed per-leaf diagonal sqrt/exponent metadata and per-`nb`-block
/// row max exponents, built in ONE contiguous column-major pass over `leaf.y`
/// before the collective slab loop. Eliminates `~27x` redundant 768-bit
/// `sqrt()` calls and `~27x` strided `leaf.y` exponent scans across slabs.
struct LeafSlabMeta<T> {
    dinv_sqrt: Vec<T>,
    dinv_exp: Vec<i64>,
    dinv_neg: Vec<bool>,
    dinv_non_finite: Vec<bool>,
    /// `nt * g` row-max exponents indexed by `block * g + k` (`i64::MIN` = zero).
    block_max_exp: Vec<i64>,
    /// `nt * g` row-min nonzero exponents indexed by `block * g + k` (`i64::MAX` = zero).
    block_min_exp: Vec<i64>,
    /// `nt * g` non-finite flags indexed by `block * g + k`.
    block_non_finite: Vec<bool>,
}

impl<T: FloatT> LeafSlabMeta<T> {
    fn build(leaf: &Leaf<T>, nb: usize, nt: usize) -> Self {
        let g = leaf.ids.len();
        let dinv = &leaf.factor.dinv;
        let mut dinv_sqrt = vec![T::zero(); g];
        let mut dinv_exp = vec![i64::MIN; g];
        let mut dinv_neg = vec![false; g];
        let mut dinv_non_finite = vec![false; g];
        for k in 0..g {
            let d = dinv[k];
            match d.frexp_f64() {
                Some((m, _)) if m == 0.0 => {}
                Some((_, e)) => {
                    dinv_sqrt[k] = d.abs().sqrt();
                    dinv_exp[k] = e;
                    dinv_neg[k] = d < T::zero();
                }
                None => {
                    dinv_sqrt[k] = d.abs().sqrt();
                    dinv_exp[k] = 0;
                    dinv_non_finite[k] = true;
                }
            }
        }
        let mut block_max_exp = vec![i64::MIN; nt * g];
        let mut block_min_exp = vec![i64::MAX; nt * g];
        let mut block_non_finite = vec![false; nt * g];
        let y = &leaf.y;
        for (c, &col_glob) in leaf.coupled.iter().enumerate() {
            let b = col_glob / nb;
            debug_assert!(b < nt);
            let y_col = &y[c * g..(c + 1) * g];
            let b_exp = &mut block_max_exp[b * g..(b + 1) * g];
            let b_min = &mut block_min_exp[b * g..(b + 1) * g];
            let b_nf = &mut block_non_finite[b * g..(b + 1) * g];
            for k in 0..g {
                match y_col[k].frexp_f64() {
                    Some((m, _)) if m == 0.0 => {}
                    Some((_, e)) => {
                        if e > b_exp[k] {
                            b_exp[k] = e;
                        }
                        if e < b_min[k] {
                            b_min[k] = e;
                        }
                    }
                    None => b_nf[k] = true,
                }
            }
        }
        Self {
            dinv_sqrt,
            dinv_exp,
            dinv_neg,
            dinv_non_finite,
            block_max_exp,
            block_min_exp,
            block_non_finite,
        }
    }
}

/// Cache-blocked column-major pack of `k_len <= 16` rows from `leaf.y` into
/// `k_len` contiguous columns of `dst` (`dim_slab × k_len`). Reads `leaf.y`
/// sequentially column-by-column in L1-resident `16 × 16` transpose tiles and
/// flushes contiguous slices into `dst`.
#[inline]
fn pack_leaf_rows_tiled<T: FloatT>(
    y: &[T],
    coupled: &[usize],
    g: usize,
    c_begin: usize,
    c_end: usize,
    dim_lo: usize,
    dim_slab: usize,
    ks: &[usize],
    scales: &[T],
    dst: &mut [T],
) {
    const K_TILE: usize = 16;
    const C_TILE: usize = 16;
    let k_len = ks.len();
    debug_assert!(k_len <= K_TILE && k_len == scales.len());
    debug_assert_eq!(dst.len(), k_len * dim_slab);
    if c_end - c_begin < dim_slab {
        dst.fill(T::zero());
    }
    let mut tile = [T::zero(); K_TILE * C_TILE];
    let mut cc_base = c_begin;
    while cc_base < c_end {
        let cc_end = (cc_base + C_TILE).min(c_end);
        let c_len = cc_end - cc_base;
        for c_off in 0..c_len {
            let y_col = &y[(cc_base + c_off) * g..(cc_base + c_off + 1) * g];
            for r in 0..k_len {
                tile[r * C_TILE + c_off] = y_col[ks[r]] * scales[r];
            }
        }
        let dense_run = coupled[cc_end - 1] - coupled[cc_base] == c_len - 1;
        if dense_run {
            let lr0 = coupled[cc_base] - dim_lo;
            for r in 0..k_len {
                let row_dst = &mut dst[r * dim_slab + lr0..r * dim_slab + lr0 + c_len];
                row_dst.copy_from_slice(&tile[r * C_TILE..r * C_TILE + c_len]);
            }
        } else {
            for r in 0..k_len {
                let row_dst = &mut dst[r * dim_slab..(r + 1) * dim_slab];
                for c_off in 0..c_len {
                    let lr = coupled[cc_base + c_off] - dim_lo;
                    row_dst[lr] = tile[r * C_TILE + c_off];
                }
            }
        }
        cc_base = cc_end;
    }
}

/// Cache-blocked column-major pack of `k_len <= 16` rows from `leaf.y` into
/// `k_len` contiguous columns of `dst` (`dim_slab × k_len`), applying an exact
/// power-of-two exponent shift `2^{shifts[r]}` per row (zero MPFR multiplies).
#[inline]
fn pack_leaf_rows_shifted<T: FloatT>(
    y: &[T],
    coupled: &[usize],
    g: usize,
    c_begin: usize,
    c_end: usize,
    dim_lo: usize,
    dim_slab: usize,
    ks: &[usize],
    shifts: &[i64],
    dst: &mut [T],
) {
    const K_TILE: usize = 16;
    const C_TILE: usize = 16;
    let k_len = ks.len();
    debug_assert!(k_len <= K_TILE && k_len == shifts.len());
    debug_assert_eq!(dst.len(), k_len * dim_slab);
    if c_end - c_begin < dim_slab {
        dst.fill(T::zero());
    }
    let mut tile = [T::zero(); K_TILE * C_TILE];
    let mut cc_base = c_begin;
    while cc_base < c_end {
        let cc_end = (cc_base + C_TILE).min(c_end);
        let c_len = cc_end - cc_base;
        for c_off in 0..c_len {
            let y_col = &y[(cc_base + c_off) * g..(cc_base + c_off + 1) * g];
            for r in 0..k_len {
                let s = shifts[r];
                let v = y_col[ks[r]];
                tile[r * C_TILE + c_off] = if s == 0 { v } else { v.scale_pow2(s) };
            }
        }
        let dense_run = coupled[cc_end - 1] - coupled[cc_base] == c_len - 1;
        if dense_run {
            let lr0 = coupled[cc_base] - dim_lo;
            for r in 0..k_len {
                let row_dst = &mut dst[r * dim_slab + lr0..r * dim_slab + lr0 + c_len];
                row_dst.copy_from_slice(&tile[r * C_TILE..r * C_TILE + c_len]);
            }
        } else {
            for r in 0..k_len {
                let row_dst = &mut dst[r * dim_slab..(r + 1) * dim_slab];
                for c_off in 0..c_len {
                    let lr = coupled[cc_base + c_off] - dim_lo;
                    row_dst[lr] = tile[r * C_TILE + c_off];
                }
            }
        }
        cc_base = cc_end;
    }
}

/// Accumulate `A * B^T` (`m_slab x n_slab`, inner `k_batch`) into `slab_prod`
/// via exact RNS-GEMM, recursively bisecting column ranges `[c0..c1]` whenever
/// a rare outlier column causes RNS-GEMM rejection (e.g. intra-row spread >
/// `MAX_SPREAD`). Because `a_mat` and `b_mat` are column-major in `k_batch`,
/// every subrange is zero-copy, and only `<= 16` offending columns ever touch
/// the scalar `exact_product` fallback instead of poisoning the entire batch.
#[allow(clippy::too_many_arguments)]
fn accumulate_gemm_or_bisect<T: FloatT>(
    m_slab: usize,
    n_slab: usize,
    k_batch: usize,
    a_mat: &[T],
    b_mat: &[T],
    slab_prod: &mut [T],
    dirty: &mut bool,
    split_pool: Option<&rayon::ThreadPool>,
    ways: usize,
) {
    const BISECT_LEAF_K: usize = 64;
    let mut stack: Vec<(usize, usize)> = vec![(0, k_batch)];
    while let Some((c0, c1)) = stack.pop() {
        let k_len = c1 - c0;
        if k_len == 0 {
            continue;
        }
        let a_sub = &a_mat[c0 * m_slab..c1 * m_slab];
        let b_sub = &b_mat[c0 * n_slab..c1 * n_slab];
        let used_rns = if !*dirty {
            T::xgemm_exact(
                b'N',
                b'T',
                m_slab,
                n_slab,
                k_len,
                a_sub,
                m_slab,
                b_sub,
                n_slab,
                slab_prod,
                split_pool,
                None,
            )
        } else {
            T::xgemm_exact_add(
                b'N',
                b'T',
                m_slab,
                n_slab,
                k_len,
                a_sub,
                m_slab,
                b_sub,
                n_slab,
                slab_prod,
                split_pool,
                None,
            )
        };
        if used_rns {
            *dirty = true;
            continue;
        }
        if k_len > BISECT_LEAF_K {
            let mid = c0 + k_len / 2;
            stack.push((mid, c1));
            stack.push((c0, mid));
            continue;
        }
        let fb_timer = crate::receipt::start();
        if !*dirty {
            match split_pool.filter(|_| slab_prod.len() >= 4096) {
                Some(p) => p.install(|| {
                    slab_prod
                        .par_chunks_mut(4096)
                        .for_each(|c| c.fill(T::zero()));
                }),
                None => slab_prod.fill(T::zero()),
            }
            run_on_pool(split_pool, || {
                exact_product(
                    (b'N', b'T'),
                    (m_slab, n_slab, k_len),
                    (a_sub, m_slab),
                    (b_sub, n_slab),
                    slab_prod,
                    if split_pool.is_some() { ways } else { 1 },
                );
            });
            *dirty = true;
        } else {
            run_on_pool(split_pool, || {
                exact_product_add(
                    (b'N', b'T'),
                    (m_slab, n_slab, k_len),
                    (a_sub, m_slab),
                    (b_sub, n_slab),
                    slab_prod,
                    if split_pool.is_some() { ways } else { 1 },
                );
            });
        }
        crate::receipt::finish("arrow.border_fallback", fb_timer);
    }
}

/// Accumulate a batch of huge pending residue leaves (`tri(q) > 256 MiB` or
/// temp cache full) onto one slab `[row_lo..row_hi] × [col_lo..col_hi]` using
/// exponent-bucketed batched RNS-GEMMs (`A · B^T`) instead of one RNS-GEMM +
/// CRT per leaf. On large multi-sector problems (e.g. Λ=43 Bits768 with ~180
/// owned leaves/rank), this cuts 768-bit CRT reconstructions and tile scatters
/// per slab by ~15-30x while keeping temporary workspace strictly bounded.
#[allow(clippy::too_many_arguments)]
fn accumulate_batched_leaves_on_slab<T: FloatT>(
    leaves: &[Leaf<T>],
    leaf_meta: Option<&[Option<LeafSlabMeta<T>>]>,
    batched_leaves: &[(usize, usize, usize, usize, usize)],
    row_lo: usize,
    row_hi: usize,
    col_lo: usize,
    col_hi: usize,
    nb: usize,
    n: usize,
    dest_tiles: &[Vec<(usize, usize)>],
    sbuf: &mut [T],
    split_pool: Option<&rayon::ThreadPool>,
    ways: usize,
    scratch: &mut SlabScratch<T>,
) {
    if batched_leaves.is_empty() {
        return;
    }
    let m_slab = row_hi - row_lo;
    let n_slab = col_hi - col_lo;
    if m_slab == 0 || n_slab == 0 {
        return;
    }

    #[derive(Clone, Copy)]
    struct BatchRow {
        bl_idx: usize,
        k: usize,
        exp_key: i64,
        half_diff: i64,
        asym_shift: i64,
        is_neg: bool,
    }

    let aligned_blocks = row_lo % nb == 0
        && col_lo % nb == 0
        && row_lo >= col_lo
        && (row_hi % nb == 0 || row_hi == n)
        && (col_hi % nb == 0 || col_hi == n);
    let br_lo = row_lo / nb;
    let br_hi = row_hi.div_ceil(nb);
    let bc_lo = col_lo / nb;
    let bc_hi = col_hi.div_ceil(nb);
    let dinv_on_b = m_slab >= n_slab;
    let safe_exp_lo = T::min_positive_value()
        .frexp_f64()
        .map_or(i64::MIN / 4, |(_, e)| e.saturating_add(64));
    let safe_exp_hi = T::max_value()
        .frexp_f64()
        .map_or(i64::MAX / 4, |(_, e)| e.saturating_sub(64));

    let bounded_asym_shift = |y_cb_min: i64, y_cb_max: i64, y_ra_min: i64, y_ra_max: i64, d_exp: i64| -> i64 {
        let raw_asym = if dinv_on_b {
            y_cb_max.saturating_sub(y_ra_max.saturating_add(d_exp)) / 2
        } else {
            y_cb_max.saturating_add(d_exp).saturating_sub(y_ra_max) / 2
        };
        let mut s_lo = -(1i64 << 20);
        let mut s_hi = 1i64 << 20;
        if dinv_on_b {
            // a_mat gets -s: y_cb - s in [safe_exp_lo, safe_exp_hi]
            s_hi = s_hi.min(y_cb_min.saturating_sub(safe_exp_lo));
            s_lo = s_lo.max(y_cb_max.saturating_sub(safe_exp_hi));
            // d_scale gets d * 2^s: d_exp + s in [safe_exp_lo, safe_exp_hi]
            s_lo = s_lo.max(safe_exp_lo.saturating_sub(d_exp));
            s_hi = s_hi.min(safe_exp_hi.saturating_sub(d_exp));
            // b_mat gets y_ra * d * 2^s: y_ra + d_exp + s in [safe_exp_lo, safe_exp_hi]
            s_lo = s_lo.max(safe_exp_lo.saturating_sub(y_ra_min.saturating_add(d_exp)));
            s_hi = s_hi.min(safe_exp_hi.saturating_sub(y_ra_max.saturating_add(d_exp)));
        } else {
            // b_mat gets +s: y_ra + s in [safe_exp_lo, safe_exp_hi]
            s_lo = s_lo.max(safe_exp_lo.saturating_sub(y_ra_min));
            s_hi = s_hi.min(safe_exp_hi.saturating_sub(y_ra_max));
            // d_scale gets d * 2^-s: d_exp - s in [safe_exp_lo, safe_exp_hi]
            s_hi = s_hi.min(d_exp.saturating_sub(safe_exp_lo));
            s_lo = s_lo.max(d_exp.saturating_sub(safe_exp_hi));
            // a_mat gets y_cb * d * 2^-s: y_cb + d_exp - s in [safe_exp_lo, safe_exp_hi]
            s_hi = s_hi.min(y_cb_min.saturating_add(d_exp).saturating_sub(safe_exp_lo));
            s_lo = s_lo.max(y_cb_max.saturating_add(d_exp).saturating_sub(safe_exp_hi));
        }
        if s_lo <= s_hi {
            raw_asym.clamp(s_lo, s_hi)
        } else {
            0
        }
    };

    // Parallel exponent scan over all candidate `(leaf, k)` rows in this slab.
    // When `leaf_meta` is precomputed and slab bounds are `nb`-aligned, reads
    // only tiny L1-resident `block_max_exp` tables (zero touches of `leaf.y`).
    let scan_leaf = |(bl_idx, &(l_idx, ra0, ra1, cb0, cb1)): (
        usize,
        &(usize, usize, usize, usize, usize),
    )|
     -> Vec<BatchRow> {
        let leaf = &leaves[l_idx];
        let g = leaf.ids.len();
        let meta = aligned_blocks
            .then(|| leaf_meta.and_then(|m| m[l_idx].as_ref()))
            .flatten();
        let mut out = Vec::with_capacity(g);
        if let Some(m) = meta {
            for k in 0..g {
                let d_exp = m.dinv_exp[k];
                if d_exp == i64::MIN {
                    continue;
                }
                let is_neg = m.dinv_neg[k];
                let mut non_finite = m.dinv_non_finite[k];
                let mut y_ra_max = i64::MIN;
                let mut y_ra_min = i64::MAX;
                if !non_finite {
                    for b in bc_lo..bc_hi {
                        if m.block_non_finite[b * g + k] {
                            non_finite = true;
                            break;
                        }
                        let e = m.block_max_exp[b * g + k];
                        if e > y_ra_max {
                            y_ra_max = e;
                        }
                        let emin = m.block_min_exp[b * g + k];
                        if emin < y_ra_min {
                            y_ra_min = emin;
                        }
                    }
                }
                if !non_finite && y_ra_max == i64::MIN {
                    continue;
                }
                let mut y_cb_max = i64::MIN;
                let mut y_cb_min = i64::MAX;
                if !non_finite {
                    for b in br_lo..br_hi {
                        if m.block_non_finite[b * g + k] {
                            non_finite = true;
                            break;
                        }
                        let e = m.block_max_exp[b * g + k];
                        if e > y_cb_max {
                            y_cb_max = e;
                        }
                        let emin = m.block_min_exp[b * g + k];
                        if emin < y_cb_min {
                            y_cb_min = emin;
                        }
                    }
                }
                if !non_finite && y_cb_max == i64::MIN {
                    continue;
                }
                let (exp_key, half_diff, asym_shift) = if non_finite {
                    (0, 0, 0)
                } else {
                    let a_exp = y_cb_max.saturating_add(d_exp / 2);
                    let b_exp = y_ra_max.saturating_add(d_exp / 2);
                    let avg = a_exp.saturating_add(b_exp) / 2;
                    let (diff, ashift) = if T::IS_MPFR {
                        let s = a_exp.saturating_sub(b_exp) / 2;
                        let diff = if s.abs() >= 16 && s.abs() <= (1 << 20) {
                            s
                        } else {
                            0
                        };
                        let ashift =
                            bounded_asym_shift(y_cb_min, y_cb_max, y_ra_min, y_ra_max, d_exp);
                        (diff, ashift)
                    } else {
                        (0, 0)
                    };
                    (avg, diff, ashift)
                };
                out.push(BatchRow {
                    bl_idx,
                    k,
                    exp_key,
                    half_diff,
                    asym_shift,
                    is_neg,
                });
            }
            return out;
        }
        let y = &leaf.y;
        let dinv = &leaf.factor.dinv;
        for k in 0..g {
            let d = dinv[k];
            let (d_exp, is_neg, mut non_finite) = match d.frexp_f64() {
                Some((m, _)) if m == 0.0 => continue,
                Some((_, e)) => (e, d < T::zero(), false),
                None => (0i64, false, true),
            };
            let mut y_ra_max = i64::MIN;
            let mut y_ra_min = i64::MAX;
            for c in ra0..ra1 {
                match y[c * g + k].frexp_f64() {
                    Some((m, _)) if m == 0.0 => {}
                    Some((_, e)) => {
                        y_ra_max = y_ra_max.max(e);
                        y_ra_min = y_ra_min.min(e);
                    }
                    None => {
                        non_finite = true;
                        break;
                    }
                }
            }
            let mut y_cb_max = i64::MIN;
            let mut y_cb_min = i64::MAX;
            if !non_finite {
                if y_ra_max == i64::MIN {
                    continue;
                }
                for cc in cb0..cb1 {
                    match y[cc * g + k].frexp_f64() {
                        Some((m, _)) if m == 0.0 => {}
                        Some((_, e)) => {
                            y_cb_max = y_cb_max.max(e);
                            y_cb_min = y_cb_min.min(e);
                        }
                        None => {
                            non_finite = true;
                            break;
                        }
                    }
                }
            }
            if !non_finite && y_cb_max == i64::MIN {
                continue;
            }
            let (exp_key, half_diff, asym_shift) = if non_finite {
                (0, 0, 0)
            } else {
                let a_exp = y_cb_max.saturating_add(d_exp / 2);
                let b_exp = y_ra_max.saturating_add(d_exp / 2);
                let avg = a_exp.saturating_add(b_exp) / 2;
                let (diff, ashift) = if T::IS_MPFR {
                    let s = a_exp.saturating_sub(b_exp) / 2;
                    let diff = if s.abs() >= 16 && s.abs() <= (1 << 20) {
                        s
                    } else {
                        0
                    };
                    let ashift =
                        bounded_asym_shift(y_cb_min, y_cb_max, y_ra_min, y_ra_max, d_exp);
                    (diff, ashift)
                } else {
                    (0, 0)
                };
                (avg, diff, ashift)
            };
            out.push(BatchRow {
                bl_idx,
                k,
                exp_key,
                half_diff,
                asym_shift,
                is_neg,
            });
        }
        out
    };

    let mut rows: Vec<BatchRow> = match split_pool.filter(|_| batched_leaves.len() > 1) {
        Some(p) => p.install(|| {
            batched_leaves
                .par_iter()
                .enumerate()
                .flat_map(scan_leaf)
                .collect()
        }),
        None => batched_leaves
            .iter()
            .enumerate()
            .flat_map(scan_leaf)
            .collect(),
    };
    if rows.is_empty() {
        return;
    }

    // Deterministic sort by exponent scale so each batch keeps tight RNS
    // prime counts even when cone eigenvalues span dozens of orders of magnitude.
    rows.sort_unstable_by_key(|r| (r.exp_key, r.bl_idx, r.k));

    let batch_budget: usize =
        (crate::solver::kkt::condensed::parallel_assembly_budget_bytes() / 4)
            .clamp(256 << 20, 1024 << 20);
    let row_bytes = (m_slab + n_slab).saturating_mul(std::mem::size_of::<T>()).max(1);
    let max_batch_rows = (batch_budget / row_bytes).clamp(64, 4096);
    const MAX_EXP_SPREAD: i64 = 384;
    const K_TILE: usize = 16;
    let blen = |b: usize| nb.min(n - b * nb);

    let sqrt_of = |l_idx: usize, k: usize| -> T {
        if let Some(m) = leaf_meta.and_then(|v| v[l_idx].as_ref()) {
            m.dinv_sqrt[k]
        } else {
            leaves[l_idx].factor.dinv[k].abs().sqrt()
        }
    };

    let scatter_slab_prod = |slab_ref: &[T], sbuf: &mut [T]| {
        scatter_into_tiles(sbuf, dest_tiles, blen, split_pool, |br, bc, m_i, n_j, tile_dst| {
            let r0 = br * nb;
            let c0 = bc * nb;
            for lc in 0..n_j {
                let lc_s = c0 + lc - col_lo;
                let col = &slab_ref[lc_s * m_slab..(lc_s + 1) * m_slab];
                let r_from = if br == bc { lc } else { 0 };
                let dst_col = &mut tile_dst[lc * m_i..(lc + 1) * m_i];
                for lr in r_from..m_i {
                    dst_col[lr] -= col[r0 + lr - row_lo];
                }
            }
        });
    };

    let mut general_accum_dirty = false;
    let mut start = 0usize;
    while start < rows.len() {
        let base_exp = rows[start].exp_key;
        let max_end = (start + max_batch_rows).min(rows.len());
        let mut end = start + 1;
        while end < max_end && rows[end].exp_key.saturating_sub(base_exp) <= MAX_EXP_SPREAD {
            end += 1;
        }
        // Reorder columns within this exponent batch by `(bl_idx, k)` so every
        // leaf owns contiguous columns in `a_mat`/`b_mat` and reads `leaf.y`
        // strictly sequentially (exact RNS-GEMM is bit-invariant to column order).
        let batch = &mut rows[start..end];
        batch.sort_unstable_by_key(|r| (r.bl_idx, r.k));
        let k_batch = batch.len();
        let all_pos = batch.iter().all(|r| !r.is_neg);
        let all_neg = !all_pos && batch.iter().all(|r| r.is_neg);
        let diag_same = row_lo == col_lo && row_hi == col_hi && (all_pos || all_neg);

        ensure_buf_len(&mut scratch.a_mat, m_slab * k_batch, split_pool);
        let a_mat = &mut scratch.a_mat[..m_slab * k_batch];

        if diag_same {
            // Partition `batch` into `(bl_idx, subslice)` tiles of `<= K_TILE`
            // rows from the same leaf paired with disjoint `&mut [T]` slices of `a_mat`.
            let mut tasks: Vec<(usize, &[BatchRow], &mut [T])> = Vec::new();
            let mut a_rest = &mut a_mat[..];
            let mut pos = 0usize;
            while pos < k_batch {
                let bl = batch[pos].bl_idx;
                let mut lim = (pos + K_TILE).min(k_batch);
                while lim > pos + 1 && batch[lim - 1].bl_idx != bl {
                    lim -= 1;
                }
                let len = lim - pos;
                let (a_head, a_tail) = a_rest.split_at_mut(len * m_slab);
                tasks.push((bl, &batch[pos..lim], a_head));
                a_rest = a_tail;
                pos = lim;
            }
            let run_a = |(bl_idx, sub, a_dst): &mut (usize, &[BatchRow], &mut [T])| {
                let (l_idx, _, _, cb0, cb1) = batched_leaves[*bl_idx];
                let leaf = &leaves[l_idx];
                let g = leaf.ids.len();
                let mut ks = [0usize; K_TILE];
                let mut scales = [T::zero(); K_TILE];
                for (r, row) in sub.iter().enumerate() {
                    ks[r] = row.k;
                    scales[r] = sqrt_of(l_idx, row.k);
                }
                pack_leaf_rows_tiled(
                    &leaf.y,
                    &leaf.coupled,
                    g,
                    cb0,
                    cb1,
                    row_lo,
                    m_slab,
                    &ks[..sub.len()],
                    &scales[..sub.len()],
                    a_dst,
                );
            };
            match split_pool.filter(|_| tasks.len() > 1) {
                Some(p) => p.install(|| tasks.par_iter_mut().for_each(run_a)),
                None => tasks.iter_mut().for_each(run_a),
            }

            let tri_m = triangular_number(m_slab);
            ensure_buf_len(&mut scratch.packed, tri_m, split_pool);
            let packed = &mut scratch.packed[..tri_m];
            if T::xgemm_upper_exact(
                b'N',
                b'T',
                m_slab,
                m_slab,
                k_batch,
                a_mat,
                m_slab,
                a_mat,
                m_slab,
                packed,
                split_pool,
                None,
            ) {
                let packed_ref: &[T] = packed;
                scatter_into_tiles(sbuf, dest_tiles, blen, split_pool, |br, bc, m_i, n_j, tile_dst| {
                    let r0 = br * nb;
                    let c0 = bc * nb;
                    for lc in 0..n_j {
                        let lc_s = c0 + lc - col_lo;
                        let r_from = if br == bc { lc } else { 0 };
                        let dst_col = &mut tile_dst[lc * m_i..(lc + 1) * m_i];
                        if all_neg {
                            for lr in r_from..m_i {
                                let lr_s = r0 + lr - row_lo;
                                dst_col[lr] += packed_ref[lc_s + triangular_number(lr_s)];
                            }
                        } else {
                            for lr in r_from..m_i {
                                let lr_s = r0 + lr - row_lo;
                                dst_col[lr] -= packed_ref[lc_s + triangular_number(lr_s)];
                            }
                        }
                    }
                });
            } else {
                // Flush any accumulated general-branch sum before reusing `slab_prod`.
                if general_accum_dirty {
                    scatter_slab_prod(&scratch.slab_prod[..m_slab * n_slab], sbuf);
                    general_accum_dirty = false;
                }
                ensure_buf_len(&mut scratch.slab_prod, m_slab * m_slab, split_pool);
                let slab_prod = &mut scratch.slab_prod[..m_slab * m_slab];
                let mut diag_dirty = false;
                accumulate_gemm_or_bisect(
                    m_slab,
                    m_slab,
                    k_batch,
                    a_mat,
                    a_mat,
                    slab_prod,
                    &mut diag_dirty,
                    split_pool,
                    ways,
                );
                let slab_ref: &[T] = slab_prod;
                scatter_into_tiles(sbuf, dest_tiles, blen, split_pool, |br, bc, m_i, n_j, tile_dst| {
                    let r0 = br * nb;
                    let c0 = bc * nb;
                    for lc in 0..n_j {
                        let lc_s = c0 + lc - col_lo;
                        let col = &slab_ref[lc_s * m_slab..(lc_s + 1) * m_slab];
                        let r_from = if br == bc { lc } else { 0 };
                        let dst_col = &mut tile_dst[lc * m_i..(lc + 1) * m_i];
                        if all_neg {
                            for lr in r_from..m_i {
                                dst_col[lr] += col[r0 + lr - row_lo];
                            }
                        } else {
                            for lr in r_from..m_i {
                                dst_col[lr] -= col[r0 + lr - row_lo];
                            }
                        }
                    }
                });
            }
        } else {
            ensure_buf_len(&mut scratch.b_mat, n_slab * k_batch, split_pool);
            let b_mat = &mut scratch.b_mat[..n_slab * k_batch];
            let mut tasks: Vec<(usize, &[BatchRow], &mut [T], &mut [T])> = Vec::new();
            let mut a_rest = &mut a_mat[..];
            let mut b_rest = &mut b_mat[..];
            let mut pos = 0usize;
            while pos < k_batch {
                let bl = batch[pos].bl_idx;
                let mut lim = (pos + K_TILE).min(k_batch);
                while lim > pos + 1 && batch[lim - 1].bl_idx != bl {
                    lim -= 1;
                }
                let len = lim - pos;
                let (a_head, a_tail) = a_rest.split_at_mut(len * m_slab);
                let (b_head, b_tail) = b_rest.split_at_mut(len * n_slab);
                tasks.push((bl, &batch[pos..lim], a_head, b_head));
                a_rest = a_tail;
                b_rest = b_tail;
                pos = lim;
            }
            let run_ab =
                |(bl_idx, sub, a_dst, b_dst): &mut (usize, &[BatchRow], &mut [T], &mut [T])| {
                    let (l_idx, ra0, ra1, cb0, cb1) = batched_leaves[*bl_idx];
                    let leaf = &leaves[l_idx];
                    let g = leaf.ids.len();
                    let mut ks = [0usize; K_TILE];
                    if T::IS_MPFR {
                        // Asymmetric packing for MPFR: apply `dinv[k]` only to the
                        // smaller slab side (`n_slab` vs `m_slab`) and pure exact
                        // `scale_pow2` bit-shifts to the larger side (~87% fewer
                        // 768-bit multiplies + single rounding instead of two `sqrt`s).
                        let mut shifts = [0i64; K_TILE];
                        let mut d_scales = [T::zero(); K_TILE];
                        for (r, row) in sub.iter().enumerate() {
                            ks[r] = row.k;
                            let s = row.asym_shift;
                            let d = leaf.factor.dinv[row.k];
                            if dinv_on_b {
                                shifts[r] = -s;
                                d_scales[r] = if s == 0 { d } else { d.scale_pow2(s) };
                            } else {
                                shifts[r] = s;
                                d_scales[r] = if s == 0 { d } else { d.scale_pow2(-s) };
                            }
                        }
                        if dinv_on_b {
                            pack_leaf_rows_shifted(
                                &leaf.y,
                                &leaf.coupled,
                                g,
                                cb0,
                                cb1,
                                row_lo,
                                m_slab,
                                &ks[..sub.len()],
                                &shifts[..sub.len()],
                                a_dst,
                            );
                            pack_leaf_rows_tiled(
                                &leaf.y,
                                &leaf.coupled,
                                g,
                                ra0,
                                ra1,
                                col_lo,
                                n_slab,
                                &ks[..sub.len()],
                                &d_scales[..sub.len()],
                                b_dst,
                            );
                        } else {
                            pack_leaf_rows_tiled(
                                &leaf.y,
                                &leaf.coupled,
                                g,
                                cb0,
                                cb1,
                                row_lo,
                                m_slab,
                                &ks[..sub.len()],
                                &d_scales[..sub.len()],
                                a_dst,
                            );
                            pack_leaf_rows_shifted(
                                &leaf.y,
                                &leaf.coupled,
                                g,
                                ra0,
                                ra1,
                                col_lo,
                                n_slab,
                                &ks[..sub.len()],
                                &shifts[..sub.len()],
                                b_dst,
                            );
                        }
                    } else {
                        let mut sa_s = [T::zero(); K_TILE];
                        let mut sb_s = [T::zero(); K_TILE];
                        for (r, row) in sub.iter().enumerate() {
                            ks[r] = row.k;
                            let scale = sqrt_of(l_idx, row.k);
                            let sa = if row.is_neg { -scale } else { scale };
                            let shift = row.half_diff;
                            if shift != 0 {
                                sa_s[r] = sa.scale_pow2(-shift);
                                sb_s[r] = scale.scale_pow2(shift);
                            } else {
                                sa_s[r] = sa;
                                sb_s[r] = scale;
                            }
                        }
                        pack_leaf_rows_tiled(
                            &leaf.y,
                            &leaf.coupled,
                            g,
                            cb0,
                            cb1,
                            row_lo,
                            m_slab,
                            &ks[..sub.len()],
                            &sa_s[..sub.len()],
                            a_dst,
                        );
                        pack_leaf_rows_tiled(
                            &leaf.y,
                            &leaf.coupled,
                            g,
                            ra0,
                            ra1,
                            col_lo,
                            n_slab,
                            &ks[..sub.len()],
                            &sb_s[..sub.len()],
                            b_dst,
                        );
                    }
                };
            match split_pool.filter(|_| tasks.len() > 1) {
                Some(p) => p.install(|| tasks.par_iter_mut().for_each(run_ab)),
                None => tasks.iter_mut().for_each(run_ab),
            }

            ensure_buf_len(&mut scratch.slab_prod, m_slab * n_slab, split_pool);
            let slab_prod = &mut scratch.slab_prod[..m_slab * n_slab];
            accumulate_gemm_or_bisect(
                m_slab,
                n_slab,
                k_batch,
                a_mat,
                b_mat,
                slab_prod,
                &mut general_accum_dirty,
                split_pool,
                ways,
            );
        }

        start = end;
    }

    if general_accum_dirty {
        scatter_slab_prod(&scratch.slab_prod[..m_slab * n_slab], sbuf);
    }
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
/// balanced ~square 2D-wave slabs such that for EVERY slab (assuming
/// `choose_block_size` succeeded, so every single tile fits within
/// `max_slab_bytes`):
/// 1. Total outgoing bytes `<= max_slab_bytes` (and `<< INT_MAX`),
/// 2. Worst-case receiver incoming bytes `max_dest * P * unit_bytes <= max_slab_bytes`,
/// 3. For large borders where multiple `pc`-wide strips fit inside a slab,
///    partitions `0..nt` into ~square contiguous tile groups (multiples of `pc`)
///    and emits each lower-triangle `(rg, cg)` pair (`rg >= cg`) as a compact
///    rectangle — cutting `leaf.y` packing reads by ~47%, doubling `K` batch
///    depth, cutting CRT reconstructions by ~48%, and keeping encoded RNS
///    operands inside `LARGE_POOLS`.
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

    // Choose ~square tile-group width `g` (multiple of `pc`) such that a full
    // `g x g` tile block fits within both outgoing and per-receiver budgets.
    let tile_bytes = nb.saturating_mul(nb).saturating_mul(unit_bytes).max(1);
    let max_tiles_send = max_slab_bytes / tile_bytes;
    let max_tiles_per_dest = max_slab_bytes / tile_bytes.saturating_mul(p_size).max(1);
    let max_tiles = max_tiles_send.min(max_tiles_per_dest.saturating_mul(p_size));
    let g_sqrt = (max_tiles as f64).sqrt().floor() as usize;
    let group_w = ((g_sqrt / pc.max(1)) * pc.max(1)).max(pc.max(1));

    // Build contiguous tile groups spanning `0..nt`. Only fold a small trailing
    // remainder into the previous group when `last * group_w <= max_tiles`.
    let mut groups: Vec<(usize, usize)> = Vec::new();
    if nt > group_w && group_w > pc {
        let mut pos = 0usize;
        while pos < nt {
            let rem = nt - pos;
            if rem <= group_w {
                groups.push((pos, nt));
                break;
            }
            if rem < 2 * group_w && rem.saturating_mul(group_w) <= max_tiles {
                groups.push((pos, nt));
                break;
            }
            groups.push((pos, pos + group_w));
            pos += group_w;
        }
    } else {
        for cg in (0..nt).step_by(pc.max(1)) {
            groups.push((cg, (cg + pc.max(1)).min(nt)));
        }
    }

    for (cg_idx, &(c0, c1)) in groups.iter().enumerate() {
        for &(r0, r1) in &groups[cg_idx..] {
            for cg in (c0..c1).step_by(pc) {
                let bc_end = (cg + pc).min(c1);
                for rw in (r0.max(cg)..r1).step_by(pr) {
                    let br_end = (rw + pr).min(r1);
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
            }
            // Flush at the end of each `(rg, cg)` block rectangle so every slab
            // keeps a compact ~square bounding box for batched RNS-GEMM.
            flush(&mut cur, &mut dest_elems, &mut total_elems, &mut slabs);
        }
    }
    flush(&mut cur, &mut dest_elems, &mut total_elems, &mut slabs);
    slabs
}

/// Precomputed per-slab communication and tile-routing schedule for
/// [`DistBorder2D::assemble_from_leaves`]. Built once per symbolic sparsity
/// pattern via a single collective mask exchange, eliminating per-slab
/// `MPI_Allgatherv` barriers and repeated metadata allocations every iteration.
struct SlabCommPlan {
    slab_idx: usize,
    dest_tiles: Vec<Vec<(usize, usize)>>,
    send_counts: Vec<usize>,
    total_send: usize,
    recv_counts: Vec<usize>,
    total_recv: usize,
    slab_tile_info: Vec<(usize, usize, usize, usize, usize)>,
    col_lo: usize,
    col_hi: usize,
    row_lo: usize,
    row_hi: usize,
    /// Owned receive tiles `(br, bc, source_rank_offsets_in_recv_buf)`.
    recv_tiles: Vec<(usize, usize, Vec<usize>)>,
}

struct AssemblyCommPlan {
    key: (bool, usize, usize, u64),
    slabs: Vec<SlabCommPlan>,
    last_slab_for_leaf: Vec<Option<usize>>,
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
    /// Cached symbolic slab communication plan (reused across all iterations).
    assembly_plan: Option<AssemblyCommPlan>,
    /// Persistent assembly MPI buffers and slab GEMM scratch reused across
    /// IPM iterations to eliminate ~2 GiB/iter of cold mmap/munmap page churn.
    send_buf: Vec<T>,
    recv_buf: Vec<T>,
    slab_scratch: SlabScratch<T>,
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
            assembly_plan: None,
            send_buf: Vec::new(),
            recv_buf: Vec::new(),
            slab_scratch: SlabScratch::default(),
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

    fn assembly_plan_key(source: Option<&Source<'_, T>>, leaves: &[Leaf<T>]) -> (bool, usize, usize, u64) {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for leaf in leaves {
            mix(&mut h, leaf.coupled.len() as u64);
            if let Some(&first) = leaf.coupled.first() {
                mix(&mut h, first as u64);
            }
            if let Some(&last) = leaf.coupled.last() {
                mix(&mut h, last as u64);
            }
        }
        let src_len = source.map_or(0, |s| s.kkt.nzval.len());
        (source.is_some(), src_len, leaves.len(), h)
    }

    /// Build or reuse the symbolic slab communication plan via a single
    /// collective mask exchange across all slabs.
    fn ensure_assembly_plan(
        &mut self,
        source: Option<&Source<'_, T>>,
        leaves: &[Leaf<T>],
    ) {
        let key = Self::assembly_plan_key(source, leaves);
        if self.assembly_plan.as_ref().is_some_and(|p| p.key == key) {
            return;
        }
        let n = self.n;
        let nb = self.nb;
        let pr = self.grid.pr;
        let pc = self.grid.pc;
        let p_size = self.grid.world.size();
        let my_rank = self.grid.world.rank();
        let is_root = my_rank == 0;
        let unit_bytes = std::mem::size_of::<T>()
            .max(T::wire_size().unwrap_or(0))
            .max(8);
        let raw_slabs = plan_assembly_slabs(n, nb, pr, pc, unit_bytes, MAX_ASSEMBLY_SLAB_BYTES);

        let mut last_slab_for_leaf: Vec<Option<usize>> = vec![None; leaves.len()];
        for (l_idx, leaf) in leaves.iter().enumerate() {
            for (s_idx, slab) in raw_slabs.iter().enumerate() {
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

        // Pack every slab's local structural mask into one flat byte array and
        // exchange across all ranks in ONE collective `MPI_Allgatherv`.
        let total_tiles: usize = raw_slabs.iter().map(Vec::len).sum();
        let mut local_all_masks = vec![0u8; total_tiles];
        let mut cursor = 0usize;
        for slab in &raw_slabs {
            for &(br, bc) in slab {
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
                    local_all_masks[cursor] = 1u8;
                }
                cursor += 1;
            }
        }
        let mut global_masks = vec![0u8; p_size * total_tiles];
        let mask_budget = MAX_ASSEMBLY_SLAB_BYTES.min((i32::MAX as usize) / 2);
        if p_size.saturating_mul(total_tiles) <= mask_budget {
            self.grid
                .world
                .allgather_bytes(&local_all_masks, &mut global_masks);
        } else {
            let chunk_tiles = (mask_budget / p_size.max(1)).max(1);
            let mut chunk_recv = vec![0u8; p_size * chunk_tiles];
            let mut off = 0usize;
            while off < total_tiles {
                let len = chunk_tiles.min(total_tiles - off);
                let recv = &mut chunk_recv[..p_size * len];
                self.grid
                    .world
                    .allgather_bytes(&local_all_masks[off..off + len], recv);
                for src in 0..p_size {
                    global_masks[src * total_tiles + off..src * total_tiles + off + len]
                        .copy_from_slice(&recv[src * len..(src + 1) * len]);
                }
                off += len;
            }
        }

        let mut slabs = Vec::with_capacity(raw_slabs.len());
        let mut tile_base = 0usize;
        for (slab_idx, slab) in raw_slabs.iter().enumerate() {
            let n_tiles = slab.len();
            let any_nonzero = (0..p_size).any(|src| {
                global_masks[src * total_tiles + tile_base..src * total_tiles + tile_base + n_tiles]
                    .iter()
                    .any(|&m| m != 0)
            });
            if !any_nonzero {
                tile_base += n_tiles;
                continue;
            }
            let local_mask = &local_all_masks[tile_base..tile_base + n_tiles];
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

            let mut recv_counts = vec![0usize; p_size];
            for src in 0..p_size {
                let row = &global_masks
                    [src * total_tiles + tile_base..src * total_tiles + tile_base + n_tiles];
                let mut cnt = 0usize;
                for (t_idx, &(br, bc)) in slab.iter().enumerate() {
                    if row[t_idx] != 0 && self.grid.owner(br, bc) == my_rank {
                        cnt += self.block_len(br) * self.block_len(bc);
                    }
                }
                recv_counts[src] = cnt;
            }
            let total_recv: usize = recv_counts.iter().sum();

            let mut dest_cursor = vec![0usize; p_size];
            let mut acc_off = 0usize;
            for dest in 0..p_size {
                dest_cursor[dest] = acc_off;
                acc_off += send_counts[dest];
            }
            let mut slab_tile_info = Vec::with_capacity(n_tiles);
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
            let (col_lo, col_hi, row_lo, row_hi) = if slab_tile_info.is_empty() {
                (0, 0, 0, 0)
            } else {
                (
                    bc_min * nb,
                    ((bc_max + 1) * nb).min(n),
                    br_min * nb,
                    ((br_max + 1) * nb).min(n),
                )
            };

            let mut src_cursor = vec![0usize; p_size];
            let mut r_acc = 0usize;
            for src in 0..p_size {
                src_cursor[src] = r_acc;
                r_acc += recv_counts[src];
            }
            let mut recv_tiles = Vec::new();
            for (t_idx, &(br, bc)) in slab.iter().enumerate() {
                if self.grid.owner(br, bc) != my_rank {
                    continue;
                }
                let len = self.block_len(br) * self.block_len(bc);
                let mut in_offs = Vec::with_capacity(p_size);
                for src in 0..p_size {
                    if global_masks[src * total_tiles + tile_base + t_idx] != 0 {
                        in_offs.push(src_cursor[src]);
                        src_cursor[src] += len;
                    }
                }
                if !in_offs.is_empty() {
                    recv_tiles.push((br, bc, in_offs));
                }
            }

            slabs.push(SlabCommPlan {
                slab_idx,
                dest_tiles,
                send_counts,
                total_send,
                recv_counts,
                total_recv,
                slab_tile_info,
                col_lo,
                col_hi,
                row_lo,
                row_hi,
                recv_tiles,
            });
            tile_base += n_tiles;
        }

        self.assembly_plan = Some(AssemblyCommPlan {
            key,
            slabs,
            last_slab_for_leaf,
        });
    }

    /// Precompute bounded pending residue SYRK products and per-leaf slab
    /// metadata before entering the collective slab loop.
    fn prepare_leaf_inputs(
        leaves: &[Leaf<T>],
        last_slab_for_leaf: &[Option<usize>],
        nb: usize,
        nt: usize,
        split_pool: Option<&rayon::ThreadPool>,
    ) -> (Vec<Vec<T>>, Vec<Option<LeafSlabMeta<T>>>) {
        let mut temp_prods: Vec<Vec<T>> = vec![Vec::new(); leaves.len()];
        let mut temp_bytes = 0usize;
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
        let build_meta = |(l_idx, leaf): (usize, &Leaf<T>)| {
            if leaf.product.is_empty()
                && temp_prods[l_idx].is_empty()
                && residue_contribution(leaf)
                && last_slab_for_leaf[l_idx].is_some()
            {
                Some(LeafSlabMeta::build(leaf, nb, nt))
            } else {
                None
            }
        };
        let leaf_meta: Vec<Option<LeafSlabMeta<T>>> = match split_pool.filter(|_| leaves.len() > 1)
        {
            Some(p) => p.install(|| leaves.par_iter().enumerate().map(build_meta).collect()),
            None => leaves.iter().enumerate().map(build_meta).collect(),
        };
        (temp_prods, leaf_meta)
    }

    /// Pack rank-0 `C` and subtract all locally owned leaf contributions for
    /// one slab into `sbuf`.
    #[allow(clippy::too_many_arguments)]
    fn pack_and_compute_slab(
        &self,
        plan: &SlabCommPlan,
        is_root: bool,
        source: Option<&Source<'_, T>>,
        leaves: &mut [Leaf<T>],
        last_slab_for_leaf: &[Option<usize>],
        temp_prods: &mut [Vec<T>],
        leaf_meta: &[Option<LeafSlabMeta<T>>],
        sbuf: &mut [T],
        split_pool: Option<&rayon::ThreadPool>,
        ways: usize,
        slab_scratch: &mut SlabScratch<T>,
    ) {
        let nb = self.nb;
        let n = self.n;
        match split_pool.filter(|_| sbuf.len() >= 4096) {
            Some(p) => p.install(|| {
                sbuf.par_chunks_mut(4096).for_each(|c| c.fill(T::zero()));
            }),
            None => sbuf.fill(T::zero()),
        }
        if is_root {
            if let Some(src) = source {
                for &(br, bc, off, m_i, n_j) in &plan.slab_tile_info {
                    for_each_c_entry_in_tile(src, br * nb, m_i, bc * nb, n_j, |lr, lc, v| {
                        sbuf[off + lc * m_i + lr] = v;
                        false
                    });
                }
            }
        }
        let blen = |b: usize| self.block_len(b);
        let scatter_upper = |leaf: &Leaf<T>, prod: &[T], sbuf: &mut [T]| {
            scatter_into_tiles(
                sbuf,
                &plan.dest_tiles,
                blen,
                split_pool,
                |br, bc, m_i, n_j, tile_dst| {
                    let r0 = br * nb;
                    let c0 = bc * nb;
                    if let Some((ra0, ra1, cb0, cb1)) =
                        tile_coupled_range(&leaf.coupled, r0, m_i, c0, n_j)
                    {
                        for r in ra0..ra1 {
                            let lc = leaf.coupled[r] - c0;
                            let c_start = cb0.max(r);
                            for cc in c_start..cb1 {
                                let lr = leaf.coupled[cc] - r0;
                                tile_dst[lc * m_i + lr] -= prod[r + triangular_number(cc)];
                            }
                        }
                    }
                },
            );
        };

        let mut batched_leaves: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        for (l_idx, leaf) in leaves.iter_mut().enumerate() {
            let Some((ra_slab0, ra_slab1, cb_slab0, cb_slab1)) = tile_coupled_range(
                &leaf.coupled,
                plan.row_lo,
                plan.row_hi - plan.row_lo,
                plan.col_lo,
                plan.col_hi - plan.col_lo,
            ) else {
                continue;
            };
            if !leaf.product.is_empty() {
                scatter_upper(leaf, &leaf.product, sbuf);
                if last_slab_for_leaf[l_idx] == Some(plan.slab_idx) {
                    leaf.product = Vec::new();
                }
            } else if residue_contribution(leaf) {
                if !temp_prods[l_idx].is_empty() {
                    scatter_upper(leaf, &temp_prods[l_idx], sbuf);
                } else {
                    batched_leaves.push((l_idx, ra_slab0, ra_slab1, cb_slab0, cb_slab1));
                }
                if last_slab_for_leaf[l_idx] == Some(plan.slab_idx)
                    && !temp_prods[l_idx].is_empty()
                {
                    temp_prods[l_idx] = Vec::new();
                }
            } else {
                let g = leaf.ids.len();
                let (y, dinv) = (&leaf.y, &leaf.factor.dinv);
                scatter_into_dests(
                    sbuf,
                    &plan.send_counts,
                    &plan.dest_tiles,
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
        if !batched_leaves.is_empty() {
            accumulate_batched_leaves_on_slab(
                leaves,
                Some(leaf_meta),
                &batched_leaves,
                plan.row_lo,
                plan.row_hi,
                plan.col_lo,
                plan.col_hi,
                nb,
                n,
                &plan.dest_tiles,
                sbuf,
                split_pool,
                ways,
                slab_scratch,
            );
        }
    }

    /// Accumulate received slab tiles into owned `self.tiles` in deterministic
    /// rank order `0..P`.
    fn accumulate_received_slab(
        &mut self,
        recv_tiles: &[(usize, usize, Vec<usize>)],
        rbuf: &[T],
        split_pool: Option<&rayon::ThreadPool>,
    ) {
        for &(br, bc, ref in_offs) in recv_tiles {
            let len = self.block_len(br) * self.block_len(bc);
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

    /// 1-stage slabbed direct 2D border assembly from owned leaves and rank-0 `C`:
    /// `S_{lower} = C_{lower} - Σ_{leaves} (Y_l D_l^{-1} Y_l^T)_{lower}`.
    ///
    /// Both outgoing and worst-case incoming slab buffers are strictly bounded
    /// by `MAX_ASSEMBLY_SLAB_BYTES` (`<= 384 MiB`, safely `<< INT_MAX`), and
    /// pending residue leaves compute only the rectangular sub-block needed for
    /// each slab (bounded memory, zero full `O(Σ q_l^2)` blowup).
    pub(super) fn assemble_from_leaves(
        &mut self,
        source: Option<&Source<'_, T>>,
        leaves: &mut [Leaf<T>],
        pool: Option<&rayon::ThreadPool>,
    ) {
        let timer = crate::receipt::start();
        let is_root = self.grid.world.rank() == 0;
        let ways = pool.map_or(1, |p| p.current_num_threads());
        let split_pool = pool.filter(|p| p.current_num_threads() > 1);

        // Zero all owned lower-triangle tiles inside the solver pool.
        match split_pool {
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

        // Build or reuse the cached symbolic slab communication plan.
        self.ensure_assembly_plan(source, leaves);
        let comm_plan = self.assembly_plan.take().expect("plan populated above");

        // Precompute bounded pending residue SYRK products and per-leaf slab
        // metadata concurrently across all ranks before the collective loop.
        let (mut temp_prods, leaf_meta) = Self::prepare_leaf_inputs(
            leaves,
            &comm_plan.last_slab_for_leaf,
            self.nb,
            self.nt,
            split_pool,
        );

        let mut send_buf = std::mem::take(&mut self.send_buf);
        let mut recv_buf = std::mem::take(&mut self.recv_buf);
        let mut slab_scratch = std::mem::take(&mut self.slab_scratch);

        let prof = crate::receipt::profile_requested();
        let mut t_compute_s = 0.0f64;
        let mut t_alltoall_s = 0.0f64;
        let mut t_recv_s = 0.0f64;

        for slab_plan in &comm_plan.slabs {
            ensure_buf_len(&mut send_buf, slab_plan.total_send, split_pool);
            if slab_plan.total_send > 0 {
                let t0 = prof.then(std::time::Instant::now);
                self.pack_and_compute_slab(
                    slab_plan,
                    is_root,
                    source,
                    leaves,
                    &comm_plan.last_slab_for_leaf,
                    &mut temp_prods,
                    &leaf_meta,
                    &mut send_buf[..slab_plan.total_send],
                    split_pool,
                    ways,
                    &mut slab_scratch,
                );
                if let Some(t0) = t0 {
                    t_compute_s += t0.elapsed().as_secs_f64();
                }
            }
            ensure_buf_len(&mut recv_buf, slab_plan.total_recv, split_pool);
            let t0 = prof.then(std::time::Instant::now);
            self.grid.world.alltoall_tiles(
                &send_buf[..slab_plan.total_send],
                &slab_plan.send_counts,
                &slab_plan.recv_counts,
                &mut recv_buf[..slab_plan.total_recv],
            );
            if let Some(t0) = t0 {
                t_alltoall_s += t0.elapsed().as_secs_f64();
            }
            if slab_plan.total_recv > 0 {
                let t0 = prof.then(std::time::Instant::now);
                self.accumulate_received_slab(
                    &slab_plan.recv_tiles,
                    &recv_buf[..slab_plan.total_recv],
                    split_pool,
                );
                if let Some(t0) = t0 {
                    t_recv_s += t0.elapsed().as_secs_f64();
                }
            }
        }
        if prof {
            if let Some(t0) = timer {
                eprintln!(
                    "DIST_BORDER_SUM rank={} total={:.2}s compute={:.2}s alltoall={:.2}s recv={:.2}s",
                    self.grid.world.rank(),
                    t0.elapsed().as_secs_f64(),
                    t_compute_s,
                    t_alltoall_s,
                    t_recv_s,
                );
            }
        }
        self.assembly_plan = Some(comm_plan);
        self.send_buf = send_buf;
        self.recv_buf = recv_buf;
        self.slab_scratch = slab_scratch;
        drop(temp_prods);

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

        let mut strip_a: Vec<T> = Vec::new();
        let mut strip_b: Vec<T> = Vec::new();
        let mut strip_prod: Vec<T> = Vec::new();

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
                let res = if T::IS_MPFR && kb >= rec_factor_min::<T>() {
                    let orig_tile = tile_kk.to_vec();
                    let rec_res = ldl_rec(
                        tile_kk,
                        kb,
                        kb,
                        &first,
                        &sign_fn,
                        reg,
                        &mut local_reg,
                        if split { ways } else { 1 },
                        &mut d_k,
                        None,
                        pool.filter(|_| split),
                    );
                    if rec_res.is_ok() && block_pivots_match_signs(&d_k, &sign_fn) {
                        rec_res
                    } else {
                        // Recursive block factorization can lose cancellation digits on
                        // ill-conditioned diagonal blocks; retry with exact-dot `ldl_dots`
                        // before broadcasting factorization failure.
                        tile_kk.copy_from_slice(&orig_tile);
                        local_reg = 0;
                        match pool.filter(|_| split) {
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
                        }
                    }
                } else {
                    match pool.filter(|_| split) {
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
                    }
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
            let mut row_panel = if my_c == diag_c && m_p > 0 {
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
                if homogenous {
                    // Parallel tile writeback `L_{I,k} = W_{I,k} D_k^{-1}` over owned tiles `(I, k)`.
                    let nlc = self.local_cols.len();
                    let lj_k = k / pc;
                    let w_ref = &w_panel;
                    let dk_ref = &d_k;
                    let row_blocks_ref = &row_blocks;
                    let row_offs_ref = &row_offs;
                    let local_rows_ref = &self.local_rows;
                    let nb_v = self.nb;
                    let n_v = self.n;
                    let blen_f = |b: usize| nb_v.min(n_v - b * nb_v);
                    let write_tile = |(slot, opt_tile): (usize, &mut Option<Vec<T>>)| {
                        if slot % nlc != lj_k {
                            return;
                        }
                        let br = local_rows_ref[slot / nlc];
                        let Ok(bi) = row_blocks_ref.binary_search(&br) else {
                            return;
                        };
                        let Some(dst) = opt_tile.as_mut() else {
                            return;
                        };
                        let m_i = blen_f(br);
                        let r0 = row_offs_ref[bi];
                        for c in 0..kb {
                            let dc = dk_ref[c];
                            let src_col = &w_ref[c * m_p + r0..c * m_p + r0 + m_i];
                            let dst_col = &mut dst[c * m_i..(c + 1) * m_i];
                            for (d, &w) in dst_col.iter_mut().zip(src_col) {
                                *d = w * dc;
                            }
                        }
                    };
                    match pool.filter(|_| split && row_blocks.len() > 1) {
                        Some(p) => p.install(|| {
                            self.tiles.par_iter_mut().enumerate().for_each(write_tile);
                        }),
                        None => self.tiles.iter_mut().enumerate().for_each(write_tile),
                    }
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
                    w_panel
                } else {
                    // Compute `L_{I,k} = W_{I,k} D_k^{-1}` ONCE in parallel into `l_half`,
                    // then copy into owned tiles `(I, k)` (avoiding duplicate MPFR multiplies).
                    let mut rp = alloc_zeros(2 * m_p * kb, pool);
                    let (l_half, w_half) = rp.split_at_mut(m_p * kb);
                    let dk_ref = &d_k;
                    let w_ref = &w_panel;
                    let scale_l_col = |(c, l_col): (usize, &mut [T])| {
                        let dc = dk_ref[c];
                        let src_col = &w_ref[c * m_p..(c + 1) * m_p];
                        for (d, &w) in l_col.iter_mut().zip(src_col) {
                            *d = w * dc;
                        }
                    };
                    match pool.filter(|_| split && m_p >= 64) {
                        Some(p) => p.install(|| {
                            l_half
                                .par_chunks_exact_mut(m_p)
                                .enumerate()
                                .for_each(scale_l_col);
                        }),
                        None => l_half
                            .chunks_exact_mut(m_p)
                            .enumerate()
                            .for_each(scale_l_col),
                    }
                    for (bi, &br) in row_blocks.iter().enumerate() {
                        let m_i = self.block_len(br);
                        let r0 = row_offs[bi];
                        let dst = self.tile_mut(br, k);
                        for c in 0..kb {
                            dst[c * m_i..(c + 1) * m_i]
                                .copy_from_slice(&l_half[c * m_p + r0..c * m_p + r0 + m_i]);
                        }
                    }
                    w_half.copy_from_slice(&w_panel);
                    rp
                }
            } else {
                alloc_zeros(if homogenous { m_p * kb } else { 2 * m_p * kb }, pool)
            };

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

            // Build `col_panel` (`n_p x kb`, column-major) along `col_comm`.
            // When `pc % pr == 0` (covering 2x2, 2x4, 4x4, 1xN grids), every
            // block `J` with `J % pc == my_c` has the SAME `J % pr == my_c % pr`,
            // so a single source rank `src_r` broadcasts `col_panel` directly
            // with zero `col_by_r`, binary search, or `Allgatherv` unpack.
            let mut col_panel = alloc_zeros(n_p * kb, pool);
            if pc % pr == 0 {
                let src_r = my_c % pr;
                if my_r == src_r {
                    if pr == pc {
                        debug_assert_eq!(n_p, m_p);
                        col_panel.copy_from_slice(row_w_slice);
                    } else {
                        for (ci, &bc) in col_blocks.iter().enumerate() {
                            let bi = row_blocks
                                .binary_search(&bc)
                                .expect("block with bc % pr == src_r must exist in row_blocks");
                            let r0 = row_offs[bi];
                            let c0 = col_offs[ci];
                            let len_j = self.block_len(bc);
                            for c in 0..kb {
                                col_panel[c * n_p + c0..c * n_p + c0 + len_j]
                                    .copy_from_slice(&row_w_slice[c * m_p + r0..c * m_p + r0 + len_j]);
                            }
                        }
                    }
                }
                if pr > 1 {
                    self.grid.col_comm.broadcast(src_r, &mut col_panel);
                }
                if m_p == 0 {
                    continue;
                }
            } else {
                // General grid (`pc % pr != 0`): gather from all `r in 0..pr`.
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
                        my_col_send
                            .extend_from_slice(&row_w_slice[c * m_p + r0..c * m_p + r0 + len_j]);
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
                if m_p == 0 {
                    continue;
                }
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
            }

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

                    ensure_buf_len(&mut strip_a, m_s * kb, pool);
                    ensure_buf_len(&mut strip_b, n_s * kb, pool);
                    let a_sub = &mut strip_a[..m_s * kb];
                    let b_sub = &mut strip_b[..n_s * kb];
                    for c in 0..kb {
                        a_sub[c * m_s..(c + 1) * m_s]
                            .copy_from_slice(&row_l_slice[c * m_p + r_start..c * m_p + m_p]);
                        b_sub[c * n_s..(c + 1) * n_s]
                            .copy_from_slice(&col_panel[c * n_p + c_start..c * n_p + c_start + n_s]);
                    }
                    ensure_buf_len(&mut strip_prod, m_s * n_s, pool);
                    let prod = &mut strip_prod[..m_s * n_s];
                    match pool.filter(|_| split) {
                        Some(p) => p.install(|| {
                            exact_product(
                                (b'N', b'T'),
                                (m_s, n_s, kb),
                                (a_sub, m_s),
                                (b_sub, n_s),
                                prod,
                                ways,
                            );
                        }),
                        None => {
                            exact_product(
                                (b'N', b'T'),
                                (m_s, n_s, kb),
                                (a_sub, m_s),
                                (b_sub, n_s),
                                prod,
                                1,
                            );
                        }
                    }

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
                    let len = kb * cols;
                    if pc.saturating_mul(len).saturating_mul(std::mem::size_of::<T>())
                        <= (512 << 10)
                    {
                        let ranges: Vec<(usize, usize)> =
                            (0..pc).map(|r| (r * len, len)).collect();
                        let mut gathered = vec![T::zero(); pc * len];
                        self.grid
                            .row_comm
                            .gather_slice(&rhs_acc[li], &ranges, &mut gathered);
                        if my_c == diag_c {
                            y_k.copy_from_slice(&gathered[..len]);
                            for r in 1..pc {
                                let part = &gathered[r * len..(r + 1) * len];
                                for (dst, &v) in y_k.iter_mut().zip(part) {
                                    *dst += v;
                                }
                            }
                        }
                    } else {
                        self.grid
                            .row_comm
                            .allreduce_sum_ordered(&rhs_acc[li], &mut y_k, None);
                    }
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
                    let len = kb * cols;
                    if pr.saturating_mul(len).saturating_mul(std::mem::size_of::<T>())
                        <= (512 << 10)
                    {
                        let ranges: Vec<(usize, usize)> =
                            (0..pr).map(|r| (r * len, len)).collect();
                        let mut gathered = vec![T::zero(); pr * len];
                        self.grid
                            .col_comm
                            .gather_slice(&back_acc[lj], &ranges, &mut gathered);
                        if my_r == diag_r {
                            sum_k.copy_from_slice(&gathered[..len]);
                            for r in 1..pr {
                                let part = &gathered[r * len..(r + 1) * len];
                                for (dst, &v) in sum_k.iter_mut().zip(part) {
                                    *dst += v;
                                }
                            }
                        }
                    } else {
                        self.grid
                            .col_comm
                            .allreduce_sum_ordered(&back_acc[lj], &mut sum_k, None);
                    }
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
            choose_block_size(1024, 4_000_000, 140, MAX_ASSEMBLY_SLAB_BYTES),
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

                // Every slab must span a contiguous set of tile columns with
                // compact lower-triangle coverage (no disconnected waves).
                let bc_min = slab.iter().map(|&(_, bc)| bc).min().unwrap();
                let bc_max = slab.iter().map(|&(_, bc)| bc).max().unwrap();
                for bc in bc_min..=bc_max {
                    assert!(
                        slab.iter().any(|&(_, c)| c == bc),
                        "slab skipped tile column {bc} inside [{bc_min}..={bc_max}]"
                    );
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

    #[test]
    fn batched_slab_assembly_matches_per_leaf_exact_mpfr() {
        type T = sdpx_arithmetic::Bits256;

        let n = 40usize;
        let nb = 16usize;
        let blen = |b: usize| nb.min(n - b * nb);

        // Build 4 leaves with distinct coupled subsets, positive/negative/zero
        // `dinv`, and wide exponent spread (~2^±180) spanning multiple buckets.
        let make_leaf = |seed: usize, g: usize, coupled: Vec<usize>, mode: usize| -> Leaf<T> {
            let mut factor = super::super::DenseLeaf::<T>::empty(g, 8);
            factor.dinv = (0..g)
                .map(|k| {
                    if mode == 3 && k == 0 {
                        return T::zero();
                    }
                    let exp = match (mode, k % 3) {
                        (0, 0) => 120,
                        (0, 1) => 0,
                        (0, _) => -120,
                        (1, _) => -180 + (k as i64) * 3,
                        (2, 0) => 170,
                        (2, _) => -170,
                        _ => (k as i64) * 40 - 80,
                    };
                    let mag = T::from_f64(1.0 + ((seed * 7 + k * 5) % 13) as f64 * 0.1)
                        .unwrap()
                        .scale_pow2(exp);
                    let neg = match mode {
                        0 => false,
                        1 => true,
                        _ => (k + seed) % 2 == 1,
                    };
                    if neg { -mag } else { mag }
                })
                .collect();
            let mut y = vec![T::zero(); g * coupled.len()];
            for (c, &col_id) in coupled.iter().enumerate() {
                // Inject a 64-bit row-vs-col scale asymmetry on mode 3 so
                // exact `scale_pow2` row balancing (`half_diff != 0`) is exercised.
                let asym = if mode == 3 && col_id >= 16 { 64i64 } else { 0i64 };
                for k in 0..g {
                    let v = (((seed * 19 + col_id * 11 + k * 7 + 3) % 23) as f64 - 11.0) * 0.25;
                    y[c * g + k] = T::from_f64(v).unwrap().scale_pow2(asym);
                }
            }
            Leaf {
                ids: (0..g).collect(),
                signs: vec![1; g],
                coupling_start: 0,
                coupled,
                col_pos: Vec::new(),
                h: Vec::new(),
                b: Vec::new(),
                factor,
                y,
                w: Vec::new(),
                v: Vec::new(),
                batch_w: Vec::new(),
                batch_v: Vec::new(),
                product: Vec::new(),
            }
        };

        let all_cols: Vec<usize> = (0..n).collect();
        let even_cols: Vec<usize> = (0..n).filter(|c| c % 2 == 0).collect();
        let high_cols: Vec<usize> = (8..n).collect();

        let mut slab_scratch: SlabScratch<T> = SlabScratch::default();
        // Test 3 cases (reusing one SlabScratch across all slabs):
        // 1) Diagonal all-positive slab (`diag_same = true`, `all_pos`),
        // 2) Diagonal all-negative slab (`diag_same = true`, `all_neg`),
        // 3) Mixed-sign & off-diagonal slab with asymmetric row/col scales (`diag_same = false`).
        for &(case, row_lo, row_hi, col_lo, col_hi, ref tiles_per_dest) in &[
            (0usize, 0usize, 32usize, 0usize, 32usize, vec![vec![(0, 0), (1, 0)], vec![(1, 1)]]),
            (1usize, 0usize, 32usize, 0usize, 32usize, vec![vec![(0, 0)], vec![(1, 0), (1, 1)]]),
            (2usize, 16usize, 40usize, 0usize, 32usize, vec![vec![(1, 0), (2, 0)], vec![(1, 1), (2, 1)]]),
        ] {
            let leaves = match case {
                0 => vec![
                    make_leaf(1, 10, all_cols.clone(), 0),
                    make_leaf(2, 8, even_cols.clone(), 0),
                ],
                1 => vec![
                    make_leaf(3, 9, all_cols.clone(), 1),
                    make_leaf(4, 7, high_cols.clone(), 1),
                ],
                _ => vec![
                    make_leaf(5, 10, all_cols.clone(), 2),
                    make_leaf(6, 9, even_cols.clone(), 3),
                    make_leaf(7, 8, high_cols.clone(), 0),
                ],
            };
            let mut batched = Vec::new();
            for (l_idx, leaf) in leaves.iter().enumerate() {
                if let Some((ra0, ra1, cb0, cb1)) = tile_coupled_range(
                    &leaf.coupled,
                    row_lo,
                    row_hi - row_lo,
                    col_lo,
                    col_hi - col_lo,
                ) {
                    batched.push((l_idx, ra0, ra1, cb0, cb1));
                }
            }
            let total_elems: usize = tiles_per_dest
                .iter()
                .flatten()
                .map(|&(br, bc)| blen(br) * blen(bc))
                .sum();
            let nt = n.div_ceil(nb);
            let leaf_meta: Vec<Option<LeafSlabMeta<T>>> = leaves
                .iter()
                .map(|l| Some(LeafSlabMeta::build(l, nb, nt)))
                .collect();
            let mut got = vec![T::zero(); total_elems];
            accumulate_batched_leaves_on_slab(
                &leaves,
                Some(&leaf_meta),
                &batched,
                row_lo,
                row_hi,
                col_lo,
                col_hi,
                nb,
                n,
                tiles_per_dest,
                &mut got,
                None,
                1,
                &mut slab_scratch,
            );
            let mut got_nometa = vec![T::zero(); total_elems];
            accumulate_batched_leaves_on_slab(
                &leaves,
                None,
                &batched,
                row_lo,
                row_hi,
                col_lo,
                col_hi,
                nb,
                n,
                tiles_per_dest,
                &mut got_nometa,
                None,
                1,
                &mut slab_scratch,
            );
            assert_eq!(
                got, got_nometa,
                "precomputed LeafSlabMeta path diverged from direct scan on case {case}"
            );

            // Exact per-leaf reference: `tile[lr, lc] = -Σ_l Σ_k y[k, r] * dinv[k] * y[k, c]`.
            let mut expected = vec![T::zero(); total_elems];
            let mut off = 0usize;
            for tiles in tiles_per_dest {
                for &(br, bc) in tiles {
                    let m_i = blen(br);
                    let n_j = blen(bc);
                    let r0 = br * nb;
                    let c0 = bc * nb;
                    let dst = &mut expected[off..off + m_i * n_j];
                    for lc in 0..n_j {
                        let c_glob = c0 + lc;
                        let r_from = if br == bc { lc } else { 0 };
                        for lr in r_from..m_i {
                            let r_glob = r0 + lr;
                            let mut sum = T::zero();
                            for leaf in &leaves {
                                let Ok(ri) = leaf.coupled.binary_search(&r_glob) else {
                                    continue;
                                };
                                let Ok(ci) = leaf.coupled.binary_search(&c_glob) else {
                                    continue;
                                };
                                let g = leaf.ids.len();
                                for k in 0..g {
                                    sum += leaf.y[ri * g + k]
                                        * leaf.factor.dinv[k]
                                        * leaf.y[ci * g + k];
                                }
                            }
                            dst[lc * m_i + lr] = -sum;
                        }
                    }
                    off += m_i * n_j;
                }
            }

            let one = T::from_f64(1.0).unwrap();
            let mut max_rel = 0.0f64;
            for (g_v, e_v) in got.iter().zip(&expected) {
                let diff = (*g_v - *e_v).abs();
                let denom = e_v.abs().max(one);
                let rel = (diff / denom).to_f64().unwrap();
                max_rel = max_rel.max(rel);
            }
            assert!(
                max_rel < 1e-65,
                "batched slab mismatch on case {case}: max_rel={max_rel:e}"
            );
        }
    }

}
