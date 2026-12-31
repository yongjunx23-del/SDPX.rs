#![allow(non_snake_case)]
//! Multi-leaf arrow LDLᵀ solver for quasidefinite KKT systems whose
//! positive-sign variables split into independent dense leaves, possibly
//! after moving shared positive vertices to the negative variables' border:
//!
//! K = [diag(H_i)  B_i;  B_iᵀ  C],   H_i ≻ 0,   C of mixed signs.
//!
//! Compared to the general sparse QDLDL this trades fill-reducing orderings
//! for dense leaf factorizations that parallelize trivially and reuse the
//! same coupling transforms across refactorizations.  Eligibility is decided
//! once from the structure (stored zeros count as edges); refactor failures
//! delegate to a lazily constructed QDLDL fallback. Local SOC and scalar-bound
//! leaves also admit mixed signs, with explicit signs for the retained border.
use crate::algebra::*;
use crate::solver::core::CoreSettings;
use crate::solver::kkt::direct::DirectLDLSolver;
use crate::solver::kkt::{HasLinearSolverInfo, LinearSolverInfo};
use rayon::prelude::*;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};

mod dense_leaf;
mod dist_border;
mod leaf;
pub(super) mod staircase;
mod local_cones;
mod separator;

use dense_leaf::*;
use leaf::*;

/// Dense working-set cap of the local arrow structures, and the size up to
/// which generic leaves are always admitted. Beyond it a generic arrow must
/// stay within `ARROW_KKT_FACTOR` times the stored KKT or its sparse LDL
/// factor (QDLDL's AMD fill, when the caller supplies it), whichever is
/// larger, so sparse structure is never densified without bound; a dense
/// border coupling (as in sampled bootstrap problems) fills QDLDL's factor
/// just as much.
const ARROW_MAX_BYTES: u128 = 512 * 1024 * 1024;
const ARROW_KKT_FACTOR: u128 = 8;
/// Smallest single dense leaf admitted to the arrow backend.
const SINGLE_LEAF_MIN: usize = 16;
/// Shared by the separator cost, factor choice and scalar Schur update.
fn dense_scalar_panel(k: usize, t: usize, links: u128) -> bool {
    t > 0 && k > 1 && 2 * links >= k as u128 * t as u128
}

/// Trailing columns below which a split factor step runs serially.
const SPLIT_FACTOR_MIN: usize = 32;
/// Pivots per panel of the split leaf factor (one join per panel).
const FACTOR_PANEL: usize = 8;
/// Wide-type leaves from this order factor recursively
/// ([`DenseLeaf::factor_rec`]); blocks up to `rec_base::<T>()` take exact dots.
/// Precision-aware cutoffs: at <= 256 bits keep the measured 256/128 crossover
/// (so 128-bit `[m, 2m]` ORE leaves and 256-bit `n = 120` leaves stay on
/// parallel exact dots without 3-level micro-GEMM recursion); at >= 512 bits
/// RNS-BLAS wins earlier. At 1024 bits, start the rank updates at
/// order 64 and use smaller diagonal dot blocks for multi-RHS sweeps.
#[cfg(test)]
const REC_FACTOR_MIN: usize = 256;
#[inline]
pub(super) fn rec_factor_min<T: FloatT>() -> usize {
    if T::precision_bits() >= 1024 {
        64
    } else if T::precision_bits() >= 512 {
        160
    } else {
        256
    }
}
#[inline]
pub(super) fn y_panel_min<T: FloatT>() -> usize {
    if T::precision_bits() >= 512 {
        48
    } else {
        64
    }
}
#[inline]
pub(super) fn rec_base<T: FloatT>() -> usize {
    if T::precision_bits() >= 512 {
        64
    } else {
        128
    }
}
/// Y columns per panel of a split wide leaf's blocked forward solve
/// ([`DenseLeaf::forward_panel_rows`]). Panels run in turn with the pool in
/// their products: 64-column panels as concurrent serial items each encoded
/// the same factor blocks (+21 GiB peak at 113 sites; at 545 sites an
/// allocation failed at 195 GB RSS).
const Y_PANEL: usize = 1024;
/// Estimated workspace of one batch of exact leaf contributions.
const BATCH_WORK_BYTES: usize = 4 << 30;
/// Per-step factor tasks are small: split a leaf factor only with at least
/// this many threads per leaf (at ~2 per leaf it measured slower), and the
/// border factor only from this dimension.
const SPLIT_FACTOR_THREADS_PER_LEAF: usize = 4;
const SPLIT_BORDER_FACTOR_MIN: usize = 64;
/// Row block of the split trunk sweeps.
const FORWARD_BLOCK: usize = 32;
/// Columns per exact-dot Y solve of a packed leaf: each staged row of L is
/// read once per block (BFSS L13 t5: a 234 MB L once per column of 13155).
const Y_BLOCK: usize = 16;
/// Leaf sweeps split with smaller blocks: Λ27 leaves of order 88-113 on
/// ranks with two leaves and 16 workers ran their sweeps serially.
const LEAF_BLOCK: usize = 16;
// Backward sweeps use a per-factor row block (`DenseLeaf::back`): row `i`
// applies its terms `k > i` block by block from the bottom (`[n-B, n)`,
// `[n-2B, n-B)`, ...), ascending within a block. That is the only order a
// pooled sweep can follow, so a factor's serial, batched and pooled sweeps
// give the same bits. Leaves use `LEAF_BLOCK`; the trunk keeps
// `FORWARD_BLOCK`, halving its pooled phases (Λ27 at 64 threads: 16-row
// trunk blocks cost +1.5% per iteration).
const LEAF_SPLIT_MIN: usize = 4 * LEAF_BLOCK;

/// The split thresholds above were measured on MPFR leaves. A binary64 FMA
/// costs about two orders less while a pooled join still costs tens of
/// microseconds, so binary64 splits sweeps (and row passes) from `scale`
/// times the order: 16 for sweeps, 8 for factor panels. theta1's single
/// 104-row leaf swept 6x and factored 2x slower split at 8 threads.
fn f64_scaled<T: FloatT>(order: usize, scale: usize) -> usize {
    if !T::IS_MPFR {
        order * scale
    } else {
        order
    }
}

/// Visit each structural coupling as (leaf owner, global border id).
/// Either endpoint can be the row, including two positive variables.
fn for_each_coupling<T: FloatT>(
    k: &CscMatrix<T>,
    owner: &[usize],
    mut visit: impl FnMut(usize, usize),
) {
    // In an upper triangle no column before the first change of side
    // can contain a leaf-to-border edge.
    let prefix = owner
        .iter()
        .take_while(|&&g| (g == usize::MAX) == (owner[0] == usize::MAX))
        .count();
    for j in prefix..k.n {
        for &i in &k.rowval[k.colptr[j]..k.colptr[j + 1]] {
            match (owner[i], owner[j]) {
                (x, usize::MAX) if x != usize::MAX => visit(x, j),
                (usize::MAX, y) if y != usize::MAX => visit(y, i),
                _ => {}
            }
        }
    }
}

fn group_couples<T: FloatT>(
    k: &CscMatrix<T>,
    owner: &[usize],
    local: &[usize],
    groups: usize,
    t: usize,
) -> Vec<Vec<bool>> {
    let mut couples = vec![vec![false; t]; groups];
    for_each_coupling(k, owner, |g, id| couples[g][local[id]] = true);
    couples
}

pub(super) struct Plan {
    groups: Vec<Vec<usize>>,
    trunk: Vec<usize>,
    // Three times the modeled work, preserving thirds exactly for comparison.
    pub(super) work3: u128,
}

impl Plan {
    pub(super) fn beats_dense(&self, n: usize) -> bool {
        // g³/3 + g²t + gt² + t³/3 = (g + t)³/3.
        self.groups.len() >= 2 && 5 * self.work3 < 3 * (n as u128).pow(3)
    }
}

/// Solve `-S x = -b` in place where `-S = D^{-1} R^T R D^{-1}`, `D = diag(2^{-exps})`,
/// so `x = D R^{-1} R^{-T} D (-b)`. `buf` is stored row-major `t × cols`.
fn solve_neg_spd_tile_border<T: FloatT>(
    exps: &[i64],
    r_upper: &[T],
    t: usize,
    buf: &mut [T],
    cols: usize,
) {
    if t == 0 || cols == 0 {
        return;
    }
    if cols == 1 {
        for j in 0..t {
            buf[j] = (-buf[j]).scale_pow2(-exps[j]);
        }
        // Forward solve R^T z = v
        for j in 0..t {
            let mut s = buf[j];
            if j > 0 {
                s -= T::dot_slices(&r_upper[j * t..j * t + j], &buf[..j]);
            }
            buf[j] = s / r_upper[j + j * t];
        }
        // Backward solve R y = z
        for j in (0..t).rev() {
            let xj = buf[j] / r_upper[j + j * t];
            buf[j] = xj;
            for i in 0..j {
                buf[i] -= r_upper[i + j * t] * xj;
            }
        }
        for j in 0..t {
            buf[j] = buf[j].scale_pow2(-exps[j]);
        }
        return;
    }
    // Multi-RHS row-major `buf[row * cols + c]`: solve each column independently.
    let mut col_vec = vec![T::zero(); t];
    for c in 0..cols {
        for j in 0..t {
            col_vec[j] = buf[j * cols + c];
        }
        solve_neg_spd_tile_border(exps, r_upper, t, &mut col_vec, 1);
        for j in 0..t {
            buf[j * cols + c] = col_vec[j];
        }
    }
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

pub struct ArrowLDLSolver<T: FloatT> {
    // Only the fixed sparse pattern is global. Local structures keep their
    // entries in leaf H/B and border C; generic arrows read theirs from the
    // KKT passed to `refactor` (the caller's synchronized operator).
    colptr: Vec<usize>,
    rowval: Vec<usize>,
    nnz_a: usize,
    signs: Vec<i8>,
    settings: CoreSettings<T>,
    n: usize,
    trunk: Vec<usize>,
    owner: Vec<usize>,
    local: Vec<usize>,
    leaves: Vec<Leaf<T>>,
    c: Vec<T>,
    // The border Schur complement is assembled in `tf.l` and factored there.
    tf: DenseLeaf<T>,
    tx: Vec<T>,
    batch_tx: Vec<T>,
    // Dense scalar leaves reuse the exact Gram input for every border RHS.
    scalar_y: Vec<T>,
    pool: Option<Arc<rayon::ThreadPool>>,
    regularize_count: usize,
    fallback: Option<Box<super::qdldl::QDLDLDirectLDLSolver<T>>>,
    // the caller's ordering for the fallback (None: QDLDL's own AMD)
    fallback_perm: Option<Vec<usize>>,
    // When true, factors -K instead of K.
    negated: bool,
    use_arrow: bool,
    local_cones: bool,
    // Local leaves grouped by equal border columns, in leaf order.
    classes: Vec<CouplingClass>,
    border_signs: Vec<i8>,
    cone_panels: Option<local_cones::ConePanels<T>>,
    ranks: Option<LeafRanks>,
    /// MPI world used for distributed border factorization even when leaves
    /// are local/scalar (e.g. dual S-matrix SOCP/arrow problems).
    border_world: Option<crate::mpi::World>,
    /// Running upper triangle for MPI border assembly.
    border: Vec<T>,
    /// True 2D block-cyclic distributed border for large multi-rank MPFR arrows
    /// (`t >= DIST2D_MIN`, `P >= 2`). `None` on single-node (`P == 1`) so the
    /// contiguous `DenseLeaf` path has zero overhead.
    dist_border: Option<dist_border::DistBorder2D<T>>,
    /// True iff the current iteration's border factor lives in `dist_border`
    /// (false when a rare pivot rejection fell back to `self.tf` exact-dot recovery).
    dist_factor_active: bool,
    /// Optional residue-resident `Q -> TileCholesky` border factor `(exponents, R_upper)`
    /// for single-rank pure-negative SPD borders (`-S = D^{-1} R^T R D^{-1}`).
    tile_border: Option<(Vec<i64>, Vec<T>)>,
    /// One plan per index map so large `update_values` calls route leaf
    /// entries in parallel without rebuilding the column map every iteration.
    value_plans: Vec<ValuePlan>,
}

/// Entries from which `update_values` routes through a [`ValuePlan`].
const VALUE_PLAN_MIN: usize = 1 << 15;
/// Cached plans beyond which the cache restarts (the KKT has a few fixed maps).
const VALUE_PLANS_MAX: usize = 64;

/// The routing of one `update_values` index map. The KKT maps are fixed, so
/// the column search and owner lookup run once; leaf entries are then written
/// per leaf in parallel, and trunk entries (`rest`, positions in `index`)
/// keep the serial route. Every entry gets the same value as in the serial
/// route.
struct ValuePlan {
    index: Vec<usize>,
    leaves: Vec<Vec<(u32, LeafSlot)>>,
    rest: Vec<usize>,
}

#[derive(Clone, Copy)]
enum LeafSlot {
    /// `h[.0]`, mirrored to `h[.1]`.
    H(u32, u32),
    /// `raw_coupling(row, col)`.
    Coupling(u32, u32),
}

/// The column of CSC `position`, searched from column `j`. Index maps are
/// mostly increasing: step forward a few columns before falling back to a
/// binary search.
fn column_of(colptr: &[usize], mut j: usize, position: usize) -> usize {
    if position < colptr[j] || position >= colptr[j + 1] {
        let mut steps = 0;
        while position >= colptr[j + 1] && steps < 4 && j + 2 < colptr.len() {
            j += 1;
            steps += 1;
        }
        if position < colptr[j] || position >= colptr[j + 1] {
            j = colptr.partition_point(|&p| p <= position) - 1;
        }
    }
    j
}

impl<T: FloatT> ArrowLDLSolver<T> {
    /// Eligibility is structural only. A positive separator may join the
    /// negative border. Returns `None` when the shape is not exploitable, so the
    /// caller transparently keeps QDLDL. `ldl_nnz` is the sparse LDL factor
    /// size of `k` (0 when unknown); see [`ARROW_MAX_BYTES`].
    #[cfg(test)]
    pub fn try_new(
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        ldl_nnz: usize,
    ) -> Option<Self> {
        let plan = Self::plan(k, signs, ldl_nnz, &mut None)?;
        Some(Self::from_plan(k, signs.to_vec(), settings, plan, None))
    }

    pub(super) fn from_plan(
        k: &CscMatrix<T>,
        signs: Vec<i8>,
        settings: &CoreSettings<T>,
        plan: Plan,
        perm: Option<Vec<usize>>,
    ) -> Self {
        if crate::receipt::profile_requested() {
            let pos = plan.trunk.iter().filter(|&&i| signs[i] > 0).count();
            eprintln!(
                "ARROW_SELECTED leaves={} border={} pos_border={pos} work3={}",
                plan.groups.len(),
                plan.trunk.len(),
                plan.work3
            );
        }
        let mut solver = Self::from_groups(k, signs, settings, plan.groups, plan.trunk, false);
        solver.fallback_perm = perm;
        solver
    }

    /// Dense values of leaves of sizes `leaves` and a `t`-wide border (per
    /// leaf h and L, b and y, solve vectors; the border's C and factor, plus
    /// the exact-dots retry's rows), and whether they [`Self::fits`].
    fn storage(
        k: &CscMatrix<T>,
        leaves: impl IntoIterator<Item = usize>,
        t: usize,
        ldl_nnz: usize,
    ) -> (u128, bool) {
        let t = t as u128;
        let cells = leaves
            .into_iter()
            .map(|g| 2 * (g as u128).pow(2) + 2 * g as u128 * t + 8 * g as u128)
            .sum::<u128>()
            + 3 * t * t
            + 8 * k.n as u128;
        (cells, Self::fits(k, cells, ldl_nnz))
    }

    /// Whether the bytes of `cells` dense values fit [`ARROW_MAX_BYTES`] or
    /// `ARROW_KKT_FACTOR` times the larger of the stored KKT and `ldl_nnz`.
    fn fits(k: &CscMatrix<T>, cells: u128, ldl_nnz: usize) -> bool {
        let size = std::mem::size_of::<T>() as u128;
        cells * size <= ARROW_MAX_BYTES.max(ARROW_KKT_FACTOR * k.nnz().max(ldl_nnz) as u128 * size)
    }

    /// A single leaf pays only as a large dense block (an owner rank holding
    /// one sampled PSD block): the dense, pool-parallel leaf factor then
    /// replaces scalar sparse LDL. `positive_entries`: its stored upper
    /// entries.
    fn dense_leaf(g: usize, positive_entries: usize) -> bool {
        g >= SINGLE_LEAF_MIN && 2 * positive_entries >= g * (g + 1) / 2
    }

    /// [`Self::try_new`]'s leaves, border and dense work estimate.
    pub(super) fn plan(
        k: &CscMatrix<T>,
        signs: &[i8],
        ldl_nnz: usize,
        amd: &mut Option<super::AmdOrdering>,
    ) -> Option<Plan> {
        let n = k.n;
        debug_assert!(k.m == n && signs.len() == n && signs.iter().all(|&s| s == 1 || s == -1));
        if n == 0 {
            return None;
        }
        let mut parent: Vec<usize> = (0..n).collect();
        // The KKT is canonical upper CSC. A homogeneous prefix with the
        // maximum entry count is one clique, including stored zeros.
        let prefix = signs.iter().take_while(|&&s| s == signs[0]).count();
        let mut positive_entries = vec![0usize; n];
        let start = if signs[0] < 0 {
            prefix
        } else if k.colptr[prefix] as u128 == prefix as u128 * (prefix as u128 + 1) / 2 {
            parent[..prefix].fill(0);
            positive_entries[0] = k.colptr[prefix];
            prefix
        } else {
            0
        };
        for j in start..n {
            if signs[j] < 0 {
                continue;
            }
            for q in k.colptr[j]..k.colptr[j + 1] {
                let i = k.rowval[q];
                if signs[i] > 0 {
                    positive_entries[j] += 1;
                    let a = find(&mut parent, i);
                    let b = find(&mut parent, j);
                    parent[a] = b;
                }
            }
        }
        let mut components: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        let mut trunk = Vec::new();
        for (i, &s) in signs.iter().enumerate() {
            if s < 0 {
                trunk.push(i);
            } else {
                let r = find(&mut parent, i);
                components.entry(r).or_default().push(i);
            }
        }
        let mut groups: Vec<Vec<usize>> = components.into_values().collect();
        groups.sort_by_key(|g| g[0]);
        separator::choose(k, groups, trunk, &positive_entries, ldl_nnz, amd)
    }

    /// The arrow of −K: dense negative-sign blocks (cone Hessians retained
    /// in the KKT, such as operator relative entropy rows) become leaves and
    /// the primal variables the border. LDLᵀ of −K is that of K with D
    /// negated, so values and right-hand sides change sign exactly. A failed
    /// factor falls back to QDLDL in `perm` (the caller's ordering of K).
    #[cfg(test)]
    pub fn try_negated(
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        perm: Option<Vec<usize>>,
        ldl_nnz: usize,
    ) -> Option<Self> {
        // A generic arrow reads only the pattern here: refactors negate.
        let signs: Vec<i8> = signs.iter().map(|&s| -s).collect();
        let plan = Self::plan(k, &signs, ldl_nnz, &mut None)?;
        Some(Self::from_plan(k, signs, settings, plan, perm).into_negated())
    }

    pub(super) fn into_negated(mut self) -> Self {
        self.negated = true;
        self
    }

    /// One dense leaf of every positive-sign variable, the negative-sign
    /// ones as border, when the serial sparse factor would cost more than the
    /// dense one spread over the pool (`super::dense_factor`): the pooled
    /// dense kernels then replace serial sparse LDL (Ising 85-site condensed
    /// KKT at 128 bits: QDLDL took about 30 minutes per factorization on
    /// 3–5 busy cores of 128). Same element cap as `dense_block`; like a
    /// natural single leaf, the positive block must be half dense (a sparse
    /// one, such as an LP's zero P, would pivot on exact zeros: MPFR has no
    /// static shift) and the dense storage must stay within the arrow bound
    /// for QDLDL's factor size. Without a border the matrix is definite, so
    /// any order pivots on positive values and density does not matter
    /// (dE3's condensed Schur is 26% dense).
    pub fn try_dense(
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        amd: &mut Option<super::AmdOrdering>,
    ) -> Option<Self> {
        let (leaf, trunk): (Vec<usize>, Vec<usize>) = (0..k.n).partition(|&i| signs[i] > 0);
        let (g, t) = (leaf.len(), trunk.len());
        if g < 128 || (g * g + g * t + t * t) as u128 > 256 * 1024 * 1024 {
            return None;
        }
        let positive_entries = (0..k.n)
            .flat_map(|j| (k.colptr[j]..k.colptr[j + 1]).map(move |q| (k.rowval[q], j)))
            .filter(|&(i, j)| signs[i] > 0 && signs[j] > 0)
            .count();
        if !(t == 0 || Self::dense_leaf(g, positive_entries))
            || !super::dense_factor(k, settings, amd, true)
        {
            return None;
        }
        let lnz = amd.as_ref().map_or(0, |o| o.2.lnz);
        if !Self::storage(k, [g], t, lnz).1 {
            return None;
        }
        let mut solver = Self::from_groups(k, signs.to_vec(), settings, vec![leaf], trunk, false);
        solver.fallback_perm = amd.as_ref().map(|o| o.0.clone());
        Some(solver)
    }

    /// The trunk of the elimination tree in QDLDL's ordering `amd` as border
    /// and the subtrees beneath it as leaves. Serial QDLDL replays every leaf
    /// update of a trunk row, so a short trunk over many small subtrees keeps
    /// it on one thread: a condensed SOC/orthant Schur with a few dense
    /// coefficient columns (fixed-a exchange at 128 bits: 22 trunk columns over
    /// 7682 singleton leaves). Admitted when the dense work estimate spread
    /// over the workers is at most half the sparse factor's; a failed factor
    /// falls back to QDLDL in the same ordering.
    pub fn try_etree(
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        amd: &mut Option<super::AmdOrdering>,
    ) -> Option<Self> {
        let (perm, iperm, info) = amd.as_ref()?;
        let workers = super::factor_workers(settings.max_threads as usize);
        if workers < 2 {
            return None;
        }
        let (p, _) = crate::qdldl::permute_symmetric(k, iperm);
        let in_trunk = crate::qdldl::etree_trunk(&crate::qdldl::etree(k.n, &p.colptr, &p.rowval));
        if !in_trunk.contains(&true) {
            return None;
        }
        let mut pseudo = signs.to_vec();
        for (j, _) in in_trunk.iter().enumerate().filter(|(_, &t)| t) {
            pseudo[perm[j]] = -1;
        }
        // Preserve the historical etree threshold in AMD pair units.
        // The plan stores three times the work, including fractional thirds.
        let sparse = info.n_div as u128 + info.n_mult_subs_ldl as u128;
        let plan = Self::plan(k, &pseudo, info.lnz, amd)?;
        let admitted = 2 * plan.work3 <= 3 * sparse * workers as u128;
        if crate::receipt::profile_requested() {
            let work = plan.work3 as f64 / 3.;
            eprintln!(
                "ETREE_ARROW n={} trunk={} leaves={} work={work} sparse_flops={sparse:.3e} workers={workers} admitted={admitted}",
                k.n,
                plan.trunk.len(),
                plan.groups.len()
            );
        }
        if !admitted {
            return None;
        }
        Some(Self::from_plan(
            k,
            signs.to_vec(),
            settings,
            plan,
            Some(amd.as_ref()?.0.clone()),
        ))
    }

    fn from_groups(
        k: &CscMatrix<T>,
        signs: Vec<i8>,
        settings: &CoreSettings<T>,
        groups: Vec<Vec<usize>>,
        trunk: Vec<usize>,
        local_cones: bool,
    ) -> Self {
        let (n, t) = (k.n, trunk.len());
        // Local structures keep a sign/degree order and store both triangles.
        // Generic structures load upper CSC directly into the upper border.
        debug_assert!(local_cones || trunk.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(local_cones || groups.iter().all(|g| g.windows(2).all(|w| w[0] < w[1])));
        let mut owner = vec![usize::MAX; n];
        let mut local = vec![0usize; n];
        for (gi, g) in groups.iter().enumerate() {
            for (li, &id) in g.iter().enumerate() {
                owner[id] = gi;
                local[id] = li;
            }
        }
        for (i, &id) in trunk.iter().enumerate() {
            local[id] = i;
        }
        // Local cone leaves: their sorted border columns, and the first leaf
        // position with a border coupling (the suffix starts there).
        let mut links = if local_cones {
            let mut links: Vec<(Vec<usize>, usize)> =
                groups.iter().map(|g| (Vec::new(), g.len())).collect();
            for j in 0..n {
                for q in k.colptr[j]..k.colptr[j + 1] {
                    let i = k.rowval[q];
                    let (inner, outer) = match (owner[i], owner[j]) {
                        (x, usize::MAX) if x != usize::MAX => (i, j),
                        (usize::MAX, y) if y != usize::MAX => (j, i),
                        _ => continue,
                    };
                    let link = &mut links[owner[inner]];
                    link.0.push(local[outer]);
                    link.1 = link.1.min(local[inner]);
                }
            }
            for link in &mut links {
                link.0.sort_unstable();
                link.0.dedup();
            }
            links
        } else {
            Vec::new()
        };
        // Generic leaves keep B and Y over their coupled border columns only.
        let couples = if !local_cones {
            group_couples(k, &owner, &local, groups.len(), t)
        } else {
            Vec::new()
        };
        let lazy_mpi = !local_cones && crate::mpi::World::get().is_some_and(|w| w.size() > 1);
        let leaves: Vec<Leaf<T>> = groups
            .into_iter()
            .enumerate()
            .map(|(gi, g)| {
                let mut leaf = if lazy_mpi {
                    // Under multi-rank MPI, defer factor.l and y allocation until
                    // `set_world` / first refactor so remote leaves never spike peak RSS.
                    Leaf::new_lazy(g)
                } else {
                    Leaf::new(g)
                };
                if local_cones {
                    leaf.h = vec![T::zero(); leaf.ids.len().pow(2)];
                    let width = leaf.ids.len() - links[gi].1;
                    leaf.coupling_start = leaf.ids.len() - width;
                    leaf.signs = leaf.ids.iter().map(|&i| signs[i]).collect();
                    // The suffix's first row stays raw in Y; B keeps the rest.
                    let columns = std::mem::take(&mut links[gi].0);
                    let q = if width == 0 { 0 } else { columns.len() };
                    leaf.b.resize(width.saturating_sub(1) * q, T::zero());
                    leaf.y.resize(width * q, T::zero());
                    // MPFR forms Z = D⁻¹Y inside the exact Schur
                    // product, binary64 in its class panels.
                    leaf.coupled = columns;
                    leaf.coupled.truncate(q);
                    leaf.col_pos = vec![u32::MAX; t];
                    for (p, &c) in leaf.coupled.iter().enumerate() {
                        leaf.col_pos[c] = p as u32;
                    }
                } else {
                    leaf.signs = vec![1];
                    leaf.coupled = (0..t).filter(|&j| couples[gi][j]).collect();
                    leaf.col_pos = vec![u32::MAX; t];
                    for (p, &c) in leaf.coupled.iter().enumerate() {
                        leaf.col_pos[c] = p as u32;
                    }
                    if !lazy_mpi {
                        leaf.y = vec![T::zero(); leaf.ids.len() * leaf.coupled.len()];
                    }
                }
                leaf
            })
            .collect();
        // Local leaves with equal border columns form one coupling class.
        let mut classes: Vec<CouplingClass> = Vec::new();
        if local_cones {
            let mut index: std::collections::HashMap<&[usize], usize> =
                std::collections::HashMap::new();
            for (l, leaf) in leaves.iter().enumerate() {
                if leaf.coupled.is_empty() {
                    continue;
                }
                let class = *index.entry(&leaf.coupled[..]).or_insert_with(|| {
                    let mut position = vec![usize::MAX; t];
                    for (p, &j) in leaf.coupled.iter().enumerate() {
                        position[j] = p;
                    }
                    classes.push(CouplingClass {
                        position,
                        leaves: Vec::new(),
                    });
                    classes.len() - 1
                });
                classes[class].leaves.push(l);
            }
        }
        let cone_panels =
            (local_cones && !T::IS_MPFR).then(|| local_cones::ConePanels::new(&classes, &leaves));
        let mut solver = Self {
            colptr: if local_cones {
                k.colptr.clone()
            } else {
                Vec::new()
            },
            rowval: if local_cones {
                k.rowval.clone()
            } else {
                Vec::new()
            },
            nnz_a: k.rowval.len(),
            border_signs: trunk.iter().map(|&i| signs[i]).collect(),
            signs,
            settings: settings.clone(),
            n,
            trunk,
            owner,
            local,
            leaves,
            c: if local_cones {
                vec![T::zero(); t * t]
            } else {
                Vec::new()
            },
            tf: if !local_cones
                && T::IS_MPFR
                && crate::mpi::World::get().is_some_and(|w| dist_border::qualifies_for::<T>(t, w.size()))
            {
                DenseLeaf::empty(t, FORWARD_BLOCK)
            } else {
                DenseLeaf::new(t, FORWARD_BLOCK)
            },
            tx: vec![T::zero(); t],
            batch_tx: Vec::new(),
            scalar_y: Vec::new(),
            pool: None,
            regularize_count: 0,
            fallback: None,
            fallback_perm: None,
            negated: false,
            use_arrow: false,
            local_cones,
            classes,
            cone_panels,
            ranks: None,
            border_world: None,
            border: Vec::new(),
            dist_border: None,
            dist_factor_active: false,
            tile_border: None,
            value_plans: Vec::new(),
        };
        if local_cones {
            solver.update_entries(0..k.nzval.len(), |q, value| *value = k.nzval[q]);
        }
        solver
    }

    /// Route sparse-position updates directly to the owned numeric blocks.
    /// Sorted runs reuse their current column; arbitrary/repeated positions
    /// retain the update order and locate a new column only when needed.
    fn update_entries<I, F>(&mut self, positions: I, mut update: F)
    where
        I: IntoIterator<Item = usize>,
        F: FnMut(usize, &mut T),
    {
        let mut j = 0;
        let t = self.trunk.len();
        for (q, position) in positions.into_iter().enumerate() {
            j = column_of(&self.colptr, j, position);
            let i = self.rowval[position];
            let (li, lj) = (self.local[i], self.local[j]);
            match (self.owner[i], self.owner[j]) {
                (x, y) if x == usize::MAX && y == usize::MAX => {
                    update(q, &mut self.c[li + lj * t]);
                    self.c[lj + li * t] = self.c[li + lj * t];
                }
                (x, y) if x != usize::MAX && y != usize::MAX => {
                    debug_assert_eq!(x, y);
                    let leaf = &mut self.leaves[x];
                    let g = leaf.ids.len();
                    update(q, &mut leaf.h[li + lj * g]);
                    leaf.h[lj + li * g] = leaf.h[li + lj * g];
                }
                (x, y) => {
                    let (id, row, col) = if x != usize::MAX {
                        (x, li, lj)
                    } else {
                        (y, lj, li)
                    };
                    update(q, self.leaves[id].raw_coupling(row, col));
                }
            }
        }
    }

    /// Route a fixed index map once (see [`ValuePlan`]); `None` when the
    /// positions do not fit the compact plan.
    fn value_plan(&self, index: &[usize]) -> Option<ValuePlan> {
        if index.len() > u32::MAX as usize
            || self
                .leaves
                .iter()
                .any(|l| l.ids.len().pow(2) > u32::MAX as usize)
        {
            return None;
        }
        let mut leaves = vec![Vec::new(); self.leaves.len()];
        let mut rest = Vec::new();
        let mut j = 0;
        for (q, &position) in index.iter().enumerate() {
            j = column_of(&self.colptr, j, position);
            let i = self.rowval[position];
            let (li, lj) = (self.local[i], self.local[j]);
            let slot = match (self.owner[i], self.owner[j]) {
                (x, y) if x == usize::MAX && y == usize::MAX => None,
                (x, y) if x != usize::MAX && y != usize::MAX => {
                    debug_assert_eq!(x, y);
                    let g = self.leaves[x].ids.len();
                    Some((x, LeafSlot::H((li + lj * g) as u32, (lj + li * g) as u32)))
                }
                (x, _) if x != usize::MAX => Some((x, LeafSlot::Coupling(li as u32, lj as u32))),
                (_, y) => Some((y, LeafSlot::Coupling(lj as u32, li as u32))),
            };
            match slot {
                Some((leaf, slot)) => leaves[leaf].push((q as u32, slot)),
                None => rest.push(q),
            }
        }
        Some(ValuePlan {
            index: index.to_vec(),
            leaves,
            rest,
        })
    }

    /// Generic MPFR arrows whose leaves are all scalar: each coupling
    /// sum is one exact dot over the leaves (one rounding per border entry
    /// instead of one per leaf).
    fn scalar_leaves(&self) -> bool {
        T::IS_MPFR && !self.local_cones && self.leaves.iter().all(|l| l.ids.len() == 1)
    }

    /// Whether the QDLDL fallback meets a zero pivot as well: its ordering
    /// eliminates a singleton leaf before every border column, so that pivot
    /// is the leaf's unmodified diagonal entry, under the same dynamic
    /// regularization.
    fn fallback_meets_zero(&self, kkt: &CscMatrix<T>) -> bool {
        let Some(perm) = &self.fallback_perm else {
            return false;
        };
        let mut pos = vec![0; perm.len()];
        perm.iter().enumerate().for_each(|(i, &k)| pos[k] = i);
        let border = self
            .trunk
            .iter()
            .map(|&k| pos[k])
            .min()
            .unwrap_or(perm.len());
        let reg = super::pivot_rule(&self.settings);
        self.leaves.iter().any(|leaf| {
            let &[row] = leaf.ids.as_slice() else {
                return false;
            };
            let sign = T::from_i8(self.signs[row]).unwrap();
            pos[row] < border
                && self
                    .first_entry(leaf, kkt)
                    .is_some_and(|d| DenseLeaf::pivot(d, sign, reg, &mut 0) == Err("zero_pivot"))
        })
    }

    /// A leaf's unmodified (0, 0) entry: its first pivot. Generic leaves
    /// read it from the KKT's diagonal (the last entry of its `Triu`
    /// column, 0 when absent), negated for −K.
    fn first_entry(&self, leaf: &Leaf<T>, kkt: &CscMatrix<T>) -> Option<T> {
        if self.local_cones {
            return leaf.h.first().copied();
        }
        let &id = leaf.ids.first()?;
        let q = kkt.colptr[id + 1]
            .checked_sub(1)
            .filter(|&q| q >= kkt.colptr[id]);
        let d = q
            .filter(|&q| kkt.rowval[q] == id)
            .map_or(T::zero(), |q| kkt.nzval[q]);
        Some(if self.negated { -d } else { d })
    }

    fn owned_leaves(&self) -> std::ops::Range<usize> {
        self.ranks
            .as_ref()
            .map_or(0..self.leaves.len(), LeafRanks::owned)
    }

    fn factor_arrow(&mut self, kkt: &CscMatrix<T>) -> bool {
        self.dist_factor_active = false;
        // Every value the arrow factors is a KKT entry.
        let finite = match &self.pool {
            Some(pool) => pool.install(|| kkt.nzval.par_chunks(1 << 16).all(|v| v.is_finite())),
            None => kkt.nzval.is_finite(),
        };
        let finite = match self.border_world {
            Some(w) => w.all_true(finite),
            None => finite,
        };
        if !finite {
            return false;
        }
        let source = (!self.local_cones).then(|| Source {
            kkt,
            owner: &self.owner,
            local: &self.local,
            trunk: &self.trunk,
            negate: self.negated,
        });
        let source = source.as_ref();
        let reg = super::pivot_rule(&self.settings);
        let t = self.trunk.len();
        let owned = self.owned_leaves();
        if !self.local_cones {
            let pool = self.pool.as_deref();
            for leaf in &mut self.leaves[owned.clone()] {
                leaf.ensure_storage(pool);
            }
        }
        // Only activate residue-resident fixed-point `Q -> TileCholesky` under explicit
        // reduced search-direction precision on low-thread runs (on high-thread runs
        // `self.tf` runs 32+ thread parallel RNS-GEMM at the same reduced bit budget).
        let try_tile_border = T::IS_MPFR
            && self.settings.search_direction_precision == "reduced"
            && crate::algebra::active_rns_bits().is_some()
            && self.pool.as_ref().map_or(true, |p| p.current_num_threads() <= 2)
            && t >= 128
            && t <= 1024
            && !self.local_cones
            && !self.scalar_leaves()
            && self.ranks.is_none()
            && self.border_world.is_none()
            && self.border_signs.iter().all(|&s| s < 0);
        self.tile_border = None;
        let timer = crate::receipt::start();
        let leaves_ok = if let Some(pool) = &self.pool {
            let threads = pool.current_num_threads();
            // Y columns are independent; rayon steals them from large leaves
            // even when leaves outnumber threads (per-column arithmetic is
            // unchanged).
            let split = threads > 1;
            // Split a leaf's factor when it alone outweighs an even share of
            // the rank's factor work (it would otherwise be the straggler), or
            // when threads amply outnumber leaves.
            let factor_work: u128 = self.leaves[owned.clone()]
                .iter()
                .map(|l| (l.ids.len() as u128).pow(3))
                .sum();
            let ample = threads >= SPLIT_FACTOR_THREADS_PER_LEAF * owned.len();
            let split_factor =
                |g: usize| ample || (g as u128).pow(3) * threads as u128 > factor_work;
            // A large leaf forms its residue contribution as soon as it is
            // factored, so products fill the phase's tail instead of a
            // separate one (BFSS L11u: 2.7 s per iteration at 9.7 of 16
            // workers). Each product depends on its leaf alone, and
            // `subtract_contributions` keeps the order of the subtractions.
            // Products are admitted largest first while their workspace fits
            // one contribution batch (`BATCH_WORK_BYTES`); the others form in
            // `subtract_contributions`, batched as before.
            // A product of at least a worker's share of all products' work
            // may take every worker. The largest leaves are claimed first but
            // finish last, so their products end the phase while lanes out of
            // leaves help (Hubbard cubic3 at 16 threads: 1.45 shares rounded
            // down to one way formed the last product serially in 2.2 s).
            // Wide products wait for `subtract_contributions`, which gives
            // them every worker.
            let mut admitted = vec![false; owned.len()];
            if !self.local_cones && !try_tile_border {
                // Compare each leaf's contribution work against the GLOBAL total
                // across all ranks so adding MPI ranks does not spuriously mark
                // every remaining local leaf as "wide" and defer it into border_sum.
                let global_total: f64 = self
                    .leaves
                    .iter()
                    .filter(|l| residue_contribution(l))
                    .map(product_work)
                    .sum();
                let leaves = &self.leaves[owned.clone()];
                let mut eligible: Vec<usize> = (0..leaves.len())
                    .filter(|&k| residue_contribution(&leaves[k]))
                    .collect();
                eligible.retain(|&k| !wide_product(product_work(&leaves[k]), global_total, threads));
                eligible.sort_by(|&a, &b| {
                    product_work(&leaves[b]).total_cmp(&product_work(&leaves[a]))
                });
                let mut bytes = 0usize;
                for k in eligible {
                    let cb = contribution_bytes(&leaves[k]);
                    if bytes.saturating_add(cb) > BATCH_WORK_BYTES {
                        continue;
                    }
                    bytes += cb;
                    admitted[k] = true;
                }
            }
            let products: f64 = self.leaves[owned.clone()]
                .iter()
                .zip(&admitted)
                .filter(|(_, &admit)| admit)
                .map(|(l, _)| product_work(l))
                .sum();
            let share = products / threads as f64;
            // Avoid oversubscribing all 64 cores when leaves outnumber threads;
            // dynamically grant inner ways once the leaf queue drains.
            let ways = |l: &Leaf<T>, tail: bool| {
                if tail || product_work(l) >= share {
                    threads
                } else {
                    1
                }
            };
            // Counts are diagnostic only; no per-leaf counter buffer is needed.
            let count = AtomicUsize::new(0);
            let lanes = pool.current_thread_index().is_none()
                && (products > 0.0
                    || self.leaves[owned.clone()]
                        .iter()
                        .any(|l| split_factor(l.ids.len())));
            if !lanes {
                let ok = pool.install(|| {
                    self.leaves[owned.clone()]
                        .par_iter_mut()
                        .try_for_each(|leaf| {
                            let mut n = 0;
                            let split_factor = split_factor(leaf.ids.len());
                            let result =
                                leaf.refactor(reg, &mut n, split, split_factor, None, source);
                            if n != 0 {
                                count.fetch_add(n, Ordering::Relaxed);
                            }
                            result
                        })
                });
                self.regularize_count += count.into_inner();
                ok.is_ok()
            } else {
                let cost = |l: &Leaf<T>| (l.ids.len() as f64).powi(3) + product_work(l);
                let mut raw_order: Vec<(&mut Leaf<T>, bool)> = self.leaves[owned.clone()]
                    .iter_mut()
                    .zip(admitted)
                    .collect();
                raw_order.sort_by(|a, b| cost(b.0).total_cmp(&cost(a.0)));
                let order: Vec<(std::sync::Mutex<&mut Leaf<T>>, bool)> = raw_order
                    .into_iter()
                    .map(|(leaf, admit)| (std::sync::Mutex::new(leaf), admit))
                    .collect();
                let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
                let (entered, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let idle_lanes = AtomicUsize::new(0);
                let active_split = AtomicUsize::new(0);
                pool.broadcast(|_| {
                    struct FailOnUnwind<'a>(&'a AtomicBool, bool);
                    impl Drop for FailOnUnwind<'_> {
                        fn drop(&mut self) {
                            if !self.1 {
                                self.0.store(true, Ordering::Release);
                            }
                        }
                    }
                    struct ActiveGuard<'a>(Option<&'a AtomicUsize>);
                    impl Drop for ActiveGuard<'_> {
                        fn drop(&mut self) {
                            if let Some(a) = self.0 {
                                a.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                    }
                    let mut unwind_guard = FailOnUnwind(&failed, false);
                    entered.fetch_add(1, Ordering::AcqRel);
                    while entered.load(Ordering::Acquire) < threads
                        && !failed.load(Ordering::Acquire)
                    {
                        std::thread::yield_now();
                    }
                    let _offer = sdpx_arithmetic::inner_parallel::board::Offer::enter();
                    while !failed.load(Ordering::Acquire) {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let Some((slot, admit)) = order.get(idx) else {
                            break;
                        };
                        let leaf: &mut Leaf<T> = &mut slot.lock().unwrap();
                        let mut n = 0;
                        let do_split = split_factor(leaf.ids.len());
                        let _active_guard = if do_split {
                            active_split.fetch_add(1, Ordering::AcqRel);
                            ActiveGuard(Some(&active_split))
                        } else {
                            ActiveGuard(None)
                        };
                        let result = leaf.refactor(
                            reg,
                            &mut n,
                            split,
                            do_split,
                            Some(&active_split),
                            source,
                        );
                        drop(_active_guard);
                        if n != 0 {
                            count.fetch_add(n, Ordering::Relaxed);
                        }
                        if result.is_ok() && *admit {
                            let tail = idle_lanes.load(Ordering::Relaxed) > 0
                                || next.load(Ordering::Relaxed) >= order.len();
                            leaf.product = crate::algebra::with_split_hint(ways(leaf, tail), || {
                                contribution_product(leaf, None)
                            });
                        }
                        if result.is_err() {
                            failed.store(true, Ordering::Release);
                        }
                        finished.fetch_add(1, Ordering::Release);
                    }
                    idle_lanes.fetch_add(1, Ordering::AcqRel);
                    while finished.load(Ordering::Acquire) < order.len()
                        && !failed.load(Ordering::Acquire)
                    {
                        if sdpx_arithmetic::inner_parallel::board::help() {
                            continue;
                        }
                        if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
                            std::thread::yield_now();
                        }
                    }
                    unwind_guard.1 = true;
                });
                self.regularize_count += count.into_inner();
                !failed.into_inner()
            }
        } else {
            let count = &mut self.regularize_count;
            self.leaves[owned.clone()]
                .iter_mut()
                .try_for_each(|leaf| leaf.refactor(reg, count, false, false, None, source))
                .is_ok()
        };
        if crate::receipt::profile_requested() {
            if let (Some(t0), Some(w)) = (timer, self.border_world) {
                eprintln!(
                    "ARROW_LEAVES_RANK rank={} time={:.3}s",
                    w.rank(),
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        crate::receipt::finish("arrow.leaves", timer);
        let leaves_ok = match self.border_world {
            Some(world) => world.all_true(leaves_ok),
            None => leaves_ok,
        };
        if !leaves_ok {
            for leaf in &mut self.leaves {
                leaf.product = Vec::new();
            }
            return false;
        }
        // Independent components have no border to assemble or reduce.
        // All ranks have already agreed on the leaf factors, even those
        // without a local leaf. In particular the triangle stride cannot be 0.
        if t == 0 {
            return true;
        }
        // Residue-resident `Q -> TileCholesky` fast path for pure-negative
        // single-rank SPD borders (`-S = -diag(C) + sum_l (D_l^{-1/2} Y_l)^T (D_l^{-1/2} Y_l)`),
        // skipping floating-point materialization of `leaf.product` and `self.tf.l`.
        if try_tile_border {
            let mut diag_add = vec![T::zero(); t];
            let mut c_nonpos_diag = true;
            if let Some(source) = source {
                let (kkt, owner, local) = (source.kkt, source.owner, source.local);
                'c_scan: for c in 0..t {
                    let j = source.trunk[c];
                    for q in kkt.colptr[j]..kkt.colptr[j + 1] {
                        let i = kkt.rowval[q];
                        if owner[i] == usize::MAX {
                            let val = source.value(q);
                            if local[i] == c {
                                if val > T::zero() || !val.is_finite() {
                                    c_nonpos_diag = false;
                                    break 'c_scan;
                                }
                                diag_add[c] = -val;
                            } else if !val.is_zero() {
                                c_nonpos_diag = false;
                                break 'c_scan;
                            }
                        }
                    }
                }
            } else {
                'c_dense: for c in 0..t {
                    for r in 0..=c {
                        let val = self.c[r + c * t];
                        if r == c {
                            if val > T::zero() || !val.is_finite() {
                                c_nonpos_diag = false;
                                break 'c_dense;
                            }
                            diag_add[c] = -val;
                        } else if !val.is_zero() {
                            c_nonpos_diag = false;
                            break 'c_dense;
                        }
                    }
                }
            }
            let leaves_pos_dinv = self.leaves[owned.clone()].iter().all(|leaf| {
                let start = leaf.coupling_start;
                let g = leaf.ids.len();
                (start..g).all(|i| {
                    let d = leaf.factor.dinv[i];
                    d > T::zero() && d.is_finite()
                })
            });
            if c_nonpos_diag && leaves_pos_dinv {
                let scaled_blocks: Vec<(Vec<T>, &[usize], usize)> = self.leaves[owned.clone()]
                    .iter()
                    .filter(|l| !l.coupled.is_empty() && l.ids.len() > l.coupling_start)
                    .map(|leaf| {
                        let start = leaf.coupling_start;
                        let rows = leaf.ids.len() - start;
                        let cols = leaf.coupled.len();
                        let sq: Vec<T> = (start..leaf.ids.len())
                            .map(|i| leaf.factor.dinv[i].sqrt())
                            .collect();
                        let mut p_mat = vec![T::zero(); rows * cols];
                        for c in 0..cols {
                            let src = &leaf.y[c * rows..(c + 1) * rows];
                            let dst = &mut p_mat[c * rows..(c + 1) * rows];
                            for r in 0..rows {
                                dst[r] = src[r] * sq[r];
                            }
                        }
                        (p_mat, leaf.coupled.as_slice(), rows)
                    })
                    .collect();
                let block_refs: Vec<(&[T], &[usize], usize)> = scaled_blocks
                    .iter()
                    .map(|(buf, cols, rows)| (buf.as_slice(), *cols, *rows))
                    .collect();
                let timer = crate::receipt::start();
                if let Some(factor) = T::xresidue_gram_cholesky(
                    &block_refs,
                    Some(&diag_add),
                    t,
                    self.pool.as_deref(),
                ) {
                    crate::receipt::finish("arrow.tile_border", timer);
                    self.tile_border = Some(factor);
                    return true;
                }
            }
        }
        let mut dist_rejected = false;
        if let Some(dist) = self.dist_border.as_mut() {
            let leaves = &mut self.leaves[owned.clone()];
            let pool = self.pool.as_deref();
            dist.assemble_from_leaves(source, leaves, pool);
            let mut border_count = 0usize;
            if dist.factor(&self.border_signs, reg, &mut border_count, pool) {
                self.regularize_count += border_count;
                self.dist_factor_active = true;
                // Release any temporary contiguous border from a prior exact-dot retry.
                if !self.tf.l.is_empty() {
                    self.tf.l = Vec::new();
                    self.tf.dinv = Vec::new();
                    self.border = Vec::new();
                }
                return true;
            }
            // Rare cancellation pivot in right-looking 2D factor (collectively
            // agreed across all ranks via `bcast_bool`): fall through cleanly
            // to unconditional exact-dot recovery (`factor_dots`) in `self.tf`
            // ONLY when a replicated dense border fits safely within the 4 GiB
            // fallback cap; for huge borders (e.g. N_comp >= 15k at 512/1024-bit),
            // return `false` so the outer KKT solver escalates regularization
            // in-place on `DistBorder2D` without OOM-allocating `t x t` per rank.
            let dense_bytes = t.saturating_mul(t).saturating_mul(std::mem::size_of::<T>());
            if dense_bytes > dist_border::DIST2D_DENSE_FALLBACK_MAX_BYTES {
                self.dist_factor_active = false;
                if crate::receipt::profile_requested()
                    && self.border_world.is_some_and(|w| w.rank() == 0)
                {
                    eprintln!(
                        "ARROW_DIST2D_SKIP_DENSE_FALLBACK t={t} dense_bytes={dense_bytes}"
                    );
                }
                return false;
            }
            dist_rejected = true;
            if crate::receipt::profile_requested() && self.border_world.is_some_and(|w| w.rank() == 0) {
                eprintln!("ARROW_DIST2D_EXACT_RETRY t={t}");
            }
        }
        if self.tf.l.len() != t * t {
            self.tf.ensure_storage(self.pool.as_deref());
        }
        if self.ranks.as_ref().is_some_and(|r| !r.is_root()) {
            self.tf.l.fill(T::zero());
        } else if let Some(source) = source {
            // C's upper triangle from the border columns; the lower one is
            // mirrored after the contributions.
            let (kkt, owner, local) = (source.kkt, source.owner, source.local);
            let column = |(c, s): (usize, &mut [T])| {
                s[..=c].fill(T::zero());
                let j = source.trunk[c];
                for q in kkt.colptr[j]..kkt.colptr[j + 1] {
                    let i = kkt.rowval[q];
                    if owner[i] == usize::MAX {
                        debug_assert!(local[i] <= c);
                        s[local[i]] = source.value(q);
                    }
                }
            };
            let s = &mut self.tf.l;
            match &self.pool {
                Some(pool) => {
                    pool.install(|| s.par_chunks_mut(t.max(1)).enumerate().for_each(column))
                }
                None => s.chunks_mut(t.max(1)).enumerate().for_each(column),
            }
        } else if let Some(pool) = &self.pool {
            let (s, c) = (&mut self.tf.l, &self.c);
            pool.install(|| {
                s.par_chunks_mut(t.max(1))
                    .zip(c.par_chunks(t.max(1)))
                    .for_each(|(s, c)| s.copy_from_slice(c))
            });
        } else {
            self.tf.l.copy_from_slice(&self.c);
        }
        if self.local_cones {
            self.assemble_local_schur();
        } else {
            let scalar = self.scalar_leaves();
            let leaves = &mut self.leaves[owned];
            let pool = self.pool.as_deref();
            let s = &mut self.tf.l;
            let mut apply = |s: &mut [T]| {
                let timer = crate::receipt::start();
                subtract_contributions(leaves, scalar, s, t, pool, &mut self.scalar_y);
                crate::receipt::finish("arrow.contribution", timer);
            };
            if let Some(ranks) = &self.ranks {
                // `s` (`self.tf.l`) already holds `C` on rank 0 and `0` on
                // non-root ranks (lines 1014-1047), so accumulate each rank's
                // leaf contributions directly into `s` without a 4.8 GiB copy.
                let timer = crate::receipt::start();
                apply(s);
                let tri_t = triangular_number(t);
                let mut local_tri = pool
                    .and_then(|p| crate::algebra::scratch::spread_vec(tri_t, |_| T::zero(), p))
                    .unwrap_or_else(|| vec![T::zero(); tri_t]);
                let dst_ptr = local_tri.as_mut_ptr() as usize;
                let pack_col = |(j, col): (usize, &[T])| {
                    let start = triangular_number(j);
                    // SAFETY: columns `j in 0..t` write disjoint ranges
                    // `triangular_number(j)..triangular_number(j) + j + 1`.
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(
                            (dst_ptr as *mut T).add(start),
                            j + 1,
                        );
                        dst.copy_from_slice(&col[..=j]);
                    }
                };
                match pool.filter(|p| p.current_num_threads() > 1 && t >= 64) {
                    Some(pool) => pool.install(|| {
                        s.par_chunks_exact(t).enumerate().for_each(pack_col);
                    }),
                    None => s.chunks_exact(t).enumerate().for_each(pack_col),
                }
                if self.border.len() != tri_t {
                    self.border = pool
                        .and_then(|p| crate::algebra::scratch::spread_vec(tri_t, |_| T::zero(), p))
                        .unwrap_or_else(|| vec![T::zero(); tri_t]);
                }
                ranks
                    .world
                    .allreduce_sum_ordered(&local_tri, &mut self.border, pool);
                drop(local_tri);
                let border = &self.border;
                let unpack_col = |(j, col): (usize, &mut [T])| {
                    let start = triangular_number(j);
                    col[..=j].copy_from_slice(&border[start..start + j + 1]);
                };
                match pool.filter(|p| p.current_num_threads() > 1 && t >= 64) {
                    Some(pool) => pool.install(|| {
                        s.par_chunks_exact_mut(t).enumerate().for_each(unpack_col);
                    }),
                    None => s.chunks_exact_mut(t).enumerate().for_each(unpack_col),
                }
                crate::receipt::finish("arrow.border_sum", timer);
            } else {
                apply(s);
            }
            match pool {
                Some(pool) => pool.install(|| mirror_upper(s, t, true)),
                None => mirror_upper(s, t, false),
            }
        }
        self.factor_border(dist_rejected)
    }

    fn factor_border(&mut self, exact_dots_only: bool) -> bool {
        let reg = super::pivot_rule(&self.settings);
        let mut border_count = 0usize;
        let timer = crate::receipt::start();
        // Every pool thread is idle during the border factor.
        let tf = &mut self.tf;
        // Wide types factor as leaves do: exact dots, recursive residue
        // products from `REC_FACTOR_MIN` (BFSS L13 t5: 13156 border columns).
        // Under MPI, large MPFR borders distribute `solve_unit_lower_t` and
        // the O(t³) Schur update across all ranks bit-identically.
        let signs = &self.border_signs;
        let world = self.border_world;
        let use_pool = self
            .pool
            .as_deref()
            .filter(|_| tf.n >= f64_scaled::<T>(SPLIT_BORDER_FACTOR_MIN, 8));
        let ok = if T::IS_MPFR {
            // Keep MPI collectives on the caller (MPI control) thread while
            // running local parallel compute sections on `use_pool`.
            tf.factor_loaded_mpi(
                None,
                signs,
                reg,
                &mut border_count,
                use_pool.is_some(),
                world,
                use_pool,
                exact_dots_only,
            )
        } else {
            match use_pool {
                Some(pool) => {
                    pool.install(|| tf.factor_signed_loaded(signs, reg, &mut border_count, true))
                }
                None => tf.factor_signed_loaded(signs, reg, &mut border_count, false),
            }
        }
        .is_ok();
        let ok = match world {
            Some(w) => w.all_true(ok),
            None => ok,
        };
        crate::receipt::finish("arrow.border_factor", timer);
        self.regularize_count += border_count;
        ok
    }

    fn factor_fallback(&mut self, kkt: &CscMatrix<T>) -> bool {
        // The caller's KKT holds every value the arrow factors (with its
        // current static shifts), negated for −K.
        let matrix = if self.negated {
            let mut matrix = kkt.clone();
            matrix.nzval.iter_mut().for_each(|v| *v = -*v);
            std::borrow::Cow::Owned(matrix)
        } else {
            std::borrow::Cow::Borrowed(kkt)
        };
        super::qdldl::QDLDLDirectLDLSolver::refactor_fallback(
            &mut self.fallback,
            &matrix,
            &self.signs,
            &self.settings,
            self.fallback_perm.as_deref(),
        )
    }

    fn solve_arrow(&mut self, x: &mut [T], b: &[T]) {
        if self.solve_cones(x, b, 1) {
            return;
        }
        let t = self.trunk.len();
        let owned = self.owned_leaves();
        // One leaf too small to split its sweeps gains nothing from a round
        // trip through the pool.
        let pool = self.pool.clone().filter(|_| {
            owned.len() > 1 || self.leaves[owned.clone()].iter().any(Leaf::solve_splits)
        });
        let timer = crate::receipt::start();
        if let Some(pool) = &pool {
            // Large leaf sweeps split; idle workers steal their row chunks, so
            // the largest leaves stop setting the phase's tail.
            let split = pool.current_num_threads() > 1;
            pool.install(|| {
                self.leaves[owned.clone()]
                    .par_iter_mut()
                    .for_each(|l| l.first_solve(b, split))
            });
        } else {
            for leaf in &mut self.leaves[owned.clone()] {
                leaf.first_solve(b, false);
            }
        }
        crate::receipt::finish("arrow.leaf_forward", timer);
        let timer = crate::receipt::start();
        // Local constraint coupling uses one exact MPFR accumulation per output,
        // avoiding thousands of rounded two-term dots. Each output retains
        // the same leaf order at every thread count.
        let scalar = self.scalar_leaves();
        let leaves = &self.leaves;
        let panel = &self.scalar_y;
        let vcol: Vec<T> = if panel.is_empty() {
            Vec::new()
        } else {
            leaves.iter().map(|l| l.v[0]).collect()
        };
        let partial = self.ranks.as_ref().is_some_and(|r| !r.is_root());
        let couple = |(j, v): (usize, &mut T)| {
            if !partial {
                *v = b[self.trunk[j]];
            }
            if self.local_cones {
                *v -= T::dot_fma(class_terms(&self.classes, leaves, j, |leaf, i| &leaf.v[i]));
            } else if !panel.is_empty() {
                let k = leaves.len();
                *v -= T::dot_slices(&panel[j * k..(j + 1) * k], &vcol);
            } else if scalar {
                *v -= T::dot_fma(
                    leaves[owned.clone()]
                        .iter()
                        .filter_map(|l| l.column_opt(j).map(|p| (&l.y[p], &l.v[0]))),
                );
            } else {
                for leaf in &leaves[owned.clone()] {
                    if let Some(p) = leaf.column_opt(j) {
                        let g = leaf.ids.len();
                        *v -= T::dot_slices(&leaf.y[p * g..(p + 1) * g], &leaf.v[..g]);
                    }
                }
            }
        };
        LeafRanks::ordered(self.ranks.as_ref(), &mut self.tx, self.pool.as_deref(), |tx| {
            match &self.pool {
                Some(pool) if t > 1 => pool.install(|| tx.par_iter_mut().enumerate().for_each(couple)),
                _ => tx.iter_mut().enumerate().for_each(couple),
            }
        });
        crate::receipt::finish("arrow.couple", timer);
        let timer = crate::receipt::start();
        if self.dist_factor_active {
            self.dist_border
                .as_ref()
                .expect("dist_factor_active requires dist_border")
                .solve_many(&mut self.tx, 1, self.pool.as_deref());
        } else if let Some((exps, r_upper)) = &self.tile_border {
            solve_neg_spd_tile_border(exps, r_upper, t, &mut self.tx, 1);
        } else {
            self.tf.solve_pooled(&mut self.tx, self.pool.as_deref());
        }
        crate::receipt::finish("arrow.trunk", timer);
        let timer = crate::receipt::start();
        let tx = &self.tx;
        let split = pool.as_ref().is_some_and(|p| p.current_num_threads() > 1);
        if let Some(pool) = &pool {
            pool.install(|| {
                self.leaves[owned.clone()]
                    .par_iter_mut()
                    .for_each(|leaf| leaf.second_solve(tx, split))
            });
        } else {
            self.leaves[owned.clone()]
                .iter_mut()
                .for_each(|leaf| leaf.second_solve(tx, split));
        }
        if let Some(ranks) = &self.ranks {
            let local: Vec<T> = self.leaves[owned]
                .iter()
                .flat_map(|leaf| leaf.w.iter().copied())
                .collect();
            let mut all = vec![T::zero(); *ranks.offsets.last().unwrap()];
            ranks.gather_leaves(&local, 1, &mut all);
            for (leaf, &start) in self.leaves.iter().zip(&ranks.offsets) {
                for (i, &id) in leaf.ids.iter().enumerate() {
                    x[id] = all[start + i];
                }
            }
        } else {
            for leaf in &self.leaves {
                for (&id, &value) in leaf.ids.iter().zip(&leaf.w) {
                    x[id] = value;
                }
            }
        }
        for (&id, &value) in self.trunk.iter().zip(&self.tx) {
            x[id] = value;
        }
        crate::receipt::finish("arrow.leaf_backward", timer);
    }
}

impl<T: FloatT> HasLinearSolverInfo for ArrowLDLSolver<T> {
    fn linear_solver_info(&self) -> LinearSolverInfo {
        let mut info = if !self.use_arrow {
            if let Some(solver) = &self.fallback {
                solver.linear_solver_info()
            } else {
                self.arrow_info()
            }
        } else {
            self.arrow_info()
        };
        if self.negated {
            info.name = format!("negated_{}", info.name);
        }
        info
    }
}

impl<T: FloatT> ArrowLDLSolver<T> {
    fn arrow_info(&self) -> LinearSolverInfo {
        LinearSolverInfo {
            name: if self.local_cones {
                "local_cone_arrow"
            } else {
                "arrow"
            }
            .to_string(),
            threads: self.pool.as_ref().map_or(1, |p| p.current_num_threads()),
            nnzA: self.nnz_a,
            nnzL: self
                .leaves
                .iter()
                .map(|l| l.ids.len() * (l.ids.len() + 1) / 2)
                .sum::<usize>()
                + self.trunk.len() * (self.trunk.len() + 1) / 2,
        }
    }

    fn solve_many_unnegated(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T], cols: usize) {
        if !self.use_arrow {
            // A failed factor keeps no fallback; a caller that solves
            // anyway (the symmetric default start) gets NaN, as from a
            // failed QDLDL factor.
            match self.fallback.as_mut() {
                Some(f) => f.solve_many(kkt, x, b, cols),
                None => x.fill(T::nan()),
            }
            return;
        }
        let (n, t) = (self.n, self.trunk.len());
        assert_eq!(x.len(), n * cols);
        assert_eq!(b.len(), x.len());
        if cols == 0 {
            return;
        }
        if self.solve_cones(x, b, cols) {
            return;
        }
        self.batch_tx.resize(t * cols, T::zero());
        let owned = self.owned_leaves();
        // Spare threads (more than leaves) split leaves' columns.
        let chunks = match &self.pool {
            Some(pool) => leaf_chunks(
                &self.leaves[owned.clone()],
                pool.current_num_threads(),
                cols,
            ),
            None => vec![1; owned.len()],
        };
        let prof = crate::receipt::start();
        if let Some(pool) = &self.pool {
            let split = pool.current_num_threads() > 1;
            pool.install(|| {
                self.leaves[owned.clone()]
                    .par_iter_mut()
                    .zip(&chunks)
                    .for_each(|(l, &chunks)| l.first_many(b, n, cols, chunks, split))
            });
        } else {
            self.leaves[owned.clone()]
                .iter_mut()
                .for_each(|l| l.first_many(b, n, cols, 1, false));
        }
        crate::receipt::finish("many.first", prof);
        let prof = crate::receipt::start();
        // Use the same coupling accumulation as the single-RHS solve.
        let scalar = self.scalar_leaves();
        let tx = &mut self.batch_tx;
        let (leaves, trunk) = (&self.leaves, &self.trunk);
        let panel = &self.scalar_y;
        let vcols: Vec<T> = if panel.is_empty() {
            Vec::new()
        } else {
            (0..cols)
                .flat_map(|c| leaves.iter().map(move |l| l.batch_v[c]))
                .collect()
        };
        let rhs: &[T] = b;
        let partial = self.ranks.as_ref().is_some_and(|r| !r.is_root());
        let couple = |(j, row): (usize, &mut [T])| {
            if !partial {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = rhs[c * n + trunk[j]];
                }
            }
            if self.local_cones {
                for (c, v) in row.iter_mut().enumerate() {
                    *v -= T::dot_fma(class_terms(&self.classes, leaves, j, |leaf, i| {
                        &leaf.batch_v[i * cols + c]
                    }));
                }
            } else if !panel.is_empty() {
                let k = leaves.len();
                for (v, rhs) in row.iter_mut().zip(vcols.chunks_exact(k)) {
                    *v -= T::dot_slices(&panel[j * k..(j + 1) * k], rhs);
                }
            } else if scalar {
                for (c, v) in row.iter_mut().enumerate() {
                    *v -= T::dot_fma(
                        leaves[owned.clone()]
                            .iter()
                            .filter_map(|l| l.column_opt(j).map(|p| (&l.y[p], &l.batch_v[c]))),
                    );
                }
            } else {
                for leaf in &leaves[owned.clone()] {
                    if let Some(p) = leaf.column_opt(j) {
                        let g = leaf.ids.len();
                        if cols == 2 && T::IS_MPFR {
                            let (s0, s1) = T::dot_fma_pair((0..g).map(|i| {
                                (
                                    &leaf.y[i + p * g],
                                    &leaf.batch_v[i * 2],
                                    &leaf.batch_v[i * 2 + 1],
                                )
                            }));
                            row[0] -= s0;
                            row[1] -= s1;
                        } else {
                            for (c, v) in row.iter_mut().enumerate() {
                                *v -= T::dot_fma(
                                    (0..g).map(|i| {
                                        (&leaf.y[i + p * g], &leaf.batch_v[i * cols + c])
                                    }),
                                );
                            }
                        }
                    }
                }
            }
        };
        LeafRanks::ordered(self.ranks.as_ref(), tx, self.pool.as_deref(), |tx| {
            match &self.pool {
                Some(pool) if t > 1 => {
                    pool.install(|| tx.par_chunks_mut(cols).enumerate().for_each(couple))
                }
                _ => tx.chunks_mut(cols).enumerate().for_each(couple),
            }
        });
        crate::receipt::finish("many.couple", prof);
        let prof = crate::receipt::start();
        // Fewer trunk columns than workers: each column also splits its
        // sweeps over the pool (BFSS L13 t5: two columns of 13156 took 13.6 s
        // on two workers). Otherwise independent column chunks share the
        // pool. Every column keeps the serial per-column order.
        let tf = &self.tf;
        let mpi_cols = self.border_world.filter(|w| {
            T::IS_MPFR && w.size() > 1 && cols >= 2 && t >= f64_scaled::<T>(2 * FORWARD_BLOCK, 16)
        });
        let solve_local_trunk = |buf: &mut [T], n_cols: usize, pool: Option<&rayon::ThreadPool>| {
            match pool {
                Some(p) if n_cols <= 8 => tf.solve_many_pooled(buf, n_cols, Some(p)),
                Some(p) if n_cols < p.current_num_threads() => {
                    p.install(|| tf.chunked(buf, n_cols, n_cols, |tf, x, _| tf.solve_blocked(x)))
                }
                Some(p) => {
                    let chunks = p.current_num_threads();
                    p.install(|| tf.chunked(buf, n_cols, chunks, DenseLeaf::solve_many))
                }
                None => tf.solve_many(buf, n_cols),
            }
        };
        if self.dist_factor_active {
            self.dist_border
                .as_ref()
                .expect("dist_factor_active requires dist_border")
                .solve_many(tx, cols, self.pool.as_deref());
        } else if let Some((exps, r_upper)) = &self.tile_border {
            solve_neg_spd_tile_border(exps, r_upper, t, tx, cols);
        } else if let Some(w_mpi) = mpi_cols {
            // Distribute independent RHS columns across MPI ranks so multi-RHS
            // solves (`update_affine`, `default_start`) split the O(t²·cols)
            // trunk triangular solve across nodes, then gather the tiny t×cols tx.
            let c_ranges = crate::mpi::ranges(cols, w_mpi.size());
            let (c0, clen) = c_ranges[w_mpi.rank()];
            let mut local_tx = Vec::with_capacity(t * clen);
            if clen > 0 {
                for row in tx.chunks_exact(cols) {
                    local_tx.extend_from_slice(&row[c0..c0 + clen]);
                }
                let pool = self.pool.as_deref().filter(|p| p.current_num_threads() > 1);
                solve_local_trunk(&mut local_tx, clen, pool);
            }
            let elem_ranges: Vec<(usize, usize)> =
                c_ranges.iter().map(|&(o, l)| (o * t, l * t)).collect();
            let mut all_tx = vec![T::zero(); t * cols];
            w_mpi.gather_slice(&local_tx, &elem_ranges, &mut all_tx);
            for &(co, cl) in &c_ranges {
                if cl == 0 {
                    continue;
                }
                let src = &all_tx[co * t..(co + cl) * t];
                for (i, row) in tx.chunks_exact_mut(cols).enumerate() {
                    row[co..co + cl].copy_from_slice(&src[i * cl..(i + 1) * cl]);
                }
            }
        } else {
            let pool = self
                .pool
                .as_deref()
                .filter(|p| p.current_num_threads() > 1 && t >= f64_scaled::<T>(2 * FORWARD_BLOCK, 16));
            solve_local_trunk(tx, cols, pool);
        }
        crate::receipt::finish("many.trunk", prof);
        let prof = crate::receipt::start();
        let split = self
            .pool
            .as_ref()
            .is_some_and(|p| p.current_num_threads() > 1);
        if let Some(pool) = &self.pool {
            pool.install(|| {
                self.leaves[owned.clone()]
                    .par_iter_mut()
                    .zip(&chunks)
                    .for_each(|(leaf, &chunks)| leaf.second_many(tx, cols, chunks, split))
            });
        } else {
            self.leaves[owned.clone()]
                .iter_mut()
                .zip(&chunks)
                .for_each(|(leaf, &chunks)| leaf.second_many(tx, cols, chunks, split));
        }
        crate::receipt::finish("many.second", prof);
        if let Some(ranks) = &self.ranks {
            let local: Vec<T> = self.leaves[owned]
                .iter()
                .flat_map(|leaf| leaf.batch_w.iter().copied())
                .collect();
            let mut all = vec![T::zero(); *ranks.offsets.last().unwrap() * cols];
            ranks.gather_leaves(&local, cols, &mut all);
            for (leaf, &start) in self.leaves.iter().zip(&ranks.offsets) {
                for (i, &id) in leaf.ids.iter().enumerate() {
                    for c in 0..cols {
                        x[c * n + id] = all[(start + i) * cols + c];
                    }
                }
            }
        } else {
            for leaf in &self.leaves {
                for (i, &id) in leaf.ids.iter().enumerate() {
                    for c in 0..cols {
                        x[c * n + id] = leaf.batch_w[i * cols + c];
                    }
                }
            }
        }
        for (i, &id) in self.trunk.iter().enumerate() {
            for c in 0..cols {
                x[c * n + id] = tx[i * cols + c];
            }
        }
    }

    fn solve_unnegated(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]) {
        if !self.use_arrow {
            match self.fallback.as_mut() {
                Some(f) => f.solve(kkt, x, b),
                None => x.fill(T::nan()),
            }
            return;
        }
        self.solve_arrow(x, b);
    }
}

impl<T: FloatT> ArrowLDLSolver<T> {
    /// The constructing thread wrote the leaf and trunk storage, so all of
    /// it sits on that thread's NUMA node. Rewrite the large arrays on the
    /// pool, which works on them, to spread their pages over its nodes.
    fn spread(&mut self, pool: &rayon::ThreadPool) {
        let spread = |v: &mut Vec<T>| {
            if let Some(copy) = crate::algebra::scratch::spread_vec(v.len(), |i| v[i], pool) {
                *v = copy;
            }
        };
        // Factor buffers (`factor.l`, `tf.l`) are unpopulated zeros at `set_pool`
        // time: drop the single-node buffer BEFORE allocating the NUMA-spread
        // replacement so huge leaves (e.g. 3.5 GiB) never double peak RSS.
        let spread_zero = |v: &mut Vec<T>| {
            let len = v.len();
            if pool.current_num_threads() > 1 && len * std::mem::size_of::<T>() >= (32 << 20) {
                *v = Vec::new();
                if let Some(copy) = crate::algebra::scratch::spread_vec(len, |_| T::zero(), pool) {
                    *v = copy;
                } else {
                    *v = vec![T::zero(); len];
                }
            }
        };
        for leaf in &mut self.leaves {
            for v in [&mut leaf.h, &mut leaf.b, &mut leaf.y] {
                spread(v);
            }
            spread_zero(&mut leaf.factor.l);
        }
        spread(&mut self.c);
        spread_zero(&mut self.tf.l);
    }
}

impl<T: FloatT> DirectLDLSolver<T> for ArrowLDLSolver<T> {
    /// Routes local structures' entries; generic arrows read the KKT at
    /// refactor instead.
    fn update_values(&mut self, index: &[usize], values: &[T]) {
        if !self.local_cones {
            return;
        }
        let index = &index[..index.len().min(values.len())];
        let pool = self.pool.clone().filter(|p| {
            p.current_num_threads() > 1 && self.leaves.len() > 1 && index.len() >= VALUE_PLAN_MIN
        });
        let Some(pool) = pool else {
            self.update_entries(index.iter().copied(), |q, value| *value = values[q]);
            return;
        };
        let cached = self.value_plans.iter().position(|plan| {
            plan.index.len() == index.len()
                && plan.index.first() == index.first()
                && pool.install(|| {
                    plan.index
                        .par_chunks(VALUE_PLAN_MIN)
                        .zip(index.par_chunks(VALUE_PLAN_MIN))
                        .all(|(a, b)| a == b)
                })
        });
        let plan = match cached {
            Some(k) => self.value_plans.swap_remove(k),
            None => match self.value_plan(index) {
                Some(plan) => plan,
                None => {
                    self.update_entries(index.iter().copied(), |q, value| *value = values[q]);
                    return;
                }
            },
        };
        // Each leaf takes its entries in index order, so a repeated position
        // keeps its last value as in the serial route.
        let value = |q: u32| values[q as usize];
        pool.install(|| {
            self.leaves
                .par_iter_mut()
                .zip(&plan.leaves)
                .for_each(|(leaf, slots)| leaf.write_slots(slots, &value))
        });
        let rest = &plan.rest;
        self.update_entries(rest.iter().map(|&q| index[q]), |k, value| {
            *value = values[rest[k]];
        });
        if self.value_plans.len() >= VALUE_PLANS_MAX {
            self.value_plans.clear();
        }
        self.value_plans.push(plan);
    }

    fn update_from_kkt(&mut self, kkt: &CscMatrix<T>, index: &[usize]) {
        if !self.local_cones {
            return;
        }
        let mut buf = [T::zero(); 256];
        for chunk in index.chunks(buf.len()) {
            for (dst, &pos) in buf[..chunk.len()].iter_mut().zip(chunk) {
                *dst = kkt.nzval[pos];
            }
            self.update_values(chunk, &buf[..chunk.len()]);
        }
    }

    fn update_prefix(&mut self, values: &[T]) {
        if self.local_cones {
            self.update_entries(0..values.len(), |i, dst| *dst = values[i]);
        }
    }

    fn scale_values(&mut self, index: &[usize], scale: T) {
        if self.local_cones {
            self.update_entries(index.iter().copied(), |_, value| *value *= scale);
        }
    }

    fn prefer_direct_factor(&self) -> bool {
        if self.negated {
            return false;
        }
        // A local projection leaves just one dense factor and a set
        // of independent diagonal entries. Keep the factor in MPFR.
        if T::IS_MPFR
            && self.trunk.is_empty()
            && self.leaves.len() > 1
            && self.leaves.len() * 2 >= self.n
            && self.leaves.iter().filter(|l| l.ids.len() > 1).count() == 1
        {
            return true;
        }
        // Independent pivots reduce directly to a dense weighted Gram.
        // A generic sparse factor would repeat the elimination serially.
        self.scalar_leaves()
            && dense_scalar_panel(
                self.leaves.len(),
                self.trunk.len(),
                self.leaves.iter().map(|l| l.coupled.len() as u128).sum(),
            )
    }

    fn refactor(&mut self, kkt: &CscMatrix<T>) -> bool {
        // A leaf's first pivot is its unmodified (0, 0) entry. When that is
        // zero the leaf phase fails as well, but only after every other
        // leaf's factor and product (the Zero-cone singletons of an ORE −K
        // before the MPFR shift escalates).
        let reg = super::pivot_rule(&self.settings);
        let zero = self.leaves.iter().any(|leaf| {
            let sign = T::from_i8(leaf.signs[0]).unwrap();
            self.first_entry(leaf, kkt)
                .is_some_and(|d| DenseLeaf::pivot(d, sign, reg, &mut 0) == Err("zero_pivot"))
        });
        let zero = match self.border_world {
            Some(w) => !w.all_true(!zero),
            None => zero,
        };
        self.use_arrow = !zero && self.factor_arrow(kkt);
        if zero && self.fallback_meets_zero(kkt) {
            // As after a failed fallback, no older factor stays in use.
            self.fallback = None;
            return false;
        }
        // When distributed 2D border factorization failed on a huge border
        // whose dense representation exceeds the fallback cap, do not allocate
        // a full replicated QDLDL fallback (which would OOM): return `false` so
        // the outer KKT loop escalates regularization in place on `DistBorder2D`.
        if !self.use_arrow && self.dist_border.is_some() {
            let t = self.trunk.len();
            let dense_bytes = t.saturating_mul(t).saturating_mul(std::mem::size_of::<T>());
            if dense_bytes > dist_border::DIST2D_DENSE_FALLBACK_MAX_BYTES {
                self.fallback = None;
                return false;
            }
        }
        if !self.use_arrow && crate::receipt::profile_requested() {
            eprintln!("ARROW_FALLBACK n={} negated={}", self.n, self.negated);
        }
        self.use_arrow || self.factor_fallback(kkt)
    }

    fn solve_many(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T], cols: usize) {
        if self.negated {
            b.iter_mut().for_each(|v| *v = -*v);
            self.solve_many_unnegated(kkt, x, b, cols);
            b.iter_mut().for_each(|v| *v = -*v);
        } else {
            self.solve_many_unnegated(kkt, x, b, cols);
        }
    }

    fn solve(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]) {
        if self.negated {
            b.iter_mut().for_each(|v| *v = -*v);
            self.solve_unnegated(kkt, x, b);
            b.iter_mut().for_each(|v| *v = -*v);
        } else {
            self.solve_unnegated(kkt, x, b);
        }
    }

    fn set_pool(&mut self, pool: Option<Arc<rayon::ThreadPool>>) {
        if let Some(p) = pool.as_ref() {
            if !self.pool.as_ref().is_some_and(|q| Arc::ptr_eq(p, q)) {
                self.spread(p);
            }
        }
        self.pool = pool;
    }

    fn set_world(&mut self, world: crate::MpiContext) {
        self.border_world = world.world().filter(|w| w.size() > 1);
        // Local structures and all-scalar MPFR arrows use a single exact
        // Gram or dot over every leaf. Keep leaf operations indivisible while
        // still distributing the border factorization via `border_world`.
        let scalar = self.scalar_leaves() && !self.trunk.is_empty();
        self.ranks = world
            .world()
            .filter(|w| w.size() > 1 && !self.local_cones && !scalar)
            .map(|world| {
                let t = self.trunk.len();
                let p = world.size();
                if world.rank() == 0 && crate::receipt::profile_requested() {
                    // Observation only: leaf sizes and coupled border widths.
                    let shape: Vec<(usize, usize)> = self
                        .leaves
                        .iter()
                        .map(|l| (l.ids.len(), l.coupled.len()))
                        .collect();
                    eprintln!("ARROW_LEAVES t={t} shape={shape:?}");
                }
                // Deterministic per-sector balanced greedy LPT bin-packing:
                // groups leaves by coupling sector width `q = coupled.len()`
                // (sorted `q DESC`) and balances `(sector_sum_g, rank_l, rank_b)`
                // WITHIN each sector. Guarantees every border slab (which only
                // intersects specific sectors) sees uniform `Σ g` across all
                // `P` MPI ranks while also keeping `arrow.leaves` (`g³/3 + g²q`)
                // and `admitted` SYRK work balanced to `< 1%`.
                let leaf_costs = |idx: usize| -> (u128, u128) {
                    let g = self.leaves[idx].ids.len() as u128;
                    let q = self.leaves[idx].coupled.len() as u128;
                    let l_flops6 = 2 * g * g * g + 6 * g * g * q;
                    let b_flops6 = 3 * g * q * q;
                    (l_flops6, b_flops6)
                };
                let mut by_sector: std::collections::BTreeMap<std::cmp::Reverse<usize>, Vec<usize>> =
                    std::collections::BTreeMap::new();
                for idx in 0..self.leaves.len() {
                    by_sector
                        .entry(std::cmp::Reverse(self.leaves[idx].coupled.len()))
                        .or_default()
                        .push(idx);
                }
                let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); p];
                let mut rank_l = vec![0u128; p];
                let mut rank_b = vec![0u128; p];
                for mut sector in by_sector.into_values() {
                    sector.sort_unstable_by(|&a, &b| {
                        self.leaves[b]
                            .ids
                            .len()
                            .cmp(&self.leaves[a].ids.len())
                            .then_with(|| a.cmp(&b))
                    });
                    let mut sector_g = vec![0usize; p];
                    for orig in sector {
                        let g = self.leaves[orig].ids.len();
                        let (lw, bw) = leaf_costs(orig);
                        let best_r = (0..p)
                            .min_by_key(|&r| {
                                (
                                    sector_g[r] + g,
                                    rank_l[r] + lw,
                                    rank_b[r] + bw,
                                    r,
                                )
                            })
                            .unwrap();
                        sector_g[best_r] += g;
                        rank_l[best_r] += lw;
                        rank_b[best_r] += bw;
                        buckets[best_r].push(orig);
                    }
                }
                for bucket in &mut buckets {
                    bucket.sort_unstable();
                }
                let mut parts = Vec::with_capacity(p);
                let mut new_order = Vec::with_capacity(self.leaves.len());
                for bucket in buckets {
                    let start = new_order.len();
                    let len = bucket.len();
                    parts.push((start, len));
                    new_order.extend(bucket);
                }
                let mut old_leaves: Vec<Option<Leaf<T>>> =
                    self.leaves.drain(..).map(Some).collect();
                self.leaves = new_order
                    .into_iter()
                    .map(|orig| old_leaves[orig].take().expect("unique leaf index"))
                    .collect();
                for (new_idx, leaf) in self.leaves.iter().enumerate() {
                    for &id in &leaf.ids {
                        self.owner[id] = new_idx;
                    }
                }
                self.value_plans.clear();
                let mut offsets = vec![0];
                for leaf in &self.leaves {
                    offsets.push(offsets.last().unwrap() + leaf.ids.len());
                }
                LeafRanks {
                    world,
                    parts,
                    offsets,
                }
            });
        // Release factor/coupling storage for leaves owned by other MPI ranks
        // and lazily allocate ONLY owned leaves (NUMA-spread on `self.pool`).
        let owned = self.owned_leaves();
        let pool = self.pool.as_deref();
        for (i, leaf) in self.leaves.iter_mut().enumerate() {
            if !owned.contains(&i) {
                leaf.h = Vec::new();
                leaf.b = Vec::new();
                leaf.y = Vec::new();
                leaf.factor.l = Vec::new();
                leaf.factor.dinv = Vec::new();
                leaf.product = Vec::new();
            } else if !self.local_cones {
                leaf.ensure_storage(pool);
            }
        }
        // Enable true 2D block-cyclic distributed border for large multi-rank
        // MPFR arrows (`t >= DIST2D_MIN`, true 2D grid `pr >= 2 && pc >= 2`,
        // non-scalar, non-local-cones).
        let t = self.trunk.len();
        if let Some(dist) = self
            .border_world
            .filter(|w| {
                !self.local_cones
                    && !scalar
                    && T::IS_MPFR
                    && dist_border::qualifies_for::<T>(t, w.size())
            })
            .and_then(|w| dist_border::DistBorder2D::try_new(t, w, pool))
        {
            self.tf.l = Vec::new();
            self.tf.dinv = Vec::new();
            self.border = Vec::new();
            self.dist_border = Some(dist);
            self.dist_factor_active = false;
        } else {
            self.dist_border = None;
            self.dist_factor_active = false;
            if t > 0 && self.tf.l.len() != t * t {
                self.tf.ensure_storage(pool);
            }
        }
    }
}

