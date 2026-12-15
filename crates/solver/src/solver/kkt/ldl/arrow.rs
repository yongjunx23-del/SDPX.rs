#![allow(non_snake_case)]
//! Multi-leaf arrow LDLᵀ solver for quasidefinite KKT systems whose
//! positive-sign variables decompose into several structurally disconnected
//! components.  Each component factors as an independent dense leaf while the
//! negative-sign variables form a small border Schur complement:
//!
//! K = [diag(H_i)  B_i;  B_iᵀ  C],   H_i ≻ 0,   C ≺ 0.
//!
//! Compared to the general sparse QDLDL this trades fill-reducing orderings
//! for dense leaf factorizations that parallelize trivially and reuse the
//! same coupling transforms across refactorizations.  Eligibility is decided
//! once from the structure (stored zeros count as edges); refactor failures
//! delegate to a lazily constructed QDLDL fallback. Local SOC and scalar-bound
//! leaves also admit mixed signs, with explicit signs for the retained border.
use crate::algebra::*;
use crate::solver::core::CoreSettings;
use crate::solver::kkt::direct::{BoxedDirectLDLSolver, DirectLDLSolver};
use crate::solver::kkt::{HasLinearSolverInfo, LinearSolverInfo};
use rayon::prelude::*;
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};

mod dense_leaf;
mod leaf;
mod local_cones;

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
/// Trailing columns below which a split factor step runs serially.
const SPLIT_FACTOR_MIN: usize = 32;
/// Pivots per panel of the split leaf factor (one join per panel).
const FACTOR_PANEL: usize = 8;
/// Wide-type leaves from this order factor recursively
/// ([`DenseLeaf::factor_rec`]); blocks up to `rec_base::<T>()` take exact dots.
/// Precision-aware cutoffs: at <= 256 bits keep the measured 256/128 crossover
/// (so 128-bit `[m, 2m]` ORE leaves and 256-bit `n = 120` leaves stay on
/// parallel exact dots without 3-level micro-GEMM recursion); at >= 512 bits
/// RNS-BLAS wins earlier (`160/64`).
#[cfg(test)]
const REC_FACTOR_MIN: usize = 256;
#[inline]
pub(super) fn rec_factor_min<T: FloatT>() -> usize {
    #[cfg(feature = "cuda")]
    if T::IS_MPFR && T::precision_bits() >= 256 && sdpx_cuda::available() {
        return 128;
    }
    if T::precision_bits() >= 512 {
        160
    } else {
        256
    }
}
#[inline]
pub(super) fn rec_base<T: FloatT>() -> usize {
    #[cfg(feature = "cuda")]
    if T::IS_MPFR && sdpx_cuda::available() {
        if T::precision_bits() >= 512 {
            return 32;
        }
        if T::precision_bits() >= 256 {
            return 64;
        }
    }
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

/// Border positions each group couples to through a stored entry: `owner`
/// maps leaf ids to groups (`usize::MAX` on the border), `local` border ids
/// to their positions.
fn group_couples<T: FloatT>(
    k: &CscMatrix<T>,
    owner: &[usize],
    local: &[usize],
    groups: usize,
    t: usize,
) -> Vec<Vec<bool>> {
    let mut couples = vec![vec![false; t]; groups];
    // In an upper triangle no column before the first change of side
    // can contain a leaf-to-border edge.
    let prefix = owner
        .iter()
        .take_while(|&&g| (g == usize::MAX) == (owner[0] == usize::MAX))
        .count();
    for j in prefix..k.n {
        for &i in &k.rowval[k.colptr[j]..k.colptr[j + 1]] {
            match (owner[i], owner[j]) {
                (x, usize::MAX) if x != usize::MAX => couples[x][local[j]] = true,
                (usize::MAX, y) if y != usize::MAX => couples[y][local[i]] = true,
                _ => {}
            }
        }
    }
    couples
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
    pool: Option<Arc<rayon::ThreadPool>>,
    regularize_count: usize,
    fallback: Option<BoxedDirectLDLSolver<T>>,
    // the caller's ordering for the fallback (None: QDLDL's own AMD)
    fallback_perm: Option<Vec<usize>>,
    // Factors −K ([`Negated`]).
    negated: bool,
    use_arrow: bool,
    local_cones: bool,
    // Local leaves grouped by equal border columns, in leaf order.
    classes: Vec<CouplingClass>,
    border_signs: Vec<i8>,
    cone_panels: Option<local_cones::ConePanels<T>>,
    ranks: Option<LeafRanks>,
    /// Reusable upper-triangle buffers for MPI border reduction (zero per-iter alloc).
    border_send: Vec<T>,
    border_recv: Vec<T>,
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
    /// Eligibility is structural only: connected components of the
    /// positive-sign subgraph become leaves, negative-sign variables become
    /// the border.  Returns `None` when the shape is not exploitable, so the
    /// caller transparently keeps QDLDL. `ldl_nnz` is the sparse LDL factor
    /// size of `k` (0 when unknown); see [`ARROW_MAX_BYTES`].
    pub fn try_new(
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        ldl_nnz: usize,
    ) -> Option<Self> {
        let (groups, trunk, _) = Self::plan(k, signs, ldl_nnz)?;
        Some(Self::from_groups(k, signs, settings, groups, trunk, false))
    }

    /// Dense work estimate of the arrow of `signs`; `None` when ineligible.
    pub fn work(k: &CscMatrix<T>, signs: &[i8], ldl_nnz: usize) -> Option<u128> {
        Self::plan(k, signs, ldl_nnz).map(|(_, _, work)| work)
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
    fn plan(
        k: &CscMatrix<T>,
        signs: &[i8],
        ldl_nnz: usize,
    ) -> Option<(Vec<Vec<usize>>, Vec<usize>, u128)> {
        let n = k.n;
        debug_assert!(k.m == n && signs.len() == n && signs.iter().all(|&s| s == 1 || s == -1));
        if n == 0 {
            return None;
        }
        let mut parent: Vec<usize> = (0..n).collect();
        // The KKT is canonical upper CSC. A homogeneous prefix with the
        // maximum entry count is one clique, including stored zeros.
        let prefix = signs.iter().take_while(|&&s| s == signs[0]).count();
        let mut positive_entries = 0usize;
        let start = if signs[0] < 0 {
            prefix
        } else if k.colptr[prefix] as u128 == prefix as u128 * (prefix as u128 + 1) / 2 {
            parent[..prefix].fill(0);
            positive_entries = k.colptr[prefix];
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
                    positive_entries += 1;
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
        let t = trunk.len();
        let n_pos = (n - t) as u128;
        // Generic arrows no longer store h, b or C (they read the KKT), but
        // admission still counts them: the backend choice is unchanged.
        let (mut cells, mut storage_ok) =
            Self::storage(k, groups.iter().map(|g| g.len()), t, ldl_nnz);
        // Dense work estimates: leaf factorizations ~ sum(g^3)/3, coupling
        // transforms ~ n_pos*t^2/2, trunk factor ~ t^3/3.  Arrow only pays
        // when real dense leaf blocks exist to amortize that dense
        // coupling/trunk work; singleton-leaf structures (e.g. a diagonal
        // positive block in an LP) degenerate to a dense Schur assembly and
        // lose to sparse QDLDL by an order of magnitude.
        let leaf_work: u128 = groups.iter().map(|g| (g.len() as u128).pow(3)).sum();
        let border_work = n_pos * (t as u128).pow(2) + (t as u128).pow(3);
        let mut work_ok = border_work <= 24 * leaf_work.max(1);
        // Sparse single components (e.g. a connected LP) stay on the sparse
        // backend.
        let leaves_ok = groups.len() >= 2
            || groups
                .first()
                .is_some_and(|g| Self::dense_leaf(g.len(), positive_entries));
        // Leaves store B and Y over the border columns they couple to, and
        // their Y solves and Schur products touch only those. A dense leaf's
        // products over its coupled columns are updates any sparse
        // elimination of it performs too (fill passes the leaf's coupled set
        // to each of its rows), so only the dense trunk is at risk, bounded
        // as above. Wide types, whose sparse alternative is serial scalar
        // LDL, admit on these sizes when the full-border bound rejects (BFSS
        // L13 t5: 63 cone leaves over 13156 primal columns, 42% coupled;
        // QDLDL ran one thread). The returned estimate, which orients the
        // arrow, keeps the full form.
        let mut coupled_work = 0u128;
        if T::IS_MPFR
            && leaves_ok
            && (t as u128).pow(3) <= 24 * leaf_work.max(1)
            && (!work_ok || !storage_ok)
        {
            let mut owner = vec![usize::MAX; n];
            let mut local = vec![0usize; n];
            for (gi, g) in groups.iter().enumerate() {
                g.iter().for_each(|&id| owner[id] = gi);
            }
            trunk.iter().enumerate().for_each(|(p, &id)| local[id] = p);
            let couples = group_couples(k, &owner, &local, groups.len(), t);
            let mut coupled_cells = 0u128;
            for (g, flags) in groups.iter().zip(&couples) {
                let (g, q) = (
                    g.len() as u128,
                    flags.iter().filter(|&&c| c).count() as u128,
                );
                coupled_cells += 2 * g * g + 2 * g * q + 8 * g;
                coupled_work += g * q * q;
            }
            cells = coupled_cells + 4 * (t as u128).pow(2) + 8 * n as u128;
            storage_ok = Self::fits(k, cells, ldl_nnz);
            work_ok = true;
        }
        if crate::receipt::profile_requested() {
            // Observation-only grouping stats (plan PR-06): positive-sign
            // components, leaf size spread, border size, leaf-border coupling
            // edges and the dense working-set estimate.
            let mut sizes: Vec<usize> = groups.iter().map(|g| g.len()).collect();
            sizes.sort_unstable();
            let coupling = (prefix..n)
                .flat_map(|j| (k.colptr[j]..k.colptr[j + 1]).map(move |q| (k.rowval[q], j)))
                .filter(|&(i, j)| signs[i] != signs[j])
                .count();
            eprintln!(
                "GROUP_STATS n={n} components={} leaf_min={} leaf_med={} leaf_max={} border={t} coupling_nnz={coupling} dense_mib={:.1} kkt_nnz={} ldl_nnz={ldl_nnz} leaf_work={leaf_work} border_work={border_work} coupled_work={coupled_work} eligible={}",
                groups.len(),
                sizes.first().copied().unwrap_or(0),
                sizes.get(sizes.len() / 2).copied().unwrap_or(0),
                sizes.last().copied().unwrap_or(0),
                cells as f64 * std::mem::size_of::<T>() as f64 / 1048576.0,
                k.nnz(),
                leaves_ok && work_ok && storage_ok,
            );
        }
        if !leaves_ok {
            return None;
        }
        if !work_ok {
            return None;
        }
        if !storage_ok {
            return None;
        }
        Some((groups, trunk, leaf_work + border_work))
    }

    /// The arrow of −K: dense negative-sign blocks (cone Hessians retained
    /// in the KKT, such as operator relative entropy rows) become leaves and
    /// the primal variables the border. LDLᵀ of −K is that of K with D
    /// negated, so values and right-hand sides change sign exactly. A failed
    /// factor falls back to QDLDL in `perm` (the caller's ordering of K).
    pub fn try_negated(
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        perm: Option<Vec<usize>>,
        ldl_nnz: usize,
    ) -> Option<Negated<T>> {
        // A generic arrow reads only the pattern here: refactors negate.
        let signs: Vec<i8> = signs.iter().map(|&s| -s).collect();
        let mut inner = Self::try_new(k, &signs, settings, ldl_nnz)?;
        inner.fallback_perm = perm;
        inner.negated = true;
        Some(Negated { inner })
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
        let mut solver = Self::from_groups(k, signs, settings, vec![leaf], trunk, false);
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
        amd: &super::AmdOrdering,
    ) -> Option<Self> {
        let (perm, iperm, info) = amd;
        let workers = crate::solver::core::worker_budget(settings.max_threads as usize);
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
        let (groups, trunk, work) = Self::plan(k, &pseudo, info.lnz)?;
        let sparse = (info.n_div + info.n_mult_subs_ldl) as f64;
        let admitted = 2. * work as f64 <= sparse * workers as f64;
        if crate::receipt::profile_requested() {
            eprintln!(
                "ETREE_ARROW n={} trunk={} leaves={} work={work} sparse_flops={sparse:.3e} workers={workers} admitted={admitted}",
                k.n,
                trunk.len(),
                groups.len()
            );
        }
        if !admitted {
            return None;
        }
        let mut solver = Self::from_groups(k, signs, settings, groups, trunk, false);
        solver.fallback_perm = Some(perm.clone());
        Some(solver)
    }

    fn from_groups(
        k: &CscMatrix<T>,
        signs: &[i8],
        settings: &CoreSettings<T>,
        groups: Vec<Vec<usize>>,
        trunk: Vec<usize>,
        local_cones: bool,
    ) -> Self {
        let (n, t) = (k.n, trunk.len());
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
        let mut couples = if !local_cones {
            group_couples(k, &owner, &local, groups.len(), t)
        } else {
            Vec::new()
        };
        let leaves: Vec<Leaf<T>> = groups
            .into_iter()
            .enumerate()
            .map(|(gi, g)| {
                let mut leaf = Leaf::new(g);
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
                    leaf.couples = vec![false; t];
                    for &c in &columns[..q] {
                        leaf.couples[c] = true;
                    }
                    leaf.coupled = columns;
                    leaf.coupled.truncate(q);
                } else {
                    leaf.signs = vec![1];
                    leaf.couples = std::mem::take(&mut couples[gi]);
                    leaf.coupled = (0..t).filter(|&j| leaf.couples[j]).collect();
                    leaf.y = vec![T::zero(); leaf.ids.len() * leaf.coupled.len()];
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
            colptr: k.colptr.clone(),
            rowval: k.rowval.clone(),
            signs: signs.to_vec(),
            settings: settings.clone(),
            n,
            border_signs: trunk.iter().map(|&i| signs[i]).collect(),
            trunk,
            owner,
            local,
            leaves,
            c: if local_cones {
                vec![T::zero(); t * t]
            } else {
                Vec::new()
            },
            tf: DenseLeaf::new(t, FORWARD_BLOCK),
            tx: vec![T::zero(); t],
            batch_tx: Vec::new(),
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
            border_send: Vec::new(),
            border_recv: Vec::new(),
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

    /// Generic MPFR arrows whose owned leaves are all scalar: each coupling
    /// sum is one exact dot over the leaves (one rounding per border entry
    /// instead of one per leaf).
    fn scalar_leaves(&self, owned: std::ops::Range<usize>) -> bool {
        T::IS_MPFR && !self.local_cones && self.leaves[owned].iter().all(|l| l.ids.len() == 1)
    }

    fn reg(&self) -> Option<(T, T)> {
        self.settings.dynamic_regularization_enable.then_some((
            self.settings.dynamic_regularization_eps,
            self.settings.dynamic_regularization_delta,
        ))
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
        let reg = self.reg();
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
        // Every value the arrow factors is a KKT entry.
        let finite = match &self.pool {
            Some(pool) => pool.install(|| kkt.nzval.par_chunks(1 << 16).all(|v| v.is_finite())),
            None => kkt.nzval.is_finite(),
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
        let reg = self.reg();
        let t = self.trunk.len();
        let owned = self.owned_leaves();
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
            if !self.local_cones {
                let leaves = &self.leaves[owned.clone()];
                let mut eligible: Vec<usize> = (0..leaves.len())
                    .filter(|&k| residue_contribution(&leaves[k]))
                    .collect();
                let total: f64 = eligible.iter().map(|&k| product_work(&leaves[k])).sum();
                eligible.retain(|&k| !wide_product(product_work(&leaves[k]), total, threads));
                eligible.sort_by(|&a, &b| {
                    product_work(&leaves[b]).total_cmp(&product_work(&leaves[a]))
                });
                let mut bytes = 0;
                for k in eligible {
                    bytes += contribution_bytes(&leaves[k]);
                    if bytes > BATCH_WORK_BYTES {
                        break;
                    }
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
            let ways = |l: &Leaf<T>| if product_work(l) >= share { threads } else { 1 };
            // Counts are diagnostic only; no per-leaf counter buffer is needed.
            let count = AtomicUsize::new(0);
            // Lanes serve a leaf that splits its factor (a straggler, whose
            // joins would let waiting workers steal whole leaves) and the
            // in-phase products; balanced leaves keep the parallel iterator
            // (binary64 nb, 797 leaves of g ≤ 6 on two workers: lanes cost
            // +1.3%). Lanes take every worker, so a factor running inside the
            // pool (owner blocks of an in-process partitioned solve) keeps the
            // parallel iterator too: two broadcasts there could wait on each
            // other through the board.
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
                            let result = leaf.refactor(reg, &mut n, split, split_factor, source);
                            if n != 0 {
                                count.fetch_add(n, Ordering::Relaxed);
                            }
                            result
                        })
                });
                self.regularize_count += count.into_inner();
                ok.is_ok()
            } else {
                // One lane per worker claims leaves, largest first. Leaves are
                // not pool tasks, so a worker waiting inside one leaf's split
                // work steals other leaves' inner pieces, never a whole leaf
                // (BFSS L11u: over a parallel iterator, g = 10 leaves spent 4 s
                // in their Y solves and 1785 leaves' factors 3–9 s). Leaves post
                // their split work on the board, where lanes out of leaves help
                // until every leaf is done: a poster never waits in a join.
                let cost = |l: &Leaf<T>| (l.ids.len() as f64).powi(3) + product_work(l);
                let mut order: Vec<(&mut Leaf<T>, bool)> = self.leaves[owned.clone()]
                    .iter_mut()
                    .zip(admitted)
                    .collect();
                order.sort_by(|a, b| cost(b.0).total_cmp(&cost(a.0)));
                let order: Vec<(std::sync::Mutex<&mut Leaf<T>>, bool)> = order
                    .into_iter()
                    .map(|(leaf, admit)| (std::sync::Mutex::new(leaf), admit))
                    .collect();
                let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
                let (entered, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
                pool.broadcast(|_| {
                    // No leaf starts before every worker runs its lane. Rayon
                    // queues the broadcast job per worker, one after another,
                    // and a waiting join takes it: a worker that stole a
                    // leaf's split piece before its job arrived would run its
                    // lane above that piece and wait for all leaves forever
                    // (L10/128 at 16 threads: about one run in 30 hung).
                    // Until then the pool holds no other job, so every lane
                    // starts at the bottom of its worker's stack.
                    entered.fetch_add(1, Ordering::AcqRel);
                    while entered.load(Ordering::Acquire) < threads {
                        std::thread::yield_now();
                    }
                    let _offer = sdpx_arithmetic::inner_parallel::board::Offer::enter();
                    while !failed.load(Ordering::Relaxed) {
                        let Some((slot, admit)) = order.get(next.fetch_add(1, Ordering::Relaxed))
                        else {
                            break;
                        };
                        let leaf: &mut Leaf<T> = &mut slot.lock().unwrap();
                        let mut n = 0;
                        let split_factor = split_factor(leaf.ids.len());
                        let result = leaf.refactor(reg, &mut n, split, split_factor, source);
                        if n != 0 {
                            count.fetch_add(n, Ordering::Relaxed);
                        }
                        if result.is_ok() && *admit {
                            leaf.product = crate::algebra::with_split_hint(ways(leaf), || {
                                contribution_product(leaf, None)
                            });
                        }
                        if result.is_err() {
                            failed.store(true, Ordering::Relaxed);
                        }
                        finished.fetch_add(1, Ordering::Release);
                    }
                    while finished.load(Ordering::Acquire) < order.len()
                        && !failed.load(Ordering::Relaxed)
                    {
                        if sdpx_arithmetic::inner_parallel::board::help() {
                            continue;
                        }
                        if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
                            std::thread::yield_now();
                        }
                    }
                });
                self.regularize_count += count.into_inner();
                !failed.into_inner()
            }
        } else {
            let count = &mut self.regularize_count;
            self.leaves[owned.clone()]
                .iter_mut()
                .try_for_each(|leaf| leaf.refactor(reg, count, false, false, source))
                .is_ok()
        };
        crate::receipt::finish("arrow.leaves", timer);
        let leaves_ok = match &self.ranks {
            Some(ranks) => ranks.world.all_true(leaves_ok),
            None => leaves_ok,
        };
        if !leaves_ok {
            for leaf in &mut self.leaves {
                leaf.product = Vec::new();
            }
            return false;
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
            let timer = crate::receipt::start();
            subtract_contributions(
                &mut self.leaves[owned],
                &mut self.tf.l,
                t,
                self.pool.as_deref(),
            );
            if self.ranks.is_none() {
                match &self.pool {
                    Some(pool) => pool.install(|| mirror_upper(&mut self.tf.l, t, true)),
                    None => mirror_upper(&mut self.tf.l, t, false),
                }
            }
            crate::receipt::finish("arrow.contribution", timer);
        }
        if let Some(ranks) = &self.ranks {
            let timer = crate::receipt::start();
            let s = &mut self.tf.l;
            let tri_len = t * (t + 1) / 2;
            self.border_send.resize(tri_len, T::zero());
            self.border_recv.resize(tri_len, T::zero());
            if let Some(pool) = self.pool.as_deref().filter(|_| t >= 128) {
                let send_ptr = Base(self.border_send.as_mut_ptr());
                let send_ref = &send_ptr;
                let s_ro: &[T] = s;
                pool.install(|| {
                    s_ro.par_chunks(t).enumerate().for_each(|(j, s_col)| {
                        let off = j * (j + 1) / 2;
                        // SAFETY: disjoint `[off, off + j + 1)` slices per column `j`.
                        let dst =
                            unsafe { std::slice::from_raw_parts_mut(send_ref.0.add(off), j + 1) };
                        dst.copy_from_slice(&s_col[..=j]);
                    });
                });
            } else {
                for (j, s_col) in s.chunks(t).enumerate() {
                    let off = j * (j + 1) / 2;
                    self.border_send[off..off + j + 1].copy_from_slice(&s_col[..=j]);
                }
            }
            ranks.sum(
                &self.border_send,
                &mut self.border_recv,
                self.pool.as_deref(),
            );
            let recv: &[T] = &self.border_recv;
            if let Some(pool) = self.pool.as_deref().filter(|_| t >= 128) {
                pool.install(|| {
                    s.par_chunks_mut(t).enumerate().for_each(|(j, s_col)| {
                        let off = j * (j + 1) / 2;
                        s_col[..=j].copy_from_slice(&recv[off..off + j + 1]);
                    });
                    mirror_upper(s, t, true);
                });
            } else {
                let mut p = 0;
                for j in 0..t {
                    for i in 0..=j {
                        let v = recv[p];
                        s[i + j * t] = v;
                        s[j + i * t] = v;
                        p += 1;
                    }
                }
            }
            crate::receipt::finish("arrow.border_sum", timer);
        }
        self.factor_border()
    }

    fn factor_border(&mut self) -> bool {
        let reg = self.reg();
        let mut border_count = 0usize;
        let timer = crate::receipt::start();
        // Every pool thread is idle during the border factor.
        let tf = &mut self.tf;
        // Wide types factor as leaves do: exact dots, recursive residue
        // products from `REC_FACTOR_MIN` (BFSS L13 t5: 13156 border columns).
        let signs = &self.border_signs;
        let factor = |tf: &mut DenseLeaf<T>, count: &mut usize, split: bool| {
            if T::IS_MPFR {
                tf.factor_loaded(None, signs, reg, count, split)
            } else {
                tf.factor_signed_loaded(signs, reg, count, split)
            }
        };
        let ok = match &self.pool {
            Some(pool) if tf.n >= f64_scaled::<T>(SPLIT_BORDER_FACTOR_MIN, 8) => {
                pool.install(|| factor(tf, &mut border_count, true))
            }
            _ => factor(tf, &mut border_count, false),
        }
        .is_ok();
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
        if self.fallback.is_none() {
            let solver: BoxedDirectLDLSolver<T> =
                Box::new(super::qdldl::QDLDLDirectLDLSolver::new(
                    &matrix,
                    &self.signs,
                    &self.settings,
                    self.fallback_perm.clone(),
                ));
            self.fallback = Some(solver);
        }
        let solver = self.fallback.as_mut().unwrap();
        // The fallback's internal permuted copy must observe the current
        // values, including the caller's temporary regularization shifts.
        solver.update_prefix(&matrix.nzval);
        solver.set_pool(self.pool.clone());
        // A failed fallback would keep its whole sparse factor for the rest
        // of the solve (Hubbard all3 at 128 bits: 6.2 GiB).
        let ok = solver.refactor(&matrix);
        if !ok {
            self.fallback = None;
        }
        ok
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
        let scalar = self.scalar_leaves(owned.clone());
        let leaves = &self.leaves;
        let partial = self.ranks.as_ref().is_some_and(|r| !r.is_root());
        let couple = |(j, v): (usize, &mut T)| {
            *v = if partial { T::zero() } else { b[self.trunk[j]] };
            if self.local_cones {
                *v -= T::dot_fma(class_terms(&self.classes, leaves, j, |leaf, i| &leaf.v[i]));
            } else if scalar {
                *v -= T::dot_fma(
                    leaves[owned.clone()]
                        .iter()
                        .filter(|l| l.couples[j])
                        .map(|l| (&l.y[l.column(j)], &l.v[0])),
                );
            } else {
                for leaf in leaves[owned.clone()].iter().filter(|l| l.couples[j]) {
                    let (g, p) = (leaf.ids.len(), leaf.column(j));
                    *v -= T::dot_slices(&leaf.y[p * g..(p + 1) * g], &leaf.v[..g]);
                }
            }
        };
        match &self.pool {
            Some(pool) if t > 1 => {
                pool.install(|| self.tx.par_iter_mut().enumerate().for_each(couple))
            }
            _ => self.tx.iter_mut().enumerate().for_each(couple),
        }
        if let Some(ranks) = &self.ranks {
            let local = self.tx.clone();
            ranks.sum(&local, &mut self.tx, self.pool.as_deref());
        }
        crate::receipt::finish("arrow.couple", timer);
        let timer = crate::receipt::start();
        self.tf.solve_pooled(&mut self.tx, self.pool.as_deref());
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

/// [`ArrowLDLSolver::try_negated`]: an arrow factor of −K solving K x = b.
pub struct Negated<T: FloatT> {
    inner: ArrowLDLSolver<T>,
}

impl<T: FloatT> Negated<T> {
    fn negated_solve(&mut self, b: &mut [T], solve: impl FnOnce(&mut ArrowLDLSolver<T>, &mut [T])) {
        b.iter_mut().for_each(|v| *v = -*v);
        solve(&mut self.inner, b);
        b.iter_mut().for_each(|v| *v = -*v);
    }
}

impl<T: FloatT> HasLinearSolverInfo for Negated<T> {
    fn linear_solver_info(&self) -> LinearSolverInfo {
        let mut info = self.inner.linear_solver_info();
        info.name = format!("negated_{}", info.name);
        info
    }
}

// The inner generic arrow reads −K from the KKT at each refactor, so the
// caller's value updates need no routing.
impl<T: FloatT> DirectLDLSolver<T> for Negated<T> {
    fn update_values(&mut self, _index: &[usize], _values: &[T]) {}
    fn update_from_kkt(&mut self, _kkt: &CscMatrix<T>, _index: &[usize]) {}
    fn update_prefix(&mut self, _values: &[T]) {}

    fn scale_values(&mut self, _index: &[usize], _scale: T) {}

    fn solve(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]) {
        self.negated_solve(b, |s, b| s.solve(kkt, x, b));
    }

    fn solve_many(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T], cols: usize) {
        self.negated_solve(b, |s, b| s.solve_many(kkt, x, b, cols));
    }

    fn refactor(&mut self, kkt: &CscMatrix<T>) -> bool {
        self.inner.refactor(kkt)
    }

    fn set_pool(&mut self, pool: Option<Arc<rayon::ThreadPool>>) {
        self.inner.set_pool(pool);
    }

    fn set_world(&mut self, world: crate::MpiContext) {
        self.inner.set_world(world);
    }
}

impl<T: FloatT> HasLinearSolverInfo for ArrowLDLSolver<T> {
    fn linear_solver_info(&self) -> LinearSolverInfo {
        if !self.use_arrow {
            if let Some(solver) = &self.fallback {
                return solver.linear_solver_info();
            }
        }
        LinearSolverInfo {
            name: if self.local_cones {
                "local_cone_arrow"
            } else {
                "arrow"
            }
            .to_string(),
            threads: self.pool.as_ref().map_or(1, |p| p.current_num_threads()),
            direct: true,
            nnzA: self.rowval.len(),
            nnzL: self
                .leaves
                .iter()
                .map(|l| l.ids.len() * (l.ids.len() + 1) / 2)
                .sum::<usize>()
                + self.trunk.len() * (self.trunk.len() + 1) / 2,
        }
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
        self.use_arrow = false;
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

    fn refactor(&mut self, kkt: &CscMatrix<T>) -> bool {
        // A leaf's first pivot is its unmodified (0, 0) entry. When that is
        // zero the leaf phase fails as well, but only after every other
        // leaf's factor and product (the Zero-cone singletons of an ORE −K
        // before the MPFR shift escalates).
        let reg = self.reg();
        let zero = self.leaves.iter().any(|leaf| {
            let sign = T::from_i8(leaf.signs[0]).unwrap();
            self.first_entry(leaf, kkt)
                .is_some_and(|d| DenseLeaf::pivot(d, sign, reg, &mut 0) == Err("zero_pivot"))
        });
        self.use_arrow = !zero && self.factor_arrow(kkt);
        if zero && self.fallback_meets_zero(kkt) {
            // As after a failed fallback, no older factor stays in use.
            self.fallback = None;
            return false;
        }
        self.use_arrow || self.factor_fallback(kkt)
    }

    fn solve_many(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T], cols: usize) {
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
        let scalar = self.scalar_leaves(owned.clone());
        let tx = &mut self.batch_tx;
        let (leaves, trunk) = (&self.leaves, &self.trunk);
        let rhs: &[T] = b;
        let partial = self.ranks.as_ref().is_some_and(|r| !r.is_root());
        let couple = |(j, row): (usize, &mut [T])| {
            for (c, v) in row.iter_mut().enumerate() {
                *v = if partial {
                    T::zero()
                } else {
                    rhs[c * n + trunk[j]]
                };
            }
            if self.local_cones {
                for (c, v) in row.iter_mut().enumerate() {
                    *v -= T::dot_fma(class_terms(&self.classes, leaves, j, |leaf, i| {
                        &leaf.batch_v[i * cols + c]
                    }));
                }
            } else if scalar {
                for (c, v) in row.iter_mut().enumerate() {
                    *v -= T::dot_fma(
                        leaves[owned.clone()]
                            .iter()
                            .filter(|l| l.couples[j])
                            .map(|l| (&l.y[l.column(j)], &l.batch_v[c])),
                    );
                }
            } else {
                for leaf in leaves[owned.clone()].iter().filter(|l| l.couples[j]) {
                    let (g, p) = (leaf.ids.len(), leaf.column(j));
                    for (c, v) in row.iter_mut().enumerate() {
                        *v -= T::dot_fma(
                            (0..g).map(|i| (&leaf.y[i + p * g], &leaf.batch_v[i * cols + c])),
                        );
                    }
                }
            }
        };
        match &self.pool {
            Some(pool) if t > 1 => {
                pool.install(|| tx.par_chunks_mut(cols).enumerate().for_each(couple))
            }
            _ => tx.chunks_mut(cols).enumerate().for_each(couple),
        }
        if let Some(ranks) = &self.ranks {
            let local = tx.clone();
            ranks.sum(&local, tx, self.pool.as_deref());
        }
        crate::receipt::finish("many.couple", prof);
        let prof = crate::receipt::start();
        // Fewer trunk columns than workers: each column also splits its
        // sweeps over the pool (BFSS L13 t5: two columns of 13156 took 13.6 s
        // on two workers). Otherwise independent column chunks share the
        // pool. Every column keeps the serial per-column order.
        let tf = &self.tf;
        match self
            .pool
            .as_ref()
            .filter(|p| p.current_num_threads() > 1 && t >= f64_scaled::<T>(2 * FORWARD_BLOCK, 16))
        {
            Some(pool) if cols < pool.current_num_threads() => {
                pool.install(|| tf.chunked(tx, cols, cols, |tf, x, _| tf.solve_blocked(x)))
            }
            Some(pool) => {
                let chunks = pool.current_num_threads();
                pool.install(|| tf.chunked(tx, cols, chunks, DenseLeaf::solve_many))
            }
            None => tf.solve_many(tx, cols),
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

    fn solve(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]) {
        if !self.use_arrow {
            match self.fallback.as_mut() {
                Some(f) => f.solve(kkt, x, b),
                None => x.fill(T::nan()),
            }
            return;
        }
        self.solve_arrow(x, b);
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
        // Local structures keep their replicated assembly.
        self.ranks = world
            .world()
            .filter(|w| w.size() > 1 && !self.local_cones)
            .map(|world| {
                let t = self.trunk.len();
                // Leaf work: contribution g·t²/2, Y = L⁻¹B g²·t/2, factor
                // g³/3. Measured on Λ27, the full border width balances ranks
                // better than shape-fitted models (exact-dot cost per term
                // also varies with the values).
                let tw = t as u64;
                let costs: Vec<u64> = self
                    .leaves
                    .iter()
                    .map(|l| {
                        let g = l.ids.len() as u64;
                        g.saturating_mul(3 * tw * tw + 3 * g * tw + 2 * g * g)
                            .max(1)
                    })
                    .collect();
                if world.rank() == 0 && crate::receipt::profile_requested() {
                    // Observation only: leaf sizes and coupled border widths.
                    let shape: Vec<(usize, usize)> = self
                        .leaves
                        .iter()
                        .map(|l| (l.ids.len(), l.coupled.len()))
                        .collect();
                    eprintln!("ARROW_LEAVES t={t} shape={shape:?}");
                }
                let mut offsets = vec![0];
                for leaf in &self.leaves {
                    offsets.push(offsets.last().unwrap() + leaf.ids.len());
                }
                LeafRanks {
                    world,
                    parts: crate::mpi::cost_ranges(&costs, world.size()),
                    offsets,
                }
            });
    }
}

#[cfg(test)]
mod tests;
