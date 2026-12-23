//! Condensation of PSD/orthant rows beneath the existing embedding solver.
//!
//! Adapted from SDPX.jl's kktsolver_condensed.jl and condensed_schur.jl.
//! The retained system uses Clarabel's existing LDL shifts and refinement.
//! No equality rows are inverted or removed, and residual refinement below
//! uses the original augmented operator, not the regularized Schur matrix.
#![allow(non_snake_case)]

use super::{
    direct::{DirectLDLKKTSolver, KktPrimal},
    HasLinearSolverInfo, KKTSolver, LinearSolverInfo,
};
use crate::algebra::*;
use crate::solver::{cones::*, core::CoreSettings};
use crate::solver::{SampledOperator, SampledSchurWorkspace, SampledWorkspace};
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Entry {
    position: usize,
    i: usize,
    j: usize,
}
struct Column {
    index: usize,
    entries: Vec<Entry>,
    sparse: bool,
    // In a sparse Schur, the pair belongs to the later global CSC column.
    // Its offset fits u32 even when the whole triangle exceeds 2^32 entries.
    schur_start: usize,
    schur_positions: Vec<u32>,
}

impl Column {
    #[inline(always)]
    fn schur_position(&self, left: &Self, a: usize) -> usize {
        if self.schur_positions.is_empty() {
            triangular_number(self.index.max(left.index)) + self.index.min(left.index)
        } else {
            self.schur_start.max(left.schur_start) + self.schur_positions[a] as usize
        }
    }
}

struct PsdBlock<T> {
    // Fixed-precision immutable constant shared by serial and parallel assembly.
    sqrt2: T,
    R: Matrix<T>,
    Rinv: Matrix<T>,
    G: Matrix<T>,
    Ginv: Matrix<T>,
    // Residues of Rinv / G / Ginv reused by every congruence of an iteration.
    rinv_cache: ResidueCache,
    g_cache: ResidueCache,
    ginv_cache: ResidueCache,
    columns: Vec<Column>,
    schur_values: Vec<T>,
    // Local columns in destination CSC order; built only for pooled publish.
    schur_columns: Vec<u32>,
    kind: PsdKind<T>,
}

// A block owns exactly one assembly plan. The scaling factors, destinations
// and publication buffers are common to both representations.
enum PsdKind<T> {
    Explicit(ExplicitPsd<T>),
    Sampled(SampledPsd<T>),
}

impl<T> PsdKind<T> {
    fn sampled(&self) -> Option<&SampledPsd<T>> {
        match self {
            Self::Sampled(s) => Some(s),
            Self::Explicit(_) => None,
        }
    }

    fn explicit_mut(&mut self) -> &mut ExplicitPsd<T> {
        let Self::Explicit(e) = self else {
            unreachable!("explicit PSD assembly")
        };
        e
    }
    fn explicit(&self) -> &ExplicitPsd<T> {
        let Self::Explicit(e) = self else {
            unreachable!("explicit PSD assembly")
        };
        e
    }
}

struct ExplicitPsd<T> {
    sparse_column_lanes: Vec<usize>,
    dense_indices: Vec<usize>,
    column_groups: Vec<Vec<usize>>,
    dense_representatives: Vec<usize>,
    // Sorted (representative, alias) pairs; singleton coefficients need no entries.
    coefficient_aliases: Vec<(usize, usize)>,
    coefficient_plan_valid: bool,
    dense_column_map: Vec<usize>,
    dense_vectors: Vec<T>,
    dense_row_first: Vec<usize>,
    // Distinct packed coordinates needed through each left column, in assembly order.
    wide_prefix_reads: Vec<usize>,
    dense_row_offsets: Vec<usize>,
    dense_acc: Vec<T>,
    coefficient_support: Vec<Vec<usize>>,
    // One reusable panel set per dense-transform lane (see `transform_chunk`).
    transform_lanes: Vec<TransformPanels<T>>,
    // Per-column plan for W = Ginv*A: (output col q, source row p, entry)
    // sorted so each output column accumulates in ascending p, matching the
    // GEMM inner-product order bitwise.
    axpy_plans: Vec<Vec<(u32, u32, u32)>>,
    // High-precision batched dense Schur cache (`V = [svec(Ginv·A_d·Ginv)]`,
    // `Gram = upper(Vᵀ · A_blk)` with constant `A_blk` cached across iterations).
    mpfr_a_blk: Vec<T>,
    mpfr_a_cache: ResidueCache,
    mpfr_a_ready: bool,
    mpfr_v_blk: Vec<T>,
    mpfr_gram: Vec<T>,
}

struct SampledPsd<T> {
    mat3c: Matrix<T>,
    // svec of W·z of the last fused recovery above binary64: the matrix its
    // congruence z = Rinvᵀ·M·Rinv started from.
    preimage: Vec<T>,

    operator: Arc<SampledOperator<T>>,
    block: usize,
    work: SampledSchurWorkspace<T>,
    pair_lanes: Vec<usize>,
    adjoint: Vec<T>,
}

impl<T: FloatT> SampledPsd<T> {
    fn new(operator: &Arc<SampledOperator<T>>, block: usize) -> Self {
        let basis = &operator.blocks()[block];
        Self {
            work: SampledSchurWorkspace::new(basis),
            mat3c: Matrix::zeros((basis.side(), basis.side())),
            preimage: Vec::new(),
            pair_lanes: Vec::new(),
            adjoint: Vec::new(),
            operator: Arc::clone(operator),
            block,
        }
    }
}

// Immutable scaling snapshots with private arithmetic scratch. These are
// operator data, not another cone/solver state machine. Retained cone Hessians
// use the same formulas as their existing mul_Hs implementations.

/// Per-block row-major entries `(column, A position)` for eliminated orthants,
/// short SOCs, and 2×2 PSDs: either zero-copy slices into the shared
/// `Arc<SparseGraph>` of `A` or owned inline lists (for compact sampled `A`).
#[derive(Clone)]
pub(super) enum BlockRows {
    Inline(Vec<Vec<(usize, usize)>>),
    Shared(Arc<crate::algebra::sparse_parallel::SparseGraph>, usize),
}

impl BlockRows {
    #[inline]
    pub(super) fn num_rows(&self) -> usize {
        match self {
            Self::Inline(rows) => rows.len(),
            Self::Shared(_, n) => *n,
        }
    }

    #[inline]
    pub(super) fn row_len(&self, block_start: usize, local_row: usize) -> usize {
        match self {
            Self::Inline(rows) => rows[local_row].len(),
            Self::Shared(graph, _) => graph.row_entries(block_start + local_row).len(),
        }
    }

    #[inline]
    pub(super) fn for_each(
        &self,
        block_start: usize,
        local_row: usize,
        mut f: impl FnMut(usize, usize),
    ) {
        match self {
            Self::Inline(rows) => {
                for &(col, pos) in &rows[local_row] {
                    f(col, pos);
                }
            }
            Self::Shared(graph, _) => {
                for e in graph.row_entries(block_start + local_row) {
                    f(e.column as usize, e.position as usize);
                }
            }
        }
    }
}

enum Scaling<T> {
    Psd(Box<PsdBlock<T>>),
    Orthant {
        w: Vec<T>,
        rows: BlockRows,
    },
    Zero,
    Soc {
        w: Vec<T>,
        eta: T,
    },
    /// An eliminated second-order cone: its rows enter the Schur complement
    /// as `W⁻¹A_k` (entries `(column, A position)` per row).
    SocElim {
        w: Vec<T>,
        eta: T,
        rows: BlockRows,
    },
    /// An eliminated 2×2 PSD cone (3 svec rows): enters the Schur complement
    /// through its explicit 3×3 `W⁻¹` map built from `Rinv` (column-major).
    Psd2Elim {
        r: [T; 4],
        rinv: [T; 4],
        rows: BlockRows,
    },
    /// A retained operator relative entropy cone: a copy of its factored
    /// scaling for products with Hs (the reduced solver reads the cone).
    Ore(Box<OpRelEntropyCone<T>>),
    /// An eliminated operator relative entropy cone (`n >= 4`, single-process):
    /// contributes `μ Zᵀ Z` to the primal Schur complement without forming `S₀⁻¹`.
    OreElim(Box<OreElimBlock<T>>),
    OreLimit(Box<OpRelEntropyLimitCone<T>>),
}
struct Block<T> {
    rows: Range<usize>,
    scaling: Scaling<T>,
    /// Last measured seconds per scaling action (condense, recover, apply),
    /// used to give expensive blocks extra workers (SDPB-style measured
    /// load balancing); 0 until the action has run once.
    cost: [f64; 3],
    /// Workers granted to this block for the next call of each action.
    ways: [usize; 3],
    /// Last measured seconds of this block's update (`sync`), for ordering
    /// the queued update pass.
    sync_cost: f64,
}

/// Group ordinary PSD blocks whose coefficient matrices occupy the same global
/// columns. Hashes select candidates; equality uses the full working precision.
fn matching_psd_blocks<T: FloatT>(blocks: &[Block<T>], values: &[T]) -> Vec<(usize, usize)> {
    use std::hash::{Hash, Hasher};
    let mut shapes = HashMap::<_, Vec<_>>::new();
    for (i, block) in blocks.iter().enumerate() {
        if let Scaling::Psd(p) = &block.scaling {
            if p.kind.sampled().is_none() && !p.columns.is_empty() {
                shapes
                    .entry((p.Ginv.nrows(), p.columns.len()))
                    .or_default()
                    .push((i, p));
            }
        }
    }
    let mut matches = Vec::new();
    for group in shapes.values().filter(|g| g.len() > 1) {
        let mut seen = HashMap::<u64, Vec<(usize, &PsdBlock<T>)>>::new();
        for &(i, p) in group {
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            for col in &p.columns {
                col.index.hash(&mut hash);
                col.entries.len().hash(&mut hash);
                for e in &col.entries {
                    (e.i, e.j).hash(&mut hash);
                    values[e.position]
                        .to_f64()
                        .map(f64::to_bits)
                        .hash(&mut hash);
                }
            }
            let bucket = seen.entry(hash.finish()).or_default();
            let same_columns = |q: &PsdBlock<T>| {
                p.columns.iter().zip(&q.columns).all(|(a, b)| {
                    a.index == b.index
                        && a.entries.len() == b.entries.len()
                        && a.entries.iter().zip(&b.entries).all(|(x, y)| {
                            (x.i, x.j) == (y.i, y.j)
                                && same_scalar(values[x.position], values[y.position])
                        })
                })
            };
            if let Some(&(j, _)) = bucket.iter().find(|(_, q)| same_columns(q)) {
                matches.push((i, j));
            } else {
                bucket.push((i, p));
            }
        }
    }
    matches
}

// The in-place assembler visits PSD cones in order. It needs one set
// of transform vectors and worker panels for the entire solve.
type TransformWorkspace<T> = (Vec<T>, Vec<TransformPanels<T>>);

pub(crate) struct CondensedKKTSolver<T: FloatT> {
    transform_workspace: TransformWorkspace<T>,
    ore_workspace: ore::OreWorkspace<T>,
    matching_psd: Option<Vec<(usize, usize)>>,
    n: usize,
    m: usize,
    P: CscMatrix<T>,
    /// Owned copy of `A` when constructed standalone or for compact sampled `A`.
    /// `None` when constructed via `new_borrowing_a`, where `DefaultKKTSystem`
    /// supplies `&data.A` directly without duplicating the matrix.
    A: Option<CscMatrix<T>>,
    /// Shared immutable CSR row graph of `A` (reused for `SparseParallel`).
    shared_graph: Option<Arc<crate::algebra::sparse_parallel::SparseGraph>>,
    blocks: Vec<Block<T>>,
    /// Schur plan of the orthant and eliminated SOC rows (first assembly).
    eliminated: Option<EliminatedRows<T>>,
    projected: Option<Projected<T>>,
    /// Binary64 products with A through a dense panel of its dense columns.
    a_panel: Option<DenseColumns<T>>,
    retained_indices: Vec<usize>,
    retained_rows: Vec<usize>,
    schur_nnz: usize,
    reduced: DirectLDLKKTSolver<T>,
    b: Vec<T>,
    x: Vec<T>,
    error: Vec<T>,
    candidate: Vec<T>,
    /// Continue stalled outer refinements with GMRES-IR (`refine_further`).
    gmres_continuation: bool,
    batch_rhs: Vec<T>,
    batch_out: Vec<T>,
    batch_mats: Vec<Matrix<T>>,
    scaled_solutions: Vec<T>,
    scaled_valid: Vec<bool>,
    // Per column: W·z of the fused sampled PSD blocks (`PsdBlock::preimage`)
    // when no refinement correction changed z, and the blocks they cover.
    preimages: Vec<Vec<T>>,
    preimage_valid: Vec<bool>,
    preimage_blocks: Vec<bool>,
    workx: Vec<T>,
    workz: Vec<T>,
    workh: Vec<T>,
    // The last aligned MPI residual left only this rank's rows of workh.
    workh_partial: bool,
    // Rows holding sampled linear entries outside zero blocks (cached):
    // the aligned prepare republishes their scaled values.
    linear_scaled_rows: Option<Vec<usize>>,
    retained_rhs: Vec<T>,
    pool: Option<Arc<rayon::ThreadPool>>,
    parallel_assembly: bool,
    plan_threads: usize,
    scaling_lanes: Vec<usize>,
    scaling_tiles: usize,
    scaling_workers: usize,
    inner_schur: bool,
    inner_sampled: Option<usize>,
    sampled: Option<(Arc<SampledOperator<T>>, SampledWorkspace<T>)>,
    sparse_products: Option<crate::algebra::sparse_parallel::SparseParallel>,
    counters: crate::solver::kkt::SolveCounters,
}

impl<T: FloatT> CondensedKKTSolver<T> {
    pub(crate) fn auto_plan(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
    ) -> (bool, Option<usize>) {
        selector::auto_plan(P, A, cones, settings)
    }

    #[cfg(test)]
    pub(crate) fn new(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        types: &[SupportedConeT],
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
    ) -> Self {
        Self::new_with_operator(P, A, types, cones, settings, None, None)
    }

    fn mpi_world(&self) -> Option<crate::mpi::World> {
        crate::mpi::World::get()
    }

    /// Keep explicit PSD values unless every PSD uses a sampled operator.
    /// `border` is the retained SOC chosen in the same symbolic pass as the form.
    #[cfg(test)]
    pub(crate) fn new_with_operator(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        types: &[SupportedConeT],
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
        operator: Option<Arc<SampledOperator<T>>>,
        border: Option<usize>,
    ) -> Self {
        Self::build(P, A, types, cones, settings, operator, border, None, true)
    }

    /// Construct a condensed solver that borrows `&data.A` during solve/update
    /// and shares `shared_graph` with `DefaultResiduals`, eliminating both the
    /// duplicate CSC copy of `A` and per-block row-entry copies.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_borrowing_a(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        types: &[SupportedConeT],
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
        operator: Option<Arc<SampledOperator<T>>>,
        border: Option<usize>,
        shared_graph: Option<Arc<crate::algebra::sparse_parallel::SparseGraph>>,
    ) -> Self {
        Self::build(P, A, types, cones, settings, operator, border, shared_graph, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        types: &[SupportedConeT],
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
        operator: Option<Arc<SampledOperator<T>>>,
        border: Option<usize>,
        shared_graph: Option<Arc<crate::algebra::sparse_parallel::SparseGraph>>,
        own_full_a: bool,
    ) -> Self {
        let (n, m) = (A.n, A.m);
        assert!(n > 0, "condensed KKT requires primal variables");
        assert_eq!(P.size(), (n, n));
        assert_eq!(cones.numel(), m);
        assert_eq!(types.len(), cones.len());
        // Blocks may be supplied out of order. Match each to a cone once,
        // before classifying 2-by-2 blocks or touching an explicit entry.
        let mut sampled_at = vec![None; cones.len()];
        if let Some(op) = &operator {
            for (bi, b) in op.blocks().iter().enumerate() {
                let ci = cones.rng_cones.partition_point(|r| r.end <= b.row_start);
                debug_assert_eq!(cones.rng_cones[ci].start, b.row_start);
                sampled_at[ci] = Some(bi);
            }
        }
        let keep_values = operator.is_none()
            || cones.iter().enumerate().any(|(i, c)| match c {
                SupportedCone::PSDTriangleCone(_) => sampled_at[i].is_none(),
                SupportedCone::ZeroCone(_) | SupportedCone::NonnegativeCone(_) => false,
                _ => true,
            });
        // Reuse the shared CSR row graph for orthant / SOC / PSD2 rows when
        // keeping full A values: eliminates duplicate row-major entry lists.
        let use_shared_rows = keep_values && shared_graph.is_some();
        let mut retained_indices = Vec::new();
        let mut retained_rows = Vec::new();
        let mut retained_types = Vec::new();
        let mut rowmap = vec![usize::MAX; m];
        let mut blocks = Vec::with_capacity(cones.len());
        // Route every row to its owning eliminated block once, then fill all
        // block-local index structures from a single pass over A. Scanning A
        // per block is O(blocks * nnz), which dominates setup on the
        // many-block shapes this backend exists for (bound-heavy models and
        // compact rewrites with many small cones).
        let mut row_psd = vec![u32::MAX; m];
        let mut row_orthant = vec![u32::MAX; m];
        let mut psd_starts: Vec<usize> = Vec::new();
        let mut psd_numels: Vec<usize> = Vec::new();
        let mut psd_coordinates: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut psd_columns: Vec<Vec<Column>> = Vec::new();
        let mut orthant_starts: Vec<usize> = Vec::new();
        let mut orthant_entries: Vec<Vec<Vec<(usize, usize)>>> = Vec::new();
        // Small second-order cones and non-sampled 2×2 PSD cones are eliminated
        // like orthants, through W⁻¹.
        let mut row_soc = vec![u32::MAX; m];
        let mut soc_starts: Vec<usize> = Vec::new();
        let mut soc_entries: Vec<Vec<Vec<(usize, usize)>>> = Vec::new();
        let mut row_psd2 = vec![u32::MAX; m];
        let mut psd2_starts: Vec<usize> = Vec::new();
        let mut psd2_entries: Vec<Vec<Vec<(usize, usize)>>> = Vec::new();
        let mut row_ore = vec![u32::MAX; m];
        let mut ore_starts: Vec<usize> = Vec::new();
        let mut ore_columns: Vec<Vec<usize>> = Vec::new();
        let mut ore_ptr: Vec<Vec<usize>> = Vec::new();
        let mut ore_nz: Vec<Vec<usize>> = Vec::new();
        let mut ore_apos: Vec<Vec<usize>> = Vec::new();
        // Pass 1: classify cones and publish row ownership.
        for (ci, (cone, rows)) in cones.iter().zip(&cones.rng_cones).enumerate() {
            match cone {
                SupportedCone::PSDTriangleCone(c)
                    if sampled_at[ci].is_none() && eliminated_psd(c.n) =>
                {
                    if !use_shared_rows {
                        let psd2 = psd2_starts.len();
                        row_psd2[rows.clone()].fill(psd2 as u32);
                        psd2_starts.push(rows.start);
                        psd2_entries.push(vec![Vec::new(); rows.len()]);
                    }
                }
                SupportedCone::PSDTriangleCone(c) => {
                    let psd = psd_starts.len();
                    row_psd[rows.clone()].fill(psd as u32);
                    psd_starts.push(rows.start);
                    psd_numels.push(rows.len());
                    let mut coordinates = Vec::new();
                    if sampled_at[ci].is_none() {
                        coordinates.reserve_exact(rows.len());
                        for j in 0..c.n {
                            for i in 0..=j {
                                coordinates.push((i, j));
                            }
                        }
                    }
                    psd_coordinates.push(coordinates);
                    psd_columns.push(Vec::new());
                }
                SupportedCone::NonnegativeCone(_) => {
                    if !use_shared_rows {
                        let orthant = orthant_starts.len();
                        row_orthant[rows.clone()].fill(orthant as u32);
                        orthant_starts.push(rows.start);
                        orthant_entries.push(vec![Vec::new(); rows.len()]);
                    }
                }
                SupportedCone::SecondOrderCone(c)
                    if eliminated_soc(c.dim) && Some(ci) != border =>
                {
                    if !use_shared_rows {
                        let soc = soc_starts.len();
                        row_soc[rows.clone()].fill(soc as u32);
                        soc_starts.push(rows.start);
                        soc_entries.push(vec![Vec::new(); rows.len()]);
                    }
                }
                c if keep_values && ore_order(c).is_some() => {
                    let ore = ore_starts.len();
                    row_ore[rows.clone()].fill(ore as u32);
                    ore_starts.push(rows.start);
                    ore_columns.push(Vec::new());
                    ore_ptr.push(vec![0]);
                    ore_nz.push(Vec::new());
                    ore_apos.push(Vec::new());
                }
                _ => {
                    retained_indices.push(ci);
                    retained_types.push(types[ci].clone());
                    for row in rows.clone() {
                        rowmap[row] = retained_rows.len();
                        retained_rows.push(row);
                    }
                }
            }
        }
        // Pass 2: one scan of A fills every eliminated block's local indices.
        // Skip entirely when every block is covered by `shared_graph` and no
        // PSD/ORE/compact copy needs populating.
        let need_pass2 = !keep_values
            || !psd_starts.is_empty()
            || !ore_starts.is_empty()
            || !use_shared_rows;
        let mut compact_colptr = vec![0];
        let mut compact_rowval = Vec::new();
        let mut compact_nzval = Vec::new();
        let mut psd_last_column = vec![usize::MAX; psd_columns.len()];
        let mut ore_last_column = vec![usize::MAX; ore_columns.len()];
        if need_pass2 {
            for col in 0..n {
                for p in A.colptr[col]..A.colptr[col + 1] {
                    let row = A.rowval[p];
                    let psd = row_psd[row];
                    if psd != u32::MAX {
                        let psd = psd as usize;
                        if psd_last_column[psd] != col {
                            psd_columns[psd].push(Column {
                                index: col,
                                entries: Vec::new(),
                                sparse: false,
                                schur_start: 0,
                                schur_positions: Vec::new(),
                            });
                            psd_last_column[psd] = col;
                        }
                        // A sampled cone needs the column pattern only.
                        if !psd_coordinates[psd].is_empty() {
                            let (i, j) = psd_coordinates[psd][row - psd_starts[psd]];
                            psd_columns[psd]
                                .last_mut()
                                .expect("column pushed above")
                                .entries
                                .push(Entry { position: p, i, j });
                        }
                        continue;
                    }
                    let position = if keep_values {
                        p
                    } else {
                        compact_rowval.push(row);
                        compact_nzval.push(A.nzval[p]);
                        compact_rowval.len() - 1
                    };
                    if !use_shared_rows {
                        let orthant = row_orthant[row];
                        if orthant != u32::MAX {
                            let orthant = orthant as usize;
                            orthant_entries[orthant][row - orthant_starts[orthant]]
                                .push((col, position));
                        }
                        let soc = row_soc[row];
                        if soc != u32::MAX {
                            let soc = soc as usize;
                            soc_entries[soc][row - soc_starts[soc]].push((col, position));
                        }
                        let psd2 = row_psd2[row];
                        if psd2 != u32::MAX {
                            let psd2 = psd2 as usize;
                            psd2_entries[psd2][row - psd2_starts[psd2]].push((col, position));
                        }
                    }
                    let ore = row_ore[row];
                    if ore != u32::MAX {
                        let ore = ore as usize;
                        if ore_last_column[ore] != col {
                            if ore_last_column[ore] != usize::MAX {
                                ore_ptr[ore].push(ore_nz[ore].len());
                            }
                            ore_columns[ore].push(col);
                            ore_last_column[ore] = col;
                        }
                        ore_nz[ore].push(row - ore_starts[ore]);
                        ore_apos[ore].push(position);
                    }
                }
                if !keep_values {
                    compact_colptr.push(compact_rowval.len());
                }
            }
            for (ore, &last) in ore_last_column.iter().enumerate() {
                if last != usize::MAX {
                    ore_ptr[ore].push(ore_nz[ore].len());
                }
            }
        }
        // Pass 3: materialize the per-cone scaling structures.
        let mut psd_taken = psd_columns.into_iter().zip(psd_numels);
        let mut orthant_taken = orthant_entries.into_iter();
        let mut soc_taken = soc_entries.into_iter();
        let mut psd2_taken = psd2_entries.into_iter();
        let mut ore_taken = ore_columns
            .into_iter()
            .zip(ore_ptr)
            .zip(ore_nz)
            .zip(ore_apos);
        for (ci, cone) in cones.iter().enumerate() {
            let block_len = cones.rng_cones[ci].len();
            let scaling = match cone {
                SupportedCone::PSDTriangleCone(c)
                    if sampled_at[ci].is_none() && eliminated_psd(c.n) =>
                {
                    let rows = if let Some(g) = shared_graph.as_ref().filter(|_| use_shared_rows) {
                        BlockRows::Shared(Arc::clone(g), block_len)
                    } else {
                        BlockRows::Inline(
                            psd2_taken
                                .next()
                                .expect("one entry set per eliminated PSD2"),
                        )
                    };
                    Scaling::Psd2Elim {
                        r: [T::zero(); 4],
                        rinv: [T::zero(); 4],
                        rows,
                    }
                }
                SupportedCone::PSDTriangleCone(c) => {
                    let (columns, numel) = psd_taken.next().expect("one column set per PSD cone");
                    Scaling::Psd(Box::new(PsdBlock::from_columns(
                        c.n,
                        numel,
                        columns,
                        sampled_at[ci].map(|bi| SampledPsd::new(operator.as_ref().unwrap(), bi)),
                    )))
                }
                SupportedCone::NonnegativeCone(c) => {
                    let rows = if let Some(g) = shared_graph.as_ref().filter(|_| use_shared_rows) {
                        BlockRows::Shared(Arc::clone(g), block_len)
                    } else {
                        BlockRows::Inline(
                            orthant_taken
                                .next()
                                .expect("one entry set per orthant"),
                        )
                    };
                    Scaling::Orthant {
                        w: c.w.clone(),
                        rows,
                    }
                }
                SupportedCone::ZeroCone(_) => Scaling::Zero,
                SupportedCone::SecondOrderCone(c)
                    if eliminated_soc(c.dim) && Some(ci) != border =>
                {
                    let rows = if let Some(g) = shared_graph.as_ref().filter(|_| use_shared_rows) {
                        BlockRows::Shared(Arc::clone(g), block_len)
                    } else {
                        BlockRows::Inline(
                            soc_taken
                                .next()
                                .expect("one entry set per eliminated SOC"),
                        )
                    };
                    Scaling::SocElim {
                        w: c.w.clone(),
                        eta: c.η,
                        rows,
                    }
                }
                SupportedCone::SecondOrderCone(c) => Scaling::Soc {
                    w: c.w.clone(),
                    eta: c.η,
                },
                c if keep_values && ore_order(c).is_some() => {
                    let (((columns, ptr), nz), a_pos) =
                        ore_taken.next().expect("one column set per eliminated ORE");
                    Scaling::OreElim(Box::new(OreElimBlock::new(c, columns, ptr, nz, a_pos)))
                }
                SupportedCone::OpRelEntropyCone(c) => Scaling::Ore(Box::new(c.clone())),
                SupportedCone::OpRelEntropyLimitCone(c) => Scaling::OreLimit(Box::new(c.clone())),
            };
            blocks.push(Block {
                rows: cones.rng_cones[ci].clone(),
                scaling,
                cost: [0.0; 3],
                ways: [1; 3],
                sync_cost: 0.0,
            });
        }
        let mut colptr = vec![0];
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        for col in 0..n {
            for p in A.colptr[col]..A.colptr[col + 1] {
                let row = rowmap[A.rowval[p]];
                if row != usize::MAX {
                    rowval.push(row);
                    nzval.push(A.nzval[p]);
                }
            }
            colptr.push(nzval.len());
        }
        crate::receipt::memory_mark("kkt cone blocks");
        let nr = retained_rows.len();
        let retained_A = CscMatrix::new(nr, n, colptr, rowval, nzval);
        // Restrict padding to the usual binary64 dense-block admission region.
        // No extra sparse-expansion coordinates or forced backend.
        let may_pack = !T::IS_MPFR
            && settings.direct_solve_method == "auto"
            && super::ldl::may_pack_primal(n, nr, retained_A.nnz(), settings.max_threads as usize)
            && blocks.iter().all(|b| {
                matches!(
                    &b.scaling,
                    Scaling::Psd(_)
                        | Scaling::Psd2Elim { .. }
                        | Scaling::Orthant { .. }
                        | Scaling::Zero
                )
            });
        // An equality-only border admits a compact factor without the
        // primal CSC indices charged by may_pack_primal. Check this before
        // building either the union or its per-block scatter maps.
        let compact = retained_types
            .iter()
            .all(|c| matches!(c, SupportedConeT::ZeroConeT(_)))
            && T::packed_schur_solver(n, nr, retained_A.nnz(), settings).is_some()
            && selector::implicit_cover(
                n,
                blocks.iter().filter_map(|b| match &b.scaling {
                    Scaling::Psd(p) => Some(p.columns.iter().map(|c| c.index)),
                    _ => None,
                }),
            );
        let mut projected = if T::IS_MPFR
            && operator.is_none()
            && P.nnz() == 0
            && settings.direct_solve_method == "auto"
            && !settings.dynamic_regularization_enable
        {
            Projected::new(A, &blocks, &retained_rows)
        } else {
            None
        };
        let pattern = if let Some(p) = &mut projected {
            Some(p.pattern())
        } else if compact {
            None
        } else {
            sparse_schur_pattern(P, &blocks, may_pack)
        };
        let count = pattern
            .as_ref()
            .map_or_else(|| triangular_number(n), |(_, rows)| rows.len());
        let pool = cones.thread_pool();
        // Independent cones keep their publish order, with contribution
        // storage bounded by this process's share of the node allocation.
        let parallel_assembly = pool.is_some() && Self::buffer_psd(&blocks, n, count);
        let mut position_of = vec![0u32; if pattern.is_none() { 0 } else { n }];
        for block in &mut blocks {
            if let Scaling::Psd(p) = &mut block.scaling {
                if parallel_assembly {
                    // The pool writes these buffers: spread their pages.
                    let len = triangular_number(p.columns.len());
                    p.schur_values = pool
                        .as_deref()
                        .and_then(|pool| {
                            crate::algebra::scratch::spread_vec(len, |_| T::zero(), pool)
                        })
                        .unwrap_or_else(|| vec![T::zero(); len]);
                }
                let Some((colptr, rowval)) = &pattern else {
                    continue;
                };
                // Pair (b, a <= b) lives in Schur column max(index) at row
                // min(index). Visit columns by index and scatter each Schur
                // column once instead of binary searching every pair.
                let index: Vec<usize> = p.columns.iter().map(|c| c.index).collect();
                let mut positions: Vec<Vec<u32>> =
                    (0..index.len()).map(|b| vec![0; b + 1]).collect();
                let mut order: Vec<usize> = (0..index.len()).collect();
                order.sort_unstable_by_key(|&c| index[c]);
                for (t, &c) in order.iter().enumerate() {
                    let j = index[c];
                    for (offset, &row) in rowval[colptr[j]..colptr[j + 1]].iter().enumerate() {
                        position_of[row] = offset as u32;
                    }
                    for &m in &order[..=t] {
                        positions[c.max(m)][c.min(m)] = position_of[index[m]];
                    }
                }
                for (column, positions) in p.columns.iter_mut().zip(positions) {
                    column.schur_start = colptr[column.index];
                    column.schur_positions = positions;
                }
            } else if let Scaling::OreElim(o) = &mut block.scaling {
                let Some((colptr, rowval)) = &pattern else {
                    continue;
                };
                let mut positions: Vec<Vec<u32>> =
                    (0..o.columns.len()).map(|b| vec![0; b + 1]).collect();
                for (b, &j) in o.columns.iter().enumerate() {
                    for (offset, &row) in rowval[colptr[j]..colptr[j + 1]].iter().enumerate() {
                        position_of[row] = offset as u32;
                    }
                    for (a, &i) in o.columns[..=b].iter().enumerate() {
                        positions[b][a] = position_of[i];
                    }
                }
                o.schur_start = o.columns.iter().map(|&j| colptr[j]).collect();
                o.schur_positions = positions;
            }
        }
        let retained_cones = CompositeCone::new(&retained_types);
        let primal = match pattern {
            None => KktPrimal::DenseSchur,
            Some((colptr, rowval)) => KktPrimal::SparseSchur { colptr, rowval },
        };
        let mut reduced = DirectLDLKKTSolver::new_with_primal(
            primal,
            &retained_A,
            &retained_cones,
            settings,
            pool.as_deref(),
        );
        // The reduced system is replicated; a structured backend shares its
        // factorization work over the ranks.
        let world = crate::mpi::World::get();
        reduced.set_world(world);
        reduced.set_factor_pool(pool.clone());
        reduced.set_residual_pool(pool.clone());
        debug_assert_eq!(reduced.schur_mut().2.len(), count);
        crate::receipt::memory_mark("kkt reduced solver");
        let only_sampled = !keep_values
            && blocks
                .iter()
                .all(|b| matches!(&b.scaling, Scaling::Zero | Scaling::Psd(_)));
        let mut solver = Self {
            transform_workspace: Default::default(),
            ore_workspace: Default::default(),
            matching_psd: None,
            n,
            m,
            P: P.clone(),
            A: if only_sampled && world.is_none() {
                Some(CscMatrix::zeros((A.m, A.n)))
            } else if keep_values {
                if own_full_a {
                    Some(A.clone())
                } else {
                    None
                }
            } else {
                // Structure only for fully sampled blocks: the sampled
                // operator supplies PSD rows, so only other rows keep values.
                Some(CscMatrix::new(
                    A.m,
                    A.n,
                    compact_colptr,
                    compact_rowval,
                    compact_nzval,
                ))
            },
            shared_graph: if keep_values { shared_graph } else { None },
            blocks,
            eliminated: None,
            projected,
            a_panel: if operator.is_none() {
                DenseColumns::new(A)
            } else {
                None
            },
            retained_indices,
            retained_rows,
            schur_nnz: count,
            reduced,
            b: vec![T::zero(); n + m],
            x: vec![T::zero(); n + m],
            error: vec![T::zero(); n + m],
            candidate: vec![T::zero(); n + m],
            gmres_continuation: false,
            batch_rhs: Vec::new(),
            batch_out: Vec::new(),
            batch_mats: Vec::new(),
            scaled_solutions: Vec::new(),
            scaled_valid: Vec::new(),
            preimages: Vec::new(),
            preimage_valid: Vec::new(),
            preimage_blocks: Vec::new(),
            workx: vec![T::zero(); n],
            workz: vec![T::zero(); m],
            workh: vec![T::zero(); m],
            workh_partial: false,
            linear_scaled_rows: None,
            retained_rhs: vec![T::zero(); nr],
            pool,
            parallel_assembly,
            plan_threads: 0,
            scaling_lanes: Vec::new(),
            scaling_tiles: 1,
            scaling_workers: 1,
            inner_schur: false,
            inner_sampled: None,
            sampled: operator.map(|op| {
                let mut work = SampledWorkspace::new(&op);
                work.enable_basis_caches();
                (op, work)
            }),
            sparse_products: (!only_sampled
                && world.is_some()
                && crate::algebra::sparse_parallel::worthwhile(A))
                .then(|| crate::algebra::sparse_parallel::SparseParallel::new(A)),
            counters: Default::default(),
        };
        if let Some(plan) = &mut solver.sparse_products {
            plan.configure(A, solver.pool.clone());
        }
        if solver.sampled.is_some() && solver.pool.is_none() {
            solver.prepare_shared_pool();
        }
        solver.refresh_parallel_plan();
        solver
    }

    /// `y = alpha * op(A) * x + beta * y`, rank-sharded when an MPI world
    /// exists; identical arithmetic to the CSC gemv on every output.
    #[allow(clippy::too_many_arguments)]
    fn sparse_gemv(
        world: Option<crate::mpi::World>,
        plan: Option<&crate::algebra::sparse_parallel::SparseParallel>,
        a: &CscMatrix<T>,
        panel: Option<&DenseColumns<T>>,
        transpose: bool,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
    ) {
        if let (None, Some(panel)) = (world, panel) {
            panel.gemv(transpose, y, x, alpha, beta);
        } else if let (Some(world), Some(plan)) = (world, plan) {
            plan.product_sharded(a, transpose, y, x, alpha, beta, world);
        } else if let (None, Some(plan)) = (world, plan) {
            plan.product_local(a, transpose, y, x, alpha, beta);
        } else if transpose {
            a.t().gemv(y, x, alpha, beta);
        } else {
            a.gemv(y, x, alpha, beta);
        }
    }

    fn buffer_psd(blocks: &[Block<T>], n: usize, count: usize) -> bool {
        let mut budget = parallel_assembly_budget_bytes();
        // For large packed matrices, two more triangles cost as much as
        // the operator and its factor together. Parallelize within cones
        // when buffering every contribution would cost even more.
        if !T::IS_MPFR && n >= 16_384 && count == triangular_number(n) {
            budget = budget.min(count.saturating_mul(2 * std::mem::size_of::<T>()));
        }
        parallel_assembly_allowed(true, assembly_buffer_bytes(blocks), budget)
    }

    /// Setup-only reservation for later use of an external shared pool.
    /// Existing allocations survive pool removal.
    pub(crate) fn prepare_shared_pool(&mut self) {
        if Self::buffer_psd(&self.blocks, self.n, self.schur_nnz) {
            for block in &mut self.blocks {
                if let Scaling::Psd(p) = &mut block.scaling {
                    p.schur_values
                        .resize(triangular_number(p.columns.len()), T::zero());
                }
            }
        }
        self.plan_threads = 0;
    }

    fn refresh_parallel_plan(&mut self) {
        let workers = self.pool.as_ref().map_or(1, |p| p.current_num_threads());
        if workers == self.plan_threads {
            return;
        }
        self.plan_threads = workers;
        self.scaling_workers = workers;
        let costs: Vec<_> = self
            .blocks
            .iter()
            .map(|block| match &block.scaling {
                Scaling::Psd(p) => 4 * (p.Rinv.size().0 as u128).pow(3),
                Scaling::Ore(_) | Scaling::OreElim(_) | Scaling::OreLimit(_) => {
                    (block.rows.len() as u128).pow(2)
                }
                _ => block.rows.len() as u128,
            })
            .collect();
        let (lanes, tiles) = scaling_dispatch(&costs, workers);
        self.scaling_lanes = lanes;
        self.scaling_tiles = tiles;
        let active_psd = self
            .blocks
            .iter()
            .filter(|b| matches!(&b.scaling, Scaling::Psd(p) if !p.columns.is_empty()))
            .count();
        let allow_inner = workers > 1 && workers > active_psd;
        let (mut largest_sparse, mut total_work) = (0u128, 0u128);
        let mut dominant_sampled = None;
        let words = T::precision_bits().div_ceil(64) as u128;
        for block in &mut self.blocks {
            if let Scaling::Psd(p) = &mut block.scaling {
                if let PsdKind::Sampled(sampled) = &mut p.kind {
                    let dense =
                        sampled
                            .work
                            .configure_parallel(if allow_inner { workers } else { 1 });
                    let costs: Vec<_> = (1..=p.columns.len())
                        .map(|n| 8 * n as u128 * words * words)
                        .collect();
                    let pairs: u128 = costs.iter().sum();
                    // Split any large sampled block across Rayon work-stealing lanes
                    // even when active_psd >= workers (e.g. Mixed 3D Ising spin-0/2
                    // 3x3 blocks dwarf spin-40 1x1 blocks and otherwise run on 1 core).
                    let lanes = if workers > 1 && (allow_inner || pairs >= 16384) {
                        workers
                            .min((pairs / 4096).min(usize::MAX as u128) as usize)
                            .max(1)
                    } else {
                        1
                    };
                    sampled.pair_lanes = weighted_lanes(&costs, lanes);
                    let work = dense + pairs;
                    total_work += work;
                    let splittable = sampled.work.has_parallel_columns()
                        || (sampled.pair_lanes.len() > 1 && !p.schur_values.is_empty());
                    if splittable && dominant_sampled.map_or(true, |(_, largest)| work > largest) {
                        dominant_sampled = Some((block.rows.start, work));
                    }
                } else {
                    let (sparse, total) =
                        p.configure_sparse_columns(if allow_inner { workers } else { 1 });
                    total_work += total;
                    if p.kind.explicit().sparse_column_lanes.len() > 1 {
                        largest_sparse = largest_sparse.max(sparse);
                    }
                }
            } else if self.sampled.is_some() {
                total_work += block.rows.len() as u128 * words * words;
            }
        }
        // Use one parallel level. A dominant sampled block can occupy spare
        // workers internally; many small blocks retain outer scheduling.
        self.inner_sampled = dominant_sampled
            .filter(|&(_, work)| allow_inner && work >= 8192 && work * 4 >= total_work * 3)
            .map(|(row, _)| row);
        self.inner_schur = self.sampled.is_none()
            && allow_inner
            && largest_sparse > 0
            && largest_sparse * 4 >= total_work * 3;
    }

    #[cfg(test)]
    pub(super) fn owned_a(&self) -> &CscMatrix<T> {
        self.A
            .as_ref()
            .expect("CondensedKKTSolver constructed via new_borrowing_a requires caller-supplied A")
    }

    #[cfg(test)]
    fn assemble(&mut self) -> bool {
        let owned = self.A.take().expect("owned A required for test assemble");
        let ok = self.assemble_with_a(&owned);
        self.A = Some(owned);
        ok
    }

    fn assemble_with_a(&mut self, a_mat: &CscMatrix<T>) -> bool {
        // Each original block still contributes in cone order. Its Schur
        // triangle is reusable only while its current scaling also matches.
        let mut owner = Vec::new();
        let serial = self
            .pool
            .as_ref()
            .is_none_or(|p| p.current_num_threads() == 1);
        if self.parallel_assembly || serial {
            let same = self
                .matching_psd
                .get_or_insert_with(|| matching_psd_blocks(&self.blocks, &a_mat.nzval));
            for &(i, j) in same.iter() {
                let (Scaling::Psd(a), Scaling::Psd(b)) =
                    (&self.blocks[i].scaling, &self.blocks[j].scaling)
                else {
                    unreachable!()
                };
                if a.Ginv
                    .data()
                    .iter()
                    .zip(b.Ginv.data())
                    .all(|(&x, &y)| same_scalar(x, y))
                {
                    if owner.is_empty() {
                        owner.extend(0..self.blocks.len());
                    }
                    owner[i] = j;
                }
            }
        }
        let source = |i: usize| owner.get(i).copied().unwrap_or(i);
        let parallel_publication = self.scaling_workers > 1 && self.n > 1;
        let timer = crate::receipt::start();
        // Each PSD block owns its contribution buffer. After joining, each
        // destination column publishes the blocks in their original cone order.
        if self.parallel_assembly {
            let inner_schur = self.inner_schur;
            let inner_sampled = self.inner_sampled;
            let matrix_values = &a_mat.nzval;
            // When outer blocks run concurrently on the shared pool, divide
            // CRT prime-splitting ways across all active blocks' dense columns
            // so few-cone problems fill all cores without oversubscribing.
            let outer_dense_cols = if inner_schur || inner_sampled.is_some() {
                0
            } else {
                self.blocks
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| source(i) == i)
                    .map(|(_, b)| match &b.scaling {
                        Scaling::Psd(psd) if psd.kind.sampled().is_none() => {
                            psd.columns.iter().filter(|c| !c.sparse).count()
                        }
                        _ => 0,
                    })
                    .sum()
            };
            // Cone-local dense transforms split their chunks across the same
            // pool; chunk windows are disjoint, so the published values are
            // bitwise identical to the serial assembly.
            let assembly_pool = self.pool.as_deref();
            self.pool.as_ref().unwrap().install(|| {
                let compute = |(i, block): (usize, &mut Block<T>)| {
                    if source(i) != i {
                        return;
                    }
                    if let Scaling::Psd(psd) = &mut block.scaling {
                        if parallel_publication && psd.schur_columns.is_empty() {
                            psd.schur_columns.extend(0..psd.columns.len() as u32);
                            let columns = &psd.columns;
                            psd.schur_columns
                                .sort_unstable_by_key(|&c| columns[c as usize].index);
                        }
                        let mut output = std::mem::take(&mut psd.schur_values);
                        if let Some(sampled) = psd.kind.sampled() {
                            if sampled.pair_lanes.len() > 1 && !output.is_empty() {
                                split_sampled_columns(
                                    &psd.columns,
                                    sampled,
                                    &mut output,
                                    &sampled.pair_lanes,
                                    psd.columns.len(),
                                );
                                psd.schur_values = output;
                                return;
                            }
                        }
                        let split_columns = psd.kind.sampled().is_none()
                            && psd.kind.explicit().sparse_column_lanes.len() > 1;
                        if split_columns {
                            split_sparse_columns(
                                &psd.columns,
                                &psd.Ginv,
                                matrix_values,
                                &mut output,
                                &psd.kind.explicit().sparse_column_lanes,
                                psd.columns.len(),
                                psd.sqrt2,
                            );
                        }
                        psd.compute_schur_packed(
                            matrix_values,
                            split_columns,
                            &mut output,
                            assembly_pool,
                            outer_dense_cols,
                        );
                        psd.schur_values = output;
                    }
                };
                // Choose one parallel level: spare workers run independent
                // columns, otherwise each outer task owns a complete block.
                if inner_schur || inner_sampled.is_some() {
                    self.blocks.iter_mut().enumerate().for_each(compute);
                } else {
                    self.blocks.par_iter_mut().enumerate().for_each(compute);
                }
            });
        }
        crate::receipt::finish("assemble.psd", timer);
        let timer = crate::receipt::start();
        let pool = self.pool.clone();
        let (colptr, rowval, schur) = self.reduced.schur_mut();
        // A single chunk cannot use another worker.
        const ZERO_CHUNK: usize = 8192;
        match pool
            .as_deref()
            .filter(|p| self.schur_nnz > ZERO_CHUNK && p.current_num_threads() > 1)
        {
            Some(pool) => pool.install(|| {
                schur
                    .par_chunks_mut(ZERO_CHUNK)
                    .for_each(|chunk| chunk.fill(T::zero()))
            }),
            None => schur.fill(T::zero()),
        }
        // A complete upper Schur stores rows 0..=j in column j: address
        // entries directly instead of searching the column.
        let dense = self.schur_nnz == triangular_number(self.n);
        let position = |i: usize, j: usize| {
            if dense {
                colptr[j] + i
            } else {
                position_in_column(colptr, rowval, i, j)
            }
        };
        for j in 0..self.n {
            for p in self.P.colptr[j]..self.P.colptr[j + 1] {
                let i = self.P.rowval[p];
                if i <= j {
                    let q = position(i, j);
                    schur[q] += self.P.nzval[p];
                }
            }
        }
        if self.parallel_assembly {
            match pool.as_deref().filter(|_| parallel_publication) {
                Some(pool) => {
                    // Split at whole CSC columns, balancing stored entries.
                    // Each slice has one writer; no per-pair map is duplicated.
                    let cells = self.schur_nnz.div_ceil(self.scaling_workers.min(self.n));
                    let mut values = &mut *schur;
                    let mut chunks = Vec::with_capacity(self.scaling_workers);
                    let mut start = 0;
                    while start < self.n {
                        let offset = colptr[start];
                        let end = colptr
                            .partition_point(|&p| p < offset + cells)
                            .max(start + 1)
                            .min(self.n);
                        let (chunk, rest) = values.split_at_mut(colptr[end] - offset);
                        chunks.push((start..end, offset, chunk));
                        values = rest;
                        start = end;
                    }
                    let blocks = &self.blocks;
                    pool.install(|| {
                        chunks
                            .into_par_iter()
                            .for_each(|(columns, offset, values)| {
                                for i in 0..blocks.len() {
                                    if let Scaling::Psd(psd) = &blocks[source(i)].scaling {
                                        psd.scatter_schur_columns(values, offset, columns.clone());
                                    }
                                }
                            });
                    });
                }
                None => {
                    for i in 0..self.blocks.len() {
                        if let Scaling::Psd(psd) = &self.blocks[source(i)].scaling {
                            psd.scatter_schur(schur);
                        }
                    }
                }
            }
        } else {
            let count = self.blocks.len();
            let mut next = 0;
            for (index, block) in self.blocks.iter_mut().enumerate() {
                if index < next {
                    continue;
                }
                if let Scaling::Psd(psd) = &mut block.scaling {
                    if !owner.is_empty()
                        && serial
                        && index + 1 < count
                        && source(index + 1) == source(index)
                    {
                        next = index + 2;
                        while next < count && source(next) == source(index) {
                            next += 1;
                        }
                        psd.compute_schur(&a_mat.nzval, |_, _, k, v| {
                            for _ in index..next {
                                schur[k] += v;
                            }
                        });
                    } else {
                        psd.add_schur(
                            &a_mat.nzval,
                            schur,
                            pool.as_deref(),
                            &mut self.transform_workspace,
                        );
                    }
                }
            }
        }
        // Publication, or the whole PSD Schur without contribution buffers.
        crate::receipt::finish("assemble.publish", timer);
        let timer = crate::receipt::start();
        // Orthant and eliminated SOC rows form one Gram BᵀB.
        if let Some(p) = &mut self.projected {
            if !p.accumulate(schur, &self.blocks, &a_mat.nzval, pool.as_deref()) {
                return false;
            }
        } else {
            let elim = self.eliminated.get_or_insert_with(|| {
                EliminatedRows::new(&self.blocks, &a_mat.nzval, position, pool.as_deref())
            });
            elim.accumulate(schur, &self.blocks, &a_mat.nzval, pool.as_deref());
        }
        crate::receipt::finish("assemble.elim", timer);
        let timer = crate::receipt::start();
        let ore_blocks: Vec<&OreElimBlock<T>> = self
            .blocks
            .iter()
            .filter_map(|b| match &b.scaling {
                Scaling::OreElim(ore) => Some(ore.as_ref()),
                _ => None,
            })
            .collect();
        // Wide ORE blocks (order >= 16 or carrying >= 1/workers of total ORE
        // work) already saturate the thread pool internally across columns and
        // RNS-BLAS; give them the full pool and reuse `self.ore_workspace`.
        // Only dispatch the remaining small blocks concurrently via `run_queue`.
        let workers = pool.as_ref().map_or(1, |p| p.current_num_threads());
        let total_work: u128 = ore_blocks.iter().map(|o| o.work_estimate()).sum();
        let (wide, narrow): (Vec<&OreElimBlock<T>>, Vec<&OreElimBlock<T>>) =
            ore_blocks.into_iter().partition(|o| {
                workers <= 1
                    || o.order() >= 16
                    || o.work_estimate().saturating_mul(workers as u128) >= total_work
            });
        for ore in wide {
            ore.add_schur(
                &a_mat.nzval,
                schur,
                pool.as_deref(),
                &mut self.ore_workspace,
            );
        }
        if narrow.len() >= 2 && workers > 1 {
            let pool_ref = pool.as_deref().unwrap();
            let mut order: Vec<usize> = (0..narrow.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                narrow[b].work_estimate().cmp(&narrow[a].work_estimate())
            });
            let per_block_ways = workers.div_ceil(narrow.len()).max(1);
            let mut results: Vec<Vec<T>> = vec![Vec::new(); narrow.len()];
            let res_slots: Vec<std::sync::Mutex<Vec<T>>> = (0..narrow.len())
                .map(|_| std::sync::Mutex::new(Vec::new()))
                .collect();
            let jobs: Vec<crate::algebra::Job<'_>> = order
                .iter()
                .map(|&idx| {
                    let ore = narrow[idx];
                    let slot = &res_slots[idx];
                    let cost = ore.work_estimate() as f64;
                    let size = ore.order();
                    let work_fn: Box<dyn FnOnce() + Send + '_> = Box::new(move || {
                        let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                        let mut ws = ore::OreWorkspace::default();
                        let packed = crate::algebra::with_split_hint(per_block_ways, || {
                            ore.compute_schur_packed(&a_mat.nzval, None, &mut ws)
                        });
                        *slot.lock().unwrap() = packed;
                    });
                    (cost, size, work_fn)
                })
                .collect();
            pool_ref.install(|| crate::algebra::run_queue(jobs, workers));
            for (slot, dst) in res_slots.into_iter().zip(&mut results) {
                *dst = slot.into_inner().unwrap();
            }
            for (ore, packed) in narrow.iter().zip(&results) {
                ore.scatter_packed(packed, schur);
            }
        } else {
            for ore in narrow {
                ore.add_schur(
                    &a_mat.nzval,
                    schur,
                    pool.as_deref(),
                    &mut self.ore_workspace,
                );
            }
        }
        crate::receipt::finish("assemble.ore", timer);
        schur.is_finite()
    }

    pub(crate) fn fused_sampled(&self) -> bool {
        self.sampled.is_some()
    }

    /// Under MPI, align the sampled products' rank partition with the
    /// scaling partition, so each rank's sampled block rows are exactly the
    /// rows it scales and intermediate vectors need no exchange. Returns the
    /// world when the partitions align (sampled blocks contiguous per rank).
    fn align_sampled_parts(&mut self) -> Option<crate::mpi::World> {
        let world = self.mpi_world()?;
        let (operator, work) = self.sampled.as_ref()?;
        // Partial rows require the sharded adjoint. The aligned prepare keeps
        // scaled rows on their owner, but the column-sharded linear adjoint
        // reads every row holding a linear entry: rows outside zero blocks
        // (whose scaled value is nonzero) are republished by their owners.
        if !work.parallel_eligible(operator, self.pool.as_ref()) {
            return None;
        }
        let scaled_rows = self.linear_scaled_rows.get_or_insert_with(|| {
            let a = operator.linear();
            let mut touched = vec![false; a.m];
            for &r in &a.rowval {
                touched[r] = true;
            }
            for block in &self.blocks {
                if matches!(block.scaling, Scaling::Zero) {
                    touched[block.rows.clone()].fill(false);
                }
            }
            (0..a.m).filter(|&r| touched[r]).collect()
        });
        if scaled_rows.len() * 8 > operator.linear().m
            || self
                .blocks
                .iter()
                .any(|b| matches!(&b.scaling, Scaling::Psd(p) if p.kind.sampled().is_none()))
        {
            return None;
        }
        let nsampled = operator.blocks().len();
        let mut parts = Vec::with_capacity(world.size());
        let mut next = 0usize;
        for (b0, len) in scaling_parts(&self.blocks, world.size()) {
            let first = next;
            for block in &self.blocks[b0..b0 + len] {
                if let Scaling::Psd(p) = &block.scaling {
                    match p.kind.sampled() {
                        Some(s) if s.block == next => next += 1,
                        Some(_) => return None,
                        None => {}
                    }
                }
            }
            parts.push((first, next - first));
        }
        if next != nsampled {
            return None;
        }
        self.sampled.as_mut().unwrap().1.set_rank_parts(Some(parts));
        Some(world)
    }

    /// Exchange the fused sampled blocks' condensed right-hand sides (`mat3c`,
    /// written whole by `prepare_rhs` and read by `recover_rhs`) with `mats`,
    /// so a batch keeps each column's blocks without copying them.
    pub(super) fn swap_rhs_mats(&mut self, mats: &mut [Matrix<T>]) {
        if mats.is_empty() {
            return;
        }
        let mut mats = mats.iter_mut();
        for block in &mut self.blocks {
            if let Scaling::Psd(p) = &mut block.scaling {
                if let PsdKind::Sampled(sampled) = &mut p.kind {
                    let other = mats.next().unwrap();
                    if other.size() != sampled.mat3c.size() {
                        *other = Matrix::zeros(sampled.mat3c.size());
                    }
                    std::mem::swap(&mut sampled.mat3c, other);
                }
            }
        }
    }

    pub(crate) fn restore_scaled_product(&mut self, point: &[T]) {
        self.workh_partial = false;
        apply_scaling_pool_with_world(
            self.mpi_world(),
            &self.pool,
            &self.scaling_lanes,
            self.scaling_tiles,
            self.scaling_workers,
            &mut self.blocks,
            &mut self.workh,
            &point[self.n..],
            false,
        );
    }

    /// After an aligned prepare, give every rank the scaled values of the
    /// linear-touched rows outside zero blocks (owners hold them).
    fn republish_linear_rows(&mut self, world: crate::mpi::World) {
        let rows = self.linear_scaled_rows.as_deref().unwrap_or(&[]);
        if rows.is_empty() {
            return;
        }
        let (_, spans) = rank_rows(&self.blocks, world);
        let mut ranges = Vec::with_capacity(spans.len());
        let mut k = 0;
        for &(start, len) in &spans {
            let first = k;
            while k < rows.len() && rows[k] >= start && rows[k] < start + len {
                k += 1;
            }
            ranges.push((first, k - first));
        }
        debug_assert_eq!(k, rows.len());
        let (k0, kl) = ranges[world.rank()];
        let local: Vec<T> = rows[k0..k0 + kl].iter().map(|&r| self.workz[r]).collect();
        let mut all = vec![T::zero(); rows.len()];
        world.gather_slice(&local, &ranges, &mut all);
        for (&r, v) in rows.iter().zip(all) {
            self.workz[r] = v;
        }
    }

    /// `H·z` of the last residual on every rank (gathered once if the
    /// aligned residual left it rank-partial).
    pub(crate) fn scaled_product(&mut self) -> &[T] {
        if std::mem::take(&mut self.workh_partial) {
            let world = self.mpi_world().unwrap();
            let ((y0, y1), ranges) = rank_rows(&self.blocks, world);
            world.gather_subslice(&mut self.workh, y0..y1, &ranges);
        }
        &self.workh
    }

    /// Each inverse adjoint is small compared with the PSD row span.
    /// Gather the compact terms, then add overlapping columns in block
    /// order so distributed and local condensation round identically.
    fn add_sampled_adjoints(&mut self) {
        fn sampled<T>(b: &Block<T>) -> Option<&SampledPsd<T>> {
            match &b.scaling {
                Scaling::Psd(p) => p.kind.sampled(),
                _ => None,
            }
        }
        let mut all = Vec::new();
        let world = self.mpi_world();
        if let Some(w) = world {
            let owners = scaling_parts(&self.blocks, w.size());
            let mut offsets = Vec::with_capacity(self.blocks.len() + 1);
            offsets.push(0);
            for block in &self.blocks {
                let len = sampled(block).map_or(0, |s| s.operator.blocks()[s.block].column_count());
                offsets.push(offsets.last().unwrap() + len);
            }
            let (i, n) = owners[w.rank()];
            w.gather_blocks(&owners, &offsets, &mut all, |local| {
                for j in i..i + n {
                    if let Some(s) = sampled(&self.blocks[j]) {
                        local[offsets[j]..offsets[j + 1]].copy_from_slice(&s.adjoint);
                    }
                }
            });
        }
        let mut remote = all.as_slice();
        for s in self.blocks.iter().filter_map(sampled) {
            let block = &s.operator.blocks()[s.block];
            let terms = if world.is_some() {
                let (terms, rest) = remote.split_at(block.column_count());
                remote = rest;
                terms
            } else {
                &s.adjoint[..]
            };
            for (dst, &v) in self.workx[block.column_start..].iter_mut().zip(terms) {
                *dst += v;
            }
        }
    }

    fn prepare_rhs(&mut self, a_mat: &CscMatrix<T>, rhs: &[T]) {
        let phase_timer = crate::receipt::start();
        let (bx, bz) = rhs.split_at(self.n);
        let fused = self.fused_sampled();
        let block_timer = crate::receipt::start();
        let aligned = self.align_sampled_parts();
        if let Some(world) = aligned {
            // The transformed basis and condensed RHS stay with the owner.
            // Only rows referenced by the linear adjoint need publishing.
            let ((y0, y1), _) = rank_rows(&self.blocks, world);
            match self
                .pool
                .as_deref()
                .filter(|p| self.workz.len() > 8192 && p.current_num_threads() > 1)
            {
                Some(pool) => pool.install(|| {
                    self.workz
                        .par_chunks_mut(8192)
                        .for_each(|chunk| chunk.fill(T::zero()));
                }),
                None => self.workz.fill(T::zero()),
            }
            scale_owned_into(
                world,
                &self.pool,
                self.scaling_tiles,
                &mut self.blocks,
                &mut self.workz[y0..y1],
                &bz[y0..y1],
                ScalingAction::Condense,
            );
            self.republish_linear_rows(world);
        } else {
            apply_block_pool_with_world(
                self.mpi_world(),
                &self.pool,
                &self.scaling_lanes,
                self.scaling_tiles,
                self.scaling_workers,
                &mut self.blocks,
                &mut self.workz,
                bz,
                if fused {
                    ScalingAction::Condense
                } else {
                    ScalingAction::Apply(true)
                },
            );
        }
        crate::receipt::finish("prepare_rhs.scaling", block_timer);
        if fused {
            self.workx.copy_from_slice(bx);
            let (operator, work) = self.sampled.as_mut().unwrap();
            work.linear_product_in_pool(
                operator,
                true,
                &mut self.workx,
                &self.workz,
                T::one(),
                T::one(),
                self.pool.as_ref(),
                "sampled.linear.prepare",
            );
            self.add_sampled_adjoints();
        } else if let Some(p) = &self.projected {
            p.prepare_rhs_fused(
                &mut self.workx,
                bx,
                &mut self.workz,
                &self.blocks,
                a_mat,
                self.pool.as_deref(),
            );
        } else {
            self.workx.copy_from_slice(bx);
            let timer = crate::receipt::start();
            Self::sparse_gemv(
                self.mpi_world(),
                self.sparse_products.as_ref(),
                a_mat,
                self.a_panel.as_ref(),
                true,
                &mut self.workx,
                &self.workz,
                T::one(),
                T::one(),
            );
            crate::receipt::finish("prepare_rhs.gemv", timer);
        }
        for (v, &row) in self.retained_rhs.iter_mut().zip(&self.retained_rows) {
            *v = bz[row];
        }
        crate::receipt::finish("prepare_rhs", phase_timer);
    }

    /// Match the single-rounding CSC row rule in `SparseParallel::output`.
    /// Local and rank-owned rows both include the RHS in the same dot.
    fn exact_forward(&self, a_mat: &CscMatrix<T>) -> bool {
        T::IS_MPFR
            && (self.projected.is_some() || self.eliminated.is_some())
            && self.sampled.is_none()
            && a_mat.nnz() >= 4 * a_mat.m
    }

    fn recover_rhs(&mut self, a_mat: &CscMatrix<T>, out: &mut [T], rhs: &[T]) -> bool {
        let exact = self.exact_forward(a_mat);
        let phase_timer = crate::receipt::start();
        let bz = &rhs[self.n..];
        let (x, z) = out.split_at_mut(self.n);
        let fused = self.fused_sampled();
        if fused {
            // `L x - bz` feeds only blocks recovered from `workz`; sampled PSD,
            // zero and retained rows never read it (and the fused residual
            // recomputes its own forward product), so skip it without them.
            if self.blocks.iter().any(|b| match &b.scaling {
                Scaling::Psd(p) => p.kind.sampled().is_none(),
                Scaling::Orthant { .. }
                | Scaling::SocElim { .. }
                | Scaling::Psd2Elim { .. }
                | Scaling::OreElim(_) => true,
                _ => false,
            }) {
                self.recover_linear(x, bz);
            }
        } else if let Some(p) = &self.projected {
            // Single-pass recovery: evaluate `workz = A_g · x_g` once (with
            // private columns zeroed), extract `x[u] = u' - V·x_g` directly
            // from `workz`'s SOC3 rows, then add `A_u·x[u] - bz` in place.
            let world = self.mpi_world();
            let sparse_products = self.sparse_products.as_ref();
            let a_panel = self.a_panel.as_ref();
            let workz = &mut self.workz;
            let blocks = &self.blocks;
            let pool = self.pool.as_deref();
            let timer = crate::receipt::start();
            crate::algebra::scratch::with_scratch(|u_prime: &mut Vec<T>| {
                p.split_private(x, u_prime);
                Self::sparse_gemv(
                    world,
                    sparse_products,
                    a_mat,
                    a_panel,
                    false,
                    workz,
                    x,
                    T::one(),
                    T::zero(),
                );
                crate::receipt::finish("recover_rhs.gemv", timer);
                p.finish_recover_fused(x, u_prime, workz, bz, blocks, a_mat, pool);
            });
        } else {
            let timer = crate::receipt::start();
            // Wide CSC rows round the entire dot including -bz just once.
            // A compressed Schur panel may only approximate a dependent
            // row. Use the original coefficients for both recovery and IR.
            if exact {
                copy_pooled(&mut self.workz, bz, self.pool.as_deref());
            }
            Self::sparse_gemv(
                self.mpi_world(),
                self.sparse_products.as_ref(),
                a_mat,
                self.a_panel.as_ref(),
                false,
                &mut self.workz,
                x,
                T::one(),
                if exact { -T::one() } else { T::zero() },
            );
            crate::receipt::finish("recover_rhs.gemv", timer);
        }
        if !fused && !exact && self.projected.is_none() {
            let sub = |(v, b): (&mut [T], &[T])| v.iter_mut().zip(b).for_each(|(v, &b)| *v -= b);
            match self.pool.as_deref() {
                Some(pool) => pool.install(|| match crate::algebra::row_chunk::<T>(bz.len()) {
                    Some(c) => self
                        .workz
                        .par_chunks_mut(c)
                        .zip(bz.par_chunks(c))
                        .for_each(sub),
                    None => sub((&mut self.workz, bz)),
                }),
                None => sub((&mut self.workz, bz)),
            }
        }
        let block_timer = crate::receipt::start();
        apply_block_pool_with_world(
            self.mpi_world(),
            &self.pool,
            &self.scaling_lanes,
            self.scaling_tiles,
            self.scaling_workers,
            &mut self.blocks,
            z,
            &self.workz,
            if fused {
                ScalingAction::Recover(x)
            } else {
                ScalingAction::Apply(true)
            },
        );
        for (&v, &row) in self.retained_rhs.iter().zip(&self.retained_rows) {
            z[row] = v;
        }
        crate::receipt::finish("recover_rhs.scaling", block_timer);
        let finite = out.is_finite();
        crate::receipt::finish("recover_rhs", phase_timer);
        finite
    }

    #[cfg(test)]
    fn solve_raw(&mut self, out: &mut [T], rhs: &[T], settings: &CoreSettings<T>) -> bool {
        let owned = self.A.take().expect("owned A required for test solve_raw");
        let ok = self.solve_raw_with_a(&owned, out, rhs, settings);
        self.A = Some(owned);
        ok
    }

    fn solve_raw_with_a(
        &mut self,
        a_mat: &CscMatrix<T>,
        out: &mut [T],
        rhs: &[T],
        settings: &CoreSettings<T>,
    ) -> bool {
        self.solve_reduced(a_mat, out, rhs, settings)
            && crate::mpi::all_succeeded(self.recover_rhs(a_mat, out, rhs))
    }

    /// The reduced half of `solve_raw`: condense `rhs` and solve for
    /// `out[..n]` and the retained rows; `recover_rhs` finishes `out`.
    fn solve_reduced(
        &mut self,
        a_mat: &CscMatrix<T>,
        out: &mut [T],
        rhs: &[T],
        settings: &CoreSettings<T>,
    ) -> bool {
        self.prepare_rhs(a_mat, rhs);
        self.reduced.setrhs(&self.workx, &self.retained_rhs);
        let reduced_ok = self.reduced.solve(
            Some(&mut out[..self.n]),
            Some(&mut self.retained_rhs),
            settings,
        );
        crate::mpi::all_succeeded(reduced_ok)
    }

    #[cfg(test)]
    fn residual(&mut self, out: &mut [T], rhs: &[T], solution: &[T], reuse_forward: bool) -> T {
        let a_mat = self.owned_a().clone();
        self.refinement_residual(&a_mat, out, Some(rhs), solution, reuse_forward, None)
    }

    /// With a threshold, the error vector is scratch if the norm passes.
    /// A correction, the rounding-floor check and GMRES always see all rows.
    fn refinement_residual(
        &mut self,
        a_mat: &CscMatrix<T>,
        out: &mut [T],
        rhs: Option<&[T]>,
        solution: &[T],
        reuse_forward: bool,
        threshold: Option<T>,
    ) -> T {
        let timer = crate::receipt::start();
        let r = self.residual_inner(a_mat, out, rhs, solution, reuse_forward, threshold);
        crate::receipt::finish("residual", timer);
        r
    }

    fn residual_inner(
        &mut self,
        a_mat: &CscMatrix<T>,
        out: &mut [T],
        rhs: Option<&[T]>,
        solution: &[T],
        reuse_forward: bool,
        threshold: Option<T>,
    ) -> T {
        // A correction or a Krylov trial always requests a fresh product.
        let reuse_forward = reuse_forward
            && !self.fused_sampled()
            && ((self.projected.is_none() && self.eliminated.is_none())
                || self.exact_forward(a_mat));
        // Aligned partitions: forward and scaling fill only this rank's rows
        // of ez, exchanged once at the end instead of twice.
        let aligned = self.align_sampled_parts();
        let rows = aligned.map(|w| rank_rows(&self.blocks, w));
        let (x, z) = solution.split_at(self.n);
        let (ex, ez) = out.split_at_mut(self.n);
        if let Some(rhs) = rhs {
            copy_pooled(ex, &rhs[..self.n], self.pool.as_deref());
            copy_pooled(ez, &rhs[self.n..], self.pool.as_deref());
        } else {
            ex.fill(T::zero());
            ez.fill(T::zero());
        }
        // These stages own disjoint output/scratch buffers. Sharing the existing
        // pool can fill block-tail idle time without changing either arithmetic
        // order or allocating another set of workers.
        let world = self.mpi_world();
        let Self {
            P,
            sampled,
            pool,
            workz,
            workh,
            blocks,
            eliminated: _,
            scaling_lanes,
            scaling_tiles,
            scaling_workers,
            sparse_products,
            a_panel,
            ..
        } = self;
        let A = a_mat;
        // Run the linear halves first on the whole pool. Inside the join below the scaling lanes
        // hold every other worker, so the linear lanes ran on the calling
        // worker alone (Λ27: the 272k-term adjoint took 11.7 ms median).
        // Each output keeps its operation order (P, linear, then blocks).
        let local_split = !reuse_forward
            && pool.as_ref().is_some_and(|p| p.current_num_threads() > 1)
            && sampled.as_ref().is_some_and(|(operator, work)| {
                if world.is_some() {
                    aligned.is_some() && scaling_lanes.len() > 1 && operator.aligned_jobs(work)
                } else {
                    operator.pooled_halves_apply(work, pool.as_ref())
                }
            });
        // Agree across MPI ranks so heterogeneous worker counts never reorder
        // the linear vs. sampled-block collectives.
        let split = match world {
            Some(w) => w.all_true(local_split),
            None => local_split,
        };
        if split {
            let (operator, work) = sampled.as_mut().unwrap();
            P.sym_up().symv(ex, x, -T::one(), T::one());
            work.linear_product_in_pool(
                operator,
                true,
                ex,
                z,
                -T::one(),
                T::one(),
                pool.as_ref(),
                "sampled.linear.adj",
            );
            work.linear_product_in_pool(
                operator,
                false,
                ez,
                x,
                -T::one(),
                T::one(),
                pool.as_ref(),
                "sampled.linear.fwd",
            );
        }
        // Queued: the residual's per-block sampled products and scaling
        // blocks form one job queue, so the longest jobs of both start first
        // and neither pass waits on the other's tail. Every output keeps its
        // operation order (the adjoint terms are added in block order after
        // the queue).
        let mut queued = false;
        if split && scaling_lanes.len() > 1 {
            let pool = pool.as_ref().unwrap();
            let (operator, work) = sampled.as_mut().unwrap();
            let __t = std::time::Instant::now();
            let (one, pooled) = (-T::one(), Some(pool));
            queued = match operator.block_product_jobs(ez, x, z, one, one, work, pooled) {
                Some(mut jobs) => {
                    let action = ScalingAction::Apply(false);
                    let workers = (*scaling_workers).min(pool.current_num_threads());
                    let local_lanes;
                    let (blocks, lanes, y, x) = match (aligned, &rows) {
                        (Some(w), Some(((lo, hi), _))) => {
                            let (i, n) = scaling_parts(blocks, w.size())[w.rank()];
                            local_lanes = owned_lanes(n, workers);
                            (
                                &mut blocks[i..i + n],
                                &local_lanes[..],
                                &mut workh[*lo..*hi],
                                &z[*lo..*hi],
                            )
                        }
                        _ => (&mut blocks[..], &scaling_lanes[..], &mut workh[..], z),
                    };
                    assign_ways(blocks, action_index(&action), workers);
                    let gemm = Some((pool.as_ref(), (*scaling_tiles).max(1)));
                    pool.install(|| {
                        jobs.extend(scaling_jobs(blocks, lanes, y, x, action, gemm));
                        crate::algebra::run_queue(jobs, workers);
                    });
                    true
                }
                None => false,
            };
            if queued {
                operator.add_block_adjoints(ex, work);
                crate::receipt::phase("residual.queue", __t.elapsed());
            }
        }
        let mut products = || {
            if split {
                let (operator, work) = sampled.as_mut().unwrap();
                let __t = std::time::Instant::now();
                operator.adjoint_blocks_with_pool(ex, z, -T::one(), work, pool.as_ref());
                crate::receipt::phase("residual.adj", __t.elapsed());
                let __t = std::time::Instant::now();
                operator.forward_blocks_with_pool(ez, x, -T::one(), work, pool.as_ref());
                crate::receipt::phase("residual.fwd", __t.elapsed());
                return;
            }
            P.sym_up().symv(ex, x, -T::one(), T::one());
            if let Some((operator, work)) = sampled {
                let __t = std::time::Instant::now();
                operator.apply_transpose_with_pool(ex, z, -T::one(), T::one(), work, pool.as_ref());
                crate::receipt::phase("residual.adj", __t.elapsed());
                if !reuse_forward {
                    let __t = std::time::Instant::now();
                    if aligned.is_some() {
                        operator.apply_owned_with_pool(
                            ez,
                            x,
                            -T::one(),
                            T::one(),
                            work,
                            pool.as_ref(),
                        );
                    } else {
                        operator.apply_with_pool(ez, x, -T::one(), T::one(), work, pool.as_ref());
                    }
                    crate::receipt::phase("residual.fwd", __t.elapsed());
                }
            } else {
                // Residual verification always evaluates against the original
                // CSC matrix A (never through compressed eliminated panels).
                Self::sparse_gemv(
                    world,
                    sparse_products.as_ref(),
                    A,
                    a_panel.as_ref(),
                    true,
                    ex,
                    z,
                    -T::one(),
                    T::one(),
                );
                if !reuse_forward {
                    Self::sparse_gemv(
                        world,
                        sparse_products.as_ref(),
                        A,
                        a_panel.as_ref(),
                        false,
                        ez,
                        x,
                        -T::one(),
                        T::one(),
                    );
                }
            }
            if reuse_forward {
                // solve_raw just evaluated A*x-bz at this exact returned x.
                // Reuse that original-operator product only for the initial point;
                // adding a refinement correction invalidates it.
                for (e, &a_minus_b) in ez.iter_mut().zip(workz.iter()) {
                    *e = -a_minus_b;
                }
            }
        };
        let mut scaling = || {
            let __t = std::time::Instant::now();
            if let (Some(w), Some(((y0, y1), _))) = (aligned, &rows) {
                scale_owned_into(
                    w,
                    pool,
                    *scaling_tiles,
                    blocks,
                    &mut workh[*y0..*y1],
                    &z[*y0..*y1],
                    ScalingAction::Apply(false),
                );
            } else {
                apply_scaling_pool_with_world(
                    world,
                    pool,
                    scaling_lanes,
                    *scaling_tiles,
                    *scaling_workers,
                    blocks,
                    workh,
                    z,
                    false,
                );
            }
            crate::receipt::phase("residual.scale", __t.elapsed());
        };
        if !queued {
            if let Some(pool) = pool
                .as_ref()
                .filter(|_| world.is_none() && scaling_lanes.len() > 1)
            {
                pool.install(|| rayon::join(products, scaling));
            } else {
                products();
                scaling();
            }
        }
        // Only owned rows will be published below. The remaining scratch
        // entries are invalid until scaled_solution gathers them.
        if let Some(((a, b), _)) = &rows {
            crate::algebra::add_assign(&mut ez[*a..*b], &self.workh[*a..*b]);
        } else {
            crate::algebra::add_assign(ez, &self.workh);
        }
        // The matrix-free ORE equation is stored in inverse-Hessian
        // coordinates. Check Hs⁻¹(bz − Ax) + z there, even after adding
        // a correction, without ever building the dense Hs.
        // Run independent matrix-free ORE blocks concurrently on `self.pool`
        // with `inner_parallel::Guard` instead of stalling on 1 core.
        let free_ore_indices: Vec<usize> = self
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(bi, block)| match &block.scaling {
                Scaling::OreElim(o) if o.cone.matrix_free() => Some(bi),
                _ => None,
            })
            .collect();
        if !free_ore_indices.is_empty() {
            if T::IS_MPFR {
                let ez_ptr = ez.as_mut_ptr() as usize;
                let wh_ptr = self.workh.as_mut_ptr() as usize;
                let blocks = &self.blocks;
                let apply_block = |&bi: &usize| {
                    let block = &blocks[bi];
                    let Scaling::OreElim(o) = &block.scaling else {
                        unreachable!();
                    };
                    let r = block.rows.clone();
                    let len = r.len();
                    let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                    // SAFETY: distinct `OreElim` blocks own strictly disjoint row ranges `r`.
                    unsafe {
                        let scratch =
                            std::slice::from_raw_parts_mut((wh_ptr as *mut T).add(r.start), len);
                        let ez_slice =
                            std::slice::from_raw_parts_mut((ez_ptr as *mut T).add(r.start), len);
                        o.cone.hess_mul(scratch, ez_slice);
                        ez_slice.copy_from_slice(&z[r]);
                        crate::algebra::add_assign(ez_slice, scratch);
                        scratch.fill(T::zero());
                    }
                };
                match self.pool.as_ref().filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| {
                        if free_ore_indices.len() > 1 {
                            free_ore_indices.par_iter().for_each(apply_block);
                        } else {
                            apply_block(&free_ore_indices[0]);
                        }
                    }),
                    None => free_ore_indices.iter().for_each(apply_block),
                }
            } else {
                for bi in free_ore_indices {
                    ez[self.blocks[bi].rows.clone()].fill(T::zero());
                }
            }
        }
        self.workh_partial = aligned.is_some();
        if let (Some(w), Some(((y0, y1), ranges))) = (aligned, rows) {
            // Replicated x plus the union of the owned rows is the full
            // residual. Exchange exact MPFR maxima before shipping PSD rows.
            if let Some(tol) = threshold.filter(|_| T::IS_MPFR) {
                let own = &ez[y0..y1];
                let local = if ex.is_finite() && own.is_finite() {
                    T::max(ex.norm_inf(), own.norm_inf())
                } else {
                    -T::one() // finite sentinel, including for the wire codec
                };
                let mut maxima = vec![T::zero(); w.size()];
                let slots: Vec<_> = (0..w.size()).map(|r| (r, 1)).collect();
                w.gather_slice(&[local], &slots, &mut maxima);
                if maxima.iter().any(|&v| v < T::zero()) {
                    return T::infinity();
                }
                let norm = maxima.norm_inf();
                if norm <= tol {
                    return norm;
                }
            }
            w.gather_subslice(ez, y0..y1, &ranges);
        }
        if out.is_finite() {
            out.norm_inf()
        } else {
            T::infinity()
        }
    }
}

impl<T: FloatT> CondensedKKTSolver<T> {
    /// `workz <- L*x - bz` for the unsampled part: the first half of the
    /// fused sampled `recover_rhs`.
    fn recover_linear(&mut self, x: &[T], bz: &[T]) {
        let (operator, work) = self.sampled.as_mut().unwrap();
        work.linear_product_in_pool(
            operator,
            false,
            &mut self.workz,
            x,
            T::one(),
            T::zero(),
            self.pool.as_ref(),
            "sampled.linear.recover",
        );
        let subtract = |(v, &b): (&mut T, &T)| *v -= b;
        match &self.pool {
            Some(pool) if pool.current_num_threads() > 1 => pool.install(|| {
                self.workz
                    .par_iter_mut()
                    .zip(bz)
                    .with_min_len(4096)
                    .for_each(subtract)
            }),
            _ => self.workz.iter_mut().zip(bz).for_each(subtract),
        }
    }
}

mod elim;
use elim::*;

mod ore;
use ore::{ore_order, OreElimBlock};

mod selector;
pub(super) use selector::effective_memory_bytes;
use selector::{assembly_buffer_bytes, sparse_schur_pattern};
pub(crate) use selector::{parallel_assembly_allowed, parallel_assembly_budget_bytes};

#[path = "scaling.rs"]
mod scaling;
use scaling::*;

#[path = "psd.rs"]
mod psd_impl;
#[cfg(all(test, target_arch = "x86_64"))]
use psd_impl::SchurSink;
use psd_impl::TransformPanels;
#[cfg(test)]
pub(crate) use psd_impl::{PARALLEL_DOT_LANES, PARALLEL_TRANSFORM_LANES, POOLED_CONGRUENCE_TILES};

#[path = "kkt.rs"]
mod kkt_impl;

#[cfg(test)]
#[path = "tests/basic.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/parallel.rs"]
mod parallel_tests;

#[cfg(test)]
#[path = "tests/graded.rs"]
mod graded_action_tests;

/// `dst.copy_from_slice(src)`, split over `pool` for long vectors (wide
/// values make a serial copy of hundreds of thousands of rows tens of
/// milliseconds on the critical path of every residual).
fn copy_pooled<T: Copy + Send + Sync>(dst: &mut [T], src: &[T], pool: Option<&rayon::ThreadPool>) {
    const CHUNK: usize = 1 << 14;
    match pool {
        Some(p) if dst.len() > 2 * CHUNK && p.current_num_threads() > 1 => p.install(|| {
            dst.par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK))
                .for_each(|(d, s)| d.copy_from_slice(s))
        }),
        _ => dst.copy_from_slice(src),
    }
}
