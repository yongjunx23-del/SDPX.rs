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
    // Fused sampled recovery workspace; empty for every other block.
    mat3c: Matrix<T>,
    // svec of W·z of the last fused recovery above binary64: the matrix its
    // congruence z = Rinvᵀ·M·Rinv started from.
    preimage: Vec<T>,
    columns: Vec<Column>,
    schur_values: Vec<T>,
    // Local columns in destination CSC order; built only for pooled publish.
    schur_columns: Vec<u32>,
    sampled: Option<SampledPsd<T>>,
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
    #[cfg(feature = "cuda")]
    gpu_schur: Option<sdpx_cuda::GpuPsdSchur>,
    #[cfg(feature = "cuda")]
    gpu_schur_failed: bool,
    #[cfg(feature = "cuda")]
    gpu_packed_buf: Vec<f64>,
}

struct SampledPsd<T> {
    operator: Arc<SampledOperator<T>>,
    block: usize,
    work: SampledSchurWorkspace<T>,
    pair_lanes: Vec<usize>,
    adjoint: Vec<T>,
}

// Immutable scaling snapshots with private arithmetic scratch. These are
// operator data, not another cone/solver state machine. Retained cone Hessians
// use the same formulas as their existing mul_Hs implementations.

enum Scaling<T> {
    Psd(Box<PsdBlock<T>>),
    Orthant {
        w: Vec<T>,
        rows: Vec<Vec<(usize, usize)>>,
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
        rows: Vec<Vec<(usize, usize)>>,
    },
    /// An eliminated 2×2 PSD cone (3 svec rows): enters the Schur complement
    /// through its explicit 3×3 `W⁻¹` map built from `Rinv` (column-major).
    Psd2Elim {
        r: [T; 4],
        rinv: [T; 4],
        rows: Vec<Vec<(usize, usize)>>,
    },
    #[cfg(feature = "extra-cones")]
    Dense3([T; 6]),
    /// A retained operator relative entropy cone: a copy of its factored
    /// scaling for products with Hs (the reduced solver reads the cone).
    Ore(Box<OpRelEntropyCone<T>>),
    /// An eliminated operator relative entropy cone (`n >= 4`, single-process):
    /// contributes `μ Zᵀ Z` to the primal Schur complement without forming `S₀⁻¹`.
    OreElim(Box<OreElimBlock<T>>),
    OreLimit(Box<OpRelEntropyLimitCone<T>>),
    #[cfg(feature = "extra-cones")]
    GenPower {
        p: Vec<T>,
        q: Vec<T>,
        r: Vec<T>,
        d1: Vec<T>,
        d2: T,
        mu: T,
    },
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
            if p.sampled.is_none() && !p.columns.is_empty() {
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

pub(crate) struct CondensedKKTSolver<T: FloatT> {
    matching_psd: Option<Vec<(usize, usize)>>,
    n: usize,
    P: CscMatrix<T>,
    A: CscMatrix<T>,
    blocks: Vec<Block<T>>,
    /// Schur plan of the orthant and eliminated SOC rows (first assembly).
    eliminated: Option<EliminatedRows<T>>,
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
    /// `solve_many` column left unrefined, and whether its step bounds are
    /// prepared (`skip_refinement`).
    unrefined: Option<(usize, bool)>,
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
    // |A| of the ordinary (non-sampled) rows in binary64 units of its largest
    // entry, for the zero-cone rounding floor (`at_floor`); built on first use.
    linear_abs: std::sync::OnceLock<(T, Vec<f64>)>,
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
    pub(crate) fn prefer_condensed(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
    ) -> bool {
        prefer_condensed(P, A, cones, settings)
    }

    pub(crate) fn new(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        types: &[SupportedConeT<T>],
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
    ) -> Self {
        Self::new_with_values(P, A, types, cones, settings, true)
    }

    /// [`Self::new`] for a problem whose every PSD cone is a sampled block
    /// and whose other cones are zero or nonnegative cones: products then use
    /// the sampled factors, so the solver keeps values for non-PSD rows only.
    pub(crate) fn new_fully_sampled(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        types: &[SupportedConeT<T>],
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
    ) -> Self {
        Self::new_with_values(P, A, types, cones, settings, false)
    }

    fn mpi_world(&self) -> Option<crate::mpi::World> {
        crate::mpi::World::get()
    }

    fn new_with_values(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        types: &[SupportedConeT<T>],
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
        keep_values: bool,
    ) -> Self {
        let (n, m) = (A.n, A.m);
        assert!(n > 0, "condensed KKT requires primal variables");
        assert_eq!(P.size(), (n, n));
        assert_eq!(cones.numel(), m);
        assert_eq!(types.len(), cones.len());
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
                SupportedCone::PSDTriangleCone(c) if keep_values && eliminated_psd(c.n) => {
                    let psd2 = psd2_starts.len();
                    row_psd2[rows.clone()].fill(psd2 as u32);
                    psd2_starts.push(rows.start);
                    psd2_entries.push(vec![Vec::new(); rows.len()]);
                }
                SupportedCone::PSDTriangleCone(c) => {
                    let psd = psd_starts.len();
                    row_psd[rows.clone()].fill(psd as u32);
                    psd_starts.push(rows.start);
                    psd_numels.push(rows.len());
                    if keep_values {
                        let mut coordinates = Vec::with_capacity(rows.len());
                        for j in 0..c.n {
                            for i in 0..=j {
                                coordinates.push((i, j));
                            }
                        }
                        psd_coordinates.push(coordinates);
                    }
                    psd_columns.push(Vec::new());
                }
                SupportedCone::NonnegativeCone(_) => {
                    let orthant = orthant_starts.len();
                    row_orthant[rows.clone()].fill(orthant as u32);
                    orthant_starts.push(rows.start);
                    orthant_entries.push(vec![Vec::new(); rows.len()]);
                }
                SupportedCone::SecondOrderCone(c) if eliminated_soc(c.dim) => {
                    let soc = soc_starts.len();
                    row_soc[rows.clone()].fill(soc as u32);
                    soc_starts.push(rows.start);
                    soc_entries.push(vec![Vec::new(); rows.len()]);
                }
                SupportedCone::OpRelEntropyCone(c) if keep_values && eliminated_ore::<T>(c.n) => {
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
        // A structure-only build keeps values just for non-PSD rows, in a
        // compact copy that orthant entries address.
        let mut compact_colptr = vec![0];
        let mut compact_rowval = Vec::new();
        let mut compact_nzval = Vec::new();
        let mut psd_last_column = vec![usize::MAX; psd_columns.len()];
        let mut ore_last_column = vec![usize::MAX; ore_columns.len()];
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
                    // Entries address A's values; a structure-only (fully
                    // sampled) build keeps none, and the sampled operator
                    // replaces them, so record only the column pattern.
                    if keep_values {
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
                let orthant = row_orthant[row];
                if orthant != u32::MAX {
                    let orthant = orthant as usize;
                    orthant_entries[orthant][row - orthant_starts[orthant]].push((col, position));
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
            compact_colptr.push(compact_rowval.len());
        }
        for (ore, &last) in ore_last_column.iter().enumerate() {
            if last != usize::MAX {
                ore_ptr[ore].push(ore_nz[ore].len());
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
            let scaling = match cone {
                SupportedCone::PSDTriangleCone(c) if keep_values && eliminated_psd(c.n) => {
                    Scaling::Psd2Elim {
                        r: [T::zero(); 4],
                        rinv: [T::zero(); 4],
                        rows: psd2_taken
                            .next()
                            .expect("one entry set per eliminated PSD2"),
                    }
                }
                SupportedCone::PSDTriangleCone(c) => {
                    let (columns, numel) = psd_taken.next().expect("one column set per PSD cone");
                    Scaling::Psd(Box::new(PsdBlock::from_columns(
                        c.n,
                        numel,
                        columns,
                        keep_values,
                    )))
                }
                SupportedCone::NonnegativeCone(c) => {
                    let entries = orthant_taken.next().expect("one entry set per orthant");
                    Scaling::Orthant {
                        w: c.w.clone(),
                        rows: entries,
                    }
                }
                SupportedCone::ZeroCone(_) => Scaling::Zero,
                SupportedCone::SecondOrderCone(c) if eliminated_soc(c.dim) => Scaling::SocElim {
                    w: c.w.clone(),
                    eta: c.η,
                    rows: soc_taken.next().expect("one entry set per eliminated SOC"),
                },
                SupportedCone::SecondOrderCone(c) => Scaling::Soc {
                    w: c.w.clone(),
                    eta: c.η,
                },
                #[cfg(feature = "extra-cones")]
                SupportedCone::ExponentialCone(_) | SupportedCone::PowerCone(_) => {
                    Scaling::Dense3([T::zero(); 6])
                }
                SupportedCone::OpRelEntropyCone(c) if keep_values && eliminated_ore::<T>(c.n) => {
                    let (((columns, ptr), nz), a_pos) =
                        ore_taken.next().expect("one column set per eliminated ORE");
                    Scaling::OreElim(Box::new(OreElimBlock::new(
                        c.clone(),
                        columns,
                        ptr,
                        nz,
                        a_pos,
                    )))
                }
                SupportedCone::OpRelEntropyCone(c) => Scaling::Ore(Box::new(c.clone())),
                SupportedCone::OpRelEntropyLimitCone(c) => Scaling::OreLimit(Box::new(c.clone())),
                #[cfg(feature = "extra-cones")]
                SupportedCone::GenPowerCone(c) => Scaling::GenPower {
                    p: c.data.p.clone(),
                    q: c.data.q.clone(),
                    r: c.data.r.clone(),
                    d1: c.data.d1.clone(),
                    d2: c.data.d2,
                    mu: c.data.μ,
                },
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
        let pattern = sparse_schur_pattern(P, &blocks);
        let count = pattern
            .as_ref()
            .map_or_else(|| triangular_number(n), |(_, rows)| rows.len());
        let pool = cones.thread_pool();
        // Independent cones keep their publish order, with contribution
        // storage bounded by this process's share of the node allocation.
        let parallel_assembly = parallel_assembly_allowed(
            pool.is_some(),
            assembly_buffer_bytes(&blocks),
            parallel_assembly_budget_bytes(),
        );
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
        debug_assert_eq!(reduced.kkt_matrix_mut().colptr[n], count);
        crate::receipt::memory_mark("kkt reduced solver");
        let mut solver = Self {
            matching_psd: None,
            n,
            P: P.clone(),
            A: if keep_values {
                A.clone()
            } else {
                // Structure only (see `new_fully_sampled`): the sampled
                // operator supplies PSD rows, so only other rows keep values.
                CscMatrix::new(A.m, A.n, compact_colptr, compact_rowval, compact_nzval)
            },
            blocks,
            eliminated: None,
            a_panel: if keep_values {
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
            unrefined: None,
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
            linear_abs: Default::default(),
            retained_rhs: vec![T::zero(); nr],
            pool,
            parallel_assembly,
            plan_threads: 0,
            scaling_lanes: Vec::new(),
            scaling_tiles: 1,
            scaling_workers: 1,
            inner_schur: false,
            inner_sampled: None,
            sampled: None,
            sparse_products: (world.is_some() && crate::algebra::sparse_parallel::worthwhile(A))
                .then(|| crate::algebra::sparse_parallel::SparseParallel::new(A)),
            counters: Default::default(),
        };
        if let Some(plan) = &mut solver.sparse_products {
            plan.configure(A, solver.pool.clone());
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
        eliminated: Option<&EliminatedRows<T>>,
        pool: Option<&rayon::ThreadPool>,
        transpose: bool,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
    ) {
        if world.is_none() {
            if let Some(elim) = eliminated {
                if !transpose {
                    if elim.try_forward_gemv(a, plan, y, x, alpha, beta, pool) {
                        return;
                    }
                } else if elim.try_transpose_gemv(a, y, x, alpha, beta, pool) {
                    return;
                }
            }
        }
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

    /// Setup-only reservation for later use of an external shared pool.
    /// Existing allocations survive pool removal.
    pub(crate) fn prepare_shared_pool(&mut self) {
        let bytes = assembly_buffer_bytes(&self.blocks);
        if parallel_assembly_allowed(true, bytes, parallel_assembly_budget_bytes()) {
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
                if let Some(sampled) = &mut p.sampled {
                    let dense =
                        sampled
                            .work
                            .configure_parallel(if allow_inner { workers } else { 1 });
                    let costs: Vec<_> = (1..=p.columns.len())
                        .map(|n| 8 * n as u128 * words * words)
                        .collect();
                    let pairs: u128 = costs.iter().sum();
                    let lanes = if allow_inner {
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
                    if p.sparse_column_lanes.len() > 1 {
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

    fn assemble(&mut self) -> bool {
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
                .get_or_insert_with(|| matching_psd_blocks(&self.blocks, &self.A.nzval));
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
        #[cfg(feature = "cuda")]
        if let Some(ok) = self.try_assemble_gpu_direct(&owner) {
            return ok;
        }
        let parallel_publication = self.scaling_workers > 1 && self.n > 1;
        let timer = crate::receipt::start();
        // Each PSD block owns its contribution buffer. After joining, each
        // destination column publishes the blocks in their original cone order.
        if self.parallel_assembly {
            let inner_schur = self.inner_schur;
            let inner_sampled = self.inner_sampled;
            let matrix_values = &self.A.nzval;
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
                        Scaling::Psd(psd) if psd.sampled.is_none() => {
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
                        if inner_sampled == Some(block.rows.start) {
                            if let Some(sampled) = &psd.sampled {
                                if sampled.pair_lanes.len() > 1 {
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
                        }
                        let split_columns =
                            psd.sampled.is_none() && psd.sparse_column_lanes.len() > 1;
                        if split_columns {
                            split_sparse_columns(
                                &psd.columns,
                                &psd.Ginv,
                                matrix_values,
                                &mut output,
                                &psd.sparse_column_lanes,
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
        let schur = self.reduced.kkt_matrix_mut();
        match pool.as_deref().filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| {
                schur.nzval[..self.schur_nnz]
                    .par_chunks_mut(8192)
                    .for_each(|chunk| chunk.fill(T::zero()))
            }),
            None => schur.nzval[..self.schur_nnz].fill(T::zero()),
        }
        // A complete upper Schur stores rows 0..=j in column j: address
        // entries directly instead of searching the column.
        let dense = self.schur_nnz == triangular_number(self.n);
        let position = |schur: &CscMatrix<T>, i: usize, j: usize| {
            if dense {
                schur.colptr[j] + i
            } else {
                schur_position(schur, i, j)
            }
        };
        for j in 0..self.n {
            for p in self.P.colptr[j]..self.P.colptr[j + 1] {
                let i = self.P.rowval[p];
                if i <= j {
                    let q = position(schur, i, j);
                    schur.nzval[q] += self.P.nzval[p];
                }
            }
        }
        if self.parallel_assembly {
            match pool.as_deref().filter(|_| parallel_publication) {
                Some(pool) => {
                    // Split at whole CSC columns, balancing stored entries.
                    // Each slice has one writer; no per-pair map is duplicated.
                    let colptr = &schur.colptr[..=self.n];
                    let cells = self.schur_nnz.div_ceil(self.scaling_workers.min(self.n));
                    let mut values = &mut schur.nzval[..self.schur_nnz];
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
                        psd.compute_schur(&self.A.nzval, |_, _, k, v| {
                            for _ in index..next {
                                schur.nzval[k] += v;
                            }
                        });
                    } else {
                        psd.add_schur(&self.A.nzval, &mut schur.nzval, pool.as_deref());
                    }
                }
            }
        }
        // Publication, or the whole PSD Schur without contribution buffers.
        crate::receipt::finish("assemble.publish", timer);
        let timer = crate::receipt::start();
        // Orthant and eliminated SOC rows form one Gram BᵀB.
        let elim = self.eliminated.get_or_insert_with(|| {
            EliminatedRows::new(
                &self.blocks,
                &self.A.nzval,
                |i, j| position(schur, i, j),
                pool.as_deref(),
            )
        });
        elim.accumulate(
            &mut schur.nzval,
            &self.blocks,
            &self.A.nzval,
            pool.as_deref(),
        );
        crate::receipt::finish("assemble.elim", timer);
        let timer = crate::receipt::start();
        for block in &mut self.blocks {
            if let Scaling::OreElim(ore) = &mut block.scaling {
                ore.add_schur(&self.A.nzval, &mut schur.nzval, pool.as_deref());
            }
        }
        crate::receipt::finish("assemble.ore", timer);
        schur.nzval[..self.schur_nnz].is_finite()
    }

    /// Optimization A: Assemble base (`P` + sparse PSD columns + `elim` + `ore`) on CPU,
    /// upload packed upper base to `GpuDenseBlock`, and accumulate every GPU-eligible dense PSD
    /// block directly into `GpuDenseBlock`'s VRAM `d_L` (eliminating `d_packed` D2H, CPU
    /// `assemble.publish`, and `H` H2D).
    #[cfg(feature = "cuda")]
    fn try_assemble_gpu_direct(&mut self, owner: &[usize]) -> Option<bool> {
        if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>()
            || self.mpi_world().is_some()
            || !sdpx_cuda::available()
        {
            return None;
        }
        // Probe whether the reduced linear solver is a GPU-capable DenseBlockSolver.
        self.reduced.gpu_db_prepare_schur(self.n)?;
        let dense = self.schur_nnz == triangular_number(self.n);

        let nblocks = self.blocks.len();
        let source = |i: usize| owner.get(i).copied().unwrap_or(i);
        let mut gpu_direct = vec![false; nblocks];
        let mut mult = vec![0.0f64; nblocks];
        let mut any_gpu = false;
        for i in 0..nblocks {
            let s = source(i);
            mult[s] += 1.0;
            if s == i {
                if let Scaling::Psd(psd) = &mut self.blocks[i].scaling {
                    if psd.is_gpu_direct_eligible(&self.A.nzval) {
                        gpu_direct[i] = true;
                        any_gpu = true;
                    }
                }
            }
        }
        if !any_gpu {
            return None;
        }

        let has_base = self.P.nnz() > 0
            || (0..nblocks).any(|i| {
                let s = source(i);
                match &self.blocks[s].scaling {
                    Scaling::Psd(psd) => {
                        !gpu_direct[s] || psd.columns.iter().any(|c| c.sparse)
                    }
                    Scaling::Orthant { .. }
                    | Scaling::SocElim { .. }
                    | Scaling::Psd2Elim { .. }
                    | Scaling::OreElim(_) => true,
                    _ => false,
                }
            });

        if has_base {
            let timer = crate::receipt::start();
            let pool = self.pool.clone();
            let schur = self.reduced.kkt_matrix_mut();
            match pool.as_deref().filter(|p| p.current_num_threads() > 1) {
                Some(pool) => pool.install(|| {
                    schur.nzval[..self.schur_nnz]
                        .par_chunks_mut(8192)
                        .for_each(|chunk| chunk.fill(T::zero()))
                }),
                None => schur.nzval[..self.schur_nnz].fill(T::zero()),
            }
            for j in 0..self.n {
                for p in self.P.colptr[j]..self.P.colptr[j + 1] {
                    let i = self.P.rowval[p];
                    if i <= j {
                        let dst = if dense {
                            schur.colptr[j] + i
                        } else {
                            schur_position(schur, i, j)
                        };
                        schur.nzval[dst] += self.P.nzval[p];
                    }
                }
            }
            for i in 0..nblocks {
                let s = source(i);
                if gpu_direct[s] {
                    if let Scaling::Psd(psd) = &self.blocks[s].scaling {
                        psd.add_sparse_only(&self.A.nzval, &mut schur.nzval, pool.as_deref());
                    }
                } else if let Scaling::Psd(psd) = &mut self.blocks[s].scaling {
                    psd.add_schur(&self.A.nzval, &mut schur.nzval, pool.as_deref());
                }
            }
            let elim = self.eliminated.get_or_insert_with(|| {
                EliminatedRows::new(
                    &self.blocks,
                    &self.A.nzval,
                    |i, j| {
                        if dense {
                            schur.colptr[j] + i
                        } else {
                            schur_position(schur, i, j)
                        }
                    },
                    pool.as_deref(),
                )
            });
            elim.accumulate(
                &mut schur.nzval,
                &self.blocks,
                &self.A.nzval,
                pool.as_deref(),
            );
            for block in &mut self.blocks {
                if let Scaling::OreElim(ore) = &mut block.scaling {
                    ore.add_schur(&self.A.nzval, &mut schur.nzval, pool.as_deref());
                }
            }
            if !schur.nzval[..self.schur_nnz].is_finite() {
                return Some(false);
            }
            crate::receipt::finish("assemble.base", timer);
        }

        let gpu_timer = crate::receipt::start();
        let db = self
            .reduced
            .gpu_db_init_schur_from_kkt(self.n, self.schur_nnz, !has_base)?;
        for i in 0..nblocks {
            if gpu_direct[i] && mult[i] > 0.0 {
                if let Scaling::Psd(psd) = &mut self.blocks[i].scaling {
                    if !psd.eval_gpu_add_db(&self.A.nzval, db, mult[i]) {
                        return None;
                    }
                }
            }
        }
        let mut diag_out = vec![0.0f64; self.n];
        if !db.get_diag(&mut diag_out) {
            return None;
        }
        crate::receipt::finish("assemble.gpu_direct", gpu_timer);

        if !diag_out.iter().all(|v| v.is_finite()) {
            return Some(false);
        }
        // Mirror the exact assembled diagonal back into KKT.nzval so static regularization
        // (`norm_inf` of diagonal) and `diag_shift` recovery see the true Schur diagonal.
        let schur = self.reduced.kkt_matrix_mut();
        for (j, &d) in diag_out.iter().enumerate() {
            let diag_pos = schur.colptr[j + 1] - 1;
            debug_assert_eq!(schur.rowval[diag_pos], j);
            // SAFETY: T == f64.
            schur.nzval[diag_pos] = unsafe { *(&d as *const f64 as *const T) };
        }
        self.reduced.gpu_db_mark_preloaded(diag_out);
        Some(true)
    }

    pub(crate) fn fused_sampled(&self) -> bool {
        self.sampled.is_some() && self.mpi_world().is_none()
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
                .any(|b| matches!(&b.scaling, Scaling::Psd(p) if p.sampled.is_none()))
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
                    match &p.sampled {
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
                if p.sampled.is_some() {
                    let other = mats.next().unwrap();
                    if other.size() != p.mat3c.size() {
                        *other = Matrix::zeros(p.mat3c.size());
                    }
                    std::mem::swap(&mut p.mat3c, other);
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

    fn prepare_rhs(&mut self, rhs: &[T]) {
        let phase_timer = crate::receipt::start();
        let (bx, bz) = rhs.split_at(self.n);
        let fused = self.fused_sampled();
        let block_timer = crate::receipt::start();
        let aligned = if fused {
            None
        } else {
            self.align_sampled_parts()
        };
        if let Some(world) = aligned {
            // The sampled adjoint below reads only this rank's block rows.
            let ((y0, y1), _) = rank_rows(&self.blocks, world);
            let local = scale_owned(
                world,
                &self.pool,
                self.scaling_tiles,
                &mut self.blocks,
                &bz[y0..y1],
                ScalingAction::Apply(true),
            );
            self.workz.fill(T::zero());
            self.workz[y0..y1].copy_from_slice(&local);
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
        self.workx.copy_from_slice(bx);
        if fused {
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
            for block in &self.blocks {
                if let Scaling::Psd(p) = &block.scaling {
                    if let Some(s) = &p.sampled {
                        let start = s.operator.blocks()[s.block].column_start;
                        for (dst, &v) in self.workx[start..].iter_mut().zip(&s.adjoint) {
                            *dst += v;
                        }
                    }
                }
            }
        } else if let Some((operator, work)) = &mut self.sampled {
            operator.apply_transpose_with_pool(
                &mut self.workx,
                &self.workz,
                T::one(),
                T::one(),
                work,
                self.pool.as_ref(),
            );
        } else {
            let timer = crate::receipt::start();
            Self::sparse_gemv(
                self.mpi_world(),
                self.sparse_products.as_ref(),
                &self.A,
                self.a_panel.as_ref(),
                self.eliminated.as_ref(),
                self.pool.as_deref(),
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

    /// `skip_zero`: the caller supplies zero-cone duals and never reuses
    /// `workz` on those rows, so their A·x is not formed.
    fn recover_rhs(&mut self, out: &mut [T], rhs: &[T]) -> bool {
        let phase_timer = crate::receipt::start();
        let bz = &rhs[self.n..];
        let (x, z) = out.split_at_mut(self.n);
        let fused = self.fused_sampled();
        let aligned = !fused && self.align_sampled_parts().is_some();
        if fused {
            // `L x - bz` feeds only blocks recovered from `workz`; sampled PSD,
            // zero and retained rows never read it (and the fused residual
            // recomputes its own forward product), so skip it without them.
            if self.blocks.iter().any(|b| match &b.scaling {
                Scaling::Psd(p) => p.sampled.is_none(),
                Scaling::Orthant { .. }
                | Scaling::SocElim { .. }
                | Scaling::Psd2Elim { .. }
                | Scaling::OreElim(_) => true,
                _ => false,
            }) {
                self.recover_linear(x, bz);
            }
        } else if let Some((operator, work)) = &mut self.sampled {
            // Aligned: only this rank's rows are needed by its scaling.
            if aligned {
                operator.apply_owned_with_pool(
                    &mut self.workz,
                    x,
                    T::one(),
                    T::zero(),
                    work,
                    self.pool.as_ref(),
                );
            } else {
                operator.apply_with_pool(
                    &mut self.workz,
                    x,
                    T::one(),
                    T::zero(),
                    work,
                    self.pool.as_ref(),
                );
            }
        } else {
            let timer = crate::receipt::start();
            Self::sparse_gemv(
                self.mpi_world(),
                self.sparse_products.as_ref(),
                &self.A,
                self.a_panel.as_ref(),
                self.eliminated.as_ref(),
                self.pool.as_deref(),
                false,
                &mut self.workz,
                x,
                T::one(),
                T::zero(),
            );
            crate::receipt::finish("recover_rhs.gemv", timer);
        }
        if !fused {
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

    fn solve_raw(&mut self, out: &mut [T], rhs: &[T], settings: &CoreSettings<T>) -> bool {
        self.solve_reduced(out, rhs, settings)
            && crate::mpi::all_succeeded(self.recover_rhs(out, rhs))
    }

    /// The reduced half of `solve_raw`: condense `rhs` and solve for
    /// `out[..n]` and the retained rows; `recover_rhs` finishes `out`.
    fn solve_reduced(&mut self, out: &mut [T], rhs: &[T], settings: &CoreSettings<T>) -> bool {
        self.prepare_rhs(rhs);
        self.reduced.setrhs(&self.workx, &self.retained_rhs);
        let reduced_ok = self.reduced.solve(
            Some(&mut out[..self.n]),
            Some(&mut self.retained_rhs),
            settings,
        );
        crate::mpi::all_succeeded(reduced_ok)
    }

    fn residual(&mut self, out: &mut [T], rhs: &[T], solution: &[T], reuse_forward: bool) -> T {
        let timer = crate::receipt::start();
        let r = self.residual_inner(out, Some(rhs), solution, reuse_forward);
        crate::receipt::finish("residual", timer);
        r
    }

    fn residual_zero_rhs(&mut self, out: &mut [T], solution: &[T]) -> T {
        let timer = crate::receipt::start();
        let r = self.residual_inner(out, None, solution, false);
        crate::receipt::finish("residual", timer);
        r
    }

    fn residual_inner(
        &mut self,
        out: &mut [T],
        rhs: Option<&[T]>,
        solution: &[T],
        reuse_forward: bool,
    ) -> T {
        // Never reuse a forward product computed through a compressed
        // elimination panel (`soc_panel`) when certifying a refinement residual.
        let has_compressed_panel = self
            .eliminated
            .as_ref()
            .is_some_and(|e| e.soc_panel.is_some());
        let reuse_forward = reuse_forward && !self.fused_sampled() && !has_compressed_panel;
        // Aligned partitions: forward and scaling fill only this rank's rows
        // of ez, exchanged once at the end instead of twice.
        let aligned = if self.fused_sampled() {
            None
        } else {
            self.align_sampled_parts()
        };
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
            A,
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
        // Single process: the linear halves of both sampled products run
        // first, on the whole pool. Inside the join below the scaling lanes
        // hold every other worker, so the linear lanes ran on the calling
        // worker alone (Λ27: the 272k-term adjoint took 11.7 ms median).
        // Each output keeps its operation order (P, linear, then blocks).
        let split = !reuse_forward
            && world.is_none()
            && pool.as_ref().is_some_and(|p| p.current_num_threads() > 1)
            && sampled
                .as_ref()
                .is_some_and(|(operator, work)| operator.pooled_halves_apply(work, pool.as_ref()));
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
        if split && aligned.is_none() && scaling_lanes.len() > 1 {
            let pool = pool.as_ref().unwrap();
            let (operator, work) = sampled.as_mut().unwrap();
            let __t = std::time::Instant::now();
            let (one, pooled) = (-T::one(), Some(pool));
            queued = match operator.block_product_jobs(ez, x, z, one, one, work, pooled) {
                Some(mut jobs) => {
                    let action = ScalingAction::Apply(false);
                    let workers = (*scaling_workers).min(pool.current_num_threads());
                    assign_ways(blocks, action_index(&action), workers);
                    let gemm = Some((pool.as_ref(), (*scaling_tiles).max(1)));
                    pool.install(|| {
                        jobs.extend(scaling_jobs(blocks, scaling_lanes, workh, z, action, gemm));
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
                    None,
                    pool.as_deref(),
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
                        None,
                        pool.as_deref(),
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
                let local = scale_owned(
                    w,
                    pool,
                    *scaling_tiles,
                    blocks,
                    &z[*y0..*y1],
                    ScalingAction::Apply(false),
                );
                workh.fill(T::zero());
                workh[*y0..*y1].copy_from_slice(&local);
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
        crate::algebra::add_assign(ez, &self.workh);
        // Matrix-free ORE rows hold by construction: recovery defines
        // `z_k = Hs⁻¹ (A_k x - b_k)`; refinement corrects `x` alone.
        for block in &self.blocks {
            if let Scaling::OreElim(o) = &block.scaling {
                if o.cone.matrix_free() {
                    ez[block.rows.clone()].fill(T::zero());
                }
            }
        }
        if let (Some(w), Some(((y0, y1), ranges))) = (aligned, rows) {
            w.gather_subslice(ez, y0..y1, &ranges);
        }
        self.workh_partial = aligned.is_some();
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
use ore::{eliminated_ore, OreElimBlock};

mod selector;
pub(super) use selector::effective_memory_bytes;
use selector::{assembly_buffer_bytes, sparse_schur_pattern};
pub(crate) use selector::{
    parallel_assembly_allowed, parallel_assembly_budget_bytes, prefer_condensed,
};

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
