#![allow(non_snake_case)]

use super::*;
use crate::algebra::sparse_parallel::SparseParallel;
use crate::solver::kkt::{HasLinearSolverInfo, KKTSolver, LinearSolverInfo};
use crate::solver::{cones::*, core::CoreSettings};
use std::iter::zip;

// -------------------------------------
// KKTSolver using direct LDL factorisation
// -------------------------------------

pub(crate) type BoxedDirectLDLSolver<T> = Box<dyn DirectLDLSolver<T> + Send + Sync>;

/// Identity backend for an empty local KKT system.
///
/// QDLDL (and the other numerical providers) expect at least one factor
/// entry.  Owner-local condensed systems can nevertheless be legitimately
/// zero-dimensional, so keep that case explicit instead of introducing a
/// dummy variable that would leak into the Schur complement.
struct EmptyDirectLDLSolver;

impl HasLinearSolverInfo for EmptyDirectLDLSolver {
    fn linear_solver_info(&self) -> LinearSolverInfo {
        LinearSolverInfo {
            name: "empty".to_string(),
            threads: 1,
            nnzA: 0,
            nnzL: 0,
        }
    }
}

impl<T: FloatT> DirectLDLSolver<T> for EmptyDirectLDLSolver {
    fn update_values(&mut self, index: &[usize], values: &[T]) {
        debug_assert!(index.is_empty() && values.is_empty());
    }

    fn scale_values(&mut self, index: &[usize], _scale: T) {
        debug_assert!(index.is_empty());
    }

    fn solve(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]) {
        debug_assert_eq!(kkt.n, 0);
        debug_assert!(x.is_empty() && b.is_empty());
    }

    fn refactor(&mut self, kkt: &CscMatrix<T>) -> bool {
        kkt.n == 0 && kkt.nzval.is_empty()
    }
}

/// Rows of one operator relative entropy cone. The KKT holds them in the
/// cone's eigen row coordinates (`OpRelEntropyRows`): N⁻¹A with −D on the
/// diagonal; right-hand sides map by N⁻¹ and solutions back by N⁻ᵀ.
struct OreRows<T> {
    cone: usize,
    rows: std::ops::Range<usize>,
    /// A's entries on rows × cols by column (`ptr` delimits columns): their
    /// cone-local rows and values. A dense copy held 1 GB on Hubbard all3.
    ptr: Vec<usize>,
    nz: Vec<usize>,
    a: Vec<T>,
    /// The KKT positions of the dense rows × cols block
    pos: Vec<usize>,
    t: EigenRows<T>,
}

/// A with each operator relative entropy cone's rows dense over the columns
/// touching them, and the cones' rows.
#[allow(clippy::type_complexity)]
fn ore_pattern<T: FloatT>(
    A: &CscMatrix<T>,
    cones: &CompositeCone<T>,
) -> Option<(CscMatrix<T>, Vec<(usize, std::ops::Range<usize>)>)> {
    let blocks: Vec<_> = cones
        .iter()
        .enumerate()
        .filter(|(_, c)| c.is_ore())
        .map(|(i, _)| (i, cones.rng_cones[i].clone()))
        .collect();
    if blocks.is_empty() {
        return None;
    }
    let (mut colptr, mut rowval, mut nzval) = (vec![0], Vec::new(), Vec::new());
    for col in 0..A.n {
        let span = A.colptr[col]..A.colptr[col + 1];
        let have = &A.rowval[span.clone()];
        let mut entries: Vec<(usize, T)> = span.map(|p| (A.rowval[p], A.nzval[p])).collect();
        for (_, rows) in &blocks {
            if have.iter().any(|r| rows.contains(r)) {
                let missing = rows.clone().filter(|r| have.binary_search(r).is_err());
                entries.extend(missing.map(|r| (r, T::zero())));
            }
        }
        entries.sort_unstable_by_key(|e| e.0);
        for (r, v) in entries {
            rowval.push(r);
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    Some((CscMatrix::new(A.m, A.n, colptr, rowval, nzval), blocks))
}

#[cfg(test)]
use super::refinement::_get_refine_error;
use super::refinement::ExactRows;

pub struct DirectLDLKKTSolver<T> {
    // problem dimensions
    m: usize,
    n: usize,
    p: usize,

    // Left and right hand sides for solves
    pub(super) x: Vec<T>,
    pub(super) b: Vec<T>,
    batch_rhs: Vec<T>,
    batch_out: Vec<T>,

    // internal workspace for IR scheme
    // and static offsetting of KKT
    pub(super) work1: Vec<T>,
    pub(super) work2: Vec<T>,

    // KKT mapping from problem data to KKT
    map: LDLDataMap,

    // the expected signs of D in KKT = LDL^T
    dsigns: Vec<i8>,

    // a vector for storing the entries of Hs blocks
    // on the KKT matrix block diagonal
    Hsblocks: Vec<T>,

    // unpermuted upper-triangular KKT matrix
    pub(super) KKT: CscMatrix<T>,

    // the direct linear LDL solver
    pub(super) ldlsolver: BoxedDirectLDLSolver<T>,

    // the diagonal regularizer currently applied
    diagonal_regularizer: T,
    // static regularization escalation level, raised on refactor/solve
    // failure and retained for later factorizations
    reg_boost: usize,
    pub(super) counters: crate::solver::kkt::SolveCounters,
    pub(super) residual_plan: Option<SparseParallel>,
    /// Column runs of the serial binary64 residual product.
    pub(super) residual_runs: crate::algebra::SymvRuns,
    pub(super) residual_dense: Option<Matrix<T>>,
    packed_residual: bool,
    pub(super) packed_primal: usize,
    /// Incoming symmetric mirrors of the fixed KKT pattern (MPFR exact residuals).
    pub(super) exact_rows: Option<ExactRows>,
    pub(super) residual_pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    /// Ranks sharing the replicated system: exact residual rows are split
    /// between them and gathered (each row is rounded once, so the result
    /// does not depend on the split).
    pub(super) residual_world: Option<crate::mpi::World>,
    ore: Vec<OreRows<T>>,
    /// Certified mixed-precision `f64` block-Cholesky preconditioner for high-precision dense KKT.
    pub(super) mixed_precond: Option<super::mixed_precond::MixedF64Precond>,
    /// Adaptive intermediate `Bits128` dense block-Cholesky preconditioner for `>= 256`-bit KKT.
    pub(super) mixed_b128_precond: Option<Box<super::mixed_precond::MixedBits128Precond>>,
    /// Adaptive intermediate `Bits256` dense block-Cholesky preconditioner for `>= 512`-bit KKT.
    pub(super) mixed_b256_precond: Option<Box<super::mixed_precond::MixedBits256Precond>>,
    /// Adaptive intermediate `Bits512` dense block-Cholesky preconditioner for `>= 768`-bit KKT.
    pub(super) mixed_b512_precond: Option<Box<super::mixed_precond::MixedBits512Precond>>,
    /// Which preconditioner tier is currently active (`0 = none, 1 = f64, 2 = Bits128, 3 = Bits256, 4 = Bits512`).
    mixed_tier: u8,
    /// Observed-contraction backoff counters: after 2 consecutive matrices fail
    /// a tier's certification, skip that tier for several iterations so we do
    /// not waste time retrying an ill-conditioned width, while still rechecking
    /// immediately after a single isolated failure.
    mixed_f64_skip: u8,
    mixed_f64_streak: u8,
    mixed_b128_skip: u8,
    mixed_b128_streak: u8,
    mixed_b256_skip: u8,
    mixed_b256_streak: u8,
    mixed_b512_skip: u8,
    mixed_b512_streak: u8,
    /// True while a mixed-precision preconditioner holds the active factor and full-precision `ldlsolver.refactor` is deferred.
    pub(in crate::solver::kkt) mixed_active: bool,
    /// Static regularization shift to re-apply if `promote_to_full_precision` is triggered.
    deferred_shift: Option<T>,
}

impl<T> DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    pub fn new(
        P: &CscMatrix<T>,
        A: &CscMatrix<T>,
        cones: &CompositeCone<T>,
        m: usize,
        n: usize,
        settings: &CoreSettings<T>,
    ) -> Self {
        debug_assert_eq!(A.size(), (m, n));
        Self::new_with_primal(KktPrimal::Matrix(P), A, cones, settings, None)
    }

    pub(crate) fn new_with_primal(
        primal: KktPrimal<'_, T>,
        A: &CscMatrix<T>,
        cones: &CompositeCone<T>,
        settings: &CoreSettings<T>,
        pool: Option<&rayon::ThreadPool>,
    ) -> Self {
        let (m, n) = A.size();
        // get a constructor for the LDL solver we should use
        let ldl_ctor = T::get_ldlsolver_config(settings);

        //construct a KKT matrix of the right shape
        let ore = ore_pattern(A, cones);
        let (A0, A) = (A, ore.as_ref().map_or(A, |(a, _)| a));
        let packed_primal = if matches!(primal, KktPrimal::DenseSchur) {
            n
        } else {
            0
        };
        // For a packed primal with an equality-only border the dense
        // backend can own all H values. Keep a valid, diagonal-leading CSC
        // for the shift and border instead of n(n+1)/2 implied row indices.
        let packed_ctor = if packed_primal != 0
            && cones
                .iter()
                .all(|c| matches!(c, SupportedCone::ZeroCone(_)))
        {
            T::packed_schur_solver(n, m, A.nnz(), settings)
        } else {
            None
        };
        let primal = if packed_ctor.is_some() {
            KktPrimal::SparseSchur {
                colptr: (0..=n).collect(),
                rowval: (0..n).collect(),
            }
        } else {
            primal
        };
        let (KKT, map) = assemble_kkt_matrix(primal, A, cones, pool);
        crate::receipt::memory_mark("kkt assembled");
        let ore = match ore {
            None => Vec::new(),
            Some((ref ak, ref blocks)) => {
                let rows = blocks.iter().map(|(cone, rows)| {
                    let mut pos = Vec::new();
                    let (mut ptr, mut nz, mut a) = (vec![0], Vec::new(), Vec::new());
                    for col in 0..ak.n {
                        let span = ak.colptr[col]..ak.colptr[col + 1];
                        if let Some(p) = span.clone().find(|&p| rows.contains(&ak.rowval[p])) {
                            for q in A0.colptr[col]..A0.colptr[col + 1] {
                                if rows.contains(&A0.rowval[q]) {
                                    nz.push(A0.rowval[q] - rows.start);
                                    a.push(A0.nzval[q]);
                                }
                            }
                            ptr.push(nz.len());
                            pos.extend_from_slice(&map.A[p..p + rows.len()]);
                        }
                    }
                    OreRows {
                        cone: *cone,
                        rows: rows.clone(),
                        ptr,
                        nz,
                        a,
                        pos,
                        t: Default::default(),
                    }
                });
                rows.collect()
            }
        };
        //Need this many extra variables for sparse cones
        let p = 2 * map.sparse_maps.len();

        // LHS/RHS/work for iterative refinement
        let x = vec![T::zero(); n + m + p];
        let b = vec![T::zero(); n + m + p];
        let work1 = vec![T::zero(); n + m + p];
        let work2 = vec![T::zero(); n + m + p];

        // the expected signs of D in LDL
        let mut dsigns = vec![1_i8; n + m + p];
        _fill_signs(&mut dsigns, m, n);

        // updates to the diagonal of KKT will be
        // assigned here before updating matrix entries
        let Hsblocks = allocate_kkt_Hsblocks::<T, T>(cones);

        let diagonal_regularizer = T::zero();

        // now make the LDL linear solver engine
        // final argument is None, since it is only
        // used by the Auto solver type to pass on
        // AMD ordering vectors to its selected solver
        // If using a solver directly and no ordering is
        // provided, the solver finds one for itself
        // One AMD ordering of the KKT pattern serves both the bound
        // elimination's cost test and the sparse factor chosen after it.
        let mut amd = std::cell::OnceCell::new();
        if !ore.is_empty() {
            // Operator relative entropy rows: every cone row is eliminated
            // before x (AMD order kept within each group). With P = 0 and no
            // MPFR shift, an x pivot taken before all of its cone rows can be
            // tiny (one_matrix_L8 at 128 bits: x = 1e35 after one step);
            // z-first leaves −D per cone and then the SPD Schur AᵀHs⁻¹A.
            let (order, _, info) = crate::qdldl::get_amd_ordering(&KKT, 1.5);
            let perm: Vec<usize> = order
                .iter()
                .filter(|&&k| k >= n)
                .chain(order.iter().filter(|&&k| k < n))
                .copied()
                .collect();
            let mut iperm = vec![0; perm.len()];
            perm.iter().enumerate().for_each(|(i, &k)| iperm[k] = i);
            let _ = amd.set((perm, iperm, info));
        }
        let mut ldlsolver = if KKT.n == 0 {
            Box::new(EmptyDirectLDLSolver) as BoxedDirectLDLSolver<T>
        } else if let Some(ctor) = packed_ctor {
            ctor(&KKT, &dsigns, settings, None)
        } else if settings.direct_solve_method == "auto" {
            crate::solver::kkt::ldl::arrow::ArrowLDLSolver::try_local_cones(
                &KKT, &dsigns, A, cones, settings, &amd,
            )
            .map(|solver| Box::new(solver) as BoxedDirectLDLSolver<T>)
            .unwrap_or_else(|| ldl_ctor(&KKT, &dsigns, settings, amd.take()))
        } else {
            ldl_ctor(&KKT, &dsigns, settings, amd.take())
        };
        ldlsolver.set_pool(cones.thread_pool());

        let packed_residual = packed_ctor.is_some()
            || (ldlsolver.linear_solver_info().name == "dense_block"
                && KKT.colptr[n] == triangular_number(n));
        // DenseBlockSolver evaluates the packed residual itself. A generic
        // sparse run map would rescan and store part of the same triangle.
        let residual_runs = if !T::IS_MPFR && !packed_residual {
            crate::algebra::SymvRuns::new(&KKT)
        } else {
            Default::default()
        };

        Self {
            m,
            n,
            p,
            x,
            b,
            batch_rhs: Vec::new(),
            batch_out: Vec::new(),
            work1,
            work2,
            map,
            dsigns,
            Hsblocks,
            KKT,
            ldlsolver,
            diagonal_regularizer,
            reg_boost: 0,
            counters: Default::default(),
            residual_plan: None,
            residual_runs,
            residual_dense: None,
            packed_residual,
            packed_primal,
            exact_rows: None,
            residual_world: None,
            residual_pool: None,
            ore,
            mixed_precond: None,
            mixed_b128_precond: None,
            mixed_b256_precond: None,
            mixed_b512_precond: None,
            mixed_tier: 0,
            mixed_f64_skip: 0,
            mixed_f64_streak: 0,
            mixed_b128_skip: 0,
            mixed_b128_streak: 0,
            mixed_b256_skip: 0,
            mixed_b256_streak: 0,
            mixed_b512_skip: 0,
            mixed_b512_streak: 0,
            mixed_active: false,
            deferred_shift: None,
        }
    }
}

impl<T> HasLinearSolverInfo for DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    fn linear_solver_info(&self) -> LinearSolverInfo {
        self.ldlsolver.linear_solver_info()
    }
}

impl<T> KKTSolver<T> for DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    fn reset_solve(&mut self) {
        self.reg_boost = 0;
        self.mixed_f64_skip = 0;
        self.mixed_f64_streak = 0;
        self.mixed_b128_skip = 0;
        self.mixed_b128_streak = 0;
        self.mixed_b256_skip = 0;
        self.mixed_b256_streak = 0;
        self.mixed_b512_skip = 0;
        self.mixed_b512_streak = 0;
        self.counters = Default::default();
    }

    fn counters(&self) -> crate::solver::kkt::SolveCounters {
        self.counters
    }

    fn update(&mut self, cones: &CompositeCone<T>, settings: &CoreSettings<T>) -> bool {
        let pool = cones.thread_pool();
        // Wide types always refine through `ExactRows`, never `residual_plan`
        // (Hubbard all3 at 128 bits: 2.2 GB saved). Built here instead of on
        // the first refinement.
        if T::IS_MPFR && self.exact_rows.is_none() {
            self.exact_rows = Some(ExactRows::new(&self.KKT, self.packed_primal));
        }
        self.set_residual_pool(pool.clone());
        self.set_factor_pool(pool);
        self.update_from_cones(cones.iter(), settings)
    }

    fn setrhs(&mut self, rhsx: &[T], rhsz: &[T]) {
        let (m, n, p) = (self.m, self.n, self.p);

        self.b[0..n].copy_from(rhsx);
        self.b[n..(n + m)].copy_from(rhsz);
        self.b[n + m..(n + m + p)].fill(T::zero());
        transform_ore_dual(
            &self.ore,
            self.residual_pool.as_deref(),
            &mut self.b[n..n + m],
            true,
        );
    }

    fn solve(
        &mut self,
        lhsx: Option<&mut [T]>,
        lhsz: Option<&mut [T]>,
        settings: &CoreSettings<T>,
    ) -> bool {
        self.counters.rhs_applied += 1;
        let (mut x, mut b) = (std::mem::take(&mut self.x), std::mem::take(&mut self.b));
        let is_success = self.solve_columns(&mut x, &mut b, 1, settings)[0];
        (self.x, self.b) = (x, b);

        if is_success {
            self.getlhs(lhsx, lhsz);
        }

        is_success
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
        let width = self.n + self.m;
        assert_eq!(rhs.len(), cols * width);
        assert_eq!(out.len(), rhs.len());
        if cols == 0 {
            return Vec::new();
        }
        self.counters.batches += 1;
        let full = width + self.p;
        let mut b = std::mem::take(&mut self.batch_rhs);
        let mut x = std::mem::take(&mut self.batch_out);
        b.resize(cols * full, T::zero());
        x.resize(cols * full, T::zero());
        {
            use rayon::prelude::*;
            let ore = &self.ore;
            let fill_col = |(c, col): (usize, &mut [T])| {
                col[..width].copy_from_slice(&rhs[c * width..(c + 1) * width]);
                col[width..].fill(T::zero());
                for o in ore {
                    o.t.to_eigen(&mut col[n + o.rows.start..n + o.rows.end]);
                }
            };
            if cols == 1 {
                b[..width].copy_from_slice(&rhs[..width]);
                b[width..].fill(T::zero());
                transform_ore_dual(ore, self.residual_pool.as_deref(), &mut b[n..width], true);
            } else if let Some(pool) = self.residual_pool.as_deref().filter(|_| !ore.is_empty()) {
                pool.install(|| {
                    b.par_chunks_exact_mut(full).enumerate().for_each(fill_col);
                });
            } else {
                b.chunks_exact_mut(full).enumerate().for_each(fill_col);
            }
        }
        self.counters.rhs_applied += cols as u64;
        let flags = self.solve_columns(&mut x, &mut b, cols, settings);
        {
            use rayon::prelude::*;
            let ore = &self.ore;
            if cols == 1 {
                if flags[0] {
                    out[..width].copy_from_slice(&x[..width]);
                    self.from_eigen_dual(&mut out[n..width]);
                }
            } else if let Some(pool) = self.residual_pool.as_deref().filter(|_| !ore.is_empty()) {
                pool.install(|| {
                    out.par_chunks_exact_mut(width)
                        .enumerate()
                        .for_each(|(c, col)| {
                            if flags[c] {
                                col.copy_from_slice(&x[c * full..c * full + width]);
                                for o in ore {
                                    o.t.from_eigen(&mut col[n + o.rows.start..n + o.rows.end]);
                                }
                            }
                        });
                });
            } else {
                for (c, &ok) in flags.iter().enumerate() {
                    if ok {
                        let col = &mut out[c * width..(c + 1) * width];
                        col.copy_from_slice(&x[c * full..c * full + width]);
                        for o in ore {
                            o.t.from_eigen(&mut col[n + o.rows.start..n + o.rows.end]);
                        }
                    }
                }
            }
        }
        self.batch_rhs = b;
        self.batch_out = x;
        flags
    }

    fn escalate_regularization(&mut self) -> bool {
        // Each level multiplies the static shift by 100, so the budget of
        // three reaches ~1e-2·max(1,‖diag‖) for binary64 — beyond that the
        // factorized system is too perturbed to rescue the iteration.
        if self.reg_boost >= 3 {
            return false;
        }
        self.reg_boost += 1;
        true
    }
}

impl<T: FloatT> DirectLDLKKTSolver<T> {
    /// Apply the factor of the current Newton matrix. The double precision
    /// factor is only a right preconditioner. All iterates and RHS stay in T.
    pub(super) fn apply_factor(&mut self, x: &mut [T], b: &mut [T], cols: usize) -> bool {
        if self.mixed_active {
            // Under MPI, rank 0 applies the mixed-precision preconditioner and
            // broadcasts both the status flag and the resulting correction `x`.
            // This guarantees identical control flow across every stationary/
            // GMRES refinement step and bitwise-identical candidates for
            // sharded residual gathers even if local BLAS rounding differs.
            let ok = if self.residual_world.is_some_and(|w| w.rank() != 0) {
                true
            } else if self.mixed_tier == 4 {
                self.mixed_b512_precond
                    .as_mut()
                    .unwrap()
                    .solve_many(x, b, cols)
            } else if self.mixed_tier == 3 {
                self.mixed_b256_precond
                    .as_mut()
                    .unwrap()
                    .solve_many(x, b, cols)
            } else if self.mixed_tier == 2 {
                self.mixed_b128_precond
                    .as_mut()
                    .unwrap()
                    .solve_many(x, b, cols)
            } else {
                self.mixed_precond.as_mut().unwrap().solve_many(x, b, cols)
            };
            if let Some(world) = self.residual_world {
                let ok = world.bcast_bool(0, ok);
                if ok {
                    let len = self.KKT.n * cols;
                    world.broadcast(0, &mut x[..len]);
                }
                return ok;
            }
            return ok;
        }
        if cols == 1 {
            self.ldlsolver.solve(&self.KKT, x, b);
        } else {
            self.ldlsolver.solve_many(&self.KKT, x, b, cols);
        }
        true
    }

    /// Use one factor for every RHS. On failure, redo the entire batch from
    /// its original RHS with the target-precision factor, once for this K.
    fn solve_columns(
        &mut self,
        x: &mut [T],
        b: &mut [T],
        cols: usize,
        settings: &CoreSettings<T>,
    ) -> Vec<bool> {
        loop {
            self.counters.linear_solves += cols as u64;
            let timer = crate::receipt::start();
            let applied = (!self.mixed_active || settings.iterative_refinement_enable)
                && self.apply_factor(x, b, cols);
            let applied = self.residual_world.map_or(applied, |w| w.all_true(applied));
            crate::receipt::finish("trsv", timer);
            let flags = if !applied {
                vec![false; cols]
            } else if T::IS_MPFR
                || settings.iterative_refinement_enable
                || self.ldlsolver.requires_residual_check()
            {
                let timer = crate::receipt::start();
                let flags = self.refine(x, b, cols, settings);
                crate::receipt::finish("ir", timer);
                flags
            } else {
                (0..cols)
                    .map(|c| x[c * self.KKT.n..(c + 1) * self.KKT.n].is_finite())
                    .collect()
            };
            let all_ok = flags.iter().all(|ok| *ok);
            let all_ok = self.residual_world.map_or(all_ok, |w| w.all_true(all_ok));
            if !self.mixed_active || all_ok {
                if self.mixed_active && all_ok {
                    match self.mixed_tier {
                        1 => self.mixed_f64_streak = 0,
                        2 => self.mixed_b128_streak = 0,
                        3 => self.mixed_b256_streak = 0,
                        4 => self.mixed_b512_streak = 0,
                        _ => {}
                    }
                }
                return flags;
            }
            if !self.promote_if_mixed() {
                return vec![false; cols];
            }
        }
    }

    /// The condensed Schur lives either in the leading CSC prefix or in
    /// the dense provider. A packed column j has implicit rows 0..=j.
    pub(crate) fn schur_mut(&mut self) -> (&[usize], &[usize], &mut [T]) {
        if let Some((ptr, values)) = self.ldlsolver.packed_schur_mut() {
            return (ptr, &[], values);
        }
        let k = &mut self.KKT;
        let len = k.colptr[self.n];
        (&k.colptr[..=self.n], &k.rowval[..len], &mut k.nzval[..len])
    }

    #[cfg(feature = "serde")]
    pub(crate) fn replace_border(&mut self, values: &[T]) -> bool {
        if self.map.A.len() != values.len() {
            return false;
        }
        _update_values(&mut self.ldlsolver, &mut self.KKT, &self.map.A, values);
        true
    }

    #[cfg(test)]
    pub(crate) fn kkt_matrix(&self) -> &CscMatrix<T> {
        &self.KKT
    }

    pub(crate) fn publish_P(&mut self) {
        let PrimalMap::Prefix(len) = self.map.P else {
            unreachable!("condensed primal prefix")
        };
        if let Some((ptr, values)) = self.ldlsolver.packed_schur_mut() {
            debug_assert_eq!(len, self.n);
            for (diag, &end) in zip(&mut self.KKT.nzval[..len], &ptr[1..]) {
                *diag = values[end - 1];
            }
        } else {
            self.ldlsolver.update_prefix(&self.KKT.nzval[..len]);
        }
    }

    // A condensed system retains some original cones. Read their current
    // scaling directly; a second set of cone states would become stale.
    pub(crate) fn update_from_cones<'a, I>(&mut self, cones: I, settings: &CoreSettings<T>) -> bool
    where
        I: Iterator<Item = &'a SupportedCone<T>> + Clone,
    {
        self.assemble_from_cones(cones);
        self.regularize_and_refactor(settings)
    }

    /// Update the cone-dependent entries of the unshifted KKT matrix.
    ///
    /// This phase deliberately does not factor or apply static
    /// regularization.  Condensed owner-local callers can therefore assemble
    /// every local matrix first, agree on one shift, and factor afterwards.
    pub(crate) fn assemble_from_cones<'a, I>(&mut self, cones: I)
    where
        I: Iterator<Item = &'a SupportedCone<T>> + Clone,
    {
        use rayon::prelude::*;
        let map = &self.map;
        let cones: Vec<&SupportedCone<T>> = cones.collect();

        // Set the elements the W^tW blocks in the KKT matrix, negated to
        // −WᵀW: each cone fills its own block, in parallel when pooled.
        // Tasks pay from a grain of work each (binary64 nb, 793 SOC blocks:
        // serial).
        let parallel = {
            use sdpx_arithmetic::inner_parallel as ip;
            let work = ip::weight(T::precision_bits() as usize) * self.Hsblocks.len() as u128;
            ip::tasks_if(true, work, cones.len()) > 1
        };
        let mut blocks: Vec<&mut [T]> = Vec::with_capacity(cones.len());
        let mut rest = &mut self.Hsblocks[..];
        for cone in &cones {
            let len = if cone.Hs_is_diagonal() {
                cone.numel()
            } else if let Some([b0, b1]) = cone.hs_subblocks() {
                triangular_number(b0) + triangular_number(b1)
            } else {
                triangular_number(cone.numel())
            };
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
            blocks.push(head);
            rest = tail;
        }
        assert!(rest.is_empty());
        let ore_count = self.ore.len();
        let has_ore = ore_count > 0;
        let timer = crate::receipt::start();
        let ore_ways = self
            .residual_pool
            .as_deref()
            .filter(|_| has_ore)
            .map_or(1, |p| p.current_num_threads().div_ceil(ore_count).max(1));
        let fill = |(cone, block): (&&SupportedCone<T>, &mut &mut [T])| {
            let mut run = || {
                cone.get_Hs(block);
                block.negate();
            };
            if ore_ways > 1
                && matches!(
                    cone,
                    SupportedCone::OpRelEntropyCone(_) | SupportedCone::OpRelEntropyLimitCone(_)
                )
            {
                // Lazy `spd_inverse(2m)` inside `get_Hs` needs inner_parallel + split_hint
                // so RNS-BLAS and recursive `lower_inverse` use the solver pool.
                let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                crate::algebra::with_split_hint(ore_ways, run);
            } else {
                run();
            }
        };
        match self.residual_pool.as_deref() {
            Some(pool) if parallel => pool.install(|| {
                cones
                    .par_iter()
                    .zip(blocks.par_iter_mut())
                    .with_max_len(1)
                    .for_each(fill)
            }),
            Some(pool) if has_ore => {
                pool.install(|| cones.iter().zip(blocks.iter_mut()).for_each(fill))
            }
            _ => cones.iter().zip(blocks.iter_mut()).for_each(fill),
        }
        drop(blocks);
        crate::receipt::finish("kkt.hs", timer);

        let timer = crate::receipt::start();
        let (values, index) = (&self.Hsblocks, &map.Hsblocks);
        // The blocks' positions are distinct KKT entries.
        match self.residual_pool.as_deref() {
            Some(pool) if parallel => scatter_distinct(&mut self.KKT.nzval, index, values, pool),
            _ => _update_values_KKT(&mut self.KKT, index, values),
        }
        self.ldlsolver.update_values(index, values);
        crate::receipt::finish("kkt.hs_values", timer);

        // Each operator relative entropy cone's rows N⁻¹A. Transform each
        // column in small thread-local scratch and scatter directly into
        // `self.KKT.nzval` (eliminates multi-100 MiB transient staging buffers).
        if !self.ore.is_empty() {
            for o in &mut self.ore {
                if let Some(c) = cones.get(o.cone) {
                    o.t.update(c);
                }
            }
            let timer = crate::receipt::start();
            // SAFETY: every (cone, column, row) position in `o.pos` is a
            // distinct in-bounds entry of `self.KKT.nzval`.
            use crate::algebra::Base;
            let nz_len = self.KKT.nzval.len();
            let base = Base(self.KKT.nzval.as_mut_ptr());
            let scatter_col = |o: &OreRows<T>, c: usize| {
                let rows = o.rows.len();
                let span = o.ptr[c]..o.ptr[c + 1];
                let pos = &o.pos[c * rows..(c + 1) * rows];
                debug_assert!(pos.iter().all(|&p| p < nz_len));
                crate::algebra::scratch::with_scratch(|v: &mut Vec<T>| {
                    v.clear();
                    v.resize(rows, T::zero());
                    for (&k, &a) in zip(&o.nz[span.clone()], &o.a[span.clone()]) {
                        v[k] = a;
                    }
                    o.t.to_eigen_sparse(v, &o.nz[span]);
                    let base = &base;
                    for (&p, &val) in zip(pos, v.iter()) {
                        // SAFETY: distinct in-bounds KKT entry.
                        unsafe { *base.0.add(p) = val };
                    }
                });
            };
            match self.residual_pool.as_deref() {
                Some(pool) => {
                    let ore = &self.ore;
                    pool.install(|| {
                        ore.par_iter().for_each(|o| {
                            let ncols = o.ptr.len().saturating_sub(1);
                            (0..ncols).into_par_iter().for_each(|c| scatter_col(o, c));
                        });
                    });
                }
                None => {
                    for o in &self.ore {
                        let ncols = o.ptr.len().saturating_sub(1);
                        for c in 0..ncols {
                            scatter_col(o, c);
                        }
                    }
                }
            }
            crate::receipt::finish("kkt.ore_rows", timer);
            let timer = crate::receipt::start();
            for o in &self.ore {
                self.ldlsolver.update_from_kkt(&self.KKT, &o.pos);
            }
            crate::receipt::finish("kkt.ore_values", timer);
        }

        let mut sparse_map_iter = map.sparse_maps.iter();
        let ldl = &mut self.ldlsolver;
        let KKT = &mut self.KKT;

        for cone in cones {
            if let Some(sc) = cone.sparse_soc() {
                let thismap = sparse_map_iter.next().unwrap();
                sc.csc_update_sparsecone(thismap, ldl, KKT, _update_values, _scale_values);
            }
        }
    }
}

impl<T> DirectLDLKKTSolver<T>
where
    T: FloatT,
{
    /// Factor the current KKT, optionally using a caller-agreed static shift.
    ///
    /// `Some(eps)` replaces the internally computed regularizer and its
    /// escalation boost.  A shift is ignored when static regularization is
    /// disabled.  As in the ordinary update path, the public KKT is restored
    /// to its unshifted values before this returns so residuals always use the
    /// original operator.
    pub(crate) fn factor_with_shift(
        &mut self,
        settings: &CoreSettings<T>,
        shift: Option<T>,
    ) -> bool {
        let map = &self.map;
        let KKT = &mut self.KKT;
        let dsigns = &self.dsigns;
        // Refinement leaves the work buffers at cols·n; only the leading n
        // entries hold this diagonal.
        let diag_kkt = &mut self.work1[..map.diag_full.len()];
        let diag_shifted = &mut self.work2[..map.diag_full.len()];

        let applied_shift = if settings.static_regularization_enable {
            let eps = match shift {
                Some(eps) => eps,
                None => {
                    for (d, idx) in zip(&mut *diag_kkt, &map.diag_full) {
                        *d = KKT.nzval[*idx];
                    }

                    let diagonal = diag_kkt.norm_inf();
                    let base = settings.static_regularization_constant
                        + settings.static_regularization_proportional * diagonal;
                    _escalated(base, self.reg_boost, diagonal)
                }
            };

            // Keep the true diagonal available both for residuals and for
            // restoring KKT after the factorization attempt.  For an
            // explicitly supplied shift the same copy is still required;
            // `diag_kkt` may contain data from an earlier phase.
            if shift.is_some() {
                for (d, idx) in zip(&mut *diag_kkt, &map.diag_full) {
                    *d = KKT.nzval[*idx];
                }
            }
            diag_shifted.copy_from(diag_kkt);

            zip(&mut *diag_shifted, dsigns).for_each(|(value, &sign)| {
                if sign == 1 {
                    *value += eps;
                } else {
                    *value -= eps;
                }
            });

            _update_values(&mut self.ldlsolver, KKT, &map.diag_full, diag_shifted);
            self.diagonal_regularizer = eps;
            true
        } else {
            false
        };

        // For high-precision dense KKT systems with IR enabled, attempt the
        // adaptive mixed-precision hierarchy (`f64` -> `Bits256` for >=512-bit -> full)
        // and defer the expensive O(n³) full-precision refactor until/unless
        // certification fails. Observed-contraction backoff skips tiers that
        // recently failed certification.
        self.mixed_active = false;
        self.mixed_tier = 0;
        self.deferred_shift = None;
        let try_mixed = T::precision_bits() >= 128
            && !self.ldlsolver.prefer_direct_factor()
            && settings.iterative_refinement_enable
            && settings.direct_solve_method == "auto";
        let try_mixed = self
            .residual_world
            .map_or(try_mixed, |w| w.all_true(try_mixed));
        let timer = crate::receipt::start();
        let mut use_mixed = false;
        if try_mixed {
            let allow_f64 = if self.mixed_f64_skip > 0 {
                self.mixed_f64_skip -= 1;
                false
            } else {
                true
            };
            let allow_f64 = self
                .residual_world
                .map_or(allow_f64, |w| w.all_true(allow_f64));
            if allow_f64
                && self
                    .mixed_precond
                    .get_or_insert_with(super::mixed_precond::MixedF64Precond::new)
                    .try_factor(KKT, dsigns, self.residual_pool.as_ref(), self.residual_world)
            {
                use_mixed = true;
                self.mixed_tier = 1;
            }
            if !use_mixed && T::precision_bits() >= 256 {
                let allow_b128 = if self.mixed_b128_skip > 0 {
                    self.mixed_b128_skip -= 1;
                    false
                } else {
                    true
                };
                let allow_b128 = self
                    .residual_world
                    .map_or(allow_b128, |w| w.all_true(allow_b128));
                if allow_b128
                    && self
                        .mixed_b128_precond
                        .get_or_insert_with(|| {
                            Box::new(super::mixed_precond::MixedBits128Precond::new())
                        })
                        .try_factor(KKT, dsigns, self.residual_pool.as_ref(), self.residual_world)
                {
                    use_mixed = true;
                    self.mixed_tier = 2;
                } else {
                    // Release unused lower-tier factor buffers to keep aggregate memory bounded.
                    self.mixed_b128_precond = None;
                }
            }
            if !use_mixed && T::precision_bits() >= 512 {
                let allow_b256 = if self.mixed_b256_skip > 0 {
                    self.mixed_b256_skip -= 1;
                    false
                } else {
                    true
                };
                let allow_b256 = self
                    .residual_world
                    .map_or(allow_b256, |w| w.all_true(allow_b256));
                if allow_b256
                    && self
                        .mixed_b256_precond
                        .get_or_insert_with(|| {
                            Box::new(super::mixed_precond::MixedBits256Precond::new())
                        })
                        .try_factor(KKT, dsigns, self.residual_pool.as_ref(), self.residual_world)
                {
                    use_mixed = true;
                    self.mixed_tier = 3;
                } else {
                    self.mixed_b256_precond = None;
                }
            }
            if !use_mixed && T::precision_bits() >= 768 {
                let allow_b512 = if self.mixed_b512_skip > 0 {
                    self.mixed_b512_skip -= 1;
                    false
                } else {
                    true
                };
                let allow_b512 = self
                    .residual_world
                    .map_or(allow_b512, |w| w.all_true(allow_b512));
                if allow_b512
                    && self
                        .mixed_b512_precond
                        .get_or_insert_with(|| {
                            Box::new(super::mixed_precond::MixedBits512Precond::new())
                        })
                        .try_factor(KKT, dsigns, self.residual_pool.as_ref(), self.residual_world)
                {
                    use_mixed = true;
                    self.mixed_tier = 4;
                } else {
                    self.mixed_b512_precond = None;
                }
            }
        }
        if try_mixed {
            crate::receipt::finish(
                if use_mixed {
                    "ir.precondition"
                } else {
                    "ir.declined"
                },
                timer,
            );
        }
        let is_success = if use_mixed {
            self.mixed_active = true;
            self.deferred_shift = applied_shift.then_some(self.diagonal_regularizer);
            if applied_shift {
                _update_values_KKT(KKT, &map.diag_full, diag_kkt);
            }
            true
        } else {
            let timer = crate::receipt::start();
            self.counters.factor_attempts += 1;
            let ok = self.ldlsolver.refactor(KKT);
            self.counters.factorizations += u64::from(ok);
            crate::receipt::finish("refactor", timer);
            if applied_shift {
                // The factor backend intentionally retains the shifted values,
                // while the authoritative sparse operator must remain unshifted.
                _update_values_KKT(KKT, &map.diag_full, diag_kkt);
            }
            ok
        };

        // Dense binary64 systems spend more time traversing CSC during IR
        // than multiplying. Cache the authoritative, unshifted triangle once
        // per factor update; never use the regularized factor as an operator.
        {
            let dim = KKT.n;
            let dense_entries = (dim as u128) * (dim as u128);
            if !self.packed_residual
                && !T::IS_MPFR
                && dim >= 512
                && dense_entries * std::mem::size_of::<T>() as u128 <= (512u128 << 20)
                && (KKT.nzval.len() as u128) * 5 >= dense_entries
            {
                let dense = self
                    .residual_dense
                    .get_or_insert_with(|| Matrix::zeros((dim, dim)));
                for col in 0..dim {
                    for pos in KKT.colptr[col]..KKT.colptr[col + 1] {
                        dense[(KKT.rowval[pos], col)] = KKT.nzval[pos];
                    }
                }
            }
        }

        is_success
    }

    /// An eliminated system can pass the reduced check yet fail after
    /// recovery. Escalate one step up the adaptive precision ladder
    /// (`f64 -> Bits256 -> full precision`) and record backoff for the failed tier.
    pub(crate) fn promote_if_mixed(&mut self) -> bool {
        if !self.mixed_active {
            return false;
        }
        let timer = crate::receipt::start();
        let failed_tier = self.mixed_tier;
        match failed_tier {
            1 => {
                self.mixed_f64_streak = self.mixed_f64_streak.saturating_add(1);
                if self.mixed_f64_streak >= 2 {
                    self.mixed_f64_skip = 3;
                }
            }
            2 => {
                self.mixed_b128_streak = self.mixed_b128_streak.saturating_add(1);
                if self.mixed_b128_streak >= 2 {
                    self.mixed_b128_skip = 3;
                }
            }
            3 => {
                self.mixed_b256_streak = self.mixed_b256_streak.saturating_add(1);
                if self.mixed_b256_streak >= 2 {
                    self.mixed_b256_skip = 3;
                }
            }
            4 => {
                self.mixed_b512_streak = self.mixed_b512_streak.saturating_add(1);
                if self.mixed_b512_streak >= 2 {
                    self.mixed_b512_skip = 3;
                }
            }
            _ => {}
        }
        // Release the failed intermediate tier's buffers before escalating so aggregate memory stays bounded.
        match failed_tier {
            2 => self.mixed_b128_precond = None,
            3 => self.mixed_b256_precond = None,
            4 => self.mixed_b512_precond = None,
            _ => {}
        }
        let kkt = &self.KKT;
        let dsigns = &self.dsigns;
        let pool = self.residual_pool.as_ref();
        let world = self.residual_world;
        if failed_tier < 2 && T::precision_bits() >= 256 && self.mixed_b128_skip == 0 {
            let b128_ok = self
                .mixed_b128_precond
                .get_or_insert_with(|| Box::new(super::mixed_precond::MixedBits128Precond::new()))
                .try_factor(kkt, dsigns, pool, world);
            if b128_ok {
                self.mixed_tier = 2;
                crate::receipt::finish("ir.promote_b128", timer);
                return true;
            }
            self.mixed_b128_precond = None;
            self.mixed_b128_streak = self.mixed_b128_streak.saturating_add(1);
            if self.mixed_b128_streak >= 2 {
                self.mixed_b128_skip = 3;
            }
        }
        if failed_tier < 3 && T::precision_bits() >= 512 && self.mixed_b256_skip == 0 {
            let b256_ok = self
                .mixed_b256_precond
                .get_or_insert_with(|| Box::new(super::mixed_precond::MixedBits256Precond::new()))
                .try_factor(kkt, dsigns, pool, world);
            if b256_ok {
                self.mixed_tier = 3;
                crate::receipt::finish("ir.promote_b256", timer);
                return true;
            }
            self.mixed_b256_precond = None;
            self.mixed_b256_streak = self.mixed_b256_streak.saturating_add(1);
            if self.mixed_b256_streak >= 2 {
                self.mixed_b256_skip = 3;
            }
        }
        if failed_tier < 4 && T::precision_bits() >= 768 && self.mixed_b512_skip == 0 {
            let b512_ok = self
                .mixed_b512_precond
                .get_or_insert_with(|| Box::new(super::mixed_precond::MixedBits512Precond::new()))
                .try_factor(kkt, dsigns, pool, world);
            if b512_ok {
                self.mixed_tier = 4;
                crate::receipt::finish("ir.promote_b512", timer);
                return true;
            }
            self.mixed_b512_precond = None;
            self.mixed_b512_streak = self.mixed_b512_streak.saturating_add(1);
            if self.mixed_b512_streak >= 2 {
                self.mixed_b512_skip = 3;
            }
        }
        let ok = self.promote_to_full_precision();
        crate::receipt::finish("ir.promote", timer);
        ok
    }

    /// Materialize the deferred full-precision factorization when mixed-precision
    /// certification does not converge to working precision.
    fn promote_to_full_precision(&mut self) -> bool {
        self.mixed_active = false;
        self.mixed_tier = 0;
        let eps_opt = self.deferred_shift.take();
        let diag_len = self.map.diag_full.len();
        let mut diag_saved = Vec::new();
        if let Some(eps) = eps_opt {
            diag_saved.reserve(diag_len);
            for (&idx, &sign) in zip(&self.map.diag_full, &self.dsigns) {
                let orig = self.KKT.nzval[idx];
                diag_saved.push(orig);
                self.KKT.nzval[idx] = if sign == 1 { orig + eps } else { orig - eps };
            }
        }
        let timer = crate::receipt::start();
        self.counters.factor_attempts += 1;
        let ok = self.ldlsolver.refactor(&self.KKT);
        self.counters.factorizations += u64::from(ok);
        crate::receipt::finish("refactor", timer);
        if eps_opt.is_some() {
            _update_values_KKT(&mut self.KKT, &self.map.diag_full, &diag_saved);
        }
        ok
    }

    /// Recover original dual coordinates from the retained factor coordinates.
    pub(crate) fn from_eigen_dual(&self, z: &mut [T]) {
        transform_ore_dual(&self.ore, self.residual_pool.as_deref(), z, false);
    }

    // extra helper functions, not required for KKTSolver trait
    fn getlhs(&self, lhsx: Option<&mut [T]>, lhsz: Option<&mut [T]>) {
        let x = &self.x;
        let (m, n) = (self.m, self.n);

        if let Some(v) = lhsx {
            v.copy_from(&x[0..n]);
        }
        if let Some(v) = lhsz {
            v.copy_from(&x[n..(n + m)]);
            self.from_eigen_dual(v);
        }
    }

    fn regularize_and_refactor(&mut self, settings: &CoreSettings<T>) -> bool {
        self.factor_with_shift(settings, None)
    }

    /// Forward the solver thread pool to the LDL factorisation kernels that
    /// can use it (currently the elimination-tree parallel QDLDL path).
    pub(crate) fn set_factor_pool(&mut self, pool: Option<std::sync::Arc<rayon::ThreadPool>>) {
        self.ldlsolver.set_pool(pool);
    }

    pub(crate) fn set_world(&mut self, world: Option<crate::mpi::World>) {
        self.residual_world = world.filter(|w| w.size() > 1);
        self.ldlsolver
            .set_world(crate::MpiContext::from_world(world));
    }

    pub(crate) fn set_residual_pool(&mut self, pool: Option<std::sync::Arc<rayon::ThreadPool>>) {
        let words = T::precision_bits().div_ceil(64) as u128;
        let work = self.KKT.nzval.len() as u128 * words * words;
        let has_ore = !self.ore.is_empty();
        let pool = pool.filter(|p| {
            p.current_num_threads() > 1
                && (has_ore || work >= 4096 * p.current_num_threads() as u128)
        });
        self.residual_pool = pool.clone();
        // Wide (MPFR) types always refine via `ExactRows` and never consult
        // `residual_plan`; skip eager construction so condensed MPFR KKT
        // solvers do not allocate an unused `SparseParallel` plan.
        // For f64, keep the row plan ready when a pool is attached; row
        // addition order is unchanged, so bits are identical.
        if !T::IS_MPFR
            && self.residual_plan.is_none()
            && !self.packed_residual
            && self.residual_dense.is_none()
            && self.exact_rows.is_none()
            && pool.is_some()
        {
            self.residual_plan = Some(SparseParallel::new_symmetric(&self.KKT, self.packed_primal));
        }
        if let Some(plan) = &mut self.residual_plan {
            plan.configure(&self.KKT, pool);
        }
    }
}

fn transform_ore_dual<T: FloatT>(
    ore: &[OreRows<T>],
    pool: Option<&rayon::ThreadPool>,
    z: &mut [T],
    to_eigen: bool,
) {
    if ore.is_empty() {
        return;
    }
    if let Some(pool) = pool.filter(|_| ore.len() > 1) {
        use rayon::prelude::*;
        let mut slices = Vec::with_capacity(ore.len());
        let (mut rest, mut offset) = (z, 0usize);
        for o in ore {
            let (_, tail) = rest.split_at_mut(o.rows.start - offset);
            let (seg, after) = tail.split_at_mut(o.rows.len());
            slices.push((o, seg));
            rest = after;
            offset = o.rows.end;
        }
        pool.install(|| {
            slices.into_par_iter().for_each(|(o, seg)| {
                if to_eigen {
                    o.t.to_eigen(seg);
                } else {
                    o.t.from_eigen(seg);
                }
            });
        });
    } else {
        for o in ore {
            if to_eigen {
                o.t.to_eigen(&mut z[o.rows.clone()]);
            } else {
                o.t.from_eigen(&mut z[o.rows.clone()]);
            }
        }
    }
}

/// Static shift at escalation level `boost`: ×100 per level. A zero base
/// shift (the MPFR default) has no shift until a factorization fails; the
/// first escalation is at least one rounding unit of the KKT diagonal.
pub(crate) fn _escalated<T: FloatT>(base: T, boost: usize, diagonal: T) -> T {
    if boost == 0 {
        return base;
    }
    if base.is_zero() {
        let floor = T::max(
            crate::solver::default::regularization_default::<T>(0.0),
            T::epsilon() * diagonal,
        );
        return floor * 100f64.powi(boost as i32 - 1).as_T();
    }
    base * 100f64.powi(boost as i32).as_T()
}

// update entries of the KKT matrix using the given index into its CSC representation.
// applied to both the unpermuted matrix of the kktsolver and also to the ldlsolver
fn _update_values<T: FloatT>(
    ldlsolver: &mut BoxedDirectLDLSolver<T>,
    KKT: &mut CscMatrix<T>,
    index: &[usize],
    values: &[T],
) {
    //Update values in the KKT matrix K
    _update_values_KKT(KKT, index, values);

    // give the LDL subsolver an opportunity to update the same
    // values if needed.   This latter is useful for QDLDL since
    // it stores its own permuted copy internally
    ldlsolver.update_values(index, values);
}

fn _update_values_KKT<T: FloatT>(KKT: &mut CscMatrix<T>, index: &[usize], values: &[T]) {
    for (idx, v) in zip(index, values) {
        KKT.nzval[*idx] = *v;
    }
}

/// `nzval[index[k]] = values[k]` over `pool` for distinct in-bounds
/// positions (Hs blocks; one ORE cone's rows: distinct A entries).
fn scatter_distinct<T: FloatT>(
    nzval: &mut [T],
    index: &[usize],
    values: &[T],
    pool: &rayon::ThreadPool,
) {
    use rayon::prelude::*;
    // SAFETY: the positions are distinct, so chunks write disjoint entries.
    use crate::algebra::Base;
    debug_assert!(index.iter().all(|&p| p < nzval.len()));
    let base = Base(nzval.as_mut_ptr());
    pool.install(|| {
        index
            .par_chunks(1 << 14)
            .zip(values.par_chunks(1 << 14))
            .for_each(|(index, values)| {
                let base = &base;
                for (&p, &v) in zip(index, values) {
                    // SAFETY: p is in bounds and written by this chunk alone.
                    unsafe { *base.0.add(p) = v };
                }
            })
    });
}

fn _scale_values<T: FloatT>(
    ldlsolver: &mut BoxedDirectLDLSolver<T>,
    KKT: &mut CscMatrix<T>,
    index: &[usize],
    scale: T,
) {
    //Update values in the KKT matrix K
    _scale_values_KKT(KKT, index, scale);

    // ...and in the LDL subsolver if needed
    ldlsolver.scale_values(index, scale);
}

//scales KKT matrix values
fn _scale_values_KKT<T: FloatT>(KKT: &mut CscMatrix<T>, index: &[usize], scale: T) {
    for idx in index.iter() {
        KKT.nzval[*idx] *= scale;
    }
}

fn _fill_signs(signs: &mut [i8], m: usize, n: usize) {
    signs[..n].fill(1);
    signs[n..n + m].fill(-1);
    // Each sparse SOC contributes two auxiliary diagonals (-η², η²).
    for pair in signs[n + m..].chunks_exact_mut(2) {
        pair.copy_from_slice(&[-1, 1]);
    }
}
