#![allow(non_snake_case)]

use super::*;
use crate::algebra::sparse_parallel::SparseParallel;
use crate::solver::kkt::{HasLinearSolverInfo, KKTSolver, LinearSolverInfo};
use crate::solver::{cones::*, core::CoreSettings};
use std::iter::zip;

// -------------------------------------
// KKTSolver using direct LDL factorisation
// -------------------------------------

// We require Send/Sync here to allow pyo3 builds to share
// solver objects between threads.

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
            direct: true,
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
/// touching them, each A entry's position in it, and the cones' rows.
#[allow(clippy::type_complexity)]
fn ore_pattern<T: FloatT>(
    A: &CscMatrix<T>,
    cones: &CompositeCone<T>,
) -> Option<(
    CscMatrix<T>,
    Vec<usize>,
    Vec<(usize, std::ops::Range<usize>)>,
)> {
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
    let mut index = vec![0; A.nnz()];
    for col in 0..A.n {
        let span = A.colptr[col]..A.colptr[col + 1];
        let have = &A.rowval[span.clone()];
        let mut entries: Vec<(usize, T, Option<usize>)> =
            span.map(|p| (A.rowval[p], A.nzval[p], Some(p))).collect();
        for (_, rows) in &blocks {
            if have.iter().any(|r| rows.contains(r)) {
                let missing = rows.clone().filter(|r| have.binary_search(r).is_err());
                entries.extend(missing.map(|r| (r, T::zero(), None)));
            }
        }
        entries.sort_unstable_by_key(|e| e.0);
        for (r, v, p) in entries {
            if let Some(p) = p {
                index[p] = rowval.len();
            }
            rowval.push(r);
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    Some((
        CscMatrix::new(A.m, A.n, colptr, rowval, nzval),
        index,
        blocks,
    ))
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

    // unpermuted KKT matrix
    pub(super) KKT: CscMatrix<T>,

    // triangular storage shape for KKT
    pub(super) KKTuplo: MatrixTriangle,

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
    pub(super) mixed_precond: Option<super::mixed_precond::MixedF64Precond<T>>,
    /// True while `mixed_precond` holds the active factor and full-precision `ldlsolver.refactor` is deferred.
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
        // get a constructor for the LDL solver we should use,
        // and also the matrix shape it requires
        let (kktshape, ldl_ctor) = T::get_ldlsolver_config(settings);

        //construct a KKT matrix of the right shape
        let ore = ore_pattern(A, cones);
        let (A0, A) = (A, ore.as_ref().map_or(A, |(a, _, _)| a));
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
        let (KKT, map) = assemble_kkt_matrix(primal, A, cones, kktshape, pool);
        crate::receipt::memory_mark("kkt assembled");
        let ore = match ore {
            None => Vec::new(),
            Some((ref ak, ref _index, ref blocks)) => {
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
        let p = map.sparse_maps.pdim();

        // LHS/RHS/work for iterative refinement
        let x = vec![T::zero(); n + m + p];
        let b = vec![T::zero(); n + m + p];
        let work1 = vec![T::zero(); n + m + p];
        let work2 = vec![T::zero(); n + m + p];

        // the expected signs of D in LDL
        let mut dsigns = vec![1_i8; n + m + p];
        _fill_signs(&mut dsigns, m, n, &map);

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
            KKTuplo: kktshape,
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
        self.counters = Default::default();
    }

    fn counters(&self) -> crate::solver::kkt::SolveCounters {
        self.counters
    }

    fn update(&mut self, cones: &CompositeCone<T>, settings: &CoreSettings<T>) -> bool {
        let pool = cones.thread_pool();
        // Wide types refine through exact rows, which `residual_full` also
        // prefers, so a residual plan would never be read (Hubbard all3 at
        // 128 bits: 2.2 GB). Built here instead of on the first refinement.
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
            return self.mixed_precond.as_mut().unwrap().solve_many(x, b, cols);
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
            if !self.mixed_active || flags.iter().all(|ok| *ok) {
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
        debug_assert_eq!(self.KKTuplo, MatrixTriangle::Triu);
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
            if cone.is_sparse_expandable() {
                let sc = cone.to_sparse_expansion().unwrap();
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
        // equilibrated `f64` block-Cholesky preconditioner first and defer the
        // expensive O(n³) full-precision refactor until/unless certification fails.
        self.mixed_active = false;
        self.deferred_shift = None;
        let try_mixed = T::precision_bits() >= 128
            && settings.iterative_refinement_enable
            && self.residual_world.is_none()
            && settings.direct_solve_method == "auto";
        let timer = crate::receipt::start();
        let use_mixed = try_mixed
            && self
                .mixed_precond
                .get_or_insert_with(super::mixed_precond::MixedF64Precond::new)
                .try_factor(KKT, dsigns, self.residual_pool.as_ref());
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
    /// recovery. Allow exactly the same one-way promotion for that RHS.
    pub(crate) fn promote_if_mixed(&mut self) -> bool {
        if !self.mixed_active {
            return false;
        }
        let timer = crate::receipt::start();
        let ok = self.promote_to_full_precision();
        crate::receipt::finish("ir.promote", timer);
        ok
    }

    /// Materialize the deferred full-precision factorization when mixed-precision
    /// certification does not converge to working precision.
    fn promote_to_full_precision(&mut self) -> bool {
        self.mixed_active = false;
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
        // `residual_full` borrows immutably and cannot build the plan on first
        // use as `refine_residual` does; without it an owner's reduced
        // residual ran a serial symv (MPI ranks: 27 of 85 s at 32 threads).
        // The row plan keeps every row's addition order, so bits are unchanged.
        if self.residual_plan.is_none()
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

fn _fill_signs(signs: &mut [i8], m: usize, n: usize, map: &LDLDataMap) {
    signs.fill(1);

    //flip expected negative signs of D in LDL
    signs[n..(n + m)].iter_mut().for_each(|x| *x = -*x);

    let mut p = m + n;
    // assign D signs for sparse expansion cones
    for thismap in map.sparse_maps.iter() {
        let thisp = thismap.pdim();
        signs[p..(p + thisp)].copy_from_slice(thismap.Dsigns());
        p += thisp;
    }
}

#[cfg(test)]
mod parallel_residual_tests {
    use super::*;
    use crate::solver::core::ScalingStrategy;

    fn certify_positive_separator<T: FloatT>() {
        use crate::solver::kkt::ldl::{
            arrow::tests::{check_shared_solves, shared_kkt, shared_rhs},
            qdldl::QDLDLDirectLDLSolver,
        };
        let (k, signs, _) = shared_kkt::<T>(4, 88, 32, 64);
        let (n, m) = (384, 64);
        let end = k.colptr[n];
        let p = CscMatrix::new(
            n,
            n,
            k.colptr[..=n].to_vec(),
            k.rowval[..end].to_vec(),
            k.nzval[..end].to_vec(),
        );
        let (mut row, mut col, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for j in n..k.n {
            for q in k.colptr[j]..k.colptr[j + 1] - 1 {
                row.push(j - n);
                col.push(k.rowval[q]);
                vals.push(k.nzval[q]);
            }
        }
        let a = CscMatrix::new_from_triplets(m, n, row, col, vals);
        let cones = CompositeCone::new(&[SupportedConeT::ZeroConeT(m)]);
        let mut settings = CoreSettings::<T>::default();
        settings.static_regularization_enable = true;
        settings.iterative_refinement_enable = true;
        settings.iterative_refinement_abstol = T::epsilon();
        settings.iterative_refinement_reltol = T::epsilon() * T::from_i32(4).unwrap();
        let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, m, n, &settings);
        assert_eq!(solver.KKT.rowval, k.rowval);
        assert_eq!(solver.KKT.colptr, k.colptr);
        solver.KKT.nzval.copy_from_slice(&k.nzval);
        solver.ldlsolver.update_prefix(&k.nzval);
        let mut qd = QDLDLDirectLDLSolver::new(&k, &signs, &settings, None);
        assert!(qd.refactor(&k));
        let b = shared_rhs(k.n, 3);
        let mut reference = vec![T::zero(); b.len()];
        qd.solve_many(&k, &mut reference, &mut b.clone(), 3);
        for threads in [1, 2] {
            let pool = (threads == 2).then(|| {
                std::sync::Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(2)
                        .build()
                        .unwrap(),
                )
            });
            solver.set_factor_pool(pool.clone());
            solver.set_residual_pool(pool);
            // Force the *numeric* Arrow factor here. A successful binary64
            // preconditioner would otherwise skip it entirely at 128 bits.
            let mut factor = settings.clone();
            factor.iterative_refinement_enable = false;
            assert!(solver.factor_with_shift(&factor, Some(T::from_f64(1. / 1048576.).unwrap())));
            assert!(!solver.mixed_active);
            assert_eq!(solver.linear_solver_info().name, "arrow");
            assert_eq!(solver.KKT.nzval, k.nzval);
            let mut x = vec![T::zero(); b.len()];
            assert!(solver
                .solve_many(n, &b, &mut x, 3, &settings)
                .into_iter()
                .all(|ok| ok));
            check_shared_solves(&k, &b, &x, &reference);
            solver.setrhs(&b[..n], &b[n..k.n]);
            let (u, v) = x[..k.n].split_at_mut(n);
            assert!(solver.solve(Some(u), Some(v), &settings));
            assert_eq!(solver.linear_solver_info().name, "arrow");
            check_shared_solves(&k, &b, &x, &reference);
        }
    }

    #[test]
    fn positive_separator_direct_residual() {
        certify_positive_separator::<f64>();
        certify_positive_separator::<sdpx_arithmetic::Bits128>();
    }

    #[test]
    fn phase_api_sparse_shift_restores_signed_diagonal() {
        let p = CscMatrix::<f64>::zeros((0, 0));
        let a = CscMatrix::zeros((5, 0));
        let kinds = [SupportedConeT::SecondOrderConeT(5)];
        let mut cones = CompositeCone::new(&kinds);
        let mut slack = vec![0.0; 5];
        let mut dual = vec![0.0; 5];
        cones.unit_initialization(&mut dual, &mut slack);
        assert!(cones.update_scaling(&slack, &dual, 1.0, ScalingStrategy::PrimalDual));
        let mut settings = CoreSettings::<f64>::default();
        settings.direct_solve_method = "qdldl".to_string();
        settings.iterative_refinement_enable = false;
        let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, 5, 0, &settings);
        solver.assemble_from_cones(cones.iter());
        let before: Vec<_> = solver
            .map
            .diag_full
            .iter()
            .map(|&idx| solver.KKT.nzval[idx])
            .collect();
        assert!(solver.dsigns[5..].contains(&-1));
        assert!(solver.dsigns[5..].contains(&1));
        let eps = 0.25;
        assert!(solver.factor_with_shift(&settings, Some(eps)));
        assert_eq!(solver.diagonal_regularizer, eps);
        let after: Vec<_> = solver
            .map
            .diag_full
            .iter()
            .map(|&idx| solver.KKT.nzval[idx])
            .collect();
        assert_eq!(after, before);

        // Reassembly must replace cone updates rather than compound them.
        solver.assemble_from_cones(cones.iter());
        assert!(solver.factor_with_shift(&settings, Some(eps)));
        let repeated: Vec<_> = solver
            .map
            .diag_full
            .iter()
            .map(|&idx| solver.KKT.nzval[idx])
            .collect();
        assert_eq!(repeated, before);

        // An explicit shift replaces, rather than multiplies, any retry
        // boost; the true KKT remains the residual operator after refactor.
        solver.reg_boost = 2;
        assert!(solver.factor_with_shift(&settings, Some(eps)));
        assert_eq!(solver.diagonal_regularizer, eps);
        solver.setrhs(&[], &[1.0; 5]);
        let mut z = [0.0; 5];
        assert!(solver.solve(None, Some(&mut z), &settings));
        assert!(z.iter().all(|v| v.is_finite()));
    }

    /// A nearly rank-deficient equality block leaves one slowly contracting
    /// direction under the regularized factor: stationary refinement gains a
    /// few digits per step, GMRES-IR removes it in a few steps.
    fn gmres_refinement<T: FloatT>() -> [(u64, T, T); 2] {
        let (n, m) = (24, 8);
        let p = CscMatrix::<T>::identity(n);
        let mut rng = 12345u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let mut dense = vec![vec![0.0f64; n]; m];
        for row in dense.iter_mut() {
            for v in row.iter_mut() {
                *v = next();
            }
        }
        // The last row repeats its predecessor up to 1e-12: A·Aᵀ has an
        // eigenvalue near 1e-24 against the 1e-30 regularization.
        for j in 0..n {
            dense[m - 1][j] = dense[m - 2][j] + 1e-12 * next();
        }
        let mut a = CscMatrix::<T>::zeros((m, n));
        a.colptr = vec![0];
        for j in 0..n {
            for (i, row) in dense.iter().enumerate() {
                a.rowval.push(i);
                a.nzval.push(T::from_f64(row[j]).unwrap());
            }
            a.colptr.push(a.nzval.len());
        }
        let cones = CompositeCone::<T>::new(&[SupportedConeT::ZeroConeT(m)]);
        let rhsx: Vec<T> = (0..n).map(|_| T::from_f64(next()).unwrap()).collect();
        let rhsz: Vec<T> = (0..m).map(|_| T::from_f64(next()).unwrap()).collect();
        let mut out = [(0, T::zero(), T::zero()); 2];
        for (k, gmres) in [false, true].into_iter().enumerate() {
            let mut settings = CoreSettings::<T>::default();
            settings.direct_solve_method = "qdldl".into();
            settings.static_regularization_constant = T::from_f64(1e-30).unwrap();
            settings.static_regularization_proportional = T::zero();
            settings.iterative_refinement_gmres = gmres;
            let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, m, n, &settings);
            assert!(solver.update(&cones, &settings));
            solver.setrhs(&rhsx, &rhsz);
            let (mut x, mut z) = (vec![T::zero(); n], vec![T::zero(); m]);
            assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
            let mut point: Vec<T> = x.iter().chain(&z).copied().collect();
            let rhs: Vec<T> = rhsx.iter().chain(&rhsz).copied().collect();
            let mut e = vec![T::zero(); n + m];
            let norm = _get_refine_error(
                &mut e,
                &rhs,
                &solver.KKT.sym(solver.KKTuplo),
                &mut point,
                None,
                &Default::default(),
            );
            let tol = settings.iterative_refinement_abstol
                + settings.iterative_refinement_reltol * rhs.norm_inf();
            out[k] = (solver.counters().refinements, norm, tol);
        }
        out
    }

    #[test]
    fn gmres_refinement_needs_fewer_steps_mpfr256() {
        // cond(K)·eps bounds both methods near 1e-55 here; GMRES must get
        // there in fewer steps and no less accurately.
        let [(stationary, stationary_norm, _), (gmres, gmres_norm, _)] =
            gmres_refinement::<sdpx_arithmetic::Bits256>();
        assert!(
            gmres_norm <= stationary_norm,
            "{gmres_norm:e} vs {stationary_norm:e}"
        );
        assert!(
            gmres < stationary,
            "gmres {gmres} vs stationary {stationary} steps"
        );
    }

    #[test]
    fn dense_refinement_uses_original_triangle() {
        let n = 512;
        let mut p = CscMatrix::zeros((n, n));
        p.colptr = vec![0];
        for col in 0..n {
            for row in 0..=col {
                p.rowval.push(row);
                p.nzval.push(if row == col { 4.0 } else { 0.001 });
            }
            p.colptr.push(p.nzval.len());
        }
        let a = CscMatrix::zeros((0, n));
        let cones = CompositeCone::new(&[]);
        let mut settings = CoreSettings::default();
        settings.static_regularization_constant = 1e-3;
        let expected: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 3.0).collect();
        for repeat in 0..2 {
            if repeat == 1 {
                p.nzval.iter_mut().for_each(|v| *v *= 1.25);
            }
            let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &settings);
            assert!(solver.update(&cones, &settings));
            assert!(solver.packed_residual);
            assert!(solver.residual_dense.is_none());
            assert_eq!(solver.KKT.nzval, p.nzval);
            let mut rhs = vec![0.; n];
            p.sym(MatrixTriangle::Triu)
                .symv(&mut rhs, &expected, 1., 0.);
            solver.setrhs(&rhs, &[]);
            let mut actual = vec![0.; n];
            assert!(solver.solve(Some(&mut actual), None, &settings));
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-8));
            let mut residual = rhs.clone();
            p.sym(MatrixTriangle::Triu)
                .symv(&mut residual, &actual, -1., 1.);
            assert!(residual.norm_inf() < 1e-8);
        }
    }

    #[test]
    fn regularization_budget_and_solve_counters_reset() {
        let p = CscMatrix::<f64>::identity(1);
        let a = CscMatrix::zeros((0, 1));
        let cones = CompositeCone::new(&[]);
        let settings = CoreSettings::default();
        let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, 0, 1, &settings);
        for expected in 1..=3 {
            assert!(solver.escalate_regularization());
            assert_eq!(solver.reg_boost, expected);
        }
        for _ in 0..3 {
            assert!(!solver.escalate_regularization());
            assert_eq!(solver.reg_boost, 3);
        }
        assert!(solver.update(&cones, &settings));
        solver.setrhs(&[2.0], &[]);
        let mut x = [0.0];
        assert!(solver.solve(Some(&mut x), None, &settings));
        let counters = solver.counters();
        assert_eq!(counters.factor_attempts, 1);
        assert_eq!(counters.factorizations, 1);
        assert_eq!(counters.rhs_applied, 1);
        assert_eq!(counters.linear_solves, 1 + counters.refinements);
        solver.reset_solve();
        assert_eq!(solver.reg_boost, 0);
        assert_eq!(solver.counters(), Default::default());
        assert!(solver.update(&cones, &settings));
        solver.setrhs(&[3.0], &[]);
        assert!(solver.solve(Some(&mut x), None, &settings));
        assert!((x[0] - 3.0).abs() < 1e-8);
        assert_eq!(solver.counters().rhs_applied, 1);
    }

    fn activation<T: FloatT>() {
        let n = 192;
        let mut ptr = vec![0];
        let mut rows = Vec::new();
        let mut values = Vec::new();
        for j in 0..n {
            for i in 0..=j {
                rows.push(i);
                values.push(if i == j {
                    T::from_f64(3.).unwrap()
                } else {
                    T::from_f64(0.125).unwrap()
                });
            }
            ptr.push(rows.len());
        }
        let p = CscMatrix::new(n, n, ptr, rows, values);
        let a = CscMatrix::zeros((0, n));
        let cones = CompositeCone::<T>::new(&[]);
        let mut settings = CoreSettings::<T>::default();
        settings.direct_solve_method = "qdldl".into();
        let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &settings);
        assert!(solver.residual_plan.is_none());
        let rhs = vec![T::one(); n];
        let mut x: Vec<_> = (0..n)
            .map(|i| T::from_f64((i % 7) as f64 - 3.).unwrap())
            .collect();
        let mut storage = None;
        settings.iterative_refinement_max_iter = 0;
        for workers in [4, 1, 2, 4] {
            let pool = (workers > 1).then(|| {
                std::sync::Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(workers)
                        .build()
                        .unwrap(),
                )
            });
            solver.set_residual_pool(pool);
            let mut expected = vec![T::zero(); n];
            let k = solver.KKT.sym(solver.KKTuplo);
            let en = _get_refine_error(&mut expected, &rhs, &k, &mut x, None, &Default::default());
            // This arbitrary point is not a certified MPFR solution. With
            // zero corrections its original residual must still be computed.
            assert_eq!(solver.refine(&mut x, &rhs, 1, &settings), [!T::IS_MPFR]);
            if let Some(plan) = &solver.residual_plan {
                let (actual_workers, address) = plan.test_pool_and_storage();
                assert_eq!(actual_workers, workers);
                if let Some(previous) = storage {
                    assert_eq!(previous, address);
                } else {
                    storage = Some(address);
                }
            } else {
                assert!(T::IS_MPFR || workers == 1);
            }
            assert_eq!(solver.work1, expected);
            assert_eq!(solver.work1.norm_inf(), en);
        }
    }
    #[test]
    fn activation_f64() {
        activation::<f64>();
    }
    #[test]
    fn activation_mpfr256() {
        activation::<sdpx_arithmetic::Bits256>();
    }
    #[test]
    fn activation_mpfr512() {
        activation::<sdpx_arithmetic::Bits512>();
    }

    #[test]
    fn mixed_tiled_ragged_border_certifies_one_and_two_full_precision_rhs() {
        use num_traits::{FromPrimitive, One, Zero};
        use sdpx_arithmetic::{Bits256 as F, Scalar};
        // Non-aligned final tile, a dense non-dyadic rank-one update and
        // three disjoint border rows. Check residuals by the formula for K,
        // independent of the CSC conversion and the exactdot implementation.
        let (n, m) = (1031usize, 3usize);
        let one = F::one();
        let c = one / F::from_f64(2053.).unwrap();
        let mut pv = vec![c; n * (n + 1) / 2];
        for j in 1..=n {
            pv[j * (j + 1) / 2 - 1] += one;
        }
        let p = CscMatrix::new(
            n,
            n,
            (0..=n).map(|j| j * (j + 1) / 2).collect(),
            (0..n).flat_map(|j| 0..=j).collect(),
            pv,
        );
        let a = CscMatrix::new(
            m,
            n,
            (0..=n).collect(),
            (0..n).map(|j| j % m).collect(),
            vec![c; n],
        );
        let mut cones = CompositeCone::<F>::new(&[SupportedConeT::NonnegativeConeT(m)]);
        let mut settings = CoreSettings::<F>::default();
        settings.static_regularization_enable = false;
        settings.iterative_refinement_abstol = F::zero();
        settings.iterative_refinement_reltol = F::from_f64(1e-69).unwrap();
        let mut k = DirectLDLKKTSolver::new(&p, &a, &cones, m, n, &settings);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        k.set_residual_pool(Some(std::sync::Arc::new(pool)));
        for cols in [2, 1] {
            cones.update_scaling(&[one; 3], &[one; 3], one, ScalingStrategy::PrimalDual);
            assert!(k.update(&cones, &settings) && k.mixed_active);
            let b: Vec<_> = (0..cols * (m + n))
                .map(|j| F::from_f64((j % 13) as f64 - 6.).unwrap() + c)
                .collect();
            let mut x = vec![F::zero(); b.len()];
            assert!(k
                .solve_many(n, &b, &mut x, cols, &settings)
                .iter()
                .all(|ok| *ok));
            assert!(k.mixed_active);
            assert_eq!(k.counters.factorizations, 0);
            for (x, b) in x.chunks_exact(n + m).zip(b.chunks_exact(n + m)) {
                let mut rows = [F::zero(); 3];
                for (j, &v) in x[..n].iter().enumerate() {
                    rows[j % m] += v;
                }
                let sum = rows[0] + rows[1] + rows[2];
                let tol = b.norm_inf() * settings.iterative_refinement_reltol;
                for j in 0..n {
                    assert!((b[j] - x[j] - c * (sum + x[n + j % m])).abs() <= tol);
                }
                for j in 0..m {
                    assert!((b[n + j] + x[n + j] - c * rows[j]).abs() <= tol);
                }
            }
        }
    }

    #[test]
    fn mixed_ir_rechecks_each_matrix_and_preserves_p_bit_rhs() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::{Bits256 as F, Scalar};
        let n = 128;
        let p = CscMatrix::<F>::identity(n);
        let a = CscMatrix::zeros((0, n));
        let cones = CompositeCone::<F>::new(&[]);
        let mut s = CoreSettings::<F>::default();
        s.static_regularization_enable = false;
        let mut k = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &s);
        let mut rhs = vec![F::zero(); 3 * n];
        rhs[n] = F::one();
        // Impossible to represent by a single binary64 mantissa.
        rhs[2 * n + 3] = F::one() + (F::one() + F::one()).powi(-101);
        let original = rhs.clone();
        let mut out = vec![F::zero(); rhs.len()];
        assert!(k.factor_with_shift(&s, None) && k.mixed_active);
        let matrix = k.KKT.nzval.clone();
        s.iterative_refinement_max_iter = 0;
        assert_eq!(k.solve_many(n, &rhs, &mut out, 3, &s), [true; 3]);
        assert_eq!(out, rhs);
        assert!(!k.mixed_active);
        assert_eq!(k.counters.factorizations, 1);
        assert_eq!(k.solve_many(n, &rhs, &mut out, 3, &s), [true; 3]);
        assert_eq!(k.counters.factorizations, 1);
        // No cooldown on the next matrix, including after a late-RHS failure.
        s.iterative_refinement_max_iter = 2;
        assert!(k.factor_with_shift(&s, None) && k.mixed_active);
        let before = k.counters.refinements;
        assert_eq!(k.solve_many(n, &rhs, &mut out, 3, &s), [true; 3]);
        assert!(k.mixed_active);
        assert_eq!(k.counters.refinements - before, 1);
        assert_eq!(out, original);
        assert_eq!(rhs, original);
        assert_eq!(k.KKT.nzval, matrix);
        s.direct_solve_method = "qdldl".into();
        let mut pinned = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &s);
        assert!(pinned.factor_with_shift(&s, None));
        assert!(!pinned.mixed_active);
    }

    #[test]
    fn mixed_ir_uses_right_gmres_only_for_slow_monotone_progress() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::{Bits256 as F, Scalar};
        let n = 128;
        let p = CscMatrix::<F>::identity(n);
        let a = CscMatrix::zeros((0, n));
        let cones = CompositeCone::<F>::new(&[]);
        let mut s = CoreSettings::<F>::default();
        s.static_regularization_enable = true;
        s.iterative_refinement_max_iter = 2;
        let mut k = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &s);
        let mut rhs = vec![F::zero(); n];
        rhs[3] = F::one();
        let mut x = vec![F::zero(); n];
        // M = 2I: stationary IR alone gives x0=1/2, x1=3/4 and x2=7/8.
        // One right-preconditioned Arnoldi step closes the remaining gap.
        assert!(k.factor_with_shift(&s, Some(F::one())) && k.mixed_active);
        k.setrhs(&rhs, &[]);
        assert!(k.solve(Some(&mut x), None, &s));
        assert!(k.mixed_active);
        assert_eq!(k.counters.refinements, 2);
        assert_eq!(k.counters.factorizations, 0);
        assert!((x[3] - F::one()).abs() <= s.iterative_refinement_abstol);
        assert_eq!(k.KKT.nzval, p.nzval);

        // Simulate a bad preconditioner M = I/4 without changing K or b.
        // The first correction grows the error; promote immediately.
        s.static_regularization_enable = false;
        assert!(k.factor_with_shift(&s, None) && k.mixed_active);
        let mut bad = p.clone();
        bad.nzval.fill((0.25).as_T());
        assert!(k
            .mixed_precond
            .as_mut()
            .unwrap()
            .try_factor(&bad, &k.dsigns, None));
        let before = k.counters.refinements;
        k.setrhs(&rhs, &[]);
        assert!(k.solve(Some(&mut x), None, &s));
        assert!(!k.mixed_active);
        assert_eq!(k.counters.refinements - before, 1);
        assert_eq!(k.counters.factorizations, 1);
        assert_eq!(x, rhs);
        assert_eq!(k.KKT.nzval, p.nzval);
    }

    #[test]
    fn mixed_ir_screens_a_delocalized_near_null_direction() {
        use num_traits::{FromPrimitive, One, Zero};
        use sdpx_arithmetic::{Bits256 as F, Scalar};
        // I − (1−δ)11ᵀ/n has one small eigenvalue δ and no tiny
        // diagonal. The last Cholesky pivot squared is about nδ.
        let n = 128;
        let a = CscMatrix::zeros((0, n));
        let cones = CompositeCone::<F>::new(&[]);
        let mut s = CoreSettings::<F>::default();
        s.static_regularization_enable = false;
        let one = F::one();
        for exp in [-36, -44, -85] {
            let delta = (one + one).powi(exp);
            let off = (delta - one) / F::from_usize(n).unwrap();
            let values = (0..n)
                .flat_map(|j| (0..=j).map(move |i| if i == j { one + off } else { off }))
                .collect();
            let p = CscMatrix::new(
                n,
                n,
                (0..=n).map(|j| j * (j + 1) / 2).collect(),
                (0..n).flat_map(|j| 0..=j).collect(),
                values,
            );
            let mut k = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &s);
            assert!(k.factor_with_shift(&s, None));
            assert_eq!(k.mixed_active, exp == -36, "δ = 2^{exp}");
            let rhs = vec![one; n];
            let mut x = vec![F::zero(); n];
            k.setrhs(&rhs, &[]);
            assert!(k.solve(Some(&mut x), None, &s));
            let scale = (one + one).powi(-exp);
            assert!(x
                .iter()
                .all(|&v| (v - scale).abs() < scale * (one + one).powi(-155)));
            assert_eq!(k.KKT.nzval, p.nzval);
        }
    }

    #[test]
    fn full_precision_fallback_must_also_pass_the_unshifted_residual() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Bits256 as F;
        let n = 128;
        let p = CscMatrix::<F>::identity(n);
        let a = CscMatrix::zeros((0, n));
        let cones = CompositeCone::<F>::new(&[]);
        let mut s = CoreSettings::<F>::default();
        s.static_regularization_enable = true;
        s.iterative_refinement_max_iter = 0;
        let mut k = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &s);
        assert!(k.factor_with_shift(&s, Some(F::one())) && k.mixed_active);
        let rhs = vec![F::one(); n];
        let mut x = vec![F::zero(); n];
        k.setrhs(&rhs, &[]);
        assert!(!k.solve(Some(&mut x), None, &s));
        assert_eq!(x, vec![F::zero(); n]);
        assert_eq!(k.counters.factorizations, 1);
        assert_eq!(k.KKT.nzval, p.nzval);
    }

    #[test]
    fn mixed_precision_precond_certifies_and_falls_back_mpfr256() {
        use num_traits::{FromPrimitive, ToPrimitive, Zero};
        use sdpx_arithmetic::{Bits256, Scalar};
        // Build a dense 160x160 SPD KKT system (pure primal P, m = 0).
        fn make_dense_spd(
            n: usize,
            diag_boost: f64,
            scale_pow2: i64,
            ill_cond: bool,
        ) -> CscMatrix<Bits256> {
            let mut rng = 0x9e37_79b9_7f4a_7c15u64;
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
            };
            // M = G^T G + diag_boost * I
            let mut g = vec![0.0f64; n * n];
            for v in &mut g {
                *v = next();
            }
            let mut colptr = Vec::with_capacity(n + 1);
            let mut rowval = Vec::with_capacity(n * (n + 1) / 2);
            let mut nzval = Vec::with_capacity(n * (n + 1) / 2);
            colptr.push(0);
            for j in 0..n {
                for i in 0..=j {
                    let mut sum = 0.0f64;
                    for k in 0..n {
                        sum += g[k + i * n] * g[k + j * n];
                    }
                    if i == j {
                        sum += diag_boost;
                    }
                    let mut val = Bits256::from_f64(sum).unwrap();
                    if ill_cond && i == j && j == n - 1 {
                        // Create a 1e-22 pivot on the last column after Gram cancellation
                        // by scaling column n-1 tiny relative to column 0.
                        val = Bits256::from_f64(1e-22).unwrap();
                    } else if ill_cond && (i == n - 1 || j == n - 1) {
                        val = Bits256::zero();
                    }
                    if scale_pow2 != 0 {
                        val = val.scale_pow2(scale_pow2);
                    }
                    rowval.push(i);
                    nzval.push(val);
                }
                colptr.push(rowval.len());
            }
            CscMatrix::new(n, n, colptr, rowval, nzval)
        }

        let n = 160usize;
        let a = CscMatrix::<Bits256>::zeros((0, n));
        let cones = CompositeCone::<Bits256>::new(&[]);
        let mut settings = CoreSettings::<Bits256>::default();
        settings.static_regularization_enable = false;
        settings.iterative_refinement_enable = true;
        settings.iterative_refinement_abstol = Bits256::zero();
        settings.iterative_refinement_reltol =
            Bits256::epsilon() * Bits256::from_f64(100.0).unwrap();

        // Case 1: Well-conditioned dense SPD (normal + extreme 2^+600 scale).
        for shift in [0i64, 600i64, -600i64] {
            let p = make_dense_spd(n, 20.0, shift, false);
            let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &settings);
            assert!(solver.factor_with_shift(&settings, None));
            assert!(
                solver.mixed_active,
                "expected mixed_active for shift={shift}"
            );
            assert_eq!(
                solver.counters.factorizations, 0,
                "full-precision refactor should be skipped"
            );

            let rhsx: Vec<Bits256> = (0..n)
                .map(|i| {
                    Bits256::from_f64(((i % 11) as f64) - 5.0)
                        .unwrap()
                        .scale_pow2(shift)
                })
                .collect();
            let mut lhsx = vec![Bits256::zero(); n];
            solver.setrhs(&rhsx, &[]);
            assert!(solver.solve(Some(&mut lhsx), None, &settings));
            assert!(
                solver.mixed_active,
                "should remain certified without fallback"
            );
            assert_eq!(solver.counters.factorizations, 0);

            // Verify true 256-bit residual ||b - P x||_inf / ||b||_inf < 1e-70.
            let mut err = vec![Bits256::zero(); n];
            let ksym = solver.KKT.sym(solver.KKTuplo);
            let res_norm =
                _get_refine_error(&mut err, &rhsx, &ksym, &mut lhsx, None, &Default::default());
            let rel = (res_norm / rhsx.norm_inf()).to_f64().unwrap();
            assert!(
                rel < 1e-70,
                "shift={shift}: rel residual {rel:e} not at 256-bit accuracy"
            );
        }

        // Case 1b: Quasidefinite K = [H B; B^T -C] (n_pos = 128, n_neg = 32, full 256-bit accuracy).
        {
            let (np, nn) = (128usize, 32usize);
            let p_qd = make_dense_spd(np, 20.0, 0, false);
            let mut rng = 0x55aa_1234_9876_fedcu64;
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
            };
            let mut acolptr = Vec::with_capacity(np + 1);
            let mut arowval = Vec::with_capacity(np * nn);
            let mut anzval = Vec::with_capacity(np * nn);
            acolptr.push(0);
            for _ in 0..np {
                for r in 0..nn {
                    arowval.push(r);
                    anzval.push(Bits256::from_f64(next()).unwrap());
                }
                acolptr.push(arowval.len());
            }
            let a_qd = CscMatrix::new(nn, np, acolptr, arowval, anzval);
            let cones_qd = CompositeCone::<Bits256>::new(&[SupportedConeT::NonnegativeConeT(nn)]);
            let mut solver = DirectLDLKKTSolver::new(&p_qd, &a_qd, &cones_qd, nn, np, &settings);
            // Set Hs = I (so -C = -I on the negative-sign block).
            let mut hs_cones =
                CompositeCone::<Bits256>::new(&[SupportedConeT::NonnegativeConeT(nn)]);
            let s_init = vec![Bits256::from_f64(1.0).unwrap(); nn];
            let z_init = vec![Bits256::from_f64(1.0).unwrap(); nn];
            hs_cones.update_scaling(
                &s_init,
                &z_init,
                Bits256::from_f64(1.0).unwrap(),
                ScalingStrategy::PrimalDual,
            );
            assert!(solver.update(&hs_cones, &settings));
            assert!(
                solver.mixed_active,
                "expected mixed_active for quasidefinite KKT"
            );
            assert_eq!(solver.counters.factorizations, 0);
            let rhsx: Vec<Bits256> = (0..np)
                .map(|i| Bits256::from_f64((i % 7) as f64 - 3.0).unwrap())
                .collect();
            let rhsz: Vec<Bits256> = (0..nn)
                .map(|i| Bits256::from_f64((i % 5) as f64 - 2.0).unwrap())
                .collect();
            let mut lhsx = vec![Bits256::zero(); np];
            let mut lhsz = vec![Bits256::zero(); nn];
            solver.setrhs(&rhsx, &rhsz);
            assert!(solver.solve(Some(&mut lhsx), Some(&mut lhsz), &settings));
            assert!(solver.mixed_active);
            let mut full_x = Vec::with_capacity(np + nn);
            full_x.extend_from_slice(&lhsx);
            full_x.extend_from_slice(&lhsz);
            let mut full_b = Vec::with_capacity(np + nn);
            full_b.extend_from_slice(&rhsx);
            full_b.extend_from_slice(&rhsz);
            let mut err = vec![Bits256::zero(); np + nn];
            let ksym = solver.KKT.sym(solver.KKTuplo);
            let res_norm = _get_refine_error(
                &mut err,
                &full_b,
                &ksym,
                &mut full_x,
                None,
                &Default::default(),
            );
            let rel = (res_norm / full_b.norm_inf()).to_f64().unwrap();
            assert!(
                rel < 1e-70,
                "quasidefinite rel residual {rel:e} not at 256-bit accuracy"
            );
        }

        // Case 2: Ill-conditioned SPD where f64 Cholesky fails pivot-ratio check -> full precision.
        let p_ill = make_dense_spd(n, 0.0, 0, true);
        let mut solver = DirectLDLKKTSolver::new(&p_ill, &a, &cones, 0, n, &settings);
        assert!(solver.factor_with_shift(&settings, None));
        let rhsx: Vec<Bits256> = (0..n)
            .map(|i| Bits256::from_f64((i + 1) as f64).unwrap())
            .collect();
        let mut lhsx = vec![Bits256::zero(); n];
        solver.setrhs(&rhsx, &[]);
        assert!(solver.solve(Some(&mut lhsx), None, &settings));
        let mut err = vec![Bits256::zero(); n];
        let ksym = solver.KKT.sym(solver.KKTuplo);
        let res_norm =
            _get_refine_error(&mut err, &rhsx, &ksym, &mut lhsx, None, &Default::default());
        let rel = (res_norm / rhsx.norm_inf()).to_f64().unwrap();
        assert!(rel < 1e-55, "ill-conditioned fallback rel residual {rel:e}");
    }

    #[test]
    #[ignore]
    fn bench_mixed_kkt_mpfr() {
        use sdpx_arithmetic::{Bits256, Bits512};
        use std::time::Instant;

        fn run_bench<T: FloatT>(label: &str, n: usize, iters: usize) {
            let mut rng = 0x1234_5678_9abc_def0u64;
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
            };
            let mut g = vec![0.0f64; n * n];
            for v in &mut g {
                *v = next();
            }
            let mut colptr = Vec::with_capacity(n + 1);
            let mut rowval = Vec::with_capacity(n * (n + 1) / 2);
            let mut nzval = Vec::with_capacity(n * (n + 1) / 2);
            colptr.push(0);
            for j in 0..n {
                for i in 0..=j {
                    let mut sum = 0.0f64;
                    for k in 0..n {
                        sum += g[k + i * n] * g[k + j * n];
                    }
                    if i == j {
                        sum += 10.0;
                    }
                    rowval.push(i);
                    nzval.push(T::from_f64(sum).unwrap());
                }
                colptr.push(rowval.len());
            }
            let p = CscMatrix::new(n, n, colptr, rowval, nzval);
            let a = CscMatrix::<T>::zeros((0, n));
            let cones = CompositeCone::<T>::new(&[]);
            let mut settings = CoreSettings::<T>::default();
            settings.static_regularization_enable = false;
            settings.iterative_refinement_enable = true;

            let rhs: Vec<T> = (0..2 * n)
                .map(|i| T::from_f64(((i % 17) as f64) - 8.0).unwrap())
                .collect();
            let mut out = vec![T::zero(); 2 * n];

            let mut solver_full = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &settings);
            let mut solver_mixed = DirectLDLKKTSolver::new(&p, &a, &cones, 0, n, &settings);

            let mut best_full = f64::INFINITY;
            let mut best_mixed = f64::INFINITY;
            for _ in 0..iters {
                let mut full = settings.clone();
                full.iterative_refinement_enable = false;
                let t0 = Instant::now();
                assert!(solver_full.factor_with_shift(&full, None));
                let flags = solver_full.solve_many(n, &rhs, &mut out, 2, &settings);
                assert!(flags.iter().all(|&f| f));
                best_full = best_full.min(t0.elapsed().as_secs_f64() * 1e3);

                // Certified mixed-precision preconditioned IR
                let t1 = Instant::now();
                assert!(solver_mixed.factor_with_shift(&settings, None));
                assert!(solver_mixed.mixed_active);
                let flags = solver_mixed.solve_many(n, &rhs, &mut out, 2, &settings);
                assert!(flags.iter().all(|&f| f));
                assert!(solver_mixed.mixed_active);
                best_mixed = best_mixed.min(t1.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!(
                "KKT refactor+2xsolve {label} (n={n}): full={best_full:.2} ms, mixed_certified={best_mixed:.2} ms, speedup={:.2}x",
                best_full / best_mixed
            );
        }

        run_bench::<Bits256>("Bits256", 192, 3);
        run_bench::<Bits256>("Bits256", 320, 2);
        run_bench::<Bits512>("Bits512", 192, 2);
        run_bench::<Bits512>("Bits512", 320, 2);
    }

    #[test]
    fn mixed_precision_precond_arrow_multileaf_mpfr256() {
        use crate::solver::cones::{CompositeCone, SupportedConeT};
        use crate::solver::core::ScalingStrategy;
        use num_traits::{FromPrimitive, ToPrimitive, Zero};
        use sdpx_arithmetic::{Bits256, Scalar};

        // 1. Multi-leaf block-diagonal SPD P + dense border A (<25% density -> SparseQdldl backend).
        let (n_leaves, leaf, nn) = (10usize, 32usize, 24usize);
        let np = n_leaves * leaf;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };

        let mut p_colptr = vec![0usize];
        let mut p_rowval = Vec::new();
        let mut p_nzval = Vec::new();
        for blk in 0..n_leaves {
            let base = blk * leaf;
            let mut g = vec![0.0f64; leaf * leaf];
            for v in &mut g {
                *v = next();
            }
            for j in 0..leaf {
                for i in 0..=j {
                    let mut sum = 0.0f64;
                    for k in 0..leaf {
                        sum += g[k + i * leaf] * g[k + j * leaf];
                    }
                    if i == j {
                        sum += 12.0;
                    }
                    p_rowval.push(base + i);
                    p_nzval.push(Bits256::from_f64(sum).unwrap());
                }
                p_colptr.push(p_rowval.len());
            }
        }
        let p = CscMatrix::new(np, np, p_colptr, p_rowval, p_nzval);

        let mut a_colptr = vec![0usize];
        let mut a_rowval = Vec::new();
        let mut a_nzval = Vec::new();
        for _ in 0..np {
            for r in 0..nn {
                a_rowval.push(r);
                a_nzval.push(Bits256::from_f64(next() * 0.5).unwrap());
            }
            a_colptr.push(a_rowval.len());
        }
        let a = CscMatrix::new(nn, np, a_colptr, a_rowval, a_nzval);

        let mut settings = CoreSettings::<Bits256>::default();
        settings.static_regularization_enable = false;
        settings.iterative_refinement_enable = true;
        settings.iterative_refinement_abstol = Bits256::zero();
        settings.iterative_refinement_reltol =
            Bits256::epsilon() * Bits256::from_f64(100.0).unwrap();

        let cones = CompositeCone::<Bits256>::new(&[SupportedConeT::NonnegativeConeT(nn)]);
        let mut solver = DirectLDLKKTSolver::new(&p, &a, &cones, nn, np, &settings);
        let mut hs_cones = CompositeCone::<Bits256>::new(&[SupportedConeT::NonnegativeConeT(nn)]);
        let ones = vec![Bits256::from_f64(1.0).unwrap(); nn];
        hs_cones.update_scaling(
            &ones,
            &ones,
            Bits256::from_f64(1.0).unwrap(),
            ScalingStrategy::PrimalDual,
        );
        // Exercise both initial symbolic factor and cached-pattern refactor.
        for _ in 0..2 {
            assert!(solver.update(&hs_cones, &settings));
            assert!(
                solver.mixed_active,
                "expected mixed_active for multi-leaf Arrow KKT"
            );
            assert_eq!(solver.counters.factorizations, 0);
        }

        let rhsx: Vec<Bits256> = (0..np)
            .map(|i| Bits256::from_f64(((i % 13) as f64) - 6.0).unwrap())
            .collect();
        let rhsz: Vec<Bits256> = (0..nn)
            .map(|i| Bits256::from_f64(((i % 7) as f64) - 3.0).unwrap())
            .collect();
        let mut lhsx = vec![Bits256::zero(); np];
        let mut lhsz = vec![Bits256::zero(); nn];
        solver.setrhs(&rhsx, &rhsz);
        assert!(solver.solve(Some(&mut lhsx), Some(&mut lhsz), &settings));
        assert!(solver.mixed_active);
        assert_eq!(solver.counters.factorizations, 0);

        let mut full_x = Vec::with_capacity(np + nn);
        full_x.extend_from_slice(&lhsx);
        full_x.extend_from_slice(&lhsz);
        let mut full_b = Vec::with_capacity(np + nn);
        full_b.extend_from_slice(&rhsx);
        full_b.extend_from_slice(&rhsz);
        let mut err = vec![Bits256::zero(); np + nn];
        let ksym = solver.KKT.sym(solver.KKTuplo);
        let res_norm = _get_refine_error(
            &mut err,
            &full_b,
            &ksym,
            &mut full_x,
            None,
            &Default::default(),
        );
        let rel = (res_norm / full_b.norm_inf()).to_f64().unwrap();
        assert!(
            rel < 1e-70,
            "multi-leaf Arrow rel residual {rel:e} not at 256-bit accuracy"
        );

        // 2. Interleaved-sign dense KKT directly through MixedF64Precond (DenseBlock perm path).
        let dim = 144usize;
        let dsigns: Vec<i8> = (0..dim).map(|i| if i % 3 == 0 { -1 } else { 1 }).collect();
        let mut colptr = vec![0usize];
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        for j in 0..dim {
            for i in 0..=j {
                let v = if i == j {
                    if dsigns[j] == 1 {
                        25.0
                    } else {
                        -25.0
                    }
                } else {
                    next() * 0.25
                };
                rowval.push(i);
                nzval.push(Bits256::from_f64(v).unwrap());
            }
            colptr.push(rowval.len());
        }
        let k_inter = CscMatrix::new(dim, dim, colptr, rowval, nzval);
        let mut precond = super::mixed_precond::MixedF64Precond::<Bits256>::new();
        assert!(precond.try_factor(&k_inter, &dsigns, None));
        let b_inter: Vec<Bits256> = (0..dim)
            .map(|i| Bits256::from_f64(((i % 9) as f64) - 4.0).unwrap())
            .collect();
        let mut x_inter = vec![Bits256::zero(); dim];
        assert!(precond.solve_many(&mut x_inter, &b_inter, 1));
        let mut err_i = vec![Bits256::zero(); dim];
        let res_i = _get_refine_error(
            &mut err_i,
            &b_inter,
            &k_inter.sym(MatrixTriangle::Triu),
            &mut x_inter,
            None,
            &Default::default(),
        );
        let rel_i = (res_i / b_inter.norm_inf()).to_f64().unwrap();
        assert!(
            rel_i < 1e-12,
            "interleaved-sign f64 preconditioner residual {rel_i:e} too large"
        );
    }

    #[test]
    #[ignore]
    fn bench_mixed_arrow_kkt_mpfr() {
        use crate::solver::cones::{CompositeCone, SupportedConeT};
        use crate::solver::core::ScalingStrategy;
        use sdpx_arithmetic::{Bits256, Bits512};
        use std::time::Instant;

        fn run_arrow<T: FloatT>(
            label: &str,
            n_leaves: usize,
            leaf: usize,
            nn: usize,
            iters: usize,
        ) {
            let np = n_leaves * leaf;
            let dim = np + nn;
            let mut rng = 0x243f_6a88_85a3_08d3u64;
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
            };
            let mut p_colptr = vec![0usize];
            let mut p_rowval = Vec::new();
            let mut p_nzval = Vec::new();
            for blk in 0..n_leaves {
                let base = blk * leaf;
                let mut g = vec![0.0f64; leaf * leaf];
                for v in &mut g {
                    *v = next();
                }
                for j in 0..leaf {
                    for i in 0..=j {
                        let mut sum = 0.0f64;
                        for k in 0..leaf {
                            sum += g[k + i * leaf] * g[k + j * leaf];
                        }
                        if i == j {
                            sum += 12.0;
                        }
                        p_rowval.push(base + i);
                        p_nzval.push(T::from_f64(sum).unwrap());
                    }
                    p_colptr.push(p_rowval.len());
                }
            }
            let p = CscMatrix::new(np, np, p_colptr, p_rowval, p_nzval);

            let mut a_colptr = vec![0usize];
            let mut a_rowval = Vec::new();
            let mut a_nzval = Vec::new();
            for _ in 0..np {
                for r in 0..nn {
                    a_rowval.push(r);
                    a_nzval.push(T::from_f64(next() * 0.5).unwrap());
                }
                a_colptr.push(a_rowval.len());
            }
            let a = CscMatrix::new(nn, np, a_colptr, a_rowval, a_nzval);

            let mut settings = CoreSettings::<T>::default();
            settings.static_regularization_enable = false;
            settings.iterative_refinement_enable = true;

            let cones = CompositeCone::<T>::new(&[SupportedConeT::NonnegativeConeT(nn)]);
            let mut hs_cones = CompositeCone::<T>::new(&[SupportedConeT::NonnegativeConeT(nn)]);
            let ones = vec![T::from_f64(1.0).unwrap(); nn];
            hs_cones.update_scaling(
                &ones,
                &ones,
                T::from_f64(1.0).unwrap(),
                ScalingStrategy::PrimalDual,
            );

            let rhs: Vec<T> = (0..2 * dim)
                .map(|i| T::from_f64(((i % 17) as f64) - 8.0).unwrap())
                .collect();
            let mut out = vec![T::zero(); 2 * dim];

            let mut solver_full = DirectLDLKKTSolver::new(&p, &a, &cones, nn, np, &settings);
            let mut solver_mixed = DirectLDLKKTSolver::new(&p, &a, &cones, nn, np, &settings);
            // Warm up symbolic QDLDL once for mixed so steady-state IPM refactor is timed.
            assert!(solver_mixed.update(&hs_cones, &settings));
            assert!(solver_mixed.mixed_active);

            let mut best_full = f64::INFINITY;
            let mut best_mixed = f64::INFINITY;
            for _ in 0..iters {
                let mut full = settings.clone();
                full.iterative_refinement_enable = false;
                let t0 = Instant::now();
                assert!(solver_full.update(&hs_cones, &full));
                let flags = solver_full.solve_many(np, &rhs, &mut out, 2, &settings);
                assert!(flags.iter().all(|&f| f));
                best_full = best_full.min(t0.elapsed().as_secs_f64() * 1e3);

                let t1 = Instant::now();
                assert!(solver_mixed.update(&hs_cones, &settings));
                assert!(solver_mixed.mixed_active);
                let flags = solver_mixed.solve_many(np, &rhs, &mut out, 2, &settings);
                assert!(flags.iter().all(|&f| f));
                assert!(solver_mixed.mixed_active);
                best_mixed = best_mixed.min(t1.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!(
                "Arrow KKT refactor+2xsolve {label} ({n_leaves}x{leaf}+{nn}, dim={dim}): full={best_full:.2} ms, mixed_certified={best_mixed:.2} ms, speedup={:.2}x",
                best_full / best_mixed
            );
        }

        run_arrow::<Bits256>("Bits256", 8, 64, 32, 3);
        run_arrow::<Bits512>("Bits512", 8, 64, 32, 2);
    }
}
