#![allow(non_snake_case)]
use super::*;
use crate::algebra::*;
use crate::solver::sampled::SampledOperator;
use crate::solver::SupportedConeT;

// ---------------
// Data type for default problem presolver
// ---------------

#[derive(Debug, Default)]
pub(crate) struct PresolverRowReductionIndex {
    // vector of length = original RHS.   Entries are false
    // for those rows that should be eliminated before solve
    pub keep_logical: Vec<bool>,
    // Non-diagonal PSD splits in cone order, each with its component sizes.
    psd_splits: Vec<(usize, Vec<usize>)>,
    // Only interleaved components require a reduced-to-original row map.
    row_order: Vec<usize>,
}

#[derive(Debug)]
struct FreeEquality<T> {
    row: usize,
    column: usize,
    pivot: T,
    rhs: T,
    rest: Vec<(usize, T)>,
}

/// Presolver data for the standard solver implementation

#[derive(Debug)]
pub(crate) struct Presolver<T> {
    // original cones of the problem
    pub(crate) _init_cones: Vec<SupportedConeT>,

    // Original-row map for exact equality, infinite NN and SOC tail reductions
    pub(crate) reduce_map: Option<PresolverRowReductionIndex>,

    // Second-order cones whose constant tail coordinates were merged
    pub(crate) soc_tails: Vec<SocTail<T>>,

    // Variables fixed by their only (singleton) row; `keep_columns` is set
    // when any were removed, and `objective_offset` is their `Σ q_j x_j`.
    pub(crate) fixed: Vec<FixedColumn<T>>,
    free: Vec<FreeEquality<T>>,
    // Start of the projected suffix of free and the original input to audit.
    pub(crate) projection: Option<(usize, Box<UnscaledInput<T>>)>,
    pub(crate) keep_columns: Option<Vec<bool>>,
    pub(crate) objective_offset: T,

    // size of original and reduced RHS, respectively
    pub(crate) mfull: usize,
    pub(crate) mreduced: usize,

    // inf bound that was taken from the module level
    // and should be applied throughout.   Held here so
    // that any subsequent change to the module's state
    // won't mess up our solver mid-solve
    pub(crate) infbound: f64,
}

impl<T> Presolver<T>
where
    T: FloatT,
{
    /// create a new presolver object
    pub(crate) fn new(
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT],
        sampled: Option<&SampledOperator<T>>,
    ) -> Self {
        let infbound = crate::get_infinity();

        // make copy of cones to protect from user interference
        let init_cones = cones.to_vec();
        let mfull = b.len();

        let (mut reduce_map, mut mreduced) =
            make_reduction_map(A, cones, b, infbound.as_T(), sampled.is_none());
        let soc_tails = soc_constant_tails(A, b, cones);
        if !soc_tails.is_empty() {
            let keep = &mut reduce_map
                .get_or_insert_with(|| PresolverRowReductionIndex {
                    keep_logical: vec![true; mfull],
                    ..Default::default()
                })
                .keep_logical;
            for tail in &soc_tails {
                for &row in &tail.rows {
                    if Some(row) != tail.carrier {
                        keep[row] = false;
                        mreduced -= 1;
                    }
                }
            }
        }
        let fixed = singleton_columns(
            P,
            q,
            A,
            &reduced_rhs(b, &soc_tails),
            cones,
            &soc_tails,
            reduce_map.as_ref().map(|map| &map.keep_logical[..]),
            sampled,
        );
        let mut keep_columns = None;
        let mut objective_offset = T::zero();
        if !fixed.is_empty() {
            let keep = &mut reduce_map
                .get_or_insert_with(|| PresolverRowReductionIndex {
                    keep_logical: vec![true; mfull],
                    ..Default::default()
                })
                .keep_logical;
            let columns = keep_columns.get_or_insert_with(|| vec![true; A.n]);
            for f in &fixed {
                keep[f.row] = false;
                columns[f.column] = false;
                mreduced -= 1;
            }
            objective_offset = T::dot_fma(fixed.iter().map(|f| (&q[f.column], &f.x)));
        }

        let mut out = Self {
            free: Vec::new(),
            projection: None,
            _init_cones: init_cones,
            reduce_map,
            soc_tails,
            fixed,
            keep_columns,
            objective_offset,
            mfull,
            mreduced,
            infbound,
        };
        if P.nnz() == 0 && sampled.is_none() {
            out.peel_free_equalities(A, b, q);
        }
        if let Some(map) = &mut out.reduce_map {
            map.row_order.retain(|&i| map.keep_logical[i]);
            debug_assert!(map.row_order.is_empty() || map.row_order.len() == out.mreduced);
        }
        out
    }

    // In the absence of quadratic costs, a cost-free variable in one equality
    // can absorb its entire RHS. Peel without substitution or fill. Its dual
    // row is zero by stationarity, and any newly empty column can be zero.
    fn peel_free_equalities(&mut self, A: &CscMatrix<T>, b: &[T], q: &[T]) {
        if !self
            ._init_cones
            .iter()
            .any(|c| matches!(c, SupportedConeT::ZeroConeT(_)))
        {
            return;
        }
        let mut eq = vec![usize::MAX; A.m];
        let (mut start, mut nr) = (0, 0);
        for c in &self._init_cones {
            let end = start + c.nvars();
            if matches!(c, SupportedConeT::ZeroConeT(_)) {
                for i in start..end {
                    if self.reduce_map.as_ref().is_none_or(|m| m.keep_logical[i]) {
                        eq[i] = nr;
                        nr += 1;
                    }
                }
            }
            start = end;
        }

        // As in peel_owned_columns, XOR tracks the sole remaining entry at
        // degree one. Count non-equality entries too: they must never pivot.
        let mut degree = vec![0usize; A.n];
        let mut owner = vec![0usize; A.n];
        let mut pending = Vec::new();
        for j in 0..A.n {
            if q[j] != T::zero() {
                continue;
            }
            for k in A.colptr[j]..A.colptr[j + 1] {
                if A.nzval[k] != T::zero() {
                    degree[j] += 1;
                    owner[j] ^= k;
                }
            }
            if degree[j] == 1 && eq[A.rowval[owner[j]]] != usize::MAX {
                pending.push(j);
            }
        }
        if pending.is_empty() {
            return;
        }
        let mut rows = vec![Vec::new(); nr];
        let mut largest = vec![T::zero(); nr];
        for j in 0..A.n {
            for k in A.colptr[j]..A.colptr[j + 1] {
                let r = eq[A.rowval[k]];
                if r != usize::MAX && A.nzval[k] != T::zero() {
                    rows[r].push((j, k));
                    largest[r] = largest[r].max(A.nzval[k].abs());
                }
            }
        }
        while let Some(column) = pending.pop() {
            if degree[column] != 1 {
                continue;
            }
            let p = owner[column];
            let i = A.rowval[p];
            let r = eq[i];
            let pivot = A.nzval[p];
            // Avoid amplifying weak coefficients when lifting the primal.
            if r == usize::MAX
                || pivot.abs() < T::from_f64(0.25).unwrap() * largest[r]
                || !(b[i] / pivot).is_finite()
            {
                continue;
            }
            let mut rest = Vec::with_capacity(rows[r].len() - 1);
            let kept = self.keep_columns.get_or_insert_with(|| vec![true; A.n]);
            for &(j, k) in &rows[r] {
                if j != column {
                    rest.push((j, A.nzval[k]));
                }
                if q[j] != T::zero() {
                    continue;
                }
                degree[j] -= 1;
                owner[j] ^= k;
                match degree[j] {
                    0 => kept[j] = false,
                    1 => pending.push(j),
                    _ => {}
                }
            }
            self.free.push(FreeEquality {
                row: i,
                column,
                pivot,
                rhs: b[i],
                rest,
            });
            self.reduce_map
                .get_or_insert_with(|| PresolverRowReductionIndex {
                    keep_logical: vec![true; A.m],
                    ..Default::default()
                })
                .keep_logical[i] = false;
            self.mreduced -= 1;
        }
        // Do not turn a previously updatable problem into a presolved
        // one. This pass only continues an existing free-column reduction.
        // Retaining the original input for an independent audit must also
        // be cheap compared with a dense primal triangle.
        if self.free.is_empty()
            || !self.fixed.is_empty()
            || (A.nnz() as u128 + A.n as u128 + A.m as u128) * 16 > (A.n as u128).pow(2)
            || !self._init_cones.iter().all(|c| {
                matches!(
                    c,
                    SupportedConeT::ZeroConeT(_) | SupportedConeT::PSDTriangleConeT(_)
                )
            })
        {
            return;
        }
        let keep = &mut self.reduce_map.as_mut().unwrap().keep_logical;
        let columns = self.keep_columns.as_mut().unwrap();

        // A pivot belongs to just one live equality. Its column can be
        // substituted without fill in any other equality or a second pass.
        let live = |i: usize| eq[i] != usize::MAX && keep[i];
        owner.fill(0);
        for i in (0..A.m).filter(|&i| live(i)) {
            for &(j, _) in &rows[eq[i]] {
                owner[j] += 1;
            }
        }
        let mut choices = Vec::new();
        for i in (0..A.m).filter(|&i| live(i) && b[i] == T::zero()) {
            let row = &rows[eq[i]];
            let min_pivot = largest[eq[i]] * T::from_f64(0.25).unwrap();
            if let Some(&(j, k)) = row
                .iter()
                .filter(|&&(j, k)| {
                    owner[j] == 1
                        && q[j] == T::zero()
                        && degree[j] > 1
                        && A.nzval[k].abs() >= min_pivot
                        && A.nzval[k].recip().is_finite()
                })
                .min_by_key(|&&(j, _)| degree[j])
            {
                let fill = (degree[j] - 1).saturating_mul(row.len() - 1);
                choices.push((fill, i, j, k));
            }
        }
        // Scaled terms are at most four times the original column.
        let bound = T::from_usize(choices.len() * 4 + 1).unwrap();
        if choices.is_empty() || !(A.nzval.norm_inf() * bound).is_finite() {
            return;
        }
        // Charge the full outer product before any duplicates cancel.
        choices.sort_unstable();
        let first = self.free.len();
        let mut budget = A.nnz() / 4;
        for (fill, i, column, k) in choices {
            if fill > budget {
                break;
            }
            let pivot = A.nzval[k];
            let rest = rows[eq[i]]
                .iter()
                .filter(|&&(j, _)| j != column)
                .map(|&(j, k)| (j, A.nzval[k]))
                .collect();
            budget -= fill;
            self.free.push(FreeEquality {
                row: i,
                column,
                pivot,
                rhs: T::zero(),
                rest,
            });
            columns[column] = false;
            keep[i] = false;
            self.mreduced -= 1;
        }
        if self.free.len() > first {
            self.projection = Some((
                first,
                Box::new(UnscaledInput {
                    A: A.clone(),
                    b: b.to_vec(),
                    q: q.to_vec(),
                    P: CscMatrix::zeros((A.n, A.n)),
                }),
            ));
        }
    }

    /// Recheck peeled equations after reversing the entire elimination chain.
    /// Normalize only by the original right hand side, so a large cancelling
    /// lift cannot hide a loss of feasibility.
    pub(crate) fn lifted_residual(&self, x: &[T]) -> T {
        let mut worst = T::zero();
        for f in &self.free {
            let sum = T::dot_fma(
                f.rest
                    .iter()
                    .map(|(j, a)| (a, &x[*j]))
                    .chain(std::iter::once((&f.pivot, &x[f.column]))),
            );
            let error = (sum - f.rhs).abs() / T::max(T::one(), f.rhs.abs());
            if !error.is_finite() {
                return T::infinity();
            }
            worst = T::max(worst, error);
        }
        worst
    }

    /// true if the presolver has reduced the problem
    pub(crate) fn is_reduced(&self) -> bool {
        self.reduce_map.is_some()
    }
    /// returns number of constraints eliminated
    pub(crate) fn count_reduced(&self) -> usize {
        self.mfull - self.mreduced
    }

    /// Reduced `A`, `b` and cones, plus `P` and `q` when columns were removed.
    #[allow(clippy::type_complexity)]
    pub(crate) fn presolve(
        &self,
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT],
    ) -> (
        CscMatrix<T>,
        Vec<T>,
        Vec<SupportedConeT>,
        Option<(CscMatrix<T>, Vec<T>)>,
    ) {
        let (A_new, b_new) = self.reduce_A_b(A, b);
        let cones_new = self.reduce_cones(cones);
        let objective = self
            .keep_columns
            .as_ref()
            .map(|keep| (select_principal(P, keep), q.select(keep)));

        (A_new, b_new, cones_new, objective)
    }

    fn reduce_A_b(&self, A: &CscMatrix<T>, b: &[T]) -> (CscMatrix<T>, Vec<T>) {
        assert!(self.reduce_map.is_some());
        let map = self.reduce_map.as_ref().unwrap();

        let rhs = reduced_rhs(b, &self.soc_tails);
        let (mut A, b) = if map.row_order.is_empty() {
            (
                A.select_rows(&map.keep_logical),
                rhs.select(&map.keep_logical),
            )
        } else {
            (
                gather_rows(A, map),
                map.row_order.iter().map(|&i| rhs[i]).collect(),
            )
        };
        if let Some(keep) = &self.keep_columns {
            let pivots = self
                .projection
                .as_ref()
                .map_or(&[][..], |(i, _)| &self.free[*i..]);
            A = select_projected(&A, keep, pivots);
        }
        (A, b)
    }

    fn reduce_cones(&self, cones: &[SupportedConeT]) -> Vec<SupportedConeT> {
        assert!(self.reduce_map.is_some());
        let map = self.reduce_map.as_ref().unwrap();

        // assume that we will end up with the same
        // number of cones, despite small possibility
        // that some will be completely eliminated

        let mut cones_new = Vec::with_capacity(cones.len());
        let mut keep_iter = map.keep_logical.iter();
        let mut splits = map.psd_splits.iter().peekable();

        for (index, cone) in cones.iter().enumerate() {
            let numel_cone = cone.nvars();
            let markers = keep_iter.by_ref().take(numel_cone);

            if matches!(
                cone,
                SupportedConeT::NonnegativeConeT(_) | SupportedConeT::ZeroConeT(_)
            ) {
                let nkeep = markers.filter(|&b| *b).count();
                if nkeep > 0 {
                    cones_new.push(if matches!(cone, SupportedConeT::ZeroConeT(_)) {
                        SupportedConeT::ZeroConeT(nkeep)
                    } else {
                        SupportedConeT::NonnegativeConeT(nkeep)
                    });
                }
            } else if let SupportedConeT::PSDTriangleConeT(side) = cone {
                let kept = markers.filter(|&&keep| keep).count();
                if kept == numel_cone {
                    cones_new.push(cone.clone());
                } else if let Some((_, sizes)) = splits.next_if(|(id, _)| *id == index) {
                    for &size in sizes {
                        cones_new.push(if size == 1 {
                            SupportedConeT::NonnegativeConeT(1)
                        } else {
                            SupportedConeT::PSDTriangleConeT(size)
                        });
                    }
                } else {
                    // All components are singletons.
                    debug_assert_eq!(kept, *side);
                    cones_new.push(SupportedConeT::NonnegativeConeT(kept));
                }
            } else if matches!(cone, SupportedConeT::SecondOrderConeT(_)) {
                cones_new.push(SupportedConeT::SecondOrderConeT(
                    markers.filter(|&b| *b).count(),
                ));
            } else {
                //NB: take() is lazy, so must consume this block
                //to force keep_iter to advance to the next cone

                // this clippy lint is a false positive
                #[allow(unknown_lints)] // suppress error in old versions
                #[allow(clippy::double_ended_iterator_last)]
                markers.last(); // skip this cone
                cones_new.push(cone.clone());
            }
        }

        // A fully constant SOC tail leaves a one-row cone, i.e. an orthant row.
        SupportedConeT::new_collapsed(&cones_new, false)
    }

    pub(crate) fn reverse_presolve(
        &self,
        solution: &mut DefaultSolution<T>,
        variables: &DefaultVariables<T>,
    ) {
        // Certificates have no constant part: tail slacks are -A x = 0, and
        // fixed columns and their rows carry zero certificate entries.
        let certificate = solution.status.is_infeasible();
        match &self.keep_columns {
            None => {
                solution.x.copy_from(&variables.x);
            }
            Some(keep) => {
                let mut reduced = variables.x.iter();
                for (x, &kept) in solution.x.iter_mut().zip(keep) {
                    *x = if kept {
                        *reduced.next().unwrap()
                    } else {
                        T::zero()
                    };
                }
                for f in &self.fixed {
                    solution.x[f.column] = if certificate { T::zero() } else { f.x };
                }
                for f in self.free.iter().rev() {
                    let rhs = if certificate { T::zero() } else { f.rhs };
                    let sum = T::dot_fma(f.rest.iter().map(|(j, a)| (a, &solution.x[*j])));
                    solution.x[f.column] = (rhs - sum) / f.pivot;
                }
            }
        }

        let map = self.reduce_map.as_ref().unwrap();
        let mut ctr = 0;

        let zero_rows = self._init_cones.iter().flat_map(|c| {
            // Cross-component slacks and multipliers lift to exact zeros,
            // including infeasibility certificates.
            std::iter::repeat_n(
                matches!(
                    c,
                    SupportedConeT::ZeroConeT(_) | SupportedConeT::PSDTriangleConeT(_)
                ),
                c.nvars(),
            )
        });
        for ((idx, &keep), zero) in map.keep_logical.iter().enumerate().zip(zero_rows) {
            if keep {
                let idx = map.row_order.get(ctr).copied().unwrap_or(idx);
                solution.s[idx] = variables.s[ctr];
                solution.z[idx] = variables.z[ctr];
                ctr += 1;
            } else {
                solution.s[idx] = if zero {
                    T::zero()
                } else {
                    self.infbound.as_T()
                };
                solution.z[idx] = T::zero();
            }
        }
        if let Some((first, input)) = &self.projection {
            // Stationarity for a cost-free pivot fixes its equality
            // multiplier. All other discarded equality multipliers are zero.
            let A = &input.A;
            for f in &self.free[*first..] {
                let range = A.colptr[f.column]..A.colptr[f.column + 1];
                let sum = T::dot_fma(range.map(|k| (&A.nzval[k], &solution.z[A.rowval[k]])));
                solution.z[f.row] = -sum / f.pivot;
            }
        }
        for f in &self.fixed {
            solution.s[f.row] = T::zero();
            solution.z[f.row] = if certificate { T::zero() } else { f.z };
        }
        for tail in &self.soc_tails {
            let scale = |v: T| {
                if tail.norm == T::zero() {
                    T::zero()
                } else {
                    v / tail.norm
                }
            };
            match tail.carrier {
                // (s1, s_V, ν) and (z1, z_V, ζ) lift to s_C = s_ν·b_C/ν and
                // z_C = ζ·b_C/ν: same cone norms, inner products and bᵀz.
                Some(row) => {
                    let (s, z) = (solution.s[row], solution.z[row]);
                    for (&r, &v) in tail.rows.iter().zip(&tail.values) {
                        solution.s[r] = s * scale(v);
                        solution.z[r] = z * scale(v);
                    }
                }
                // Orthant row s1 - ν >= 0 with multiplier z1 lifts to
                // s = (s1, b_C) and z = z1·(1, -b_C/ν) on the cone boundary.
                None => {
                    let z = solution.z[tail.head];
                    if !certificate {
                        solution.s[tail.head] += tail.norm;
                    }
                    for (&r, &v) in tail.rows.iter().zip(&tail.values) {
                        solution.s[r] = if certificate { T::zero() } else { v };
                        solution.z[r] = -z * scale(v);
                    }
                }
            }
        }
    }
}

/// Coordinates `C` of a second-order cone tail whose rows of `A` are all zero
/// have constant slacks `b_C`, so `(s1, s_V, s_C) ∈ K` iff `(s1, s_V, ν) ∈ K`
/// with `ν = ‖b_C‖`. One carrier row keeps `ν` (none when `ν = 0`); with no
/// variable tail left the cone is the orthant row `s1 - ν >= 0`.
#[derive(Debug)]
pub(crate) struct SocTail<T> {
    head: usize,
    rows: Vec<usize>,
    values: Vec<T>,
    norm: T,
    carrier: Option<usize>,
    orthant: bool,
}

/// `b` after the SOC tail reductions (carrier `ν`, orthant head `b1 - ν`).
fn reduced_rhs<T: FloatT>(b: &[T], tails: &[SocTail<T>]) -> Vec<T> {
    let mut b = b.to_vec();
    for tail in tails {
        match tail.carrier {
            Some(row) => b[row] = tail.norm,
            None => b[tail.head] -= tail.norm,
        }
    }
    b
}

/// A variable `x_j` without quadratic terms whose only retained nonzero
/// `a = A_ij` lies in a single-entry orthant or equality row `i` is fixed at
/// `x_j = b_i/a`, with multiplier `z_i = -q_j/a` (dual row `q_j + a z_i = 0`)
/// and `s_i = 0`. An orthant row needs `z_i >= 0`; otherwise the column is
/// left to the solver. Row and column leave; `q_j x_j` is an objective constant.
#[derive(Debug)]
pub(crate) struct FixedColumn<T> {
    column: usize,
    row: usize,
    x: T,
    z: T,
}

fn singleton_columns<T: FloatT>(
    P: &CscMatrix<T>,
    q: &[T],
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT],
    tails: &[SocTail<T>],
    keep: Option<&[bool]>,
    sampled: Option<&SampledOperator<T>>,
) -> Vec<FixedColumn<T>> {
    const ORTHANT: u8 = 1;
    const EQUALITY: u8 = 2;
    let mut kind = vec![0u8; b.len()];
    let mut start = 0;
    for cone in cones {
        let dim = cone.nvars();
        let k = match cone {
            SupportedConeT::NonnegativeConeT(_) => ORTHANT,
            SupportedConeT::ZeroConeT(_) => EQUALITY,
            _ => 0,
        };
        kind[start..start + dim].fill(k);
        start += dim;
    }
    for tail in tails.iter().filter(|t| t.orthant) {
        kind[tail.head] = ORTHANT;
    }
    if !kind.iter().any(|&k| k != 0) {
        return Vec::new();
    }
    let mut excluded = vec![false; A.n];
    for j in 0..P.n {
        for k in P.colptr[j]..P.colptr[j + 1] {
            if P.nzval[k] != T::zero() {
                excluded[j] = true;
                excluded[P.rowval[k]] = true;
            }
        }
    }
    // Canonical primitives stay contiguous, including zero-weight samples.
    if let Some(operator) = sampled {
        for block in operator.blocks() {
            excluded[block.column_start..block.column_start + block.column_count()].fill(true);
        }
    }
    if excluded.iter().all(|&e| e) {
        return Vec::new();
    }
    let kept = |r: usize| keep.is_none_or(|k| k[r]);
    let mut row_count = vec![0u32; b.len()];
    for (&r, &v) in A.rowval.iter().zip(&A.nzval) {
        if v != T::zero() && kept(r) {
            row_count[r] = row_count[r].saturating_add(1);
        }
    }
    let mut fixed = Vec::new();
    for column in 0..A.n {
        if excluded[column] {
            continue;
        }
        let mut entries = (A.colptr[column]..A.colptr[column + 1])
            .filter(|&k| A.nzval[k] != T::zero() && kept(A.rowval[k]));
        let (Some(k), None) = (entries.next(), entries.next()) else {
            continue;
        };
        let (row, a) = (A.rowval[k], A.nzval[k]);
        if row_count[row] != 1 || kind[row] == 0 {
            continue;
        }
        let (x, z) = (b[row] / a, -q[column] / a);
        if !x.is_finite() || !z.is_finite() || (kind[row] == ORTHANT && z < T::zero()) {
            continue;
        }
        fixed.push(FixedColumn { column, row, x, z });
    }
    fixed
}

/// Gather interleaved rows into sorted CSC without sorting or rounding values.
/// Index the original entries by row, then fill each column in new row order.
fn gather_rows<T: FloatT>(A: &CscMatrix<T>, map: &PresolverRowReductionIndex) -> CscMatrix<T> {
    let mut ptr = vec![0usize; A.m + 1];
    for &r in &A.rowval {
        ptr[r] += 1;
    }
    for i in 1..=A.m {
        ptr[i] += ptr[i - 1];
    }
    let mut entries = vec![(0, 0); A.nnz()];
    let mut colptr = vec![0; A.n + 1];
    let mut nnz = 0;
    for j in 0..A.n {
        colptr[j + 1] = nnz;
        for p in A.colptr[j]..A.colptr[j + 1] {
            let r = A.rowval[p];
            ptr[r] -= 1;
            entries[ptr[r]] = (j, p);
            nnz += usize::from(map.keep_logical[r]);
        }
    }
    let mut rows = vec![0; nnz];
    let mut values = vec![T::zero(); nnz];
    for (i, &r) in map.row_order.iter().enumerate() {
        for &(j, p) in &entries[ptr[r]..ptr[r + 1]] {
            let next = &mut colptr[j + 1];
            rows[*next] = i;
            values[*next] = A.nzval[p];
            *next += 1;
        }
    }
    CscMatrix::new(map.row_order.len(), A.n, colptr, rows, values)
}

pub(super) fn select_columns<T: FloatT>(A: &CscMatrix<T>, keep: &[bool]) -> CscMatrix<T> {
    select_projected(A, keep, &[])
}

// For every retained column j, subtract the sparse pivot columns times
// a_ij / a_ip. Rows have already been reduced, so only PSD entries remain.
fn select_projected<T: FloatT>(
    A: &CscMatrix<T>,
    keep: &[bool],
    pivots: &[FreeEquality<T>],
) -> CscMatrix<T> {
    let mut terms = Vec::new();
    if !pivots.is_empty() {
        terms.resize_with(A.n, Vec::new);
        for f in pivots {
            for &(j, coefficient) in &f.rest {
                terms[j].push((f.column, -coefficient / f.pivot));
            }
        }
    }
    let mut column = Vec::new();
    let mut colptr = vec![0];
    let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
    for (j, _) in keep.iter().enumerate().filter(|(_, &k)| k) {
        let span = A.colptr[j]..A.colptr[j + 1];
        if terms.is_empty() || terms[j].is_empty() {
            rowval.extend_from_slice(&A.rowval[span.clone()]);
            nzval.extend_from_slice(&A.nzval[span]);
        } else {
            column.clear();
            column.extend(span.map(|k| (A.rowval[k], A.nzval[k])));
            for &(p, weight) in &terms[j] {
                let range = A.colptr[p]..A.colptr[p + 1];
                column.extend(range.map(|k| (A.rowval[k], weight * A.nzval[k])));
            }
            column.sort_by_key(|&(i, _)| i);
            for run in column.chunk_by(|a, b| a.0 == b.0) {
                let value = run.iter().fold(T::zero(), |s, &(_, v)| s + v);
                if value != T::zero() {
                    rowval.push(run[0].0);
                    nzval.push(value);
                }
            }
        }
        colptr.push(rowval.len());
    }
    CscMatrix::new(A.m, colptr.len() - 1, colptr, rowval, nzval)
}

/// Principal submatrix of `P` on the retained columns; removed columns have
/// no nonzero entries.
fn select_principal<T: FloatT>(P: &CscMatrix<T>, keep: &[bool]) -> CscMatrix<T> {
    let keep = keep.to_vec();
    select_columns(P, &keep).select_rows(&keep)
}

fn soc_constant_tails<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT],
) -> Vec<SocTail<T>> {
    if !cones
        .iter()
        .any(|c| matches!(c, SupportedConeT::SecondOrderConeT(d) if *d > 1))
    {
        return Vec::new();
    }
    let mut used = vec![false; b.len()];
    for (&row, &value) in A.rowval.iter().zip(&A.nzval) {
        used[row] |= value != T::zero();
    }
    let mut tails = Vec::new();
    let mut start = 0;
    for cone in cones {
        let dim = cone.nvars();
        if let SupportedConeT::SecondOrderConeT(d) = cone {
            if *d > 1 {
                let rows: Vec<usize> = (start + 1..start + dim).filter(|&r| !used[r]).collect();
                let values: Vec<T> = rows.iter().map(|&r| b[r]).collect();
                let norm = values.norm();
                let orthant = rows.len() == dim - 1;
                // A single constant coordinate is already merged.
                if !rows.is_empty() && (orthant || rows.len() > 1) {
                    let carrier = (!orthant && norm != T::zero()).then_some(rows[0]);
                    tails.push(SocTail {
                        head: start,
                        rows,
                        values,
                        norm,
                        carrier,
                        orthant,
                    });
                }
            }
        }
        start += dim;
    }
    tails
}

fn root(parent: &mut [usize], mut v: usize) -> usize {
    while parent[v] != v {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    v
}

fn make_reduction_map<T>(
    A: &CscMatrix<T>,
    cones: &[SupportedConeT],
    b: &[T],
    infbound: T,
    explicit_psd: bool,
) -> (Option<PresolverRowReductionIndex>, usize)
where
    T: FloatT,
{
    //assume we keep everything initially
    let mut keep_logical = vec![true; b.len()];
    let mut mreduced = b.len();

    let mut row_order = Vec::new();
    let mut psd_splits = Vec::new();
    if explicit_psd
        && cones
            .iter()
            .any(|c| matches!(c, SupportedConeT::PSDTriangleConeT(n) if *n > 1))
    {
        let mut occupied = vec![false; b.len()];
        for &i in &A.rowval {
            occupied[i] = true;
        }
        let mut start = 0;
        let mut parent = Vec::new();
        for (id, cone) in cones.iter().enumerate() {
            let first = start;
            start += cone.nvars();
            let SupportedConeT::PSDTriangleConeT(n) = *cone else {
                continue;
            };
            if n < 2 {
                continue;
            }
            // Connect i,j for any stored A entry (even a zero) or exactly
            // nonzero RHS. No cross-component entry can depend on x.
            let row = |i: usize, j: usize| first + j * (j + 1) / 2 + i;
            parent.clear();
            parent.extend(0..n);
            let mut count = n;
            'scan: for j in 1..n {
                for i in 0..j {
                    let k = row(i, j);
                    if !occupied[k] && b[k] == T::zero() {
                        continue;
                    }
                    let a = root(&mut parent, i);
                    let c = root(&mut parent, j);
                    if a != c {
                        parent[a.max(c)] = a.min(c);
                        count -= 1;
                        if count == 1 {
                            break 'scan;
                        }
                    }
                }
            }
            if count == 1 {
                continue;
            }
            if count == n {
                for j in 1..n {
                    keep_logical[row(0, j)..row(j, j)].fill(false);
                    mreduced -= j;
                }
                continue;
            }
            // The smallest vertex is the root. Emit components and their
            // vertices in original order, keeping the upper svec orientation.
            let mut groups = vec![Vec::new(); n];
            for i in 0..n {
                groups[root(&mut parent, i)].push(i);
            }
            keep_logical[first..start].fill(false);
            let mut sizes = Vec::with_capacity(count);
            let mut rows = Vec::new();
            for group in groups.iter().filter(|g| !g.is_empty()) {
                sizes.push(group.len());
                for (k, &j) in group.iter().enumerate() {
                    for &i in &group[..=k] {
                        let r = row(i, j);
                        rows.push(r);
                        keep_logical[r] = true;
                    }
                }
            }
            mreduced -= cone.nvars() - rows.len();
            psd_splits.push((id, sizes));
            if !rows.is_sorted() {
                // Use retained slots for now. Compact after every other
                // reduction, including non-PSD rows preceding this block.
                if row_order.is_empty() {
                    row_order.extend(0..b.len());
                }
                for (slot, old) in (first..start).filter(|&i| keep_logical[i]).zip(rows) {
                    row_order[slot] = old;
                }
            }
        }
    }

    // Only input orthant rows use the infinity sentinel.
    let infbound = (T::one() - T::epsilon() * (10.).as_T()) * infbound;

    // we loop through b and remove any entries that are both infinite
    // and in a nonnegative cone

    let mut idx = 0; // index into the b vector

    for cone in cones {
        let numel_cone = cone.nvars();

        if matches!(cone, SupportedConeT::NonnegativeConeT(_)) {
            for _ in 0..numel_cone {
                if b[idx] > infbound {
                    keep_logical[idx] = false;
                    mreduced -= 1;
                }
                idx += 1;
            }
        } else {
            // skip this cone
            idx += numel_cone;
        }
    }

    if let Some(redundant) = redundant_equalities(A, b, cones) {
        for row in redundant {
            keep_logical[row] = false;
            mreduced -= 1;
        }
    }

    let outoption = {
        if mreduced < b.len() {
            Some(PresolverRowReductionIndex {
                keep_logical,
                psd_splits,
                row_order,
            })
        } else {
            None
        }
    };

    (outoption, mreduced)
}

// Prove dependence over exact input values, including RHS. Retained rows are
// unchanged, so zero multipliers restore a valid dual in original coordinates.
// Elimination is bounded by an operation budget (modular proof and
// limb-weighted rational fallback separately) and the per-coefficient size
// guard (`Exact::bounded`); past either, no row is removed.
const MODULAR_BUDGET: usize = 400_000_000;
const RATIONAL_BUDGET: usize = 40_000_000;
/// Rational updates are charged in GMP limbs, `limbs(factor)·limbs(value) +
/// limbs(entry)` (a division `limbs(factor)·limbs(value)`), since products and
/// gcds grow with operand size; the budget above counts updates of one-limb
/// numerators and denominators, which cost this many. Counting updates let
/// LP_brandy's fill grow to 24 limbs per update and run 23 ms (80 of 220
/// rows, then out of budget) against 3.3 ms for its iterations.
const SMALL_UPDATE_LIMBS: usize = 6;
/// Elimination updates allowed per unit of one IPM iteration's estimated
/// work (stored coefficients and rows of `A`, plus `p^3` per PSD block for
/// its scaling). The proof is an optional reduction: this keeps it within a
/// few iterations' cost. The fixed budgets above let it run 1.4-3.3 s on
/// SOCP_sched_50_50 (2526 equality rows) against 0.11 s for the whole solve
/// without presolve, while the large Float64 SDP gains from the 1317 rows it
/// removes in 1.2 s of a 45-125 s solve.
const WORK_PER_UNIT: usize = 4;
/// Dense minor updates per sparse modular update of the same time. d6n640q
/// (640 dense equality rows, Apple M4): 0.49 ns per dense update against
/// 37 ns per sparse update plus 13 ns to build its rows. The work budget
/// stopped the minor 0.02 s in; the sparse pass then ran 2.2 s and ran out.
const DENSE_PER_SPARSE_UPDATE: usize = 64;

fn redundant_equalities<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT],
) -> Option<Vec<usize>> {
    let timer = crate::receipt::start();
    let result = redundant_equalities_impl(A, b, cones);
    crate::receipt::finish("presolve_rank", timer);
    result
}

fn redundant_equalities_impl<T: FloatT>(
    A: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT],
) -> Option<Vec<usize>> {
    use sdpx_arithmetic::Exact;
    use std::collections::BTreeMap;
    let mut ids = Vec::new();
    let mut start = 0;
    for cone in cones {
        if matches!(cone, SupportedConeT::ZeroConeT(_)) {
            ids.extend(start..start + cone.nvars());
        }
        start += cone.nvars();
    }
    if ids.is_empty() {
        return None;
    }
    let mut lookup = vec![usize::MAX; b.len()];
    for (i, &r) in ids.iter().enumerate() {
        lookup[r] = i;
    }
    let ids = peel_owned_columns(A, b, &ids, &lookup)?;
    if ids.is_empty() {
        return Some(Vec::new());
    }
    lookup.fill(usize::MAX);
    for (i, &r) in ids.iter().enumerate() {
        lookup[r] = i;
    }
    let psd_work = cones
        .iter()
        .map(|c| match c {
            SupportedConeT::PSDTriangleConeT(p) => p.saturating_pow(3),
            _ => 0,
        })
        .fold(0usize, usize::saturating_add);
    let work = (A.nnz() + b.len())
        .saturating_add(psd_work)
        .saturating_mul(WORK_PER_UNIT);
    if short_equalities_full_rank(A, b, &ids, &lookup, work) {
        return Some(Vec::new());
    }
    // A full row rank image proves that no exact row can be removed. A
    // singular image proves nothing: only then build the rational rows.
    // Rows of `[A b]` by ascending column (b is column A.n).
    let mut images: Vec<Vec<(usize, u64)>> = vec![Vec::new(); ids.len()];
    for c in 0..A.n {
        for k in A.colptr[c]..A.colptr[c + 1] {
            let i = lookup[A.rowval[k]];
            if i != usize::MAX {
                let value = A.nzval[k].mersenne31()?;
                if value != 0 {
                    images[i].push((c, u64::from(value)));
                }
            }
        }
    }
    for (i, &r) in ids.iter().enumerate() {
        let value = b[r].mersenne31()?;
        if value != 0 {
            images[i].push((A.n, u64::from(value)));
        }
    }
    match modular_full_row_rank(images, A.n + 1, work.min(MODULAR_BUDGET)) {
        Some(true) => return Some(Vec::new()),
        // Out of budget: the costlier rational pass would not finish either.
        None => return None,
        Some(false) => {}
    }
    let mut rows: Vec<BTreeMap<usize, Exact>> = (0..ids.len()).map(|_| BTreeMap::new()).collect();
    for (i, &r) in ids.iter().enumerate() {
        if b[r] != T::zero() {
            rows[i].insert(A.n, b[r].exact()?);
        }
    }
    for c in 0..A.n {
        for k in A.colptr[c]..A.colptr[c + 1] {
            let i = lookup[A.rowval[k]];
            if i != usize::MAX && A.nzval[k] != T::zero() {
                rows[i].insert(c, A.nzval[k].exact()?);
            }
        }
    }
    let mut basis: BTreeMap<usize, BTreeMap<usize, Exact>> = BTreeMap::new();
    let mut redundant = Vec::new();
    let mut budget = work.min(RATIONAL_BUDGET).saturating_mul(SMALL_UPDATE_LIMBS);
    for (id, mut row) in ids.into_iter().zip(rows) {
        loop {
            let Some((&pivot, value)) = row.first_key_value() else {
                redundant.push(id);
                break;
            };
            let factor = value.clone();
            let limbs = factor.limbs();
            if let Some(previous) = basis.get(&pivot) {
                for (&c, value) in previous {
                    let entry = row.entry(c).or_default();
                    budget = budget.checked_sub(limbs * value.limbs() + entry.limbs())?;
                    entry.subtract_product(&factor, value);
                    if !entry.bounded() {
                        return None;
                    }
                    if entry.is_zero() {
                        row.remove(&c);
                    }
                }
            } else {
                for value in row.values_mut() {
                    budget = budget.checked_sub(limbs * value.limbs())?;
                    value.divide(&factor);
                    if !value.bounded() {
                        return None;
                    }
                }
                basis.insert(pivot, row);
                break;
            }
        }
    }
    Some(redundant)
}

/// Equality rows left after peeling every row that alone uses some column of
/// `[A b]`: such a row has a zero multiplier in every dependence, so it is
/// independent and each remaining row is redundant exactly when it was
/// before. LP equality systems usually peel completely (full rank in
/// O(nnz)). `None` on a non-finite coefficient, as the proofs below.
fn peel_owned_columns<T: FloatT>(
    a: &CscMatrix<T>,
    b: &[T],
    ids: &[usize],
    lookup: &[usize],
) -> Option<Vec<usize>> {
    // Row-wise pattern of the equality rows (column a.n is b), with each
    // column's count of live rows and the XOR of their indices: at count
    // one, the XOR is the owning row.
    let (m, n) = (ids.len(), a.n);
    let (mut count, mut owner) = (vec![0u32; n + 1], vec![0usize; n + 1]);
    let (mut start, mut entries) = (vec![0usize; m + 1], Vec::new());
    let mut finite = true;
    let mut add = |i: usize, c: usize, v: &T| {
        finite &= v.is_finite();
        entries.push((i, c));
        start[i + 1] += 1;
        count[c] += 1;
        owner[c] ^= i;
    };
    for c in 0..n {
        for k in a.colptr[c]..a.colptr[c + 1] {
            let i = lookup[a.rowval[k]];
            if i != usize::MAX && a.nzval[k] != T::zero() {
                add(i, c, &a.nzval[k]);
            }
        }
    }
    for (i, &r) in ids.iter().enumerate() {
        if b[r] != T::zero() {
            add(i, n, &b[r]);
        }
    }
    if !finite {
        return None;
    }
    for i in 0..m {
        start[i + 1] += start[i];
    }
    let mut cols = vec![0usize; entries.len()];
    let mut fill = start.clone();
    for &(i, c) in &entries {
        cols[fill[i]] = c;
        fill[i] += 1;
    }
    let mut live = vec![true; m];
    let mut owned: Vec<usize> = (0..=n).filter(|&c| count[c] == 1).collect();
    while let Some(c) = owned.pop() {
        if count[c] != 1 {
            continue;
        }
        let i = owner[c];
        live[i] = false;
        for &c in &cols[start[i]..start[i + 1]] {
            count[c] -= 1;
            owner[c] ^= i;
            if count[c] == 1 {
                owned.push(c);
            }
        }
    }
    let core = ids.iter().zip(live).filter_map(|(&r, l)| l.then_some(r));
    Some(core.collect())
}

// A nonsingular minor over F_(2^31 - 1) proves independence over the exact
// input field. For a short, wide equality system, build that minor a column
// at a time and stop at full rank, before allocating rational rows for every
// coefficient. Bound dense workspace; all inconclusive cases keep the sparse
// modular/rational path below, including genuine dependencies.
fn short_equalities_full_rank<T: FloatT>(
    a: &CscMatrix<T>,
    b: &[T],
    ids: &[usize],
    lookup: &[usize],
    work: usize,
) -> bool {
    // The dense basis takes m² words (4 MiB at the limit); larger systems use
    // the sparse modular elimination below.
    let m = ids.len();
    if m == 0 || m > 1024 || a.n < m {
        return false;
    }
    // A full minor takes about m³/2 modular updates; past twice that (a
    // dependent system), defer to the sparse modular/rational path unchanged.
    // The dense modular minor is cheap per update: keep its 16M floor (SOCP
    // nb_L2_bessel proves its 123 rows in 5.6 ms) and give larger systems
    // the time of the sparse modular pass that would follow.
    let sparse = work
        .min(MODULAR_BUDGET)
        .saturating_mul(DENSE_PER_SPARSE_UPDATE);
    let mut budget = (2 * m * m * m).max(16_000_000).min(sparse.max(16_000_000));
    // Any nonsingular minor is a proof, so visit the columns in a fixed
    // stride order: blocks of columns sharing a row pattern are then sampled
    // early instead of exhausting the budget one block at a time.
    let mut stride = ((a.n as f64 * 0.618_033_988_7) as usize).max(1);
    while gcd(stride, a.n) != 1 {
        stride += 1;
    }
    // Echelon row `pivot` lives at basis[pivot * m..][pivot..]; its earlier
    // entries are zero and never read.
    let mut basis = vec![0u32; m * m];
    let mut have = vec![false; m];
    let mut column = vec![0u32; m];
    let mut rank = 0;
    for step in 0..=a.n {
        let c = if step == a.n {
            a.n
        } else {
            (step as u128 * stride as u128 % a.n as u128) as usize
        };
        column.fill(0);
        if c == a.n {
            for (i, &r) in ids.iter().enumerate() {
                let Some(value) = b[r].mersenne31() else {
                    return false;
                };
                column[i] = value;
            }
        } else {
            for k in a.colptr[c]..a.colptr[c + 1] {
                let i = lookup[a.rowval[k]];
                if i != usize::MAX {
                    let Some(value) = a.nzval[k].mersenne31() else {
                        return false;
                    };
                    column[i] = value;
                }
            }
        }
        for pivot in 0..m {
            let factor = column[pivot];
            if factor == 0 {
                continue;
            }
            let Some(rest) = budget.checked_sub(m - pivot) else {
                return false;
            };
            budget = rest;
            let row = &mut basis[pivot * m + pivot..(pivot + 1) * m];
            if have[pivot] {
                for (value, &previous) in column[pivot..].iter_mut().zip(row.iter()) {
                    *value = sub_mersenne31(*value, mul_mersenne31(factor, previous));
                }
            } else {
                let inverse = inverse_mersenne31(u64::from(factor)) as u32;
                for (value, slot) in column[pivot..].iter_mut().zip(row.iter_mut()) {
                    *value = mul_mersenne31(*value, inverse);
                    *slot = *value;
                }
                have[pivot] = true;
                rank += 1;
                break;
            }
        }
        if rank == m {
            return true;
        }
    }
    false
}

/// `a·b mod (2^31 - 1)` for canonical `a, b`: two folds of `2^31 ≡ 1`
/// instead of a division (the dense minor's inner loop).
#[inline(always)]
fn mul_mersenne31(a: u32, b: u32) -> u32 {
    const P: u64 = (1 << 31) - 1;
    let t = u64::from(a) * u64::from(b);
    let t = (t & P) + (t >> 31);
    let t = ((t & P) + (t >> 31)) as u32;
    if t >= P as u32 {
        t - P as u32
    } else {
        t
    }
}

/// `a - b mod (2^31 - 1)` for canonical `a, b`.
#[inline(always)]
fn sub_mersenne31(a: u32, b: u32) -> u32 {
    const P: u32 = (1 << 31) - 1;
    let d = a + P - b;
    if d >= P {
        d - P
    } else {
        d
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn inverse_mersenne31(value: u64) -> u64 {
    const P: u64 = (1 << 31) - 1;
    let (mut power, mut exponent, mut inverse) = (value, P - 2, 1u64);
    while exponent != 0 {
        if exponent & 1 != 0 {
            inverse = inverse * power % P;
        }
        power = power * power % P;
        exponent >>= 1;
    }
    inverse
}

/// `Some(full rank)` over F_(2^31 - 1), or `None` when the budget runs out.
/// Rows are sorted by column, all columns below `ncols`.
fn modular_full_row_rank(
    rows: Vec<Vec<(usize, u64)>>,
    ncols: usize,
    budget: usize,
) -> Option<bool> {
    const P: u64 = (1 << 31) - 1;
    let mut basis: Vec<Vec<(usize, u64)>> = vec![Vec::new(); ncols];
    let mut budget = budget;
    let mut merged = Vec::new();
    for mut row in rows {
        loop {
            let Some(&(pivot, factor)) = row.first() else {
                return Some(false);
            };
            let previous = &basis[pivot];
            if !previous.is_empty() {
                budget = budget.checked_sub(row.len() + previous.len())?;
                // row -= factor·previous, dropping the entries that cancel.
                merged.clear();
                let (mut i, mut j) = (0, 0);
                while i < row.len() || j < previous.len() {
                    let (ci, cj) = (
                        row.get(i).map_or(usize::MAX, |e| e.0),
                        previous.get(j).map_or(usize::MAX, |e| e.0),
                    );
                    if ci < cj {
                        merged.push(row[i]);
                        i += 1;
                        continue;
                    }
                    let entry = if ci == cj {
                        i += 1;
                        row[i - 1].1
                    } else {
                        0
                    };
                    let entry = (entry + P - factor * previous[j].1 % P) % P;
                    if entry != 0 {
                        merged.push((cj, entry));
                    }
                    j += 1;
                }
                std::mem::swap(&mut row, &mut merged);
            } else {
                budget = budget.checked_sub(row.len())?;
                let inverse = inverse_mersenne31(factor);
                for (_, value) in row.iter_mut() {
                    *value = *value * inverse % P;
                }
                basis[pivot] = row;
                break;
            }
        }
    }
    Some(true)
}

#[cfg(test)]
mod exact_tests {
    use super::*;
    #[test]
    fn modular_budget_counts_long_row_merges() {
        let rows = vec![vec![(0, 1)], (0..100).map(|j| (j, 1)).collect()];
        assert_eq!(modular_full_row_rank(rows, 100, 32), None);
    }

    fn check<T: FloatT>() {
        let one = T::one();
        let two = one + one;
        let zero = T::zero();
        // Last row differs below f64 resolution in MPFR; it must be retained.
        let delta = T::epsilon();
        let a = CscMatrix::new(
            5,
            2,
            vec![0, 4, 7],
            vec![0, 1, 2, 4, 0, 1, 4],
            vec![one, two, one, one, one, two, one + delta],
        );
        let b = vec![two, two + two, zero, zero, two];
        let cones = vec![SupportedConeT::ZeroConeT(5)];
        assert_eq!(redundant_equalities(&a, &b, &cones).unwrap(), vec![1, 3]);
        let mut inconsistent = b.clone();
        inconsistent[1] += delta * two * two * two;
        assert!(!redundant_equalities(&a, &inconsistent, &cones)
            .unwrap()
            .contains(&1));
    }
    fn peeled_chain<T: FloatT>() {
        // Rows 0..31 form a singleton cascade; the separate two-row component
        // has one exact dependence. A nonzero RHS alone must not peel a row.
        let n = 34;
        let mut i = Vec::new();
        let mut j = Vec::new();
        let mut v = Vec::new();
        for r in 0..32 {
            i.push(r);
            j.push(r);
            v.push(T::one());
            if r > 0 {
                i.push(r);
                j.push(r - 1);
                v.push(T::one());
            }
        }
        for r in 32..34 {
            for c in 32..34 {
                i.push(r);
                j.push(c);
                v.push(T::one());
            }
        }
        let a = CscMatrix::new_from_triplets(n, n, i, j, v);
        let mut b = vec![T::one(); n];
        let cones = [SupportedConeT::ZeroConeT(n)];
        assert_eq!(redundant_equalities(&a, &b, &cones).unwrap(), vec![33]);
        b[33] += T::one();
        assert!(redundant_equalities(&a, &b, &cones).unwrap().is_empty());
    }
    #[test]
    fn singleton_cascade_f64() {
        peeled_chain::<f64>();
    }
    #[test]
    fn singleton_cascade_256() {
        peeled_chain::<sdpx_arithmetic::Bits256>();
    }
    #[test]
    fn singleton_cascade_512() {
        peeled_chain::<sdpx_arithmetic::Bits512>();
    }
    #[test]
    fn exact_rows_f64() {
        check::<f64>();
    }
    #[test]
    fn exact_rows_256() {
        check::<sdpx_arithmetic::Bits256>();
    }
    #[test]
    fn exact_rows_512() {
        check::<sdpx_arithmetic::Bits512>();
    }
}

#[cfg(test)]
mod reduction_tests {
    use super::*;
    use crate::solver::{IPSolver, SolverStatus};
    use SupportedConeT::*;

    fn t<T: FloatT>(v: f64) -> T {
        T::from_f64(v).unwrap()
    }

    fn solve<T: FloatT>(
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT],
        presolve: bool,
    ) -> DefaultSolver<T> {
        let settings = DefaultSettings {
            verbose: false,
            presolve_enable: presolve,
            ..DefaultSettings::default()
        };
        let mut solver = DefaultSolver::new(P, q, A, b, cones, settings).unwrap();
        solver.solve();
        solver
    }

    fn free_chain<T: FloatT>() {
        // Minimize x0 >= 1. Relations x0+2x1=5, x1-x2=3, x2+x3+x4=7
        // expose three free pivots in reverse order. The last row is a bound.
        let zero = T::zero();
        let one = T::one();
        let a = CscMatrix::new(
            4,
            5,
            vec![0, 2, 4, 6, 7, 8],
            vec![0, 3, 0, 1, 1, 2, 2, 2],
            vec![one, -one, t(2.), one, -one, one, one, one],
        );
        let b = [t(5.), t(3.), t(7.), -one];
        let q = [one, zero, zero, zero, zero];
        let p = CscMatrix::zeros((5, 5));
        let cones = [ZeroConeT(3), NonnegativeConeT(1)];
        let s = solve(&p, &q, &a, &b, &cones, true);
        assert_eq!(s.solution.status, SolverStatus::Solved);
        assert_eq!((s.data.n, s.data.m), (1, 1));
        let x = &s.solution.x;
        let tol = t::<T>(1e-8);
        assert!((x[0] - one).abs() < tol);
        assert!((x[0] + t::<T>(2.) * x[1] - b[0]).abs() < tol);
        assert!((x[1] - x[2] - b[1]).abs() < tol);
        assert!((x[2] + x[3] + x[4] - b[2]).abs() < tol);
        assert_eq!(s.solution.z[..3], [zero; 3]);
        let pre = s.data.presolver.as_ref().unwrap();
        assert!(pre.lifted_residual(x) < tol);
        let mut bad = x.clone();
        bad[3] += one;
        assert!(pre.lifted_residual(&bad) > tol);
        bad[3] = T::infinity();
        assert!(!pre.lifted_residual(&bad).is_finite());

        // For a dual-infeasibility direction the RHS of a lifted row is zero.
        let presolver = Presolver::new(
            &CscMatrix::zeros((2, 2)),
            &[-one, zero],
            &CscMatrix::new(2, 2, vec![0, 2, 3], vec![0, 1, 0], vec![one, -one, one]),
            &[t(5.), zero],
            &[ZeroConeT(1), NonnegativeConeT(1)],
            None,
        );
        let mut reduced = DefaultVariables::new(1, 1);
        reduced.x[0] = one;
        reduced.s[0] = one;
        let mut ray = DefaultSolution::new(2, 2);
        ray.status = SolverStatus::DualInfeasible;
        presolver.reverse_presolve(&mut ray, &reduced);
        assert_eq!(ray.x, [one, -one]);
        assert_eq!(ray.s, [zero, one]);
        assert_eq!(ray.z, [zero, zero]);
    }

    #[test]
    fn sparse_equality_projection_lifts_both_sides() {
        fn check<T: FloatT>() {
            // Peel x0 + x1 = 3, then substitute x1 = x3 - 2x2 in the
            // PSD block. Its (0,0) coefficient for x2 must cancel.
            let n = 128;
            let (zero, one) = (T::zero(), T::one());
            let mut colptr = vec![0, 1, 5, 8, 11];
            colptr.extend(12..n + 8);
            let mut rows = vec![0, 0, 1, 2, 3, 1, 2, 4, 1, 3, 4];
            rows.resize(n + 7, 4);
            let mut values = vec![
                one,
                one,
                one,
                one,
                t(3.),
                t(2.),
                t(2.),
                one,
                -one,
                -one,
                one,
            ];
            values.resize(n + 7, one);
            let a = CscMatrix::new(5, n, colptr, rows, values);
            let p = CscMatrix::zeros((n, n));
            let mut q = vec![t::<T>(-2.); n];
            q[..3].copy_from_slice(&[zero, zero, t(-5.)]);
            let mut b = [t(3.), zero, t(4.), t(2.), t(5.)];
            let cones = [ZeroConeT(2), PSDTriangleConeT(2)];
            let pre = Presolver::new(&p, &q, &a, &b, &cones, None);
            let (first, raw) = pre.projection.as_ref().unwrap();
            assert_eq!((*first, pre.free.len()), (1, 2));
            let (mat, rhs, _, _) = pre.presolve(&p, &q, &a, &b, &cones);
            assert_eq!((mat.m, mat.n), (3, n - 2));
            assert_eq!(rhs, b[2..]);
            assert_eq!(mat.colptr[..3], [0, 2, 5]);
            assert_eq!(mat.rowval[..5], [1, 2, 0, 1, 2]);
            assert_eq!(mat.nzval[..5], [t(-6.), one, one, t(2.), one]);

            let mut reduced = DefaultVariables::new(n - 2, 3);
            reduced.x[..2].copy_from_slice(&[one, t(4.)]);
            reduced.z.copy_from_slice(&[one, t(-0.5), t(2.)]);
            let mut point = DefaultSolution::new(n, 5);
            point.status = SolverStatus::Solved;
            pre.reverse_presolve(&mut point, &reduced);
            assert_eq!(point.x[..4], [one, t(2.), one, t(4.)]);
            assert_eq!(point.z, [zero, t(0.5), one, t(-0.5), t(2.)]);
            let mut info = DefaultInfo::new();
            assert!(raw.measure_point(&point.x, &point.s, &point.z, &mut info));
            assert_eq!((info.res_primal, info.res_dual), (zero, zero));
            assert_eq!((info.cost_primal, info.cost_dual), (t(-13.), t(-13.)));
            point.z[1] = zero;
            raw.measure_point(&point.x, &point.s, &point.z, &mut info);
            assert!(info.res_dual > zero);
            point.status = SolverStatus::DualInfeasible;
            pre.reverse_presolve(&mut point, &reduced);
            assert_eq!(point.x[0], t(-2.));

            // Neither a nonzero RHS nor a costed pivot is eligible.
            b[1] = one;
            assert!(Presolver::new(&p, &q, &a, &b, &cones, None)
                .projection
                .is_none());
            b[1] = zero;
            q[1] = one;
            assert!(Presolver::new(&p, &q, &a, &b, &cones, None)
                .projection
                .is_none());
        }
        check::<f64>();
        check::<sdpx_arithmetic::Bits256>();
    }

    #[test]
    fn free_equality_lifting() {
        free_chain::<f64>();
        free_chain::<sdpx_arithmetic::Bits256>();
    }

    #[test]
    fn diagonal_psd_reduction_lifts_and_respects_structure() {
        let a = CscMatrix::new(3, 1, vec![0, 2], vec![0, 2], vec![1., -1.]);
        let p = CscMatrix::<f64>::zeros((1, 1));
        let cones = [PSDTriangleConeT(2)];
        let b = [1., 0., 1.];
        let result = solve(&p, &[1.], &a, &b, &cones, true);
        assert_eq!(result.solution.status, SolverStatus::Solved);
        assert_eq!(result.data.m, 2);
        assert_eq!(result.solution.s[1], 0.);
        assert_eq!(result.solution.z[1], 0.);
        assert!((result.solution.x[0] + 1.).abs() < result.settings.tol_feas);
        assert!(!result.is_data_update_allowed());
        let mut full = solve(&p, &[1.], &a, &b, &cones, false);
        assert_eq!(full.data.m, 3);
        assert!(full.is_data_update_allowed());
        assert_eq!(full.solution.status, SolverStatus::Solved);
        full.set_restart_checkpoint(result.snapshot_checkpoint().unwrap());
        assert!(full.check_restart().is_err());
        let infeasible = solve(&p, &[1.], &a, &[-1., 0., -1.], &cones, true);
        assert_eq!(infeasible.solution.status, SolverStatus::PrimalInfeasible);
        assert_eq!(infeasible.solution.s[1], 0.);
        assert_eq!(infeasible.solution.z[1], 0.);
        let explicit = CscMatrix::new(3, 1, vec![0, 3], vec![0, 1, 2], vec![1., 0., -1.]);
        let tiny = [1., f64::MIN_POSITIVE, 1.];
        for (mat, rhs, enabled) in [(&a, &b, false), (&a, &tiny, true), (&explicit, &b, true)] {
            assert!(make_reduction_map(mat, &cones, rhs, 1e20, enabled)
                .0
                .is_none());
        }
    }

    #[test]
    fn diagonal_psd_reduction_is_local_and_does_not_cap_finite_diagonals() {
        let a = CscMatrix::new(7, 1, vec![0, 2], vec![0, 5], vec![1., 1.]);
        let p = CscMatrix::<f64>::zeros((1, 1));
        let cones = [
            PSDTriangleConeT(2),
            NonnegativeConeT(1),
            PSDTriangleConeT(2),
        ];
        let large = 2. * crate::get_infinity();
        let b = [large, 0., 1., 2., 1., 0., 1.];
        let data = DefaultProblemData::new(&p, &[1.], &a, &b, &cones, &DefaultSettings::default());
        // The neighboring orthant can merge. The second PSD has a structural off-diagonal.
        assert_eq!(data.b, [large, 1., 2., 1., 0., 1.]);
        assert!(matches!(
            data.cones.as_slice(),
            [NonnegativeConeT(3), PSDTriangleConeT(2)]
        ));
    }

    #[test]
    fn interleaved_psd_gathers_sorted_columns_after_other_reductions() {
        let cones = [
            NonnegativeConeT(1),
            PSDTriangleConeT(4),
            NonnegativeConeT(1),
        ];
        let p = CscMatrix::<f64>::zeros((2, 2));
        let a = CscMatrix::new(
            12,
            2,
            vec![0, 6, 10],
            vec![0, 1, 3, 4, 8, 11, 3, 6, 8, 10],
            vec![9., 1., 2., 3., 4., 5., 6., 7., 8., 9.],
        );
        let mut b = [
            crate::get_infinity(),
            1.,
            0.,
            2.,
            3.,
            0.,
            4.,
            0.,
            5.,
            0.,
            6.,
            7.,
        ];
        let ps = Presolver::new(&p, &[1., 1.], &a, &b, &cones, None);
        let (ar, br, cr, _) = ps.presolve(&p, &[1., 1.], &a, &b, &cones);
        assert!(ar.check_format().is_ok());
        assert_eq!(ar.colptr, [0, 5, 9]);
        assert_eq!(ar.rowval, [0, 1, 3, 4, 6, 2, 3, 4, 5]);
        assert_eq!(ar.nzval, [1., 3., 2., 4., 5., 7., 6., 8., 9.]);
        assert_eq!(br, [1., 3., 4., 2., 5., 6., 7.]);
        assert!(matches!(
            cr.as_slice(),
            [
                PSDTriangleConeT(2),
                PSDTriangleConeT(2),
                NonnegativeConeT(1)
            ]
        ));
        // A tiny constant joins the two components. Sampled operators must
        // never be inferred from the explicit part of their matrix.
        b[0] = 1.;
        assert!(make_reduction_map(&a, &cones, &b, 1e20, false).0.is_none());
        b[2] = f64::MIN_POSITIVE;
        assert!(make_reduction_map(&a, &cones, &b, 1e20, true).0.is_none());
    }

    #[test]
    fn interleaved_psd_lifts_points_and_certificates() {
        // Two nontrivial components use the same variable. The first binds
        // at x = 1. Check primal and dual equations on the original rows.
        let cones = [PSDTriangleConeT(4)];
        let p = CscMatrix::<f64>::zeros((1, 1));
        let a = CscMatrix::new(10, 1, vec![0, 2], vec![3, 7], vec![2f64.sqrt(), 1.]);
        let mut b = [1., 0., 2., 0., 0., 1., 0., 0., 0., 2.];
        for infeasible in [false, true] {
            if infeasible {
                b[0] = -1.;
            }
            let solver = solve(&p, &[-1.], &a, &b, &cones, true);
            let sol = &solver.solution;
            let tol = solver.settings.tol_feas;
            assert_eq!(solver.data.m, 6);
            assert!(!solver.is_data_update_allowed());
            for j in [1, 4, 6, 8] {
                assert_eq!((sol.s[j], sol.z[j]), (0., 0.));
            }
            let atz = a.nzval[0] * sol.z[3] + sol.z[7];
            if infeasible {
                assert_eq!(sol.status, SolverStatus::PrimalInfeasible);
                assert!(atz.abs() < tol);
                assert!(b.iter().zip(&sol.z).map(|(x, z)| x * z).sum::<f64>() < 0.);
            } else {
                assert_eq!(sol.status, SolverStatus::Solved);
                assert!((sol.x[0] - 1.).abs() < tol);
                assert!((atz - 1.).abs() < tol);
                let mut ax_s = sol.s.clone();
                a.gemv(&mut ax_s, &sol.x, 1., 1.);
                assert!(ax_s.iter().zip(b).all(|(v, b)| (v - b).abs() < tol));
            }
        }
    }

    fn soc_gap<T: FloatT>(v: &[T]) -> T {
        v[0] - v[1..].norm()
    }

    // x0: SOC (2x0 - 1, 3, 4), an orthant row fixing x0 = 3; x1, x2: SOC
    // (x1 + 10, x2, 1, 2) whose constants merge into √5; x2 >= 1 in a row
    // singleton of a coupled column; x3: equality singleton 2x3 = 4.
    fn mixed<T: FloatT>() {
        let A = CscMatrix::new(
            9,
            4,
            vec![0, 1, 2, 4, 5],
            vec![0, 3, 4, 7, 8],
            vec![t(-2.), t(-1.), t(-1.), t(-1.), t(2.)],
        );
        let b: Vec<T> = [-1., 3., 4., 10., 0., 1., 2., -1., 4.].map(t).to_vec();
        let q: Vec<T> = [1., 1., 1., -1.].map(t).to_vec();
        let P = CscMatrix::new(4, 4, vec![0, 0, 1, 1, 1], vec![1], vec![t(1.)]);
        let cones = [
            SecondOrderConeT(3),
            SecondOrderConeT(4),
            NonnegativeConeT(1),
            ZeroConeT(1),
        ];
        let reduced = solve(&P, &q, &A, &b, &cones, true);
        let full = solve(&P, &q, &A, &b, &cones, false);
        let presolver = reduced.data.presolver.as_ref().unwrap();
        assert_eq!(presolver.fixed.len(), 2);
        assert_eq!(presolver.soc_tails.len(), 2);
        assert_eq!((reduced.data.n, reduced.data.m), (2, 4));
        for s in [&reduced, &full] {
            assert_eq!(s.solution.status, SolverStatus::Solved);
        }
        let (r, f) = (&reduced.solution, &full.solution);
        let tol = t::<T>(1e-6);
        assert!((r.obj_val - f.obj_val).abs() < tol);
        assert_eq!(r.x[0], t(3.));
        assert_eq!(r.x[3], t(2.));
        for (a, b) in r.x.iter().zip(&f.x) {
            assert!((*a - *b).abs() < tol);
        }
        // Original-coordinate KKT conditions of the lifted point.
        let mut res = b.clone();
        A.gemv(&mut res, &r.x, -T::one(), T::one());
        for (v, s) in res.iter().zip(&r.s) {
            assert!((*v - *s).abs() < tol);
        }
        let mut dual = q.clone();
        P.sym(MatrixTriangle::Triu)
            .symv(&mut dual, &r.x, T::one(), T::one());
        A.t().gemv(&mut dual, &r.z, T::one(), T::one());
        assert!(dual.norm_inf() < tol);
        for range in [0..3, 3..7] {
            assert!(soc_gap(&r.s[range.clone()]) > -tol);
            assert!(soc_gap(&r.z[range.clone()]) > -tol);
        }
        assert!(r.s.dot(&r.z).abs() < tol);
        assert!(r.z[7] >= T::zero() && r.s[7] >= T::zero());
        assert!((-b.dot(&r.z) - xpx_half(&P, &r.x) - r.obj_val).abs() < tol);
    }

    fn xpx_half<T: FloatT>(P: &CscMatrix<T>, x: &[T]) -> T {
        let mut px = vec![T::zero(); x.len()];
        P.sym(MatrixTriangle::Triu)
            .symv(&mut px, x, T::one(), T::zero());
        px.dot(x) / t(2.)
    }

    #[test]
    fn mixed_f64() {
        mixed::<f64>();
    }

    #[test]
    fn mixed_256() {
        mixed::<sdpx_arithmetic::Bits256>();
    }

    // (x0, 3, 4) in SOC with x0 <= 2: the orthant row x0 >= 5 conflicts,
    // and the lifted certificate must be one for the original cones.
    #[test]
    fn infeasible_certificate_lifts() {
        let A = CscMatrix::new(4, 1, vec![0, 2], vec![0, 3], vec![-1., 1.]);
        let b = vec![0., 3., 4., 2.];
        let cones = [SecondOrderConeT(3), NonnegativeConeT(1)];
        let s = solve(&CscMatrix::zeros((1, 1)), &[0.], &A, &b, &cones, true);
        assert_eq!(s.solution.status, SolverStatus::PrimalInfeasible);
        let z = &s.solution.z;
        let mut atz = vec![0f64];
        A.t().gemv(&mut atz, z, 1., 0.);
        assert!(atz[0].abs() < 1e-8 && b.dot(z) < 0.);
        assert!(soc_gap(&z[0..3]) > -1e-8 && z[3] >= 0.);
    }

    // min -x with x >= 0 needs z = -1 < 0: the column stays and the solver
    // reports the unbounded problem.
    #[test]
    fn inadmissible_multiplier_is_not_fixed() {
        let A = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![-1.]);
        let s = solve(
            &CscMatrix::zeros((1, 1)),
            &[-1.],
            &A,
            &[0.],
            &[NonnegativeConeT(1)],
            true,
        );
        assert!(s.data.presolver.is_none());
        assert_eq!(s.solution.status, SolverStatus::DualInfeasible);
    }
}
