//! Condensed-vs-augmented form selection, memory budgeting, and sparse Schur pattern.

use super::*;

/// Assembly allowance when the OS exposes no memory allocation.
pub(super) const PARALLEL_ASSEMBLY_FALLBACK_BYTES: usize = 256 << 20;

/// The node allocation is shared by its local MPI ranks. Process resource
/// limits apply to this rank alone, including finite limits below the fallback.
pub(crate) fn effective_memory_bytes() -> Option<u64> {
    match crate::mpi::World::get() {
        Some(w) => w.plan_memory,
        None => crate::solver::core::rank_memory_bytes(1),
    }
}

/// Assembly buffer allowance: one eighth of this rank's effective memory.
/// Cached after the first query; finite limits always override the fallback.
pub(crate) fn parallel_assembly_budget_bytes() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        effective_memory_bytes().map_or(PARALLEL_ASSEMBLY_FALLBACK_BYTES, |b| {
            (b / 8).min(usize::MAX as u64) as usize
        })
    })
}

/// One clique can prove that padding the remaining entries is cheaper
/// than storing the offsets of even that clique. Use the same sixfold
/// allowance as the exact union test, without ever enumerating its pairs.
fn covers_triangle<T>(n: usize, width: usize) -> bool {
    let cells = |d: usize| d as u128 * (d as u128 + 1) / 2;
    let kept = cells(width);
    let slack = cells(n) - kept;
    slack * 6 * std::mem::size_of::<(usize, T)>() as u128
        <= kept * std::mem::size_of::<u32>() as u128
}

#[test]
fn clique_packing_accounts_for_offsets_and_padding() {
    // With f64 CSC, 24 cells of saved offsets pay for six padded entries.
    assert!(covers_triangle::<f64>(1000, 980));
    assert!(!covers_triangle::<f64>(1000, 979));
    assert!(covers_triangle::<f64>(100_000, 100_000));
    assert!(!covers_triangle::<f64>(100_000, 90_000));
}

/// A sparse union must store the row index and value of each covered
/// pair, plus one offset per local PSD pair. Bound its cost without
/// enumerating the pairs. Only pairs involving a newly seen column
/// count towards the bound, so repeated cliques cannot inflate coverage.
/// The caller has already checked that an implicit factor fits the rank.
pub(super) fn implicit_cover(
    n: usize,
    cliques: impl Iterator<Item = impl Iterator<Item = usize>>,
) -> bool {
    let full = triangular_number(n) as u128 * std::mem::size_of::<f64>() as u128;
    let mut seen = vec![false; n];
    let (mut covered, mut offsets) = (0u128, 0u128);
    for columns in cliques {
        let (mut old, mut width) = (0, 0);
        for j in columns {
            old += usize::from(std::mem::replace(&mut seen[j], true));
            width += 1;
        }
        let pairs = triangular_number(width);
        covered += (pairs - triangular_number(old)) as u128;
        offsets += pairs as u128;
        // Pay for all the packed values and a second triangle of factor
        // storage even if the sparse factor itself were free.
        if covered * std::mem::size_of::<(usize, f64)>() as u128 >= full
            && offsets * std::mem::size_of::<u32>() as u128 >= full
        {
            return true;
        }
    }
    false
}

#[test]
fn overlapping_cliques_pay_for_an_implicit_factor() {
    // None of the individual cliques nearly spans the triangle.
    assert!(implicit_cover(
        1000,
        [0..660, 340..1000].into_iter().cycle().take(6)
    ));
    assert!(!implicit_cover(1000, std::iter::repeat_n(0..660, 12)));
    assert!(!implicit_cover(1000, [0..660, 340..1000].into_iter()));
}

/// A full-column PSD block proves the primal triangle is dense. Otherwise
/// build the exact union. Stop after counting if a dense layout saves space.
pub(super) fn sparse_schur_pattern<T: FloatT>(
    P: &CscMatrix<T>,
    blocks: &[Block<T>],
    may_pack: bool,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let n = P.n;
    if blocks.iter().any(|b| match &b.scaling {
        Scaling::Psd(p) => {
            p.columns.len() == n || (may_pack && covers_triangle::<T>(n, p.columns.len()))
        }
        Scaling::OreElim(o) => o.columns.len() == n,
        Scaling::Orthant { rows, .. }
        | Scaling::SocElim { rows, .. }
        | Scaling::Psd2Elim { rows, .. }
        | Scaling::SmallPsdElim { rows, .. } => {
            (0..rows.num_rows()).any(|r| rows.row_len(b.rows.start, r) == n)
        }
        _ => false,
    }) {
        return None;
    }
    // Exact structural union. Each PSD block couples its active columns;
    // each orthant coordinate couples only columns touching that row.
    // Global equality rows do not turn independent primal blocks dense.
    // Every PSD block's column set and every orthant row is a clique; P adds
    // its own lower pattern. Column j gathers rows i <= j of the cliques it
    // belongs to, stamped for dedup and sorted.
    let mut cliques: Vec<Vec<usize>> = Vec::new();
    for block in blocks {
        match &block.scaling {
            Scaling::Psd(p) => cliques.push(p.columns.iter().map(|c| c.index).collect()),
            Scaling::OreElim(o) => cliques.push(o.columns.clone()),
            Scaling::Orthant { rows, .. } => {
                for r in 0..rows.num_rows() {
                    let mut clique = Vec::with_capacity(rows.row_len(block.rows.start, r));
                    rows.for_each(block.rows.start, r, |j, _| clique.push(j));
                    cliques.push(clique);
                }
            }
            Scaling::SocElim { rows, .. }
            | Scaling::Psd2Elim { rows, .. }
            | Scaling::SmallPsdElim { rows, .. } => {
                let mut union: Vec<usize> = Vec::new();
                for r in 0..rows.num_rows() {
                    rows.for_each(block.rows.start, r, |j, _| union.push(j));
                }
                union.sort_unstable();
                union.dedup();
                if union.len() == n {
                    return None;
                }
                cliques.push(union);
            }
            _ => {}
        }
    }
    let mut column_cliques: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (c, clique) in cliques.iter_mut().enumerate() {
        clique.sort_unstable();
        for &j in clique.iter() {
            column_cliques[j].push(c as u32);
        }
    }
    // Two passes: count, then fill an exactly sized `rowval` (the Schur
    // pattern is the largest setup array; no doubling slack at the peak).
    let mut stamp = vec![usize::MAX; n];
    let mut colptr = vec![0; n + 1];
    let mut rowval = Vec::new();
    for fill in [false, true] {
        if fill {
            let dense = triangular_number(n);
            if colptr[n] == dense {
                return None;
            }
            if may_pack && dense - colptr[n] <= dense / 5 {
                // Compare the extra CSC value and row index (plus conservative
                // headroom) with the PSD pair offsets that packing avoids.
                let missing = (dense - colptr[n]) as u128;
                let extra = missing * std::mem::size_of::<(T, usize)>() as u128;
                let offsets: u128 = blocks
                    .iter()
                    .filter_map(|b| match &b.scaling {
                        Scaling::Psd(p) => Some(triangular_number(p.columns.len()) as u128),
                        _ => None,
                    })
                    .sum();
                if extra * 6 <= offsets * std::mem::size_of::<u32>() as u128 {
                    return None;
                }
            }
            assert!(
                colptr
                    .windows(2)
                    .all(|p| u32::try_from((p[1] - p[0]).saturating_sub(1)).is_ok()),
                "sparse Schur column exceeds u32 offsets"
            );
            rowval.reserve_exact(colptr[n]);
            stamp.fill(usize::MAX);
        }
        for j in 0..n {
            let start = rowval.len();
            let mut len = 0;
            let mut add = |i: usize| {
                if stamp[i] != j {
                    stamp[i] = j;
                    len += 1;
                    if fill {
                        rowval.push(i);
                    }
                }
            };
            add(j);
            for p in P.colptr[j]..P.colptr[j + 1] {
                if P.rowval[p] <= j {
                    add(P.rowval[p]);
                }
            }
            for &c in &column_cliques[j] {
                for &i in cliques[c as usize].iter().take_while(|&&i| i <= j) {
                    add(i);
                }
            }
            if fill {
                rowval[start..].sort_unstable();
            } else {
                colptr[j + 1] = colptr[j] + len;
            }
        }
    }
    Some((colptr, rowval))
}

/// Per-block contributions must fit the available byte allowance.
pub(crate) fn parallel_assembly_allowed(
    pool_present: bool,
    contribution_bytes: u128,
    budget_bytes: usize,
) -> bool {
    pool_present && contribution_bytes > 0 && contribution_bytes <= budget_bytes as u128
}

/// Packed values plus one u32 publication-column index per participating column.
pub(super) fn assembly_buffer_bytes<T: FloatT>(blocks: &[Block<T>]) -> u128 {
    blocks
        .iter()
        .map(|block| match &block.scaling {
            Scaling::Psd(p) => {
                triangular_number(p.columns.len()) as u128 * std::mem::size_of::<T>() as u128
                    + p.columns.len() as u128 * std::mem::size_of::<u32>() as u128
            }
            _ => 0,
        })
        .sum()
}

/// Per-iteration flop estimates for a PSD formulation, from block sizes and
/// column counts only (no coefficients, no thread count).
///
/// `blocks` holds `(p, m)` per PSD cone: side `p` and the number of
/// variables whose columns touch the cone. `n` variables, `retained` rows
/// kept in the reduced system, `schur_fill` the structural fraction of the
/// dense Schur upper triangle.
/// - condensed: per cone `m p^3` (the congruences `W A_j W`) plus
///   `m^2 p^2 / 2` (their inner products), then the reduced factor
///   `(n + retained)^3 / 3` scaled by the Schur fill;
/// - augmented: per cone the dense scaling block `P^3 / 3` with
///   `P = p (p + 1) / 2`, plus its coupling `m P^2` to the variables;
/// - scaling: `10 p^3` per cone (eigen/SVD), common to both forms.
pub(crate) fn psd_form_costs(
    blocks: &[(usize, usize)],
    n: usize,
    retained: usize,
    schur_fill: f64,
) -> (f64, f64, f64) {
    let (mut condensed, mut augmented, mut scaling) = (0f64, 0f64, 0f64);
    for &(p, m) in blocks {
        let (p, m) = (p as f64, m as f64);
        let big = p * (p + 1.0) / 2.0;
        condensed += m * p * p * p + m * m * p * p / 2.0;
        augmented += big * big * big / 3.0 + m * big * big;
        scaling += 10.0 * p * p * p;
    }
    let reduced = (n + retained) as f64;
    condensed += reduced * reduced * reduced / 3.0 * schur_fill.clamp(0.0, 1.0);
    (condensed, augmented, scaling)
}

/// Retain a small SOC as a border only when its clique alone costs
/// more than all other primal storage plus a fully dense border.
/// Use the same structural test in selection and assembly.
pub(super) fn schur_degrees<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    cones: &CompositeCone<T>,
) -> (Vec<usize>, Vec<usize>, Option<usize>) {
    let count = cones.len();
    let mut row_owner = vec![usize::MAX; A.m];
    let mut orthant_degrees = Vec::new();
    for (ci, (cone, rows)) in cones.iter().zip(&cones.rng_cones).enumerate() {
        match cone {
            SupportedCone::PSDTriangleCone(_) => row_owner[rows.clone()].fill(ci),
            // Match the union clique of Scaling::SocElim in sparse_schur_pattern.
            SupportedCone::SecondOrderCone(c) if eliminated_soc(c.dim) => {
                row_owner[rows.clone()].fill(ci)
            }
            c if ore_order(c).is_some() => row_owner[rows.clone()].fill(ci),
            SupportedCone::NonnegativeCone(_) => {
                let start = orthant_degrees.len();
                orthant_degrees.resize(start + rows.len(), 0usize);
                for (offset, row) in rows.clone().enumerate() {
                    row_owner[row] = count + start + offset;
                }
            }
            _ => {}
        }
    }
    let mut degrees = vec![0usize; count];
    let mut last_column = vec![usize::MAX; count];
    for col in 0..A.n {
        for p in A.colptr[col]..A.colptr[col + 1] {
            let owner = row_owner[A.rowval[p]];
            if owner == usize::MAX {
                continue;
            } else if owner < count {
                if last_column[owner] != col {
                    degrees[owner] += 1;
                    last_column[owner] = col;
                }
            } else {
                orthant_degrees[owner - count] += 1;
            }
        }
    }
    let mut border = None;
    if A.n >= 256
        && cones
            .iter()
            .any(|c| matches!(c, SupportedCone::PSDTriangleCone(_)))
    {
        let soc = cones
            .iter()
            .enumerate()
            .filter(
                |(_, c)| matches!(c, SupportedCone::SecondOrderCone(s) if eliminated_soc(s.dim)),
            )
            .max_by_key(|(i, _)| degrees[*i]);
        if let Some((i, cone)) = soc {
            let tri = |d: usize| (d as u128) * (d as u128 + 1) / 2;
            let clique = tri(degrees[i]);
            let r = cone.numel() + 2 * usize::from(cone.is_sparse_expandable());
            let other = A.n as u128
                + P.nnz() as u128
                + degrees
                    .iter()
                    .chain(&orthant_degrees)
                    .map(|&d| tri(d))
                    .sum::<u128>()
                - clique;
            if clique > other + A.n as u128 * r as u128 + tri(r) {
                border = Some(i);
                degrees[i] = 0;
            }
        }
    }
    (degrees, orthant_degrees, border)
}

/// For tall LPs a sparse A can still induce a full Schur triangle.
/// Prove the clique by taking the union of the rows touching each column.
/// Limit the scan to small primal systems with enough work per row to
/// amortize the dense solve. No numeric data or trial factor is needed.
fn orthant_clique<T: FloatT>(a: &CscMatrix<T>) -> bool {
    if !(64..=u128::BITS as usize).contains(&a.n)
        || a.nnz() / a.m < 8
        || a.nnz() > u32::MAX as usize
    {
        return false;
    }
    let budget = parallel_assembly_budget_bytes() as u128;
    if (a.n * std::mem::size_of::<T>()) as u128 * a.m as u128 > budget {
        return false;
    }
    let mut rows = vec![0u128; a.m];
    for j in 0..a.n {
        for &i in &a.rowval[a.colptr[j]..a.colptr[j + 1]] {
            rows[i] |= 1u128 << j;
        }
    }
    // Account for the sparse product plan and its sort workspace, even
    // when the alternative fixed-coefficient dense panel would fit.
    let mut terms = 0u128;
    for mask in &rows {
        let d = mask.count_ones() as u128;
        if d == 0 {
            return false;
        }
        terms += d * (d + 1) / 2;
    }
    if 2 * terms * std::mem::size_of::<(usize, u32, u32)>() as u128 > budget {
        return false;
    }
    let full = u128::MAX >> (128 - a.n);
    (0..a.n).all(|j| {
        let mut seen = 0;
        a.rowval[a.colptr[j]..a.colptr[j + 1]].iter().any(|&i| {
            seen |= rows[i];
            seen == full
        })
    })
}

/// Conservative storage selection, independent of numerical coefficients.
pub(super) fn auto_plan<T: FloatT>(
    P: &CscMatrix<T>,
    A: &CscMatrix<T>,
    cones: &CompositeCone<T>,
    settings: &CoreSettings<T>,
) -> (bool, Option<usize>) {
    let mut psd = 0usize;
    let mut ore_elim = 0usize;
    let mut elim_soc = 0usize;
    let mut retained = 0usize;
    let mut retained_aux = 0usize;
    let mut augmented_cells = 0u128;
    let mut factor_cells = 0u128;
    let mut only_psd = true;
    for cone in cones.iter() {
        if let Some(n) = ore_order(cone) {
            only_psd = false;
            ore_elim = ore_elim.saturating_add(cone.numel());
            let m = triangular_number(n) as u128;
            let h = cone.numel() as u128 - m;
            // Two packed blocks of order m and h plus S₀⁻¹.
            augmented_cells += m * (m + 1) / 2 + h * (h + 1) / 2 + h * h;
            continue;
        }
        match cone {
            SupportedCone::PSDTriangleCone(c) => {
                psd = psd.saturating_add(c.numel());
                let p = c.numel() as u128;
                augmented_cells += p * (p + 1) / 2;
                factor_cells += 7 * (c.n as u128).pow(2);
            }
            SupportedCone::NonnegativeCone(_) => {}
            SupportedCone::SecondOrderCone(c) if eliminated_soc(c.dim) => {
                only_psd = false;
                elim_soc = elim_soc.saturating_add(c.numel());
            }
            // Retained ORE / ORE-limit cones sit alike in both forms (−D and N⁻¹A).
            SupportedCone::OpRelEntropyCone(_) | SupportedCone::OpRelEntropyLimitCone(_) => {
                only_psd = false;
            }
            _ => {
                only_psd = false;
                retained = retained.saturating_add(cone.numel());
                // A sparse SOC introduces two auxiliary diagonals.
                if cone.is_sparse_expandable() {
                    retained_aux = retained_aux.saturating_add(match cone {
                        SupportedCone::SecondOrderCone(_) => 2,
                        _ => 0,
                    });
                }
            }
        }
    }
    // Tall orthants, short SOCs, and primal S-matrix all-global SOC3/PSD2
    // blocks (including optional small crossing-symmetry equality borders)
    // use the same reduced primal system with stacked BLAS-3 / RNS-SYRK Gram.
    if P.nnz() == 0
        && A.m >= 512
        && A.m >= 4 * A.n
        && retained <= A.n / 2
        && (1..=2048).contains(&A.n)
    {
        let half = (A.nnz() as u128) * 2 >= (A.m as u128) * (A.n as u128);
        let tall_lp = T::IS_MPFR
            && retained == 0
            && settings.direct_solve_method == "auto"
            && (24..=128).contains(&A.n)
            && A.m >= 8 * A.n
            && cones
                .iter()
                .all(|c| matches!(c, SupportedCone::NonnegativeCone(_)));
        if (elim_soc > 0 && half)
            || (tall_lp && ((T::precision_bits() == 256 && A.n <= 64 && half) || orthant_clique(A)))
        {
            return (true, None);
        }
    }
    // Many 3D SOCs coupled to a compact dense shared column block (e.g. epigraph
    // SOCPs with 1 private variable per SOC3 and optional small equality border):
    // condensed Projected KKT folds the private pivots into the small dense border.
    if T::IS_MPFR
        && P.nnz() == 0
        && elim_soc >= 48
        && retained <= 64
        && A.m >= 2 * A.n
        && A.n >= 32
    {
        let dense_cols = (0..A.n)
            .filter(|&j| (A.colptr[j + 1] - A.colptr[j]) * 4 >= A.m)
            .count();
        let private_cols = A.n - dense_cols;
        if (2..=2048).contains(&dense_cols)
            && private_cols >= dense_cols
            && private_cols * 3 == elim_soc
        {
            return (true, None);
        }
    }
    if A.n == 0 || (psd < 256 && (ore_elim < 30 || A.n > 4096)) {
        return (false, None);
    }
    // Wide types have no static regularization, so with P = 0 and only
    // PSD/orthant rows the x diagonal is zero: an augmented factor must
    // eliminate the coupled cone rows before x, carrying the condensed
    // Schur's fill plus the dense scaling blocks (the negated arrow's dense
    // border), or a generic sparse order meets zero pivots and shifts them
    // (dE3: shifted QDLDL, a 2e-5 first step). 256 bits, condensed against
    // augmented: dE3 first iteration 13 s / 134 s, truss5 0.94 / 1.34 s,
    // same iterations.
    if T::IS_MPFR && only_psd && P.nnz() == 0 {
        return (true, None);
    }

    // Bound the same structural union built by new(): P plus diagonals,
    // each PSD or eliminated SOC's column clique, and each independent NN row's
    // clique. Count stored entries, including zeros. Distinct cone cliques
    // may overlap, so cap their sum by the dense upper-triangular count.
    // This scan is O(nnz(A)+nnz(P)+m); it never builds a dense trial Schur.
    let (degrees, orthant_degrees, border) = schur_degrees(P, A, cones);
    if let Some(i) = border {
        let cone = &cones.iter().as_slice()[i];
        retained += cone.numel();
        retained_aux += 2 * usize::from(cone.is_sparse_expandable());
    }
    let reduced = A.n.saturating_add(retained);
    let n = A.n as u128;
    let dense_upper = n * (n + 1) / 2;
    let mut schur_upper = n;
    for col in 0..P.n {
        for p in P.colptr[col]..P.colptr[col + 1] {
            if P.rowval[p] <= col {
                schur_upper += 1;
            }
        }
    }
    for (ci, cone) in cones.iter().enumerate() {
        if let Some(n) = ore_order(cone) {
            let d = degrees[ci] as u128;
            let m = triangular_number(n) as u128;
            let h = cone.numel() as u128 - m;
            // Dense transformed columns and the leaf clique versus Z,
            // a packed active panel and its Gram.
            augmented_cells += 2 * (m + h) * d + d * (d + 1) / 2;
            factor_cells += (m + 2 * h) * d + d * d;
        }
    }
    for degree in degrees.iter().copied().chain(orthant_degrees) {
        let d = degree as u128;
        schur_upper = (schur_upper + d * (d + 1) / 2).min(dense_upper);
    }
    schur_upper = schur_upper.min(dense_upper);

    // Keep the existing six-copy factor/workspace allowance, now applied to
    // a symmetric structural storage estimate. Charge a fully dense retained
    // border and its factor block, including sparse-cone auxiliary variables.
    // At a dense primal union this reduces to the previous dense estimate.
    // This is a selection estimate, not a guarantee on symbolic factor fill.
    let r = retained as u128 + retained_aux as u128;
    let reduced_cells = 2 * schur_upper - n + 2 * n * r + r * r;
    // A dense augmented PSD scaling can exceed the entire allocation
    // even before factorization. Prefer an admissible packed Schur
    // triangle to the former six-copy estimate in that case.
    if !T::IS_MPFR
        && settings.direct_solve_method == "auto"
        && cones.iter().all(|c| {
            matches!(
                c,
                SupportedCone::PSDTriangleCone(_) | SupportedCone::ZeroCone(_)
            )
        })
        && cones.iter().zip(&degrees).any(|(c, &d)| {
            matches!(c, SupportedCone::PSDTriangleCone(psd) if psd.n > 2)
                && covers_triangle::<T>(A.n, d)
        })
        && effective_memory_bytes().is_some_and(|limit| {
            augmented_cells * std::mem::size_of::<(usize, T)>() as u128 > limit as u128
        })
        && super::super::ldl::may_pack_primal(A.n, retained, A.nnz(), settings.max_threads as usize)
    {
        return (true, None);
    }
    if 6 * reduced_cells + factor_cells >= 3 * augmented_cells {
        return (false, None);
    }
    // Storage allows both: take the cheaper per-iteration flops. This
    // replaces the former `reduced > psd / 4` gate, which sent SDP_qap5 and
    // SDP_qap6 to the augmented form at 2-3x the time.
    let blocks: Vec<_> = cones
        .iter()
        .enumerate()
        .filter_map(|(ci, cone)| match cone {
            SupportedCone::PSDTriangleCone(c) => Some((c.n, degrees[ci])),
            _ => None,
        })
        .collect();
    let fill = schur_upper as f64 / dense_upper.max(1) as f64;
    let (mut condensed, mut augmented, _) = psd_form_costs(&blocks, A.n, reduced - A.n, fill);
    for (ci, cone) in cones.iter().enumerate() {
        if let Some(n) = ore_order(cone) {
            let d = degrees[ci] as f64;
            let m = triangular_number(n) as f64;
            let h = cone.numel() as f64 - m;
            // T congruences, L₀ᵀ B and the Gram versus S₀⁻¹, two leaf
            // factorizations and the border solves and update.
            condensed += 2.0 * d * (n as f64).powi(3) + 0.5 * h * h * d + 0.5 * (m + h) * d * d;
            augmented +=
                (m * m * m + 2.0 * h * h * h) / 3.0 + (m * m + h * h) * d + (m + h) * d * d;
        }
    }
    if crate::receipt::profile_requested() {
        eprintln!("KKT_FORM condensed_flops={condensed:.3e} augmented_flops={augmented:.3e}");
    }
    (condensed <= augmented, border)
}
