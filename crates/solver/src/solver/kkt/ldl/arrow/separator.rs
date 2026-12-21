//! Symbolic arrow selection. Only the large sparse positive components
//! need a quotient graph. No KKT values or dense factors are read here.
use super::{ArrowLDLSolver, CscMatrix, FloatT, Plan};
use crate::solver::kkt::ldl::AmdOrdering;
use std::collections::HashMap;
use std::ops::Range;

fn for_each_coupling_csc(
    n: usize,
    colptr: &[usize],
    rowval: &[usize],
    owner: &[usize],
    mut f: impl FnMut(usize, usize),
) {
    for col in 0..n {
        let col_owner = owner[col];
        for &row in &rowval[colptr[col]..colptr[col + 1]] {
            if row == col {
                continue;
            }
            let row_owner = owner[row];
            if col_owner != NONE && row_owner == NONE {
                f(col_owner, row);
            } else if row_owner != NONE && col_owner == NONE {
                f(row_owner, col);
            }
        }
    }
}

const MIN_COMPONENT: usize = 256;

#[derive(Default, Copy, Clone)]
struct Cost {
    leaves: usize,
    leaf3: u128,
    coupling: u128,
    links: u128,
    cells: u128,
}

impl Cost {
    fn add(&mut self, g: usize, q: usize) {
        let (g, q) = (g as u128, q as u128);
        self.leaves += 1;
        self.leaf3 += g * g * g;
        self.coupling += g * q * (g + q);
        self.links += g * q;
        self.cells += 2 * g * g + 2 * g * q + 8 * g;
    }

    /// Scalar pivots cost O(1), but eliminating k of them against
    /// a dense border takes O(k t²) work in the parallel Gram kernel.
    fn scalar_gram(self, is_mpfr: bool, t: usize) -> bool {
        is_mpfr
            && self.leaf3 == self.leaves as u128
            && super::dense_scalar_panel(self.leaves, t, self.links)
    }

    fn with_panel(mut self, is_mpfr: bool, t: usize) -> Self {
        if self.scalar_gram(is_mpfr, t) {
            // Scalar leaves keep one sparse Y and one padded Gram panel.
            // The Gram kernel visits every row of every border column.
            let slots = self.leaves as u128 * t as u128;
            self.cells += slots - self.links;
            self.coupling = slots * (t as u128 + 1);
        }
        self
    }

    fn work3(self, t: usize) -> u128 {
        self.leaf3 + 3 * self.coupling + (t as u128).pow(3)
    }

    fn cells(self, n: usize, t: usize) -> u128 {
        self.cells + 4 * (t as u128).pow(2) + 8 * n as u128
    }
}

// Closed positive neighborhoods arrive in order from canonical upper CSC.
// Runs keep a dense family in one interval rather than materializing its
// clique twice. HashMap keys compare the entire run list after hashing.
fn append(row: &mut Vec<Range<usize>>, i: usize) {
    if let Some(last) = row.last_mut().filter(|r| r.end == i) {
        last.end += 1;
    } else {
        row.push(i..i + 1);
    }
}

#[derive(Default)]
struct Node {
    ids: Vec<usize>,
    edges: Vec<usize>,
    component: usize,
}

fn twins(
    colptr: &[usize],
    rowval: &[usize],
    group: &[usize],
    component: usize,
    local: &[usize],
    nodes: &mut Vec<Node>,
) {
    let mut rows = vec![Vec::new(); group.len()];
    for (j, &col) in group.iter().enumerate() {
        for &id in &rowval[colptr[col]..colptr[col + 1]] {
            let i = local[id];
            if i != usize::MAX && i != j {
                append(&mut rows[i], j);
                append(&mut rows[j], i);
            }
        }
        // A closed neighborhood includes the vertex even without a stored diagonal.
        append(&mut rows[j], j);
    }
    let first = nodes.len();
    let mut classes = HashMap::new();
    let mut owner = Vec::with_capacity(group.len());
    for (&id, row) in group.iter().zip(&rows) {
        let c = *classes.entry(row.as_slice()).or_insert_with(|| {
            nodes.push(Node {
                component,
                ..Node::default()
            });
            nodes.len() - 1
        });
        nodes[c].ids.push(id);
        owner.push(c);
    }
    // Twins have identical positive neighbors but may touch different
    // equality columns. Only positive edges can use a representative.
    for c in first..nodes.len() {
        let i = local[nodes[c].ids[0]];
        let adj = &mut nodes[c].edges;
        for j in rows[i].iter().cloned().flatten() {
            if owner[j] != c {
                adj.push(owner[j]);
            }
        }
        adj.sort_unstable();
        adj.dedup();
    }
}

/// Actual distinct external ids. In the common [+...+, -...-] order all
/// hits on one column are consecutive within a node. Interleaved signs can
/// revisit a column, so sort and deduplicate only the unordered lists.
fn external(
    n: usize,
    colptr: &[usize],
    rowval: &[usize],
    owner: &[usize],
    count: usize,
) -> Vec<Vec<usize>> {
    let mut columns = vec![Vec::new(); count];
    for_each_coupling_csc(n, colptr, rowval, owner, |v, id| {
        let row = &mut columns[v];
        if row.last() != Some(&id) {
            row.push(id);
        }
    });
    for row in &mut columns {
        if !row.is_sorted() {
            row.sort_unstable();
            row.dedup();
        }
    }
    columns
}

const NONE: usize = usize::MAX;

/// Iterative low-link DFS, also used with one hub absent to expose
/// two-vertex cuts. A child whose subtree cannot reach above its parent
/// separates that subtree. Rank by the weight on opposite sides of the
/// split; promotion cost and actual border unions are evaluated separately.
fn cuts(nodes: &[Node], skip: usize, limit: usize) -> Vec<usize> {
    let n = nodes.len();
    let mut order = vec![NONE; n];
    let mut low = vec![0; n];
    let mut size = vec![0; n];
    let mut stack = Vec::new();
    let mut parts = Vec::new();
    let mut rank = vec![0u128; n];
    let mut clock = 0;
    for root in 0..n {
        if root == skip || order[root] != NONE || nodes[root].edges.is_empty() {
            continue;
        }
        stack.push((root, 0));
        while let Some(&mut (v, ref mut next)) = stack.last_mut() {
            if *next == 0 {
                order[v] = clock;
                low[v] = clock;
                clock += 1;
                size[v] = nodes[v].ids.len();
            }
            if let Some(&w) = nodes[v].edges.get(*next) {
                *next += 1;
                if w == skip {
                    continue;
                }
                if order[w] == NONE {
                    stack.push((w, 0));
                } else {
                    // Including the parent is harmless: equality is a cut.
                    low[v] = low[v].min(order[w]);
                }
            } else {
                stack.pop();
                if let Some(&(parent, _)) = stack.last() {
                    low[parent] = low[parent].min(low[v]);
                    size[parent] += size[v];
                    if low[v] >= order[parent] {
                        parts.push((parent, size[v]));
                    }
                }
            }
        }
        for (p, child) in parts.drain(..) {
            let rest = size[root] - nodes[p].ids.len() - child;
            rank[p] += child as u128 * rest as u128;
        }
    }
    let mut ids: Vec<_> = (0..n).filter(|&v| rank[v] != 0).collect();
    let key = |&v: &usize| (std::cmp::Reverse(rank[v]), nodes[v].ids.len(), v);
    if ids.len() > limit {
        ids.select_nth_unstable_by_key(limit, key);
        ids.truncate(limit);
    }
    ids.sort_unstable_by_key(key);
    ids
}

/// No graph walk per original vertex. At most seven low-link passes and
/// 64 cost passes on the quotient. Preserve degree prefixes for larger cuts,
/// but first consider genuine cuts on their own, without unrelated hubs.
fn proposals(nodes: &[Node], limits: &[usize]) -> Vec<Vec<usize>> {
    let mut hubs = Vec::new();
    for (v, node) in nodes.iter().enumerate() {
        if node.edges.len() >= 2 && node.ids.len() <= limits[node.component] {
            let degree: usize = node.edges.iter().map(|&i| nodes[i].ids.len()).sum();
            hubs.push((std::cmp::Reverse(degree), node.ids.len(), v));
        }
    }
    hubs.sort_unstable();
    let pivots = cuts(nodes, NONE, 12);
    let mut trials: Vec<_> = pivots.iter().map(|&v| vec![v]).collect();
    for &(_, _, v) in hubs.iter().filter(|h| !pivots.contains(&h.2)).take(6) {
        for w in cuts(nodes, v, 3) {
            if nodes[v].component == nodes[w].component && !pivots.contains(&w) {
                trials.push(vec![v, w]);
            }
        }
    }
    for len in 2..=pivots.len() {
        trials.push(pivots[..len].to_vec());
    }
    let mut left = limits.to_vec();
    let mut prefix = Vec::new();
    for (_, weight, v) in hubs {
        let cap = &mut left[nodes[v].component];
        if weight <= *cap {
            *cap -= weight;
            prefix.push(v);
            if prefix.len() > 1 || !pivots.contains(&v) {
                trials.push(prefix.clone());
            }
            if trials.len() == 64 {
                break;
            }
        }
    }
    trials
}

struct Search<'a> {
    nodes: &'a [Node],
    external: &'a [Vec<usize>],
    seen: Vec<usize>,
    stack: Vec<usize>,
}

impl Search<'_> {
    /// Use global ids as stamps, so a negative neighbor counts once across
    /// all twins and a promoted supernode counts exactly its member count.
    fn measure(&mut self, removed: &[bool], labels: &mut [usize]) -> Cost {
        self.seen.fill(NONE);
        labels.fill(NONE);
        let mut cost = Cost::default();
        for v in 0..self.nodes.len() {
            if removed[v] || labels[v] != NONE {
                continue;
            }
            let label = cost.leaves;
            let (mut g, mut q) = (0, 0);
            self.stack.push(v);
            labels[v] = label;
            while let Some(i) = self.stack.pop() {
                g += self.nodes[i].ids.len();
                for &id in &self.external[i] {
                    if self.seen[id] != label {
                        self.seen[id] = label;
                        q += 1;
                    }
                }
                for &j in &self.nodes[i].edges {
                    if removed[j] {
                        let id = self.nodes[j].ids[0];
                        if self.seen[id] != label {
                            self.seen[id] = label;
                            q += self.nodes[j].ids.len();
                        }
                    } else if labels[j] == NONE {
                        labels[j] = label;
                        self.stack.push(j);
                    }
                }
            }
            cost.add(g, q);
        }
        cost
    }
}

fn sparse_component(g: &[usize], entries: &[usize]) -> bool {
    let m = g.len() as u128;
    g.len() >= MIN_COMPONENT
        && 4 * g.iter().map(|&i| entries[i] as u128).sum::<u128>() < m * (m + 1)
}

/// AMD reports divisions and multiply-subtract pairs. Allow up to twice
/// its real arithmetic count for the dense kernels. Cauchy gives a cheap
/// lower bound from the stored off-diagonal entries alone.
fn beats_sparse(
    n: usize,
    nnz: usize,
    work3: u128,
    amd: &mut Option<AmdOrdering>,
    amd_order: &mut dyn FnMut() -> AmdOrdering,
) -> bool {
    let off = nnz.saturating_sub(n) as u128;
    if work3 * n as u128 <= 6 * off * off {
        return true;
    }
    let info = &amd.get_or_insert_with(amd_order).2;
    work3 <= 6 * (info.n_div as u128 + 2 * info.n_mult_subs_ldl as u128)
}

pub(super) fn choose<T: FloatT>(
    k: &CscMatrix<T>,
    groups: Vec<Vec<usize>>,
    trunk: Vec<usize>,
    entries: &[usize],
    ldl_nnz: usize,
    amd: &mut Option<AmdOrdering>,
) -> Option<Plan> {
    let single =
        groups.len() == 1 && ArrowLDLSolver::<T>::dense_leaf(groups[0].len(), entries.iter().sum());
    let mut amd_order = || super::super::amd_order(k);
    let mut fits = |cells: u128, amd: &mut Option<AmdOrdering>| {
        ArrowLDLSolver::<T>::fits(k, cells, ldl_nnz)
            || (T::IS_MPFR
                && ldl_nnz == 0
                && ArrowLDLSolver::<T>::fits(
                    k,
                    cells,
                    amd.get_or_insert_with(|| super::super::amd_order(k)).2.lnz,
                ))
    };
    choose_impl(
        k.n,
        &k.colptr,
        &k.rowval,
        T::IS_MPFR,
        std::mem::size_of::<T>(),
        single,
        groups,
        trunk,
        entries,
        ldl_nnz,
        amd,
        &mut fits,
        &mut amd_order,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn choose_impl(
    k_n: usize,
    k_colptr: &[usize],
    k_rowval: &[usize],
    is_mpfr: bool,
    scalar_bytes: usize,
    single: bool,
    mut groups: Vec<Vec<usize>>,
    mut trunk: Vec<usize>,
    entries: &[usize],
    ldl_nnz: usize,
    amd: &mut Option<AmdOrdering>,
    fits: &mut dyn FnMut(u128, &mut Option<AmdOrdering>) -> bool,
    amd_order: &mut dyn FnMut() -> AmdOrdering,
) -> Option<Plan> {
    let k_nnz = k_rowval.len();
    let t0 = trunk.len();
    let leaf3: u128 = groups.iter().map(|g| (g.len() as u128).pow(3)).sum();
    let search = groups.iter().any(|g| sparse_component(g, entries));
    // Promotion can expose a dense coupling to independent scalar leaves.
    // The leaf cubes alone cannot rule out such cuts before measuring them.
    if groups.is_empty()
        || (groups.len() == 1 && !single && !search)
        || ((t0 as u128).pow(3) > 24 * leaf3
            && !(is_mpfr && (search || leaf3 == groups.len() as u128)))
        || !fits(4 * (t0 as u128).pow(2) + 8 * k_n as u128, amd)
    {
        return None;
    }
    let mut feasible = |cost: Cost,
                        t: usize,
                        amd: &mut Option<AmdOrdering>,
                        amd_order: &mut dyn FnMut() -> AmdOrdering| {
        (cost.leaves >= 2 || single)
            && (is_mpfr || t == 0 || cost.leaf3 > cost.leaves as u128)
            && ((t as u128).pow(3) <= 24 * cost.leaf3
                || (cost.scalar_gram(is_mpfr, t)
                    && (t as u128).pow(3) <= 24 * (cost.leaf3 + cost.coupling)
                    && beats_sparse(k_n, k_nnz, cost.work3(t), amd, amd_order)))
            && fits(cost.cells(k_n, t), amd)
    };
    let mut owner = vec![NONE; k_n];
    let cost = if !search {
        // The usual disconnected or single dense case: keep the original
        // groups. No quotient, graph labeling or groups × border bitmap.
        for (v, group) in groups.iter().enumerate() {
            for &id in group {
                owner[id] = v;
            }
        }
        let mut cost = Cost::default();
        for (group, cols) in
            groups
                .iter()
                .zip(external(k_n, k_colptr, k_rowval, &owner, groups.len()))
        {
            cost.add(group.len(), cols.len());
        }
        let cost = cost.with_panel(is_mpfr, t0);
        if !feasible(cost, t0, amd, amd_order) {
            return None;
        }
        cost
    } else {
        let mut nodes = Vec::with_capacity(groups.len());
        let mut limits = Vec::with_capacity(groups.len());
        for (component, g) in groups.into_iter().enumerate() {
            limits.push(g.len() * 3 / 5);
            if sparse_component(&g, entries) {
                for (i, &id) in g.iter().enumerate() {
                    owner[id] = i;
                }
                twins(k_colptr, k_rowval, &g, component, &owner, &mut nodes);
            } else {
                nodes.push(Node {
                    ids: g,
                    component,
                    edges: Vec::new(),
                });
            }
        }
        for (v, node) in nodes.iter().enumerate() {
            for &id in &node.ids {
                owner[id] = v;
            }
        }
        let external = external(k_n, k_colptr, k_rowval, &owner, nodes.len());
        let mut graph = Search {
            nodes: &nodes,
            external: &external,
            seen: vec![NONE; k_n],
            stack: Vec::new(),
        };
        let mut removed = vec![false; nodes.len()];
        let mut labels = vec![NONE; nodes.len()];
        let base = graph.measure(&removed, &mut labels).with_panel(is_mpfr, t0);
        // An infeasible baseline must never veto a feasible cut.
        let mut best = feasible(base, t0, amd, amd_order).then_some((base, t0));
        let mut best_labels = labels.clone();
        for trial in proposals(&nodes, &limits) {
            let mut t = t0;
            let mut valid = true;
            for &v in &trial {
                let left = &mut limits[nodes[v].component];
                let weight = nodes[v].ids.len();
                if weight > *left {
                    valid = false;
                    break;
                }
                *left -= weight;
                removed[v] = true;
                t += weight;
            }
            if valid {
                let score = graph.measure(&removed, &mut labels).with_panel(is_mpfr, t);
                let work3 = score.work3(t);
                if score.leaves > base.leaves
                    && best.is_none_or(|(c, b)| work3 < c.work3(b))
                    && 5 * work3 < 3 * (k_n as u128).pow(3)
                    && feasible(score, t, amd, amd_order)
                    && beats_sparse(k_n, k_nnz, work3, amd, amd_order)
                {
                    best = Some((score, t));
                    best_labels.copy_from_slice(&labels);
                }
            }
            for v in trial {
                if std::mem::take(&mut removed[v]) {
                    limits[nodes[v].component] += nodes[v].ids.len();
                }
            }
        }
        let (cost, t) = best?;
        groups = vec![Vec::new(); cost.leaves];
        for (id, v) in owner.iter_mut().enumerate() {
            if *v != NONE {
                *v = best_labels[*v];
                if *v == NONE {
                    trunk.push(id);
                } else {
                    groups[*v].push(id);
                }
            }
        }
        // The old component minimum may itself have moved to the trunk.
        groups.sort_unstable_by_key(|g| g[0]);
        trunk.sort_unstable();
        debug_assert_eq!(trunk.len(), t);
        cost
    };
    let t = trunk.len();
    let work3 = cost.work3(t);
    if crate::receipt::profile_requested() {
        let cells = cost.cells(k_n, t);
        let mut sizes: Vec<_> = groups.iter().map(Vec::len).collect();
        sizes.sort_unstable();
        let mut coupling = 0usize;
        for_each_coupling_csc(k_n, k_colptr, k_rowval, &owner, |_, _| coupling += 1);
        eprintln!(
            "GROUP_STATS n={} components={} leaf_min={} leaf_med={} leaf_max={} border={t} pos_border={} coupling_nnz={coupling} dense_mib={:.1} kkt_nnz={} ldl_nnz={ldl_nnz} leaf_work={} border_work={} coupled_work={} total_work={} eligible=true",
            k_n, groups.len(), sizes[0], sizes[sizes.len()/2], sizes[sizes.len()-1], t-t0,
            cells as f64 * scalar_bytes as f64 / 1048576., k_nnz,
            cost.leaf3/3, (t as u128).pow(3)/3, cost.coupling, work3/3
        );
    }
    Some(Plan {
        groups,
        trunk,
        work3,
    })
}

#[cfg(test)]
#[path = "separator_tests.rs"]
mod tests;
