//! Symbolic arrow selection. Only the large sparse positive components
//! need a quotient graph. No KKT values or dense factors are read here.
use super::{for_each_coupling, ArrowLDLSolver, CscMatrix, FloatT, Plan};
use crate::solver::kkt::ldl::AmdOrdering;
use std::collections::HashMap;
use std::ops::Range;

const MIN_COMPONENT: usize = 256;

#[derive(Default, Copy, Clone)]
struct Cost {
    leaves: usize,
    leaf3: u128,
    coupling: u128,
    cells: u128,
}

impl Cost {
    fn add(&mut self, g: usize, q: usize) {
        let (g, q) = (g as u128, q as u128);
        self.leaves += 1;
        self.leaf3 += g * g * g;
        self.coupling += g * q * (g + q);
        self.cells += 2 * g * g + 2 * g * q + 8 * g;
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

fn twins<T: FloatT>(
    k: &CscMatrix<T>,
    group: &[usize],
    component: usize,
    local: &[usize],
    nodes: &mut Vec<Node>,
) {
    let mut rows = vec![Vec::new(); group.len()];
    for (j, &col) in group.iter().enumerate() {
        for &id in &k.rowval[k.colptr[col]..k.colptr[col + 1]] {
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

/// One bit per original negative border column. OR all the members' rows:
/// neither a repeated edge nor two different twins double count a column.
fn masks<T: FloatT>(
    k: &CscMatrix<T>,
    owner: &[usize],
    local: &[usize],
    nodes: usize,
    t: usize,
) -> Vec<u64> {
    let words = t.div_ceil(64);
    let mut masks = vec![0; nodes * words];
    if t != 0 {
        for_each_coupling(k, owner, |v, id| {
            let col = local[id];
            masks[v * words + col / 64] |= 1 << (col % 64);
        });
    }
    masks
}

fn degree(mask: &[u64]) -> usize {
    mask.iter().map(|x| x.count_ones() as usize).sum()
}

pub(super) fn choose<T: FloatT>(
    k: &CscMatrix<T>,
    groups: Vec<Vec<usize>>,
    trunk: Vec<usize>,
    entries: &[usize],
    ldl_nnz: usize,
    amd: &mut Option<AmdOrdering>,
) -> Option<Plan> {
    let t0 = trunk.len();
    let mut leaf3 = 0;
    let mut search = false;
    let mut eligible = Vec::with_capacity(groups.len());
    for g in &groups {
        let m = g.len() as u128;
        leaf3 += m.pow(3);
        let sparse = g.len() >= MIN_COMPONENT
            && 4 * g.iter().map(|&i| entries[i] as u128).sum::<u128>() < m * (m + 1);
        search |= sparse;
        eligible.push(sparse);
    }
    let single =
        groups.len() == 1 && ArrowLDLSolver::<T>::dense_leaf(groups[0].len(), entries.iter().sum());
    // Promotion only increases t and decreases the sum of leaf cubes.
    // Avoid a rectangular allocation on an impossible orientation.
    if groups.is_empty()
        || (groups.len() == 1 && !single && !search)
        || (t0 as u128).pow(3) > 24 * leaf3
        || !ArrowLDLSolver::<T>::fits(k, 4 * (t0 as u128).pow(2) + 8 * k.n as u128, ldl_nnz)
    {
        return None;
    }
    let mut local = vec![usize::MAX; k.n];
    let mut nodes = Vec::with_capacity(groups.len());
    let mut limits = Vec::with_capacity(groups.len());
    for (c, (g, split)) in groups.into_iter().zip(eligible).enumerate() {
        limits.push(g.len() * 3 / 5);
        if split {
            for (i, &id) in g.iter().enumerate() {
                local[id] = i;
            }
            twins(k, &g, c, &local, &mut nodes);
        } else {
            nodes.push(Node {
                ids: g,
                component: c,
                edges: Vec::new(),
            });
        }
    }
    let mut owner = vec![usize::MAX; k.n];
    for (v, node) in nodes.iter().enumerate() {
        for &id in &node.ids {
            owner[id] = v;
        }
    }
    for (i, &id) in trunk.iter().enumerate() {
        local[id] = i;
    }
    let external = masks(k, &owner, &local, nodes.len(), t0);
    let words = t0.div_ceil(64);

    // Label one candidate in quotient space. The promoted neighbors are
    // distinct weighted supernodes. Negative neighbors are original columns.
    let mut stack = Vec::new();
    let mut seen = vec![usize::MAX; nodes.len()];
    let mut cols = vec![0; words];
    let mut measure = |removed: &[bool], labels: &mut [usize]| {
        seen.fill(usize::MAX);
        labels.fill(usize::MAX);
        let mut cost = Cost::default();
        for v in 0..nodes.len() {
            if removed[v] || labels[v] != usize::MAX {
                continue;
            }
            let label = cost.leaves;
            let (mut g, mut q) = (0, 0);
            cols.fill(0);
            stack.push(v);
            labels[v] = label;
            while let Some(i) = stack.pop() {
                g += nodes[i].ids.len();
                for (d, &x) in cols.iter_mut().zip(&external[i * words..(i + 1) * words]) {
                    *d |= x;
                }
                for &j in &nodes[i].edges {
                    if removed[j] {
                        if seen[j] != label {
                            seen[j] = label;
                            q += nodes[j].ids.len();
                        }
                    } else if labels[j] == usize::MAX {
                        labels[j] = label;
                        stack.push(j);
                    }
                }
            }
            cost.add(g, q + degree(&cols));
        }
        cost
    };
    let mut removed = vec![false; nodes.len()];
    let mut labels = vec![usize::MAX; nodes.len()];
    let base = measure(&removed, &mut labels);
    let mut best = (base, t0);
    let mut best_labels = labels.clone();
    let mut t = t0;
    let mut candidates = Vec::new();
    for (v, node) in nodes.iter().enumerate() {
        if node.edges.len() >= 2 {
            let neighbors: usize = node.edges.iter().map(|&i| nodes[i].ids.len()).sum();
            candidates.push((std::cmp::Reverse(neighbors), node.ids.len(), v));
        }
    }
    // Prefer large external neighborhoods and light separators. Cross a
    // plateau when several shared nodes must leave before the graph splits.
    // Bound full graph walks on uncompressed meshes and sparse chains.
    candidates.sort_unstable();
    let mut steps = 0;
    for (_, size, v) in candidates {
        let c = nodes[v].component;
        if size > limits[c]
            || nodes[v]
                .edges
                .iter()
                .filter(|&&j| !removed[j])
                .take(2)
                .count()
                < 2
        {
            continue;
        }
        removed[v] = true;
        limits[c] -= size;
        t += size;
        let score = measure(&removed, &mut labels);
        if (t as u128).pow(3) > 24 * score.leaf3 {
            break;
        }
        if score.leaves > base.leaves
            && score.work3(t) < best.0.work3(best.1)
            && ArrowLDLSolver::<T>::fits(k, score.cells(k.n, t), ldl_nnz)
        {
            best = (score, t);
            best_labels.copy_from_slice(&labels);
        }
        steps += 1;
        if steps == 64 {
            break;
        }
    }
    let (mut cost, mut t) = best;
    if t > t0 {
        // AMD counts multiply/subtract pairs. Dense leaf kernels can absorb
        // up to twice that work. Avoid AMD if even the Cauchy lower bound on
        // sum of squared sparse column counts is sufficient.
        let work3 = cost.work3(t);
        let off = k.nnz().saturating_sub(k.n) as u128;
        let dense_win = 5 * work3 < 3 * (k.n as u128).pow(3);
        let mut sparse_win = || {
            let info = &amd.get_or_insert_with(|| super::super::amd_order(k)).2;
            work3 <= 12 * (info.n_div as u128 + info.n_mult_subs_ldl as u128)
        };
        if !dense_win || (work3 * k.n as u128 > 6 * off * off && !sparse_win()) {
            cost = measure(&vec![false; nodes.len()], &mut best_labels);
            t = t0;
        }
    }
    let cells = cost.cells(k.n, t);
    let work3 = cost.work3(t);
    let mut groups = vec![Vec::new(); cost.leaves];
    let mut trunk = trunk;
    // Ascending original ids keep each leaf's local CSC row order.
    for (id, v) in owner.iter_mut().enumerate() {
        if *v != usize::MAX {
            *v = best_labels[*v];
            if *v == usize::MAX {
                trunk.push(id);
            } else {
                groups[*v].push(id);
            }
        }
    }
    trunk.sort_unstable();
    debug_assert_eq!(trunk.len(), t);
    let eligible = (groups.len() >= 2 || single)
        && ArrowLDLSolver::<T>::fits(k, cells, ldl_nnz)
        && (T::IS_MPFR || t == 0 || groups.iter().any(|g| g.len() > 1));
    if crate::receipt::profile_requested() {
        let mut sizes: Vec<_> = groups.iter().map(Vec::len).collect();
        sizes.sort_unstable();
        let mut coupling = 0usize;
        for_each_coupling(k, &owner, |_, _| coupling += 1);
        eprintln!(
            "GROUP_STATS n={} components={} leaf_min={} leaf_med={} leaf_max={} border={t} pos_border={} coupling_nnz={coupling} dense_mib={:.1} kkt_nnz={} ldl_nnz={ldl_nnz} leaf_work={} border_work={} coupled_work={} total_work={} eligible={eligible}",
            k.n, groups.len(), sizes[0], sizes[sizes.len()/2], sizes[sizes.len()-1], t-t0,
            cells as f64 * std::mem::size_of::<T>() as f64 / 1048576., k.nnz(),
            cost.leaf3/3, (t as u128).pow(3)/3, cost.coupling, work3/3
        );
    }
    eligible.then_some(Plan {
        groups,
        trunk,
        work3,
    })
}
