use super::*;
use crate::solver::core::CoreSettings;
use crate::solver::kkt::ldl::arrow::tests::shared_kkt;
use std::collections::BTreeSet;

fn blocks(widths: &[usize], edges: &[(usize, usize)]) -> CscMatrix<f64> {
    let kind: Vec<_> = widths
        .iter()
        .enumerate()
        .flat_map(|(i, &g)| std::iter::repeat_n(i, g))
        .collect();
    let mut ptr = vec![0];
    let mut row = Vec::new();
    for (j, &b) in kind.iter().enumerate() {
        for (i, &a) in kind[..=j].iter().enumerate() {
            if a == b || edges.contains(&(a, b)) || edges.contains(&(b, a)) {
                row.push(i);
            }
        }
        ptr.push(row.len());
    }
    let n = kind.len();
    CscMatrix::new(n, n, ptr, row.clone(), vec![0.; row.len()])
}

// Independent oracle on original ids. Neither symmetry of the numbering nor
// equality of the negative neighborhoods of the twins is assumed.
fn reference(k: &CscMatrix<f64>, border: &[usize]) -> (Vec<(Vec<usize>, usize)>, u128, u128) {
    let mut adj = vec![Vec::new(); k.n];
    for j in 0..k.n {
        for &i in &k.rowval[k.colptr[j]..k.colptr[j + 1]] {
            adj[i].push(j);
            adj[j].push(i);
        }
    }
    let mut removed = vec![false; k.n];
    for &i in border {
        removed[i] = true;
    }
    let mut visited = removed.clone();
    let mut leaves = Vec::new();
    let t = border.len() as u128;
    let mut work = t * t * t;
    let mut cells = 4 * t * t + 8 * k.n as u128;
    for i in 0..k.n {
        if visited[i] {
            continue;
        }
        let mut g = vec![i];
        let mut q = BTreeSet::new();
        visited[i] = true;
        let mut head = 0;
        while head < g.len() {
            for &w in &adj[g[head]] {
                if removed[w] {
                    q.insert(w);
                } else if !visited[w] {
                    visited[w] = true;
                    g.push(w);
                }
            }
            head += 1;
        }
        g.sort_unstable();
        let (a, b) = (g.len() as u128, q.len() as u128);
        work += (a + b).pow(3) - b.pow(3);
        cells += 2 * a * (a + b + 4);
        leaves.push((g, q.len()));
    }
    (leaves, work, cells)
}

#[test]
fn positive_separator_original_ids_and_boundaries() {
    for equations in [63, 64, 65] {
        let (mut k, signs, shared) = shared_kkt::<f64>(4, 88, 32, equations);
        for implicit in [false, true] {
            if implicit {
                let mut ptr = vec![0];
                let mut row = Vec::new();
                for j in 0..k.n {
                    row.extend(&k.rowval[k.colptr[j]..k.colptr[j + 1] - 1]);
                    ptr.push(row.len());
                }
                k = CscMatrix::new(k.n, k.n, ptr, row.clone(), vec![0.; row.len()]);
            }
            let plan = ArrowLDLSolver::plan(&k, &signs, 0, &mut None).unwrap();
            let trunk = [shared.clone(), (384..k.n).collect()].concat();
            assert_eq!(plan.trunk, trunk);
            let (leaf, work, cells) = reference(&k, &trunk);
            let a = ArrowLDLSolver::try_new(&k, &signs, &CoreSettings::default(), 0).unwrap();
            let mut cost = Cost::default();
            for ((ids, q), l) in leaf.iter().zip(&a.leaves) {
                assert_eq!(ids, &l.ids);
                assert_eq!(*q, l.coupled.len());
                cost.add(l.ids.len(), l.coupled.len());
            }
            assert_eq!(a.leaves.len(), leaf.len());
            assert_eq!(work, plan.work3);
            assert_eq!(work, cost.work3(trunk.len()));
            assert_eq!(cells, cost.cells(k.n, trunk.len()));
        }
    }
}

// Test-only exhaustive reference over every subset of a tiny weighted graph.
fn oracle(w: &[usize], edges: &[(usize, usize)]) -> u128 {
    let k = blocks(&vec![1; w.len()], edges);
    (1..(1usize << w.len()))
        .filter_map(|mask| {
            let border: Vec<_> = (0..w.len()).filter(|&i| mask & (1 << i) != 0).collect();
            let t: u128 = border.iter().map(|&i| w[i] as u128).sum();
            if t * 5 > 3 * w.iter().sum::<usize>() as u128 {
                return None;
            }
            let (leaves, _, _) = reference(&k, &border);
            let mut work = t.pow(3);
            let mut leaf3 = 0;
            for (ids, _) in &leaves {
                let g = ids.iter().map(|&i| w[i] as u128).sum::<u128>();
                let q = border
                    .iter()
                    .filter(|&&i| {
                        ids.iter()
                            .any(|&j| edges.contains(&(i, j)) || edges.contains(&(j, i)))
                    })
                    .map(|&i| w[i] as u128)
                    .sum::<u128>();
                leaf3 += g.pow(3);
                work += (g + q).pow(3) - q.pow(3);
            }
            (leaves.len() > 1 && t.pow(3) <= 24 * leaf3).then_some(work)
        })
        .min()
        .unwrap()
}

#[test]
fn positive_separator_articulation_and_non_twin_pair() {
    // A one-vertex center connects four 12+64 arms. The degree prefix
    // consumes all 12-vertex joints before looking at the center.
    let w = [1, 12, 12, 12, 12, 64, 64, 64, 64];
    let edges: Vec<_> = (1..=4).flat_map(|i| [(0, i), (i, i + 4)]).collect();
    let k = blocks(&w, &edges);
    let p = ArrowLDLSolver::plan(&k, &vec![1; k.n], 0, &mut None).unwrap();
    assert_eq!(p.work3, oracle(&w, &edges));
    assert_eq!(p.work3, 1_803_185);
    let prefix = (1..=4)
        .map(|i| reference(&k, &(1..=i * 12).collect::<Vec<_>>()).1)
        .min()
        .unwrap();
    assert_eq!(prefix, 1_866_641);
    assert!(p.work3 < prefix);
    // The two hubs see different ends of each arm. Neither is a cut alone.
    let w = [8, 8, 40, 40, 40, 40, 32, 32, 32, 32];
    let edges: Vec<_> = (2..=5)
        .flat_map(|i| [(0, i), (1, i + 4), (i, i + 4)])
        .collect();
    let k = blocks(&w, &edges);
    let p = ArrowLDLSolver::plan(&k, &vec![1; k.n], 0, &mut None).unwrap();
    assert_eq!(p.work3, oracle(&w, &edges));
    assert_eq!(reference(&k, &(0..8).collect::<Vec<_>>()).0.len(), 1);
    assert_eq!(reference(&k, &(8..16).collect::<Vec<_>>()).0.len(), 1);
    assert_eq!(reference(&k, &(0..16).collect::<Vec<_>>()).0.len(), 4);
    // Promoting one additional endpoint reduces its leaf's q. The
    // exhaustive optimum includes both hubs plus one 32-vertex endpoint.
    assert_eq!(&p.trunk[..16], &(0..16).collect::<Vec<_>>());
    assert_eq!(p.trunk.len(), 48);
    assert_eq!(p.work3, 2_590_720);
    assert_eq!(p.groups.len(), 4);
}

#[test]
fn mpfr_separator_counts_dense_scalar_coupling() {
    use sdpx_arithmetic::Bits512;

    // The shared clique has to be promoted first. Cubes of scalar
    // pivots alone would reject the resulting separator.
    let (leaves, width) = (320usize, 32usize);
    assert!(width.pow(3) > 24 * leaves);
    let (k, mut signs, shared) = shared_kkt::<Bits512>(leaves, 1, width, 0);
    let plan = ArrowLDLSolver::plan(&k, &signs, 0, &mut None).unwrap();
    assert_eq!(plan.trunk, shared);
    assert_eq!(plan.groups.len(), leaves);
    assert!(plan.groups.iter().all(|g| g.len() == 1));
    // An existing border must pass the same test even without a cut.
    for &id in &shared {
        signs[id] = -1;
    }
    let plan = ArrowLDLSolver::plan(&k, &signs, 0, &mut None).unwrap();
    assert_eq!(plan.trunk, shared);
    assert_eq!(plan.groups.len(), leaves);

    let mut cost = Cost::default();
    for _ in 0..leaves {
        cost.add(1, width / 2 - 1);
    }
    assert!(!cost.scalar_gram::<Bits512>(width));
    assert!(!cost.scalar_gram::<f64>(width / 2));
    let half = width - 2;
    let panel = cost.with_panel::<Bits512>(half);
    assert_eq!(panel.coupling, (leaves * half * (half + 1)) as u128);
    assert_eq!(panel.cells - cost.cells, cost.links);
    assert_eq!(cost.with_panel::<Bits512>(width).cells, cost.cells);
    cost.add(2, width);
    assert!(!cost.scalar_gram::<Bits512>(width / 2));
}

#[test]
fn positive_separator_admission_edges() {
    for (s, yes) in [(15, false), (16, true)] {
        let (k, signs, _) = shared_kkt::<f64>(4, 60, s, 0);
        assert_eq!(
            ArrowLDLSolver::plan(&k, &signs, 0, &mut None).is_some(),
            yes
        );
    }
    let ids: Vec<_> = (0..256).collect();
    let mut entries = vec![0; 256];
    entries[0] = 256 * 257 / 4;
    assert!(!sparse_component(&ids, &entries));
    entries[0] -= 1;
    assert!(sparse_component(&ids, &entries));
    let n = 20_000;
    let k = CscMatrix::<f64>::zeros((n, n));
    assert!(!ArrowLDLSolver::fits(&k, 4 * (n as u128).pow(2), 0));
    assert!(ArrowLDLSolver::fits(&k, 4 * (n as u128).pow(2), n * n / 2));
    assert!(!Plan {
        groups: vec![vec![0], vec![1]],
        trunk: vec![],
        work3: 600
    }
    .beats_dense(10));
}

fn reject_mesh<T: FloatT>() {
    let mut settings = CoreSettings::<T>::default();
    settings.max_threads = 1;
    let n = 256;
    for width in [1, 16, n] {
        let mut ptr = vec![0];
        let mut row = Vec::new();
        let mut val = Vec::new();
        for j in 0..n {
            for i in 0..=j {
                if width == n
                    || i == j
                    || (j == i + 1 && (width == 1 || j % width != 0))
                    || j == i + width
                {
                    row.push(i);
                    val.push(T::from_i32(if i == j { 512 } else { -1 }).unwrap());
                }
            }
            ptr.push(row.len());
        }
        let k = CscMatrix::new(n, n, ptr, row, val);
        let signs = vec![1; n];
        let plan = ArrowLDLSolver::plan(&k, &signs, 0, &mut None);
        if width == n {
            let p = plan.unwrap();
            assert_eq!(p.groups.len(), 1);
            assert!(p.trunk.is_empty());
        } else {
            assert!(plan.is_none());
        }
        let auto = T::auto_ldlsolver(&k, &signs, &settings, None);
        let expected = if width != n {
            "qdldl"
        } else if T::IS_MPFR {
            "arrow"
        } else {
            "dense_block"
        };
        assert_eq!(auto.linear_solver_info().name, expected);
    }
}

#[test]
fn positive_separator_rejects_chain_grid_and_full() {
    reject_mesh::<f64>();
    reject_mesh::<sdpx_arithmetic::Bits128>();
}
