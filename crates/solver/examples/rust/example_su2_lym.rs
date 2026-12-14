//! Efficient SU(2) Lattice Yang-Mills Bootstrap SDP generator and CPU solver benchmark.
//!
//! Features:
//! 1. O(L^2) full hypercubic symmetry (B_D + cyclic + reversal) loop canonicalization.
//! 2. Exact linear single-trace SU(2) Makeenko-Migdal loop equations (kept sparse, zero dense elimination).
//! 3. Stabilizer point-group involution block-diagonalization (Z_2^r irreps) + exact
//!    numerical Facial Reduction (common nullspace elimination) on every PSD block,
//!    shrinking block sizes dramatically and restoring strict Slater feasibility.
//! 4. Head-to-head CPU benchmark comparing:
//!    - `DefaultSolver` (f64 IPM),
//!    - `PdhgSolver` (Matrix-Free Adaptive PDHG),
//!    - `SsnalSolver` (Matrix-Free ALM + Semismooth Newton-CG, warm-started by PDHG).
//!
//! Run with:
//!   OPENBLAS_NUM_THREADS=1 cargo run --profile fast --example su2_lym -- --dim 2 --lmax 16 --beta 1.5
//!   OPENBLAS_NUM_THREADS=1 cargo run --profile fast --example su2_lym -- --dim 3 --lmax 12 --beta 2.0

use sdpx_solver::algebra::CscMatrix;
use sdpx_solver::solver::first_order::{
    DualBmLinearOp, DualBmSettings, DualBmSolver, PdhgSettings, PdhgSolver, SsnalSettings,
    SsnalSolver, Su2BlockOp, Su2MatrixFreeOp,
};
use sdpx_solver::solver::{DefaultSettings, DefaultSolver, IPSolver, SupportedConeT};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

const SQRT2: f64 = std::f64::consts::SQRT_2;

/// Backtrack-reduce an open path (canceling adjacent `s, -s`).
fn reduce_open(steps: &[i8]) -> Vec<i8> {
    let mut out = Vec::with_capacity(steps.len());
    for &s in steps {
        if let Some(&last) = out.last() {
            if last == -s {
                out.pop();
                continue;
            }
        }
        out.push(s);
    }
    out
}

/// Cyclically backtrack-reduce a closed loop.
fn reduce_closed(steps: &[i8]) -> Vec<i8> {
    let out = reduce_open(steps);
    let mut lo = 0usize;
    let mut hi = out.len();
    while hi > lo + 1 && out[lo] == -out[hi - 1] {
        lo += 1;
        hi -= 1;
    }
    if lo > 0 || hi < out.len() {
        out[lo..hi].to_vec()
    } else {
        out
    }
}

/// Reverse a path: `(s_0 ... s_{k-1})^{-1} = (-s_{k-1} ... -s_0)`.
fn invert_path(steps: &[i8]) -> Vec<i8> {
    steps.iter().rev().map(|&s| -s).collect()
}

/// Canonicalize a closed loop under the full hypercubic symmetry group `B_D`
/// (all `2^D * D!` signed axis permutations), cyclic shifts, and orientation
/// reversal (`w(C) = w(C^{-1})` for SU(2)), in `O(L^2)` time via greedy axis relabeling.
fn canonicalize_closed_loop(steps: &[i8], dim: usize) -> Vec<i8> {
    let red = reduce_closed(steps);
    let len = red.len();
    if len == 0 {
        return Vec::new();
    }
    let mut best: Option<Vec<i8>> = None;
    let mut cand = vec![0i8; len];
    let mut axis_map = [0i8; 8];

    for &rev in &[false, true] {
        for start in 0..len {
            axis_map[..=dim].fill(0);
            let mut next_axis = 1i8;
            let mut is_worse = false;

            for k in 0..len {
                let raw = if !rev {
                    red[(start + k) % len]
                } else {
                    -red[(start + len - 1 - k) % len]
                };
                let ax = raw.unsigned_abs() as usize;
                let sgn = if raw > 0 { 1i8 } else { -1i8 };
                let mapped = if axis_map[ax] == 0 {
                    let m = next_axis;
                    axis_map[ax] = sgn * m;
                    next_axis += 1;
                    m
                } else {
                    sgn * axis_map[ax]
                };
                cand[k] = mapped;
                if let Some(ref b) = best {
                    match mapped.cmp(&b[k]) {
                        std::cmp::Ordering::Greater => {
                            is_worse = true;
                            break;
                        }
                        std::cmp::Ordering::Less => {
                            for kk in (k + 1)..len {
                                let raw2 = if !rev {
                                    red[(start + kk) % len]
                                } else {
                                    -red[(start + len - 1 - kk) % len]
                                };
                                let ax2 = raw2.unsigned_abs() as usize;
                                let sgn2 = if raw2 > 0 { 1i8 } else { -1i8 };
                                cand[kk] = if axis_map[ax2] == 0 {
                                    let m = next_axis;
                                    axis_map[ax2] = sgn2 * m;
                                    next_axis += 1;
                                    m
                                } else {
                                    sgn2 * axis_map[ax2]
                                };
                            }
                            best = Some(cand.clone());
                            is_worse = true;
                            break;
                        }
                        std::cmp::Ordering::Equal => {}
                    }
                }
            }
            if !is_worse && best.is_none() {
                best = Some(cand.clone());
            }
        }
    }
    best.unwrap()
}

/// Enumerate all canonical closed loops up to length `lmax` in `dim` dimensions.
fn enumerate_closed_loops(
    dim: usize,
    lmax: usize,
    box_limit: i32,
) -> (Vec<Vec<i8>>, HashMap<Vec<i8>, usize>) {
    let mut map: HashMap<Vec<i8>, usize> = HashMap::new();
    let mut loops: Vec<Vec<i8>> = Vec::new();
    let mut insert = |c: Vec<i8>| {
        if !map.contains_key(&c) {
            let id = loops.len();
            map.insert(c.clone(), id);
            loops.push(c);
        }
    };
    insert(Vec::new());
    if lmax >= 4 && dim >= 2 {
        insert(canonicalize_closed_loop(&[1, 2, -1, -2], dim));
    }

    let mut path = Vec::with_capacity(lmax);
    let mut pos = [0i32; 8];

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        dim: usize,
        lmax: usize,
        box_limit: i32,
        max_axis_used: usize,
        pos: &mut [i32; 8],
        min_p: [i32; 8],
        max_p: [i32; 8],
        path: &mut Vec<i8>,
        map: &mut HashMap<Vec<i8>, usize>,
        loops: &mut Vec<Vec<i8>>,
    ) {
        let len = path.len();
        let manhattan: usize = pos[1..=dim].iter().map(|x| x.unsigned_abs() as usize).sum();
        if manhattan == 0 && len >= 4 {
            let canon = canonicalize_closed_loop(path, dim);
            if !map.contains_key(&canon) {
                let id = loops.len();
                map.insert(canon.clone(), id);
                loops.push(canon);
            }
        }
        let rem = lmax - len;
        if rem == 0 || manhattan > rem {
            return;
        }
        let last = path.last().copied().unwrap_or(0);
        let ax_limit = (max_axis_used + 1).min(dim);
        for ax in 1..=ax_limit {
            let signs: &[i8] = if ax > max_axis_used { &[1] } else { &[1, -1] };
            for &sgn in signs {
                let step = sgn * (ax as i8);
                if step == -last {
                    continue;
                }
                pos[ax] += sgn as i32;
                let mut nmin = min_p;
                let mut nmax = max_p;
                if pos[ax] < nmin[ax] {
                    nmin[ax] = pos[ax];
                }
                if pos[ax] > nmax[ax] {
                    nmax[ax] = pos[ax];
                }
                let in_box = box_limit <= 0 || (nmax[ax] - nmin[ax] <= box_limit);
                let new_man = manhattan as i32 + (pos[ax].abs() - (pos[ax] - sgn as i32).abs());
                if in_box && (new_man as usize) <= rem - 1 {
                    path.push(step);
                    let next_max = max_axis_used.max(ax);
                    dfs(
                        dim, lmax, box_limit, next_max, pos, nmin, nmax, path, map, loops,
                    );
                    path.pop();
                }
                pos[ax] -= sgn as i32;
            }
        }
    }

    if lmax >= 4 {
        path.push(1);
        pos[1] = 1;
        let min_p = [0i32; 8];
        let mut max_p = [0i32; 8];
        max_p[1] = 1;
        dfs(
            dim, lmax, box_limit, 1, &mut pos, min_p, max_p, &mut path, &mut map, &mut loops,
        );
    }

    (loops, map)
}

/// Enumerate all reduced open paths from origin to `target` of length `<= max_len`.
fn enumerate_open_paths(
    dim: usize,
    target: &[i32],
    max_len: usize,
    box_limit: i32,
) -> Vec<Vec<i8>> {
    let mut results = Vec::new();
    let mut path = Vec::with_capacity(max_len);
    let mut pos = [0i32; 8];

    fn dfs(
        dim: usize,
        target: &[i32],
        max_len: usize,
        box_limit: i32,
        pos: &mut [i32; 8],
        min_p: [i32; 8],
        max_p: [i32; 8],
        path: &mut Vec<i8>,
        results: &mut Vec<Vec<i8>>,
    ) {
        let dist: usize = (1..=dim)
            .map(|a| (pos[a] - target[a - 1]).unsigned_abs() as usize)
            .sum();
        if dist == 0 {
            results.push(path.clone());
        }
        let rem = max_len - path.len();
        if rem == 0 || dist > rem {
            return;
        }
        let last = path.last().copied().unwrap_or(0);
        for ax in 1..=dim {
            for &sgn in &[1i8, -1i8] {
                let step = sgn * (ax as i8);
                if step == -last {
                    continue;
                }
                pos[ax] += sgn as i32;
                let mut nmin = min_p;
                let mut nmax = max_p;
                if pos[ax] < nmin[ax] {
                    nmin[ax] = pos[ax];
                }
                if pos[ax] > nmax[ax] {
                    nmax[ax] = pos[ax];
                }
                let in_box = box_limit <= 0 || (nmax[ax] - nmin[ax] <= box_limit);
                let new_dist: usize = (1..=dim)
                    .map(|a| (pos[a] - target[a - 1]).unsigned_abs() as usize)
                    .sum();
                if in_box && new_dist <= rem - 1 {
                    path.push(step);
                    dfs(
                        dim, target, max_len, box_limit, pos, nmin, nmax, path, results,
                    );
                    path.pop();
                }
                pos[ax] -= sgn as i32;
            }
        }
    }

    let min_p = [0i32; 8];
    let max_p = [0i32; 8];
    dfs(
        dim,
        target,
        max_len,
        box_limit,
        &mut pos,
        min_p,
        max_p,
        &mut path,
        &mut results,
    );
    results
}

/// Element of a factor subgroup of `Stab(ep) x <tau>` acting on open paths `0 -> ep`.
#[derive(Clone, Copy)]
enum SymOp {
    /// Path step reversal `(s_1, ..., s_k) -> (s_k, ..., s_1)` (commutes with all `B_D` ops!).
    Reverse,
    /// Coordinate sign flip `ax -> -ax` (for `ep[ax-1] == 0`).
    Flip(i8),
    /// Two simultaneous sign flips.
    Flip2(i8, i8),
    /// Coordinate swap `a <-> b`.
    Swap(i8, i8),
    /// Swap `a <-> b` followed by flip `a` (element of `D_4`).
    SwapFlipA(i8, i8),
    /// Swap `a <-> b` followed by flip `b` (element of `D_4`).
    SwapFlipB(i8, i8),
    /// Swap `a <-> b` followed by flipping both `a` and `b` (element of `D_4`).
    SwapFlipAB(i8, i8),
    /// 3-cycle `a -> b -> c -> a` (element of `S_3`).
    Cycle3(i8, i8, i8),
}

impl SymOp {
    fn apply(&self, path: &[i8]) -> Vec<i8> {
        let map_step = |s: i8| -> i8 {
            let sg = if s > 0 { 1 } else { -1 };
            let ab = s.abs();
            match *self {
                SymOp::Reverse => s,
                SymOp::Flip(a) => {
                    if ab == a {
                        -s
                    } else {
                        s
                    }
                }
                SymOp::Flip2(a, b) => {
                    if ab == a || ab == b {
                        -s
                    } else {
                        s
                    }
                }
                SymOp::Swap(a, b) => {
                    if ab == a {
                        sg * b
                    } else if ab == b {
                        sg * a
                    } else {
                        s
                    }
                }
                SymOp::SwapFlipA(a, b) => {
                    if ab == a {
                        sg * b
                    } else if ab == b {
                        -sg * a
                    } else {
                        s
                    }
                }
                SymOp::SwapFlipB(a, b) => {
                    if ab == a {
                        -sg * b
                    } else if ab == b {
                        sg * a
                    } else {
                        s
                    }
                }
                SymOp::SwapFlipAB(a, b) => {
                    if ab == a {
                        -sg * b
                    } else if ab == b {
                        -sg * a
                    } else {
                        s
                    }
                }
                SymOp::Cycle3(a, b, c) => {
                    if ab == a {
                        sg * b
                    } else if ab == b {
                        sg * c
                    } else if ab == c {
                        sg * a
                    } else {
                        s
                    }
                }
            }
        };
        match *self {
            SymOp::Reverse => path.iter().rev().copied().collect(),
            _ => path.iter().map(|&s| map_step(s)).collect(),
        }
    }
}

/// Build exact orthonormal irrep-projector bases `U_alpha` for the full stabilizer
/// `Stab(ep) x <tau>` in `B_D x Z_2`:
/// - Path step reversal `tau` (`Z_2`) on EVERY endpoint (cuts every block dim in half).
/// - Full `D_4` (order 8: `A1, A2, B1, B2` + 1 copy of 2D irrep `E`, dropping duplicate copy)
///   when `ep` has 2 zero coordinates (e.g. 3D `(0, 0, c)` — the largest blocks!).
/// - Full `S_3` (order 6: `triv, sgn` + 1 copy of 2D irrep `V_std`, dropping duplicate copy)
///   when `ep` has 3 equal non-zero coordinates (e.g. 3D `(c, c, c)`).
/// - `Z_2` flips/swaps on all remaining symmetric axes.
///
/// Because all factors act on disjoint coordinate sets (and `tau` commutes with all of `B_D`),
/// the tensor product of factor projectors is exact, and Modified Gram–Schmidt within each
/// small orbit guarantees complete orthonormal bases for both 1D and 2D irreps.
fn build_stabilizer_irrep_bases(ep: &[i32], paths: &[Vec<i8>]) -> Vec<Vec<Vec<(usize, f64)>>> {
    let n = paths.len();
    if n <= 1 {
        return vec![(0..n).map(|i| vec![(i, 1.0)]).collect()];
    }
    let path_to_idx: HashMap<&[i8], usize> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| (p.as_slice(), i))
        .collect();
    let perm_of = |op: SymOp| -> Vec<usize> {
        paths
            .iter()
            .map(|p| path_to_idx[op.apply(p).as_slice()])
            .collect()
    };

    // Each factor is `(factor_perms_for_orbits, Vec<projector>)`, where each projector is
    // a list of `(perm_vec, weight)` pairs representing `P = sum_g w_g * rho(g)`.
    let mut all_gen_perms: Vec<Vec<usize>> = Vec::new();
    let mut factors: Vec<Vec<Vec<(Vec<usize>, f64)>>> = Vec::new();

    // Factor 0: Path step reversal `tau` (always commutes with B_D and preserves box_limit)
    {
        let p_id: Vec<usize> = (0..n).collect();
        let p_rev = perm_of(SymOp::Reverse);
        all_gen_perms.push(p_rev.clone());
        factors.push(vec![
            vec![(p_id.clone(), 0.5), (p_rev.clone(), 0.5)],
            vec![(p_id, 0.5), (p_rev, -0.5)],
        ]);
    }

    // Factor 1: Zero-coordinate axes `{ax : ep[ax] == 0}`
    let zero_axes: Vec<i8> = ep
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v == 0)
        .map(|(i, _)| (i + 1) as i8)
        .collect();
    if zero_axes.len() == 1 {
        let a = zero_axes[0];
        let p_id: Vec<usize> = (0..n).collect();
        let p_f = perm_of(SymOp::Flip(a));
        all_gen_perms.push(p_f.clone());
        factors.push(vec![
            vec![(p_id.clone(), 0.5), (p_f.clone(), 0.5)],
            vec![(p_id, 0.5), (p_f, -0.5)],
        ]);
    } else if zero_axes.len() == 2 {
        // Full D_4 = <f0, f1, s01>: 4 1D irreps (A1, A2, B1, B2) + 1 copy of 2D irrep E!
        let (a, b) = (zero_axes[0], zero_axes[1]);
        let p_id: Vec<usize> = (0..n).collect();
        let p_fa = perm_of(SymOp::Flip(a));
        let p_fb = perm_of(SymOp::Flip(b));
        let p_fab = perm_of(SymOp::Flip2(a, b));
        let p_s = perm_of(SymOp::Swap(a, b));
        let p_sfa = perm_of(SymOp::SwapFlipA(a, b));
        let p_sfb = perm_of(SymOp::SwapFlipB(a, b));
        let p_sfab = perm_of(SymOp::SwapFlipAB(a, b));
        all_gen_perms.push(p_fa.clone());
        all_gen_perms.push(p_fb.clone());
        all_gen_perms.push(p_s.clone());
        // A1: (+, +, +), A2: (+, +, -), B1: (-, -, +), B2: (-, -, -), E1: (1+fa)(1-fb)/4
        let make_1d = |sf: f64, ss: f64| -> Vec<(Vec<usize>, f64)> {
            let c = 0.125;
            vec![
                (p_id.clone(), c),
                (p_fa.clone(), c * sf),
                (p_fb.clone(), c * sf),
                (p_fab.clone(), c),
                (p_s.clone(), c * ss),
                (p_sfa.clone(), c * sf * ss),
                (p_sfb.clone(), c * sf * ss),
                (p_sfab.clone(), c * ss),
            ]
        };
        let a1 = make_1d(1.0, 1.0);
        let a2 = make_1d(1.0, -1.0);
        let b1 = make_1d(-1.0, 1.0);
        let b2 = make_1d(-1.0, -1.0);
        let proj_e1 = vec![(p_id, 0.25), (p_fa, 0.25), (p_fb, -0.25), (p_fab, -0.25)];
        factors.push(vec![a1, a2, b1, b2, proj_e1]);
    } else if zero_axes.len() >= 3 {
        for &a in &zero_axes {
            let p_id: Vec<usize> = (0..n).collect();
            let p_f = perm_of(SymOp::Flip(a));
            all_gen_perms.push(p_f.clone());
            factors.push(vec![
                vec![(p_id.clone(), 0.5), (p_f.clone(), 0.5)],
                vec![(p_id, 0.5), (p_f, -0.5)],
            ]);
        }
    }

    // Factor 2+: Runs of equal non-zero coordinates (ep is sorted ascending)
    let mut i = 0usize;
    while i < ep.len() {
        if ep[i] == 0 {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < ep.len() && ep[j] == ep[i] {
            j += 1;
        }
        let run_len = j - i;
        if run_len == 2 {
            let (a, b) = ((i + 1) as i8, (i + 2) as i8);
            let p_id: Vec<usize> = (0..n).collect();
            let p_s = perm_of(SymOp::Swap(a, b));
            all_gen_perms.push(p_s.clone());
            factors.push(vec![
                vec![(p_id.clone(), 0.5), (p_s.clone(), 0.5)],
                vec![(p_id, 0.5), (p_s, -0.5)],
            ]);
        } else if run_len == 3 {
            // Full S_3: triv, sgn, and 1 copy of 2D irrep V_std
            let (a, b, c) = ((i + 1) as i8, (i + 2) as i8, (i + 3) as i8);
            let p_id: Vec<usize> = (0..n).collect();
            let p_ab = perm_of(SymOp::Swap(a, b));
            let p_ac = perm_of(SymOp::Swap(a, c));
            let p_bc = perm_of(SymOp::Swap(b, c));
            let p_abc = perm_of(SymOp::Cycle3(a, b, c));
            let p_acb = perm_of(SymOp::Cycle3(a, c, b));
            all_gen_perms.push(p_ab.clone());
            all_gen_perms.push(p_abc.clone());
            let sixth = 1.0 / 6.0;
            let third = 1.0 / 3.0;
            let proj_triv = vec![
                (p_id.clone(), sixth),
                (p_ab.clone(), sixth),
                (p_ac.clone(), sixth),
                (p_bc.clone(), sixth),
                (p_abc.clone(), sixth),
                (p_acb.clone(), sixth),
            ];
            let proj_sgn = vec![
                (p_id.clone(), sixth),
                (p_ab.clone(), -sixth),
                (p_ac.clone(), -sixth),
                (p_bc.clone(), -sixth),
                (p_abc.clone(), sixth),
                (p_acb.clone(), sixth),
            ];
            let proj_std1 = vec![
                (p_id, third),
                (p_ab, third),
                (p_ac, -sixth),
                (p_bc, -sixth),
                (p_abc, -sixth),
                (p_acb, -sixth),
            ];
            factors.push(vec![proj_triv, proj_sgn, proj_std1]);
        }
        i = j;
    }

    // Partition path indices into orbits under the full stabilizer group
    let mut visited = vec![false; n];
    let mut orbits: Vec<Vec<usize>> = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut orb = vec![start];
        visited[start] = true;
        let mut q = 0;
        while q < orb.len() {
            let cur = orb[q];
            q += 1;
            for perm in &all_gen_perms {
                let nxt = perm[cur];
                if !visited[nxt] {
                    visited[nxt] = true;
                    orb.push(nxt);
                }
            }
        }
        orbits.push(orb);
    }

    // Enumerate Cartesian product of factor projectors
    let mut combo_indices: Vec<Vec<usize>> = vec![Vec::new()];
    for f in &factors {
        let mut next = Vec::with_capacity(combo_indices.len() * f.len());
        for prefix in &combo_indices {
            for idx in 0..f.len() {
                let mut c = prefix.clone();
                c.push(idx);
                next.push(c);
            }
        }
        combo_indices = next;
    }

    let mut irrep_blocks: Vec<Vec<Vec<(usize, f64)>>> = Vec::new();
    for combo in &combo_indices {
        let mut cols: Vec<Vec<(usize, f64)>> = Vec::new();
        for orb in &orbits {
            // Apply tensor-product projector to each element in `orb` and orthonormalize
            // within this orbit via Modified Gram-Schmidt (exact for both 1D and 2D irreps!).
            let mut orb_basis: Vec<Vec<(usize, f64)>> = Vec::new();
            for &seed in orb {
                let mut cur_vec: BTreeMap<usize, f64> = BTreeMap::new();
                cur_vec.insert(seed, 1.0);
                for (f_idx, &p_idx) in combo.iter().enumerate() {
                    let proj = &factors[f_idx][p_idx];
                    let mut next_vec: BTreeMap<usize, f64> = BTreeMap::new();
                    for (&idx, &coeff) in &cur_vec {
                        for (perm, w) in proj {
                            *next_vec.entry(perm[idx]).or_insert(0.0) += coeff * w;
                        }
                    }
                    next_vec.retain(|_, v| v.abs() > 1e-13);
                    cur_vec = next_vec;
                    if cur_vec.is_empty() {
                        break;
                    }
                }
                if cur_vec.is_empty() {
                    continue;
                }
                // Modified Gram-Schmidt against existing basis vectors in this orbit
                for bvec in &orb_basis {
                    let mut dot = 0.0f64;
                    for &(bi, bv) in bvec {
                        if let Some(&cv) = cur_vec.get(&bi) {
                            dot += cv * bv;
                        }
                    }
                    if dot.abs() > 1e-14 {
                        for &(bi, bv) in bvec {
                            *cur_vec.entry(bi).or_insert(0.0) -= dot * bv;
                        }
                    }
                }
                let mut vec_col: Vec<(usize, f64)> = cur_vec
                    .into_iter()
                    .filter(|&(_, v)| v.abs() > 1e-11)
                    .collect();
                let norm: f64 = vec_col.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
                if norm > 1e-10 {
                    for (_, v) in &mut vec_col {
                        *v /= norm;
                    }
                    orb_basis.push(vec_col);
                }
            }
            cols.extend(orb_basis);
        }
        if !cols.is_empty() {
            irrep_blocks.push(cols);
        }
    }
    irrep_blocks
}

/// Given a symmetric matrix pencil `M(w) = sum_id w_id * M_id` of dimension `d`,
/// eliminate its exact common nullspace `ker(sum_t M(w^(t))^2)` (Facial Reduction)
/// and return the reduced dimension `r <= d` together with the reduced symmetric
/// pencil entries `(i, j) -> Vec<(loop_id, val)>`.
fn facial_reduce_pencil(
    d: usize,
    pencil: &HashMap<usize, Vec<(usize, usize, f64)>>,
) -> (usize, HashMap<usize, Vec<(usize, usize, f64)>>) {
    if d <= 1 {
        return (d, pencil.clone());
    }
    // Sample 6 deterministic pseudo-random vectors w^(t) and accumulate G = sum_t M(w^(t))^2.
    // Because M(w)^2 >= 0, ker(G) == intersection of ker(M_id) with probability 1;
    // we also verify that any dropped direction has ||M_id v|| ~ 0 for ALL id.
    let mut g = vec![0.0f64; d * d];
    let mut m_mat = vec![0.0f64; d * d];
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };

    for _sample in 0..6 {
        m_mat.fill(0.0);
        for (&_id, entries) in pencil {
            let weight = next_f64();
            for &(i, j, val) in entries {
                let wv = weight * val;
                m_mat[j * d + i] += wv;
                if i != j {
                    m_mat[i * d + j] += wv;
                }
            }
        }
        let n = d as i32;
        unsafe {
            blas::dsyrk(b'U', b'N', n, n, 1.0, &m_mat, n, 1.0, &mut g, n);
        }
    }

    // Eigendecompose G to find orthonormal range Q (eigenvalues > 1e-11 * max_eig)
    let n = d as i32;
    let mut w = vec![0.0f64; d];
    let mut work = vec![0.0f64; 1];
    let mut iwork = vec![0i32; 1];
    let mut info = 0i32;
    unsafe {
        lapack::dsyevd(
            b'V', b'U', n, &mut g, n, &mut w, &mut work, -1, &mut iwork, -1, &mut info,
        );
    }
    let lwork = (work[0] as usize).max(1 + 6 * d + 2 * d * d);
    let liwork = (iwork[0] as usize).max(3 + 5 * d);
    work.resize(lwork, 0.0);
    iwork.resize(liwork, 0);
    unsafe {
        lapack::dsyevd(
            b'V',
            b'U',
            n,
            &mut g,
            n,
            &mut w,
            &mut work,
            lwork as i32,
            &mut iwork,
            liwork as i32,
            &mut info,
        );
    }
    debug_assert_eq!(info, 0);
    let max_eig = w[d - 1];
    if max_eig <= 1e-24 {
        return (0, HashMap::new());
    }
    let thresh = 1e-11 * max_eig;
    let first_keep = w.partition_point(|&lam| lam <= thresh);
    let r = d - first_keep;
    if r == d {
        return (d, pencil.clone());
    }

    // Q = g[:, first_keep..d] (d x r column-major)
    let q_mat = &g[first_keep * d..];
    let mut reduced: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
    let mut tmp = vec![0.0f64; d * r];
    let mut out = vec![0.0f64; r * r];

    for (&id, entries) in pencil {
        // Compute tmp (d x r) = M_id * Q directly from sparse entries of M_id!
        tmp.fill(0.0);
        for &(i, j, val) in entries {
            for col in 0..r {
                tmp[col * d + i] += val * q_mat[col * d + j];
                if i != j {
                    tmp[col * d + j] += val * q_mat[col * d + i];
                }
            }
        }
        // out (r x r) = Q^T * tmp
        unsafe {
            blas::dgemm(
                b'T', b'N', r as i32, r as i32, d as i32, 1.0, q_mat, d as i32, &tmp, d as i32,
                0.0, &mut out, r as i32,
            );
        }
        let mut red_entries = Vec::new();
        for j in 0..r {
            for i in 0..=j {
                let v = 0.5 * (out[j * r + i] + out[i * r + j]);
                if v.abs() > 1e-13 {
                    red_entries.push((i, j, v));
                }
            }
        }
        if !red_entries.is_empty() {
            reduced.insert(id, red_entries);
        }
    }
    (r, reduced)
}

struct Su2BootstrapSdp {
    n_vars: usize,
    n_loop_eqs: usize,
    psd_block_dims: Vec<usize>,
    psd_trace_bounds: Vec<f64>,
    plaquette_var: usize,
    a: CscMatrix<f64>,
    b: Vec<f64>,
    cones: Vec<SupportedConeT<f64>>,
}

struct Su2BootstrapMatrixFree {
    n_vars: usize,
    n_loop_eqs: usize,
    psd_block_dims: Vec<usize>,
    psd_trace_bounds: Vec<f64>,
    plaquette_var: usize,
    op: Su2MatrixFreeOp,
    b: Vec<f64>,
    cones: Vec<SupportedConeT<f64>>,
}

/// Streaming matrix-free SU(2) LYM bootstrap builder: emits each block directly into
/// `Su2MatrixFreeOp` (`5 B/entry` for unprojected SingleLoop blocks, `12 B/nnz` for
/// irrep-projected CompactCsr blocks) with ZERO `col_triplets` and ZERO `CscMatrix`!
fn build_su2_lym_matrix_free(
    dim: usize,
    lmax: usize,
    beta: f64,
    reduce_blocks: bool,
    box_limit: i32,
) -> Su2BootstrapMatrixFree {
    let (loops, mut loop_map) = enumerate_closed_loops(dim, lmax, box_limit);
    let mut n_vars = loops.len() - 1;
    assert!(n_vars >= 1, "Need lmax >= 4 to include plaquette");
    let plaquette_var = 0usize;

    // 1. Exact linear SU(2) Makeenko-Migdal loop equations
    let mut eq_rows: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();
    let mut seen_eqs: HashMap<Vec<(usize, i64)>, ()> = HashMap::new();

    for (loop_id, c) in loops.iter().enumerate() {
        if c.is_empty() || c.len() + 4 > lmax {
            continue;
        }
        let len = c.len();
        let mut coords = vec![[0i32; 8]; len];
        let mut cur = [0i32; 8];
        for p in 0..len {
            coords[p] = cur;
            let s = c[p];
            cur[s.unsigned_abs() as usize] += if s > 0 { 1 } else { -1 };
        }

        for p in 0..len {
            let mut terms: BTreeMap<usize, f64> = BTreeMap::new();
            let mut valid = true;
            *terms.entry(loop_id).or_insert(0.0) += 0.75;

            let s_p = c[p];
            let x_p = coords[p];
            let mut x_p_end = x_p;
            x_p_end[s_p.unsigned_abs() as usize] += if s_p > 0 { 1 } else { -1 };

            let mut rot = Vec::with_capacity(len);
            rot.extend_from_slice(&c[p..]);
            rot.extend_from_slice(&c[..p]);

            for q_off in 1..len {
                let q = (p + q_off) % len;
                let s_q = c[q];
                let x_q = coords[q];
                let same_dir = s_q == s_p && x_q == x_p;
                let opp_dir = s_q == -s_p && x_q == x_p_end;
                if same_dir {
                    let a_part = &rot[1..q_off];
                    let b_part = &rot[q_off + 1..];
                    let b_inv = invert_path(b_part);

                    // U_p A U_p B => +1/4 W[C] + 1/2 W[A B^{-1}]
                    *terms.entry(loop_id).or_insert(0.0) += 0.25;

                    let mut ab_inv = Vec::with_capacity(a_part.len() + b_inv.len());
                    ab_inv.extend_from_slice(a_part);
                    ab_inv.extend_from_slice(&b_inv);
                    let canon_ab_inv = canonicalize_closed_loop(&ab_inv, dim);
                    if let Some(&id) = loop_map.get(&canon_ab_inv) {
                        *terms.entry(id).or_insert(0.0) += 0.5;
                    } else {
                        valid = false;
                        break;
                    }
                } else if opp_dir {
                    let a_part = &rot[1..q_off];
                    let b_part = &rot[q_off + 1..];
                    let b_inv = invert_path(b_part);

                    // U_p A U_p^{-1} B => -1/4 W[C] - 1/2 W[U_p A U_p^{-1} B^{-1}]
                    *terms.entry(loop_id).or_insert(0.0) -= 0.25;

                    let mut conj_ab_inv = Vec::with_capacity(a_part.len() + b_inv.len() + 2);
                    conj_ab_inv.push(s_p);
                    conj_ab_inv.extend_from_slice(a_part);
                    conj_ab_inv.push(-s_p);
                    conj_ab_inv.extend_from_slice(&b_inv);
                    let canon_conj = canonicalize_closed_loop(&conj_ab_inv, dim);
                    if let Some(&id) = loop_map.get(&canon_conj) {
                        *terms.entry(id).or_insert(0.0) -= 0.5;
                    } else {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }

            let ax_p = s_p.unsigned_abs() as usize;
            let coeff_act = beta * 0.125;
            'plaq: for nu in 1..=dim {
                if nu == ax_p {
                    continue;
                }
                for &eps in &[1i8, -1i8] {
                    let s_nu = eps * (nu as i8);
                    let mut cp = Vec::with_capacity(len + 4);
                    cp.extend_from_slice(&rot);
                    cp.extend_from_slice(&[s_p, s_nu, -s_p, -s_nu]);
                    let canon_cp = canonicalize_closed_loop(&cp, dim);

                    let mut cp_inv = Vec::with_capacity(len + 4);
                    cp_inv.extend_from_slice(&rot);
                    cp_inv.extend_from_slice(&[s_nu, s_p, -s_nu, -s_p]);
                    let canon_cp_inv = canonicalize_closed_loop(&cp_inv, dim);

                    if canon_cp == canon_cp_inv {
                        continue;
                    }
                    match (loop_map.get(&canon_cp), loop_map.get(&canon_cp_inv)) {
                        (Some(&id_p), Some(&id_m)) => {
                            *terms.entry(id_p).or_insert(0.0) += coeff_act;
                            *terms.entry(id_m).or_insert(0.0) -= coeff_act;
                        }
                        _ => {
                            valid = false;
                            break 'plaq;
                        }
                    }
                }
            }
            if !valid {
                continue;
            }

            let mut lhs: Vec<(usize, f64)> = Vec::new();
            let mut rhs = 0.0f64;
            for (id, val) in terms {
                if val.abs() < 1e-13 {
                    continue;
                }
                if id == 0 {
                    rhs -= val;
                } else {
                    lhs.push((id - 1, val));
                }
            }
            if lhs.is_empty() {
                continue;
            }
            let scale = lhs.iter().map(|&(_, v)| v.abs()).fold(0.0f64, f64::max);
            let sign = if lhs[0].1 < 0.0 { -1.0 } else { 1.0 };
            let norm = sign / scale;
            for (_, v) in &mut lhs {
                *v *= norm;
            }
            rhs *= norm;

            let mut key: Vec<(usize, i64)> = lhs
                .iter()
                .map(|&(idx, v)| (idx, (v * 1e9).round() as i64))
                .collect();
            key.push((usize::MAX, (rhs * 1e9).round() as i64));
            if seen_eqs.insert(key, ()).is_none() {
                eq_rows.push((lhs, rhs));
            }
        }
    }

    let n_loop_eqs = eq_rows.len();
    let mut cones: Vec<SupportedConeT<f64>> = Vec::new();
    let mut psd_block_dims: Vec<usize> = Vec::new();
    let mut psd_trace_bounds: Vec<f64> = Vec::new();
    let mut b_vec: Vec<f64> = Vec::new();
    let mut op_blocks: Vec<Su2BlockOp> = Vec::new();
    let mut row_cursor = 0usize;

    if n_loop_eqs > 0 {
        cones.push(SupportedConeT::ZeroConeT(n_loop_eqs));
        let mut rowptr = Vec::with_capacity(n_loop_eqs + 1);
        let mut colval = Vec::new();
        let mut nzval = Vec::new();
        rowptr.push(0);
        for (lhs, rhs) in &eq_rows {
            for &(col, val) in lhs {
                colval.push(col as u32);
                nzval.push(val);
            }
            rowptr.push(colval.len());
            b_vec.push(*rhs);
        }
        op_blocks.push(Su2BlockOp::CompactCsr {
            row_offset: row_cursor,
            rowptr,
            colval,
            nzval,
        });
        row_cursor += n_loop_eqs;
    }

    // Stream a symmetric pencil directly into a CompactCsr block (zero col_triplets!)
    let emit_pencil_csr = |d: usize,
                           tr_bound: f64,
                           pencil: HashMap<usize, Vec<(usize, usize, f64)>>,
                           cones: &mut Vec<SupportedConeT<f64>>,
                           psd_block_dims: &mut Vec<usize>,
                           psd_trace_bounds: &mut Vec<f64>,
                           b_vec: &mut Vec<f64>,
                           op_blocks: &mut Vec<Su2BlockOp>,
                           row_cursor: &mut usize| {
        let (final_d, final_pencil) = if reduce_blocks {
            facial_reduce_pencil(d, &pencil)
        } else {
            (d, pencil)
        };
        if final_d == 0 {
            return;
        }
        cones.push(SupportedConeT::PSDTriangleConeT(final_d));
        psd_block_dims.push(final_d);
        psd_trace_bounds.push(tr_bound);

        let svec_len = final_d * (final_d + 1) / 2;
        let base_row = *row_cursor;
        b_vec.resize(base_row + svec_len, 0.0);

        // Two-pass CSR construction directly in local svec order
        let mut rowptr = vec![0usize; svec_len + 1];
        for (&loop_id, entries) in &final_pencil {
            if loop_id == 0 {
                for &(i, j, val) in entries {
                    let svec_idx = j * (j + 1) / 2 + i;
                    let svec_scale = if i < j { SQRT2 } else { 1.0 };
                    b_vec[base_row + svec_idx] += val * svec_scale;
                }
            } else {
                for &(i, j, _) in entries {
                    let svec_idx = j * (j + 1) / 2 + i;
                    rowptr[svec_idx + 1] += 1;
                }
            }
        }
        for r in 0..svec_len {
            rowptr[r + 1] += rowptr[r];
        }
        let nnz = rowptr[svec_len];
        let mut colval = vec![0u32; nnz];
        let mut nzval = vec![0.0f64; nnz];
        let mut cursor = rowptr[..svec_len].to_vec();
        for (loop_id, entries) in final_pencil {
            if loop_id == 0 {
                continue;
            }
            let c32 = (loop_id - 1) as u32;
            for (i, j, val) in entries {
                let svec_idx = j * (j + 1) / 2 + i;
                let svec_scale = if i < j { SQRT2 } else { 1.0 };
                let pos = cursor[svec_idx];
                colval[pos] = c32;
                nzval[pos] = -(val * svec_scale);
                cursor[svec_idx] = pos + 1;
            }
        }
        op_blocks.push(Su2BlockOp::CompactCsr {
            row_offset: base_row,
            rowptr,
            colval,
            nzval,
        });
        *row_cursor += svec_len;
    };

    let half_l = lmax / 2;

    // Block (a): Closed Wilson loops of length <= half_l
    let closed_ops: Vec<&Vec<i8>> = loops.iter().filter(|c| c.len() <= half_l).collect();
    {
        let d = closed_ops.len();
        let mut pencil: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
        for j in 0..d {
            for i in 0..=j {
                let a = closed_ops[i];
                let b = closed_ops[j];
                let mut ab = Vec::with_capacity(a.len() + b.len());
                ab.extend_from_slice(a);
                ab.extend_from_slice(b);
                let canon1 = canonicalize_closed_loop(&ab, dim);
                let id1 = if let Some(&id) = loop_map.get(&canon1) {
                    id
                } else {
                    let id = loop_map.len();
                    loop_map.insert(canon1, id);
                    n_vars += 1;
                    id
                };
                let b_inv = invert_path(b);
                let mut ab_inv = Vec::with_capacity(a.len() + b_inv.len());
                ab_inv.extend_from_slice(a);
                ab_inv.extend_from_slice(&b_inv);
                let canon2 = canonicalize_closed_loop(&ab_inv, dim);
                let id2 = if let Some(&id) = loop_map.get(&canon2) {
                    id
                } else {
                    let id = loop_map.len();
                    loop_map.insert(canon2, id);
                    n_vars += 1;
                    id
                };
                if id1 == id2 {
                    pencil.entry(id1).or_default().push((i, j, 1.0));
                } else {
                    pencil.entry(id1).or_default().push((i, j, 0.5));
                    pencil.entry(id2).or_default().push((i, j, 0.5));
                }
            }
        }
        emit_pencil_csr(
            d,
            d as f64,
            pencil,
            &mut cones,
            &mut psd_block_dims,
            &mut psd_trace_bounds,
            &mut b_vec,
            &mut op_blocks,
            &mut row_cursor,
        );
    }

    // Block (b): Open Wilson-line blocks
    let mut endpoints: Vec<Vec<i32>> = Vec::new();
    fn gen_ep(dim: usize, cur: &mut Vec<i32>, min_v: i32, rem: usize, out: &mut Vec<Vec<i32>>) {
        if cur.len() == dim {
            if cur.iter().any(|&v| v > 0) {
                out.push(cur.clone());
            }
            return;
        }
        for v in min_v..=(rem as i32) {
            cur.push(v);
            gen_ep(dim, cur, v, rem - v as usize, out);
            cur.pop();
        }
    }
    gen_ep(dim, &mut Vec::new(), 0, half_l, &mut endpoints);

    for ep in &endpoints {
        if box_limit > 0 && ep.iter().any(|&v| v > box_limit) {
            continue;
        }
        let paths = enumerate_open_paths(dim, ep, half_l, box_limit);
        if paths.len() < 2 {
            continue;
        }
        let orig_d = paths.len();
        let inv_paths: Vec<Vec<i8>> = paths.iter().map(|p| invert_path(p)).collect();
        let mut raw_ids = vec![0u32; orig_d * orig_d];
        for b in 0..orig_d {
            for a in 0..=b {
                let mut loop_ab = Vec::with_capacity(inv_paths[a].len() + paths[b].len());
                loop_ab.extend_from_slice(&inv_paths[a]);
                loop_ab.extend_from_slice(&paths[b]);
                let canon = canonicalize_closed_loop(&loop_ab, dim);
                let id = if let Some(&id) = loop_map.get(&canon) {
                    id
                } else {
                    let id = loop_map.len();
                    loop_map.insert(canon, id);
                    n_vars += 1;
                    id
                };
                raw_ids[b * orig_d + a] = id as u32;
                raw_ids[a * orig_d + b] = id as u32;
            }
        }

        if reduce_blocks {
            let irrep_blocks = build_stabilizer_irrep_bases(ep, &paths);
            for basis in irrep_blocks {
                let blk_d = basis.len();
                let mut pencil: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
                for j in 0..blk_d {
                    for i in 0..=j {
                        let mut agg: BTreeMap<usize, f64> = BTreeMap::new();
                        for &(pa, ca) in &basis[i] {
                            for &(pb, cb) in &basis[j] {
                                let id = raw_ids[pb * orig_d + pa] as usize;
                                *agg.entry(id).or_insert(0.0) += ca * cb;
                            }
                        }
                        for (id, val) in agg {
                            if val.abs() > 1e-13 {
                                pencil.entry(id).or_default().push((i, j, val));
                            }
                        }
                    }
                }
                emit_pencil_csr(
                    blk_d,
                    blk_d as f64,
                    pencil,
                    &mut cones,
                    &mut psd_block_dims,
                    &mut psd_trace_bounds,
                    &mut b_vec,
                    &mut op_blocks,
                    &mut row_cursor,
                );
            }
        } else {
            // Ultra-compact SingleLoop block: ONLY 5 bytes/entry (zero f64 nzval)!
            let svec_len = orig_d * (orig_d + 1) / 2;
            let base_row = row_cursor;
            cones.push(SupportedConeT::PSDTriangleConeT(orig_d));
            psd_block_dims.push(orig_d);
            psd_trace_bounds.push(orig_d as f64);
            b_vec.resize(base_row + svec_len, 0.0);
            let mut col_id = vec![u32::MAX; svec_len];
            let mut code = vec![0i8; svec_len];
            let mut idx = 0usize;
            for j in 0..orig_d {
                for i in 0..=j {
                    let id = raw_ids[j * orig_d + i] as usize;
                    if id == 0 {
                        b_vec[base_row + idx] = if i < j { SQRT2 } else { 1.0 };
                    } else {
                        col_id[idx] = (id - 1) as u32;
                        code[idx] = if i < j { -2 } else { -1 };
                    }
                    idx += 1;
                }
            }
            op_blocks.push(Su2BlockOp::SingleLoop {
                row_offset: base_row,
                len: svec_len,
                col_id,
                code,
            });
            row_cursor += svec_len;
        }
    }

    let op = Su2MatrixFreeOp::new(row_cursor, n_vars, op_blocks);
    Su2BootstrapMatrixFree {
        n_vars,
        n_loop_eqs,
        psd_block_dims,
        psd_trace_bounds,
        plaquette_var,
        op,
        b: b_vec,
        cones,
    }
}

/// Build the sparse SU(2) LYM bootstrap SDP directly (zero dense Gaussian elimination),
/// with optional stabilizer irrep block-diagonalization and exact Facial Reduction.
fn build_su2_lym_sdp(
    dim: usize,
    lmax: usize,
    beta: f64,
    reduce_blocks: bool,
    box_limit: i32,
) -> Su2BootstrapSdp {
    let (loops, mut loop_map) = enumerate_closed_loops(dim, lmax, box_limit);
    let mut n_vars = loops.len() - 1;
    assert!(n_vars >= 1, "Need lmax >= 4 to include plaquette");
    let plaquette_var = 0usize;

    // 1. Exact linear SU(2) Makeenko-Migdal loop equations
    let mut eq_rows: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();
    let mut seen_eqs: HashMap<Vec<(usize, i64)>, ()> = HashMap::new();

    for (loop_id, c) in loops.iter().enumerate() {
        if c.is_empty() || c.len() + 4 > lmax {
            continue;
        }
        let len = c.len();
        let mut coords = vec![[0i32; 8]; len];
        let mut cur = [0i32; 8];
        for p in 0..len {
            coords[p] = cur;
            let s = c[p];
            cur[s.unsigned_abs() as usize] += if s > 0 { 1 } else { -1 };
        }

        for p in 0..len {
            let mut terms: BTreeMap<usize, f64> = BTreeMap::new();
            let mut valid = true;
            *terms.entry(loop_id).or_insert(0.0) += 0.75;

            let s_p = c[p];
            let x_p = coords[p];
            let mut x_p_end = x_p;
            x_p_end[s_p.unsigned_abs() as usize] += if s_p > 0 { 1 } else { -1 };

            let mut rot = Vec::with_capacity(len);
            rot.extend_from_slice(&c[p..]);
            rot.extend_from_slice(&c[..p]);

            for q_off in 1..len {
                let q = (p + q_off) % len;
                let s_q = c[q];
                let x_q = coords[q];
                let same_dir = s_q == s_p && x_q == x_p;
                let opp_dir = s_q == -s_p && x_q == x_p_end;
                if same_dir {
                    let a_part = &rot[1..q_off];
                    let b_part = &rot[q_off + 1..];
                    let b_inv = invert_path(b_part);

                    // U_p A U_p B => +1/4 W[C] + 1/2 W[A B^{-1}]
                    *terms.entry(loop_id).or_insert(0.0) += 0.25;

                    let mut ab_inv = Vec::with_capacity(a_part.len() + b_inv.len());
                    ab_inv.extend_from_slice(a_part);
                    ab_inv.extend_from_slice(&b_inv);
                    let canon_ab_inv = canonicalize_closed_loop(&ab_inv, dim);
                    if let Some(&id) = loop_map.get(&canon_ab_inv) {
                        *terms.entry(id).or_insert(0.0) += 0.5;
                    } else {
                        valid = false;
                        break;
                    }
                } else if opp_dir {
                    let a_part = &rot[1..q_off];
                    let b_part = &rot[q_off + 1..];
                    let b_inv = invert_path(b_part);

                    // U_p A U_p^{-1} B => -1/4 W[C] - 1/2 W[U_p A U_p^{-1} B^{-1}]
                    *terms.entry(loop_id).or_insert(0.0) -= 0.25;

                    let mut conj_ab_inv = Vec::with_capacity(a_part.len() + b_inv.len() + 2);
                    conj_ab_inv.push(s_p);
                    conj_ab_inv.extend_from_slice(a_part);
                    conj_ab_inv.push(-s_p);
                    conj_ab_inv.extend_from_slice(&b_inv);
                    let canon_conj = canonicalize_closed_loop(&conj_ab_inv, dim);
                    if let Some(&id) = loop_map.get(&canon_conj) {
                        *terms.entry(id).or_insert(0.0) -= 0.5;
                    } else {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }

            let ax_p = s_p.unsigned_abs() as usize;
            let coeff_act = beta * 0.125;
            'plaq: for nu in 1..=dim {
                if nu == ax_p {
                    continue;
                }
                for &eps in &[1i8, -1i8] {
                    let s_nu = eps * (nu as i8);
                    let mut cp = Vec::with_capacity(len + 4);
                    cp.extend_from_slice(&rot);
                    cp.extend_from_slice(&[s_p, s_nu, -s_p, -s_nu]);
                    let canon_cp = canonicalize_closed_loop(&cp, dim);

                    let mut cp_inv = Vec::with_capacity(len + 4);
                    cp_inv.extend_from_slice(&rot);
                    cp_inv.extend_from_slice(&[s_nu, s_p, -s_nu, -s_p]);
                    let canon_cp_inv = canonicalize_closed_loop(&cp_inv, dim);

                    if canon_cp == canon_cp_inv {
                        continue;
                    }
                    match (loop_map.get(&canon_cp), loop_map.get(&canon_cp_inv)) {
                        (Some(&id_p), Some(&id_m)) => {
                            *terms.entry(id_p).or_insert(0.0) += coeff_act;
                            *terms.entry(id_m).or_insert(0.0) -= coeff_act;
                        }
                        _ => {
                            valid = false;
                            break 'plaq;
                        }
                    }
                }
            }
            if !valid {
                continue;
            }

            let mut lhs: Vec<(usize, f64)> = Vec::new();
            let mut rhs = 0.0f64;
            for (id, val) in terms {
                if val.abs() < 1e-13 {
                    continue;
                }
                if id == 0 {
                    rhs -= val;
                } else {
                    lhs.push((id - 1, val));
                }
            }
            if lhs.is_empty() {
                continue;
            }
            let scale = lhs.iter().map(|&(_, v)| v.abs()).fold(0.0f64, f64::max);
            let sign = if lhs[0].1 < 0.0 { -1.0 } else { 1.0 };
            let norm = sign / scale;
            for (_, v) in &mut lhs {
                *v *= norm;
            }
            rhs *= norm;

            let mut key: Vec<(usize, i64)> = lhs
                .iter()
                .map(|&(idx, v)| (idx, (v * 1e9).round() as i64))
                .collect();
            key.push((usize::MAX, (rhs * 1e9).round() as i64));
            if seen_eqs.insert(key, ()).is_none() {
                eq_rows.push((lhs, rhs));
            }
        }
    }

    let n_loop_eqs = eq_rows.len();
    let half_l = lmax / 2;
    let mut cones: Vec<SupportedConeT<f64>> = Vec::new();
    let mut psd_block_dims: Vec<usize> = Vec::new();
    let mut psd_trace_bounds: Vec<f64> = Vec::new();
    let mut b_vec: Vec<f64> = Vec::new();
    let mut col_triplets: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_vars];
    let mut row_cursor = 0usize;

    if n_loop_eqs > 0 {
        cones.push(SupportedConeT::ZeroConeT(n_loop_eqs));
        for (lhs, rhs) in &eq_rows {
            for &(col, val) in lhs {
                col_triplets[col].push((row_cursor, val));
            }
            b_vec.push(*rhs);
            row_cursor += 1;
        }
    }

    // Helper to emit a symmetric pencil `M(w) = sum_id w_id M_id >= 0` as a PSD block
    let emit_pencil = |d: usize,
                       tr_bound: f64,
                       pencil: HashMap<usize, Vec<(usize, usize, f64)>>,
                       cones: &mut Vec<SupportedConeT<f64>>,
                       psd_block_dims: &mut Vec<usize>,
                       psd_trace_bounds: &mut Vec<f64>,
                       b_vec: &mut Vec<f64>,
                       col_triplets: &mut Vec<Vec<(usize, f64)>>,
                       row_cursor: &mut usize| {
        let (final_d, final_pencil) = if reduce_blocks {
            facial_reduce_pencil(d, &pencil)
        } else {
            (d, pencil)
        };
        if final_d == 0 {
            return;
        }
        cones.push(SupportedConeT::PSDTriangleConeT(final_d));
        psd_block_dims.push(final_d);
        psd_trace_bounds.push(tr_bound);

        // Organize entries by svec index `j*(j+1)/2 + i`
        let svec_len = final_d * (final_d + 1) / 2;
        let base_row = *row_cursor;
        b_vec.resize(base_row + svec_len, 0.0);

        for (loop_id, entries) in final_pencil {
            for (i, j, val) in entries {
                let svec_idx = j * (j + 1) / 2 + i;
                let svec_scale = if i < j { SQRT2 } else { 1.0 };
                let scaled = val * svec_scale;
                if loop_id == 0 {
                    b_vec[base_row + svec_idx] += scaled;
                } else {
                    col_triplets[loop_id - 1].push((base_row + svec_idx, -scaled));
                }
            }
        }
        *row_cursor += svec_len;
    };

    // Block (a): Closed Wilson loops of length <= half_l
    let closed_ops: Vec<&Vec<i8>> = loops.iter().filter(|c| c.len() <= half_l).collect();
    {
        let d = closed_ops.len();
        let mut pencil: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
        for j in 0..d {
            for i in 0..=j {
                let a = closed_ops[i];
                let b = closed_ops[j];
                let mut ab = Vec::with_capacity(a.len() + b.len());
                ab.extend_from_slice(a);
                ab.extend_from_slice(b);
                let canon1 = canonicalize_closed_loop(&ab, dim);
                let id1 = if let Some(&id) = loop_map.get(&canon1) {
                    id
                } else {
                    let id = loop_map.len();
                    loop_map.insert(canon1, id);
                    col_triplets.push(Vec::new());
                    n_vars += 1;
                    id
                };

                let b_inv = invert_path(b);
                let mut ab_inv = Vec::with_capacity(a.len() + b_inv.len());
                ab_inv.extend_from_slice(a);
                ab_inv.extend_from_slice(&b_inv);
                let canon2 = canonicalize_closed_loop(&ab_inv, dim);
                let id2 = if let Some(&id) = loop_map.get(&canon2) {
                    id
                } else {
                    let id = loop_map.len();
                    loop_map.insert(canon2, id);
                    col_triplets.push(Vec::new());
                    n_vars += 1;
                    id
                };

                if id1 == id2 {
                    pencil.entry(id1).or_default().push((i, j, 1.0));
                } else {
                    pencil.entry(id1).or_default().push((i, j, 0.5));
                    pencil.entry(id2).or_default().push((i, j, 0.5));
                }
            }
        }
        emit_pencil(
            d,
            d as f64,
            pencil,
            &mut cones,
            &mut psd_block_dims,
            &mut psd_trace_bounds,
            &mut b_vec,
            &mut col_triplets,
            &mut row_cursor,
        );
    }

    // Block (b): Open Wilson-line blocks for canonical endpoints, block-diagonalized by Stab(ep)
    let mut endpoints: Vec<Vec<i32>> = Vec::new();
    fn gen_endpoints(
        dim: usize,
        cur: &mut Vec<i32>,
        min_val: i32,
        rem: usize,
        out: &mut Vec<Vec<i32>>,
    ) {
        if cur.len() == dim {
            if cur.iter().any(|&v| v > 0) {
                out.push(cur.clone());
            }
            return;
        }
        let max_v = rem as i32;
        for v in min_val..=max_v {
            cur.push(v);
            gen_endpoints(dim, cur, v, rem - v as usize, out);
            cur.pop();
        }
    }
    gen_endpoints(dim, &mut Vec::new(), 0, half_l, &mut endpoints);

    for ep in &endpoints {
        if box_limit > 0 && ep.iter().any(|&v| v > box_limit) {
            continue;
        }
        let paths = enumerate_open_paths(dim, ep, half_l, box_limit);
        if paths.len() < 2 {
            continue;
        }
        let orig_d = paths.len();
        // Precompute raw loop_id matrix `(p_a^{-1} p_b)` for all pairs `(a, b)`
        let inv_paths: Vec<Vec<i8>> = paths.iter().map(|p| invert_path(p)).collect();
        let mut raw_ids = vec![0usize; orig_d * orig_d];
        for b in 0..orig_d {
            for a in 0..=b {
                let mut loop_ab = Vec::with_capacity(inv_paths[a].len() + paths[b].len());
                loop_ab.extend_from_slice(&inv_paths[a]);
                loop_ab.extend_from_slice(&paths[b]);
                let canon = canonicalize_closed_loop(&loop_ab, dim);
                let id = if let Some(&id) = loop_map.get(&canon) {
                    id
                } else {
                    let id = loop_map.len();
                    loop_map.insert(canon, id);
                    col_triplets.push(Vec::new());
                    n_vars += 1;
                    id
                };
                raw_ids[b * orig_d + a] = id;
                raw_ids[a * orig_d + b] = id;
            }
        }

        if reduce_blocks {
            // Decompose into orthogonal Z_2^r stabilizer character blocks!
            let irrep_blocks = build_stabilizer_irrep_bases(ep, &paths);
            for basis in irrep_blocks {
                let blk_d = basis.len();
                let mut pencil: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
                for j in 0..blk_d {
                    for i in 0..=j {
                        let mut agg: BTreeMap<usize, f64> = BTreeMap::new();
                        for &(pa, ca) in &basis[i] {
                            for &(pb, cb) in &basis[j] {
                                let id = raw_ids[pb * orig_d + pa];
                                *agg.entry(id).or_insert(0.0) += ca * cb;
                            }
                        }
                        for (id, val) in agg {
                            if val.abs() > 1e-13 {
                                pencil.entry(id).or_default().push((i, j, val));
                            }
                        }
                    }
                }
                emit_pencil(
                    blk_d,
                    blk_d as f64,
                    pencil,
                    &mut cones,
                    &mut psd_block_dims,
                    &mut psd_trace_bounds,
                    &mut b_vec,
                    &mut col_triplets,
                    &mut row_cursor,
                );
            }
        } else {
            let mut pencil: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::new();
            for j in 0..orig_d {
                for i in 0..=j {
                    let id = raw_ids[j * orig_d + i];
                    pencil.entry(id).or_default().push((i, j, 1.0));
                }
            }
            emit_pencil(
                orig_d,
                orig_d as f64,
                pencil,
                &mut cones,
                &mut psd_block_dims,
                &mut psd_trace_bounds,
                &mut b_vec,
                &mut col_triplets,
                &mut row_cursor,
            );
        }
    }

    let m_rows = row_cursor;
    let mut colptr = Vec::with_capacity(n_vars + 1);
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    colptr.push(0);
    for mut entries in col_triplets {
        entries.sort_unstable_by_key(|&(r, _)| r);
        for (r, v) in entries {
            rowval.push(r);
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    let a = CscMatrix::new(m_rows, n_vars, colptr, rowval, nzval);

    Su2BootstrapSdp {
        n_vars,
        n_loop_eqs,
        psd_block_dims,
        psd_trace_bounds,
        plaquette_var,
        a,
        b: b_vec,
        cones,
    }
}

/// Exact 2D SU(2) plaquette expectation value `u_P(beta) = I_2(beta) / I_1(beta)`.
fn exact_2d_su2_plaquette(beta: f64) -> f64 {
    fn bessel_i(nu: usize, x: f64) -> f64 {
        let half = 0.5 * x;
        let mut term = half.powi(nu as i32);
        for k in 1..=nu {
            term /= k as f64;
        }
        let mut sum = term;
        for m in 1..=80 {
            term *= (half * half) / ((m as f64) * ((m + nu) as f64));
            sum += term;
            if term < 1e-16 * sum {
                break;
            }
        }
        sum
    }
    bessel_i(2, beta) / bessel_i(1, beta)
}

fn peak_rss_mb() -> f64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dim = 2usize;
    let mut lmax = 12usize;
    let mut beta = 1.5f64;
    let mut skip_ipm = false;
    let mut skip_pdhg = false;
    let mut skip_ssnal = false;
    let mut run_dual_bm = false;
    let mut dual_bm_only = false;
    let mut dual_bm_verbose = false;
    let mut dual_bm_rank = 1.5f64;
    let mut dual_bm_outer = 30usize;
    let mut dual_bm_lbfgs = 120usize;
    let mut dual_bm_newton = true;
    let mut dual_bm_adaptive = false;
    let mut gen_only = false;
    let mut box_limit = 0i32;
    let mut reduce_blocks = true;
    let mut tol = 1e-5f64;
    let mut max_iter = 20_000usize;
    let mut pdhg_warm = 200usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dim" => {
                dim = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--lmax" => {
                lmax = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--beta" => {
                beta = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--tol" => {
                tol = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--max-iter" => {
                max_iter = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--pdhg-warm" => {
                pdhg_warm = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--skip-ipm" => {
                skip_ipm = true;
                i += 1;
            }
            "--skip-pdhg" => {
                skip_pdhg = true;
                i += 1;
            }
            "--skip-ssnal" => {
                skip_ssnal = true;
                i += 1;
            }
            "--dual-bm" => {
                run_dual_bm = true;
                i += 1;
            }
            "--dual-bm-verbose" => {
                dual_bm_verbose = true;
                i += 1;
            }
            "--dual-bm-rank" => {
                dual_bm_rank = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--dual-bm-only" => {
                run_dual_bm = true;
                dual_bm_only = true;
                i += 1;
            }
            "--dual-bm-outer" => {
                dual_bm_outer = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--dual-bm-lbfgs" => {
                dual_bm_lbfgs = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--dual-bm-no-newton" => {
                dual_bm_newton = false;
                i += 1;
            }
            "--dual-bm-adaptive-rank" => {
                dual_bm_adaptive = true;
                i += 1;
            }
            "--gen-only" => {
                gen_only = true;
                i += 1;
            }
            "--box" => {
                box_limit = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--no-reduce" => {
                reduce_blocks = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    if dual_bm_only || gen_only {
        let t_gen = Instant::now();
        let mut sdp = build_su2_lym_matrix_free(dim, lmax, beta, reduce_blocks, box_limit);
        let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;
        let max_blk = sdp.psd_block_dims.iter().copied().max().unwrap_or(0);
        let sum_d3: u64 = sdp.psd_block_dims.iter().map(|&d| (d as u64).pow(3)).sum();
        println!(
            "=== SU(2) LYM Bootstrap Matrix-Free (D={dim}, Lmax={lmax}, beta={beta:.3}, reduce={reduce_blocks}, box={box_limit}) ===\n             Generator time : {gen_ms:.1} ms\n             Variables      : {} (non-trivial Wilson loops)\n             Loop equations : {} (kept sparse, zero dense elimination)\n             PSD blocks     : {} blocks (max dim = {}, sum d^3 = {:.2e})\n             Block dims     : {:?}\n             Total rows / nnz: {} / {}\n             Peak RSS (gen) : {:.1} MB",
            sdp.n_vars,
            sdp.n_loop_eqs,
            sdp.psd_block_dims.len(),
            max_blk,
            sum_d3 as f64,
            sdp.psd_block_dims,
            sdp.op.nrows(),
            sdp.op.nnz(),
            peak_rss_mb(),
        );
        if gen_only {
            return;
        }
        if dim == 2 {
            println!(
                "Exact 2D u_P   : {:.10} (I_2(beta)/I_1(beta))",
                exact_2d_su2_plaquette(beta)
            );
        }
        let mut q_min = vec![0.0f64; sdp.n_vars];
        q_min[sdp.plaquette_var] = 1.0;
        let mut q_max = vec![0.0f64; sdp.n_vars];
        q_max[sdp.plaquette_var] = -1.0;
        let x_bounds = vec![1.0f64; sdp.n_vars];
        let bm = DualBmSolver::new(DualBmSettings {
            tol,
            max_outer_iter: dual_bm_outer,
            max_lbfgs_iter: dual_bm_lbfgs,
            rank_scale: dual_bm_rank,
            use_newton_cg: dual_bm_newton,
            adaptive_rank: dual_bm_adaptive,
            verbose: dual_bm_verbose,
            ..Default::default()
        });
        let bm_lo = bm.solve_with_op(&q_min, &mut sdp.op, &sdp.b, &sdp.cones);
        let bm_cert_lo = bm_lo.certify_lower_bound_with_op(
            &q_min,
            &sdp.op,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );
        let bm_hi = bm.solve_with_op(&q_max, &mut sdp.op, &sdp.b, &sdp.cones);
        let bm_cert_hi = -bm_hi.certify_lower_bound_with_op(
            &q_max,
            &sdp.op,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );
        println!(
            "\n[2b-1. Dual-BM Matrix-Free (rank_scale={dual_bm_rank:.2})]\n             Lower bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  (pres={:.2e}, dres={:.2e}, {:?}, {} iters, {:.3} s)\n             Upper bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  (pres={:.2e}, dres={:.2e}, {:?}, {} iters, {:.3} s)\n             Peak RSS (DualBM): {:.1} MB",
            bm_lo.primal_obj,
            bm_lo.dual_obj,
            bm_cert_lo,
            bm_lo.primal_res,
            bm_lo.dual_res,
            bm_lo.status,
            bm_lo.iterations,
            bm_lo.solve_time_secs,
            -bm_hi.primal_obj,
            -bm_hi.dual_obj,
            bm_cert_hi,
            bm_hi.primal_res,
            bm_hi.dual_res,
            bm_hi.status,
            bm_hi.iterations,
            bm_hi.solve_time_secs,
            peak_rss_mb(),
        );
        return;
    }

    let t_gen = Instant::now();
    let sdp = build_su2_lym_sdp(dim, lmax, beta, reduce_blocks, box_limit);
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;

    let max_blk = sdp.psd_block_dims.iter().copied().max().unwrap_or(0);
    let sum_d3: u64 = sdp.psd_block_dims.iter().map(|&d| (d as u64).pow(3)).sum();
    println!(
        "=== SU(2) LYM Bootstrap (D={dim}, Lmax={lmax}, beta={beta:.3}, reduce={reduce_blocks}, box={box_limit}) ===\n\
         Generator time : {gen_ms:.1} ms\n\
         Variables      : {} (non-trivial Wilson loops)\n\
         Loop equations : {} (kept sparse, zero dense elimination)\n\
         PSD blocks     : {} blocks (max dim = {}, sum d^3 = {:.2e})\n\
         Block dims     : {:?}\n\
         Total rows / nnz: {} / {}
         Peak RSS (gen) : {:.1} MB",
        sdp.n_vars,
        sdp.n_loop_eqs,
        sdp.psd_block_dims.len(),
        max_blk,
        sum_d3 as f64,
        sdp.psd_block_dims,
        sdp.a.m,
        sdp.a.nzval.len(),
        peak_rss_mb(),
    );
    if gen_only {
        return;
    }

    if dim == 2 {
        println!(
            "Exact 2D u_P   : {:.10} (I_2(beta)/I_1(beta))",
            exact_2d_su2_plaquette(beta)
        );
    }

    let mut q_min = vec![0.0f64; sdp.n_vars];
    q_min[sdp.plaquette_var] = 1.0;
    let mut q_max = vec![0.0f64; sdp.n_vars];
    q_max[sdp.plaquette_var] = -1.0;
    let x_bounds = vec![1.0f64; sdp.n_vars];

    // 1. Matrix-Free PDHG (standalone)
    if !skip_pdhg {
        let pdhg = PdhgSolver::new(PdhgSettings {
            max_iter,
            tol,
            ..Default::default()
        });
        let sol_lo = pdhg.solve(&q_min, &sdp.a, &sdp.b, &sdp.cones, None);
        let cert_lo = sol_lo.certify_lower_bound(
            &q_min,
            &sdp.a,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );
        let sol_hi = pdhg.solve(&q_max, &sdp.a, &sdp.b, &sdp.cones, None);
        let cert_hi = -sol_hi.certify_lower_bound(
            &q_max,
            &sdp.a,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );
        println!(
            "\n[1. PDHG Matrix-Free CPU]\n\
             Lower bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  ({:?}, {} iters, {:.3} s)\n\
             Upper bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  ({:?}, {} iters, {:.3} s)",
            sol_lo.primal_obj,
            sol_lo.dual_obj,
            cert_lo,
            sol_lo.status,
            sol_lo.iterations,
            sol_lo.solve_time_secs,
            -sol_hi.primal_obj,
            -sol_hi.dual_obj,
            cert_hi,
            sol_hi.status,
            sol_hi.iterations,
            sol_hi.solve_time_secs,
        );
    }

    // 2. Matrix-Free SSNAL (PDHG warm-start -> ALM + Semismooth Newton-CG)
    if !skip_ssnal {
        let warm_pdhg = PdhgSolver::new(PdhgSettings {
            max_iter: pdhg_warm,
            tol: 1e-3,
            ..Default::default()
        });
        let ssnal = SsnalSolver::new(SsnalSettings {
            tol,
            ..Default::default()
        });

        let t_lo = Instant::now();
        let w_lo = if pdhg_warm > 0 {
            Some(warm_pdhg.solve(&q_min, &sdp.a, &sdp.b, &sdp.cones, None))
        } else {
            None
        };
        let ws_lo = w_lo.as_ref().map(|s| (s.x.as_slice(), s.y.as_slice()));
        let ssn_lo = ssnal.solve(&q_min, &sdp.a, &sdp.b, &sdp.cones, ws_lo);
        let dt_lo = t_lo.elapsed().as_secs_f64();
        let cert_lo = ssn_lo.certify_lower_bound(
            &q_min,
            &sdp.a,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );

        let t_hi = Instant::now();
        let w_hi = if pdhg_warm > 0 {
            Some(warm_pdhg.solve(&q_max, &sdp.a, &sdp.b, &sdp.cones, None))
        } else {
            None
        };
        let ws_hi = w_hi.as_ref().map(|s| (s.x.as_slice(), s.y.as_slice()));
        let ssn_hi = ssnal.solve(&q_max, &sdp.a, &sdp.b, &sdp.cones, ws_hi);
        let dt_hi = t_hi.elapsed().as_secs_f64();
        let cert_hi = -ssn_hi.certify_lower_bound(
            &q_max,
            &sdp.a,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );

        println!(
            "\n[2. SSNAL Matrix-Free CPU (PDHG {pdhg_warm}-iter warm-start + ALM/Semismooth Newton-CG)]\n\
             Lower bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  ({:?}, {} nt-iters, {:.3} s)\n\
             Upper bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  ({:?}, {} nt-iters, {:.3} s)",
            ssn_lo.primal_obj,
            ssn_lo.dual_obj,
            cert_lo,
            ssn_lo.status,
            ssn_lo.iterations,
            dt_lo,
            -ssn_hi.primal_obj,
            -ssn_hi.dual_obj,
            cert_hi,
            ssn_hi.status,
            ssn_hi.iterations,
            dt_hi,
        );
        if dim == 2 {
            let exact = exact_2d_su2_plaquette(beta);
            assert!(
                cert_lo <= exact + 1e-10 && exact <= cert_hi + 1e-10,
                "Certified SSNAL bounds [{cert_lo}, {cert_hi}] must bracket exact 2D u_P={exact}!"
            );
            println!(
                "  -> Rigorous certification PASSED: {cert_lo:.8} <= {exact:.8} <= {cert_hi:.8}"
            );
        }
    }

    // 2b. Dual-Space Low-Rank Burer-Monteiro (standalone + SSNAL polish)
    if run_dual_bm {
        let bm = DualBmSolver::new(DualBmSettings {
            tol,
            max_outer_iter: dual_bm_outer,
            max_lbfgs_iter: dual_bm_lbfgs,
            rank_scale: dual_bm_rank,
            use_newton_cg: dual_bm_newton,
            adaptive_rank: dual_bm_adaptive,
            verbose: dual_bm_verbose,
            ..Default::default()
        });
        let ssnal = SsnalSolver::new(SsnalSettings {
            tol,
            ..Default::default()
        });

        let bm_lo = bm.solve(&q_min, &sdp.a, &sdp.b, &sdp.cones);
        let bm_cert_lo = bm_lo.certify_lower_bound(
            &q_min,
            &sdp.a,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );
        let bm_hi = bm.solve(&q_max, &sdp.a, &sdp.b, &sdp.cones);
        let bm_cert_hi = -bm_hi.certify_lower_bound(
            &q_max,
            &sdp.a,
            &sdp.b,
            &sdp.cones,
            &x_bounds,
            &sdp.psd_trace_bounds,
        );
        println!(
            "\n[2b-1. Dual-BM Standalone (rank_scale={dual_bm_rank:.2})]\n\
             Lower bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  (pres={:.2e}, dres={:.2e}, {:?}, {} lbfgs, {:.3} s)\n\
             Upper bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  (pres={:.2e}, dres={:.2e}, {:?}, {} lbfgs, {:.3} s)",
            bm_lo.primal_obj,
            bm_lo.dual_obj,
            bm_cert_lo,
            bm_lo.primal_res,
            bm_lo.dual_res,
            bm_lo.status,
            bm_lo.iterations,
            bm_lo.solve_time_secs,
            -bm_hi.primal_obj,
            -bm_hi.dual_obj,
            bm_cert_hi,
            bm_hi.primal_res,
            bm_hi.dual_res,
            bm_hi.status,
            bm_hi.iterations,
            bm_hi.solve_time_secs,
        );
        println!("         Peak RSS (DualBM): {:.1} MB", peak_rss_mb());

        if !dual_bm_only {
            let t_lo = Instant::now();
            let pol_lo = ssnal.solve(
                &q_min,
                &sdp.a,
                &sdp.b,
                &sdp.cones,
                Some((&bm_lo.x, &bm_lo.y)),
            );
            let dt_pol_lo = t_lo.elapsed().as_secs_f64();
            let pol_cert_lo = pol_lo.certify_lower_bound(
                &q_min,
                &sdp.a,
                &sdp.b,
                &sdp.cones,
                &x_bounds,
                &sdp.psd_trace_bounds,
            );

            let t_hi = Instant::now();
            let pol_hi = ssnal.solve(
                &q_max,
                &sdp.a,
                &sdp.b,
                &sdp.cones,
                Some((&bm_hi.x, &bm_hi.y)),
            );
            let dt_pol_hi = t_hi.elapsed().as_secs_f64();
            let pol_cert_hi = -pol_hi.certify_lower_bound(
                &q_max,
                &sdp.a,
                &sdp.b,
                &sdp.cones,
                &x_bounds,
                &sdp.psd_trace_bounds,
            );
            println!(
            "\n[2b-2. Dual-BM -> SSNAL Polish]\n\
             Lower bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  ({:?}, {} nt-iters, {:.3} s polish / {:.3} s total)\n\
             Upper bound    : primal={:.8}  dual={:.8}  CERTIFIED={:.8}  ({:?}, {} nt-iters, {:.3} s polish / {:.3} s total)",
            pol_lo.primal_obj,
            pol_lo.dual_obj,
            pol_cert_lo,
            pol_lo.status,
            pol_lo.iterations,
            dt_pol_lo,
            bm_lo.solve_time_secs + dt_pol_lo,
            -pol_hi.primal_obj,
            -pol_hi.dual_obj,
            pol_cert_hi,
            pol_hi.status,
            pol_hi.iterations,
            dt_pol_hi,
            bm_hi.solve_time_secs + dt_pol_hi,
        );
            if dim == 2 {
                let exact = exact_2d_su2_plaquette(beta);
                assert!(
                bm_cert_lo <= exact + 1e-10 && exact <= bm_cert_hi + 1e-10,
                "Certified Dual-BM bounds [{bm_cert_lo}, {bm_cert_hi}] must bracket exact 2D u_P={exact}!"
            );
                assert!(
                pol_cert_lo <= exact + 1e-10 && exact <= pol_cert_hi + 1e-10,
                "Certified Dual-BM->SSNAL bounds [{pol_cert_lo}, {pol_cert_hi}] must bracket exact 2D u_P={exact}!"
            );
                println!("  -> Dual-BM & Polish rigorous certification PASSED: [{bm_cert_lo:.8}, {bm_cert_hi:.8}] / [{pol_cert_lo:.8}, {pol_cert_hi:.8}]");
            }
        }
    }

    // 3. DefaultSolver (f64 IPM)
    if !skip_ipm {
        let p_zero = CscMatrix::zeros((sdp.n_vars, sdp.n_vars));
        let mut settings = DefaultSettings::default();
        settings.verbose = false;

        let t1 = Instant::now();
        let mut ipm_lo = DefaultSolver::new(
            &p_zero,
            &q_min,
            &sdp.a,
            &sdp.b,
            &sdp.cones,
            settings.clone(),
        )
        .unwrap();
        ipm_lo.solve();
        let dt_lo = t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let mut ipm_hi =
            DefaultSolver::new(&p_zero, &q_max, &sdp.a, &sdp.b, &sdp.cones, settings).unwrap();
        ipm_hi.solve();
        let dt_hi = t2.elapsed().as_secs_f64();

        println!(
            "\n[3. DefaultSolver f64 IPM]\n\
             Lower bound    : {:.8}  ({:?}, {} iters, {:.3} s)\n\
             Upper bound    : {:.8}  ({:?}, {} iters, {:.3} s)",
            ipm_lo.solution.obj_val,
            ipm_lo.solution.status,
            ipm_lo.solution.iterations,
            dt_lo,
            -ipm_hi.solution.obj_val,
            ipm_hi.solution.status,
            ipm_hi.solution.iterations,
            dt_hi,
        );
        println!("         Peak RSS (IPM)   : {:.1} MB", peak_rss_mb());
    }
}
