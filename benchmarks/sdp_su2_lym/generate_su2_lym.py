#!/usr/bin/env python3
"""
Self-contained D-dimensional SU(2) Lattice Yang-Mills Wilson-loop SDP generator
parametrized by maximum Wilson-loop length L (Kazakov & Zheng, arXiv:2404.16925).

Physics formulation (D=2 or D=3 hypercubic lattice, coupling beta = 4/g^2):
  - Single-trace real Wilson loops W(C) = (1/2) <Tr U_C>, normalized by W(()) = 1.
  - Exact SU(2) Cayley-Hamilton identity eliminates all multi-trace terms:
        W(C1) W(C2) = 1/2 ( W(C1 C2) + W(C1 C2^-1) ).
  - Exact linear Schwinger-Dyson (loop) equations for every canonical loop C
    whose deformed terms have reduced length <= L.
  - Exact open-path Gram positivity M^(x)_{ab} = W(P_a^-1 P_b) >= 0 at
    representative endpoints x (all non-backtracking paths 0 -> x of length <= L/2),
    block-diagonalized under the exact hypercubic stabilizer group G_x <= B_D
    and reduced onto the exact Slater-interior support (algebraic facial reduction).
  - Exports standard conic JSON readable directly by both SDPX.rs and MOSEK.
"""
import argparse
import itertools
import json
import math
import time
from array import array
from collections import defaultdict
import numpy as np
from scipy.sparse import csc_matrix, eye, issparse


def reduce_word(w):
    st = []
    for s in w:
        if st and st[-1] == -s:
            st.pop()
        else:
            st.append(s)
    return tuple(st)


def reduce_loop(w):
    st = list(reduce_word(w))
    i, j = 0, len(st) - 1
    while i < j and st[i] == -st[j]:
        i += 1
        j -= 1
    return tuple(st[i : j + 1])


def inv_word(w):
    return tuple(-s for s in reversed(w))


class LoopCanonicalizer:
    """Fast O(L^2) exact B_D + cyclic + reversal canonicalizer for Wilson loops."""

    def __init__(self, D):
        self.D = D
        self.cache = {}

    def canonical(self, w):
        w = reduce_loop(w)
        if not w:
            return ()
        res = self.cache.get(w)
        if res is not None:
            return res
        n = len(w)
        inv = inv_word(w)
        best = None
        for base in (w, inv):
            dbl = base + base
            for shift in range(n):
                seq = dbl[shift : shift + n]
                axis_map = {}
                next_axis = 1
                out = []
                for s in seq:
                    a = abs(s)
                    v = axis_map.get(a)
                    if v is None:
                        v = next_axis if s > 0 else -next_axis
                        axis_map[a] = v
                        next_axis += 1
                    out.append(v if s > 0 else -v)
                cand = tuple(out)
                if best is None or cand < best:
                    best = cand
        self.cache[w] = best
        return best


def step_vec(s, D):
    v = [0] * D
    v[abs(s) - 1] = 1 if s > 0 else -1
    return tuple(v)


def sd_equation(loop, pos, D, beta, canon):
    """Exact linear SU(2) Schwinger-Dyson equation varying link `pos` of `loop`."""
    C = loop[pos:] + loop[:pos]
    e = C[0]
    R = C[1:]
    e_vec = step_vec(e, D)
    start0 = (0,) * D
    end0 = e_vec
    undir0 = (min(start0, end0), max(start0, end0))

    terms = defaultdict(float)
    terms[canon.canonical(C)] += 1.5

    cur = end0
    for idx, s in enumerate(R):
        sv = step_vec(s, D)
        nxt = tuple(x + y for x, y in zip(cur, sv))
        undir = (min(cur, nxt), max(cur, nxt))
        if undir == undir0:
            A = R[:idx]
            B = R[idx + 1 :]
            if s == e:
                terms[canon.canonical(C)] += 0.5
                terms[canon.canonical(A + inv_word(B))] += 1.0
            else:
                terms[canon.canonical(C)] -= 0.5
                terms[canon.canonical((e,) + A + (-e,) + inv_word(B))] -= 1.0
        cur = nxt

    for d in range(1, D + 1):
        if d == abs(e):
            continue
        for sgn in (1, -1):
            perp = sgn * d
            p = (e, perp, -e, -perp)
            terms[canon.canonical(C + p)] += 0.25 * beta
            terms[canon.canonical(C + inv_word(p))] -= 0.25 * beta

    return {k: v for k, v in terms.items() if abs(v) > 1e-14}


def generate_paths_by_endpoint(D, half_len, endpoints=None):
    """Group non-backtracking walks by endpoint in breadth-first order."""
    steps = []
    for d in range(1, D + 1):
        steps.extend((d, -d))
    by_end = defaultdict(list)
    origin = (0,) * D
    by_end[origin].append(())
    frontier = [((), origin)]
    for length in range(1, half_len + 1):
        remaining = half_len - length
        nxt = []
        for w, pos in frontier:
            last = w[-1] if w else 0
            for s in steps:
                if s == -last:
                    continue
                ax = abs(s) - 1
                npos = list(pos)
                npos[ax] += 1 if s > 0 else -1
                npos = tuple(npos)
                keep = endpoints is None or npos in endpoints
                # Every additional link changes Manhattan distance by one.
                # Prune only when no requested endpoint can still be reached.
                if not keep and (not remaining or all(
                    sum(abs(x - y) for x, y in zip(npos, target)) > remaining
                    for target in endpoints
                )):
                    continue
                nw = w + (s,)
                if keep:
                    by_end[npos].append(nw)
                if remaining:
                    nxt.append((nw, npos))
        frontier = nxt
    return by_end


def hypercubic_stabilizer(endpoint):
    """Return all signed-permutation matrices (as step maps) fixing `endpoint`."""
    D = len(endpoint)
    stab = []
    for perm in itertools.permutations(range(D)):
        for signs in itertools.product((-1, 1), repeat=D):
            img = tuple(signs[k] * endpoint[perm[k]] for k in range(D))
            if img == endpoint:
                # Build step map: step ±(k+1) -> ±signs[new_ax]*(new_ax+1)
                # Since (g v)_i = signs[i] * v_{perm[i]}, basis vector e_j maps to signs[i]*e_i where perm[i]=j
                smap = {}
                for i in range(D):
                    j = perm[i]
                    smap[j + 1] = signs[i] * (i + 1)
                    smap[-(j + 1)] = -signs[i] * (i + 1)
                # Also store matrix for irrep classification
                mat = np.zeros((D, D), dtype=int)
                for i in range(D):
                    mat[i, perm[i]] = signs[i]
                stab.append((smap, mat))
    return stab


def apply_smap(path, smap):
    return tuple(smap[s] for s in path)


def orbit_actions(paths, stab):
    """Return sorted orbits and their shared, orbit-local group actions."""
    maps = [smap for smap, _ in stab]
    axes = range(1, len(maps[0]) // 2 + 1)
    index = {tuple(g[d] for d in axes): i for i, g in enumerate(maps)}
    product = np.array([[index[tuple(g[h[d]] for d in axes)] for h in maps]
                        for g in maps], dtype=np.intp)
    # If q = h(p), then g(q) = (gh)(p). Transform just one word per
    # orbit, even when several elements represent the same path.
    by_path = {p: i for i, p in enumerate(paths)}
    visited = np.zeros(len(paths), dtype=bool)
    orbits, actions, codes = [], [], {}
    for i, path in enumerate(paths):
        if visited[i]:
            continue
        image = [by_path[apply_smap(path, g)] for g in maps]
        orb, first, local = np.unique(image, return_index=True, return_inverse=True)
        visited[orb] = True
        action = local[product[:, first]]
        code = codes.setdefault(action.tobytes(), len(actions))
        if code == len(actions):
            actions.append(action)
        orbits.append((orb, code))
    return orbits, actions


def irrep_projectors_from_stabilizer(paths, stab, *, sparse=False):
    """
    Build real orthogonal symmetry-adapted basis blocks Q_alpha using exact
    irreducible representations for B_3 (|G|=48), D_4 (|G|=8), Z_2 x Z_2 (|G|=4),
    Z_2 (|G|=2), or trivial (|G|=1).
    Each returned Q_alpha has shape (len(paths), m_alpha) with orthonormal columns
    such that Q_alpha^T M Q_alpha is an independent PSD block (taking one copy
    per multi-dimensional irrep).
    """
    m = len(paths)
    G = len(stab)
    if G == 1:
        return [eye(m, format="csr") if sparse else np.eye(m)]

    # General exact approach for ANY finite group G acting orthogonally on R^m:
    # We use the exact conjugacy-class / explicit orthogonal irreps for |G| in {2, 4, 8, 16, 48}:
    # First handle D=3 / D=2 standard stabilizer groups explicitly via matrix entries of g!
    D = stab[0][1].shape[0]
    mats = [mat for _, mat in stab]

    # Collect exact (dim, scalar_11(mat)) functions for every real orthogonal irrep of G
    irreps = []
    if G == 2:
        # Trivial (+1) and sign (-1)
        irreps = [
            (1, lambda M: 1.0),
            (1, lambda M: 1.0 if np.array_equal(M, np.eye(D, dtype=int)) else -1.0),
        ]
    elif G == 4:
        # Abelian Z_2 x Z_2: find the 2 generators (non-identity elements)
        non_id = [M for M in mats if not np.array_equal(M, np.eye(D, dtype=int))]
        g1, g2 = non_id[0], non_id[1]
        for s1 in (1.0, -1.0):
            for s2 in (1.0, -1.0):
                def make_chi(s1=s1, s2=s2, g1=g1, g2=g2):
                    def chi(M):
                        if np.array_equal(M, np.eye(D, dtype=int)):
                            return 1.0
                        if np.array_equal(M, g1):
                            return s1
                        if np.array_equal(M, g2):
                            return s2
                        return s1 * s2
                    return chi
                irreps.append((1, make_chi()))
    elif G == 8:
        # D_4 acting on the 2 orthogonal axes perpendicular to the fixed axis (or D=2 full B_2!)
        if D == 2:
            sub = lambda M: M
        else:
            # Find the 2 axes that vary across stab
            var_axes = [a for a in range(D) if any(M[a, a] != 1 for M in mats)]
            sub = lambda M, va=var_axes: M[np.ix_(va, va)]
        # D_4 irreps on 2x2 signed permutation matrices S = sub(M):
        # A1: 1
        # A2: det(S)
        # B1: +1 if diagonal, -1 if off-diagonal
        # B2: det(S) * B1(S)
        # E (2D): matrix S itself -> (1,1) entry is S[0,0]!
        irreps = [
            (1, lambda M, sub=sub: 1.0),
            (1, lambda M, sub=sub: float(round(np.linalg.det(sub(M))))),
            (1, lambda M, sub=sub: 1.0 if sub(M)[0, 0] != 0 else -1.0),
            (1, lambda M, sub=sub: float(round(np.linalg.det(sub(M)))) * (1.0 if sub(M)[0, 0] != 0 else -1.0)),
            (2, lambda M, sub=sub: float(sub(M)[0, 0])),
        ]
    elif G == 48 and D == 3:
        # Full octahedral group O_h = B_3 (48 elements, 10 real irreps):
        # Every M in O_h splits as M = parity * R where parity = det(M) in {+1, -1}, R in O (det=+1).
        # O (24 elements, isomorphic to S_4) has 5 irreps:
        #   A1 (1D): 1
        #   A2 (1D): sgn(perm of axes)  [note: parity of axis permutation of R]
        #   E  (2D): standard 2D irrep on {(x,y,z): x+y+z=0}, e1=(2,-1,-1)/sqrt(6) -> D_11(R) = (2 R_00^2 - R_01^2 - R_02^2 ... wait: acts on {x^2, y^2, z^2}!)
        #            Specifically, R permutes the 3 squared basis functions (x^2, y^2, z^2) by P_ij = R_ij^2!
        #            In basis u1 = (2x^2 - y^2 - z^2)/sqrt(6), u2 = (y^2 - z^2)/sqrt(2):
        #            D^E_11(R) = u1^T P u1 = (1/6) * (4 P_00 - 2 P_01 - 2 P_02 - 2 P_10 + P_11 + P_12 - 2 P_20 + P_21 + P_22)
        #                      = (3 P_00 - 1) / 2!  (Wait: verify! P is a 3x3 permutation matrix, sum of row/col is 1:
        #                        4P00 - 2(1-P00) - 2(1-P00) + (2 - (1-P00))? Let's compute exact u1^T P u1!)
        #   T1 (3D): R itself -> D^{T1}_11(R) = R[0, 0]
        #   T2 (3D): A2(R) * R -> D^{T2}_11(R) = A2(R) * R[0, 0]
        # Tensor with g (+1) and u (det(M)) gives all 10 irreps of O_h!
        u1 = np.array([2.0, -1.0, -1.0]) / math.sqrt(6.0)

        def perm_sign(R):
            # P_ij = |R_ij| is a 3x3 permutation matrix; its det is the permutation sign!
            return float(round(np.linalg.det(np.abs(R))))

        def d_e_11(R):
            P = np.abs(R).astype(float)
            return float(u1 @ P @ u1)

        base_o = [
            (1, lambda R: 1.0),
            (1, lambda R: perm_sign(R)),
            (2, lambda R: d_e_11(R)),
            (3, lambda R: float(R[0, 0])),
            (3, lambda R: perm_sign(R) * float(R[0, 0])),
        ]
        for parity_exp in (0, 1):
            for dim, fn in base_o:
                def make_oh(pe=parity_exp, f=fn):
                    def d11(M):
                        det = float(round(np.linalg.det(M)))
                        R = M if det > 0 else -M
                        return (det if pe == 1 else 1.0) * f(R)
                    return d11
                irreps.append((dim, make_oh()))
    else:
        # Fallback: no symmetry reduction for unusual stabilizer order
        return [eye(m, format="csr") if sparse else np.eye(m)]

    # Verify sum d_alpha^2 == |G|
    assert sum(d * d for d, _ in irreps) == G, f"Irrep dim check failed for G={G}"

    # Partition paths into disjoint G-orbits so every symmetry-adapted basis
    # vector is supported on a SINGLE orbit (preserving full matrix sparsity!).
    orbits, actions = orbit_actions(paths, stab)
    blocks = []
    v = np.zeros(m)
    total_dim = 0
    for dim, d11 in irreps:
        scale = dim / float(G)
        weights = [scale * d11(mat) for mat in mats]
        # Equal ordered actions give exactly the same small projector.
        # Preserve the group sum and eigenvector order used by the generator.
        bases = []
        for action in actions:
            cols = np.arange(action.shape[1])
            P = np.zeros((len(cols), len(cols)))
            for perm, w in zip(action, weights):
                if abs(w) > 1e-14:
                    P[perm, cols] += w
            vals, vecs = np.linalg.eigh(0.5 * (P + P.T))
            vecs[np.abs(vecs) < 1e-13] = 0.0
            block = []
            for j in np.flatnonzero(vals > 0.5):
                nz = np.flatnonzero(vecs[:, j])
                block.append((nz, vecs[nz, j]))
            bases.append(block)

        indptr, indices, data = [0], [], []
        for orb, code in orbits:
            for support, values in bases[code]:
                nz = orb[support]
                # Keep the original full-length norm and reduction order.
                # Only these entries can be nonzero between calls.
                v[nz] = values
                nrm = np.linalg.norm(v)
                v[nz] = 0.0
                if nrm > 1e-12:
                    indices.extend(nz)
                    data.extend(values / nrm)
                    indptr.append(len(data))
        if len(indptr) > 1:
            Q = csc_matrix((data, indices, indptr), shape=(m, len(indptr) - 1))
            blocks.append(Q.tocsr() if sparse else Q.toarray(order="C"))
            total_dim += dim * Q.shape[1]
    assert total_dim == m, f"Symmetry block decomposition mismatch: {total_dim} != {m}"
    return blocks


def exact_facial_reduction(paths, Q_blocks, D, n_samples=25, seed=12345):
    """
    Evaluate each symmetry-reduced block Q^T M Q on a sum of Haar-random SU(2)
    lattice link configurations (exact algebraic PSD sample!) and project out
    exact algebraic null vectors (eigenvalue < 1e-10) ONLY when a nullspace
    actually exists (preserving orbit sparsity for all full-rank blocks).
    """
    rng = np.random.default_rng(seed)

    def rand_su2():
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        return np.array(
            [[q[0] + 1j * q[3], q[2] + 1j * q[1]], [-q[2] + 1j * q[1], q[0] - 1j * q[3]]],
            dtype=np.complex128,
        )

    m = len(paths)
    # Build sum of exact Gram matrices M_rand[a, b] = sum_s (1/2) Re Tr(U_{P_a}^dag U_{P_b})
    M_sum = np.zeros((m, m), dtype=np.float64)
    for _ in range(n_samples):
        links = {}

        def get_link(pos, s):
            sv = step_vec(s, D)
            nxt = tuple(x + y for x, y in zip(pos, sv))
            if s > 0:
                key = (pos, s)
                U = links.get(key)
                if U is None:
                    U = rand_su2()
                    links[key] = U
                return U, nxt
            else:
                key = (nxt, -s)
                U = links.get(key)
                if U is None:
                    U = rand_su2()
                    links[key] = U
                return U.conj().T, nxt

        Q_mat = np.zeros((m, 4), dtype=np.float64)
        for a, p in enumerate(paths):
            U = np.eye(2, dtype=np.complex128)
            pos = (0,) * D
            for s in p:
                step_u, pos = get_link(pos, s)
                U = U @ step_u
            Q_mat[a, 0] = U[0, 0].real
            Q_mat[a, 1] = U[0, 1].imag
            Q_mat[a, 2] = U[0, 1].real
            Q_mat[a, 3] = U[0, 0].imag
        M_sum += Q_mat @ Q_mat.T
    M_sum /= float(n_samples)

    reduced = []
    for Q in Q_blocks:
        B = Q.T @ M_sum @ Q
        vals, vecs = np.linalg.eigh(0.5 * (B + B.T))
        tol = 1e-10 * max(1.0, float(vals[-1]))
        if vals[0] > tol:
            # Already strictly full rank (Slater-interior): keep sparse orbit basis untouched!
            reduced.append(Q)
        else:
            keep = vals > tol
            if int(np.sum(keep)) > 0:
                Q_new = Q @ vecs[:, keep]
                Q_new[np.abs(Q_new) < 1e-13] = 0.0
                reduced.append(Q_new)
    return reduced


def independent_rows(rows, rhs):
    """Find the first independent rows of [A b] using exact binary64 coefficients.

    Eliminate columns in order of increasing support. Each leading index i
    certifies that row i increases the rank of the first i+1 rows. Column
    operations preserve all prefix ranks, including inconsistent RHS rows.
    Only the index set is used; the original rows never get rescaled.
    """
    columns = defaultdict(dict)
    for i, (row, b) in enumerate(zip(rows, rhs)):
        for j, x in row.items():
            if x:
                columns[j][i] = x
        if b:
            columns[-1][i] = b

    basis = {}
    for col in sorted(columns.values(), key=len):
        # Every finite float has a power-of-two denominator.
        ratios = [(i, *x.as_integer_ratio()) for i, x in col.items()]
        scale = max(d for _, _, d in ratios)
        work = {i: a * (scale // d) for i, a, d in ratios}
        while work:
            i = min(work)
            pivot = basis.get(i)
            if pivot is None:
                basis[i] = work
                break
            if len(pivot) == 1:
                del work[i]
                continue
            a, b = pivot[i], work[i]
            g = math.gcd(a, b)
            a, b = a // g, b // g
            work = {j: v for j in work.keys() | pivot.keys()
                    if (v := a * work.get(j, 0) - b * pivot.get(j, 0))}
            if work:
                g = math.gcd(*work.values())
                if g > 1:
                    work = {j: v // g for j, v in work.items()}
    return sorted(basis)


def filter_independent_sparse_rows(sd_rows, var_idx):
    rows, rhs = [], []
    for eq in sd_rows:
        rows.append({var_idx[k]: float(v) for k, v in eq.items() if k and abs(v) > 1e-14})
        rhs.append(0.0 - float(eq.get((), 0.0)))
    keep = independent_rows(rows, rhs)
    return [rows[i] for i in keep], [rhs[i] for i in keep]


def invariant_pairs(paths, perms, canon):
    """Group unordered path pairs by loop, in first-orbit and group order."""
    m = len(paths)
    # Store adjacent low/high indices, not a dictionary key for each pair.
    code = "H" if m <= 1 << 16 else "I" if m <= 1 << 32 else "Q"
    by_loop = defaultdict(lambda: array(code))
    done = bytearray(m)
    for a, path in enumerate(paths):
        if done[a]:
            continue
        # An earlier first-index orbit covered every pair with either
        # endpoint in that orbit. Within this row, remember stabilizers
        # and group elements that exchange the two endpoints.
        seen = done.copy()
        inverse = inv_word(path)
        for b, other in enumerate(paths):
            if seen[b]:
                continue
            orbit = {}
            for perm in perms:
                i, j = perm[a], perm[b]
                if i == a:
                    seen[j] = 1
                if j == a:
                    seen[i] = 1
                pair = (i, j) if i <= j else (j, i)
                orbit[pair] = None
            pairs = by_loop[canon.canonical(inverse + other)]
            for i, j in orbit:
                pairs.append(i)
                pairs.append(j)
        for perm in perms:
            done[perm[a]] = 1
    return by_loop


def pair_indices(packed):
    it = iter(packed)
    return zip(it, it)


def build_su2_lym_sdp(D, L, beta, objective_sign=1.0, endpoints_mode="primary", facial_check=False):
    """
    Construct the standard conic SDP for D-dimensional SU(2) Lattice Yang-Mills
    at maximum Wilson loop length L and coupling beta = 4/g^2.
      objective_sign = +1.0 -> minimize W_p (lower bound)
      objective_sign = -1.0 -> minimize -W_p (upper bound)
    """
    t0 = time.time()
    assert L % 2 == 0 and L >= 4
    half = L // 2
    canon = LoopCanonicalizer(D)
    if endpoints_mode in ("primary", "origin_link"):
        endpoints = [(0,) * D, (0,) * (D - 1) + (1,)]
        if endpoints_mode == "primary" and half <= 6:
            endpoints.append((0,) * (D - 1) + (2,))
            if D >= 2:
                endpoints.append((0,) * (D - 2) + (1, 1))
        by_end = generate_paths_by_endpoint(D, half, set(endpoints))
    else:
        by_end = generate_paths_by_endpoint(D, half)
        endpoints = sorted(
            [p for p in by_end if all(p[i] <= p[i + 1] for i in range(D - 1)) and p[0] >= 0 and len(by_end[p]) > 1],
            key=lambda p: (sum(p), p),
        )

    # Step 1: Symmetry block-diagonalization + exact algebraic facial reduction
    # Compute pairs_by_loop ONCE per endpoint (reused across all irrep blocks!)
    endpoint_data = []  # list of (ep, paths, Q_red_list, pairs_by_loop)
    loop_set = set()
    plaq_canon = canon.canonical((1, 2, -1, -2))
    loop_set.add(plaq_canon)

    block_info = []
    for ep in endpoints:
        paths = by_end[ep]
        if len(paths) < 2:
            continue
        stab = hypercubic_stabilizer(ep)
        Q_sym = irrep_projectors_from_stabilizer(paths, stab, sparse=not facial_check)
        Q_red = exact_facial_reduction(paths, Q_sym, D) if facial_check else Q_sym
        for Q in Q_red:
            block_info.append((ep, Q.shape[1]))
        idx_map = {p: i for i, p in enumerate(paths)}
        perms = [[idx_map[apply_smap(p, smap)] for p in paths] for smap, _ in stab]
        pairs_by_loop = invariant_pairs(paths, perms, canon)
        for c in pairs_by_loop:
            if c:
                loop_set.add(c)
        endpoint_data.append((ep, paths, Q_red, pairs_by_loop))

    # Step 2: Generate exact linear Schwinger-Dyson equations whose terms ALL stay in loop_set (length <= L)
    # Enumerate candidate loops C of length <= L - 4 from loop_set (and any generated subloops)
    sd_rows = []
    seen_eqs = set()
    cand_loops = sorted([c for c in loop_set if 4 <= len(c) <= L - 4], key=lambda x: (len(x), x))
    for loop in cand_loops:
        for pos in range(len(loop)):
            eq = sd_equation(loop, pos, D, beta, canon)
            # Keep equation iff every loop in eq has length <= L
            if all(len(k) <= L for k in eq):
                # Normalize by largest coeff for deduplication
                max_v = max(abs(v) for v in eq.values())
                key = tuple(sorted((k, round(v / max_v, 10)) for k, v in eq.items()))
                if key not in seen_eqs:
                    seen_eqs.add(key)
                    sd_rows.append(eq)
                    for k in eq:
                        if k:
                            loop_set.add(k)

    # Order variables: x_0 = W(plaquette), then sorted by (length, tuple)
    loops = [plaq_canon] + sorted(loop_set - {plaq_canon}, key=lambda x: (len(x), x))
    var_idx = {c: i for i, c in enumerate(loops)}
    n = len(loops)

    # Step 3: Filter linearly independent Schwinger-Dyson equalities (sparse elimination)
    eq_rows_clean, eq_rhs_clean = filter_independent_sparse_rows(sd_rows, var_idx)

    # Step 4: Assemble standard conic form:
    #   min q^T x  s.t.  A x + s = b,  s in K = ZeroCone(n_eq) x prod_k PSDTriangleCone(d_k)
    #   ZeroCone:  E x + s_0 = rhs, s_0 = 0  =>  A_0 = E, b_0 = rhs
    #   PSD block: M(x) = M_0 + sum_j x_j M_j >= 0
    #              Write as A_k x + s_k = b_k, s_k >= 0  =>  A_k = -svec(M_j), b_k = svec(M_0)
    # The loop map is fixed. Drop cached words before allocating triplets.
    canon.cache.clear()
    rows_A, cols_A, vals_A = array("q"), array("q"), array("d")
    b_list = []
    cones = []

    row_offset = 0
    n_eq = len(eq_rows_clean)
    if n_eq > 0:
        cones.append({"ZeroConeT": n_eq})
        for r, (rdict, rhs_val) in enumerate(zip(eq_rows_clean, eq_rhs_clean)):
            for j, v in rdict.items():
                rows_A.append(row_offset + r)
                cols_A.append(j)
                vals_A.append(v)
            b_list.append(rhs_val)
        row_offset += n_eq

    sqrt2 = math.sqrt(2.0)
    psd_sizes = []
    for _ep, paths, Q_red, pairs_by_loop in endpoint_data:
        m = len(paths)
        for Q in Q_red:
            d = Q.shape[1]
            psd_sizes.append(d)
            cones.append({"PSDTriangleConeT": d})
            svec_len = d * (d + 1) // 2

            # Precompute sparse nonzero lists per row of Q (each orbit row has O(1) nonzeros!)
            row_nz = []
            if issparse(Q):
                for lo, hi in zip(Q.indptr, Q.indptr[1:]):
                    row_nz.append([(int(j), float(v)) for j, v in
                                   zip(Q.indices[lo:hi], Q.data[lo:hi]) if abs(v) > 1e-13])
            else:
                for a in range(m):
                    nz = np.nonzero(np.abs(Q[a]) > 1e-13)[0]
                    row_nz.append([(int(c_i), float(Q[a, c_i])) for c_i in nz])

            # Constant part b_k = svec(Q^T M_0 Q)
            M0 = np.zeros((d, d), dtype=np.float64)
            if () in pairs_by_loop:
                for a, b in pair_indices(pairs_by_loop[()]):
                    ra, rb = row_nz[a], row_nz[b]
                    if not ra or not rb:
                        continue
                    if a == b:
                        for i1, v1 in ra:
                            for i2, v2 in ra:
                                M0[i1, i2] += v1 * v2
                    else:
                        for i1, v1 in ra:
                            for i2, v2 in rb:
                                val = v1 * v2
                                M0[i1, i2] += val
                                M0[i2, i1] += val
            for j in range(d):
                for i in range(j + 1):
                    v = M0[i, j] * (1.0 if i == j else sqrt2)
                    b_list.append(float(v))

            # Variable parts A_k[:, var_idx[c]] = -svec(Q^T M_c Q) using O(1) sparse outer products
            for c, plist in pairs_by_loop.items():
                if not c:
                    continue
                col_j = var_idx[c]
                acc = defaultdict(float)
                for a, b in pair_indices(plist):
                    ra, rb = row_nz[a], row_nz[b]
                    if not ra or not rb:
                        continue
                    if a == b:
                        for i1, v1 in ra:
                            for i2, v2 in ra:
                                if i1 <= i2:
                                    acc[(i1, i2)] += v1 * v2
                    else:
                        for i1, v1 in ra:
                            for i2, v2 in rb:
                                val = v1 * v2
                                if i1 <= i2:
                                    acc[(i1, i2)] += val
                                if i2 <= i1:
                                    acc[(i2, i1)] += val
                for (ii, jj), val in acc.items():
                    v = -val * (1.0 if ii == jj else sqrt2)
                    if abs(v) > 1e-13:
                        idx_local = jj * (jj + 1) // 2 + ii
                        rows_A.append(row_offset + idx_local)
                        cols_A.append(col_j)
                        vals_A.append(float(v))
            row_offset += svec_len

    m_total = row_offset
    A_csc = csc_matrix((vals_A, (rows_A, cols_A)), shape=(m_total, n), dtype=np.float64)
    del rows_A, cols_A, vals_A, endpoint_data
    A_csc.sum_duplicates()
    A_csc.sort_indices()

    q = [0.0] * n
    q[0] = float(objective_sign)

    problem = {
        "P": {"m": n, "n": n, "colptr": [0] * (n + 1), "rowval": [], "nzval": []},
        "q": q,
        "A": {
            "m": m_total,
            "n": n,
            "colptr": A_csc.indptr.tolist(),
            "rowval": A_csc.indices.tolist(),
            "nzval": A_csc.data.tolist(),
        },
        "b": b_list,
        "cones": cones,
    }
    meta = {
        "D": D,
        "L": L,
        "beta": beta,
        "n": n,
        "m": m_total,
        "nnz_A": int(A_csc.nnz),
        "n_eq": n_eq,
        "psd_blocks": sorted(psd_sizes, reverse=True),
        "build_s": round(time.time() - t0, 3),
    }
    return problem, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=3)
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--sign", type=float, default=1.0, help="+1 minimize W_p, -1 maximize W_p")
    ap.add_argument("--mode", type=str, default="primary", choices=["primary", "origin_link", "all"])
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    prob, meta = build_su2_lym_sdp(args.dim, args.L, args.beta, args.sign, args.mode)
    print(json.dumps(meta))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(prob, f)


if __name__ == "__main__":
    main()
