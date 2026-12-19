#!/usr/bin/env python3
"""Finite SU(2) Wilson-loop hierarchy, arXiv:2404.16925, sections 2-4.

One Wilson loop is W(C)=<Tr U(C)>/2. beta=4/g_YM^2. SU(2) trace
identities turn the split terms into single loops, even at finite N.
"""

import argparse
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
from random import Random
from types import SimpleNamespace

import mpmath as mp

if __package__:
    from .irreps import decompose
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from irreps import decompose
from common import Conic, Model, axpy, number, pencil_support, scalar, value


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
        best = None
        # A rotation loses as soon as its first differing normalized
        # direction is larger. Skip its remaining suffix, without sorting
        # all signed permutations or materializing full rotated tuples.
        axes = [0] * (2 * self.D + 1)
        for base in (w, inv_word(w)):
            dbl = base + base
            for shift in range(n):
                table = axes.copy()
                next_axis = 1
                cmp = best is not None
                row = []
                for s in dbl[shift : shift + n]:
                    v = table[s]
                    if not v:
                        v = next_axis
                        next_axis += 1
                        table[s] = v
                        table[-s] = -v
                    if cmp:
                        bound = best[len(row)]
                        if v > bound:
                            break
                        cmp = v == bound
                    row.append(v)
                else:
                    best = tuple(row)
        if len(self.cache) >= 131072:
            self.cache.clear()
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
    # Every coefficient is an integer multiple of 1/(4*denominator(beta)).
    # Work with the integer row throughout; only the homogeneous ratios matter.
    num, den = Q(beta).as_integer_ratio()
    terms = defaultdict(int)
    loop_id = canon.canonical(C)
    terms[loop_id] = 6 * den
    cur = list(step_vec(e, D))
    for i, s in enumerate(R):
        same = s == e and not any(cur)
        cur[abs(s) - 1] += 1 if s > 0 else -1
        if same:
            terms[loop_id] += 2 * den
            terms[canon.canonical(R[:i] + inv_word(R[i + 1 :]))] += 4 * den
        elif s == -e and not any(cur):
            terms[loop_id] -= 2 * den
            terms[canon.canonical((e,) + R[:i] + (-e,) + inv_word(R[i + 1 :]))] -= 4 * den
    if any(cur):
        raise ValueError("a link variation needs a closed lattice walk")
    if num:
        for p in plaquettes(e, D):
            terms[canon.canonical(C + p)] += num
            terms[canon.canonical(C + inv_word(p))] -= num
    return {k: v for k, v in terms.items() if v}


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
                if not keep and (
                    not remaining
                    or all(
                        sum(abs(x - y) for x, y in zip(npos, target)) > remaining for target in endpoints
                    )
                ):
                    continue
                nw = w + (s,)
                if keep:
                    by_end[npos].append(nw)
                if remaining:
                    nxt.append((nw, npos))
        frontier = nxt
    return by_end


def plaquettes(e, D):
    for a in range(1, D + 1):
        if a != abs(e):
            for s in (a, -a):
                yield e, s, -e, -s


def hierarchy(D, level):
    """Rooted lines of minimum SD level <= level (2404.16925, sec. 4.2).

    Inserting the action plaquette with either orientation gives the two
    deformation terms. Vary either end of an edge by acting also on the
    reversed line. Cancel adjacent inverses without moving the open index.
    """
    lines = {(): 0}
    layer = {p for e in range(-D, D + 1) if e for p in plaquettes(e, D)}
    for k in range(1, level + 1):
        layer.difference_update(lines)
        lines.update(dict.fromkeys(layer, k))
        if k == level:
            break
        new = set()
        for path in layer:
            for i, e in enumerate(path):
                for p in plaquettes(e, D):
                    for q in (p, inv_word(p)):
                        v = reduce_word(path[:i] + q + path[i:])
                        new.add(v)
                        new.add(inv_word(v))
        layer = new
    return lines


def confined(path, plane):
    """Positive half-space; boundary endpoints may coincide."""
    height = 0
    for s in path:
        sign = 1 if s > 0 else -1
        if abs(s) == 1:
            height += sign
        elif plane == "diagonal" and abs(s) == 2:
            height -= sign
        if height < 0:
            return False
    return height == 0


def mirror(path, plane):
    if plane == "diagonal":
        return tuple({1: 2, -1: -2, 2: 1, -2: -1}.get(s, s) for s in path)
    if plane == "gram":
        return path
    image = tuple(-s if abs(s) == 1 else s for s in path)
    # The link plane is x_1=-1/2. Connect both ends across that plane.
    return (-1,) + image + (1,) if plane == "link" else image


def frames(D, L, level, mode):
    half = L // 2
    origin = (0,) * D
    link = origin[:-1] + (1,)
    if level:
        lines = hierarchy(D, level)
        closed = sorted(lines, key=lambda w: (lines[w], w))
        by_end = {origin: closed}
    else:
        wanted = {origin, link}
        if mode == "primary" and half <= 6:
            wanted |= {origin[:-1] + (2,), origin[:-2] + (1, 1)}
        by_end = generate_paths_by_endpoint(D, half, None if mode == "all" else wanted)
    for ep in sorted(by_end, key=lambda v: (sum(v), v)):
        if ep[0] < 0 or tuple(sorted(ep)) != ep or len(by_end[ep]) < 2:
            continue
        yield "gram", ep, by_end[ep]
    for plane in ("site", "link", "diagonal"):
        limit = half - (plane == "link")
        paths = [v for v in by_end[origin] if len(v) <= limit and confined(v, plane)]
        if paths:
            yield plane, origin, paths
        # In temporal gauge a half-link is implicit at each endpoint.
        # This sector already tests link positivity at Lambda=1, when two
        # closed plaquettes plus the crossing links would exceed L_max.
        if plane == "link" and limit >= 1:
            if level:
                # Slice a rooted level line at a boundary link. Either
                # orientation supplies a half-path with the same length cap.
                open_paths = {(D,)}
                for w in by_end[origin]:
                    if w and w[-1] == -D and confined(w[:-1], plane):
                        open_paths.add(w[:-1])
                paths = sorted(open_paths, key=lambda w: (len(w), w))
            else:
                paths = [w for w in by_end[link] if len(w) <= limit and confined(w, plane)]
            if paths:
                yield plane, link, paths


class PairOrbits:
    """Apply a signed permutation to both sides before canonicalizing.

    Normalize the left path once. Equal normalized left/right pairs share
    a canonical loop across all copies and all multiplicity spaces.
    """

    def __init__(self, paths, plane, canon):
        self.canon = canon
        self.left = []
        self.right = []
        self.tables = []
        self.cache = {}
        D = canon.D
        self.decode = tuple(i - D for i in range(2 * D + 1))
        for path in paths:
            inv = inv_word(path)
            axes = {}
            for s in inv:
                if abs(s) not in axes:
                    axes[abs(s)] = (len(axes) + 1) * (1 if s > 0 else -1)
            for a in range(1, D + 1):
                axes.setdefault(a, len(axes) + 1)
            op = {**axes, **{-i: -j for i, j in axes.items()}, 0: 0}
            self.left.append(bytes(D + op[s] for s in inv))
            self.tables.append(
                bytes.maketrans(bytes(range(2 * D + 1)), bytes(D + op[s] for s in self.decode))
            )
            self.right.append(bytes(D + s for s in mirror(path, plane)))

    def __call__(self, i, j):
        if i > j:
            i, j = j, i
        key = self.left[i] + self.right[j].translate(self.tables[i])
        if key not in self.cache:
            if len(self.cache) >= 262144:
                self.cache.clear()
            self.cache[key] = self.canon.canonical(tuple(map(self.decode.__getitem__, key)))
        return self.cache[key]


def projected_matrix(vectors, loop):
    """One-sided contraction of an invariant Gram or reflection pencil.

    In one sector P is a product of mutually commuting orthogonal
    projectors. Each primitive integer column u = c P e_i retains its
    original seed i. For M commuting with P and v in ran(P),
        u' M v = c (M v)_i,   c = (u' u) / u_i.
    The ratio need not be integral. Divide after collecting equal loops.
    """
    seeds = [(v.seed, sum(x * x for x in v.values()), v[v.seed]) for v in vectors]

    def element(a, b):
        if len(vectors[a]) < len(vectors[b]):
            a, b = b, a
        i, num, den = seeds[a]
        out = defaultdict(int)
        for j, y in vectors[b].items():
            out[loop(i, j)] += y
        row = {}
        for k, y in out.items():
            if y:
                v, r = divmod(num * y, den)
                if r:
                    raise ArithmeticError("nonintegral invariant projection")
                row[k] = v
        return row

    return [[element(i, j) for i in range(j + 1)] for j in range(len(vectors))]


def common_support(m):
    return pencil_support(m)


def exact_facial_reduction(paths, blocks, D, n_samples=None, seed=12345):
    """Screen exact row dependence using rational unit quaternions.

    Stereographic coordinates give SU(2) link configurations over Q. Work
    modulo a prime and reject poles of the chart. Full rank is a witness,
    but a modular deficiency alone never removes a row. Confirm all such
    candidates on the exact affine pencil, also for reflected products.
    """
    dim = max((len(v) for _, v, _, _ in blocks), default=0)
    count = max(n_samples or 0, (dim + 3) // 4 + 16)
    p = 65521
    rng = Random(seed)

    def draw():
        while True:
            x, y, z = (rng.randrange(p) for _ in range(3))
            r = (x * x + y * y + z * z) % p
            if r + 1 != p:
                t = pow(1 + r, -1, p)
                return ((1 - r) * t % p, 2 * x * t % p, 2 * y * t % p, 2 * z * t % p)

    def sample():
        links = {}
        prefixes = {(): ((0,) * D, (1, 0, 0, 0))}

        def transport(w):
            if w in prefixes:
                return prefixes[w]
            point, (a, x, y, z) = transport(w[:-1])
            end = list(point)
            s = w[-1]
            i = abs(s) - 1
            end[i] += 1 if s > 0 else -1
            end = tuple(end)
            key = (point if s > 0 else end, i)
            if key not in links:
                links[key] = draw()
            b, u, v, w3 = links[key]
            if s < 0:
                u, v, w3 = -u, -v, -w3
            q = (
                (a * b - x * u - y * v - z * w3) % p,
                (a * u + x * b + y * w3 - z * v) % p,
                (a * v + y * b + z * u - x * w3) % p,
                (a * w3 + z * b + x * v - y * u) % p,
            )
            prefixes[w] = end, q
            return end, q

        return [transport(w)[1] for w in paths]

    # Each sample adds at most four coordinates per path.
    samples = [sample() for _ in range(count)]

    def full_rank(vectors):
        if len(vectors) > 4 * count:
            return False
        pivots = {}
        for col in vectors:
            row = [
                sum(c * point[i][j] for i, c in col.items()) % p for point in samples for j in range(4)
            ]
            for i, x in enumerate(row):
                if not x:
                    continue
                if i not in pivots:
                    inv = pow(x, -1, p)
                    pivots[i] = [y * inv % p for y in row[i + 1 :]]
                    break
                for k, y in enumerate(pivots[i], i + 1):
                    row[k] = (row[k] - x * y) % p
            else:
                return False
        return True

    result = []
    for label, vectors, m, meta in blocks:
        if not full_rank(vectors):
            ids = common_support(m)
            m = [[m[j][i] for i in ids[: k + 1]] for k, j in enumerate(ids)]
            vectors = [vectors[i] for i in ids]
        result.append((label, vectors, m, dict(meta, samples=count)))
    return result


def rooted(word):
    """Canonicalize a based walk under signed axis permutations only."""
    axes = [0] * 9
    k = 1
    out = []
    for s in word:
        a = axes[s]
        if not a:
            a = k
            axes[s] = a
            axes[-s] = -a
            k += 1
        out.append(a)
    return tuple(out)


class TruncatedBasis:
    """Test membership of a rooted loop in O(length), including rotations.

    Unknown words share a sentinel on the first pass. A nonzero coefficient
    on it proves the equation leaves the truncation. If outside terms cancel
    in aggregate, recompute the candidate with full canonicalization.
    """

    def __init__(self, loops):
        self.lookup = {(): ()}
        for c in loops:
            for v in (c, inv_word(c)):
                for k in range(len(v)):
                    self.lookup[rooted(v[k:] + v[:k])] = c
        self.missing = False

    def canonical(self, word):
        c = self.lookup.get(rooted(reduce_loop(word)))
        if c is None:
            self.missing = True
        return c


def equations(loops, D, L, beta, canon, strict):
    """Vary rooted links and cut backtracks *before* cancelling inverses."""
    rows = []
    seen = set()
    stats = Counter()
    signed = tuple(e for e in range(-D, D + 1) if e)

    index = TruncatedBasis(loops) if strict else None

    def add(w, kind):
        if index:
            index.missing = False
            eq = sd_equation(w, 0, D, beta, index)
            if not eq or None in eq:
                return
            if index.missing:
                eq = sd_equation(w, 0, D, beta, canon)
        else:
            eq = sd_equation(w, 0, D, beta, canon)
        if not eq or any(len(c) > L or (strict and c and c not in loops) for c in eq):
            return
        first = eq[min(eq)]
        key = tuple(sorted((c, Q(v) / first) for c, v in eq.items()))
        if key in seen:
            return
        seen.add(key)
        rows.append(dict(key))
        stats[kind] += 1

    for c in sorted(loops, key=lambda v: (len(v), v)):
        if not c or len(c) + 4 > L:
            continue
        layer = {rooted(c[k:] + c[:k]) for k in range(len(c))}
        layer.update(rooted(inv_word(v)) for v in list(layer))
        for base in sorted(layer):
            add(base, "ordinary")
        # For a cut at the tip of a stem S, the e,-e pair cancels only
        # AFTER differentiation. The plaquette insertion then gives
        # Tr(S^{-1} C S p); its maximum length is |C|+2|S|+4.
        for depth in range(1 + (L - 4 - len(c)) // 2):
            cuts = {rooted((e, -e) + w) for w in layer for e in signed}
            for w in sorted(cuts):
                add(w, "backtrack")
            if len(c) + 2 * depth + 6 <= L:
                layer = {
                    rooted((-s,) + w + (s,)) for w in layer for s in signed if s != w[0] and -s != w[-1]
                }
    return rows, stats


class Eliminate:
    """Sparse exact echelon substitutions, keeping the plaquette until last."""

    def __init__(self, equations, plaquette, visible):
        self.pivots = {}
        self.substitution = {(): {None: 1}}
        frequency = Counter(c for row in equations for c in row)

        def order(c):
            # A loop appearing only in a loop equation is an auxiliary.
            # Pivoting all such columns first projects the equations onto
            # the observed pencil. The remaining free columns are then
            # independent on its support, even in the unrestricted L mode.
            return c != plaquette, c not in visible, -frequency[c], len(c), c

        for eq in sorted(equations, key=len):
            v = dict(eq)
            while v:
                k = max((c for c in v if c), key=order, default=None)
                if k is None:
                    raise ArithmeticError(f"inconsistent loop identity {v}")
                r = v.pop(k)
                if k in self.pivots:
                    axpy(v, r, self.pivots[k])
                else:
                    self.pivots[k] = {j: -Q(a) / r for j, a in v.items()}
                    break
        self.free = []

    def expression(self, c):
        # Only materialize columns used by an actual matrix entry.
        if c not in self.substitution:
            if c in self.pivots:
                v = {}
                for w, a in self.pivots[c].items():
                    axpy(v, a, self.expression(w))
            else:
                v = {len(self.free): 1}
                self.free.append(c)
            self.substitution[c] = v
        return self.substitution[c]

    def reduce(self, row):
        out = {}
        for c, a in row.items():
            axpy(out, a, self.expression(c))
        return out


def remove_copies(blocks):
    """Drop only positive proportional copies of an entire affine pencil.

    A cheap key selects candidates. Equality is checked on every integer
    coefficient before normalization, including the constant term. Different
    column norms produce only a nonsingular diagonal congruence.
    """
    groups = defaultdict(list)
    out = []
    for item in blocks:
        _, _, m, meta = item
        if not m:
            continue
        head = m[0][0]
        if not head:
            out.append(item)
            continue
        scale = abs(head[min(head)])
        key = len(m), frozenset(head)

        def same(old, old_scale):
            return all(
                len(row) == len(ref)
                and all(x * old_scale == ref.get(k, 0) * scale for k, x in row.items())
                for a, b in zip(m, old)
                for row, ref in zip(a, b)
            )

        for old, old_scale, entry in groups[key]:
            if same(old, old_scale):
                entry.setdefault("copies", []).append(meta)
                break
        else:
            groups[key].append((m, scale, meta))
            out.append(item)
    return out


def emit_blocks(conic, decomposed, eliminator, bits):
    """Stream one reduced block into CSC at a time. Normalize at export only."""
    root = mp.sqrt(2)

    @lru_cache(4096)
    def norm(d):
        return mp.sqrt(d)

    @lru_cache(65536)
    def scaled(value, factor):
        d, off = factor
        v = number(value) / norm(d)
        return scalar(v * root if off else v, bits)

    def entries(m, norms, ids):
        for p, j in enumerate(ids):
            for i in ids[: p + 1]:
                yield m[j][i], (norms[i] * norms[j], i != j)

    info = []
    decomposed.reverse()
    while decomposed:
        _, vectors, m, entry = decomposed.pop()
        for j, col in enumerate(m):
            m[j] = [eliminator.reduce(row) for row in col]
        ids = common_support(m)
        norms = [sum(c * c for c in v.values()) for v in vectors]
        entry["order"] = len(ids)
        info.append(entry)
        if ids:
            while len(conic.q) < len(eliminator.free):
                conic.variable()
            conic.cone("PSDTriangleConeT", len(ids), entries(m, norms, ids), scaled)
    return info


def project_frame(frame):
    """Reduce an independent endpoint or reflection sector before global elimination."""
    plane, ep, paths = frame
    D = len(ep)
    lookup = PairOrbits(paths, plane, LoopCanonicalizer(D))
    blocks, loops = [], set()
    for label, d, vectors in decompose(paths, ep, plane):
        m = projected_matrix(vectors, lookup)
        info = dict(
            plane=plane,
            endpoint=ep,
            paths=len(paths),
            irrep=label,
            dimension=d,
            multiplicity=len(vectors),
        )
        blocks.append((label, vectors, m, info))
        for col in m:
            for row in col:
                loops.update(k for k in row if k)
    del lookup
    return loops, exact_facial_reduction(paths, blocks, D)


def project_frames(sectors, workers):
    if workers == 1:
        yield from map(project_frame, sectors)
        return
    from concurrent.futures import ProcessPoolExecutor

    # Consume in canonical frame order so block numbers and CSC entries are stable.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(project_frame, sectors)


def build(args):
    start = time.perf_counter()
    D, level, bits = args.dim, args.level, args.precision
    L = 8 * level if level else (args.L or 8)
    beta = Q(str(args.beta))
    if D not in (2, 3, 4) or L < 4 or L % 2 or beta < 0 or (level is not None and level < 1):
        raise ValueError("expected D=2,3,4; even L>=4 or positive lambda; beta>=0")
    canon = LoopCanonicalizer(D)
    plaq = canon.canonical((1, 2, -1, -2))
    loops = {plaq}
    decomposed = []
    sectors = frames(D, L, level, getattr(args, "mode", "primary"))
    for keys, reduced in project_frames(sectors, getattr(args, "gen_workers", 1)):
        loops.update(keys)
        decomposed.extend(reduced)
    if any(len(c) > L for c in loops):
        raise ArithmeticError("path product exceeds the requested truncation")
    decomposed = remove_copies(decomposed)
    rows, kinds = equations(loops, D, L, beta, canon, bool(level))
    canon.cache.clear()
    eliminator = Eliminate(rows, plaq, loops)
    objective = eliminator.expression(plaq)
    conic = Conic(bits, len(eliminator.free))
    info = emit_blocks(conic, decomposed, eliminator, bits)
    sign = 1 if args.bound == "lower" else -1
    offset = conic.objective(objective, sign)
    # At beta=0 the Haar solution may fix every moment, including W_p.
    # Encode a constant objective with one explicit normalization variable.
    if not conic.q:
        conic.linear([conic.variable()], equality=True)
    p = conic.problem()
    all_loops = loops | {w for row in rows for w in row if w}
    meta = dict(
        D=D,
        L=L,
        level=level,
        beta=str(beta),
        n=len(p["q"]),
        m=len(p["b"]),
        nnz_A=len(p["A"]["nzval"]),
        n_eq=0,
        loop_count=len(all_loops),
        equations=dict(kinds),
        eliminated=len(eliminator.pivots),
        projected_auxiliary=sum(w not in loops for w in eliminator.pivots),
        psd_blocks=sorted((e["order"] for e in info if e["order"]), reverse=True),
        redundant_blocks=sum(len(e.get("copies", [])) for e in info),
        blocks=info,
        build_s=time.perf_counter() - start,
    )
    # Reconstruct even rows outside the retained pencil in the L hierarchy.
    for w in sorted(all_loops):
        eliminator.expression(w)

    def inspect(x):
        extended = list(x) + [0] * max(0, len(eliminator.free) - len(x))
        values = {c: value(eliminator.expression(c), extended) for c in all_loops | {()}}
        err = max(
            (abs(mp.fsum(number(a) * values[k] for k, a in row.items())) for row in rows), default=0
        )
        out = dict(plaquette=scalar(values[plaq], bits), sd_residual=scalar(err, bits))
        if D == 2:
            b = number(beta)
            out["exact_plaquette"] = scalar(mp.besseli(2, b) / mp.besseli(1, b) if b else 0, bits)
        return out

    return Model(p, meta, inspect, sign, offset)


def build_su2_lym_sdp(D, L, beta, objective_sign=1.0, endpoints_mode="primary", facial_check=True):
    """Keep the generator API for external SU(2) benchmark drivers."""
    args = SimpleNamespace(
        dim=D,
        L=L,
        level=None,
        beta=str(beta),
        precision=53,
        bound="lower" if objective_sign > 0 else "upper",
        mode=endpoints_mode,
    )
    model = build(args)
    return model.data, model.meta


def main():
    """The old --out/--sign spelling uses the same exporter and audit."""
    import bench

    old = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    old.add_argument("--out")
    old.add_argument("--sign", type=float)
    opts, argv = old.parse_known_args()
    if opts.out:
        argv += ["--export", opts.out]
    if opts.sign is not None:
        if not opts.sign or any(v.split("=")[0] == "--bound" for v in argv):
            old.error("use a nonzero --sign or --bound, not both")
        argv += ["--bound", "lower" if opts.sign > 0 else "upper"]
    return bench.main(["sdp_su2_lym", *argv])


if __name__ == "__main__":
    sys.exit(main())
