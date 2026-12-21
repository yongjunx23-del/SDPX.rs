"""Exact projection of PSD and operator-entropy moment pencils."""

from fractions import Fraction as Q

from common import axpy, combine, pencil_support


def at(matrix, i, j):
    return matrix[max(i, j)][min(i, j)]


def minor(matrix, keep):
    return [[at(matrix, i, j) for i in keep[: c + 1]] for c, j in enumerate(keep)]


def transform(matrix, f):
    return [[f(v) for v in col] for col in matrix]


def difference(a, b):
    return [[combine((1, x), (-1, y)) for x, y in zip(u, v)] for u, v in zip(a, b)]


def support(*matrices):
    return pencil_support(*matrices, expand=True)


def compress(m):
    return minor(m, pencil_support(m))


def nullspace_psd(u):
    """Return a rational basis of ker u, or None if u is not PSD."""
    n = len(u)
    basis = [{k: 1} for k in range(n)]
    kernel = []
    for j in range(n):
        p = u[j][j]
        if p < 0:
            return None
        if not p:
            if any(u[j][j + 1 :]):
                return None
            kernel.append(basis[j])
        else:
            for i in range(j + 1, n):
                if u[j][i]:
                    factor = Q(u[j][i]) / p
                    axpy(basis[i], -factor, basis[j])
                    for k in range(i, n):
                        u[i][k] -= factor * u[j][k]
    return kernel


def congruence(m, vectors):
    r = len(vectors)
    if not r:
        return []
    touched = sorted({i for a in vectors for i in a})
    out = []
    for j, b in enumerate(vectors):
        w = {}
        for i in touched:
            acc = {}
            for k, t in b.items():
                entry = at(m, i, k)
                if entry:
                    axpy(acc, t, entry)
            if acc:
                w[i] = acc
        col = []
        for a in vectors[: j + 1]:
            row = {}
            for i, s in a.items():
                wi = w.get(i)
                if wi:
                    axpy(row, s, wi)
            col.append(row)
        out.append(col)
    return out


def direction_search(args, program):
    """Suggest a direction. No optimizer status or float enters a physics pencil."""
    import json
    import subprocess

    from bench import binary

    cfg = dict(
        precision=53,
        threads=args.threads,
        solve=True,
        source=None,
        settings=dict(max_iter=65, kkt_form="condensed"),
        metadata={},
        export=[],
        point=None,
        return_x=True,
        flip=False,
    )
    exe = binary(args.profile, "SDPX_BENCH_BIN", "examples/physics")
    out = subprocess.check_output([exe, json.dumps(cfg)], input=json.dumps(program).encode())
    return json.loads(out).get("x")


def echelon(basis, row):
    """Insert a homogeneous equation, with exact triangular substitutions."""
    r = dict(row)
    while r:
        k = max(r)
        c = r.pop(k)
        if k not in basis:
            basis[k] = {u: -Q(v) / c for u, v in r.items()}
            return
        axpy(r, c, basis[k])


def direction_kernels(args, cores, n):
    """Look for a nonzero joint recession direction of unit total trace.

    The search need not be accurate. Reconstruct a dyadic direction and
    require *exact* PSD of every matrix, including all 1-by-1 ORE tests.
    Return the rational nullspaces, or keep the original pencils.
    """
    from math import isfinite

    from common import Conic

    cone = Conic(53, n)
    norm = {None: -1}
    for m in cores:
        cone.psd(m)
        for j, col in enumerate(m):
            axpy(norm, 1, col[j])
    if len(norm) == 1:
        return None
    cone.linear([norm], equality=True)
    x = direction_search(args, cone.problem())
    if not x or not all(map(isfinite, x)):
        return None
    scale = max(map(abs, x))
    if not scale:
        return None
    for bits in (4, 8, 12, 18, 28, 42):
        y = [round((z / scale) * (1 << bits)) for z in x]
        if sum(c * y[i] for i, c in norm.items() if i is not None) <= 0:
            continue
        result = []
        for m in cores:
            a = [
                [sum(c * y[k] for k, c in at(m, i, j).items()) for i in range(len(m))]
                for j in range(len(m))
            ]
            kernel = nullspace_psd(a)
            if kernel is None:
                break
            result.append(kernel)
        else:
            return result
    return None


def eye(n, first=0):
    return [{i: 1} for i in range(first, n)]


def split_entropy(ore, z, v):
    """Short the epigraph to Z and the inverse inside the perspective to V.

    With D=A-B and S=T-D the constraint is S >= C N(A,B) C^T, initially
    C=D, where N = integral_0^1 t ((1-t) A + t B)^(-1) dt. The kernels
    of the two recession increments need not coincide. Keep the whole
    rectangular C=Z^T D V until the last projection.
    """
    entry, s, x, d, c = ore
    sr = congruence(s, z)
    a = congruence(x, v)
    delta = congruence(d, v)
    z_touched = sorted({i for row in z for i in row})
    cross = []
    for col in v:
        w = {}
        for i in z_touched:
            acc = {}
            for j, wt in col.items():
                entry = at(d, i, j) if c is None else c[j][i]
                if entry:
                    axpy(acc, wt, entry)
            if acc:
                w[i] = acc
        cc = []
        for row in z:
            r = {}
            for i, u in row.items():
                wi = w.get(i)
                if wi:
                    axpy(r, u, wi)
            cc.append(r)
        cross.append(cc)
    if not any(any(col) for col in delta):
        # N(A,A) is one half of the inverse of A.
        block = transform(sr, lambda q: combine((2, q)))
        block.extend(cross[j] + col for j, col in enumerate(a))
        return None, (entry, compress(block))
    return (entry, sr, a, delta, cross), None


def align_border(ore):
    """Make the last k rows of C equal D, by an invertible change of basis.

    Work in coefficient space, so this is an identity in all moments. If
    no such basis exists the caller retains the unprojected entropy cones.
    """
    entry, s, a, d, c = ore
    if c is None:
        return entry, s, a, d, [[] for _ in a]
    n, k = len(s), len(a)
    # Reduce the rows of C and then the rows of D by the same pivots.
    table, dependent, active = {}, [], []
    for i in range(n + k):
        row = {
            (j, key): w for j in range(k) for key, w in (c[j][i] if i < n else at(d, i - n, j)).items()
        }
        vec = {i: 1} if i < n else {}
        while row:
            p = max(row)
            value = row.pop(p)
            if p not in table:
                if i >= n:
                    return None
                table[p] = (
                    {j: -Q(w) / value for j, w in row.items()},
                    {j: -Q(w) / value for j, w in vec.items()},
                )
                break
            rest, coeff = table[p]
            axpy(row, value, rest)
            axpy(vec, value, coeff)
        else:
            if i < n:
                dependent.append(vec)
            else:
                active.append({j: -w for j, w in vec.items()})
    pivots = {}
    for vec in active:
        old = len(pivots)
        echelon(pivots, vec)
        # A dependent target needs a different preimage.
        while len(pivots) == old:
            if not dependent:
                return None
            axpy(vec, 1, dependent.pop())
            echelon(pivots, vec)
    extra = [i for i in range(n) if i not in pivots]
    change = [{i: 1} for i in extra] + active
    border = [[col[i] for i in extra] for col in c]
    return entry, congruence(s, change), a, d, border


def reduce_pencils(pencil, protected, args, degree):
    """Project onto rational kernels of verified common recession directions.

    For an entropy pencil hold the difference D on its active columns fixed.
    The other increments in the epigraph and the input are ordinary PSD
    matrices, possibly of different rank. Use only the representable limits.
    """
    original = pencil.pending[:], pencil.ores
    removed = set()
    history = []
    maximum = args.L // 2 * 2

    def attempt(cut, fix_t=False):
        linear = {}

        def select(row):
            return {
                k: c
                for k, c in row.items()
                if k
                and k not in protected
                and k not in removed
                and (k[0].startswith("@") or degree(k) >= cut)
            }

        constraints = []
        views = []
        for entry, m in pencil.pending:
            v = transform(m, select)
            views.append(v)
            if cut > args.L - 4 and entry.get("test", "").startswith("energy"):
                # The two localizers have opposite highest coefficients.
                constraints.extend(row for col in v for row in col if row)
        for _, s, x, d, c in pencil.ores:
            # D_UU already canceled in S. The full rectangular border of
            # the remaining columns is still present in D N D.
            constraints.extend(
                select(row) for matrix in (d, c or []) for col in matrix for row in col if row
            )
            top = transform(s, select)
            if fix_t:
                constraints.extend(row for col in top for row in col if row)
            views += [top, transform(x, select)]
        for r in sorted(constraints, key=len):
            echelon(linear, r)

        # A zero diagonal in a PSD increment forces the entire row to zero.
        # Because `views` already contain no prior pivots after each pass, each
        # iteration only expands and substitutes the newly added pivots.
        prev_pivots = set()
        dead_diag = set()

        def reduce_with(expand_map, is_unchanged):
            def reduce(row):
                if is_unchanged(row):
                    return row
                out = {}
                for k, c in row.items():
                    rep = expand_map.get(k)
                    if rep is None:
                        v = out.get(k, 0) + c
                        if v:
                            out[k] = v
                        else:
                            out.pop(k, None)
                    else:
                        axpy(out, c, rep)
                return out

            return reduce

        while True:
            new_keys = sorted(linear.keys() - prev_pivots)
            if new_keys:
                delta_expand = {}
                delta_unchanged = delta_expand.keys().isdisjoint
                reduce = reduce_with(delta_expand, delta_unchanged)
                for k in new_keys:
                    delta_expand[k] = reduce(linear[k])
                views = [transform(m, reduce) for m in views]
                prev_pivots.update(new_keys)
            # If two diagonal increments cancel, positive semidefiniteness
            # forces both (and their complete rows) to vanish. Discover
            # such pairs after every substitution, even in the last layer.
            seen = {}
            extra = []
            for mi, m in enumerate(views):
                n_m = len(m)
                for j, col in enumerate(m):
                    if (mi, j) in dead_diag:
                        continue
                    diag = col[j]
                    if not diag:
                        dead_diag.add((mi, j))
                        for i in range(n_m):
                            entry = at(m, i, j)
                            if entry:
                                extra.append(entry)
                    else:
                        # Canonicalize sign once so each diagonal creates one key.
                        first_k = min(diag)
                        first_v = diag[first_k]
                        sgn = 1 if first_v > 0 else -1
                        if sgn == 1:
                            key = frozenset(diag.items())
                        else:
                            key = frozenset((k, -v) for k, v in diag.items())
                        prev_sgn = seen.get(key)
                        if prev_sgn is None:
                            seen[key] = sgn
                        elif prev_sgn != sgn:
                            extra.append(diag)
            if not extra:
                break
            old_len = len(linear)
            for r in sorted(extra, key=len):
                echelon(linear, r)
            if len(linear) == old_len:
                break

        free, cores, bases = {}, [], []

        def affine(row):
            return {free.setdefault(k, len(free)): c for k, c in row.items()}

        for m in views:
            ids, expansion = pencil_support(m, expand=True)
            bases.append((ids, expansion))
            if ids:
                cores.append(transform(minor(m, ids), affine))
        if not free:
            return False
        proof = direction_kernels(args, cores, len(free))
        if proof is None:
            return False
        proof = iter(proof)
        retained = {}
        kernels = []
        for (ids, expansion), v in zip(bases, views):
            if not ids:
                kernels.append(eye(len(v)))
                continue
            pivots = set(ids)
            vectors = [
                {i: 1, **{ids[k]: -c for k, c in row.items()}}
                for i, row in enumerate(expansion)
                if i not in pivots
            ]
            vectors += [{ids[k]: c for k, c in row.items()} for row in next(proof)]
            kernels.append(vectors)
            for col in congruence(v, vectors):
                for row in col:
                    echelon(retained, row)

        # Each missing pivot is one freely adjustable coordinate of the
        # homogeneous reduced pencil. Set that coordinate to zero.
        gone = free.keys() - retained.keys()
        if not gone:
            return False
        n = len(pencil.pending)
        changed = 0
        ores, extra = [], []
        for i, ore in enumerate(pencil.ores):
            z, v = kernels[n + 2 * i : n + 2 * i + 2]
            dim = len(ore[1])
            if len(z) == dim and len(v) == len(ore[2]):
                ores.append(ore)
                continue
            p, schur = split_entropy(ore, z, v)
            if schur is None:
                ores.append(p)
            else:
                extra.append(schur)
            changed += 1
        reduced = 0
        for i, (info, m) in enumerate(pencil.pending):
            if len(kernels[i]) < len(m):
                pencil.pending[i] = info, congruence(m, kernels[i])
                reduced += 1
        if not (changed or reduced):
            return False
        pencil.pending.extend(extra)
        pencil.ores = ores
        removed.update(gone)
        history.append(dict(weight=cut, directions=len(gone), psd=reduced, ore=changed))
        return True

    # At odd thermal levels the KMS operators span the full Gram cap.
    # At even levels project the extra, purely PSD layer first.
    cuts = [0] if pencil.ores and args.L % 2 else [*range(maximum, 4, -2), 0]
    while any(attempt(cut) for cut in cuts):
        pass
    aligned = [align_border(ore) for ore in pencil.ores]
    if any(item is None for item in aligned):
        # Keeping the whole epigraph guarantees an embedding of the
        # remaining input. Recompute without losing any original rows.
        pencil.pending, pencil.ores = original
        removed.clear()
        history.clear()
        while attempt(0, True):
            pass
        aligned = [align_border(ore) for ore in pencil.ores]
        if any(item is None for item in aligned):
            raise ArithmeticError("failed to embed a common entropy increment")
    for entry, _ in pencil.pending:
        if entry.get("test") == "ORE":
            entry["test"] = "KMS Schur"
    pencil.ores = aligned
    pencil.projections = history
    return removed
