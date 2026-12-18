"""Real primitive projectors for hyperoctahedral and reflection stabilizers.

First fix a character of the elementary sign subgroup, one representative
for each Hamming weight k. Its little group S_(z-k) x S_k is split with
Jucys--Murphy idempotents (one tableau per shape). All operations, including
the rank decisions, use integers. Normalizing a column is immaterial to PSD.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import comb, factorial, gcd, prod


def primitive(v):
    """Divide a non-empty integer vector by its content, exactly."""
    d = gcd(*v.values())
    if v[min(v)] < 0:
        d = -d
    return {i: w // d for i, w in v.items()} if d != 1 else v


class Projected(dict):
    """Integer multiple of one orthogonal projector column P e_seed."""

    __slots__ = ("seed",)

    def __init__(self, seed, entries):
        self.seed = seed
        super().__init__(entries)


def independent(columns, project):
    """Keep independent original columns, not their potentially denser RREF."""
    rows = {}
    out = []
    for old in columns:
        v = project(old)
        if not v:
            continue
        a = v = primitive(v)
        while a:
            pivot = min(a)
            if pivot not in rows:
                rows[pivot] = primitive(a)
                out.append(Projected(old.seed, v))
                break
            b = rows[pivot]
            x, y = a[pivot], b[pivot]
            a = {k: t for k in a.keys() | b.keys() if (t := y * a.get(k, 0) - x * b.get(k, 0))}
    return out


def partitions(n, cap=None):
    if not n:
        yield ()
        return
    for k in range(min(cap or n, n), 0, -1):
        for tail in partitions(n - k, k):
            yield (k,) + tail


def dimension(shape):
    return factorial(sum(shape)) // prod(
        n - j + sum(r > j for r in shape[i + 1 :]) for i, n in enumerate(shape) for j in range(n)
    )


def add(v, i, c):
    x = v.get(i, 0) + c
    if x:
        v[i] = x
    else:
        v.pop(i, None)


def character(vectors, perm, sign):
    def project(v):
        w = dict(v)
        for i, a in v.items():
            add(w, perm[i], sign * a)
        return w

    return independent(vectors, project)


def tableau(vectors, shape, axes, swap):
    """Multiply by (J_r - c) for the contents of all other addable boxes."""
    previous = []
    for row, width in enumerate(shape):
        for col in range(width):
            m = sum(previous)
            if m:
                transpositions = [swap(axes[j], axes[m]) for j in range(m)]
                for i, count in enumerate(previous + [0]):
                    if i == row or (i and count == previous[i - 1]):
                        continue

                    def project(v):
                        w = {j: (i - count) * x for j, x in v.items()} if count != i else {}
                        for perm in transpositions:
                            for j, x in v.items():
                                add(w, perm[j], x)
                        return w

                    vectors = independent(vectors, project)
                    if not vectors:
                        return []
            if not col:
                previous.append(0)
            previous[row] += 1
    return vectors


def decompose(paths, endpoint, plane="gram"):
    """Yield (sector, real dimension, basis columns) for one copy per irrep.

    For a nonzero endpoint, equal nonzero coordinates contribute additional
    symmetric groups. A diagonal plane fixes the 1,2 normal and admits a
    separate flip of its tangent. Reversal acts on origin-to-origin paths.
    """
    D = len(endpoint)
    start = {"gram": 0, "site": 1, "link": 1, "diagonal": 2}[plane]
    index = {v: i for i, v in enumerate(paths)}
    if len(index) != len(paths):
        raise ValueError("path basis contains duplicates")

    @lru_cache(None)
    def action(pairs):
        op = dict(pairs)
        op.update({-i: -j for i, j in pairs})
        return [index[tuple(op.get(s, s) for s in v)] for v in paths]

    def swap(a, b):
        return action(((a, b), (b, a)))

    groups = defaultdict(list)
    for i in range(start, D):
        groups[endpoint[i]].append(i + 1)
    axes = groups.pop(0, [])
    others = [tuple(g) for _, g in sorted(groups.items()) if len(g) > 1]
    extra = []
    if plane == "diagonal" and not endpoint[0] and not endpoint[1]:
        extra.append(("tangent", action(((1, -2), (2, -1)))))
    if not any(endpoint):
        extra.append(("reverse", [index[tuple(-s for s in p[::-1])] for p in paths]))
    basis = [Projected(i, {i: 1}) for i in range(len(paths))]
    sectors = [({}, basis)]
    for name, perm in extra:
        sectors = [
            (dict(labels, **{name: r}), w)
            for labels, v in sectors
            for r in [1, -1]
            if (w := character(v, perm, r))
        ]

    size = 0
    z = len(axes)
    for labels, v in sectors:
        for k in range(z + 1):
            vectors = v
            for i, a in enumerate(axes):
                vectors = character(vectors, action(((a, -a),)), 1 if i < z - k else -1)
                if not vectors:
                    break
            if not vectors:
                continue
            factors = [axes[: z - k], axes[z - k :]] + others
            for shapes in product(*(partitions(len(aa)) for aa in factors)):
                w = vectors
                for aa, shape in zip(factors, shapes):
                    if len(aa) > 1:
                        w = tableau(w, shape, aa, swap)
                        if not w:
                            break
                if w:
                    d = comb(z, k) * prod(map(dimension, shapes))
                    size += len(w) * d
                    yield dict(labels, bipartition=shapes[:2], stabilizer=shapes[2:]), d, w
    if size != len(paths):
        raise ArithmeticError(f"irrep dimensions {size} != {len(paths)} paths")
