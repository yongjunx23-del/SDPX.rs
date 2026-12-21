"""Small assembly helpers. The benchmark convention is slack = constant + linear(x)."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite, log10
from typing import Callable, Optional

import mpmath as mp


@dataclass
class Model:
    data: dict
    meta: dict
    inspect: Optional[Callable] = None
    objective_factor: int = 1
    offset: object = 0
    exact: Optional["Conic"] = None


def number(x):
    if isinstance(x, Fraction):
        return mp.mpf(x.numerator) / x.denominator
    return mp.mpf(x)


def scalar(x, bits):
    if bits == 53:
        y = float(x)
        if not isfinite(y):
            raise ValueError("nonfinite Float64 coefficient")
        return y
    if isinstance(x, int):
        return str(x)
    x = number(x)
    if not mp.isfinite(x):
        raise ValueError("nonfinite coefficient")
    return mp.nstr(x, ceil(bits * log10(2)) + 9)


def axpy(dst, c, src):
    """Accumulate sparse exact coefficients without densifying identity maps."""
    if not c:
        return dst
    identity = c == 1
    for k, a in src.items():
        v = a if identity else c * a
        old = dst.get(k)
        if old is not None:
            v += old
        if v:
            # Integer pivots are common after cancellations. Keep them
            # cheap for the next elimination, even in a rational system.
            dst[k] = v.numerator if type(v) is Fraction and v.denominator == 1 else v
        elif old is not None:
            del dst[k]
    return dst


def combine(*pairs):
    out = {}
    for c, src in pairs:
        axpy(out, c, src)
    return out


def pencil_support(*matrices, expand=False):
    """Lexicographically independent rows common to every affine coefficient.

    Scan one matrix column at a time. The vectors of coefficients of each
    variable have length n, even if the pencil has millions of entries.
    Once the column span has rank n there is no common kernel. All pivots
    and optional reconstruction weights are rational.
    """
    n = len(matrices[0])
    pivots = {}
    for j in range(n):
        for matrix in matrices:
            columns = {}
            for i in range(n):
                for key, value in matrix[max(i, j)][min(i, j)].items():
                    if value:
                        columns.setdefault(key, {})[i] = value
            for row in sorted(columns.values(), key=len):
                while row:
                    k = min(row)
                    c = row.pop(k)
                    old = pivots.get(k)
                    if old is not None and len(old) <= len(row):
                        axpy(row, c, old)
                        continue
                    # Keep the shorter exact relation as the pivot. When a
                    # singleton arrives this retires a whole dense tail.
                    pivot = {i: -Fraction(v) / c for i, v in row.items()}
                    pivots[k] = pivot
                    if old is not None:
                        row = old
                        axpy(row, -1, pivot)
                    else:
                        if len(pivots) == n:
                            ids = list(range(n))
                            return (ids, [{i: 1} for i in ids]) if expand else ids
                        break
    ids = sorted(pivots)
    if not expand:
        return ids
    # Y = L U with unit lower echelon L. Express each row of U in the
    # selected rows of Y, then substitute it in every subsequent row.
    weights = [{} for _ in range(n)]
    for j, k in enumerate(ids):
        unit = {j: 1}
        coeff = combine((1, unit), (-1, weights[k]))
        weights[k] = unit
        for i, value in pivots[k].items():
            axpy(weights[i], -value, coeff)
    return ids, weights


def value(row, x):
    return mp.fsum(number(c) * (1 if k is None else number(x[k])) for k, c in row.items())


def svec(matrix):
    root = mp.sqrt(2)
    for j, column in enumerate(matrix):
        for i in range(j + 1):
            yield column[i], (1 if i == j else root)


class Conic:
    """Column-wise assembly; None is the affine constant, all other keys are zero-based."""

    def __init__(self, bits, n=0):
        self.bits = bits
        # Two contiguous pointer arrays per column. A tuple per nonzero
        # can otherwise outweigh the entire coefficient matrix.
        self.cols = [([], []) for _ in range(n)]
        self.b = []
        self.cones = []
        self.q = [0] * n
        # Optional unscaled rational entries for an independent energy bound.
        self.exact = None

    def variable(self):
        self.cols.append(([], []))
        self.q.append(0)
        return {len(self.q) - 1: 1}

    def objective(self, row, sign=1):
        for k, c in row.items():
            if k is not None:
                self.q[k] = sign * c
        return row.get(None, 0)

    def _scaled(self, value, factor):
        if self.bits > 53:
            cache = getattr(self, "_scaled_cache", None)
            if cache is None:
                cache = {}
                self._scaled_cache = cache
            key = (value, factor)
            out = cache.get(key)
            if out is None:
                out = scalar(number(value) * factor, self.bits)
                cache[key] = out
            return out
        return scalar(number(value) * factor, self.bits)

    def cone(self, name, order, entries, scaled=None):
        scaled = scaled or self._scaled
        start = len(self.b)
        for row, factor in entries:
            if self.exact is not None:
                self.exact.append((row, factor))
            i = len(self.b)
            self.b.append(scaled(row.get(None, 0), factor))
            for k, c in row.items():
                if k is not None and c:
                    indices, values = self.cols[k]
                    indices.append(i)
                    values.append(scaled(-c, factor))
        size = len(self.b) - start
        if order is None:
            order = size
        if not order:
            return
        if name == "OpRelEntropyLimitConeT":
            n, m = order
            expected = n * (n + 1) // 2 + (n - m) * (n + 1)
            if size != expected:
                raise ValueError("invalid reduced ORE triangle layout")
            self.cones.append({name: order})
            return
        expected = {
            "PSDTriangleConeT": order * (order + 1) // 2,
            "OpRelEntropyConeT": 3 * order * (order + 1) // 2,
        }.get(name, order)
        if expected != size:
            raise ValueError(f"{name}({order}) expected {expected} entries, got {size}")
        self.cones.append({name: order})

    def linear(self, rows, equality=False):
        self.cone("ZeroConeT" if equality else "NonnegativeConeT", None, ((r, 1) for r in rows))

    def psd(self, matrix):
        self.cone("PSDTriangleConeT", len(matrix), svec(matrix))

    def ore(self, t, a, b):
        self.cone("OpRelEntropyConeT", len(a), (entry for mat in (t, a, b) for entry in svec(mat)))

    def ore_limit(self, t, cross, a, b):
        from itertools import chain

        n, m = len(t), len(t) - len(a)
        self.cone(
            "OpRelEntropyLimitConeT", [n, m], chain(svec(t), ((x, 1) for x in cross), svec(a), svec(b))
        )

    def problem(self):
        n = len(self.q)
        colptr, rowval, nzval = [0], [], []
        for indices, values in self.cols:
            rowval.extend(indices)
            nzval.extend(values)
            colptr.append(len(rowval))
        return {
            "P": dict(m=n, n=n, colptr=[0] * (n + 1), rowval=[], nzval=[]),
            "q": [scalar(c, self.bits) for c in self.q],
            "A": dict(m=len(self.b), n=n, colptr=colptr, rowval=rowval, nzval=nzval),
            "b": self.b,
            "cones": self.cones,
        }
