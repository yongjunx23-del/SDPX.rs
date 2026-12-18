"""Rational polynomial enclosures for the D=5 positivity oracle."""

import heapq
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, lcm


@lru_cache(12)
def conversion(n):
    # Power -> Bernstein, with one integer denominator for the whole map.
    col = [comb(n, k) for k in range(n + 1)]
    scale = lcm(*col)
    return [[comb(i, k) * (scale // col[k]) for k in range(i + 1)] for i in range(n + 1)], scale


def integerize(a):
    scale = lcm(*(v.denominator for v in a))
    return [v.numerator * (scale // v.denominator) for v in a], scale


def controls(poly):
    mat, factor = conversion(len(poly) - 1)
    v, den = integerize(poly)
    return [sum(a * b for a, b in zip(row, v)) for row in mat], den * factor


def split(values):
    # Pack the Bernstein polygon into nonoverlapping signed lanes. Each
    # shift-and-add performs a full level of de Casteljau with floor
    # rounding, so every output remains a rigorous lower bound.
    n = len(values)
    size = (max(max(values), -min(values)).bit_length() + 10) // 8
    w = 8 * size
    bias = 1 << (w - 2)
    mask = (2 * bias - 1) * (((1 << (n * w)) - 1) // ((1 << w) - 1))
    a = int.from_bytes(b"".join((v + bias).to_bytes(size, "little") for v in values), "little")
    left, right = [], []
    for i in range(n - 1, -1, -1):
        left.append((a & (2 * bias - 1)) - bias)
        right.append((a >> (i * w)) - bias)
        mask >>= w
        a = ((a + (a >> w)) >> 1) & mask
    return left, right[::-1]


def cover(poly, err, bits):
    """Cover [0,1] by panels, retaining separate negative valleys.

    Split a panel with more than one candidate valley before bounding its
    minimum. Each leaf of either tree has a Bernstein lower bound. The split
    heuristic affects separation speed only, never the validity of the bound.
    """
    v, d = controls(poly)
    den = 1 << (bits + 24)
    eps = (err.numerator * den + err.denominator - 1) // err.denominator
    stack = [(0, 0, [c * den // d - eps for c in v])]
    while stack:
        level, idx, coeff = stack.pop()
        low = min(coeff)
        if low < 0 and level < 8:
            # A change of slope from positive to negative separates basins.
            rising = False
            for a, b in zip(coeff, coeff[1:]):
                rising |= b > a
                if rising and b < a:
                    break
            else:
                rising = False
            if rising:
                l, r = split(coeff)
                stack.extend([(level + 1, idx * 2 + 1, r), (level + 1, idx * 2, l)])
                continue
        queue = [(low, level, idx, coeff)]
        best, loc = min((coeff[0], Q(idx, 1 << level)), (coeff[-1], Q(idx + 1, 1 << level)))
        while True:
            low, depth, index, h = heapq.heappop(queue)
            if low >= 0 or best - low <= max(1 << 24, -best // 4096) or depth >= bits // 2 + 12:
                yield Q(low, den), loc, Q(1, 1 << depth)
                break
            left, right = split(h)
            a = 2 * index
            depth += 1
            if left[-1] < best:
                best, loc = left[-1], Q(a + 1, 1 << depth)
            for u, i in ((left, a), (right, a + 1)):
                heapq.heappush(queue, (min(u), depth, i, u))


def evaluate(c, z):
    # Exact Horner evaluation. Each subdivision point is dyadic, so only
    # the final fraction needs reducing, even for hundreds of terms.
    if not c:
        return Q(0)
    nums, d = integerize(c)
    n, m = z.numerator, z.denominator
    if m == 1 and n == 1:
        return Q(sum(nums), d)
    a = nums[-1]
    factor = 1
    for v in reversed(nums[:-1]):
        factor *= m
        a = a * n + v * factor
    return Q(a, d * factor)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), Q(0))
