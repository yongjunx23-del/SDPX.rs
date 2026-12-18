"""Simultaneous D=5 high-spin and mass bounds. No finite spin sentinel."""

from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial, isqrt

import mpmath as mp
from common import number

from .enclosure import controls, conversion, cover, dot, evaluate, integerize, split
from .gravity import endpoint, moment


@lru_cache(4)
def _kernels(K, N, bits):
    """u=(k/K)^2, t=(N/(J+1))^2, z=a u t, k=2 (J+1) sqrt(z).

    P_J(1-2zx²) has coefficient (-K²)^m/(2m+1)! times
    ∏_{i=1}^m (1-(i/N)^2 t) at (ux²)^m. For every physical spin
    that product is between zero and one, including the terminating
    zero. Bound the infinite convolution with (2-y)/(1-y)^2 first.
    Only the resulting finite polynomial is extended to continuous t.
    """
    a = Q(K * K, 4 * N * N)
    assert a <= Q(1, 2)
    out = [([2], 1, 1)]
    p, one, two = [1], [0], [0]
    v = f = s = 1
    upper = acc = Q(0)
    mass = Q(N * N)
    while True:
        m = len(out)
        h = 2 * m * (2 * m + 1)
        f *= h
        s *= 4 * N * N
        v *= K * K
        acc = Q(v, f) + a * acc
        upper = acc + a * upper
        mass *= a
        # For the first omitted m, upper+acc bounds its convolution.
        # Earlier terms contribute <=(1-a)^-2 times this at m and
        # beyond. The later P terms sum to <=P_m by the ratio test.
        err = 8 * (upper + acc) + 2 * mass
        if h >= 2 * K * K and err * (1 << bits) < 1:
            return out, err
        p = [4 * (m * m * x - N * N * y) for x, y in zip([0] + p, p + [0])]
        one = [x + h * y for x, y in zip(p, [0] + one)]
        two = [x + h * y for x, y in zip(one, [0] + two)]
        row = [x + y for x, y in zip(one, two)]
        if m == 1:
            row[1] += 3 * f
        elif m % 2:
            row[m - 1] += 4 * N * N * f // 3
            row[m] -= 4 * f // 3
        out.append((row, v, s * f))


def fix_spin(data, N, n):
    t = Q(N * N, n * n)
    return [Q(v, d) * evaluate(p, t) for p, v, d in data]


def _tensor(data, mom, err, bits):
    """Round outwards only. Return u-Bernstein controls in powers of t."""
    unit = 1 << (bits + 28)
    terms = []
    for (coeffs, v, d), value in zip(data, mom):
        h = v * value.numerator * unit
        denominator = d * value.denominator
        terms.append([c * h // denominator for c in coeffs])
    terms[0][0] -= -((-unit * err.numerator) // err.denominator)
    mat, factor = conversion(len(terms) - 1)
    cols = []
    for j in range(len(data)):
        col = [p[j] for p in terms[j:]]
        cols.append([0] * j + [sum(a * b for a, b in zip(col, row[j:])) // factor for row in mat[j:]])
    # Fold small powers of t into a constant lower enclosure. No
    # magnitude cutoff can turn an inconclusive audit into a proof.
    while len(cols) > 1 and max(cols[-1]) <= 128 and min(cols[-1]) >= -128:
        small = cols.pop()
        cols[0] = [v + min(0, r) for v, r in zip(cols[0], small)]
    return cols


def _positive(coeff):
    # Negative control points alone prove nothing; bisect whenever needed.
    stack = [coeff]
    while stack:
        h = stack.pop()
        if min(h) >= 0:
            continue
        if h[0] < 0 or h[-1] < 0:
            return False
        stack.extend(split(h))
    return True


def _envelope(coeff, N, first, last):
    # For each u control point use the linear chord in t, reduced
    # by (t-a)(b-t) times the second divided difference.
    lo = N * N if last else 0
    hi = N * N
    da = last * last or 1
    db = first * first
    gap = hi * da - lo * db
    left, right = [], []
    for row in zip(*reversed(coeff)):
        va = vb = s = d = 0
        # Horner recurrence for first and second divided differences,
        # using an interval in t only in the last one. Each floor in
        # the endpoint recurrence loses at most one integer unit.
        for c in row:
            d = s + -((-d * (hi if d > 0 else lo)) // (db if d > 0 else da))
            s = va + len(row) + -((-s * hi) // db)
            va = va * lo // da + c
            vb = vb * hi // db + c
        left.append(va)
        right.append(vb + (-max(d, 0) * gap * gap) // (da * db) ** 2)
    return left, right


def compact_check(data, mom, err, bits, N):
    cols = _tensor(data, mom, err, bits)
    pending = [(N, 0)]
    visited = 0
    while pending:
        first, last = pending.pop()
        visited += 1
        left, right = _envelope(cols, N, first, last)
        if _positive(left) and _positive(right):
            continue
        if first == last:
            return first, visited
        if not last and (not _positive(left) or first.bit_length() > bits + 12):
            return 0, visited
        # Split the discrete set of odd n=J+1, omitting the open gap.
        end = (
            isqrt(2 * first * first * last * last // (first * first + last * last))
            if last
            else isqrt(2 * first * first)
        )
        end = max(first, (end - 1) | 1)
        if last:
            end = min(last - 2, end)
        pending.extend(((end + 2, last), (first, end)))
    return None, visited


def jpoly(q, beta):
    return [
        dot(q, [endpoint(j, 0, beta, k, False) for j in range(len(q))]) / factorial(k)
        for k in range(len(q) + beta)
    ]


def fourths(v):
    for a in split(v):
        yield from split(a)


def spin_remainder(q, beta, z0, K):
    # k=2(J+1) sqrt(z), y=zx² and φ=asin(√z x)/√z.
    # I = Im ∫ exp(ikφ) g_0 dφ / k.
    # After l integrations by parts, g_l=d^l g_0/dφ^l =
    # p_l/(1-y)^(2+l/2). Keep the z=0 endpoint polynomials exactly,
    # with the actual (unknown) phase kφ(1). Bound their change by L z.
    h, d = integerize(jpoly(q, beta))
    m = len(h) + 1
    p = {(i + 1, 0): 2 * v for i, v in enumerate(h)}
    p.update({(i + 3, 1): -v for i, v in enumerate(h)})
    change = Q(0)
    fixed = [[], [], []]
    for l in range(m):
        left, right = 0, [0] * (l + 2)
        nxt = {}
        for (i, r), v in p.items():
            right[r] += v
            if i:
                nxt[i - 1, r] = nxt.get((i - 1, r), 0) + v * i
            else:
                left += v if r == 0 else 0
            nxt[i + 1, r + 1] = nxt.get((i + 1, r + 1), 0) + (4 + l - i) * v
        if l >= 2:
            s = (-1) ** (l // 2)
            fixed[0].append(Q(s * left if not l % 2 else 0, K ** (l - 2)))
            fixed[1].append(Q(-s * right[0] if not l % 2 else 0, K ** (l - 2)))
            fixed[2].append(Q(s * right[0] if l % 2 else 0, K ** (l - 2)))
            bound = 1 / (1 - z0) ** (2 + (l + 1) // 2)
            hi = evaluate(list(map(abs, right[1:])), z0)
            lo = evaluate([abs(p.get((0, r), 0)) for r in range(1, l + 2)], z0) if not l % 2 else 0
            change += (lo + hi * bound + abs(right[0]) * (bound - 1) / z0) / K ** (l - 2)
        if l == 3:
            # The first two boundary terms vanish. Use three parts for z<=1/2.
            mid = abs(left) + sum(abs(c) * Q(1, 2) ** i for i, c in enumerate(right)) * 8
            for r in range(l + 2):
                v, den = controls([p.get((i, r), 0) for i in range(len(h) + 2 * r + 1 - l)])
                for i, vv in enumerate(fourths(v)):
                    w = Q(1, 2) * Q((i + 1) ** 2, 16)
                    mid += (
                        Q(sum(abs(t) + 2 * len(v) for t in vv), 4 * den * len(vv))
                        * Q(1, 2**r)
                        / (1 - w) ** 4
                    )
        p = nxt
    # p_m vanishes at z=0. Bound the integral by polynomial enclosures
    # in x, retaining a power of z in the remainder too.
    rem = 0
    for r in range(1, m + 2):
        a = [p.get((i, r), 0) for i in range(2 * r + 1)]
        if not any(a):
            continue
        v, den = controls(a)
        rem += z0 ** (r - 1) * Q(sum(map(abs, v)), den * len(v))
    change += rem / (K ** (m - 3) * (1 - z0) ** ((m + 6) // 2))
    base = min(
        min(cover([a + s * b + t * c for a, b, c in zip(*fixed)], Q(0), 80))[0]
        for s in (-1, 1)
        for t in (-1, 1)
    )
    return base / d, change / d, mid / d


def polynomial_min(poly):
    b, d = controls(poly)
    return Q(min(b), d)


def large_coeff(q, beta, K, count=128):
    # R(t)=∫x^8 h/(1-t*x^4). S(z)=∫x^6 h(4-zx²)/(1-zx²)^2.
    # Decompose K=I+z² ((k²-4z)R(z²)/3-S(z)).
    mag = dot(map(abs, q), [comb(j + beta, min(j, (j + beta) // 2)) for j in range(len(q))])
    M = lambda k: dot(q, moment(0, beta, len(q) - 1, k))
    r = [M(8 + 4 * j) for j in range(count)]
    r.append(-mag * moment(0, beta - 1, 0, 8 + 4 * count)[0])
    c = [-M(6 + 2 * i) * (4 + i) for i in range(count * 2)]
    c.extend(
        [
            -mag
            * (
                (2 * count + 4) * moment(0, beta - 1, 0, 6 + 4 * count)[0]
                + moment(0, beta - 2, 0, 8 + 4 * count)[0]
            ),
            0,
        ]
    )
    for j, t in enumerate(r):
        c[2 * j] += K * K * t / 3
        c[2 * j + 1] -= 4 * t / 3
    return polynomial_min(r), c


def coarse(q, beta, zmax):
    # |I| k <= ∫ x |q(x)| (2-y) (1-x)^beta/(1-y)^3 dx,
    # with a decreasing envelope (1-x)/(1-zmax x²).
    col, d = controls(
        [
            dot(q, [Q(comb(j, r) * comb(j + beta + r, r) * (-1) ** (j - r)) for j in range(len(q))])
            for r in range(len(q))
        ]
    )
    qnorm = Q(0)

    def parts(v, depth):
        if depth:
            l, r = split(v)
            yield from parts(l, depth - 1)
            yield from parts(r, depth - 1)
        else:
            yield v

    for j, v in enumerate(parts(col, 5)):
        x = Q(j, 32)
        qnorm += (
            Q(2 * (j + 1) * sum(abs(t) + 5 * len(q) for t in v), 1024 * len(v) * d)
            * (1 - x) ** beta
            / (1 - zmax * x * x) ** 3
        )
    return qnorm


def high_k(q, beta, K):
    R, C = large_coeff(q, beta, K)
    if R < 0:
        return False
    v, d = controls(C)
    w, h = split(v)
    u, g = split(w)
    f, e = split(u)
    c = Q(min(v), d)
    if c <= 0:
        return False
    # z in [0,1/8], [1/8,1/2], [1/2,1]. Every quantity below
    # includes the tail of the geometric expansion, even at z=1.
    base, L, mid = spin_remainder(q, beta, Q(1, 8), K)
    return (
        base * 4 * K**4 * c >= L * L
        and Q(min(min(e), min(g)), d) * K**4 >= 64 * mid
        and Q(min(h), d) * K >= 4 * coarse(q, beta, Q(1))
    )


def local_spin(q, beta, k, N, K):
    """Newton in k²,t only suggests which physical integer spin to add."""
    data, err = _kernels(K, N, 70)
    M = [dot(q, moment(0, beta, len(q) - 1, 2 * i + 2)) for i in range(len(data))]
    # Expand in t through order 6. No truncated column is ever used
    # to add a constraint or to certify a point.
    cols = [
        [number(Q(v * row[r], d) * m) if len(row) > r else 0 for (row, v, d), m in zip(data, M)]
        for r in range(7)
    ]
    u = (number(k) / K) ** 2
    t = mp.mpf(0)
    for it in range(9):
        vals = []
        for col in cols:
            f = g = h = 0
            for v in reversed(col):
                h, g, f = h * u + 2 * g, g * u + f, f * u + v
            vals.append((f, g, h))
        f = g = h = df = dg = ddf = 0
        for a, b, c in reversed(vals):
            ddf, dg, df, h, g, f = (
                ddf * t + 2 * df,
                dg * t + g,
                df * t + f,
                h * t + c,
                g * t + b,
                f * t + a,
            )
        det = ddf * h - dg**2
        if it == 0 and df >= 0:
            return None
        if h <= 0 or det <= 0:
            return None
        dv = (g * ddf - dg * df) / det
        dt = (df * h - g * dg) / det
        u, t = u - dv, t - dt
        if not (0 < u < 1 and t > 0):
            return None
        if t > 1:
            t = mp.mpf(1)
            u += dv
            break
        if abs(dv) + abs(dt) < mp.mpf("1e-20"):
            break
    return (N / mp.sqrt(t), u)
