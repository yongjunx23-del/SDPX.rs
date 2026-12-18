"""Smeared C_improved(2,-p²) dual, arXiv:2102.08951, (3.8)–(3.13).

f(p) dp = x^(D-3) (1-x)^beta q(x) dx with x=p/M.  The LP variables
are shifted Jacobi coefficients.  Endpoint derivatives are exact integers.
"""

from fractions import Fraction as Q
from math import ceil, comb, factorial

import mpmath as mp
from common import Conic, Model, number, scalar


def min_beta(dim):
    if dim < 5:
        raise ValueError("the gravity pole requires D >= 5")
    return (dim + 1) // 2


def jacobi(x, a, beta, order):
    """P_j^(beta,a)(2x-1), orthogonal against x^a (1-x)^beta on [0,1]."""
    z = 2 * x - 1
    p = [mp.mpf(1)]
    if order:
        p.append(((beta - a) + (beta + a + 2) * z) / 2)
    for j in range(2, order + 1):
        h = 2 * j + a + beta
        first = (h - 1) * ((h * (h - 2)) * z + beta * beta - a * a)
        last = 2 * (j + beta - 1) * (j + a - 1) * h
        p.append((first * p[-1] - last * p[-2]) / (2 * j * (j + a + beta) * (h - 2)))
    return p


def moment(a, beta, order, power):
    """Exact Jacobi moments by Rodrigues' formula, including structural zeros."""
    return [
        Q(
            comb(power, j) * factorial(a + power) * factorial(beta + j),
            factorial(a + power + beta + j + 1),
        )
        for j in range(order + 1)
    ]


def endpoint(j, a, beta, k, right):
    """d^k ((1-x)^beta P_j^(beta,a)(2x-1)) at 0 or 1."""
    v = 0
    for r in range(max(0, k - beta), min(k, j) + 1):
        s = k - r
        if right and s != beta:
            continue
        p = comb(j + beta, j - r) if right else (-1) ** (j - r) * comb(j + a, j - r)
        deriv = factorial(j + a + beta + r) // factorial(j + a + beta)
        v += comb(k, r) * (-1) ** s * (factorial(beta) // factorial(beta - s)) * deriv * p
    return v


def tail_coefficients(dim, beta, j):
    """Exact radial Fourier transform in the smallest odd d >= D-2.

    Up to a positive factor, k^(d+1) F_d(k) = A(1/k) + B(1/k)cos(k)
    + C(1/k)sin(k). Integrate F_1 by parts to termination, then apply
    F_(d+2) = -(2 pi/k) dF_d/dk. No truncated asymptotic remainder.
    """
    if beta < min_beta(dim):
        raise ValueError("beta is too low to suppress the endpoint oscillation")
    d = (dim - 2) | 1
    a = dim - 5
    terms = {}
    for r in range(j + beta + 1):
        re, im = [(0, -1), (1, 0), (0, 1), (-1, 0)][r % 4]
        u = endpoint(j, a, beta, r, False)
        v = endpoint(j, a, beta, r, True)
        terms[r + 1] = [-re * u, re * v, -im * v]
    for _ in range((d - 1) // 2):
        nxt = {}
        for k, (u, v, w) in terms.items():
            s = nxt.setdefault(k + 2, [0, 0, 0])
            s[0] += k * u
            s[1] += k * v
            s[2] += k * w
            t = nxt.setdefault(k + 1, [0, 0, 0])
            t[1] -= w
            t[2] += v
        terms = nxt
    if any(any(v) for k, v in terms.items() if k < d + 1):
        raise ArithmeticError("uncontrolled oscillatory boundary term")
    return [terms.get(i, (0, 0, 0)) for i in range(d + 1, max(terms) + 1)]


def bernstein(values, degree, cutoff):
    """Power series in 1/k -> degree-elevated Bernstein coefficients on cutoff/k."""
    return [
        sum(
            (Q(comb(i, r), comb(degree, r) * cutoff**r) * v for r, v in enumerate(values[: i + 1]) if v),
            Q(0),
        )
        for i in range(degree + 1)
    ]


def bisect(poly, depth):
    if not depth:
        yield from poly
        return
    left, right = [poly[0]], [poly[-1]]
    while len(poly) > 1:
        poly = [(u + v) / 2 for u, v in zip(poly, poly[1:])]
        left.append(poly[0])
        right.append(poly[-1])
    yield from bisect(left, depth - 1)
    yield from bisect(right[::-1], depth - 1)


def tail_rows(dim, beta, order, cutoff, depth=1):
    """Sufficient LP certificate on b*M >= cutoff, exact rational coefficients.

    For even D-2 use restriction from d=D-1: the lower-dimensional transform
    is the integral over the missing Fourier coordinate. All its radii are
    >= the original radius, so the certificate holds on the same half-line.
    """
    polys = [tail_coefficients(dim, beta, j) for j in range(order + 1)]
    degree = max(map(len, polys)) - 1
    seen = set()
    leading = [-endpoint(j, dim - 5, beta, 1, False) for j in range(order + 1)]
    for s, t in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        columns = []
        for coeff in polys:
            c = [u + s * v + t * w for u, v, w in coeff]
            columns.append(list(bisect(bernstein(c, degree, cutoff), depth)))
        for row in [leading, *zip(*columns)]:
            scale = max(map(abs, row))
            if scale:
                row = tuple(Q(v, scale) for v in row)
                if row not in seen:
                    seen.add(row)
                    yield row


def quadrature(a, beta, count, order):
    nodes, weights = mp.gauss_quadrature(count, "jacobi", beta, a)
    nodes = [(x + 1) / 2 for x in nodes]
    tests = [
        [w * x * x * p / (1 << (a + beta + 1)) for p in jacobi(x, a, beta, order)]
        for x, w in zip(nodes, weights)
    ]
    return nodes, list(zip(*tests))


def gegenbauer(z, dim, jmax):
    """Even, normalized Gegenbauer polynomials with P_J(1) = 1."""
    prev, curr = mp.mpf(1), z
    yield prev
    for j in range(2, jmax + 1):
        prev, curr = curr, ((2 * j + dim - 5) * z * curr - (j - 1) * prev) / (j + dim - 4)
        if j % 2 == 0:
            yield curr


def heavy(y, pj, dim, j):
    """m^4 C_improved from (3.8), y = p²/m², 0 <= y < 1."""
    if not j:
        return 2 + 3 * y
    dp = mp.mpf(j * (j + dim - 3)) / (dim - 2)
    return 2 + 3 * y + (2 - y) * (pj - 1) / (1 - y) ** 2 + 4 * dp * y**3 / (1 - y * y)


def impact(k, dim):
    """Normalized Fourier–Bessel kernel Ω_(D-2)(k), including Ω(0)=1."""
    if not k:
        return mp.mpf(1)
    return mp.hyp0f1(mp.mpf(dim - 2) / 2, -k * k / 4)


def finite_rows(dim, nodes, tests, jmax, masses, grid, cutoff):
    # M²/m² lies in (0,1]. k=b*M includes 0, the m -> infinity limit.
    for i in range(masses):
        z = mp.cos(mp.pi * i / (2 * masses)) ** 2
        y = [z * x * x for x in nodes]
        angular = [gegenbauer(1 - 2 * u, dim, jmax) for u in y]
        for j in range(0, jmax + 1, 2):
            # The j=0 constraint is affine in z, so its endpoints suffice.
            kernels = [heavy(u, next(g), dim, j) for u, g in zip(y, angular)]
            if j or not i:
                yield "mass", [mp.fdot(col, kernels) for col in tests]
    for k in range(grid + 1):
        b = mp.mpf(cutoff) * k / grid
        kernels = [impact(b * x, dim) for x in nodes]
        yield "impact", [mp.fdot(col, kernels) for col in tests]


def build(args):
    dim, order, bits = args.dim, args.degree, args.precision
    beta = min_beta(dim) if args.beta is None else int(args.beta)
    if beta < min_beta(dim):
        raise ValueError(f"beta must be at least {min_beta(dim)} in D={dim}")
    if args.jmax < 2 or args.jmax % 2 or order < 2 or args.b_max < 1:
        raise ValueError("use even jmax >= 2, degree >= 2 and b-max >= 1")
    if min(args.mass_nodes, args.b_nodes) < 2 or args.tail_splits < 0:
        raise ValueError("insufficient finite grid or negative tail depth")
    mass = Q(args.mass)
    if mass <= 0 or Q(args.gravity) <= 0:
        raise ValueError("M and 8*pi*G_N must be positive")
    if args.observable == "g2" and args.bound == "upper":
        raise ValueError(
            "C_improved at b=0 forces the g2 coefficient nonnegative; choose g3 for two-sided bounds"
        )
    a = dim - 5
    pole, zero, two = (moment(a, beta, order, k) for k in (0, 2, 4))
    weights = {"g2": [2 * x for x in zero], "g3": [mass**2 * x for x in two]}
    sign = 1 if args.bound == "lower" else -1
    norm = [sign * x for x in weights[args.observable]]
    other = "g3" if args.observable == "g2" else "g2"
    obj = [
        Q(args.gravity) * x / mass**2 + Q(getattr(args, other)) * y for x, y in zip(pole, weights[other])
    ]
    count = max(40, args.b_max + order + ceil(bits / 3), order + args.jmax + ceil(bits / 4))
    if args.quadrature is not None:
        if args.quadrature < count:
            raise ValueError(
                f"use at least {count} nodes to resolve this spin, impact and precision range"
            )
        count = args.quadrature
    nodes, tests = quadrature(a, beta, count, order)
    moment_error = max(abs(mp.fsum(col) - number(exact)) for col, exact in zip(tests, zero))
    if moment_error > mp.ldexp(1, -bits):
        raise ArithmeticError("Gauss-Jacobi moment check failed")
    tail = list(tail_rows(dim, beta, order, args.b_max, args.tail_splits))
    grid = list(finite_rows(dim, nodes, tests, args.jmax, args.mass_nodes, args.b_nodes, args.b_max))
    all_rows = []
    for _, row in grid:
        size = max(map(abs, row))
        if not size:
            raise ArithmeticError("unresolved functional")
        all_rows.append({j: v / size for j, v in enumerate(row) if v})
    all_rows.extend({j: v for j, v in enumerate(row) if v} for row in tail)
    conic = Conic(bits, order + 1)
    # Normalize the overall scale of the dual before equilibration. The
    # homogeneous rows are unchanged under this positive coordinate change.
    unit = 1 / (2 * zero[0])
    conic.objective({j: unit * c for j, c in enumerate(obj)})
    conic.linear([{None: -1, **{j: unit * c for j, c in enumerate(norm)}}], equality=True)
    conic.linear(all_rows)

    def check(x):
        # Use exact rationals for the analytic half-line. Correct only the
        # exported *witness*, never the optimizer's point or stopping test.
        q = [unit * Q(str(t)) for t in x]

        def dot(u, v):
            return sum((aa * bb for aa, bb in zip(u, v)), Q(0))

        worst = min(dot(q, r) for r in tail)
        # Project a copy onto the *same* homogeneous halfspaces with
        # a tiny interior margin. Moving the constant alone can make a
        # finite-spin row negative in D>5. Renormalize exactly afterwards.
        rows = [tuple(number(row.get(j, 0)) for j in range(order + 1)) for row in all_rows]
        z = list(map(number, q))
        violation = -min(mp.fdot(z, r) for r in rows)
        margin = max(mp.ldexp(max(map(abs, z)), 2 - bits), violation / 64)
        for _ in range(96):
            if min(mp.fdot(z, r) for r in rows) >= 0:
                break
            for r in rows:
                diff = 2 * margin - mp.fdot(z, r)
                if diff > 0:
                    step = diff / mp.fdot(r, r)
                    z = [a + step * b for a, b in zip(z, r)]
        fixed = [Q(str(x)) for x in z]
        shift = max(abs(a - b) for a, b in zip(q, fixed))
        q = fixed
        den = dot(q, norm)
        if den <= 0:
            return {"tail_certified": False, "normalization": "nonpositive"}
        q = [v / den for v in q]
        minimum = min(dot(q, r) for r in tail)
        observed = {
            name: min(mp.fdot(list(map(number, q)), row) for k, row in grid if k == name)
            for name in ("mass", "impact")
        }
        return dict(
            tail_certified=minimum >= 0,
            grid_nonnegative=min(observed.values()) >= 0,
            tail_min=scalar(minimum, bits),
            raw_tail_min=scalar(worst, bits),
            correction=scalar(shift, bits),
            witness=[str(v) for v in q],
            witness_bound=scalar(-sign * dot(obj, q), bits),
            minimum_mass=scalar(observed["mass"], bits),
            minimum_impact=scalar(observed["impact"], bits),
            grid_only=True,
        )

    meta = dict(
        dimension=dim,
        beta=beta,
        beta_min=min_beta(dim),
        degree=order,
        jacobi=[beta, a],
        coefficient_unit=str(unit),
        mass=args.mass,
        eight_pi_G=args.gravity,
        fixed={other: getattr(args, other)},
        jmax=args.jmax,
        mass_nodes=args.mass_nodes,
        b_nodes=args.b_nodes + 1,
        bM_cutoff=args.b_max,
        tail_rows=len(tail),
        tail_dimension=(dim - 2) | 1,
        tail_splits=args.tail_splits,
        quadrature=count,
        quadrature_bits=mp.mp.prec,
        moment_error=scalar(moment_error, bits),
        observable=args.observable,
        scope="finite even-spin/mass and impact grids plus certified analytic impact tail",
    )
    return Model(conic.problem(), meta, check, -sign)
