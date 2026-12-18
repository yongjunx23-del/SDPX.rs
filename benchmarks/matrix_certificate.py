"""Exact dual recovery for the massive planar matrix hierarchy."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import lcm

import mpmath as mp
from common import axpy, scalar


def recover(conic, z, bits):
    """Find exact dual weights in unscaled symmetric coordinates."""
    if len(z) != len(conic.exact):
        raise ValueError("bad dual vector length")
    scale = 1 << bits
    weights = [Q(int(mp.nint(mp.mpf(a) * v * scale)), scale) for a, (_, v) in zip(z, conic.exact)]
    rhs = {i: v for i, v in enumerate(conic.q) if v}
    for (row, _), c in zip(conic.exact, weights):
        axpy(rhs, -c, row)
    rhs.pop(None, None)
    pivots = {}
    for j in sorted(range(len(weights)), key=lambda j: len(conic.exact[j][0])):
        r = dict(conic.exact[j][0])
        r.pop(None, None)
        v = {j: 1}
        while r:
            i = min(r)
            c = r.pop(i)
            if i not in pivots:
                pivots[i] = ({k: Q(a) / c for k, a in r.items()}, {k: Q(a) / c for k, a in v.items()})
                break
            rest, expr = pivots[i]
            axpy(r, -c, rest)
            axpy(v, -c, expr)
        if len(pivots) == len(conic.q):
            break
    for i, (rest, expr) in sorted(pivots.items()):
        c = rhs.pop(i, 0)
        if c:
            axpy(rhs, -c, rest)
            for k, a in expr.items():
                weights[k] += c * a
    if rhs:
        raise ArithmeticError("inconsistent dual objective")
    return weights


def psd(m):
    """Exact fraction-free LDL. A zero diagonal must have a zero row."""
    if not m:
        return True
    n = len(m)
    den = lcm(*(a.denominator for row in m for a in row))
    u = [[a.numerator * (den // a.denominator) for a in row] for row in m]
    last = 1
    for j in range(n):
        p = u[j][j]
        if p < 0:
            return False
        if not p:
            if any(row[j] for row in u[j + 1 :]):
                return False
            continue
        for i in range(j + 1, n):
            c = u[i][j]
            for k in range(j + 1, i + 1):
                u[i][k], rem = divmod(p * u[i][k] - c * u[k][j], last)
                if rem:
                    raise ArithmeticError("non-integral Bareiss pivot")
        last = p
    return True


def border_terms(u, l):
    """Eliminate the border once, while retaining all three quadratic forms."""
    k = len(l)
    m = len(u) - k
    z = [row[m:] for row in u[m:]]
    p = [[Q(0)] * (j + 1) for j in range(k)]
    jmat = [[Q(0)] * (j + 1) for j in range(k)]
    if not m:
        return z, p, jmat
    left = [row[:m] for row in u[:m]]
    cols = [row[:m] for row in u[m:]]
    off = [[t / 2 for t in row] for row in l]
    for h in range(m):
        t = left[h][h]
        if not t:
            if any(row[h] for row in cols + off):
                raise ArithmeticError("invalid entropy border kernel")
            continue
        for i in range(k):
            for j in range(i + 1):
                z[i][j] -= cols[i][h] * cols[j][h] / t
                a = (off[i][h] + cols[i][h]) * (off[j][h] + cols[j][h]) / t
                p[i][j] += a
                jmat[i][j] += a - off[i][h] * off[j][h] / t
        for row in left[h + 1 :] + cols + off:
            c = row[h] / t
            for i in range(h + 1, len(row)):
                row[i] -= c * left[i][h]
    return z, p, jmat


def on_grid(m, scale):
    return [[(a.numerator * scale) // a.denominator for a in row] for row in m]


def positive_lower(m):
    """Conservative fixed-point LDL. Each integer division rounds down.
    Subtract the remaining dimension on the diagonal after each update
    so the next integer Schur complement is a Loewner lower bound.
    """
    n = len(m)
    for j, row in enumerate(m):
        p = row[j]
        if p <= 0:
            return False
        for i in range(j + 1, n):
            u = m[i]
            c = u[j]
            for k in range(j + 1, i + 1):
                u[k] -= c * m[k][j] // p
            u[i] -= n - j - 1
    return True


def minorant(z, p, j, v, w, scale, at, s, a, b):
    # Z and P are PSD. Rounding their scalar multipliers downward
    # only decreases the pencil. All other multipliers are dyadic.
    n = len(z)
    if scale % at.denominator:
        raise ArithmeticError("subdivision below fixed-point resolution")
    t = int(at * scale)
    jj = int(s * scale)
    y = a.numerator * scale // a.denominator
    d = b.numerator * scale // b.denominator
    # Every rounded coefficient matrix has error norm <= n grid units.
    # Allow another n for rounding the sum to the same grid.
    error = n + (n * (scale + t + abs(jj) + abs(y) + abs(d)) + scale - 1) // scale
    result = []
    for i in range(n):
        row = [
            v[i][k] + (t * w[i][k] + jj * j[i][k] + y * z[i][k] + d * p[i][k]) // scale
            for k in range(i + 1)
        ]
        row[i] -= error
        result.append(row)
    return positive_lower(result)


def tangent(z, p, j, v, w, scale, r, logr, at, inv):
    """Exact lower bound on a tangent of the Schur complement."""
    h = r - 1
    delta = at - r
    lo, hi = logr
    if inv:
        # a(t)=t*log t, d(t)=a(t)-t+1.
        v, w = w, v
        a = at * lo + delta
        dr, ds = r * lo - h, r * hi - h
        dp, dq = lo, hi
    else:
        # a(t)=-log t, d(t)=a(t)+t-1.
        a = -hi - delta / r
        dr, ds = h - hi, h - lo
        dp = dq = h / r
    if dr <= 0:
        raise ArithmeticError("insufficient logarithm precision")
    # -1/g(t)=-(t-1)^2/d(t). Since d'>=dp and d'<=dq<=0, choose
    # the appropriate derivative endpoint for each signed displacement.
    slope = (
        (-2 * h / ds + h * h * dp / (dr * dr)) if delta >= 0 else (-2 * h / dr + h * h * dq / (ds * ds))
    )
    b = -h * h / dr + delta * slope
    s = 1 - at if inv else at - 1
    return minorant(z, p, j, v, w, scale, at, s, a, b)


def cone_proof(u, l, v, w, bits):
    """Prove the scalar spectral pencil on (0,1] and its reciprocal.

    The Schur complement in MATRIX_MODEL.md has PSD coefficients for
    both convex functions. Thus one tangent at the midpoint bounds the
    *entire* interval. Failed tests only trigger subdivision or rejection.
    """
    if not psd(u):
        return False, "U", 0
    z, p, j = border_terms(u, l)
    scale = 1 << bits
    z, p, j, v, w = [on_grid(mat, scale) for mat in (z, p, j, v, w)]
    nodes = 0

    def cover(lo, hi, depth, inverse):
        nonlocal nodes
        nodes += 1
        r = (lo + hi) / 2
        x = Decimal(r.numerator) / Decimal(r.denominator)
        if Q(x) != r:
            raise ArithmeticError("rounded interval midpoint")
        # Decimal.ln is correctly rounded. The two neighbouring decimal
        # numbers enclose the logarithm. All subsequent arithmetic is exact.
        a = x.ln()
        interval = Q(a.next_minus()), Q(a.next_plus())
        if all(tangent(z, p, j, v, w, scale, r, interval, endpoint, inverse) for endpoint in (lo, hi)):
            return True
        if depth > bits // 2 + 8:
            return False
        return cover(lo, r, depth + 1, inverse) and cover(r, hi, depth + 1, inverse)

    with localcontext() as ctx:
        ctx.prec = max(60, bits // 2 + 18)
        for inv in (False, True):
            if not cover(Q(0), Q(1), 0, inv):
                return False, ("inv" if inv else "orig"), nodes
    return True, "ok", nodes


def verify(conic, weights, bits):
    """Verify exact stationarity, the constant term and every dual cone."""
    if len(weights) != len(conic.exact):
        raise ValueError("bad dimension")
    eq = {i: v for i, v in enumerate(conic.q) if v}
    for weight, (row, _) in zip(weights, conic.exact):
        axpy(eq, -weight, row)
    bound = eq.pop(None, 0)
    if eq:
        return False, "residual", len(eq)
    it = iter(map(Q, weights))

    def block(n):
        return [[next(it) / (1 if i == j else 2) for i in range(j + 1)] for j in range(n)]

    count = 0
    for pos, cone in enumerate(conic.cones):
        key, n = next(iter(cone.items()))
        if key == "PSDTriangleConeT":
            if not psd(block(n)):
                return False, ("PSD", pos, n), count
        else:
            if key == "OpRelEntropyLimitConeT":
                n, m = n
            elif key == "OpRelEntropyConeT":
                m = 0
            else:
                raise ValueError(key)
            u = block(n)
            border = [[next(it) for j in range(m)] for i in range(n - m)]
            ok, reason, t = cone_proof(u, border, block(n - m), block(n - m), bits)
            count += t
            if not ok:
                return False, (reason, pos, n, m), count
    if next(it, None) is not None:
        raise ValueError("incomplete dual vector")
    return True, bound, count


def interior(cones):
    """One strictly dual-feasible point per independent cone."""

    def identity(n):
        return [int(i == j) for j in range(n) for i in range(j + 1)]

    out = []
    for cone in cones:
        key, n = next(iter(cone.items()))
        if key == "PSDTriangleConeT":
            out += identity(n)
        elif key == "OpRelEntropyLimitConeT":
            n, m = n
            out += identity(n) + [0] * (m * (n - m)) + identity(n - m) * 2
        elif key == "OpRelEntropyConeT":
            out += identity(n) * 3
        else:
            raise ValueError(key)
    return out


def check_energy(model, weights, bits):
    """Recheck without the approximate solution or the search objective."""
    sign = model.objective_factor
    out = dict(certified=False)
    if Q(model.meta["coupling"]) == 0:
        key = "ground" if model.meta["gauss"] else "energy"
        endpoint = model.meta["interval_enclosures"][key][0 if sign == 1 else 1]
        return dict(certified=True, method="harmonic", energy=endpoint)
    ok, val, count = verify(model.exact, weights, bits)
    out.update(method="rational-dual", intervals_tested=count)
    if not ok:
        out["rejection"] = val
        return out
    bound = Q(model.offset) + sign * val
    # The physical decimal must round outwards, including for upper bounds.
    with localcontext() as ctx:
        ctx.prec = bits * 30103 // 100000 + 4
        ctx.rounding = "ROUND_FLOOR" if sign == 1 else "ROUND_CEILING"
        energy = str(Decimal(bound.numerator) / bound.denominator)
    out.update(certified=True, energy=energy, rational=str(bound), stationarity="exact")
    return out


def certify(model, bits, tols, solve):
    """Find a strictly interior candidate, then check it on the original model.

    The auxiliary objective q-delta*F'*e restores a margin when delta*e
    is added to its multiplier. It is only a search heuristic. Acceptance
    requires exact stationarity for q and a fresh dual-cone proof.
    """
    if Q(model.meta["coupling"]) == 0:
        return check_energy(model, [], bits)
    c = model.exact
    e = interior(c.cones)
    delta = Q(str(tols["tol_gap_abs"])) / (1024 * (len(e) + 1))
    q = dict(enumerate(c.q))
    for d, (row, _) in zip(e, c.exact):
        if d:
            axpy(q, -delta, row)
    obj = [scalar(q.get(i, 0), bits) for i in range(len(c.q))]
    tighter = {
        k: scalar(min(Q(str(tols[k])), delta / factor), bits)
        for k, factor in (("tol_gap_abs", 16), ("tol_gap_rel", 16), ("tol_feas", 10**9))
    }
    aux = solve(obj, tighter)
    info = {k: aux.get(k) for k in ("status", "accepted", "iterations", "solve_s", "residuals")}
    # Only the original physics solve has an optimization acceptance gate.
    # An auxiliary iterate is a candidate vector, regardless of its status.
    # The exact proof below decides whether it is a valid witness.
    if "z" not in aux:
        return dict(certified=False, search=info, rejection="no finite candidate")
    z = [mp.mpf(v) + d * delta.numerator / mp.mpf(delta.denominator) for d, v in zip(e, aux["z"])]
    weights = recover(c, z, bits)
    out = check_energy(model, weights, bits)
    out["search"] = info
    if out["certified"]:
        out["weights"] = [str(v) for v in weights]
    return out


def replay(path, profile):
    """Rebuild the exact moment pencils and check only the stored witness."""
    import json

    import bench

    with open(path) as f:
        r = json.load(f)
    p, meta, cert = r["precision"], r["model"], r["certificate"]
    if r["benchmark"] not in ("sdp_matrix_quartic", "ore_thermal_mqm"):
        raise ValueError("expected a two-matrix result")
    args = [
        r["benchmark"],
        "--L",
        str(meta["L"]),
        "--mass",
        meta["mass"],
        "--lambda",
        meta["coupling"],
        "--precision",
        str(p),
        "--bound",
        r["bound"],
        "--profile",
        profile,
        "--threads",
        str(r["threads"]),
        "--certify",
    ]
    if meta["beta"] is not None:
        args += ["--beta", meta["beta"]]
    with mp.workprec(p + 70):
        result = check_energy(
            bench.generate(bench.parse(args)), [Q(s) for s in cert.get("weights", [])], p
        )
    if not result["certified"] or any(result.get(k) != cert.get(k) for k in ("energy", "rational")):
        raise ValueError("invalid energy certificate")
    return result


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Recheck an energy certificate against the exact pencils."
    )
    parser.add_argument("result")
    parser.add_argument("--profile", choices=("release", "fast"), default="release")
    args = parser.parse_args()
    print(json.dumps(replay(args.result, args.profile)))
