"""Independent outward-rounded bounds for planar D=2 bosonic matrix mechanics.

These bounds use comparison Hamiltonians. They do not use the numerical SDP
objective, relaxation residuals, or published target values. See MATRIX_MODEL.md.
"""

from functools import lru_cache

import mpmath as mp
from mpmath.ctx_iv import MPIntervalContext


def ratio(iv, q):
    return iv.mpf(q.numerator) / q.denominator


def outward(x, lower):
    """Export one binary interval endpoint to a directed decimal endpoint."""
    sign, mant, exp, _ = x._mpi_[0 if lower else 1]
    digits = 35
    n = (-1 if sign else 1) * int(mant) * 10**digits
    m = n << exp if exp >= 0 else ((n >> -exp) if lower else -((-n) >> -exp))
    a, b = divmod(abs(m), 10**digits)
    return ("-" if m < 0 else "") + f"{a}.{b:0{digits}d}"


def box(lo, hi):
    return [outward(lo, True), outward(hi, False)]


@lru_cache(maxsize=128)
def enclosures(g, mass, beta=None):
    if g < 0 or mass <= 0 or (beta is not None and beta <= 0):
        raise ValueError("expected m > 0, lambda >= 0 and beta > 0")
    with mp.workprec(250):
        iv = MPIntervalContext()
        iv.prec = 240
        coupling, m = ratio(iv, g), ratio(iv, mass)

        def upper(b=None):
            # Any positive trial frequency gives a Gibbs variational upper
            # bound. Optimize in ordinary arithmetic, enclose its value anew.
            if not g:
                w = m
            else:
                gg, mm = mp.mpf(coupling.a), mp.mpf(m.a)

                def eq(w):
                    z = mp.coth(mp.mpf(b.a) * w / 2) if b is not None else 1
                    return w * w - mm * mm - gg * z / w

                lo, hi = mp.mpf(0), max(mp.mpf(1), 2 * mm)
                while eq(hi) < 0:
                    hi *= 2
                for _ in range(84):
                    mid = (lo + hi) / 2
                    if eq(mid) < 0:
                        lo = mid
                    else:
                        hi = mid
                w = iv.mpf(mp.nstr(hi, 30))
            v = 1 / (2 * w)
            f = w
            if b is not None:
                y = iv.exp(-b * w)
                v *= (1 + y) / (1 - y)
                f += 2 * iv.log(1 - y) / b
            # Two independent Gaussian matrices: <tr [Z,Zbar]^2>/2=v^2.
            return f + (m * m - w * w) * v + coupling * v * v

        # BO operator lower bound: fix X, retain the exact zero-point
        # energy of Y, then use Jensen on each row of the frequency sum.
        # Split T_X into two fractions c^2 and 1-c^2; compare the resulting
        # planar 1-matrix fermions with harmonic and |x| potentials.
        lower = m
        if g:
            factor = (9 * iv.pi**2 * coupling / 128) ** (iv.mpf(1) / 3) * 3 / 5
            for i in range(64):
                c = iv.mpf(i) / 64
                lb = m * c + factor * ((1 - c * c) ** 2) ** (iv.mpf(1) / 3)
                if lb.a > lower.a:
                    lower = lb
        high = upper()
        out = dict(ground=box(lower, high))
        if beta is None:
            return out
        b = ratio(iv, beta)

        if g:
            # A secant of the concave function -log Z brackets its derivative E.
            # On the other end of the secant use H >= (1-a)*E0 + a*H_harm.
            # This is a comparison inequality only. No auxiliary SDP is needed.
            def log_bound(z):
                return max(
                    (
                        (z - a) * lower + a * m + 2 * iv.log(1 - iv.exp(-b * m * a)) / b
                        for a in (z * i / 16 for i in range(1, 17))
                    ),
                    key=lambda x: x.a,
                )

            hi = min((upper(b), high), key=lambda s: s.b)
            left = [iv.mpf(k) / 8 for k in range(1, 8)]
            right = [iv.mpf(k) / 4 for k in (5, 6, 7, 8, 10, 12, 16)]
            el = max([lower] + [(log_bound(c) - hi) / (c - 1) for c in right], key=lambda x: x.a)
            eh = min([(hi - log_bound(c)) / (1 - c) for c in left], key=lambda x: x.b)
        else:
            y = iv.exp(-b * m)
            el = eh = m * (1 + y) / (1 - y)
        out["energy"] = box(el, eh)
        return out
