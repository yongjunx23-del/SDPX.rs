"""D=5 separation on whole mass and impact intervals.

The unknowns remain shifted Jacobi coefficients. Only the one-dimensional
*checks* are polynomials, in z=M²/m² or (b M / B)². Integer Bernstein lower
bounds cover the gaps between grid points. No decision uses a Float64
prediction, rounded CFT data or a truncated series without its remainder.
"""

from fractions import Fraction as Q
from math import comb

from common import number, scalar

from .enclosure import cover, dot, evaluate
from .gravity import moment, tail_rows
from .spin import _kernels, compact_check, fix_spin, high_k, local_spin


def mass_kernel(j, terms):
    """K_j(y) = polynomial(y) - 2 P'_j(1)/(1+y), even spin only."""
    if not j:
        return [Q(2), Q(3)], Q(0)
    d = Q(j * (j + 2), 3)
    r = [Q(0)] * (j + 3)
    # P_j(1-2y) = U_j(1-2y)/(j+1). Remove both factors (1-y)
    # symbolically. Evaluating near m=M must not lose cancellation.
    v = Q(1)
    for k in range(1, j + 1):
        v *= Q(2 * (k - 1 - j) * (k + 1 + j), k * (2 * k + 1))
        r[k] += 2 * v
        r[k + 1] += v
        r[k + 2] -= v
    r[3] += 4 * d
    r[4] -= 4 * d
    r[0] += 2 * d
    r[1] -= 4 * d
    r[2] += 2 * d
    for sign in (1, 1, -1):
        for i in range(1, len(r)):
            r[i] += sign * r[i - 1]
        if r.pop():
            raise ArithmeticError("uncancelled even-spin pole")
    r[0] += 2
    r[1] += 3
    r += [Q(0)] * max(0, terms - len(r))
    # (1-((1-2y)/3)^terms)/(1+y) has uniform error <= 3^-terms.
    den = 3**terms
    prev = den - 1
    for k in range(terms):
        if k:
            prev = -comb(terms, k) * (-2) ** k - prev
        r[k] -= 2 * d * Q(prev, den)
    return r, 2 * d / den


def impact_kernel(B, bits):
    # sinc(b M x) on the entire compact interval. Stop only once
    # successive alternating terms decrease for *every* x in [0,1].
    out = [Q(1)]
    while True:
        k = len(out)
        v = -out[-1] * Q(B * B, (2 * k) * (2 * k + 1))
        if abs(v) < Q(1, 1 << bits) and abs(v) < abs(out[-1]):
            return out, abs(v)
        out.append(v)


class Separator:
    """Independent exact envelope for a D=5 candidate, including fixed-mass high spin."""

    def __init__(self, args, meta, settings=None):
        self.bits = args.precision
        self.unit = Q(meta["coefficient_unit"])
        self.beta = beta = meta["beta"]
        self.order = n = args.degree
        self.B = args.b_max
        # For negative g3 normalization the leading Regge moment can
        # vanish; keep more nearby integer spins in the first cut batch.
        self.jmax = args.audit_jmax or max(
            args.jmax, 32, 3 * self.B + (self.B % 2) if args.bound == "upper" else 0
        )
        self.spins = {}
        if self.jmax < args.jmax or self.jmax % 2:
            raise ValueError("audit-jmax must be even and at least jmax")
        self.jmax = max(self.jmax, 2 * (self.B // 2))
        self.tail = list(tail_rows(5, beta, n, self.B, args.tail_splits))
        self.sign = 1 if args.bound == "lower" else -1
        mass = Q(args.mass)
        unit = moment(0, beta, n, 0)
        weights = {
            "g2": [2 * x for x in moment(0, beta, n, 2)],
            "g3": [mass**2 * x for x in moment(0, beta, n, 4)],
        }
        self.norm = [self.sign * x for x in weights[args.observable]]
        other = "g3" if args.observable == "g2" else "g2"
        self.obj = [
            Q(args.gravity) * x / mass**2 + Q(getattr(args, other)) * v
            for x, v in zip(unit, weights[other])
        ]
        # Bernstein coefficients of P_i^(beta,0)(2x-1) have magnitudes
        # C(i+beta,j). Their maximum bounds |q| on [0,1].
        self.envelope = [comb(i + beta, min(i, (i + beta) // 2)) for i in range(n + 1)]
        acc = self.bits + 32
        count = (acc + 2 * self.jmax.bit_length() + 1) * 2 // 3 + 4
        self.tests = {"impact": impact_kernel(self.B, acc)}
        self.tests.update({j: mass_kernel(j, count) for j in range(0, self.jmax + 1, 2)})
        self.moments = [
            moment(0, beta, n, 2 * k + 2) for k in range(max(len(a) for a, _ in self.tests.values()))
        ]
        # J -> infinity at fixed z: integral f(x)*x^6/(1-z^2*x^4).
        # Its remainder after K terms is bounded on [0,1] using
        # (1-x)^beta/(1-x^4) <= (1-x)^(beta-1).
        K = 96
        self.regge = [moment(0, beta, n, 8 + 4 * k) for k in range(K)]
        self.rem = moment(0, beta - 1, 0, 8 + 4 * K)[0]
        self.reference = self.inspect([Q(1)] + [Q(0)] * n)
        self.size = 1 + 1 + args.mass_nodes * (args.jmax // 2) + meta["b_nodes"] + len(self.tail)
        self.tail_start = self.size - len(self.tail)
        # m=M is the first node and includes J=0. Existing rows already
        # carry the reciprocal of their largest coefficient.
        self.indices = {(j, Q(1)): (1 + j // 2, None) for j in range(0, args.jmax + 1, 2)}
        self.guess = None
        self.forecast = False
        self.history = []
        self.target = Q(
            str(
                (settings or {}).get(
                    "tol_gap_abs", args.tol_gap or ("1e-10" if self.bits == 53 else "1e-21")
                )
            )
        )

    def inspect(self, q):
        mom = [dot(q, col) for col in self.moments]
        mag = dot(map(abs, q), self.envelope)
        total = mag * self.moments[0][0]
        for_test = {}
        for key, (coefs, eps) in self.tests.items():
            c = [a * b for a, b in zip(coefs, mom)]
            for_test[key] = (c, eps * total)
        # Keep u^K in the error term. Dropping it would add an artificial
        # order-one deficit at u=0, exactly where the J² term can vanish.
        for_test["regge"] = ([dot(q, col) for col in self.regge] + [-self.rem * mag], Q(0))
        return {
            key: (list(cover(poly, err, self.bits)), poly, err) for key, (poly, err) in for_test.items()
        }

    def row(self, name, z):
        if name == "regge" and not z:
            return self.regge[0]
        if name == "regge":
            # A finite partial sum would not be a necessary condition.
            # Direct integral for the separator only. The independent
            # geometric remainder still decides verification.
            import mpmath as mp

            from .gravity import jacobi

            r = number(z)
            return [
                mp.quad(
                    lambda x: (
                        x**8
                        * (1 - x) ** self.beta
                        * jacobi(x, 0, self.beta, self.order)[i]
                        / (1 - r * x**4)
                    ),
                    [0, 1],
                )
                for i in range(self.order + 1)
            ]
        coef = self.kernel(name)
        return [
            evaluate([a * t[j] for a, t in zip(coef, self.moments)], z) for j in range(self.order + 1)
        ]

    def spin_row(self, K, n):
        key = f"J{n - 1}@{K}"
        if key not in self.spins:
            N = self.jmax + 3 if K == self.B else K + 1
            if n < N:
                raise ValueError("invalid spin envelope")
            data, _ = _kernels(K, N, self.bits + 32)
            self.spins[key] = fix_spin(data, N, n)
            self.extend(len(data))
        return key

    def kernel(self, key):
        return self.spins[key] if key in self.spins else self.tests[key][0]

    def extend(self, size):
        self.moments.extend(
            moment(0, self.beta, self.order, 2 * i + 2) for i in range(len(self.moments), size)
        )

    def relocate(self, x, moving, positions):
        # A double zero at infinite spin often splits at finite spin.
        # Predict its continuous location, then choose an allowed even J.
        import mpmath as mp

        pred = []
        q = [Q(str(v)) for v in x]
        N = self.jmax + 3
        for (name, _), u in zip(moving, positions):
            if name == "impact" or (isinstance(name, str) and name.startswith("J")):
                rec = local_spin(q, self.beta, self.B * mp.sqrt(u), N, self.B)
                if rec:
                    radius, at = rec
                    if radius < 1 << (self.bits // 2) and 0 < at < 1:
                        n = 2 * int(radius / 2) + 1
                        key = self.spin_row(self.B, n)
                        pred.append((key, at))
                        continue
            pred.append((name, u))
        return pred

    def contacts(self, q, tests, override=None, depth=0):
        """Predict contact positions of the semi-infinite LP.

        At an interior contact both R(t) q and R'(t) q vanish. Newton's
        equations also impose the stationarity condition A(t)' y = c.
        The predictor has no say in feasibility: only ordinary LP rows are
        added, followed by the same exact interval audit on the new result.
        """
        import mpmath as mp

        if self.forecast:
            return []
        n = len(q)
        near = mp.sqrt(number(self.target))
        ti = [i for i, t in enumerate(self.tail) if abs(number(dot(t, q))) <= near]
        fixed = [self.norm] + [self.tail[i] for i in ti]
        endpoints = []
        moving = []
        for key, (panels, poly, err) in tests.items():
            if key != "regge":
                if abs(number(evaluate(poly, Q(1)))) <= near:
                    fixed.append(self.row(key, Q(1)))
                    endpoints.append((key, Q(1)))
                moving.extend(
                    (key, loc)
                    for low, loc, _ in panels
                    if low < 0 and 0 < loc < 1 and evaluate(poly, loc) + err < 0
                )
            elif abs(number(poly[0])) <= near:
                fixed.append(self.regge[0])
                endpoints.append((key, Q(0)))
        if override is not None:
            moving = override
        k = len(fixed)
        m = len(moving)
        r = k + m
        if not m or r > n or r + m < n:
            return []
        x = mp.matrix(list(map(number, q)))
        z = mp.matrix([number(t) for _, t in moving])
        c = mp.matrix(list(map(number, self.obj)))
        A = mp.matrix(r, n)
        for i, f in enumerate(fixed):
            for j, t in enumerate(f):
                A[i, j] = number(t)
        # Evaluate the kernel, first and second derivatives in one pass.
        modes = {
            key: [[number(t * f) for t, f in zip(col, self.kernel(key))] for col in zip(*self.moments)]
            for key in {key for key, _ in moving}
        }
        D = mp.matrix(m, n)
        H = mp.matrix(m, n)
        for step in range(8):
            for i, (key, _) in enumerate(moving):
                t = z[i]
                for j, w in enumerate(modes[key]):
                    a = b = h = 0
                    for f in reversed(w):
                        h, b, a = h * t + 2 * b, b * t + a, a * t + f
                    A[k + i, j], D[i, j], H[i, j] = a, b, h
            system = mp.matrix(r + n + m)
            rhs = mp.matrix(r + n + m, 1)
            rhs[0] = 1
            rhs[r : r + n, :] = c
            system[:r, :n] = A
            system[r : r + n, n : n + r] = A.T
            system[r + n :, :n] = D
            slope, curve = D * x, H * x
            try:
                if not step:
                    y = mp.lu_solve(A * A.T, A * c)
                for i in range(m):
                    if curve[i] <= 0:
                        return []
                    system[k + i, n + r + i] = slope[i]
                    system[r : r + n, n + r + i] = D[i, :].T * y[k + i]
                    system[r + n + i, n + r + i] = curve[i]
                u = mp.lu_solve(system, rhs)
            except (ZeroDivisionError, ValueError):
                return []
            x, y, delta = u[:n, :], u[n : n + r, :], u[n + r :, :]
            z += delta
            if not all(0 < t < 1 for t in z):
                return []
            if max(map(abs, delta)) < near / 4096:
                # Crossing an analytic-tail face invalidates the guessed
                # active set. Let the ordinary cutting-plane step replace it.
                if min(y[1:, 0]) < -near or any(
                    mp.fdot(map(number, t), x) < -number(self.target) for t in self.tail
                ):
                    return []
                if depth < 5:
                    pred = self.relocate(x, moving, z)
                    if any(u != v for (u, _), (v, _) in zip(moving, pred)):
                        improved = self.contacts(q, tests, pred, depth + 1)
                        if improved:
                            return improved
                self.forecast = True
                unit = 1 << self.bits
                points = [(key, Q(int(mp.nint(t * unit)), unit)) for (key, _), t in zip(moving, z)]
                self.prediction = x, y, ti, endpoints + points
                return points
        return []

    def separate(self, x, final=False):
        q = [self.unit * Q(str(v)) for v in x]
        tests = self.inspect(q)
        self.guess = None
        proposals = []
        targets = [] if final else self.contacts(q, tests)
        correction = Q(0)
        leaks = []
        cuts = []
        for key, (panels, poly, err) in tests.items():
            for low, loc, width in panels:
                if low >= 0:
                    continue
                floor = min(self.reference[key][0])[0]
                if floor <= 0:
                    correction = None
                elif correction is not None:
                    correction = max(correction, -low / floor)
                hi = evaluate(poly, loc) + err
                if key == "regge":
                    hi -= 2 * poly[-1] * loc ** len(self.regge)
                leaks.append(
                    dict(
                        test=key,
                        at=scalar(loc, self.bits),
                        lower=scalar(low, self.bits),
                        at_upper=scalar(hi, self.bits),
                        negative=hi < 0,
                    )
                )
                if final or hi >= 0:
                    continue
                # Add a short stencil around each confirmed negative minimum.
                # The local quadratic estimates the width. It is never used to
                # decide positivity or as a substitute for a constraint.
                second = evaluate([i * (i - 1) * v for i, v in enumerate(poly) if i >= 2], loc)
                span = width
                if second > 0 and 0 < loc < 1:
                    span = width
                    while span * span * second < -2 * hi and span < 1:
                        span *= 2
                    while span * span * second > -8 * hi:
                        span /= 2
                if targets and 0 < loc < 1:
                    continue
                for h in (0, 1, -1, 2, -2) if 0 < loc < 1 and key == "impact" else (0,):
                    z = loc + span * h / 4
                    if 0 <= z <= 1:
                        proposals.append((key, z))

        # Merge the analytic contact prediction and the ordinary cuts.
        # A fixed endpoint may already be part of the seed.
        def include(key, z):
            if (key, z) in self.indices and self.indices[key, z][1] is not None:
                return self.indices[key, z]
            row = self.row(key, z)
            norm = max(map(abs, row))
            if (key, z) not in self.indices:
                self.indices[key, z] = (self.size + len(cuts), norm)
                cuts.append([scalar(0, self.bits)] + [scalar(v / norm, self.bits) for v in row])
            else:
                self.indices[key, z] = (self.indices[key, z][0], norm)
            return self.indices[key, z]

        for row in self.tail:
            gap = -dot(q, row)
            if gap > 0:
                if row[0] <= 0:
                    correction = None
                elif correction is not None:
                    correction = max(correction, gap / row[0])
        if correction is not None and correction <= self.target:
            proposals = []
        if targets:
            # Convert stationarity weights from the physical normalization
            # to the actual LP coordinates and row scaling.
            x, y, tail_ids, locations = self.prediction
            scale = number(self.unit)
            dual = [0] * (self.size + len(locations))
            dual[0] = y[0]
            for k, i in enumerate(tail_ids, 1):
                dual[self.tail_start + i] = scale * y[k]
            for k, loc in enumerate(locations, 1 + len(tail_ids)):
                i, norm = include(*loc)
                dual[i] += scale * y[k] * number(norm)
            self.guess = dict(
                x=[scalar(v / scale, self.bits) for v in x],
                z=[scalar(v, self.bits) for v in dual[: self.size + len(cuts)]],
                mu=scalar(self.target / (1 << 38), self.bits),
            )
        else:
            for key, z in proposals:
                include(key, z)
        item = dict(
            leaks=leaks,
            cuts=len(cuts),
            contacts=len(targets),
            shift=scalar(correction, self.bits) if correction is not None else None,
        )
        self.history.append(item)
        report = dict(
            continuous_certified=False,
            infinite_spin_certified=False,
            refinements=self.history,
            domain="all masses and all even spins, plus the entire impact half-line",
        )
        if not cuts:
            for key, z in self.candidate(q, correction, report):
                if not final:
                    include(key, z)
            item["cuts"] = len(cuts)
        if cuts:
            item["added"] = [str(key) for (key, _), (i, _) in self.indices.items() if i >= self.size]
            self.size += len(cuts)
            return cuts, None
        return [], report

    def candidate(self, q, correction, report):
        if correction is None:
            return []
        # The solver point and its raw residuals stay unchanged. A second
        # normalized rational witness has its own value and audit.
        report["raw_tail_min"] = scalar(min(dot(q, row) for row in self.tail), self.bits)
        correction = max(correction, self.target / (16 if self.bits == 53 else 1 << 18))
        q[0] += correction
        den = dot(q, self.norm)
        if den <= 0:
            return []
        q = [v / den for v in q]
        tail = min(dot(q, row) for row in self.tail)
        bounds = {key: min(values[0])[0] for key, values in self.inspect(q).items()}
        checked = min(bounds.values()) >= 0 and tail >= 0
        report.update(
            finite_certified=checked,
            certified_lower_margins={str(k): scalar(v, self.bits) for k, v in bounds.items()},
            tail_certified=tail >= 0,
            tail_min=scalar(tail, self.bits),
            witness=[str(v) for v in q],
            witness_bound=scalar(-self.sign * dot(q, self.obj), self.bits),
            correction=scalar(correction, self.bits),
            grid_only=False,
        )
        if not checked:
            return []
        cuts = self.all_spins(q, report)
        report["continuous_certified"] = report["infinite_spin_certified"]
        return cuts

    def all_spins(self, q, report):
        # k is not restricted to an impact grid. For n>=K+1 cover
        # k<=K by an enclosed Taylor series in two variables, and k>=K
        # by integration by parts. Treat all lower even spins explicitly.
        K = 2 * max(24, 2 * (self.order + 2), self.B // 2 + 1)
        for _ in range(6):
            if high_k(q, self.beta, K):
                break
            K += (K // 6) * 2
        else:
            report["unresolved"] = "large-k envelope"
            return []
        N = K + 1
        # These are integer lower enclosures with an explicit remainder.
        # Size the certificate from the requested gap, independently of
        # the precision of the *solver* and of all generated constraints.
        bits = max(84, self.target.denominator.bit_length() - self.target.numerator.bit_length() + 44)
        report.update(high_k_certified=True, k_split=K, explicit_jmax=max(self.jmax, K - 2))
        count = (max(bits, self.bits) + 32 + 2 * K.bit_length()) * 2 // 3 + 5
        self.extend(max(count, K))
        mag = dot(map(abs, q), self.envelope) * self.moments[0][0]
        mom = [dot(q, col) for col in self.moments]
        pts = []
        for j in range(self.jmax + 2, K, 2):
            w, eps = mass_kernel(j, count)
            poly = [v * t for v, t in zip(w, mom)]
            if min(cover(poly, eps * mag, bits))[0] >= 0:
                continue
            self.spins[j] = w
            pts.append((j, poly, eps * mag))
        data, eps = _kernels(K, N, bits + 32)
        self.extend(len(data))
        mom.extend(dot(q, col) for col in self.moments[len(mom) :])
        n, count = compact_check(data, mom, eps * mag, bits, N)
        report["spin_panels"] = count
        if n is not None:
            if not n:
                report["unresolved"] = "zero inverse-spin enclosure"
                return []
            key = self.spin_row(K, n)
            poly = [v * t for v, t in zip(fix_spin(data, N, n), mom)]
            pts.append((key, poly, eps * mag))
        cuts = []
        for key, poly, err in pts:
            for low, t, _ in cover(poly, err, bits):
                if low < 0 and evaluate(poly, t) + err < 0:
                    cuts.append((key, t))
        if not pts:
            report["infinite_spin_certified"] = True
        else:
            report["unresolved"] = [str(key) for key, _, _ in pts]
        return cuts


def refine(native, payload, args, meta, settings):
    """One native process. Each round sends only the new cuts."""
    import json
    import subprocess
    from time import perf_counter

    start = perf_counter()
    oracle = Separator(args, meta, settings)
    total = perf_counter() - start
    proof = None
    with subprocess.Popen(native, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            child.stdin.write(payload + b"\n")
            child.stdin.flush()
            for line in child.stdout:
                row = json.loads(line)
                if "separate" not in row:
                    result = row
                    break
                start = perf_counter()
                rows, proof = oracle.separate(row["separate"])
                total += perf_counter() - start
                child.stdin.write(
                    json.dumps(dict(rows=rows, guess=oracle.guess), allow_nan=False).encode() + b"\n"
                )
                child.stdin.flush()
            else:
                raise ValueError(f"native refinement ended with {child.wait()}")
        finally:
            child.stdin.close()
        if child.wait():
            raise ValueError("linear refinement failed")
    if result["accepted"] and proof is None:
        start = perf_counter()
        _, proof = oracle.separate(result["x"], final=True)
        total += perf_counter() - start
    if proof:
        if "witness_bound" in proof:
            difference = abs(Q(str(result["objective"])) - dot(oracle.obj, map(Q, proof["witness"])))
            proof["bound_difference"] = scalar(difference, args.precision)
            proof["within_gap"] = difference <= Q(str(result["residuals"]["gap_limit"]))
        result["accepted"] &= proof["continuous_certified"] and proof.get("within_gap", False)
        result["checks"] = proof
    result["separation_s"] = total
    return result
