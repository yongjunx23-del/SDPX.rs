"""D=2 bosonic large-N matrix mechanics, arXiv:2507.21007, eqs. (1)-(6).

x=Z, y=Zbar, d=iP_+, e=iP_-, all divided by sqrt(N).  [d,y]=[e,x]=1/N
with crossed matrix indices. A moment is a product of normalized traces.
Lift products to linear variables and impose all their lower-level relations.
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache

from common import axpy, combine, pencil_support
from matrix_faces import (
    at,
    compress,
    difference,
    minor,
    reduce_pencils,
    support,
    transform,
)

ONE = {(): 1}
FLIP = str.maketrans("xyde", "yxed")
PAIR = {"x": "e", "y": "d", "d": "y", "e": "x"}


@lru_cache(None)
def words(n):
    """Position weight 1 and momentum weight 2."""
    if n <= 0:
        return ("",) if n == 0 else ()
    return tuple(a + w for a in "xyde" for w in words(n - 1 - int(a in "de")))


def spin(w):
    return 2 * (w.count("x") + w.count("d")) - len(w)


def reflect(w):
    return w.translate(FLIP)


def reverse(w):
    return w[::-1]


def star(w):
    # Combining time reversal with the plane reflection gives a real basis.
    # Dagger both reverses the product and exchanges the two helicities.
    return -1 if (w.count("d") + w.count("e")) % 2 else 1


def epsilon(a, b):
    if PAIR[a] != b:
        return 0
    return 1 if a in "de" else -1


def join(u, v):
    return tuple(sorted(u + v))


def multiply(a, b):
    if not a or not b:
        return {}
    out = {}
    for m, x in a.items():
        for n, y in b.items():
            k = join(m, n)
            out[k] = out.get(k, 0) + x * y
    return {k: v for k, v in out.items() if v}


def cuts(a, rest):
    """Planar contractions in t(a rest) - t(rest a)."""
    out = {}
    for i in range(0, len(rest), 2):
        b = rest[i]
        if PAIR[a] == b:
            axpy(out, epsilon(a, b), multiply(trace(rest[:i]), trace(rest[i + 1 :])))
    return out


def rotations(w):
    return (w[i:] + w[:i] for i in range(len(w)))


@lru_cache(maxsize=65536)
def representative(w):
    r = reflect(w)
    return min(min(rotations(v)) for v in (w, w[::-1], r, r[::-1]))


@lru_cache(maxsize=131072)
def trace(w):
    """Choose one neutral necklace, retaining the noncyclic lower terms."""
    if not w:
        return ONE
    if spin(w):
        return {}
    small = representative(w)
    if small not in w + w:
        if small in (w + w)[::-1]:
            return combine((star(w), trace(w[::-1])))
        return trace(reflect(w))
    out = {(small,): 1}
    while w != small:
        axpy(out, 1, cuts(w[0], w[1:]))
        w = w[1:] + w[0]
    return out


@lru_cache(maxsize=32768)
def conjugate(w):
    """(w(X^T,P^T))^T including contractions of the open matrix indices."""
    if not w:
        return {("", ()): 1}
    a = w[0]
    out = {}
    for (u, t), c in conjugate(w[1:]).items():
        axpy(out, c, {(u + a, t): 1})
        for i in range(len(u) - 1, -1, -2):
            if PAIR[a] == u[i]:
                for v, z in trace(u[i + 1 :]).items():
                    axpy(out, c * epsilon(a, u[i]) * z, {(u[:i], join(t, v)): 1})
    return out


def closed(op):
    out = {}
    for (u, t), c in op.items():
        axpy(out, c, multiply(trace(u), {t: 1}))
    return out


@lru_cache(maxsize=65536)
def commutator(w, coupling, mu):
    """H=N Tr(-de + mu xy + lambda/2 [x,y]^2), mu=mass squared."""
    out = {}
    for i, a in enumerate(w):
        u, v = w[:i], w[i + 1 :]
        if a in "xy":
            axpy(out, -1, {u + ("d" if a == "x" else "e") + v: 1})
        else:
            z, h = ("x", "y") if a == "d" else ("y", "x")
            axpy(out, -mu, {u + z + v: 1})
            # [H,d] = -mu*x - lambda*[[x,y],x]; reflect to get [H,e].
            axpy(out, coupling, {u + z + z + h + v: 1, u + h + z + z + v: 1, u + z + h + z + v: -2})
    return out


def stationarity(w, coupling, mu):
    out = {}
    for u, c in commutator(w, coupling, mu).items():
        axpy(out, c, trace(u))
    return out


@lru_cache(maxsize=65536)
def degree(t):
    return sum(len(w) + w.count("d") + w.count("e") for w in t)


def neutral(n):
    return (w for w in words(n) if not spin(w))


class Relations:
    """Exact echelon reduction including all multi-trace multiples up to L."""

    def __init__(self, L, g, gauged, mu=Q(1)):
        self.L, self.g, self.gauged, self.mu = L, g, gauged, mu
        self.pivots, self.expansions = {}, {}
        self.keys = {0: [()]}
        self.rank = {(): 0}
        self.counts = defaultdict(int)
        for d in range(2, L + 1):
            self.extend(d)
        self.free = [t for d, ts in self.keys.items() if d for t in ts if t not in self.pivots]

    def eliminate(self, keys, equations):
        """Eliminate one grade, using the rarest column and shortest row first.

        Keep a fixed rank for every previously processed moment. A cancellation
        at this grade can expose a lower-weight equation. It must still reduce
        in the original order, including pivots reused by later trace products.
        """
        freq = Counter(t for row, _ in equations for t in row)
        for t in sorted(keys, key=lambda t: (-len(t), -freq[t], t)):
            self.rank[t] = len(self.rank)
        buckets = defaultdict(list)

        def enqueue(row, kind):
            if row:
                buckets[max(row, key=self.rank.__getitem__)].append((row, kind))

        for row, kind in equations:
            enqueue(row, kind)
        for key in reversed(self.rank):
            group = buckets.pop(key, None)
            if not group:
                continue
            if not key:
                raise ArithmeticError(f"inconsistent {group[0][1]} identity")
            if key not in self.pivots:
                row, kind = group.pop(min(range(len(group)), key=lambda i: len(group[i][0])))
                a = row.pop(key)
                pivot = {u: -Q(v) / a for u, v in row.items()}
                self.pivots[key] = {u: v.numerator if v.denominator == 1 else v for u, v in pivot.items()}
                self.counts[kind] += 1
            pivot = self.pivots[key]
            for row, kind in group:
                axpy(row, row.pop(key), pivot)
                enqueue(row, kind)

    def extend(self, d):
        ts = [(w,) for w in sorted({representative(w) for w in neutral(d)})]
        for size in range(2, d - 1):
            for a in self.keys[size]:
                if len(a) == 1:
                    ts.extend(a + b for b in self.keys[d - size] if a[0] <= b[0])
        self.keys[d] = ts
        equations = []

        def add(row, kind):
            if row:
                equations.append((row, kind))

        for t in ts:
            if len(t) == 1:
                continue
            for w in sorted(set(t)):
                rest = list(t)
                rest.remove(w)
                u = tuple(rest)
                if u in self.pivots:
                    add(combine((1, {t: 1}), (-1, multiply({(w,): 1}, self.pivots[u]))), "lift")
        for w in neutral(d):
            # The chosen trace representative used one particular orbit
            # path. Impose stabilizer identities and all other paths too.
            add(combine((1, trace(w)), (-1, trace(w[1:] + w[0])), (-1, cuts(w[0], w[1:]))), "cyclic")
            add(combine((1, trace(w)), (-star(w), trace(w[::-1]))), "dagger")
            add(combine((1, trace(w)), (-1, trace(reflect(w)))), "reflection")
            add(combine((1, trace(w)), (-1, closed(conjugate(w)))), "charge")
        if self.gauged:
            for w in neutral(d - 3):
                # G=[x,e]+[y,d]+2I, including both contact terms.
                for left, right in ((w, ""), ("", w)):
                    add(
                        combine(
                            (2, trace(w)),
                            (1, trace(left + "xe" + right)),
                            (-1, trace(left + "ex" + right)),
                            (1, trace(left + "yd" + right)),
                            (-1, trace(left + "dy" + right)),
                        ),
                        "gauss",
                    )
        # The commutator is a derivation. Rotated EOMs differ only by
        # lower-weight stationarity times trace factors, already lifted.
        # Reflection and adjoint also preserve zero. Short rows pivot first.
        sources = sorted({representative(w) for w in neutral(d - 1)})
        for row in sorted((stationarity(w, self.g, self.mu) for w in sources), key=len):
            add(row, "eom")
        self.eliminate(ts, equations)

    def expand(self, t):
        if t not in self.pivots:
            return {t: 1}
        if t not in self.expansions:
            self.expansions[t] = self.reduce(self.pivots[t])
        return self.expansions[t]

    def reduce(self, row):
        out = {}
        for t, c in row.items():
            axpy(out, c, self.expand(t))
        return out

    def singlets(self, cap):
        return [()] + [t for t in self.free if degree(t) <= cap]

    def operators(self, cap):
        """Spin m>0 represents both helicities. Spin 0 resolves reflection."""
        sectors = defaultdict(list)
        for level in range(1, cap + 1):
            for w in words(level):
                m = spin(w)
                if m < 0 or w > w[::-1]:
                    continue
                r = reflect(w)
                if not m and w > min(r, r[::-1]):
                    continue
                for c in (1,) if w == w[::-1] else (1, -1):

                    def project(u):
                        return combine((Q(1, 2), {(u, ()): 1}), (Q(c, 2), conjugate(u)))

                    for f in (0,) if m else ((c,) if r == w[::-1] else (1, -1)):
                        op = project(w) if m else combine((Q(1, 2), project(w)), (Q(f, 2), project(r)))
                        for t in self.singlets(cap - level):
                            # Subtract the trace of the whole word in element().
                            # The projection removes any explicit identity term.
                            projected = {(u, join(t, v)): z for (u, v), z in op.items() if u}
                            sectors[(m, f, c)].append(projected)
        return sectors

    def element(self, a, b, kind):
        cache = getattr(self, "_elem_cache", None)
        if cache is None:
            cache = {}
            self._elem_cache = cache
        out = {}
        for (u, t), c in a.items():
            ud = reflect(u[::-1])
            su_c = star(u) * c
            for (v, s), z in b.items():
                ckey = (ud, v, kind)
                row = cache.get(ckey)
                if row is None:
                    if kind == "C":
                        row = {}
                        for w, h in commutator(v, self.g, self.mu).items():
                            axpy(row, h, trace(ud + w))
                    else:
                        t_ud = trace(ud)
                        if t_ud:
                            t_v = trace(v)
                            if t_v:
                                row = combine(
                                    (1, trace(ud + v if kind == "A" else v + ud)),
                                    (-1, multiply(t_ud, t_v)),
                                )
                            else:
                                row = trace(ud + v if kind == "A" else v + ud)
                        else:
                            row = trace(ud + v if kind == "A" else v + ud)
                    cache[ckey] = row
                if not row:
                    continue
                coeff = su_c * z
                ts = join(t, s)
                for k, rv in row.items():
                    jk = join(k, ts)
                    val = out.get(jk, 0) + coeff * rv
                    if val:
                        out[jk] = val
                    else:
                        out.pop(jk, None)
        return self.reduce(out)

    def block(self, ops, kind):
        return [[self.element(u, v, kind) for u in ops[: j + 1]] for j, v in enumerate(ops)]

    def hankel(self):
        v = self.singlets(self.L // 2)
        return [[self.expand(join(t, s)) for t in v[: j + 1]] for j, s in enumerate(v)]


class Pencil:
    """Assign columns only to reduced moments appearing in the final cones."""

    def __init__(self, bits):
        from common import Conic

        self.conic, self.keys = Conic(bits), {}
        self.blocks, self.pending, self.ores = [], [], []

    def affine(self, polynomial):
        row = {}
        for t, v in sorted(polynomial.items()):
            if not t:
                row[None] = v
            else:
                if t not in self.keys:
                    self.keys[t] = next(iter(self.conic.variable()))
                row[self.keys[t]] = v
        return row

    def psd(self, block, sector, test):
        reduced = compress(block)
        self.blocks.append(dict(sector=sector, test=test, before=len(block), order=len(reduced)))
        if not reduced:
            return
        if len(reduced) == 1 and not any(reduced[0][0]):
            if reduced[0][0].get((), 0) < 0:
                raise ArithmeticError(f"negative constant in {sector} {test}")
            return
        self.pending.append((self.blocks[-1], reduced))

    def emit(self, protected, args):
        dropped = reduce_pencils(self, protected, args, degree)

        def affine(row):
            return self.affine({k: v for k, v in row.items() if k not in dropped})

        for entry, s, a, d, border in self.ores:
            # The epigraph is stored as S=T-D. Restore the active D and
            # rectangular border before emitting the ORE/ORL coordinates.
            k = len(s) - len(a)
            entry.update(order=len(s), recession_rank=k)
            b = difference(a, d)
            top = s[:k] + [
                [combine((1, r), (1, t)) for r, t in zip(col, c + diagonal)]
                for col, c, diagonal in zip(s[k:], border, d)
            ]
            data = (transform(m, affine) for m in (a, b))
            if k:
                cross = [affine(row) for col in border for row in col]
                self.conic.ore_limit(transform(top, affine), cross, *data)
            else:
                self.conic.ore(transform(top, affine), *data)
        for entry, block in self.pending:
            entry["order"] = len(block)
            if block:
                self.conic.psd(transform(block, affine))
        return len(dropped)

    def kms(self, a, b, c, beta, sector):
        # Literature operator KMS (1.6) is stronger than its trace. Eliminate
        # the epigraph variable exactly by T = beta*C, so the weighted trace
        # inequality holds with equality before reducing common kernels.
        full = len(a)
        keep = pencil_support(a, b, c)
        a, b, c = (minor(m, keep) for m in (a, b, c))
        diff = difference(b, a)
        idx, v = support(c, diff)
        size = len(idx)
        self.blocks.append(
            dict(sector=sector, test="ORE", before=full, order=size, conserved=len(a) - size)
        )
        if not size:
            # Identical A=B, T=0. Positivity comes from the full moment block.
            return
        t = transform(minor(c, idx), lambda row: combine((beta, row)))
        if size < len(a):
            # Conserved combinations are a singular face of the log cone.
            # Congruence eliminates the common part of A and B. Equivalently
            # choose X no larger than the shorted A, i.e. A - V X V' >= 0.
            # Necessity follows by Schur complement, sufficiency by adding
            # the common PSD remainder to (X, X + (B-A)[I,I]).
            x = [[{(f"@{sector}:{i}:{j}",): 1} for i in range(j + 1)] for j in range(size)]
            rest = transform(a, dict)
            for j, col in enumerate(rest):
                for i, row in enumerate(col):
                    for r, u in v[i].items():
                        for s, w in v[j].items():
                            axpy(row, -u * w, at(x, r, s))
            self.pending.append(({}, rest))
            delta = minor(diff, idx)
            y = [[combine((1, u), (1, w)) for u, w in zip(p, q)] for p, q in zip(x, delta)]
        else:
            x, y = a, b
        d = difference(x, y)
        self.ores.append((self.blocks[-1], difference(t, d), x, d, None))


def build(args, thermal):
    from common import Model, number, scalar, value

    L, g, mass, bits = args.L, Q(args.g), Q(args.mass), args.precision
    beta = Q(args.beta) if thermal else None
    if L < 4 or mass <= 0 or g < 0 or (thermal and beta <= 0):
        raise ValueError("expected L>=4, mass>0, lambda>=0, beta>0")
    mu = mass * mass
    relations = Relations(L, g, not thermal, mu)
    pencil = Pencil(bits)
    certify = getattr(args, "certify", False)
    if certify:
        pencil.conic.exact = []
    cap, low = L // 2, (L - 1) // 2
    operators = relations.operators(cap)
    kms_ops = relations.operators(low)
    pencil.psd(relations.hankel(), "singlet", "trace products")
    pencil.blocks[-1]["multiplicity"] = 1
    a_blocks = {}
    for key, ops in sorted(operators.items()):
        m, f, cparity = key
        sector = f"adjoint.m{m}." + (f"R{f:+d}." if not m else "") + f"C{cparity:+d}"
        smaller = kms_ops.get(key, [])
        start = len(pencil.blocks)
        full_a = None
        if not smaller or not thermal or len(smaller) < len(ops):
            full_a = relations.block(ops, "A")
            a_blocks[key] = (ops, full_a)
            pencil.psd(full_a, sector, "A")
        if smaller:
            c = relations.block(smaller, "C")
            if thermal:
                if full_a is not None:
                    op_pos = {tuple(sorted(op.items())): idx for idx, op in enumerate(ops)}
                    ids = [op_pos[tuple(sorted(op.items()))] for op in smaller]
                    a = minor(full_a, ids)
                else:
                    a = relations.block(smaller, "A")
                    if len(smaller) == len(ops):
                        a_blocks[key] = (ops, a)
                b = relations.block(smaller, "B")
                if a == b:
                    # D_op(A || A) = 0 on the closed positive cone. The
                    # larger Gram block already contains A as a principal
                    # minor unless all operators are in the KMS test.
                    if len(smaller) == len(ops):
                        pencil.psd(a, sector, "A")
                    pencil.psd(c, sector, "KMS A=B")
                else:
                    pencil.kms(a, b, c, beta, sector)
            else:
                pencil.psd(c, sector, "C")
        for block in pencil.blocks[start:]:
            block.update(
                spin=m, reflection=f if m == 0 else None, charge=cparity, multiplicity=2 if m else 1
            )
    raw = {w: relations.reduce(trace(w)) for w in ("xy", "de", "xyxy", "xxyy")}
    potential = combine((1, raw["xyxy"]), (-1, raw["xxyy"]))
    energy = combine((mu, raw["xy"]), (-1, raw["de"]), (g, potential))
    # At planar N, each comparison bound on the scalar energy density can
    # multiply a positive moment matrix. Localizing it constrains the lifted
    # products that would otherwise escape along commuting flat directions.
    # Use only the independent operator inequalities, never reference data.
    from matrix_bounds import enclosures

    comparison = enclosures(g, mass, beta)
    box = comparison["energy" if thermal else "ground"]
    local = max((L - 4) // 2, 0)
    local_bounds = {}
    if g:
        # Precompute or slice each localizing sector's A-block once instead of
        # rebuilding it for both energy lower and upper localizers.
        local_ops = list(relations.operators(local).items())
        local_a = {}
        for key, ops in local_ops:
            cached = a_blocks.get(key)
            if cached is not None:
                full_ops, full_a = cached
                op_pos = {tuple(sorted(op.items())): idx for idx, op in enumerate(full_ops)}
                ids = [op_pos[tuple(sorted(op.items()))] for op in ops]
                local_a[key] = minor(full_a, ids)
            else:
                local_a[key] = relations.block(ops, "A")
        # Exact rational outward endpoints; remove redundant constants.
        for bound, sg in zip(box, (1, -1)):
            scale = combine((sg, energy), (-sg * Q(bound), ONE))

            def localize(p):
                return relations.reduce(multiply(scale, p))

            kt = relations.singlets(local)
            h = [[localize({join(s, t): 1}) for s in kt[: j + 1]] for j, t in enumerate(kt)]
            pencil.psd(h, "singlet", "energy lower" if sg > 0 else "energy upper")
            for key, _ops in local_ops:
                a = transform(local_a[key], localize)
                m, f, c = key
                pencil.psd(
                    a, f"adjoint.m{m}.R{f:+d}.C{c:+d}", "energy lower" if sg > 0 else "energy upper"
                )
                pencil.blocks[-1]["multiplicity"] = 2 if m else 1
        local_bounds = dict(energy=box, max_weight=local)
    protected = set(energy) | set(raw["de"]) | set(potential) | set(raw["xy"])
    removed = pencil.emit(protected, args)
    sign = 1 if args.bound == "lower" else -1
    offset = pencil.conic.objective(pencil.affine(energy), sign)
    meta = dict(
        L=L,
        D=2,
        mass=str(mass),
        coupling=str(g),
        beta=str(beta) if thermal else None,
        gauss=not thermal,
        ensemble="ungauged" if thermal else "singlet",
        limit="planar",
        observable="energy",
        interval_enclosures=comparison,
        trace_relaxation="lifted",
        blocks=pencil.blocks,
        weights={"X": 1, "P": 2},
        symmetry="SU(N) x O(2) x charge, real time reversal",
        color_multiplicities={"singlet": "1", "adjoint": "N^2-1"},
        localizing=local_bounds,
        projections=pencil.projections,
        eliminated_directions=removed,
        eliminated=sum(relations.counts.values()),
        relations=dict(relations.counts),
        free_moments=len(pencil.keys),
        variables=len(pencil.conic.q),
    )
    if thermal:
        meta.update(kms="operator", epigraph="T=beta*C", weighted_trace_slack="0")

    def inspect(x):
        def observe(row):
            return value({pencil.keys[t] if t else None: c for t, c in row.items()}, x)

        pp, v = -observe(raw["de"]), observe(potential)
        xx = observe(raw["xy"])
        virial = pp - number(mu) * xx - 2 * number(g) * v
        return dict(
            extent=scalar(xx, bits),
            kinetic=scalar(pp, bits),
            commutator=scalar(v, bits),
            energy=scalar(observe(energy), bits),
            virial_abs=scalar(abs(virial), bits),
        )

    return Model(pencil.conic.problem(), meta, inspect, sign, offset, pencil.conic if certify else None)
