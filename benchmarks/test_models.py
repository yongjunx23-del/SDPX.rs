"""Independent algebra and sign checks. No solver or data downloads required."""

import unittest
from fractions import Fraction as Q
from functools import lru_cache
from math import prod

import matrix_bounds
import matrix_faces as faces
import matrix_model as mq
import mpmath as mp
from common import combine, number, pencil_support
from lp_eft import gravity as g


class Gravity(unittest.TestCase):
    def test_endpoints_and_gaussian_moments(self):
        with self.assertRaises(ValueError):
            g.min_beta(4)
        with mp.workprec(230):
            for dim in (5, 6, 7, 8, 11, 12):
                a, beta = dim - 5, g.min_beta(dim)
                self.assertGreater(beta, (dim - 1) / 2)
                self.assertLessEqual(beta - 1, (dim - 1) / 2)
                with self.assertRaises(ValueError):
                    g.tail_coefficients(dim, beta - 1, 2)
                nodes, rows = g.quadrature(a, beta, 32, 7)
                for p in (0, 2, 4):
                    for w, row in zip(g.moment(a, beta, 7, p), rows):
                        self.assertLess(
                            abs(mp.fdot(row, [x ** (p - 2) for x in nodes]) - number(w)),
                            mp.ldexp(1, -185),
                        )
                # A grid that included only x>0 would miss the sign of this term.
                self.assertEqual(g.endpoint(0, a, beta, 1, False), -beta)
                for j in range(6):
                    for k in range(beta):
                        self.assertEqual(g.endpoint(j, a, beta, k, True), 0)

    def test_exact_impact_tail_against_bessel_integral(self):
        # Direct normalized Bessel transform in the dimension used for
        # certification. The polynomial formula omits a positive (d-2)!!.
        with mp.workprec(240):
            for dim in (5, 6, 9):
                d = (dim - 2) | 1
                beta = g.min_beta(dim)
                for j, k in ((0, 31), (3, 19), (6, 43)):

                    def integrand(x):
                        p = mp.jacobi(j, beta, dim - 5, 2 * x - 1)
                        return x ** (d - 1) * (1 - x) ** beta * p * g.impact(k * x, d + 2)

                    ref = mp.quad(integrand, [0, mp.mpf("0.5"), 1])
                    z = mp.mpf(1) / k
                    p = g.tail_coefficients(dim, beta, j)
                    f = mp.fsum(
                        (u + v * mp.cos(k) + w * mp.sin(k)) * z**r for r, (u, v, w) in enumerate(p)
                    )
                    self.assertLess(abs(ref * k ** (d + 1) - f * prod(range(1, d, 2))), mp.ldexp(1, -155))

    def test_heavy_kernel(self):
        with mp.workprec(155):
            for dim in (5, 6, 8):
                self.assertEqual(g.impact(0, dim), 1)
                for y in (mp.mpf("0.0001"), mp.mpf("0.92")):
                    for j, p in zip(range(0, 9, 2), g.gegenbauer(1 - 2 * y, dim, 8)):
                        a = mp.mpf(dim - 3) / 2
                        self.assertLess(
                            abs(p - mp.gegenbauer(j, a, 1 - 2 * y) / mp.gegenbauer(j, a, 1)),
                            mp.ldexp(1, -126),
                        )
                        # Unexpanded (3.8), including the rational subtractions.
                        term = (2 - y) * p / (1 - y) ** 2 - y * y * (4 - 3 * y) / (1 - y) ** 2
                        term += 4 * mp.mpf(j * (j + dim - 3)) / (dim - 2) * y**3 / (1 - y * y)
                        self.assertLess(abs(term - g.heavy(y, p, dim, j)), mp.ldexp(1, -120))


def harmonic(m, coth):
    """Independent planar noncrossing Wick rule, d=iP+, e=iP-."""
    pairs = {
        "xy": coth / (2 * m),
        "yx": coth / (2 * m),
        "de": -m * coth / 2,
        "ed": -m * coth / 2,
        "dx": 0,
        "dy": Q(1, 2),
        "ex": Q(1, 2),
        "yd": Q(-1, 2),
        "xe": Q(-1, 2),
    }

    @lru_cache(None)
    def wick(word):
        if not word:
            return Q(1)
        return sum(
            pairs.get(word[0] + word[i], 0) * wick(word[1:i]) * wick(word[i + 1 :])
            for i in range(1, len(word), 2)
        )

    def expectation(row):
        return sum(c * prod(wick(w) for w in t) for t, c in row.items())

    return expectation, wick


class TwoMatrices(unittest.TestCase):
    def test_free_gauss_and_kms(self):
        # coth(beta*m/2)=3 corresponds to exp(beta*m)=2.
        m = Q(2)
        for gauged, coth in ((True, Q(1)), (False, Q(3))):
            r = mq.Relations(8, Q(0), gauged, m * m)
            ev, wick = harmonic(m, coth)
            for t, row in r.pivots.items():
                self.assertEqual(ev({t: 1}), ev(row), t)
            for d in range(1, 9):
                for w in mq.neutral(d):
                    self.assertEqual(ev(mq.trace(w)), wick(w), w)
            self.assertEqual(-ev(mq.trace("de")) + m * m * ev(mq.trace("xy")), m * coth)
            # Interaction moment at the harmonic endpoint.
            self.assertEqual(ev(mq.trace("xyxy")) - ev(mq.trace("xxyy")), wick("xy") ** 2)
            if gauged:
                self.assertTrue(r.counts["gauss"])
                continue
            self.assertFalse(r.counts["gauss"])
            for sign in (1, -1):
                op = {("x", ()): m, ("d", ()): sign}
                a, b, c = (ev(r.element(op, op, k)) for k in "ABC")
                self.assertEqual(c, -sign * m * a)
                self.assertEqual(b / a, Q(2) ** sign)

    def test_full_spin_and_discrete_sectors(self):
        for gauged in (False, True):
            r = mq.Relations(9, Q(1), gauged)
            sectors = r.operators(4)
            self.assertTrue({(0, f, c) for f in (-1, 1) for c in (-1, 1)}.issubset(sectors))
            ops = [(key, a) for key, group in sectors.items() for a in group]
            for i, (k, a) in enumerate(ops):
                for h, b in ops[:i]:
                    for test in "ABC":
                        value = r.element(a, b, test)
                        self.assertEqual(value, r.element(b, a, test))
                        if k != h:
                            self.assertFalse(value, (k, h, test))
            for d in range(1, r.L):
                for w in mq.neutral(d):
                    self.assertFalse(r.reduce(mq.stationarity(w, r.g, r.mu)), w)
            # The energy density is 2 m² t(xy) + 3 lambda V by the virial relation.
            self.assertFalse(
                r.reduce(
                    combine(
                        (-1, mq.trace("de")),
                        (-1, mq.trace("xy")),
                        (-2, mq.trace("xyxy")),
                        (2, mq.trace("xxyy")),
                    )
                )
            )

    def test_comparison_inequalities(self):
        with mp.workprec(235):
            for beta in (Q(1, 100), Q(1), Q(10)):
                box = matrix_bounds.enclosures(Q(0), Q(1), beta)
                t = number(beta)
                lo, hi = map(number, box["energy"])
                self.assertLessEqual(lo, mp.coth(t / 2))
                self.assertLessEqual(mp.coth(t / 2), hi)
            with self.assertRaises(ValueError):
                matrix_bounds.enclosures(Q(1), Q(0))
            # Table II, arXiv:2507.21007, m=lambda=1.
            lo, hi = map(number, matrix_bounds.enclosures(Q(1), Q(1))["ground"])
            self.assertLess(lo, number("1.172098376"))
            self.assertLess(number("1.172098408"), hi)


class EnergyWitness(unittest.TestCase):
    def test_scalar_log_minimum_on_both_halves(self):
        import matrix_certificate as cert

        # v + r*w - log r is minimized at r=1/w. Checking r=1
        # or just one half of the domain misses one of these failures.
        for v, w, ok in (
            (2, Q(1, 10), True),
            (1, Q(1, 10), False),
            (-4, Q(10), False),
            (-3, Q(10), True),
        ):
            self.assertEqual(cert.cone_proof([[Q(1)]], [[]], [[Q(v)]], [[w]], 128)[0], ok)

    def test_entropy_border_and_indefinite_t(self):
        import matrix_certificate as cert

        u = [[Q(1)], [Q(1, 2), Q(1)]]
        a = [[Q(1)]]
        self.assertTrue(cert.cone_proof(u, [[Q(0)]], a, a, 128)[0])
        self.assertFalse(cert.cone_proof(u, [[Q(4)]], a, a, 128)[0])
        self.assertFalse(cert.cone_proof([[Q(-1)]], [[]], a, a, 128)[0])

    def test_stationarity_before_psd(self):
        import matrix_certificate as cert
        from common import Conic

        c = Conic(256, 1)
        c.exact = []
        c.psd([[{0: 2, None: -3}]])
        c.objective({0: 1})
        self.assertEqual(cert.verify(c, [Q(1, 2)], 256)[:2], (True, Q(3, 2)))
        self.assertFalse(cert.verify(c, [Q(1, 2) + Q(1, 10**90)], 256)[0])


class ExactProjection(unittest.TestCase):
    def test_kernel_and_reconstruction(self):
        # A zero pivot with a nonzero off-diagonal must never be accepted.
        self.assertIsNone(faces.nullspace_psd([[0, 1], [1, 1]]))
        self.assertIsNone(faces.nullspace_psd([[1, 2], [2, 3]]))
        self.assertEqual(faces.nullspace_psd([[1, 2], [2, 4]]), [{0: -2, 1: 1}])
        p = [[{"x": 1}], [{"x": 2}, {"x": 4}], [{}, {}, {"z": 1}]]
        ids, weights = pencil_support(p, expand=True)
        self.assertEqual(ids, [0, 2])
        self.assertEqual(faces.congruence(faces.minor(p, ids), weights), p)

    def test_shorter_pivot_keeps_the_displaced_row(self):
        # u u' reaches row 0 before the singleton v v'. Its tail must
        # survive the pivot replacement to reconstruct both pencils.
        def rank_one(u):
            return [
                [{"x": u[i] * u[j]} if u[i] * u[j] else {} for i in range(j + 1)] for j in range(len(u))
            ]

        m = rank_one([1, Q(-1, 3), 1, 2])
        n = rank_one([1, 0, 0, 0])
        ids, weights = pencil_support(m, n, expand=True)
        self.assertEqual(ids, [0, 1])
        for p in [m, n]:
            self.assertEqual(faces.congruence(faces.minor(p, ids), weights), p)

    def test_distinct_kernels_on_ore_face(self):
        # X grows along e0, T-D along e1, while D stays fixed.
        s = [[{(): Q(1, 2)}], [{}, {"a": 1}]]
        x = [[{"b": 1}], [{}, {"p": 1}]]
        d = [[{}], [{(): -1}, {}]]
        ore, schur = faces.split_entropy(({}, s, x, d, None), [{0: 1}], [{1: 1}])
        self.assertIsNone(ore)
        self.assertEqual(schur[1], [[{(): 1}], [{(): -1}, {"p": 1}]])

    def test_exact_rectangular_alignment(self):
        # The active rows of D are linear combinations of border rows.
        # Compare the transformed top pencil with a direct congruence.
        u, v = {"u": 1}, {"v": 1}
        d = [[{}], [u, {}]]
        s = [[{"a": 1}], [{}, {"b": 1}], [{}, {}, {"c": 1}]]
        c = [[{}, {}, u], [u, v, v]]
        _, top, _, _, b = faces.align_border(({}, s, [[], []], d, c))
        self.assertEqual(b, [[{}], [v]])
        self.assertEqual(top, faces.congruence(s, [{1: 1}, {0: 1}, {2: 1, 1: -1}]))
        self.assertIsNone(faces.align_border(({}, s, [[], []], d, [[{}, {}, {}], [u, v, v]])))


if __name__ == "__main__":
    unittest.main()
