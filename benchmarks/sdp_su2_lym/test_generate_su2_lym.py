"""Exact Wilson-loop identities and real irreducible Gram blocks."""

import unittest
from fractions import Fraction as Q

if __package__:
    from . import generate_su2_lym as gen
else:
    import generate_su2_lym as gen


def gram_solve(g, m):
    """Return (Q^T Q)^-1 (Q^T M Q) for the small test sectors."""
    a = [list(map(Q, x + y)) for x, y in zip(g, m)]
    n = len(a)
    for j in range(n):
        p = a[j][j]
        assert p > 0
        a[j] = [x / p for x in a[j]]
        for i in range(n):
            if i != j and a[i][j]:
                a[i] = [x - a[i][j] * y for x, y in zip(a[i], a[j])]
    return [r[n:] for r in a]


def traces(m):
    return (
        sum(row[i] for i, row in enumerate(m)),
        sum(v * m[j][i] for i, row in enumerate(m) for j, v in enumerate(row)),
    )


class GenerationTests(unittest.TestCase):
    def test_recursive_hierarchy_and_reference_blocks(self):
        # Kazakov and Zheng, 2404.16925, D=2, Lambda=3.
        frame = next(gen.frames(2, 24, 3, "primary"))
        plane, ep, paths = frame
        self.assertEqual((len(paths), max(map(len, paths))), (785, 12))
        blocks = list(gen.decompose(paths, ep, plane))
        self.assertEqual(
            sorted((d, len(v)) for _, d, v in blocks),
            [(1, i) for i in (45, 45, 46, 46, 52, 52, 53, 54)] + [(2, 98)] * 2,
        )
        self.assertEqual({s["reverse"] for s, _, _ in blocks}, {-1, 1})
        for p in paths:
            self.assertEqual(gen.reduce_word(p), p)
            self.assertIn(gen.inv_word(p), paths)

    def test_reflection_blocks_preserve_two_spectral_moments(self):
        # Compare the whole, unprojected pencil with all real sectors including
        # representation dimensions. Use exact integer Wilson-loop values and
        # the original reflection, independent of the fast pair-orbit cache.
        for D in (2, 3, 4):
            canon = gen.LoopCanonicalizer(D)
            planes = set()
            for plane, ep, paths in gen.frames(D, 8, 1, "primary"):
                planes.add(plane)
                pair = gen.PairOrbits(paths, plane, canon)

                def weight(w):
                    return 1 + sum((k + 1) ** 2 * x for k, x in enumerate(w))

                full = []
                for i, u in enumerate(paths):
                    row = []
                    for j, v in enumerate(paths):
                        word = canon.canonical(gen.inv_word(u) + gen.mirror(v, plane))
                        self.assertEqual(pair(i, j), word)
                        row.append(weight(word))
                    full.append(row)
                s1 = s2 = total = 0
                for label, dim, cols in gen.decompose(paths, ep, plane):
                    self.assertEqual("reverse" in label, not any(ep))
                    total += dim * len(cols)
                    gram = [[sum(a.get(i, 0) * v for i, v in b.items()) for a in cols] for b in cols]
                    proj = gen.projected_matrix(cols, pair)
                    mat = [
                        [
                            sum(c * weight(w) for w, c in proj[max(i, j)][min(i, j)].items())
                            for i in range(len(cols))
                        ]
                        for j in range(len(cols))
                    ]
                    t1, t2 = traces(gram_solve(gram, mat))
                    s1 += dim * t1
                    s2 += dim * t2
                self.assertEqual(total, len(paths))
                self.assertEqual(traces(full), (s1, s2))
            self.assertEqual(planes, {"gram", "site", "link", "diagonal"})

    def test_cut_before_cancelling_and_exact_sparse_elimination(self):
        canon = gen.LoopCanonicalizer(2)
        plaq = canon.canonical((1, 2, -1, -2))
        for beta in (Q(0), Q(2), Q(1, 7)):
            self.assertEqual(gen.sd_equation((1, -1), 0, 2, beta, canon), {})
        self.assertEqual(gen.sd_equation(plaq, 0, 2, Q(0), canon), {plaq: 6})
        # Vary a link on the opposite side of the base vertex.
        cut = (-1, 1) + plaq
        self.assertNotEqual(
            gen.sd_equation(cut, 0, 2, Q(2), canon), gen.sd_equation(plaq, 0, 2, Q(2), canon)
        )
        for beta in (Q(2), Q(1, 7)):
            loops = {
                canon.canonical(gen.inv_word(a) + b)
                for a in gen.hierarchy(2, 2)
                for b in gen.hierarchy(2, 2)
            }
            rows, kinds = gen.equations(loops, 2, 16, beta, canon, True)
            self.assertGreater(kinds["backtrack"], 0)
            e = gen.Eliminate(rows, plaq, loops)
            self.assertTrue(all(not e.reduce(r) for r in rows))
            self.assertTrue(all(set(r) <= loops for r in rows))

    def test_facial_sample_count_and_exact_fallback(self):
        # A block with a real common null vector. Insufficient random rank
        # alone cannot delete a direction with nonzero affine coefficients.
        n = 13
        paths = [()] * n
        cols = [{i: 1} for i in range(n)]
        m = [[{(): 1} if i == j and j < n - 1 else {} for i in range(j + 1)] for j in range(n)]
        for req, count in [(1, 20), (31, 31)]:
            [(_, v, p, info)] = gen.exact_facial_reduction(
                paths, [("test", cols, m, {})], 4, n_samples=req
            )
            self.assertEqual(info["samples"], count)
            self.assertEqual((len(v), len(p)), (n - 1, n - 1))

    def test_parallel_all_endpoints(self):
        from types import SimpleNamespace

        args = SimpleNamespace(dim=3, L=8, level=None, beta="2", precision=53,
                               bound="lower", mode="all")
        serial = gen.build(args)
        args.gen_workers = 2
        parallel = gen.build(args)
        self.assertEqual(serial.data, parallel.data)
        for model in (serial, parallel):
            model.meta.pop("build_s")
        self.assertEqual(serial.meta, parallel.meta)

    def test_L_endpoint_filter(self):
        endpoints = {(0, 0, 0), (0, 0, 1), (0, 1, 1)}
        selected = gen.generate_paths_by_endpoint(3, 5, endpoints)
        complete = gen.generate_paths_by_endpoint(3, 5)
        self.assertEqual(selected, {e: complete[e] for e in endpoints})


if __name__ == "__main__":
    unittest.main()
