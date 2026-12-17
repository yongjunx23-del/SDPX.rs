"""Small invariants for the non-backtracking SU(2) SDP generator."""
import math
import unittest
from collections import defaultdict

import generate_su2_lym as gen


class GenerationTests(unittest.TestCase):
    def test_exact_prefix_rank_and_rhs(self):
        # Near dependence, exact dependence, and two inconsistent copies.
        rows = [{0: 1., 1: 1.}, {0: 2., 1: 2.}, {0: 1., 1: math.nextafter(1., 2.)},
                {0: 1., 1: 1.}, {}, {2: .125}]
        self.assertEqual(gen.independent_rows(rows, [0., 0., 0., 1., 2., 0.]), [0, 2, 3, 5])
        self.assertEqual(gen.independent_rows([{}, {}], [0., 1.]), [1])
        self.assertEqual(gen.independent_rows([], []), [])

    def test_path_pairs_and_projection_support(self):
        dim = 3
        endpoints = {(0, 0, 0), (0, 0, 1), (0, 1, 1)}
        selected = gen.generate_paths_by_endpoint(dim, 5, endpoints)
        complete = gen.generate_paths_by_endpoint(dim, 5)
        self.assertEqual(selected, {e: complete[e] for e in endpoints})
        canon = gen.LoopCanonicalizer(dim)
        for ep, paths in selected.items():
            stab = gen.hypercubic_stabilizer(ep)
            index = {p: i for i, p in enumerate(paths)}
            perms = [[index[gen.apply_smap(p, op)] for p in paths] for op, _ in stab]
            packed = gen.invariant_pairs(paths, perms, canon)
            expected = defaultdict(list)
            for j, b in enumerate(paths):
                for i, a in enumerate(paths[:j+1]):
                    expected[canon.canonical(gen.inv_word(a) + b)].append((i, j))
            self.assertEqual({k: sorted(gen.pair_indices(v)) for k, v in packed.items()},
                             {k: sorted(v) for k, v in expected.items()})
            dense = gen.irrep_projectors_from_stabilizer(paths, stab)
            sparse = gen.irrep_projectors_from_stabilizer(paths, stab, sparse=True)
            self.assertEqual(len(dense), len(sparse))
            for x, y in zip(dense, sparse):
                self.assertTrue((x == y.toarray()).all())


if __name__ == "__main__":
    unittest.main()
