"""End-to-end tests for python/sdpx.py (`.sdpxb` codec + `libsdpx` ctypes FFI)."""

import ctypes
import decimal
import fractions
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdpx  # noqa: E402


class TestSdpxWireAndBinary(unittest.TestCase):
    def test_string_batches_use_wire_without_float_roundtrip(self):
        data = ['1.000000000000000000000000000000000000001', '-0.625']
        keep = []
        buf = sdpx._make_scalars(data, 256, keep)
        self.assertEqual(buf.kind, 2)
        self.assertEqual(buf.count, len(data))
        self.assertEqual(ctypes.string_at(buf.wire, buf.count * buf.reserved), sdpx.encode_wire(data, 256))
        for tag in (4, 5, 6):
            with self.assertRaises(ValueError):
                sdpx.Cone(tag, 3)

    def test_wire_roundtrip_53_128_256(self):
        vals53 = [0.0, -0.0, 1.0, -2.5, 1e-12, 3.141592653589793]
        raw53 = sdpx.encode_wire(vals53, 53)
        self.assertEqual(len(raw53), 8 * len(vals53))
        dec53 = sdpx.decode_wire(raw53, 53)
        for a, b in zip(vals53, dec53):
            self.assertEqual(a, float(b))

        vals_mp = [
            0,
            1,
            -1,
            fractions.Fraction(1, 3),
            decimal.Decimal("-12345.678901234567890123456789"),
            fractions.Fraction(7, 1 << 80),
        ]
        for bits in (128, 256):
            raw = sdpx.encode_wire(vals_mp, bits)
            self.assertEqual(len(raw), sdpx.wire_size(bits) * len(vals_mp))
            dec_frac = sdpx.decode_wire(raw, bits, as_fraction=True)
            self.assertEqual(dec_frac[0], 0)
            self.assertEqual(dec_frac[1], 1)
            self.assertEqual(dec_frac[2], -1)
            # 1/3 accurate to at least 2^-(bits-2)
            self.assertLess(abs(dec_frac[3] - fractions.Fraction(1, 3)), fractions.Fraction(1, 1 << (bits - 2)))
            self.assertEqual(dec_frac[5], fractions.Fraction(7, 1 << 80))

    def test_sdpxb_read_write_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "prob.sdpxb")
            P = (2, 2, [0, 1, 1], [0], [2.0])
            q = [1.0, -0.5]
            A = (3, 2, [0, 2, 4], [0, 2, 1, 2], [-1.0, 1.0, -1.0, 1.0])
            b = [-1.0, -1.0, 4.0]
            cones = [sdpx.NonnegativeCone(3)]
            sdpx.write_sdpxb(path, P, q, A, b, cones, settings={"max_iter": 75})
            loaded = sdpx.read_sdpxb(path)
            self.assertEqual(loaded["n"], 2)
            self.assertEqual(loaded["m"], 3)
            self.assertEqual(loaded["settings"]["max_iter"], 75)
            self.assertEqual(len(loaded["cones"]), 1)
            self.assertEqual(loaded["cones"][0].kind, 1)
            self.assertEqual(loaded["cones"][0].dim, 3)


class TestSdpxFfiAndCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib_path = os.environ.get("SDPX_LIB_PATH")
        cls.cli_path = os.environ.get("SDPX_BIN_PATH")

    def test_ffi_solve_angle_scan_and_append_cone_warm_start(self):
        # 2D polygon + SOC ball: min q^T x s.t. ||x||_2 <= 2, x_0 + x_1 <= 1.8
        P = (2, 2, [0, 0, 0], [], [])
        A = (
            4,
            2,
            [0, 2, 4],
            [1, 3, 2, 3],
            [-1.0, 1.0, -1.0, 1.0],
        )
        b = [2.0, 0.0, 0.0, 1.8]
        cones = [sdpx.SecondOrderCone(3), sdpx.NonnegativeCone(1)]

        # 1) 2D angle scan via zero-disk in-memory warm start
        angles = [0.2 + 0.1 * k for k in range(6)]
        q_list = [[math.cos(th), math.sin(th)] for th in angles]
        scan_res = sdpx.solve_angle_scan(
            P, q_list, A, b, cones, lib_path=self.lib_path, tol_gap_abs="1e-9", tol_gap_rel="1e-9"
        )
        self.assertEqual(len(scan_res), 6)
        for info, res in scan_res:
            self.assertEqual(info["status"], "Solved")
            self.assertLessEqual(res["primal_residual"], 1e-7)

        # 2) Cutting-plane active-set: append a new NonnegativeCone cut + warm_start_from
        q0 = [1.0, 0.2]
        with sdpx.Solver(P, q0, A, b, cones, lib_path=self.lib_path, presolve=False) as s1:
            info1 = s1.solve()
            self.assertEqual(info1["status"], "Solved")
            r1 = s1.result_f64()

            # Append cut: -x_0 <= 1.0 (cuts off x_0 ~ -1.96!)
            A2 = (
                5,
                2,
                [0, 3, 5],
                [1, 3, 4, 2, 3],
                [-1.0, 1.0, -1.0, -1.0, 1.0],
            )
            b2 = [2.0, 0.0, 0.0, 1.8, 1.0]
            cones2 = [sdpx.SecondOrderCone(3), sdpx.NonnegativeCone(1), sdpx.NonnegativeCone(1)]

            with sdpx.Solver(P, q0, A2, b2, cones2, lib_path=self.lib_path, presolve=False) as s2:
                s2.warm_start_from(s1)
                info2 = s2.solve()
                self.assertEqual(info2["status"], "Solved")
                r2 = s2.result_f64()
                self.assertGreater(r2["objective"], r1["objective"] + 0.1)
                self.assertGreaterEqual(r2["x"][0], -1.0 - 1e-6)

    def test_ffi_mpfr_256_wire_and_from_sdpxb(self):
        # min x_0 s.t. x_0 >= 1/3, x_0 <= 5 at 256-bit via exact binary wire scalars!
        third = fractions.Fraction(1, 3)
        P = (1, 1, [0, 0], [], [])
        q = [fractions.Fraction(1, 1)]
        A = (2, 1, [0, 2], [0, 1], [fractions.Fraction(-1, 1), fractions.Fraction(1, 1)])
        b = [-third, fractions.Fraction(5, 1)]
        cones = [sdpx.NonnegativeCone(2)]

        with sdpx.Solver(
            P, q, A, b, cones, lib_path=self.lib_path, precision_bits=256, presolve=False
        ) as s:
            info = s.solve()
            self.assertEqual(info["status"], "Solved")
            rw = s.result_wire(as_fraction=True)
            self.assertLess(abs(rw["x"][0] - third), fractions.Fraction(1, 10 ** 30))

        # Round-trip via .sdpxb + sdpx_prepare_file + CLI (if SDPX_BIN_PATH is set)
        with tempfile.TemporaryDirectory() as td:
            bin_path = os.path.join(td, "third_256.sdpxb")
            sdpx.write_sdpxb(
                bin_path,
                P,
                q,
                A,
                b,
                cones,
                precision_bits=256,
                wire_scalars=True,
            )
            with sdpx.Solver.from_sdpxb(
                bin_path, lib_path=self.lib_path, precision_bits=256, presolve=False
            ) as sf:
                info = sf.solve()
                self.assertEqual(info["status"], "Solved")
                rw = sf.result_wire(as_fraction=True)
                self.assertLess(abs(rw["x"][0] - third), fractions.Fraction(1, 10 ** 30))

            if self.cli_path and os.path.exists(self.cli_path):
                out = subprocess.check_output(
                    [self.cli_path, bin_path, "--precision", "256", "-q"]
                )
                rec = json.loads(out.decode("utf-8"))
                self.assertEqual(rec["status"], "Solved")
                obj_dec = decimal.Decimal(rec["objective"])
                self.assertLess(abs(obj_dec - decimal.Decimal(1) / decimal.Decimal(3)), decimal.Decimal("1e-25"))

    def test_lossless_high_precision_conversion_and_large_int_feasibility(self):
        # Verify all 5 Finding-3 data-preservation cases under a tight 28-digit Decimal context.
        with decimal.localcontext() as ctx:
            ctx.prec = 28
            big_str = "1234567890123456789012345678901"
            big_int = int(big_str)
            tiny_str = "1." + "0" * 35 + "1"

            # 1 & 2: >28-digit integer string and Decimal must not round in Decimal context.
            for val in (big_str, decimal.Decimal(big_str), -decimal.Decimal(big_str)):
                dec = sdpx.decode_wire(sdpx.encode_wire([val], 256), 256, as_fraction=True)[0]
                expected = fractions.Fraction(val)
                self.assertEqual(dec, expected)

            # 3: 1 + 10^-36 must remain distinct from 1 at 256 bits.
            dec_tiny = sdpx.decode_wire(sdpx.encode_wire([tiny_str], 256), 256, as_fraction=True)[0]
            self.assertNotEqual(dec_tiny, fractions.Fraction(1))
            self.assertLess(abs(dec_tiny - fractions.Fraction(tiny_str)), fractions.Fraction(1, 10 ** 70))

            # 4 & 5: _make_scalars must preserve 2**53+1 and mixed [0, Decimal(...)] without f64 cast.
            keep = []
            sc_int = sdpx._make_scalars([2 ** 53 + 1], 256, keep)
            self.assertEqual(sc_int.kind, 2)
            vals_int = sdpx.decode_wire(bytes(keep[-1]), 256, as_fraction=True)
            self.assertEqual(vals_int, [fractions.Fraction(2 ** 53 + 1)])

            keep2 = []
            d_val = decimal.Decimal("1.00000000000000000001")
            sc_mix = sdpx._make_scalars([0, d_val], 256, keep2)
            self.assertEqual(sc_mix.kind, 2)
            vals_mix = sdpx.decode_wire(bytes(keep2[-1]), 256, as_fraction=True)
            self.assertEqual(vals_mix[0], fractions.Fraction(0))
            self.assertLess(abs(vals_mix[1] - fractions.Fraction(d_val)), fractions.Fraction(1, 10 ** 70))

            # Unsupported object must raise TypeError instead of silently casting to float.
            with self.assertRaises(TypeError):
                sdpx._make_scalars([object()], 256, [])

        # Large integer whose low bit changes the feasible set:
        # min x s.t. x >= 2^53 + 1 and x <= 2^53 + 1 (equality via two inequalities).
        # With exact preservation, optimum is 2^53 + 1; f64 cast would silently give 2^53!
        big = 2 ** 53 + 1
        P = (1, 1, [0, 0], [], [])
        q = [1]
        A = (2, 1, [0, 2], [0, 1], [-1, 1])
        b = [-big, big]
        cones = [sdpx.NonnegativeCone(2)]
        with sdpx.Solver(
            P, q, A, b, cones, lib_path=self.lib_path, precision_bits=256, presolve=False
        ) as s:
            info = s.solve()
            self.assertEqual(info["status"], "Solved")
            # Default result_wire() is now lossless (as_fraction=True).
            rw = s.result_wire()
            self.assertIsInstance(rw["x"][0], fractions.Fraction)
            self.assertLess(abs(rw["x"][0] - fractions.Fraction(big)), fractions.Fraction(1, 10 ** 20))
            # Also exercise update() with a high-precision integer low-bit change (+2).
            big2 = 2 ** 53 + 3
            s.update(q, [-big2, big2])
            info2 = s.solve()
            self.assertEqual(info2["status"], "Solved")
            rw2 = s.result_wire()
            self.assertLess(abs(rw2["x"][0] - fractions.Fraction(big2)), fractions.Fraction(1, 10 ** 20))


if __name__ == "__main__":
    unittest.main()
