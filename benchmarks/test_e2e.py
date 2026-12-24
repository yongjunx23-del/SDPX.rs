#!/usr/bin/env python3
"""End-to-end checks for the six public benchmark commands after build.py."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

DRIVER = Path(__file__).with_name("bench.py")
PROFILE = "release"
NAVIGATOR = False


def invoke(*args, code=0):
    command = [sys.executable, DRIVER, args[0], "--profile", PROFILE, "--threads", "1", *args[1:]]
    p = subprocess.run(command, text=True, capture_output=True)
    if p.returncode != code:
        raise AssertionError((command, p.returncode, p.stderr[-500:], p.stdout[-500:]))
    return json.loads(p.stdout) if p.stdout else None


class Benchmarks(unittest.TestCase):
    def test_catalog(self):
        rows = json.loads(subprocess.check_output([sys.executable, DRIVER, "--list"]))
        self.assertEqual(len(set(r["benchmark"] for r in rows)), 6)
        self.assertEqual({r["precision"] for r in rows if r["benchmark"] == "pmp_ising3d"}, {512, 768, 1024, 1216})
        self.assertEqual({r["cone"] for r in rows}, {"LP", "SOCP", "SDP", "PMP", "ORE"})

    def solve(self, *args):
        r = invoke(*args)
        self.assertEqual(r["schema"], "sdpx.benchmark.v1")
        self.assertEqual(r["benchmark"], args[0])
        self.assertEqual(r["status"], "Solved")
        self.assertIs(r["accepted"], True)
        self.assertGreater(r["peak_rss_bytes"], 0)
        self.assertGreaterEqual(r["gen_s"], 0)
        self.assertGreater(r["solve_s"], 0)
        self.assertGreaterEqual(r["iterations"], 0)
        for k, limit in (
            ("primal", r["tol_feas"]),
            ("dual", r["tol_feas"]),
            ("gap", r["residuals"]["gap_limit"]),
            ("complementarity", r["residuals"]["gap_limit"]),
        ):
            self.assertLessEqual(Decimal(str(r["residuals"][k])), Decimal(str(limit)))
        return r

    def round_trip(self, problem, *args):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            js, binfile, result = root / "input.json", root / "input.sdpxb", root / "report.json"
            direct = self.solve(
                problem, *args, "--solve", "--result", result, "--export", js, "--export", binfile
            )
            self.assertEqual(json.loads(result.read_text()), direct)
            for f in (js, binfile):
                replay = self.solve(problem, "--read", f)
                for key in ("n", "m", "nnz", "precision", "bound", "iterations", "residuals"):
                    self.assertEqual(direct[key], replay[key], (f.name, key))
                for key in ("value", "dual_value", "objective", "objective_offset"):
                    self.assertEqual(Decimal(str(direct[key])), Decimal(str(replay[key])), (f.name, key))
                self.assertEqual(replay["gen_s"], 0)
        return direct

    def test_smeared_gravity(self):
        for side, extra in (("lower", []), ("upper", ["--observable", "g3", "--g2", "1"])):
            r = self.round_trip(
                "lp_eft",
                "--degree",
                "5",
                "--mass-nodes",
                "4",
                "--jmax",
                "8",
                "--b-nodes",
                "36",
                "--bound",
                side,
                *extra,
            )
            self.assertTrue(r["checks"]["tail_certified"])
            self.assertTrue(r["checks"]["grid_nonnegative"])

    def test_continuous_gravity_and_nested_discs(self):
        lp = self.solve(
            "lp_eft",
            "--dim",
            "5",
            "--degree",
            "8",
            "--mass-nodes",
            "6",
            "--jmax",
            "12",
            "--b-nodes",
            "80",
            "--precision",
            "256",
            "--refine",
            "10",
            "--cold-compare",
        )
        for key in ("continuous_certified", "infinite_spin_certified", "within_gap"):
            self.assertTrue(lp["checks"][key])
        self.assertTrue(any(s["phase"] == "rows" and s["warm"] for s in lp["stages"]))

        discs = self.solve(
            "socp_smatrix4d",
            "--start-nmax",
            "4",
            "--nmax",
            "6",
            "--lcut",
            "2",
            "--ngrid",
            "20",
            "--nq",
            "36",
            "--precision",
            "128",
            "--bound",
            "upper",
            "--refine",
            "6",
            "--cold-compare",
        )
        self.assertTrue(discs["checks"]["threshold_checked"])
        self.assertTrue(discs["checks"]["disc_ok"])
        self.assertEqual(discs["checks"]["all_discs_checked"], 3 * 20 * 6 + 1)
        warm_phases = {s["phase"] for s in discs["stages"] if s["warm"]}
        self.assertTrue({"columns", "rows"}.issubset(warm_phases))
        self.assertTrue(warm_phases.issubset({"columns", "rows", "polish"}))
        for model in (lp, discs):
            for stage in model["stages"]:
                if stage["warm"]:
                    self.assertTrue(stage["accepted"] and stage["cold"]["accepted"])
                    self.assertFalse(stage["retry"])
                    delta = abs(Decimal(str(stage["objective_delta"])))
                    gap = Decimal(str(stage["residuals"]["gap_limit"]))
                    self.assertLessEqual(delta, 2 * gap)

    def test_disc(self):
        for side in ("lower", "upper"):
            r = self.round_trip(
                "socp_smatrix4d",
                "--nmax",
                "4",
                "--lcut",
                "2",
                "--ngrid",
                "16",
                "--nq",
                "12",
                "--precision",
                "128",
                "--bound",
                side,
            )
            self.assertEqual(r["model"]["basis"], "raw")

    def test_wilson(self):
        for side in ("lower", "upper"):
            r = self.round_trip("sdp_su2_lym", "--dim", "3", "--lambda", "1", "--bound", side)
            self.assertLess(float(r["checks"]["sd_residual"]), float(r["tol_feas"]))

    def test_matrices(self):
        for problem in ("sdp_matrix_quartic", "ore_thermal_mqm"):
            values = []
            for side in ("lower", "upper"):
                r = self.round_trip(
                    problem,
                    "--L",
                    "8",
                    "--mass",
                    "1",
                    "--lambda",
                    "1",
                    "--precision",
                    "256",
                    "--bound",
                    side,
                )
                self.assertEqual(r["model"]["gauss"], problem == "sdp_matrix_quartic")
                self.assertLess(float(r["checks"]["virial_abs"]), float(r["tol_feas"]))
                values.append(float(r["value"]))
            self.assertLessEqual(*values)
            if problem == "sdp_matrix_quartic":
                self.assertLess(values[0], 1.172098376)
                self.assertGreater(values[1], 1.172098408)
            else:
                self.assertGreater(values[0], 1.172098408)

    def test_energy_units_and_limits(self):
        import math

        for beta in ("0.02", "12"):
            ref = 1 / math.tanh(float(beta) / 2)
            for side in ("lower", "upper"):
                r = self.solve(
                    "ore_thermal_mqm", "--L", "6", "--lambda", "0", "--beta", beta, "--bound", side
                )
                self.assertAlmostEqual(float(r["value"]), ref, places=12)
        # E(cm,c^3*lambda,beta/c) = c*E(m,lambda,beta) in every truncation.
        for side in ("lower", "upper"):
            args = ("ore_thermal_mqm", "--L", "8", "--bound", side)
            base = self.solve(*args, "--mass", "1", "--lambda", "1", "--beta", "1")
            scaled = self.solve(*args, "--mass", "2", "--lambda", "8", "--beta", "0.5")
            self.assertAlmostEqual(2 * float(base["value"]), float(scaled["value"]), places=12)

    def test_navigator(self):
        if not NAVIGATOR:
            self.skipTest("use --navigator for three full Lambda=11 solves")
        nav_exe = os.environ.get("SDPX_NAVIGATOR")
        if not nav_exe or not Path(nav_exe).is_file():
            self.skipTest("set SDPX_NAVIGATOR to an installed CFT-bootstrap-play binary")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "point.json"
            cfg = Path(work) / "options.json"
            cfg.write_text(json.dumps({"max_iter": 1, "tol_feas": "1e-16"}))
            args = ("pmp_ising3d", "--mode", "point", "--lambda", "11", "--precision", "256")
            r = self.round_trip(*args, "--point", path, "--settings", cfg, "--max-iter", "350")
            self.assertLess(float(r["dual_value"]), 0)
            point = json.loads(path.read_text())
            self.assertEqual([len(point[k]) for k in ("x", "s", "z")], [r["n"], r["m"], r["m"]])
            invoke(*args, "--export", path, "--result", path, code=1)
            invoke(*args, "--export", path, "--certify", code=1)

    def test_checked_energy_witness(self):
        import matrix_certificate

        with tempfile.TemporaryDirectory() as work:
            result = Path(work) / "result.json"
            for problem in ("sdp_matrix_quartic", "ore_thermal_mqm"):
                for side in ("lower", "upper"):
                    r = self.solve(
                        problem,
                        "--L",
                        "8",
                        "--precision",
                        "256",
                        "--bound",
                        side,
                        "--certify",
                        "--result",
                        result,
                    )
                    cert = matrix_certificate.replay(result, PROFILE)
                    self.assertTrue(cert["certified"])
                    self.assertLess(
                        abs(Decimal(cert["energy"]) - Decimal(r["value"])), Decimal(r["tol_gap_abs"])
                    )
            # A changed dual weight invalidates the original witness.
            r["certificate"]["weights"][0] = "-1"
            result.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                matrix_certificate.replay(result, PROFILE)

    def test_sampled_objective(self):
        # |y| <= 1, maximize/minimize 3 + 2*y. A sign error in q or a
        # missing normalization offset changes the answer on one side.
        with tempfile.TemporaryDirectory() as work:
            f = Path(work) / "pmp.json"
            f.write_text(
                json.dumps(
                    {
                        "objective": ["3", "2"],
                        "normalization": ["1", "0"],
                        "PositiveMatrixWithPrefactorArray": [
                            {
                                "prefactor": {"constant": "1", "base": "0.5", "poles": []},
                                "polynomials": [[[["1", "0", "1"], [c]]]],
                            }
                            for c in ("1", "-1")
                        ],
                    }
                )
            )
            for side, expected in (("lower", 1), ("upper", 5)):
                r = self.round_trip("pmp_ising3d", "--input", f, "--precision", "256", "--bound", side)
                self.assertLess(abs(Decimal(r["value"]) - expected), Decimal("1e-27"))

    def test_export_only_and_replay_guards(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "one.sdpxb"
            model = "sdp_matrix_quartic"
            r = invoke(model, "--L", "6", "--export", path)
            for key in ("iterations", "solve_s", "accepted", "residuals"):
                self.assertIsNone(r[key])
            self.assertEqual(r["status"], "Generated")
            invoke(model, "--read", path, "--bound", "upper", code=2)
            invoke(model, "--read", path, "--precision", "53", code=2)
            with path.open("ab") as out:
                out.write(b"x")
            invoke(model, "--read", path, code=1)
        invoke("ore_thermal_mqm", "--mass", "0", code=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("release", "fast"), default=PROFILE)
    parser.add_argument("--navigator", action="store_true", help="include three Lambda=11 solves")
    args, rest = parser.parse_known_args()
    NAVIGATOR = args.navigator
    PROFILE = args.profile
    unittest.main(argv=[sys.argv[0], *rest])
