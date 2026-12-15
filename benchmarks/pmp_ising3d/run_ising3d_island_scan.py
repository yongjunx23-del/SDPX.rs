#!/usr/bin/env python3
"""
3D Ising mixed-correlator 2D island scan & same-phase warm-start benchmark
(Kos-Poland-Simmons-Duffin 1406.4858, Lambda=11, Delta_{sigma'}, Delta_{eps'} >= 3;
reproduces Section 4.6 and Figure 7(a) of the SDPX.rs JHEP paper).

Requirements:
  - PyCFTBoot (set PYCFTBOOT_DIR or pass --pycftboot-dir)
  - `sdpx` and `sdpx-pmp2sdp` on PATH (or set SDPX_BIN / SDPX_PMP)

Example (single 64-core node, 16 concurrent 4-core workers):
  python3 run_ising3d_island_scan.py --pycftboot-dir /path/to/pycftboot \\
      --workdir ./work_ising_island --workers 16 --threads-per-worker 4
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

k_max, l_max, m_max, n_max = 14, 12, 2, 4  # Lambda = m_max + 2*n_max + 1 = 11
VEC3 = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 4, 1, 0], [-1, 2, 0, 0], [1, 3, 0, 0]]
VEC2 = [[0, 0, 0, 0], [0, 0, 0, 0], [1, 4, 1, 0], [1, 2, 0, 0], [-1, 3, 0, 0]]
M1 = [[[1, 0, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 0]]]
M2 = [[[0, 0, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [1, 0, 1, 1]]]
M3 = [[[0, 0, 0, 0], [0, 0, 0, 0]], [[0, 0, 0, 0], [0, 0, 0, 0]]]
M4 = [[[0, 0, 0, 0], [0.5, 0, 0, 1]], [[0.5, 0, 0, 1], [0, 0, 0, 0]]]
M5 = [[[0, 1, 0, 0], [0.5, 1, 0, 1]], [[0.5, 1, 0, 1], [0, 1, 0, 0]]]
VECTOR_TYPES = [
    [[M1, M2, M3, M4, M5], 0, "z2-even-l-even"],
    [VEC2, 0, "z2-odd-l-even"],
    [VEC3, 1, "z2-odd-l-odd"],
]


def solve_sdpx(
    sdpx_bin,
    pmp_bin,
    xml_path,
    work_dir,
    prec,
    threads,
    find_dual_feasible,
    tol="1e-15",
    ck_out=None,
    ck_every=8,
    restart_in=None,
):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    sdp_dir = work_dir / "sdp"
    if sdp_dir.exists():
        shutil.rmtree(sdp_dir)

    env = os.environ.copy()
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")

    t0 = time.monotonic()
    subprocess.check_call(
        [
            pmp_bin,
            "--input",
            str(xml_path),
            "--output",
            str(sdp_dir),
            "--precision",
            str(prec),
            "--threads",
            str(threads),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    pmp_s = time.monotonic() - t0

    set_path = work_dir / "settings.json"
    set_path.write_text(
        json.dumps(
            {
                "tol_feas": tol,
                "tol_gap_abs": tol,
                "tol_gap_rel": tol,
                "max_iter": 250,
                "find_dual_feasible": find_dual_feasible,
            }
        )
    )
    out_json = work_dir / "out.json"
    cmd = [
        sdpx_bin,
        str(sdp_dir),
        "--precision",
        str(prec),
        "--threads",
        str(threads),
        "--settings",
        str(set_path),
        "--output",
        str(out_json),
        "--quiet",
    ]
    if ck_out:
        cmd += ["--checkpoint", str(ck_out), "--checkpoint-every", str(ck_every)]
    if restart_in and Path(restart_in).exists():
        cmd += ["--restart", str(restart_in)]

    t1 = time.monotonic()
    rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env).returncode
    wall_s = time.monotonic() - t1
    data = json.loads(out_json.read_text()) if out_json.exists() else {}
    shutil.rmtree(sdp_dir, ignore_errors=True)

    st = data.get("status", "Error")
    # HSD feasibility convention for zero-objective PMPs (normalization = V_identity):
    #   DualInfeasible (tau=0, kappa>0) => no exclusion functional => ALLOWED
    #   Solved / DualFeasible           => exclusion functional     => EXCLUDED
    if st in ("DualInfeasible", "AlmostDualInfeasible"):
        verdict = "ALLOWED"
    elif st in ("DualFeasible", "Solved", "AlmostSolved"):
        verdict = "EXCLUDED"
    else:
        verdict = f"OTHER({st})"
    return {
        "rc": rc,
        "status": st,
        "verdict": verdict,
        "iters": data.get("iterations", -1),
        "solve_s": data.get("solve_time", wall_s),
        "pmp_s": pmp_s,
    }


def build_xml(b_mod, ds, de, stem):
    g1 = b_mod.ConformalBlockTable(3, k_max, l_max, m_max, n_max)
    c1 = b_mod.ConvolvedBlockTable(g1)
    c1s = b_mod.ConvolvedBlockTable(g1, symmetric=True)
    g2 = b_mod.ConformalBlockTable(3, k_max, l_max, m_max, n_max, de - ds, ds - de, odd_spins=True)
    g3 = b_mod.ConformalBlockTable(3, k_max, l_max, m_max, n_max, ds - de, ds - de, odd_spins=True)
    tabs = [
        c1,
        c1s,
        b_mod.ConvolvedBlockTable(g2),
        b_mod.ConvolvedBlockTable(g2, symmetric=True),
        b_mod.ConvolvedBlockTable(g3),
    ]
    sdp = b_mod.SDP([ds, de], tabs, vector_types=VECTOR_TYPES)
    sdp.set_bound([0, "z2-even-l-even"], 3.0)
    sdp.add_point([0, "z2-even-l-even"], de)
    sdp.set_bound([0, "z2-odd-l-even"], 3.0)
    sdp.add_point([0, "z2-odd-l-even"], ds)
    sdp.write_xml([0.0] * len(sdp.unit), sdp.unit, str(stem))
    return str(stem) + ".xml"


def eval_worker(args):
    ix, iy, ds, de, work_str, pycftboot_dir, sdpx_bin, pmp_bin, prec, threads = args
    os.chdir(pycftboot_dir)
    if pycftboot_dir not in sys.path:
        sys.path.insert(0, pycftboot_dir)
    import bootstrap as b_mod

    b_mod.cutoff = 0
    wdir = Path(work_str)
    xml = build_xml(b_mod, ds, de, wdir / f"p_{ix}_{iy}")
    res = solve_sdpx(sdpx_bin, pmp_bin, xml, wdir / f"r_{ix}_{iy}", prec, threads, True, tol="1e-15")
    return (ix, iy, ds, de, res)


def main():
    ap = argparse.ArgumentParser(description="3D Ising Lambda=11 81-point 2D island scan with SDPX.rs")
    ap.add_argument("--pycftboot-dir", default=os.environ.get("PYCFTBOOT_DIR", ""), help="Directory containing PyCFTBoot bootstrap.py")
    ap.add_argument("--workdir", default="./work_ising_island", help="Scratch working directory")
    ap.add_argument("--sdpx-bin", default=os.environ.get("SDPX_BIN", "sdpx"))
    ap.add_argument("--pmp-bin", default=os.environ.get("SDPX_PMP", "sdpx-pmp2sdp"))
    ap.add_argument("--precision", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    args = ap.parse_args()

    if not args.pycftboot_dir:
        ap.error("Pass --pycftboot-dir or set PYCFTBOOT_DIR pointing to PyCFTBoot")

    work = Path(args.workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)

    # 9x9 = 81-point 2D grid around the 3D Ising critical point (0.51815, 1.41263)
    ds_vals = [0.512, 0.514, 0.516, 0.517, 0.518, 0.519, 0.520, 0.522, 0.526]
    de_vals = [1.360, 1.380, 1.395, 1.405, 1.413, 1.421, 1.430, 1.445, 1.470]
    tasks = [
        (
            ix,
            iy,
            ds,
            de,
            str(work / "grid"),
            str(Path(args.pycftboot_dir).resolve()),
            args.sdpx_bin,
            args.pmp_bin,
            args.precision,
            args.threads_per_worker,
        )
        for iy, de in enumerate(de_vals)
        for ix, ds in enumerate(ds_vals)
    ]

    t0 = time.monotonic()
    allowed = 0
    excluded = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ix, iy, ds, de, r in pool.map(eval_worker, tasks):
            if r["verdict"] == "ALLOWED":
                allowed += 1
            elif r["verdict"] == "EXCLUDED":
                excluded += 1
            print(
                f"GRID ({ix},{iy}) ds={ds:.3f} de={de:.3f} {r['verdict']:8s} "
                f"status={r['status']} iters={r['iters']} solve={r['solve_s']:.2f}s pmp={r['pmp_s']:.2f}s",
                flush=True,
            )
    wall = time.monotonic() - t0
    print(f"GRID_DONE total={len(tasks)} allowed={allowed} excluded={excluded} wall={wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
