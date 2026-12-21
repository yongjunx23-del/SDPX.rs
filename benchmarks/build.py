#!/usr/bin/env python3
"""Build the native benchmark frontend, PMP converter and optional MPFR rho generator."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_smatrix(target, omp_root=None):
    # Use the two static archives produced together by this Cargo profile.
    archives = sorted(
        (target / "build").glob("gmp-mpfr-sys-*/out/lib/libmpfr.a"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not archives:
        raise RuntimeError("Missing bundled MPFR. Build sdpx-ffi with Cargo first.")
    lib = archives[0].parent
    args = [
        os.environ.get("CXX", "c++"),
        "-std=c++17",
        "-O3",
        "-Iinclude",
        "-I" + str(lib.parent / "include"),
    ]
    if sys.platform == "darwin":
        if omp_root:
            args += [
                "-Xpreprocessor",
                "-fopenmp",
                "-I" + str(omp_root / "include"),
                "-L" + str(omp_root / "lib"),
                "-Wl,-rpath," + str(omp_root / "lib"),
                "-lomp",
            ]
        else:
            print("Building the rho generator without OpenMP. Solver threads are unaffected.")
    else:
        args.append("-fopenmp")
    args += [
        "benchmarks/socp_smatrix4d/smatrix_rho_bench.cpp",
        "-L" + str(target),
        "-Wl,-rpath," + str(target),
        "-lsdpx",
        str(lib / "libmpfr.a"),
        str(lib / "libgmp.a"),
        "-lm",
        "-o",
        str(target / "smatrix_rho_bench"),
    ]
    subprocess.run(args, cwd=ROOT, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", choices=["fast", "release"], default="release")
    cli.add_argument("--without-smatrix", action="store_true")
    cli.add_argument("--omp-root", type=Path, help="macOS libomp prefix (default serial generation)")
    args = cli.parse_args()
    # Build all workspace bins, libraries, and the physics example in a single
    # unified cargo invocation so feature unification compiles sdpx-solver and
    # gmp-mpfr-sys once instead of rebuilding per-package.
    cargo = [
        "cargo",
        "build",
        "--locked",
        "--offline",
        "--profile",
        args.profile,
        "--workspace",
        "--bins",
        "--lib",
        "--example",
        "physics",
    ]
    subprocess.run(cargo, cwd=ROOT, check=True)
    if not args.without_smatrix:
        target = ROOT / os.environ.get("CARGO_TARGET_DIR", "target") / args.profile
        build_smatrix(target.resolve(), args.omp_root.resolve() if args.omp_root else None)
