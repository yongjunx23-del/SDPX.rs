#!/usr/bin/env python3
"""Generate an SDPX physics problem, solve in memory, or replay a saved input."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import mpmath as mp
from common import number, scalar

HERE = Path(__file__).resolve().parent
MODELS = {
    "lp_eft": ("LP", "Smeared gravitational positivity in D>=5", "g2 or g3", 128, "lower"),
    "socp_smatrix4d": ("SOCP", "Massive 4D scalar S-matrix", "-T(4/3,4/3,4/3)/(32*pi)", 256, "upper"),
    "sdp_su2_lym": ("SDP", "SU(2) lattice gauge theory", "plaquette", 53, "lower"),
    "sdp_matrix_quartic": ("SDP", "Massive planar two-matrix singlet", "E0/N^2", 512, "lower"),
    "ore_thermal_mqm": (
        "ORE",
        "Massive planar two-matrix Gibbs trace, ungauged",
        "E(beta)/N^2",
        256,
        "lower",
    ),
    "pmp_ising3d": ("PMP", "3D Ising mixed correlators with --input", "input objective", 1024, "upper"),
}


def positive(s):
    i = int(s)
    if i <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return i


def companion(path):
    return Path(str(path) + ".bench.json")


def read_meta(path, model):
    side = companion(path)
    if not side.exists():
        return {}
    meta = json.loads(side.read_text())
    if (
        meta.get("schema") != "sdpx.benchmark.input.v1"
        or meta.get("benchmark") != model
        or meta.get("value_factor") not in (-1, 1)
        or meta.get("precision") not in (53, 128, 256, 512, 1024)
    ):
        raise ValueError(f"{side} does not describe this benchmark")
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != meta["sha256"]:
        raise ValueError(f"problem no longer matches {side}")
    return meta


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.epilog = "Use --list for JSON. Without --input, pmp_ising3d traces the 3D Ising island."
    models = parser.add_subparsers(dest="model", required=True)
    for name, (cone, description, objective, bits, bound) in MODELS.items():
        p = models.add_parser(
            name,
            allow_abbrev=False,
            help=f"{cone} | {description} | {objective}",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        p.add_argument("--precision", type=int, choices=[53, 128, 256, 512, 1024], default=bits)
        p.add_argument("--threads", type=positive, default=1)
        p.add_argument("--bound", choices=["lower", "upper"], default=bound)
        p.add_argument("--profile", choices=["release", "fast"], default="release")
        p.add_argument("--solve", action="store_true", help="also solve when exporting")
        p.add_argument(
            "--export", action="append", default=[], help="problem .json or .sdpxb, repeatable"
        )
        p.add_argument("--read", help="replay an exported conic problem with its saved settings and sign")
        p.add_argument("--result", help="also save the JSON report here")
        p.add_argument("--point", help="save the original x, s, z arrays")
        p.add_argument("--tol-feas")
        p.add_argument("--tol-gap")
        p.add_argument("--max-iter", type=positive)
        p.add_argument("--settings", type=Path, help="solver settings JSON, before CLI overrides")
        if name in ("lp_eft", "socp_smatrix4d"):
            p.add_argument(
                "--refine", type=positive, help="maximum rounds of adaptive constraint additions"
            )
            p.add_argument(
                "--cold-compare", action="store_true", help="also solve each expanded problem cold"
            )
        if name == "lp_eft":
            p.add_argument(
                "--audit-jmax",
                type=positive,
                help="largest even spin for the interval check, default max(jmax,32)",
            )
            for option, default in [
                ("dim", 5),
                ("degree", 8),
                ("beta", None),
                ("jmax", 12),
                ("mass-nodes", 6),
                ("b-nodes", 80),
                ("b-max", 28),
                ("tail-splits", 1),
                ("quadrature", None),
            ]:
                p.add_argument("--" + option, type=int, default=default)
            p.add_argument("--mass", default="1", help="gap M")
            p.add_argument("--gravity", default="1", help="8 pi G_N")
            p.add_argument("--observable", choices=["g2", "g3"], default="g2")
            p.add_argument("--g2", default="0", help="fixed when bounding g3")
            p.add_argument("--g3", default="0", help="fixed when bounding g2")
        elif name == "sdp_su2_lym":
            p.add_argument("--dim", choices=[2, 3, 4], type=int, default=3)
            p.add_argument("--beta", default="2")
            p.add_argument("--gen-workers", type=positive, default=1, help="parallel frame processes")
            p.add_argument(
                "--mode",
                choices=["primary", "all", "origin_link"],
                default="primary",
                help="endpoint sectors for --L",
            )
            h = p.add_mutually_exclusive_group()
            h.add_argument("--L", type=positive)
            h.add_argument("--lambda", dest="level", type=positive, help="SD hierarchy, L_max=8 lambda")
        elif name in ("sdp_matrix_quartic", "ore_thermal_mqm"):
            p.add_argument("--L", type=positive, default=8)
            p.add_argument("--lambda", "--g", dest="g", default="1", help="coupling g_YM^2 N")
            p.add_argument("--mass", default="1", help="positive common oscillator mass")
            p.add_argument(
                "--certify",
                action="store_true",
                help="verify a rational energy bound on the original pencil",
            )
            if name == "ore_thermal_mqm":
                p.add_argument("--beta", default="1")
        elif name == "socp_smatrix4d":
            p.add_argument("--nmax", type=positive, default=28)
            p.add_argument(
                "--start-nmax",
                type=positive,
                help="embed the solution of this smaller rho basis in one step",
            )
            p.add_argument(
                "--grid-factor", type=positive, help="odd refinement factor for energy nodes (default 3)"
            )
            p.add_argument("--lcut", type=int, default=12)
            p.add_argument("--ngrid", type=positive, default=300)
            p.add_argument("--nq", type=positive, default=96)
            p.add_argument("--guard-prec", type=positive)
        else:
            p.add_argument(
                "--input",
                help="PMP file (.pmpb, .json, or .xml). Omit to forward to SDPX_NAVIGATOR.",
            )
            p.epilog = (
                "Pass --input FILE.{pmpb,json,xml} for fixed PMP solves, or set "
                "SDPX_NAVIGATOR to a CFT-bootstrap-play binary (`cft-bootstrap`)."
            )
    a = parser.parse_args(argv)
    a.solve |= not a.export
    if a.model == "socp_smatrix4d":
        if a.read and a.start_nmax:
            parser.error("a starting basis requires direct generation")
        if a.grid_factor is not None and (not a.refine or a.grid_factor < 3 or a.grid_factor % 2 == 0):
            parser.error("--grid-factor needs --refine and an odd integer >= 3")
        a.grid_factor = (a.grid_factor or 3) if a.refine else 1
    if a.model == "socp_smatrix4d" and not a.read:
        if a.lcut < 0 or a.lcut % 2 or (a.refine and a.nmax < 2):
            parser.error("need nonnegative even lcut and nmax>=2 for refinement")
        if a.start_nmax and (a.start_nmax >= a.nmax or not a.solve or (a.refine and a.start_nmax < 2)):
            parser.error("need a smaller starting basis and a direct solve")
    if getattr(a, "refine", None):
        if a.read or not a.solve:
            parser.error("refinement needs a direct solve")
        if a.model == "lp_eft" and a.dim != 5:
            parser.error("continuous positivity refinement uses D=5")
    elif (getattr(a, "cold_compare", False) and not getattr(a, "start_nmax", None)) or getattr(
        a, "audit_jmax", None
    ):
        parser.error("this option requires --refine")
    if getattr(a, "certify", False) and (a.read or not a.solve):
        parser.error("energy certificates require a direct solve of the physical model")
    if a.point and not a.solve:
        parser.error("--point requires a solve")
    if a.read and getattr(a, "input", None):
        parser.error("choose a saved conic input or a PMP")
    if any(Path(f).suffix not in (".json", ".sdpxb") for f in a.export):
        parser.error("--export expects .json or .sdpxb")
    dest = [Path(f).resolve() for f in [*a.export, a.result, a.point] if f]
    dest += [companion(f).resolve() for f in a.export]
    src = [Path(f).resolve() for f in (a.read, a.settings, getattr(a, "input", None)) if f]
    a.saved = {}
    if a.read:
        src.append(companion(a.read).resolve())
        a.saved = read_meta(a.read, a.model)
        if a.saved:
            requested = any(v.split("=")[0] == "--precision" for v in argv)
            if requested and a.precision != a.saved["precision"]:
                parser.error("replay requires the original working precision")
            a.precision = a.saved["precision"]
    if len(dest) != len(set(dest)) or set(dest).intersection(src):
        parser.error("input, problem, point and result must have distinct paths")
    if a.read and any(v.split("=")[0] == "--bound" for v in argv):
        parser.error("--read preserves the exported objective including its sign")
    return a


def binary(profile, var, name):
    target = HERE.parent / os.environ.get("CARGO_TARGET_DIR", "target") / profile
    exe = Path(os.environ.get(var, target / name))
    if not exe.is_file():
        raise ValueError(f"Missing {exe}. Run python3 benchmarks/build.py --profile {profile}")
    return str(exe)


def navigator(argv):
    # The bootstrap PMP generator, Navigator, and Skydive engines now live in
    # the standalone `CFT-bootstrap-play` repository (`cft-bootstrap`).
    exe = os.environ.get("SDPX_NAVIGATOR")
    if exe and Path(exe).is_file():
        forwarded = []
        i = 0
        while i < len(argv):
            arg = argv[i]
            if arg == "--profile":
                i += 2
                continue
            if arg.startswith("--profile="):
                i += 1
                continue
            forwarded.append("--help" if arg == "--nav-help" else arg)
            i += 1
        os.execv(exe, [exe, *forwarded])
    raise ValueError(
        "The CFT bootstrap generator, Navigator, and Skydive engines have moved to "
        "https://github.com/yongjunx23-del/CFT-bootstrap-play (`cft-bootstrap`). "
        "Pass --input FILE.{pmpb,json,xml} here or set SDPX_NAVIGATOR."
    )


def settings(a):
    opts = {}
    if not a.read:
        bits = a.precision
        if a.model == "pmp_ising3d" and bits > 53:
            opts.update(json.loads((HERE / "pmp_ising3d/settings_ising3d.json").read_text()))
        if a.model == "socp_smatrix4d":
            opts["max_iter"] = 250
        if a.model == "lp_eft" and a.refine:
            # The refined LP has far more cuts than variables. Eliminate
            # the diagonal orthant rows before factoring the short border.
            opts["kkt_form"] = "condensed"
        if a.model == "sdp_su2_lym" and bits == 53:
            # Exact elimination leaves a PSD-only pencil. Avoid an augmented
            # indefinite system even at the smallest Wilson truncations.
            opts.update(kkt_form="condensed", max_step_fraction=0.95)
        if a.model in ("sdp_matrix_quartic", "ore_thermal_mqm"):
            opts["max_iter"] = 500
        if a.model == "lp_eft":
            f, g = ("1e-11", "1e-10") if bits == 53 else ("1e-23", "1e-21")
        elif bits == 53:
            f = g = "1e-8"
        elif a.model == "socp_smatrix4d":
            f = {128: "1e-16", 256: "1e-35", 512: "1e-45", 1024: "1e-80"}[bits]
            g = "1e-12"
        elif a.model == "sdp_matrix_quartic":
            f, g = "1e-12", "1e-14"
        elif a.model == "ore_thermal_mqm":
            f, g = "1e-24", "1e-18"
            # Stay in the homogeneous system on asymmetric cones. Near
            # a flat KMS face, a modest centering floor protects the
            # predictor from crossing it during the corrector solve.
            # MPFR can eliminate both full and limit blocks from their
            # existing factors. Price the two KKT forms on the actual model.
            opts.update(
                max_step_fraction="0.95",
                centering_floor="0.2",
                fixed_tau_phase=False,
                kkt_form="auto" if bits > 53 else "augmented",
            )
        else:
            f = g = "1e-30"
        opts.update(tol_feas=f, tol_gap_abs=g, tol_gap_rel=g)
    if a.settings:
        opts.update(json.loads(a.settings.read_text()))
    if a.max_iter:
        opts["max_iter"] = a.max_iter
    if a.tol_feas:
        opts["tol_feas"] = a.tol_feas
    if a.tol_gap:
        opts["tol_gap_abs"] = opts["tol_gap_rel"] = a.tol_gap
    if a.precision == 53:
        for k, v in opts.items():
            if k.startswith("tol_"):
                opts[k] = float(v)
    return opts


def generate(a):
    if a.model == "lp_eft":
        from lp_eft.gravity import build
    elif a.model == "sdp_su2_lym":
        from sdp_su2_lym.generate_su2_lym import build
    elif a.model == "sdp_matrix_quartic":
        from sdp_matrix_quartic.ground import build
    else:
        from ore_thermal_mqm.thermal import build
    return build(a)


def rho(a, native):
    guard = a.guard_prec or max(a.precision, 768)
    stride = a.grid_factor
    args = [
        binary(a.profile, "SDPX_SMATRIX", "smatrix_rho_bench"),
        "--emit-sdpxb",
        "--nmax",
        str(a.nmax),
        "--lcut",
        str(a.lcut),
        "--ngrid",
        str(a.ngrid * stride),
        "--nq",
        str(a.nq),
        "--prec",
        str(a.precision),
        "--guard-prec",
        str(guard),
        "--threads",
        str(a.threads),
    ]
    if a.refine:
        args.append("--complete-grid")
    with (
        tempfile.TemporaryFile() as log,
        subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log) as src,
    ):
        try:
            out = subprocess.run(native, stdin=src.stdout, stdout=subprocess.PIPE)
        finally:
            src.stdout.close()
        rc = src.wait()
        log.seek(0)
        text = log.read().decode()
    if rc:
        raise ValueError(f"rho generation failed ({rc}) {text[-1024:]}")
    out.check_returncode()
    _, elapsed, spins = next(s.split() for s in text.splitlines() if s.startswith("RHO_GEN "))
    return (
        json.loads(out.stdout),
        float(elapsed),
        dict(
            nmax=a.nmax,
            lcut=a.lcut,
            ngrid=a.ngrid,
            nq=a.nq,
            guard_bits=guard,
            spins=int(spins),
            basis="rho-subtracted" if a.refine else "raw",
            observable="-c0",
            energy_nodes=a.ngrid * stride,
            endpoint_discs=int(bool(a.refine)),
            subtracted_t=["0", "2", "3.75"] if a.refine else [],
            initial_nmax=a.start_nmax,
            stream_overlaps_load=True,
        ),
    )


def trial(a):
    t0 = perf_counter()
    cfg = dict(
        precision=a.precision,
        threads=a.threads,
        solve=a.solve,
        export=a.export,
        source=a.read,
        point=a.point,
        settings=settings(a),
        return_x=False,
        flip=False,
    )
    factor, offset, model, meta = 1, 0, None, {}
    payload = None
    bound = a.bound
    if a.read:
        bound = a.saved.get("bound", "as-exported")
        factor = a.saved.get("value_factor", 1)
        offset = a.saved.get("value_offset", 0)
        meta = {k: a.saved[k] for k in ("variant", "lambda", "point") if k in a.saved}
    else:
        if a.model == "socp_smatrix4d":
            cfg["flip"] = a.bound == "lower"
            factor = 1 if cfg["flip"] else -1
        elif a.model == "pmp_ising3d":
            cfg["source"] = a.input
            cfg["pmp"] = True
            cfg["flip"] = a.bound == "lower"
            factor = -1 if cfg["flip"] else 1
            meta = {"input": a.input}
        else:
            model = generate(a)
            meta, factor, offset = model.meta, model.objective_factor, model.offset
            cfg["return_x"] = model.inspect is not None and a.solve
            payload = json.dumps(model.data, allow_nan=False, separators=(",", ":")).encode()
    reported_offset = a.saved["value_offset"] if a.saved else scalar(offset, a.precision)
    cfg["metadata"] = dict(
        a.saved, benchmark=a.model, bound=bound, value_factor=factor, value_offset=reported_offset
    )
    gen = perf_counter() - t0 if not a.read else 0.0
    if getattr(a, "refine", None) or getattr(a, "start_nmax", None):
        growth = cfg["growth"] = dict(rounds=a.refine or 0, compare=a.cold_compare)
        if a.model == "socp_smatrix4d":
            growth["discs"] = dict(
                spins=3 * a.lcut // 2 + 3 if a.refine else a.lcut + 1, cut=a.lcut, stride=a.grid_factor
            )
            if a.start_nmax:
                degree = ([0] if a.refine else [0, 0]) + list(range(1, a.nmax + 1))
                degree += [u + v for u in range(1, a.nmax + 1) for v in range(u, a.nmax - u + 1)]
                growth["columns"] = [i for i, d in enumerate(degree) if d <= a.start_nmax]
    native = [binary(a.profile, "SDPX_BENCH_BIN", "examples/physics"), json.dumps(cfg)]
    if not a.read and a.model == "socp_smatrix4d":
        result, gen, meta = rho(a, native)
    elif a.model == "lp_eft" and a.refine:
        from lp_eft.separate import refine

        result = refine(native, payload, a, meta, cfg["settings"])
    else:
        result = json.loads(subprocess.check_output(native, input=payload))
    if a.model == "pmp_ising3d" and not a.read:
        gen += result["pmp_s"]
    result.pop("pmp_s", None)
    x = result.pop("x", None)
    if model and model.inspect and x is not None and result["status"] == "Solved":
        if "checks" not in result:
            result["checks"] = model.inspect(x)
    if getattr(a, "certify", False) and result.get("accepted"):
        from matrix_certificate import certify

        def search(q, tols):
            opts = dict(
                cfg,
                settings=dict(cfg["settings"], **tols),
                point=None,
                export=[],
                return_x=False,
                return_z=True,
            )
            data = json.dumps(dict(model.data, q=q), allow_nan=False, separators=(",", ":")).encode()
            return json.loads(subprocess.check_output([native[0], json.dumps(opts)], input=data))

        start = perf_counter()
        result["certificate"] = certify(model, a.precision, result, search)
        result["cert_s"] = perf_counter() - start
        result["accepted"] &= result["certificate"]["certified"]
    result.update(
        schema="sdpx.benchmark.v1",
        benchmark=a.model,
        gen_s=gen,
        model=meta,
        bound=bound,
        value_factor=factor,
        value_offset=reported_offset,
    )
    for key in ("", "dual_"):
        if key + "objective" in result:
            result[key + "value"] = scalar(
                factor * number(result[key + "objective"]) + number(offset), a.precision
            )
    if a.read:
        result["source"] = a.read
    # Process high-water marks are not simultaneous. Never add their maxima.
    scale = 1 if sys.platform == "darwin" else 1024
    result["driver_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    result["native_peak_rss_bytes"] = result["peak_rss_bytes"]
    result["peak_rss_bytes"] = max(
        result["driver_peak_rss_bytes"],
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale,
        result["native_peak_rss_bytes"] or 0,
    )
    result["total_s"] = perf_counter() - t0
    return result


def main(argv):
    if argv == ["--list"]:
        rows = [
            dict(benchmark=k, cone=cone, description=d, observable=o, precision=p, bound=b)
            for k, (cone, d, o, p, b) in MODELS.items()
        ]
        rows.append(
            dict(
                benchmark="pmp_ising3d",
                cone="PMP",
                description="Rust 3D Ising navigator without --input",
                observable="N(Delta_sigma,Delta_epsilon)=0",
                precision=512,
                bound=None,
            )
        )
        rows.append(dict(
            benchmark="pmp_ising3d", cone="PMP", description="--generate-single (PMP JSON or XML)",
            observable="squared stress-tensor OPE coefficient", precision=768, bound="upper",
        ))
        rows.append(dict(
            benchmark="pmp_ising3d", cone="PMP", description="--generate-mixed (PMP XML)",
            observable="mixed-correlator feasibility", precision=1216, bound=None,
        ))
        print(json.dumps(rows))
        return 0
    if len(argv) >= 2 and argv[0] == "pmp_ising3d" and argv[1] in ("--generate-single", "--generate-mixed"):
        navigator(argv[1:])
    if (
        argv
        and argv[0] == "pmp_ising3d"
        and not any(s.split("=")[0] in {"--input", "--read", "-h", "--help"} for s in argv)
    ):
        navigator(argv[1:])
    a = parse(argv)
    with mp.workprec(a.precision + 70):
        result = trial(a)
    text = json.dumps(result, separators=(",", ":"), allow_nan=False)
    if a.result:
        Path(a.result).write_text(text + "\n")
    print(text)
    return 2 if result.get("accepted") is False else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError, ArithmeticError, subprocess.CalledProcessError) as exc:
        print(f"bench.py: {exc}", file=sys.stderr)
        sys.exit(1)
