#!/usr/bin/env python3
"""
Fair multi-threaded MOSEK 11 native-bar SDP benchmark driver for standard conic
JSON problems (ZeroConeT + PSDTriangleConeT):
    min  q^T x   s.t.  A x + s = b,  s in Zero(n_eq) x prod_k PSDTriangle(d_k).

Dualizes directly into MOSEK's native symmetric-matrix (`barx`) standard form
and sets `MSK_IPAR_NUM_THREADS = --threads` explicitly for a 100% matched-core
comparison against SDPX.rs.
"""
import argparse
import json
import math
import time
import mosek


def solve_mosek(path, threads, tol=1e-8):
    t_load0 = time.perf_counter()
    with open(path) as f:
        prob = json.load(f)
    t_load = time.perf_counter() - t_load0

    q = prob["q"]
    b = prob["b"]
    A = prob["A"]
    cones = prob["cones"]
    n = int(A["n"])
    m = int(A["m"])
    colptr = A["colptr"]
    rowval = A["rowval"]
    nzval = A["nzval"]

    # Parse cones into row slices
    zero_ranges = []
    psd_blocks = []  # (row_start, row_end, dim)
    row = 0
    for c in cones:
        if "ZeroConeT" in c:
            sz = int(c["ZeroConeT"])
            zero_ranges.append((row, row + sz))
            row += sz
        elif "PSDTriangleConeT" in c:
            d = int(c["PSDTriangleConeT"])
            sz = d * (d + 1) // 2
            psd_blocks.append((row, row + sz, d))
            row += sz
        else:
            raise ValueError(f"Unsupported cone in solve_mosek_sdp.py: {c}")
    assert row == m

    n_eq = sum(e - s for s, e in zero_ranges)
    # Build row -> (kind, block_idx, local_idx) lookup
    row_kind = [None] * m
    eq_idx = 0
    for s, e in zero_ranges:
        for r in range(s, e):
            row_kind[r] = (0, 0, eq_idx)
            eq_idx += 1
    for bi, (s, e, d) in enumerate(psd_blocks):
        idx = 0
        for jj in range(d):
            for ii in range(jj + 1):
                # Store lower-triangle MOSEK coords (subi >= subj) = (jj, ii)
                row_kind[s + idx] = (1, bi, (jj, ii))
                idx += 1

    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    t_setup0 = time.perf_counter()
    with mosek.Task() as task:
        task.putintparam(mosek.iparam.num_threads, threads)
        task.putdouparam(mosek.dparam.intpnt_co_tol_pfeas, tol)
        task.putdouparam(mosek.dparam.intpnt_co_tol_dfeas, tol)
        task.putdouparam(mosek.dparam.intpnt_co_tol_rel_gap, tol)

        # Dual problem:
        #   max  -b_0^T y_0 - sum_k <B_k, Z_k>
        #   s.t. (E^T y_0)_j + sum_k <A_{kj}, Z_k> = -q_j   for j = 0..n-1
        #        y_0 free (n_eq scalar vars), Z_k >= 0 (len(psd_blocks) bar vars)
        task.appendcons(n)
        if n_eq > 0:
            task.appendvars(n_eq)
            task.putvarboundsliceconst(0, n_eq, mosek.boundkey.fr, -0.0, 0.0)
            eq_c = []
            for s, e in zero_ranges:
                for r in range(s, e):
                    eq_c.append(-float(b[r]))
            task.putclist(list(range(n_eq)), eq_c)

        bar_dims = [d for _, _, d in psd_blocks]
        task.appendbarvars(bar_dims)

        # Dual constraints RHS: = -q_j
        for j in range(n):
            val = -float(q[j])
            task.putconbound(j, mosek.boundkey.fx, val, val)

        # Objective barc_k = -B_k
        for bi, (s, e, d) in enumerate(psd_blocks):
            subi, subj, vals = [], [], []
            idx = 0
            for jj in range(d):
                for ii in range(jj + 1):
                    v = -float(b[s + idx])
                    if abs(v) > 0.0:
                        subi.append(jj)
                        subj.append(ii)
                        vals.append(v if ii == jj else v * inv_sqrt2)
                    idx += 1
            if vals:
                sym_id = task.appendsparsesymmat(d, subi, subj, vals)
                task.putbarcj(bi, [sym_id], [1.0])

        # Populate A^T rows (for each primal column j = dual constraint j)
        for j in range(n):
            p0, p1 = colptr[j], colptr[j + 1]
            eq_cols, eq_vals = [], []
            psd_entries = {}  # bi -> (subi, subj, vals)
            for p in range(p0, p1):
                r = rowval[p]
                v = float(nzval[p])
                kind, bi, loc = row_kind[r]
                if kind == 0:
                    eq_cols.append(loc)
                    eq_vals.append(v)
                else:
                    jj, ii = loc
                    entry = psd_entries.get(bi)
                    if entry is None:
                        entry = ([], [], [])
                        psd_entries[bi] = entry
                    entry[0].append(jj)
                    entry[1].append(ii)
                    entry[2].append(v if ii == jj else v * inv_sqrt2)
            if eq_cols:
                task.putarow(j, eq_cols, eq_vals)
            for bi, (subi, subj, vals) in psd_entries.items():
                d = bar_dims[bi]
                sym_id = task.appendsparsesymmat(d, subi, subj, vals)
                task.putbaraij(j, bi, [sym_id], [1.0])

        task.putobjsense(mosek.objsense.maximize)
        t_setup = time.perf_counter() - t_setup0

        t_opt0 = time.perf_counter()
        task.optimize()
        t_opt = time.perf_counter() - t_opt0

        solsta = task.getsolsta(mosek.soltype.itr)
        pobj = task.getprimalobj(mosek.soltype.itr)
        dobj = task.getdualobj(mosek.soltype.itr)
        iters = task.getintinf(mosek.iinfitem.intpnt_iter)
        ver = mosek.Env.getversion()

    print(
        json.dumps(
            {
                "solver": f"MOSEK {ver[0]}.{ver[1]}.{ver[2]}",
                "threads": threads,
                "tol": tol,
                "n": n,
                "m": m,
                "status": str(solsta).split(".")[-1],
                "iters": int(iters),
                "load_s": round(t_load, 4),
                "setup_s": round(t_setup, 4),
                "solve_s": round(t_opt, 4),
                "primal_obj": pobj,
                "dual_obj": dobj,
            }
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Conic JSON problem path")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--tol", type=float, default=1e-8)
    args = ap.parse_args()
    solve_mosek(args.input, args.threads, args.tol)


if __name__ == "__main__":
    main()
