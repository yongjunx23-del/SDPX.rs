import os, sys, json, time, math, subprocess, resource
from fractions import Fraction
from collections import defaultdict
import numpy as np
import scipy.sparse as sp

# Exact Weyl algebra [Q, X] = 1 with Q = i P, X^dag = X, Q^dag = -Q.
# Normal-ordered basis: sum c_{j,k} X^j Q^k.
def weyl_mul(p1, p2):
    # Multiply two dicts {(j,k): Fraction}
    # Use Q^k X^j = sum_{r=0}^{min(k,j)} r! C(k,r) C(j,r) X^{j-r} Q^{k-r}
    res = defaultdict(Fraction)
    for (j1, k1), c1 in p1.items():
        if c1 == 0:
            continue
        for (j2, k2), c2 in p2.items():
            if c2 == 0:
                continue
            c = c1 * c2
            m = min(k1, j2)
            for r in range(m + 1):
                coeff = math.factorial(r) * math.comb(k1, r) * math.comb(j2, r)
                key = (j1 + j2 - r, k1 + k2 - r)
                res[key] += c * coeff
    return {k: v for k, v in res.items() if v != 0}

def weyl_add(p1, p2, scale=Fraction(1)):
    res = defaultdict(Fraction, p1)
    for k, v in p2.items():
        res[k] += scale * v
    return {k: v for k, v in res.items() if v != 0}

def weyl_dag(p):
    # (X^j Q^k)^dag = (-1)^k Q^k X^j
    res = defaultdict(Fraction)
    for (j, k), c in p.items():
        if c == 0:
            continue
        sign = -1 if (k % 2 == 1) else 1
        m = min(k, j)
        for r in range(m + 1):
            coeff = math.factorial(r) * math.comb(k, r) * math.comb(j, r)
            key = (j - r, k - r)
            res[key] += c * sign * coeff
    return {k: v for k, v in res.items() if v != 0}

def weyl_comm(p1, p2):
    return weyl_add(weyl_mul(p1, p2), weyl_mul(p2, p1), Fraction(-1))

def build_thermal_problem(L, beta_val=Fraction(1), g_val=Fraction(1)):
    d = L // 2
    # Hamiltonian H = -Q^2 + X^2 + g X^4
    H = {(0, 2): Fraction(-1), (2, 0): Fraction(1), (4, 0): g_val}

    # Operator basis split by parity (even / odd degree j+k <= d)
    even_ops = []
    odd_ops = []
    for deg in range(d + 1):
        for k in range(deg + 1):
            j = deg - k
            op = {(j, k): Fraction(1)}
            if deg % 2 == 0:
                even_ops.append((j, k, op))
            else:
                odd_ops.append((j, k, op))

    # Build A, Btilde, C on even_ops and odd_ops
    def make_blocks(ops):
        r = len(ops)
        A = [[None]*r for _ in range(r)]
        B = [[None]*r for _ in range(r)]
        C = [[None]*r for _ in range(r)]
        for a in range(r):
            oa = ops[a][2]
            oa_d = weyl_dag(oa)
            for b in range(a, r):
                ob = ops[b][2]
                ob_d = weyl_dag(ob)
                # Symmetrize via real part: (M_ab + M_ba)/2
                aa = weyl_add(weyl_mul(oa_d, ob), weyl_mul(ob_d, oa), Fraction(1))
                aa = {k: v / 2 for k, v in aa.items()}
                bb = weyl_add(weyl_mul(oa, ob_d), weyl_mul(ob, oa_d), Fraction(1))
                bb = {k: v / 2 for k, v in bb.items()}
                cc = weyl_add(weyl_mul(oa_d, weyl_comm(H, ob)), weyl_mul(ob_d, weyl_comm(H, oa)), Fraction(1))
                cc = {k: v * beta_val / 2 for k, v in cc.items()}
                A[a][b] = A[b][a] = aa
                B[a][b] = B[b][a] = bb
                C[a][b] = C[b][a] = cc
        return A, B, C

    Ae, Be, Ce = make_blocks(even_ops)
    Ao, Bo, Co = make_blocks(odd_ops)

    # Collect all even-parity moments appearing
    moms_set = set()
    moms_set.add((0, 0))
    for k in H:
        moms_set.add(k)
    for M in (Ae, Be, Ce, Ao, Bo, Co):
        for row in M:
            for poly in row:
                for k in poly:
                    if (k[0] + k[1]) % 2 == 0:
                        moms_set.add(k)

    # Generate all linear equalities (Hermiticity + stationarity <[H, O]> = 0)
    # whose support stays inside moms_set
    eqs = []
    # 1) Normalization: <(0,0)> = 1
    eqs.append(({(0, 0): Fraction(1)}, Fraction(1)))

    max_deg = max(j + k for (j, k) in moms_set)
    # 2) Hermiticity: <O - O^dag> = 0
    for (j, k) in sorted(moms_set):
        diff = weyl_add({(j, k): Fraction(1)}, weyl_dag({(j, k): Fraction(1)}), Fraction(-1))
        if diff and all(m in moms_set for m in diff):
            eqs.append((diff, Fraction(0)))

    # 3) Stationarity: <[H, X^j Q^k]> = 0 for all even-degree monomials up to max_deg
    for deg in range(2, max_deg + 1, 2):
        for k in range(deg + 1):
            j = deg - k
            cm = weyl_comm(H, {(j, k): Fraction(1)})
            # Filter out odd-parity terms (identically 0)
            cm = {m: v for m, v in cm.items() if (m[0] + m[1]) % 2 == 0 and v != 0}
            if cm and all(m in moms_set for m in cm):
                eqs.append((cm, Fraction(0)))

    # Exact rational RREF to express all moments in terms of free variables
    mom_list = sorted(moms_set, key=lambda t: (t[0] + t[1], t[1]))
    mom_idx = {m: i for i, m in enumerate(mom_list)}
    n_moms = len(mom_list)

    # Build augmented matrix [M | rhs]
    rows = []
    for expr, rhs in eqs:
        row = [Fraction(0)] * (n_moms + 1)
        for m, v in expr.items():
            row[mom_idx[m]] = v
        row[n_moms] = rhs
        rows.append(row)

    pivots = []
    r_idx = 0
    for col in range(n_moms):
        piv = None
        for i in range(r_idx, len(rows)):
            if rows[i][col] != 0:
                piv = i
                break
        if piv is None:
            continue
        rows[r_idx], rows[piv] = rows[piv], rows[r_idx]
        pv = rows[r_idx][col]
        rows[r_idx] = [v / pv for v in rows[r_idx]]
        for i in range(len(rows)):
            if i != r_idx and rows[i][col] != 0:
                f = rows[i][col]
                rows[i] = [rows[i][c] - f * rows[r_idx][c] for c in range(n_moms + 1)]
        pivots.append((r_idx, col))
        r_idx += 1

    pivot_cols = {c: r for r, c in pivots}
    free_cols = [c for c in range(n_moms) if c not in pivot_cols]
    n_var = len(free_cols)
    free_map = {c: idx for idx, c in enumerate(free_cols)}

    # Each moment m_i = const[i] + sum_j coeff[i][j] * x_j
    m_const = [Fraction(0)] * n_moms
    m_coeff = [{} for _ in range(n_moms)]
    for c in range(n_moms):
        if c in free_map:
            m_coeff[c][free_map[c]] = Fraction(1)
        else:
            r = pivot_cols[c]
            m_const[c] = rows[r][n_moms]
            for fc in free_cols:
                if rows[r][fc] != 0:
                    m_coeff[c][free_map[fc]] = -rows[r][fc]

    def eval_poly(poly):
        c0 = Fraction(0)
        lin = defaultdict(Fraction)
        for m, v in poly.items():
            if (m[0] + m[1]) % 2 != 0:
                continue
            mi = mom_idx[m]
            c0 += v * m_const[mi]
            for j, cv in m_coeff[mi].items():
                lin[j] += v * cv
        return c0, {j: v for j, v in lin.items() if v != 0}

    # Objective: <H> = obj_const + q^T x
    obj_const, obj_lin = eval_poly(H)
    q = [obj_lin.get(j, Fraction(0)) for j in range(n_var)]

    # Cones:
    # 1) PSD on full even_ops (order r_e) and odd_ops (order r_o)
    # 2) ORE on even_ops[1:] (dropping identity, order r_e - 1) and odd_ops (order r_o)
    # Note: A x + s = b => s = b - A x. So to set s = c0 + lin^T x, put b = c0, A = -lin!
    re = len(even_ops)
    ro = len(odd_ops)
    ore_blocks = [
        ([row[1:] for row in Ce[1:]], [row[1:] for row in Ae[1:]], [row[1:] for row in Be[1:]]),
        (Co, Ao, Bo),
    ]
    psd_blocks = [Ae, Ao]

    return {
        "L": L, "d": d, "n_var": n_var, "n_moms": n_moms,
        "obj_const": obj_const, "q": q,
        "psd_blocks": psd_blocks, "ore_blocks": ore_blocks,
        "eval_poly": eval_poly,
        "r_e": re, "r_o": ro,
    }

def solve_qics(prob, sense=+1, tol=1e-8, max_iter=200):
    import qics
    n_var = prob['n_var']
    eval_poly = prob["eval_poly"]
    q_vec = np.array([float(v) * sense for v in prob["q"]], dtype=np.float64)

    cones = []
    rows_i, cols_j, vals_v = [], [], []
    h_list = []
    row_off = 0

    def add_sym_mat(M, r):
        nonlocal row_off
        # QICS uses full column-major r*r vectorization (Fortran order) for symmetric matrices
        for col in range(r):
            for row in range(r):
                c0, lin = eval_poly(M[row][col])
                h_list.append(float(c0))
                for var_j, coeff in lin.items():
                    rows_i.append(row_off)
                    cols_j.append(var_j)
                    vals_v.append(-float(coeff))
                row_off += 1

    for M in prob["psd_blocks"]:
        r = len(M)
        cones.append(qics.cones.PosSemidefinite(r))
        add_sym_mat(M, r)

    for (C, A, B) in prob["ore_blocks"]:
        r = len(A)
        cones.append(qics.cones.OpPerspecEpi(r, "log"))
        add_sym_mat(C, r)
        add_sym_mat(A, r)
        add_sym_mat(B, r)

    G = sp.csc_matrix((vals_v, (rows_i, cols_j)), shape=(row_off, n_var), dtype=np.float64)
    h = np.array(h_list, dtype=np.float64).reshape(-1, 1)
    c = q_vec.reshape(-1, 1)

    t0 = time.monotonic()
    model = qics.Model(c=c, G=G, h=h, cones=cones)
    solver = qics.Solver(model, tol_feas=tol, tol_gap=tol, max_iter=max_iter, verbose=0)
    info = solver.solve()
    dt = time.monotonic() - t0
    obj = sense * (float(info["p_obj"]) + sense * float(prob['obj_const']))
    return {
        "status": info["sol_status"],
        "iters": info["num_iter"],
        "solve_s": dt,
        "obj": obj,
        "p_obj": float(info["p_obj"]),
        "d_obj": float(info["d_obj"]),
    }

def write_sdpx_json(prob, path, sense=+1, mpfr_strings=False):
    from decimal import Decimal, getcontext
    getcontext().prec = 90
    n_var = prob['n_var']
    eval_poly = prob["eval_poly"]
    sqrt2_f = math.sqrt(2.0)
    sqrt2_d = Decimal(2).sqrt()

    def fmt(frac_val, mult_sqrt2=False):
        if not mpfr_strings:
            return float(frac_val) * (sqrt2_f if mult_sqrt2 else 1.0)
        d = Decimal(frac_val.numerator) / Decimal(frac_val.denominator)
        if mult_sqrt2:
            d *= sqrt2_d
        return format(d, "e")

    q_vec = [fmt(v * sense, False) for v in prob["q"]]
    cones = []
    col_entries = [[] for _ in range(n_var)]
    b_list = []
    row_off = 0

    def add_svec_mat(M, r):
        nonlocal row_off
        for col in range(r):
            for row in range(col + 1):
                off = (row != col)
                c0, lin = eval_poly(M[row][col])
                b_list.append(fmt(c0, off))
                for var_j, coeff in lin.items():
                    col_entries[var_j].append((row_off, fmt(-coeff, off)))
                row_off += 1

    for M in prob["psd_blocks"]:
        r = len(M)
        cones.append({"PSDTriangleConeT": r})
        add_svec_mat(M, r)

    for (C, A, B) in prob["ore_blocks"]:
        r = len(A)
        cones.append({"OpRelEntropyConeT": r})
        add_svec_mat(C, r)
        add_svec_mat(A, r)
        add_svec_mat(B, r)

    colptr = [0]
    rowval = []
    nzval = []
    for j in range(n_var):
        for r_i, val in col_entries[j]:
            rowval.append(r_i)
            nzval.append(val)
        colptr.append(len(rowval))

    data = {
        "P": {"m": n_var, "n": n_var, "colptr": [0]*(n_var+1), "rowval": [], "nzval": []},
        "q": q_vec,
        "A": {"m": row_off, "n": n_var, "colptr": colptr, "rowval": rowval, "nzval": nzval},
        "b": b_list,
        "cones": cones,
    }
    with open(path, "w") as f:
        json.dump(data, f)
    return row_off

def run_sdpx(sdpx_bin, json_path, prec, threads, obj_const, sense=+1, tol=1e-8):
    out_json = json_path + f".p{prec}.out.json"
    rss_file = json_path + f".p{prec}.rss"
    set_json = json_path + f".p{prec}.settings.json"
    with open(set_json, "w") as sf:
        tv = f"{tol:.0e}" if prec > 53 else tol; json.dump({"tol_gap_rel": tv, "tol_gap_abs": tv, "tol_feas": tv, "max_iter": 200}, sf)
    cmd = [
        "/usr/bin/time", "-f", "%M", "-o", rss_file,
        sdpx_bin, json_path,
        "--precision", str(prec),
        "--threads", str(threads),
        "--settings", set_json,
        "--quiet",
        "--output", out_json,
    ]
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.monotonic() - t0
    rss_kb = 0
    if os.path.exists(rss_file):
        lines = open(rss_file).read().strip().splitlines()
        if lines:
            rss_kb = int(lines[-1])
    res = {"exit": r.returncode, "wall_s": dt, "rss_mib": rss_kb / 1024.0}
    if os.path.exists(out_json):
        j = json.loads(open(out_json).read())
        res['status'] = j.get("status", "?")
        res['iters'] = j.get("iterations", -1)
        res['solve_s'] = j.get("native_seconds", j.get("solve_time", dt))
        p_obj = float(j.get("objective", j.get("primal_objective", 0.0)))
        res['obj'] = sense * (p_obj + sense * float(obj_const))
    else:
        res["stderr"] = r.stderr[-300:]
    return res

if __name__ == "__main__":
    sdpx_bin = sys.argv[1]
    work_dir = sys.argv[2]
    threads = int(sys.argv[3])
    os.makedirs(work_dir, exist_ok=True)

    # Exact energy of H = p^2 + x^2 + x^4 at beta = 1.0 (harmonic basis N=80)
    N = 80
    n_idx = np.arange(N)
    x_mat = np.zeros((N, N))
    p_mat = np.zeros((N, N), dtype=np.complex128)
    for k in range(N - 1):
        val = math.sqrt((k + 1) / 2.0)
        x_mat[k, k+1] = x_mat[k+1, k] = val
        p_mat[k, k+1] = -1j * val
        p_mat[k+1, k] = 1j * val
    H_mat = (p_mat @ p_mat).real + x_mat @ x_mat + np.linalg.matrix_power(x_mat, 4)
    evals = np.linalg.eigvalsh(H_mat)[:40]
    w = np.exp(-1.0 * (evals - evals[0]))
    E_exact = float(np.sum(evals * w) / np.sum(w))
    print(f"EXACT_ENERGY (beta=1.0, g=1.0) = {E_exact:.12f}", flush=True)

    for L in [4, 8, 12, 16]:
        t_gen = time.monotonic()
        prob = build_thermal_problem(L, beta_val=Fraction(1), g_val=Fraction(1))
        gen_s = time.monotonic() - t_gen
        ore_orders = [len(b[1]) for b in prob["ore_blocks"]]
        psd_orders = [len(b) for b in prob["psd_blocks"]]
        print(f"\n=== L={L} (d={L//2}) | n_var={prob['n_var']} | PSD={psd_orders} | ORE={ore_orders} | gen={gen_s:.2f}s ===", flush=True)

        # Lower & upper bounds
        for sense, sname in [(+1, "min"), (-1, "max")]:
            # QICS (Float64)
            try:
                qres = solve_qics(prob, sense=sense, tol=1e-8, max_iter=200)
                print(f"  [QICS f64 {sname}] status={qres['status']} iters={qres['iters']} time={qres['solve_s']:.3f}s E={qres['obj']:.10f}", flush=True)
            except Exception as e:
                print(f"  [QICS f64 {sname}] ERROR: {e}", flush=True)

            # SDPX.rs
            precs = [53] if L <= 8 else ([53, 128] if L == 12 else [53, 128, 256])
            for prec in precs:
                jpath = os.path.join(work_dir, f"thermal_L{L}_{sname}_p{prec}.json")
                write_sdpx_json(prob, jpath, sense=sense, mpfr_strings=(prec > 53))
                tol = 1e-8 if prec == 53 else 1e-16
                sres = run_sdpx(sdpx_bin, jpath, prec, threads, prob['obj_const'], sense=sense, tol=tol)
                print(f"  [SDPX p{prec} {sname}] {sres}", flush=True)
