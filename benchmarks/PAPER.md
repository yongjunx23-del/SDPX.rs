# Paper benchmarks

Use this guide for Sections 4.2–4.6 and Appendix B. The [benchmark manual](README.md)
describes the general model interfaces and small examples.

The CPU solver used for these measurements is
[`8a03552`](https://github.com/yongjunx23-del/SDPX.rs/commit/8a03552485dbb81254c6ed0f6e0ef2038e2c0d54).
This checkout includes parallel lattice generation, the S-matrix scan
and the free-OPE Ising XML writer. The example for Table 7 and Figure 7
illustrates the measurement protocol with a different input. Figure 8 uses
the original free-OPE replay coordinates. Later commits on this branch further
optimized the solver and arithmetic kernels beyond `8a03552`; save
`git rev-parse HEAD` with any new results.

| Experiment | Paper | Physical cores | SDPX working precision (bits) | Reference |
|---|---|---:|---|---|
| [Gravitational EFT](#gravitational-eft) | Table 2, Figure 4 | 1 | 53 | MOSEK 11.2.2 |
| [Scalar scattering](#scalar-scattering) | Table 3, Figures 5–6 | 64 | 128, 256, 512 | scone 0.2.0, auto |
| [Ground state](#ground-state) | Table 4 | 32 | 512 | SDPA-OMP, GMP build |
| [Thermal state](#thermal-state) | Table 5 | 32 | 53, 128, 256, 512 | QICS 1.1.3 at 53 bits |
| [Wilson loops](#wilson-loops) | Table 6 | 64 | 53 | MOSEK 11.2.2 |
| [Mixed Ising feasibility](#mixed-ising-feasibility) | Table 7, Figure 7 (protocol only) | 8–128 | 128–1024 | SDPB |
| [Ising island](#ising-island) | Figure 8 | 64 | 512 | Independent cold solves |

## Build and measure

Run from the repository root. Use the [native dependencies](../README.md#build)
and [benchmark prerequisites](README.md). The examples assume a default
`target/` directory and a fresh output directory for each trial. The release
build with `all-precisions` enables the intermediate widths in Table 7.

```sh
cargo fetch --locked
python3 benchmarks/build.py
cargo build --locked --offline --release -p sdpx-solver --bin sdpx --features all-precisions
cargo build --locked --offline --release -p sdpx-pmp --bin sdpx-pmp2sdp --features all-precisions
python3 benchmarks/bench.py --list
```

The measurements used one node with two 64-core AMD EPYC 7742 processors.
Bind workers to distinct physical cores and avoid nested BLAS thread pools.
For the SDPX runs set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
Record CPU binding, compiler, solver versions, input digest and actual precision.
The commands below run SDPX or generate common inputs. Reference solvers,
licenses, scheduler scripts and the independent comparison harnesses are
external. The EFT and common thermal comparisons below give their protocols.

Use `solve_s` for native solve time and record `gen_s`, `prep_s` and `audit_s`
separately. The driver measures `total_s` directly because loading and generation
can overlap. Report status, iterations, objectives and residuals alongside timings.
Apply the requested feasibility, gap and complementarity checks in the original
coordinates. An `AlmostSolved` status alone does not qualify. For exported
problems, retain the companion `.bench.json` file with the objective convention
and SHA-256 digest. A process high-water mark and a peak sampled across MPI
ranks measure different quantities. The Ising precision sweep uses the latter.

## Gravitational EFT

Table 2 minimizes $7.5x_0$ and reports its negative as the lower bound on $g_2$.
Use $D=5$, $M=8\pi G_N=1$ and the nine coefficients of
$30r^2(1-r)^3\sum_{j=0}^8 x_j P_j^{(3,0)}(2r-1)$, with $r=p/M$.
The two equality rows impose $2\alpha[1]=1$ and $\alpha[p^2]=0$.
The latter removes the unknown $g_3$. The general [EFT driver](lp_eft/gravity.py)
fixes `--g3` when bounding $g_2$, so its default output is a different LP.

For each mass node $M^2/m_i^2=\cos^2(i\pi/(2N_m))$, $0\le i<N_m$,
include even spins 2 through 24. Add one spin-zero row, 81 uniformly spaced
impact parameters $0\le bM\le28$ and 79 tail inequalities. Generate the
densest grid once using 84 quadrature nodes and binary128 arithmetic.
Normalize finite rows by their largest absolute coefficient, round to binary64
and take every eighth, fourth, second or first mass node.

| Mass nodes | Inequalities | SDPX / MOSEK solve time (s) | Peak RSS (MiB) in the same order |
|---:|---:|---:|---:|
| 6,144 | 73,889 | 0.665 / 0.621 | 117.0 / 197.6 |
| 12,288 | 147,617 | 1.638 / 2.458 | 225.5 / 324.0 |
| 24,576 | 295,073 | 3.731 / 4.809 | 409.9 / 678.1 |
| 49,152 | 589,985 | 7.119 / 12.438 | 805.9 / 1,258.7 |

Pass identical arrays to the C interfaces. Use condensed KKT for SDPX,
interior point with basis identification off for MOSEK, 200 iterations and
an external tolerance of $10^{-8}$. For $N$ inequalities the SDPX internal
gap tolerance is $10^{-8}/[4(1+N)]$. Warm up each solver once, then take
the median of six pairs with each solver first three times. Time `sdpx_solve`
and `MSK_optimizetrm`. Peak RSS covers the process including input and solution.

For Figure 4 start with 73,889 inequalities. Bracket stationary points of
the double-scaling response over 2,560 subintervals of $[0,28]$. Append rows
with normalized slack below $-10^{-8}$, in the recorded order at
$bM\simeq20.03781073$ and $20.01164863$. Replay each expanded LP cold and
with `sdpx_warm_start_from`. Include the shared first solve and exclude the
search. Cumulative solve time was 2.083 s cold and 1.269 s warm. Including
preparation and transfer gives 2.276 s and 1.522 s.

## Scalar scattering

Figure 5 illustrates the conformal map. Table 3 uses the original monomial
basis at 300 energies. Set $N_{\max}$ to 20, 28, 36, 44, 52 and 60 with
$L_{\rm cut}=N_{\max}/4+5$. The second row and Figure 6 use

```sh
rho=target/release/smatrix_rho_bench
"$rho" --nmax 28 --lcut 12 --ngrid 300 --guard-prec 768 --threads 64 --prec 256
"$rho" --nmax 28 --lcut 12 --ngrid 300 --guard-prec 768 --threads 64 --prec 256 \
  --warm-scan 1 --scan-angles 6 --scan-step 3 --scan-gamma 10
```

Take one run per configuration. The 128-, 256- and 512-bit feasibility
thresholds are $10^{-16}$, $10^{-35}$ and $10^{-45}$. Check gap and
complementarity at $10^{-12}$ and audit the original unitarity discs at
768 bits. The 128-bit series stops after a numerical failure at $N_{\max}=36$.
Both higher precisions converged at all six sizes.

To export the same amplitude coefficients for scone use the first command
with `--precs 0 --dump-raw raw.cone` in place of `--prec 256`. Run
`scone --cone raw.cone --out out --threads 64 --prec 512 --gap 4.999e-13`
with a fresh `out` directory. Leave its working precision on auto. Verify
$U-L\le10^{-12}\max(1,\min(|L|,|U|))$. Compare the internal solve timers
after input preparation and before independent checks. The SDPX memory
measurement includes the high-precision data.

Figure 6 keeps the 3,900 discs fixed. Sum the time to prepare, update,
transfer and solve for six objectives, including the first cold solve.
The cumulative times were 43.86 s cold and 34.23 s with model reuse and
a centered warm start. Exclude the model-reuse-only control from those totals.

## Ground state

For the [interacting two-matrix model](MATRIX_MODEL.md), repeat for
$L=8,9,10,11,12$ and both `--bound lower` and `--bound upper`.

```sh
python3 benchmarks/bench.py sdp_matrix_quartic --mass 1 --lambda 1 --L 8 \
  --precision 512 --threads 32 --bound lower --tol-feas 1e-12 --tol-gap 1e-12
```

Convert the same reduced triangles to sparse SDPA data. Set `epsilonStar`
and `epsilonDash` to $10^{-13}$ and check both solvers at $10^{-12}$.
Sum the two endpoint solve times, using the main loop for SDPA-OMP.
Run `--certify` separately for the outward rational bounds. At $L=12$ the
135-variable problem gives $1.1720977131\le E_0/N^2\le1.1721009558$.

## Thermal state

Use the ungauged Gibbs trace at $m=\lambda=\beta=1$. The two panels of
Table 5 have distinct formulations. At $L=7$ the comparison has 13
variables and the native formulation has 10.

* **Table 5(a)** uses a common symmetry-reduced PSD/ORE model at 53 bits.
  Expand the packed triangles isometrically for QICS. Restore the original
  row scaling for the independent audit. Request $10^{-9}$ internally in QICS
  and check both solvers at $10^{-8}$. Time only the solve calls. Discard
  one warm-up and report the median of three trials per endpoint, alternating
  order. Report a pair only when both solvers pass. At $L=6,7$ only the lower
  endpoint passed for both. Neither produced a complete interval at $L=8$.
* **Table 5(b)** projects out common recession directions and uses operator
  relative entropy limit (ORL) blocks. The largest ordinary ORE block has
  order 15. All reported runs have `matrix_free_ore=false`.
  Repeat the following command at $L=7,\ldots,11$ for
  both endpoints at 128, 256 and 512 bits. Keep the default 0.95 step
  fraction, 0.2 centering floor and disabled fixed-$\tau$ phase.

```sh
python3 benchmarks/bench.py ore_thermal_mqm --mass 1 --lambda 1 --beta 1 --L 7 \
  --precision 256 --threads 32 --bound upper --tol-feas 1e-24 --tol-gap 1e-18
```

Four of ten endpoints passed at 128 bits. All ten passed at each higher
precision. Sum the lower and upper solve times at each size. The $L=11$
numerical interval was $[2.075325662,2.101951176]$. These endpoints have
numerical residual checks only.

## Wilson loops

Use the lower plaquette bound in three-dimensional SU(2) at $\beta=2$.
Use all endpoint sectors, including reflected sectors, with symmetry
decomposition and exact elimination. The generation pool is independent
of the solve thread count. Adjust it to fit available memory.

```sh
printf '%s\n' '{"max_step_fraction":0.99,"kkt_form":"condensed"}' > lattice.json
python3 benchmarks/bench.py sdp_su2_lym --dim 3 --L 12 --mode all --beta 2 \
  --bound lower --gen-workers 8 --threads 64 --precision 53 \
  --settings lattice.json --tol-feas 1e-7 --tol-gap 1e-7
```

Repeat with `--L 14`. Check reconstructed loop equations. The lower
bounds were 0.3828067 and 0.3843988. At $L=14$ the successful MOSEK rerun
used a 220 GiB resident-memory limit. The separate $L=16$ memory test had
427,669 variables and 14,676,314 scalar rows. Neither solver completed
under the 236 GiB per-process virtual address-space limit. Table 6 gives
dimensions only for that case.

## Mixed Ising feasibility

The public XML generator leaves the OPE ratio free, as in the navigator.
It retains a full $2\times2$ matrix for the isolated pair. At $\Lambda=27$
the resulting 117 blocks comprise 40 matrix blocks and 77 scalar blocks.
The functional has 525 components before normalization and 524 free
coefficients after elimination. Check for `isolated_dim=2` and `k_max=40`.

**Scope of the comparison.** The following example uses the precision
and scaling protocol of Table 7 and Figure 7. Those measurements used
$\Delta_\epsilon=1.415$ and a fixed OPE ratio of $1.456889$. The command
below uses $\Delta_\epsilon=1.412625$ and a free ratio. The exclusion result,
minimum successful precisions and timings need not carry over to this input.
Use the same generated XML for both solvers and record its digest.

```sh
python3 benchmarks/bench.py pmp_ising3d --generate-mixed --lambda 27 \
  --precision 1216 --threads 64 --delta-sigma 0.5181489 --delta-epsilon 1.412625 \
  --output mixed27.xml
sha256sum mixed27.xml
```

The XML writer requires a new output path. To generate a smaller problem
use `--lambda 11` with a separate file name.
For a 512-bit trial on 64 cores run

```sh
cat > mixed27-settings.json <<'JSON'
{"max_iter":500,"time_limit":5400,"tol_feas":"1e-30","tol_gap_abs":"1e-30",
 "tol_gap_rel":"1e-30","find_dual_feasible":false,"verbose":true}
JSON
target/release/sdpx-pmp2sdp --input mixed27.xml --output mixed27_sdp --precision 512 --threads 64
target/release/sdpx mixed27_sdp --precision 512 --threads 64 \
  --settings mixed27-settings.json --output point.json
```

For SDPB (measured build `67ebd53-dirty`), use its own `pmp2sdp` and one
MPI rank per physical core. Keep each converter's default treatment of
the bilinear basis. At the same precision and core count the reference
commands are

```sh
mpirun --bind-to core -np 64 pmp2sdp --precision 512 --outputFormat=json \
  -i mixed27.xml -o sdpb_sdp
mpirun --bind-to core -np 64 sdpb -s sdpb_sdp -o sdpb_out --checkpointDir ck \
  --noFinalCheckpoint --writeSolution=x,y,X,Y --precision 512 --maxIterations 500 \
  --maxRuntime 5400 --maxSharedMemory 64G --dualityGapThreshold 1e-30 \
  --primalErrorThreshold 1e-30 --dualErrorThreshold 1e-30
```

* **Table 7 and Figure 7(a,b).** On 64 cores use 128 through 768 bits
  in steps of 64, then 1024 bits. Determine the first successful precision
  independently for each solver. Record a factorization failure even when
  the gap alone meets the target. Compare timings only for matching outcomes.
* **Figure 7(c,d).** Hold 1024 bits fixed. Run 8, 16, 32, 64 and 128
  physical cores. Set both time limits to $5400\max(1,64/p)$ seconds
  for $p$ cores. Use $T(8)/T(p)$ for speedup and $8T(8)/(pT(p))$ for
  efficiency, with a separate eight-core baseline for each solver.

Time conversion separately. The solve wall time includes sampled input,
solution output and periodic checkpoints. Sample the sum of process-tree
RSS once per second and take the maximum over the solve interval. Shared pages may
be counted more than once.

## Ising island

Figure 8 uses a **free OPE ratio** at $\Lambda=19$.
The [32 recorded coordinates](pmp_ising3d/coords32.json) include
eight BFGS evaluations, six evaluations along the initial ray and eighteen
along the contour. Replay the same coordinates to remove trajectory changes
from the comparison.

```sh
python3 benchmarks/bench.py pmp_ising3d --lambda 19 --precision 512 --threads 64 \
  --tol-feas 1e-26 --tol-gap 1e-16 --no-cascade --cheb-nodes 0 \
  --replay benchmarks/pmp_ising3d/coords32.json --max-steps 32 --result warm.json
```

Reuse the first cold evaluation for both totals. Start a fresh process
at each of the remaining 31 points.

```sh
python3 - <<'PYTHON'
import json
import subprocess
import sys
from pathlib import Path

data = json.loads(Path("benchmarks/pmp_ising3d/coords32.json").read_text())
assert data["lambda"] == 19 and len(data["history"]) == 32
out = Path("cold-replays")
out.mkdir()
for i, point in enumerate(data["history"][1:], 1):
    src = out / f"point-{i}.json"
    src.write_text(json.dumps({"lambda": 19, "history": [point]}))
    subprocess.run([
        sys.executable, "benchmarks/bench.py", "pmp_ising3d", "--lambda", "19",
        "--precision", "512", "--threads", "64", "--tol-feas", "1e-26",
        "--tol-gap", "1e-16", "--no-cascade", "--cheb-nodes", "0",
        "--replay", str(src), "--max-steps", "1", "--result", str(out / f"cold-{i}.json"),
    ], check=True)
PYTHON
```

For each accepted history entry compare `dual_objective`, and sum `solve_s`
once per entry. This field already includes all solver attempts.
Both sequences use the same external acceptance checks. The driver uses a tighter
internal gap tolerance for cold starts. Include every attempt, including
the eight cold retries. The largest absolute difference in the navigator
values was about $6.17\times10^{-17}$.

The 32-point solve totals were 72.40 min cold and 29.01 min warm. Excluding
the common first solve gives a factor of 2.60. Restricting that comparison
to the 23 points where both succeeded on their first attempt gives 2.05.
These totals exclude conformal block generation, setup, updates, gradient
evaluation and the independent checks.
