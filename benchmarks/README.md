# Physics benchmarks

See the [paper benchmark guide](PAPER.md) for the specific experiments in
Sections 4.2–4.6. The examples below demonstrate the general interface.
Some paper runs use different model constraints or a separate timing harness.

All six families use [bench.py](bench.py). Build from the repository root
with Python 3.10+, `mpmath`, Rust, the locked crates and a C++17 compiler.
The S-matrix generator links the MPFR and GMP archives built by Cargo.
Linux also needs OpenMP. On macOS pass `--omp-root PATH` for parallel
generation. Solver thread selection is independent.

```sh
python3 benchmarks/build.py
python3 benchmarks/bench.py lp_eft --dim 5 --degree 8 --precision 128
python3 benchmarks/bench.py socp_smatrix4d --nmax 28 --lcut 12 --ngrid 300 --precision 256 --threads 32
python3 benchmarks/bench.py sdp_su2_lym --dim 4 --lambda 2 --beta 2 --bound upper --threads 16
python3 benchmarks/bench.py sdp_matrix_quartic --L 8 --mass 1 --lambda 1 --precision 256
python3 benchmarks/bench.py ore_thermal_mqm --L 9 --mass 1 --lambda 1 --beta 1 --precision 512
python3 benchmarks/bench.py pmp_ising3d --input ising.xml --threads 64 --precision 1024
```

Run `python3 benchmarks/bench.py --help` for the catalogue or `--list` for
the JSON version with the default precisions and available generator modes.

| Command | Problem | Observable | Main resolution controls |
|---|---|---|---|
| `lp_eft` | LP, smeared gravity | $g_2$ or $g_3$ | `--degree`, energy, spin and impact grids |
| `socp_smatrix4d` | SOCP, identical scalars | $-T(4/3,4/3,4/3)/(32\pi)$ | `--nmax`, `--lcut`, `--ngrid`, `--nq` |
| `sdp_su2_lym` | SDP, lattice SU(2) | plaquette | `--dim`, `--L` or `--lambda` |
| `sdp_matrix_quartic` | SDP, massive planar singlet | ground energy $E_0/N^2$ | `--L` |
| `ore_thermal_mqm` | ORE, ungauged massive planar Gibbs state | internal energy $E(\beta)/N^2$ | `--L`, `--beta` |
| `pmp_ising3d --generate-single` | PMP generation | stress tensor | `--lambda`, `--l-max`, `--k-max` |
| `pmp_ising3d --generate-mixed` | PMP generation | mixed-correlator feasibility | `--lambda`, scalar dimensions |
| `pmp_ising3d --input FILE` | fixed PMP | supplied objective | supplied truncation |
| `pmp_ising3d` | repeated PMP, Rust navigator | zero contour in $(\Delta_\sigma,\Delta_\epsilon)$ | `--lambda`, `--nav-tol` |

## Generate, solve and replay

```sh
python3 benchmarks/bench.py sdp_matrix_quartic --L 8 --bound upper --precision 256 \
  --export h.json --export h.sdpxb --solve --point solution.json --result run.json
python3 benchmarks/bench.py sdp_matrix_quartic --read h.sdpxb --threads 8
```

* Without `--export`, solve directly. With one or more exports, add `--solve`
  to solve the same in-memory problem. Keep the SHA-256 checked
  `FILE.bench.json` alongside each export to preserve the sign, objective
  offset and precision on replay. A bare conic file has only the solver's
  objective convention. Use `--read` for a saved problem and `--input` for a
  PMP (XML, JSON or a sampled directory).
* `--bound lower|upper` refers to the physical quantity. Most models support
  `--precision 53|128|256|512|1024`, `--threads N`, `--tol-feas`, `--tol-gap`,
  `--max-iter` and `--settings FILE`. Use `MODEL --help` for model defaults.
  For development, give both build and run `--profile fast`.
* The Python models stream coefficients once to the native Rust driver.
  The C++ generator streams binary rows, and the Rust PMP driver samples
  directly in memory. No problem file is needed for a solve.
* The driver prints a single `sdpx.benchmark.v1` JSON object. `value` and
  `dual_value` include the physical sign and all offsets. High-precision
  numbers are decimal strings. `gen_s` measures generation, `prep_s`
  solver construction, `solve_s` the solve and `audit_s` the external
  check. `total_s` includes orchestration. Piped generation can overlap
  loading. `peak_rss_bytes` is the largest observed process high-water
  mark, not a simultaneous process-tree measurement.
* A solve exits with 0 only for an accepted result, 2 for a failed numerical
  check and 1 for an execution error. Generation alone has null solve fields.
  `residuals` uses the **unequilibrated** original conic data. Both
  `||Ax+s-b||∞/(1+||b||∞)` and `||Aᵀz+q||∞/(1+||q||∞)` must pass, as
  must the objective gap and `|sᵀz|`. `AlmostSolved` is insufficient.
  A numerical audit is distinct from a rigorous bound in the continuum
  theory. Model-specific diagnostics are computed during direct solves.

## Smeared gravitational positivity

[gravity.py](lp_eft/gravity.py) uses the improved twice-subtracted kernel
of [Caron-Huot et al., eq. (3.8)](https://arxiv.org/pdf/2102.08951#page=14).
Set `--gravity` to $8\pi G_N$ and `--mass` to the gap $M$. The low-energy
polynomial is $8\pi G_N/p^2+2g_2+g_3p^2$. Bound $g_2$ from below at fixed
`--g3`, or use `--observable g3 --g2 VALUE` for either side.

For $D\ge5$ and $x=p/M$ the measure is
$x^{D-3}(1-x)^\beta q(x)\,dx$. The pole leaves the integrable weight
$x^{D-5}(1-x)^\beta$. The coefficients multiply shifted
$P_j^{(\beta,D-5)}(2x-1)$. Gauss–Jacobi quadrature uses guard bits and
checks polynomial moments against exact rationals. The smallest integer
$\beta>(D-1)/2$ is $\lceil D/2\rceil$. This makes the upper-endpoint
oscillation subleading to the first possible nonlocal term, proportional
to $-[(1-x)^\beta q(x)]'_{x=0}$.

The tail is constrained even if that derivative vanishes. In the first odd
$d\ge D-2$, integration by parts gives the exact radial transform times
a positive factor as $A+B\cos k+C\sin k$, $k=bM$. Bernstein coefficients
of $A\pm B\pm C$ certify the entire interval $0\le k_{\rm cut}/k\le1$.
In even transverse dimension the sufficient condition follows by restricting
a positive-definite radial kernel from one dimension higher. The report
separates the raw minimum, the size of any witness repair and the independently
renormalized rational witness. `--b-max` sets the junction, `--tail-splits`
subdivides the certificate. Finite masses, spins and finite impact parameters
are **sampled**. Refine `--mass-nodes`, `--jmax` and `--b-nodes` to check
sensitivity. The analytic tail alone leaves gaps in these grids.

In D = 5, `--refine 10` allows ten rounds of constraint generation.
The solver point retains its original residuals. A separate normalized
rational witness must pass the mass, even-spin and impact checks
(`checks.continuous_certified`) and agree with the numerical bound
within its gap limit (`checks.within_gap`). An exhausted budget without
that witness fails acceptance. Use `--cold-compare` to solve each
expanded problem independently as well.

## S-matrix and Wilson loops

* [S-matrix](socp_smatrix4d/smatrix_rho_bench.cpp) uses the original
  single-centre rho basis and partial-wave unitarity discs. The standalone C++ driver compares
  fresh solves, model reuse and centered warm starts via the C ABI. Use `--start-nmax 4 --nmax 6` to embed a
  smaller basis in the larger one. With `--refine 6 --grid-factor 3`,
  the solver adds violated discs and audits the full **finite** refined
  grid including threshold. This check does not cover the continuum.
  `--cold-compare` records independent solves for the expanded models.
  Large pre-assembled 512-bit dual S-matrix SOCP instances (`.sdpxb` with
  one equality row, a nonnegative cone, and tens to hundreds of thousands of
  `SOC3` epigraph cones coupled to dense shared columns) can be replayed
  directly in read-only mode via `python3 benchmarks/bench.py socp_smatrix4d
  --read MODEL.sdpxb --precision 512 --settings SETTINGS.json --threads 64`
  or via the `sdpx` CLI with `--checkpoint`/`--restart` for active-set cut
  continuation.
* [SU(2)](sdp_su2_lym/generate_su2_lym.py) supports `--L` and the recursive
  `--lambda` hierarchy of [Kazakov and Zheng](https://arxiv.org/abs/2404.16925)
  with $L_{\max}=8\Lambda$. Use `--dim 3` or `4`. Dimension 2 also
  reports $I_2(\beta)/I_1(\beta)$ for the infinite-lattice plaquette.
  The construction includes site, link and diagonal reflections, a
  hyperoctahedral little-group decomposition and path reversal at zero
  displacement. Loop and backtrack equations are eliminated over the
  rationals. Quaternion samples guide facial reduction. A rank decision
  alone cannot delete a direction. Full rows are reconstructed for
  `checks.sd_residual`. With `--mode all`, use e.g. `--gen-workers 8`
  to project independent endpoint and reflection sectors concurrently.
  The default is one process. Workers keep private projection workspaces,
  so size the pool for available memory. Blocks are merged in the original
  order before exact elimination. Solver parallelism uses `--threads`
  separately after generation.

## Massive two-matrix quantum mechanics

[The model and its sectors](MATRIX_MODEL.md) are shared by the ground-state
SDP and the thermal operator-relative-entropy (ORE) problem. Both optimize
**internal energy per $N^2$**. Use `--mass` for $m>0$, `--lambda` for
$g_{\rm YM}^2N\ge0$, and `--L` for weighted degree. The ground state obeys
Gauss's law. The thermal trace is ungauged, with `--beta` the inverse
temperature. `checks` includes the kinetic term, extent, commutator term
and virial residual. At zero coupling the two exact answers are $m$ and
$m\coth(\beta m/2)$. Larger ORE blocks automatically use the solver's
matrix-free path. Inspect `matrix_free_ore` in the report.

Add `--certify` on a direct solve for an outward energy bound. Read
`certificate.energy` after checking `accepted`. The extra time is reported
as `cert_s`. The replay command rebuilds the rational pencils and verifies
the saved dual weights independently of the numerical solution.

```sh
python3 benchmarks/bench.py ore_thermal_mqm --L 8 --mass 1 --lambda 1 --beta 1 \
  --precision 256 --bound upper --certify --result energy.json
python3 benchmarks/matrix_certificate.py energy.json
```

## Single-correlator Ising PMP

Generate the squared stress-tensor OPE coefficient bound for four identical
scalars in three dimensions. The first argument after `pmp_ising3d` selects
the generator. It writes one scalar polynomial vector per even spin.
Use a `.json` extension to retain the stress-tensor normalization at
$(\Delta,\ell)=(3,2)$ or `.xml` to eliminate it in the generator and include
the sampling grid, weights and polynomial basis. Use the same file for both
solvers.

```sh
python3 benchmarks/bench.py pmp_ising3d --generate-single --lambda 27 --l-max 50 \
  --k-max 60 --delta-sigma 0.5181489 --scalar-gap 1.412625 \
  --precision 1216 --threads 64 --output single27.xml
target/release/sdpx-pmp2sdp --input single27.xml --output single27_sdp --precision 1024 --threads 64
```

Use `--lambda 35 --l-max 70` for the larger case. The cutoff includes all
odd-$m$ derivatives with $m+2n\leq\Lambda$ and both endpoints of
$\ell=0,2,\ldots,\ell_{\max}$. Generation supports 768, 1024 or 1216 bits.
Conversion at a higher precision preserves the accuracy of the supplied
coefficients. To isolate a change in the spin set, generate once with the
largest cutoff and take prefixes of `PositiveMatrixWithPrefactorArray`.
The radial recursion itself uses the maximum spin to size its intermediate
tables. The JSON retains the damped rational prefactors and lets the
converter choose a sampling rule. Legacy XML can specify a different grid.

## Mixed Ising PMP with a free OPE ratio

The mixed-correlator generator uses a zero objective, identity normalization
and a scalar gap of 3 in both parity sectors. It leaves the ratio
$\lambda_{\epsilon\epsilon\epsilon}/\lambda_{\sigma\sigma\epsilon}$ free.
The isolated even and odd contributions enter a single $2\times2$ matrix
with their respective $(4\rho)^\Delta$ prefactors. The navigator uses the
same matrix positivity condition.

```sh
python3 benchmarks/bench.py pmp_ising3d --generate-mixed --lambda 27 --precision 1216 \
  --delta-sigma 0.5181489 --delta-epsilon 1.412625 \
  --threads 64 --output mixed27.xml
target/release/sdpx-pmp2sdp --input mixed27.xml --output mixed27_sdp --precision 1024 --threads 64
```

The 1216-bit generator uses $k_{\max}=40$ and spins 0 through 64,
followed by 67, 68, 71, 72, 75, 76, 79, 80, 83, 84, 87 and 88.
At $\Lambda=27$ there are 525 components and 117 blocks, comprising 39
matrix continua, 77 scalar continua and one isolated matrix.
Use `--lambda 11` for a small input with spins 0 through 8, or
`--lambda 35` for a larger derivative set. XML includes the normalization
elimination, sample points, positive weights and bilinear basis. Generation
and solve precision are independent. Give the same XML to each converter.

## Ising navigator

Omit `--input` to run the [Rust navigator](pmp_ising3d/ising3d_navigator_rs/)
or call `target/release/ising3d_navigator` directly. Use `--nav-help` for
the full CLI. Each saved point is a sampled conic problem.

```sh
python3 benchmarks/bench.py pmp_ising3d --lambda 11 --mode point --precision 512 --export one.sdpxb --solve
python3 benchmarks/bench.py pmp_ising3d --lambda 11 --check-optimum --threads 16 --result gradient.json
python3 benchmarks/bench.py pmp_ising3d --lambda 19 --precision 512 --threads 64 --certify --result island.json
```

The cutoff is inclusive, $m+2n\le\Lambda$, with $\Lambda=11,19,27$.
A typed sampling grid feeds a reusable solver. The envelope derivative
holds the physical functional fixed and differentiates the crossing vector
and normalization together. See [Navigator Function for the Conformal
Bootstrap](https://arxiv.org/abs/2104.09518). The optional 1D Chebyshev
cache for $g_2,g_3$ depends only on $\Delta_\epsilon-\Delta_\sigma$.
Use `--cheb-nodes 0` for a direct baseline. `--cruise-precision 256` and
looser search tolerances apply only to predictions. Boundary acceptance
uses direct recursion, target precision and the original-coordinate audit.
`--certify` adds opposite-sign checks on both normal offsets. The
certificates apply to the truncated bootstrap, not the infinite CFT.
`--replay island.json` holds the coordinates fixed for an A/B timing.

## Checks

```sh
python3 benchmarks/test_models.py
python3 benchmarks/sdp_su2_lym/test_generate_su2_lym.py
python3 benchmarks/test_e2e.py --navigator
cargo test --workspace --locked --offline --profile fast
```
