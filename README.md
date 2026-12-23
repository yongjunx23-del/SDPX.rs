# SDPX.rs

**A high-precision conic solver in Rust for the numerical bootstrap.**

SDPX.rs computes bounds on physical observables and searches for exclusion functionals.
The same primal–dual interior-point solver runs in double precision or with MPFR.
You can change the objective, add constraints or update a sampled problem and reuse
an interior iterate from the previous solve.

[Build](#build) · [Python example](#change-the-objective-in-python) · [PMP workflow](#polynomial-matrix-programs) · [Benchmarks](#paper-benchmarks) · [Architecture](docs/ARCHITECTURE.md)

![Bootstrap constraints and their conic formulations. Smeared EFT bounds use linear inequalities, unitarity discs use Lorentz cones, moment matrices and polynomial matrix programs use PSD blocks, and thermal bounds use operator relative entropy cones.](docs/conic_hierarchy.png)

## Build

From the repository root, use Rust 1.85 or later, a C toolchain for GMP and MPFR,
and BLAS/LAPACK. The default providers are Accelerate on macOS and OpenBLAS on Linux.
See [build options](docs/ARCHITECTURE.md#build-features) for alternative linkage.

```sh
cargo build --locked --release -p sdpx-solver -p sdpx-pmp -p sdpx-ffi
export PATH="$PWD/target/release:$PATH"
cargo run --locked --release -p sdpx-solver --example socp
```

The build produces `sdpx`, `sdpx-pmp2sdp`, and the shared library `libsdpx`
used by Python and C. The last command runs a small [Rust example](crates/solver/examples/rust/example_socp.rs)
without an input file.

The default frontends support 53 bits (`Float64`) and 128, 256, 512 and 1024 bits (MPFR).
Add `--features all-precisions` to the build command for every multiple of 64 bits
from 128 through 2048. In conic JSON, supply noninteger MPFR coefficients as decimal strings.

## Change the objective in Python

This example from the SDPX.rs paper (Appendix A) maximizes $x_1+t x_2$ on the unit disc.
The exact maximum is $\sqrt{1+t^2}$. The solver minimizes, so we negate the
objective coefficients and the returned value. The second solve keeps the
constraints, updates the objective and starts from an iterate of the first solve.

Run this from the repository root with NumPy and SciPy installed.

```python
from fractions import Fraction
from scipy.sparse import csc_matrix
from python.sdpx import Solver, SecondOrderCone, write_sdpxb

P = csc_matrix((2, 2))
A = csc_matrix([[0., 0.], [-1., 0.], [0., -1.]])
b = [1, 0, 0]
cones = [SecondOrderCone(3)]
q = [[-1, 0], [-1, -Fraction(3, 4)]]

with Solver(P, q[0], A, b, cones, precision_bits=256,
            presolve=False) as solver:
    for i, cost in enumerate(q):
        if i:
            solver.update(cost, b)
            solver.warm_start_from(solver)
        info = solver.solve()
        if info["status"] != "Solved":
            raise RuntimeError(info["status"])
        h = -solver.result_wire(as_fraction=True)["objective"]
        print(float(h))
        write_sdpxb(f"disc{i}.sdpxb", P, cost, A, b, cones,
                    precision_bits=256, wire_scalars=True)
```

The two printed values should be close to `1.0` and `1.25`.
`result_wire(as_fraction=True)` preserves the stored MPFR result up to the final
conversion for display. Use `SDPX_LIB_PATH` if the shared library is outside the
default build directory.

### Command line and checkpoints

The example writes two binary inputs. To repeat the scan in separate processes, run

```sh
sdpx disc0.sdpxb --precision 256 --warm-checkpoint disc.ckpt \
    --output sol0.json
sdpx disc1.sdpxb --precision 256 --restart disc.ckpt \
    --output sol1.json
```

Use `--warm-checkpoint` to save an interior iterate for a nearby problem when
available. For an interrupted run, use `--checkpoint` to save accepted iterates
periodically and `--restart` to resume. The CLI reads canonical binary `.sdpxb`
files (auto-detecting wire precision when `--precision` is omitted) as well as
conic JSON. Check `status`, both residuals and the objective gap before using a
result.

## Polynomial matrix programs

Given a polynomial matrix program in binary `.pmpb`, SDPB XML, or JSON format,
convert it directly to a canonical binary `.sdpxb` file and solve at the same
working precision. For an Ising feasibility problem saved as `pmp.xml`, run

```sh
sdpx-pmp2sdp --input pmp.xml --output problem.sdpxb \
    --precision 512 --threads 64
sdpx problem.sdpxb --threads 64 \
    --settings benchmarks/pmp_ising3d/settings_ising3d.json \
    --output point.json
```

The [Ising settings](benchmarks/pmp_ising3d/settings_ising3d.json) disable early
feasibility termination and request primal and dual errors and a gap below $10^{-30}$.
Choose settings appropriate to your own input. Standalone CFT bootstrap PMP
generators, Navigator/Skydive search, and spectrum/certification tools live in
[CFT-bootstrap-play](https://github.com/yongjunx23-del/CFT-bootstrap-play).
See the [converter guide](crates/pmp/README.md) for `.pmpb` and `.sdpxb` usage,
sampling, and normalization.

## Paper benchmarks

The [benchmark guide](benchmarks/PAPER.md) records the settings for Sections 4.2–4.6
and Appendix B. The measurements used [CPU solver revision `8a03552`](https://github.com/yongjunx23-del/SDPX.rs/commit/8a03552485dbb81254c6ed0f6e0ef2038e2c0d54)
on single nodes with two 64-core AMD EPYC 7742 processors. Each row below gives
one measured comparison. The two time columns use seconds.

| Problem and measured case | Cores | Bits | SDPX.rs (s) | Reference | Time (s) |
| --- | ---: | ---: | ---: | --- | ---: |
| [Gravitational EFT](benchmarks/PAPER.md#gravitational-eft), 589,985 inequalities | 1 | 53 | 7.119 | MOSEK | 12.438 |
| [Scalar scattering](benchmarks/PAPER.md#scalar-scattering), $N_{\max}=52$ | 64 | 256 / auto | 54.27 | scone | 139.66 |
| [Two matrices, ground state](benchmarks/PAPER.md#ground-state), $L=12$, both bounds | 32 | 512 | 3.67 | SDPA-OMP | 28.94 |
| [Two matrices, thermal state](benchmarks/PAPER.md#thermal-state), $L=7$, lower bound | 32 | 53 | 0.09969 | QICS | 0.88042 |
| [Lattice SU(2)](benchmarks/PAPER.md#wilson-loops), $L=14$, all endpoint sectors | 64 | 53 | 587.06 | MOSEK | 513.13 |
| [Ising M27](benchmarks/PAPER.md#mixed-ising-feasibility), fixed OPE ratio | 64 | 512 | 211.90 | SDPB | 1,897.85 |

These are solve times. The M27 timings exclude PMP conversion. Both solvers
use the indicated precision except for scone, which selects its precision
automatically. At the smallest scattering truncation ($N_{\max}=20$), scone took 0.83 s
and SDPX.rs took 3.48 s at 256 bits. For the lattice case MOSEK finished sooner,
while peak RSS was
11.06 GiB for SDPX.rs and 164.77 GiB for MOSEK. See the guide for repeated
trials, memory limits, acceptance checks and unsuccessful configurations.

**Matching the paper inputs.** The general EFT example fixes $g_3$ when bounding
$g_2$. Table 2 eliminates the $g_3$ term with a second equality. The public mixed-correlator
Ising generator and navigator leave the OPE ratio free. The XML example uses
$\Delta_\epsilon=1.412625$. Table 7 and Figure 7 use $\Delta_\epsilon=1.415$
and a fixed ratio of $1.456889$. The example illustrates the timing procedure
on a different input.

### Warm starts

Each pair of scans includes the first cold solve. The timing scope varies with the experiment.

| Change between solves | Cold | Warm | Included in the comparison |
| --- | ---: | ---: | --- |
| Two added EFT inequalities, Figure 4 | 2.083 s | 1.269 s | Solver calls, excluding the search for violations |
| Six scattering objectives, Figure 6 | 43.86 s | 34.23 s | Preparation, objective updates, iterate transfers and solves |
| [32 Ising navigator evaluations](benchmarks/PAPER.md#ising-island), Figure 8 | 72.40 min | 29.01 min | All solve attempts, including retries, excluding setup and gradients |

The [recorded coordinates](benchmarks/pmp_ising3d/coords32.json) let you compare
cold and warm solves along the same free-ratio trajectory. For small examples
and model generation, follow the [benchmark manual](benchmarks/README.md).

```sh
python3 benchmarks/build.py
python3 benchmarks/bench.py sdp_matrix_quartic --L 8 --mass 1 --lambda 1 \
    --bound lower --precision 512 --threads 4 --tol-feas 1e-12 --tol-gap 1e-12
```

This small run uses four threads. Table 4 allocates 32 physical cores and sums the times for both bounds.

## Solver and interfaces

For a positive semidefinite matrix $P$, SDPX.rs solves

$$
\min_{x,s}\ \frac{1}{2} x^\top P x+q^\top x
\qquad\text{subject to}\qquad Ax+s=b,\quad s\in\mathcal K.
$$

- **Cone structure.** The solver can assemble a unitarity disc from two variable rows,
  apply sampled PSD operators in factored form and compute matrix-free Hessian
  products for large operator relative entropy blocks.
- **Precision.** RNS-BLAS uses modular arithmetic to accumulate dot products exactly
  before rounding once. Mixed-precision refinement checks the residual at working precision and
  falls back to a full-precision factorization when needed.
- **Parallelism.** Use `--threads` for one process. Under MPI, it sets the number of
  workers per rank. The paper's SDPX.rs scaling study used one process on one node.
- **Interfaces.** See the [Rust examples](crates/solver/examples/rust/), [Python wrapper](python/sdpx.py)
  and [C header](include/sdpx.h). Rebuild C clients against ABI 5. Use `sdpx_result_wire`
  for full-precision output. See the [changelog](CHANGELOG.md) for compatibility notes.

## Citation and attribution

```bibtex
@software{sdpx_rs,
  author  = {Yongjun Xu},
  title   = {{SDPX.rs}: A High-Precision Conic Solver in Rust for the Numerical Bootstrap},
  version = {1.0.0},
  url     = {https://github.com/yongjunx23-del/SDPX.rs},
  year    = {2026}
}
```

The interior-point solver derives from [Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs).
The PMP converter adapts sampling and conversion algorithms from [SDPB](https://github.com/davidsd/sdpb).
The solver, arithmetic and FFI crates use Apache-2.0. The `sdpx-pmp` crate uses MIT.
See [NOTICE](NOTICE) and [provenance](provenance/) for credits and license details.
