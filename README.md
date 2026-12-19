# SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap

SDPX.rs is an open-source solver for the numerical bootstrap. It solves general convex conic programs in standard primal–dual form

$$
\min_{x} \; \tfrac{1}{2} x^\top P x + q^\top x
\qquad\text{subject to}\qquad
A x + s = b, \qquad s \in \mathcal{K},
$$

within a single homogeneous self-dual (HSD) interior-point engine supporting native IEEE-754 `Float64` (`53`-bit) and inline stack-allocated `MPFR` arithmetic (`128`, `256`, `512`, `1024`-bit by default; every multiple of `64` up to `2048`-bit via `--features all-precisions`).

<p align="center">
  <img src="docs/conic_hierarchy.png" alt="Conic Optimization Hierarchy for the Numerical Bootstrap" width="92%">
</p>

## Conic Hierarchy & Bootstrap Domains

One unified solver spans the five main cone families of the numerical bootstrap:

| Conic Family | Cone $\mathcal{K}$ | Physics Bootstrap Applications | Precision Regime |
| :--- | :--- | :--- | :--- |
| **LP** | $\mathcal{K}_0 \times \mathbb{R}_+^m$ | Smeared EFT bounds with a gravitational pole ($D\geq 5$) | `f64`, 128–256-bit |
| **SOCP** | $\prod_k \mathcal{Q}_{d_k}$ (auto $SO^+(1,1)$ boost + 2-row $\mathcal{Q}_3$) | Nonperturbative 4D $S$-matrix bootstrap ($\|S_\ell(s)\|^2 \le 1$) | `f64`, 256–512-bit |
| **SDP** | $\prod_b \mathbb{S}_+^{r_b}$ (`svec` upper-triangular) | Planar two-matrix quantum mechanics and 3D/4D $\mathrm{SU}(2)$ lattice Yang–Mills | `f64` & 128–512-bit |
| **PMP** | Continuous $M_j(\Delta) \succeq 0 \xrightarrow{\text{SOS}}$ sampled $\mathbb{S}_+^{r_b}$ | Conformal & modular bootstraps (`sdpx-pmp2sdp` + factored solve) | 256–1024-bit (+ MPI) |
| **ORE / ORL** | $\mathcal{K}_{\mathrm{ORE}}(r)$, $\mathcal{K}_{\mathrm{ORL}}(r, m)$ (nonsymmetric) | Finite-temperature KMS thermal bootstrap ($T \succeq D_{\mathrm{op}}(A\|\tilde{B})$) | `f64`, 128–256-bit |


## Key Capabilities

- **Linear-scaling multiprecision BLAS (`RNS-BLAS`):** Maps arbitrary-precision MPFR matrix products, symmetric rank-$k$ updates, bilinear congruences, and blocked Householder QR (`sdpx_qr_factor_wire`) onto hardware `Float64` `dgemm`/`dsyrk` via CRT modular arithmetic with single-rounding reconstruction.
- **Residual-checked mixed-precision KKT refinement:** Factors dense Schur complements in hardware `Float64`, refines solutions against exact $p$-bit residuals (with GMRES escalation), and automatically promotes to full $p$-bit MPFR Cholesky/$LDL^\top$ when late-iteration conditioning tightens.
- **Bootstrap-aware Schur reductions & auto-routing:** Automatic $SO^+(1,1)$ light-cone boost and 2-row compression for unitarity $\mathcal{Q}_3$ cones; factor-authoritative sampled PMP congruences (`sdpx-pmp2sdp`); exact $\nabla^2 f_{\mathrm{ORE}}$ / matrix-free $O(r^3)$ Hessian–vector products for thermal entropy cones; and automatic selection among dense Schur, bordered/arrow block factorization, and sparse augmented $LDL^\top$.
- **In-memory warm starts, binary I/O, and lossless FFI:** Compact `.sdpxb` binary format, `--checkpoint` / `--restart` resumption (including append-cone warm starts), centered in-memory warm-starting (`sdpx_warm_start_from`, preserved directly in boosted coordinates), in-memory C-ABI v5 (`include/sdpx.h`), and Python bindings (`python/sdpx.py`).
- **Residual auditing:** Unscaled original-coordinate KKT and Farkas-ray infeasibility audits, plus Weyl-bounded Cholesky checks for `find_dual_feasible` PMP exclusion scans.

## Build

Requires **Rust 1.85+**, a C toolchain for GMP/MPFR, and BLAS/LAPACK (`Accelerate` on macOS, `OpenBLAS` on Linux):

```sh
# Solver CLI (`sdpx`), PMP converter (`sdpx-pmp2sdp`), and post-processor (`sdpx-bootstrap`)
cargo build --release -p sdpx-solver --bin sdpx
cargo build --release -p sdpx-pmp

# Optional C-ABI v5 shared library (`libsdpx.so` / `libsdpx.dylib`) for C++ and Python FFI
cargo build --release -p sdpx-ffi
```

Add `--features all-precisions` to expose every MPFR width from `128` to `2048` bits in steps of `64`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for BLAS provider features (`sdp-accelerate`, `sdp-openblas`, or `SDPX_BLAS_LINK=none`).

### CPU API compatibility

Cone descriptors are independent of scalar precision. Use `SupportedConeT`
in Rust. The supported families are equality, nonnegative, second order,
PSD (explicit or sampled), and operator relative entropy including its
recession face. Retired exponential and power tags are rejected.

Rebuild native clients against `include/sdpx.h` (ABI 5). Use scalar kind 0
for binary64 or kind 2 with `wire` for exact little-endian data. Read
high-precision results with `sdpx_result_wire`. Python still accepts decimal
strings and encodes them before calling the solver. The problem file and
checkpoint encodings of retained cones are unchanged.

## Quickstart

### 1. CLI (Conic JSON / Binary `.sdpxb`)

```sh
# Float64 (default) or arbitrary-precision MPFR
sdpx problem.json --output solution.json
sdpx problem.sdpxb --precision 256 --threads 16 --settings settings.json --output solution.json

# Warm-start a rotated-objective or appended-cone problem
sdpx step0.sdpxb --precision 128 --threads 16 --checkpoint ckpt0.bin --output sol0.json
sdpx step1.sdpxb --precision 128 --threads 16 --restart ckpt0.bin --output sol1.json
```

### 2. Conformal Bootstrap PMP Workflow

```sh
# Convert SDPB XML/JSON PMP into factored sampled blocks (256, 512, or 1024-bit)
sdpx-pmp2sdp --input ising_pmp.xml --output ising_sdp --precision 1024 --threads 64

# Solve on one multi-core node (Rayon) or across nodes (runtime-loaded MPI + Rayon)
sdpx ising_sdp --precision 1024 --threads 64 --settings settings.json --output sol.json

# Extract extremal spectrum zeros, certify dual-jump exclusion, or export SDPB files
sdpx-bootstrap spectrum --sdp ising_sdp --solution sol.json > spectrum.json
sdpx-bootstrap certify  --sdp ising_sdp --solution sol.json > audit.json
sdpx-bootstrap sdpb-out --sdp ising_sdp --solution sol.json --out sdpb_out
```

### 3. Zero-Copy Python & Rust APIs

```python
import numpy as np
from scipy.sparse import csc_matrix
from python.sdpx import Solver, NonnegativeCone, write_sdpxb

P = csc_matrix((2, 2), dtype=float)
A = csc_matrix([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
b = np.ones(4)
cones = [NonnegativeCone(4)]
q0 = np.array([1., 0.])
write_sdpxb("box.sdpxb", P, q0, A, b, cones)

with Solver(P, q0, A, b, cones, precision_bits=128,
            max_threads=16, presolve=False) as solver:
    print(solver.solve())
    for t in np.linspace(0., 2. * np.pi, 36, endpoint=False)[1:]:
        solver.update(np.array([np.cos(t), np.sin(t)]), b)
        solver.warm_start_from(solver)
        print(solver.solve())
```

```rust
use sdpx_solver::algebra::CscMatrix;
use sdpx_solver::solver::*;

let p = CscMatrix::<f64>::zeros((1, 1));
let q = vec![1.0];
let a = CscMatrix::from(&[[-1.0], [1.0]]);
let b = vec![0.0, 1.0];
let cones = [NonnegativeConeT(2)];
let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, DefaultSettings::default())?;
solver.solve();
```

Use `sdpx_arithmetic::Bits256` / `Bits512` / `MpFloat<N>` in place of `f64` for native high-precision Rust solves. See [`crates/solver/examples/rust/`](crates/solver/examples/rust/) for full examples.

## Physics Benchmarks

The [paper benchmark guide](benchmarks/PAPER.md) covers inputs, core counts,
precisions, stopping criteria and timing conventions. The measurements used [solver revision `8a03552`](https://github.com/yongjunx23-del/SDPX.rs/commit/8a03552485dbb81254c6ed0f6e0ef2038e2c0d54).
This checkout includes a parallel Wilson-loop generator and a Rust Ising XML writer.
Both the mixed-correlator generator and the navigator leave the OPE ratio free.
See the guide for the scope of the Table 7 comparison and the Figure 8 replay.
Rebuild the binaries and native clients together when upgrading from v1.0.0.

[Build and run the six benchmarks](benchmarks/README.md) with one driver. It can solve from memory, export JSON and compact binary inputs, or replay a saved problem with its original objective convention.

```sh
python3 benchmarks/build.py
python3 benchmarks/bench.py sdp_matrix_quartic --L 8 --mass 1 --lambda 1 --precision 256 --threads 4
python3 benchmarks/bench.py ore_thermal_mqm --L 8 --mass 1 --lambda 1 --beta 1 --bound upper
```

The ground-state and thermal tests bound the internal energy per $N^2$ of a massive large-N bosonic **two-matrix** Hamiltonian. The ground state obeys Gauss's law. The thermal test takes the ungauged Gibbs trace. The other models cover smeared gravitational positivity, raw-basis S-matrix unitarity, SU(2) Wilson loops and Ising PMPs. The [Rust Ising navigator](benchmarks/README.md#ising-navigator) traces the mixed-correlator island in memory.

## Documentation

- [Architecture & Build Features](docs/ARCHITECTURE.md)
- [PMP Converter Guide](crates/pmp/README.md)
- [Benchmark Suite Index](benchmarks/README.md)
- [Changelog](CHANGELOG.md)

## Citation & Attribution

```bibtex
@software{sdpx_rs,
  author  = {Yongjun Xu},
  title   = {{SDPX.rs}: A High-Precision Conic Solver in Rust for the Numerical Bootstrap},
  version = {1.0.0},
  url     = {https://github.com/yongjunx23-del/SDPX.rs},
  year    = {2026}
}
```

The HSD interior-point core is derived from [Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs); sampled PMP reduction is adapted from [SDPB](https://github.com/davidsd/sdpb). Solver, arithmetic, and FFI crates are licensed under **Apache-2.0**; `sdpx-pmp` is licensed under **MIT** (see [NOTICE](NOTICE) and [provenance/](provenance/)).
