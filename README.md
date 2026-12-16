# SDPX.rs: A High-Precision Conic Solver in Rust for the Numerical Bootstrap

**`SDPX.rs` v1.0.0** — an open-source, high-precision conic optimization solver in Rust for the numerical bootstrap.

SDPX.rs v1.0.0 solves general convex conic programs in standard primal–dual form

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
| **LP** | $\mathcal{K}_0 \times \mathbb{R}_+^m$ | 4D EFT dispersive positivity bounds & crossing null constraints | `f64`, 128–256-bit |
| **SOCP** | $\prod_k \mathcal{Q}_{d_k}$ (auto $SO^+(1,1)$ boost + 2-row $\mathcal{Q}_3$) | Nonperturbative 4D $S$-matrix bootstrap ($\|S_\ell(s)\|^2 \le 1$) | `f64`, 256–512-bit |
| **SDP** | $\prod_b \mathbb{S}_+^{r_b}$ (`svec` upper-triangular) | Quantum mechanics, matrix models, 3D $\mathrm{SU}(2)$ lattice Yang–Mills | `f64` & 128–512-bit |
| **PMP** | Continuous $M_j(\Delta) \succeq 0 \xrightarrow{\text{SOS}}$ sampled $\mathbb{S}_+^{r_b}$ | Conformal & modular bootstraps (`sdpx-pmp2sdp` + factored solve) | 256–1024-bit (+ MPI) |
| **ORE / ORL** | $\mathcal{K}_{\mathrm{ORE}}(r)$, $\mathcal{K}_{\mathrm{ORL}}(r, m)$ (nonsymmetric) | Finite-temperature KMS thermal bootstrap ($T \succeq D_{\mathrm{op}}(A\|\tilde{B})$) | `f64`, 128–256-bit |

Opt-in `--features extra-cones` additionally exposes exponential, 3D power, and generalized power cones.

## Key Capabilities

- **Linear-scaling multiprecision BLAS (`RNS-BLAS`):** Maps arbitrary-precision MPFR matrix products, symmetric rank-$k$ updates, bilinear congruences, and blocked Householder QR (`sdpx_qr_factor_wire`) onto hardware `Float64` `dgemm`/`dsyrk` via CRT modular arithmetic with single-rounding reconstruction.
- **Residual-checked mixed-precision KKT refinement:** Factors dense Schur complements in hardware `Float64`, refines solutions against exact $p$-bit residuals (with GMRES escalation), and automatically promotes to full $p$-bit MPFR Cholesky/$LDL^\top$ when late-iteration conditioning tightens.
- **Bootstrap-aware Schur reductions & auto-routing:** Automatic $SO^+(1,1)$ light-cone boost and 2-row compression for unitarity $\mathcal{Q}_3$ cones; factor-authoritative sampled PMP congruences (`sdpx-pmp2sdp`); exact $\nabla^2 f_{\mathrm{ORE}}$ / matrix-free $O(r^3)$ Hessian–vector products for thermal entropy cones; and automatic selection among dense Schur, bordered/arrow block factorization, and sparse augmented $LDL^\top$.
- **In-memory warm starts, binary I/O, and lossless FFI:** Compact `.sdpxb` binary format, `--checkpoint` / `--restart` resumption (including append-cone warm starts), centered in-memory warm-starting (`sdpx_warm_start_from`, preserved directly in boosted coordinates), in-memory C-ABI v4 (`include/sdpx.h`), and Python bindings (`python/sdpx.py`).
- **Residual auditing:** Unscaled original-coordinate KKT and Farkas-ray infeasibility audits, plus Weyl-bounded Cholesky checks for `find_dual_feasible` PMP exclusion scans.

## Build

Requires **Rust 1.85+**, a C toolchain for GMP/MPFR, and BLAS/LAPACK (`Accelerate` on macOS, `OpenBLAS` on Linux):

```sh
# Solver CLI (`sdpx`), PMP converter (`sdpx-pmp2sdp`), and post-processor (`sdpx-bootstrap`)
cargo build --release -p sdpx-solver --bin sdpx
cargo build --release -p sdpx-pmp

# Optional C-ABI v4 shared library (`libsdpx.so` / `libsdpx.dylib`) for C++ and Python FFI
cargo build --release -p sdpx-ffi
```

Add `--features all-precisions` to expose every MPFR width from `128` to `2048` bits in steps of `64`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for BLAS provider features (`sdp-accelerate`, `sdp-openblas`, or `SDPX_BLAS_LINK=none`).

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

All six physics benchmark suites from Section 4 of the accompanying JHEP paper are packaged in [`benchmarks/`](benchmarks/):

- [`benchmarks/lp_eft/`](benchmarks/lp_eft/) — 4D scalar EFT dispersive positivity LP (`f64`, 128, 256-bit vs. MOSEK 11.1)
- [`benchmarks/socp_smatrix4d/`](benchmarks/socp_smatrix4d/) — Single-center 4D scalar $S$-matrix SOCP ($N_{\max}=20$–$52$, built-in `RNS-BLAS` QR) & 2D warm-start scan (vs. `scone 0.2.0`)
- [`benchmarks/sdp_matrix_quartic/`](benchmarks/sdp_matrix_quartic/) — 512-bit ground-state ($T=0$) 1D quartic oscillator SDP ($L=8,12,16$ vs. `SDPA-OMP`)
- [`benchmarks/ore_thermal_mqm/`](benchmarks/ore_thermal_mqm/) — Finite-temperature ($\beta=1$) 1D quartic oscillator KMS bootstrap via $\mathcal{K}_{\mathrm{ORE}}$ ($L=4$–$16$ vs. `QICS`)
- [`benchmarks/sdp_su2_lym/`](benchmarks/sdp_su2_lym/) — 3D $\mathrm{SU}(2)$ lattice Yang–Mills Wilson-loop SDP ($L=10,12,14$ vs. MOSEK 11.2.2)
- [`benchmarks/pmp_ising3d/`](benchmarks/pmp_ising3d/) — 3D Ising $(\sigma,\epsilon)$ conformal bootstrap PMP: $\Lambda=27$ precision ablation & scaling (vs. `SDPB 3.1`) + $\Lambda=11$ 81-point 2D island scan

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
