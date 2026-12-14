# SDPX.rs

**A unified, arbitrary-precision conic interior-point solver in pure Rust for the numerical bootstrap.**

SDPX.rs v1.0.0 solves general conic optimization problems in standard primal–dual form

$$
\min_{x} \; \tfrac{1}{2} x^\top P x + q^\top x
\qquad\text{subject to}\qquad
A x + s = b, \qquad s \in \mathcal{K},
$$

within a single homogeneous self-dual (HSD) interior-point engine supporting native IEEE-754 `Float64` (`53`-bit) and fixed-precision `MPFR` arithmetic (`128`, `256`, `512`, `1024`-bit by default; up to `2048`-bit via `all-precisions`).

<p align="center">
  <img src="docs/conic_hierarchy.png" alt="Conic Optimization Hierarchy for the Numerical Bootstrap" width="92%">
</p>

## Conic Hierarchy & Bootstrap Domains

Modeled on the geometric hierarchy above, one solver covers the full spectrum of modern physics bootstrap programs:

| Conic Family | Cone $\mathcal{K}$ | Physics Bootstrap Applications | Precision Regime |
| :--- | :--- | :--- | :--- |
| **LP** | $\mathcal{K}_0 \times \mathbb{R}_+^m$ | 4D EFT dispersive positivity bounds, null constraints | `f64`, 128–256-bit |
| **SOCP** | $\prod_k \mathcal{Q}_{d_k}$ (auto 2-row $\mathcal{Q}_3$ compression) | Primal $S$-matrix bootstrap ($\|S_\ell(s)\|^2 \le 1$) | `f64`, 256–512-bit |
| **SDP** | $\prod_b \mathbb{S}_+^{n_b}$ (`svec` upper-triangular) | Matrix QM, quantum mechanics, $\mathrm{SU}(2)$ lattice Yang–Mills | `f64` & 128–512-bit |
| **PMP** | Continuous $M_j(\Delta) \succeq 0 \xrightarrow{\text{SOS}}$ sampled $\mathbb{S}_+^{n_b}$ | Conformal bootstrap (`sdpx-pmp2sdp` + factor-authoritative solve) | 512–1024-bit (+ MPI) |
| **ORE / ORL** | $\mathcal{K}_{\mathrm{ORE}}(r)$, $\mathcal{K}_{\mathrm{ORL}}(r)$ (nonsymmetric) | Finite-temperature KMS thermal bootstrap ($T \succeq D_{\mathrm{op}}(A\|\tilde{B})$) | `f64`, 128–256-bit |

Opt-in `extra-cones` additionally exposes exponential, 3D power, and generalized power cones.

## Key Capabilities

- **Exact high-precision linear algebra (`RNS-BLAS`):** Converts arbitrary-precision MPFR matrix multiplications, bilinear congruences, and SYRK updates into exact CRT-modulated `f64` DGEMM kernels with exact reconstruction.
- **Factor-authoritative sampled PMPs:** `sdpx-pmp2sdp` converts SDPB XML/JSON polynomial matrix programs into sampled SDP directories whose polynomial factors stay intact through equilibration, Schur assembly, and `find_dual_feasible` early exit.
- **Hybrid MPI + Rayon parallelism:** Shared-memory Rayon pools on single nodes and hybrid 1-rank-per-node MPI + Rayon across multi-node InfiniBand clusters.
- **Fast binary I/O, warm starts, and zero-copy FFI:** Native `.sdpxb` binary format, `--checkpoint` / `--restart` warm-starting (including incremental cone additions for active-set / cutting-plane loops), C ABI (`include/sdpx.h`), and zero-copy Python bindings (`python/sdpx.py`).

## Build

Requires **Rust 1.85+**, a C toolchain for GMP/MPFR, and BLAS/LAPACK (`Accelerate` on macOS, `OpenBLAS` on Linux):

```sh
# Solver CLI (`sdpx`), PMP converter (`sdpx-pmp2sdp`), and post-processor (`sdpx-bootstrap`)
cargo build --release -p sdpx-solver --bin sdpx
cargo build --release -p sdpx-pmp

# Optional C ABI shared library (`libsdpx.so` / `libsdpx.dylib`) for C++ and Python FFI
cargo build --release -p sdpx-ffi
```

Add `--features all-precisions` to expose every MPFR width from `128` to `2048` bits in steps of `64`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for BLAS provider features (`sdp-accelerate`, `sdp-openblas`, or `SDPX_BLAS_LINK=none`).

## Quickstart

### 1. CLI (Conic JSON / Binary `.sdpxb`)

```sh
# Float64 (default) or arbitrary-precision MPFR
sdpx problem.json --output solution.json
sdpx problem.sdpxb --precision 512 --threads 16 --settings settings.json --output solution.json

# Warm-start a nearby problem along a 2D boundary scan
sdpx step_0.json --precision 512 --checkpoint ckpt.sdpxc --output sol_0.json
sdpx step_1.json --precision 512 --restart ckpt.sdpxc --output sol_1.json
```

### 2. Conformal Bootstrap PMP Workflow (Single-Node & Multi-Node MPI)

```sh
# Convert SDPB XML/JSON PMP into a sampled SDP directory
sdpx-pmp2sdp --input ising_pmp.xml --output ising_sdp --precision 1024 --threads 64

# Solve on one 64-core node (Rayon) or across N nodes (hybrid MPI + Rayon)
sdpx ising_sdp --precision 1024 --threads 64 --settings settings.json --output sol.json
mpirun -np 4 --map-by ppr:1:node:PE=64 sdpx ising_sdp --precision 1024 --threads 64 --output sol.json

# Certify solution, extract extremal spectrum, or export SDPB format
sdpx-bootstrap certify  --sdp ising_sdp --solution sol.json
sdpx-bootstrap spectrum --sdp ising_sdp --solution sol.json
sdpx-bootstrap sdpb-out --sdp ising_sdp --solution sol.json --out sdpb_out
```

### 3. Zero-Copy Python & Rust APIs

```python
from scipy.sparse import csc_matrix
from python.sdpx import Solver, NonnegativeCone

P = csc_matrix((1, 1))
A = csc_matrix([[-1.0], [1.0]])
with Solver(P, [1.0], A, [0.0, 1.0], [NonnegativeCone(2)],
            precision_bits=53) as solver:
    info = solver.solve()
    print(info["status"], info["objective"], solver.result_f64()["x"])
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

All six physics benchmark suites from the accompanying JHEP paper are packaged in [`benchmarks/`](benchmarks/):

- [`benchmarks/lp_eft/`](benchmarks/lp_eft/) — 4D EFT dispersive positivity LP (`f64`, 128, 256-bit vs. MOSEK 11)
- [`benchmarks/socp_smatrix4d/`](benchmarks/socp_smatrix4d/) — 512-bit 4D primal $S$-matrix SOCP & 2D warm-start scan (vs. `scone`, `SDPB`)
- [`benchmarks/sdp_matrix_quartic/`](benchmarks/sdp_matrix_quartic/) — 512-bit quartic single-matrix oscillator SDP (vs. `SDPA-OMP`)
- [`benchmarks/sdp_su2_lym/`](benchmarks/sdp_su2_lym/) — 3D $\mathrm{SU}(2)$ lattice Yang–Mills Wilson-loop SDP by cutoff $L$ (vs. MOSEK 11)
- [`benchmarks/pmp_ising3d/`](benchmarks/pmp_ising3d/) — 1024-bit 3D Ising $(\sigma,\epsilon)$ conformal bootstrap PMP (end-to-end vs. `SDPB`)
- [`benchmarks/ore_thermal_mqm/`](benchmarks/ore_thermal_mqm/) — Finite-temperature matrix QM operator relative entropy bootstrap (vs. `QICS`)

## Documentation

- [Architecture & Build Features](docs/ARCHITECTURE.md)
- [PMP Converter Guide](crates/pmp/README.md)
- [Benchmark Suite Index](benchmarks/README.md)
- [Changelog](CHANGELOG.md)

## Citation & Attribution

```bibtex
@software{sdpx_rs,
  author  = {Yongjun Xu},
  title   = {{SDPX.rs}: A Unified Arbitrary-Precision Conic Solver in Rust for the Numerical Bootstrap},
  version = {1.0.0},
  url     = {https://github.com/yongjunx23-del/SDPX.rs},
  year    = {2026}
}
```

The HSD interior-point core is derived from [Clarabel.rs](https://github.com/oxfordcontrol/Clarabel.rs); sampled PMP reduction is adapted from [SDPB](https://github.com/davidsd/sdpb). Solver, arithmetic, and FFI crates are licensed under **Apache-2.0**; `sdpx-pmp` is licensed under **MIT** (see [NOTICE](NOTICE) and [provenance/](provenance/)).
