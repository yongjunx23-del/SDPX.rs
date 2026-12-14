# SDPX.rs Physics Bootstrap Benchmark Suite

Self-contained generators and benchmark drivers covering every conic family in the
`SDPX.rs` hierarchy (**LP → SOCP → SDP → PMP → ORE**), matching Section 4 of the
accompanying JHEP paper.

| Directory | Cone Family | Physics Problem | Precision | Reference Solver(s) |
| :--- | :--- | :--- | :--- | :--- |
| [`lp_eft/`](lp_eft/) | **LP** ($\mathbb{R}_+^m$) | 4D scalar EFT dispersive positivity bounds (high-order null constraints) | `f64`, 128, 256-bit | MOSEK 11 |
| [`socp_smatrix4d/`](socp_smatrix4d/) | **SOCP** ($\mathcal{Q}_3$ unitarity discs) | 4D primal $S$-matrix bootstrap ($N=14$–$20$) & 2D warm-start angle scan | 512-bit MPFR | `scone`, `SDPB` |
| [`sdp_matrix_quartic/`](sdp_matrix_quartic/) | **SDP** ($\mathbb{S}_+^d$, ill-conditioned) | Hamiltonian quartic single-matrix oscillator ($H = \operatorname{Tr}(P^2+X^2+X^4)$, $L=8,12,16$) | 512-bit MPFR | `SDPA-OMP` (`sdpa-gmp-omp`) |
| [`sdp_su2_lym/`](sdp_su2_lym/) | **SDP** ($\mathbb{S}_+^d$, well-conditioned) | 3D $\mathrm{SU}(2)$ lattice Yang–Mills Wilson-loop bootstrap parametrized by cutoff $L$ | `f64` | MOSEK 11 |
| [`pmp_ising3d/`](pmp_ising3d/) | **PMP** (sampled PSD) | 3D Ising mixed-correlator $(\sigma,\epsilon)$ conformal bootstrap ($\Lambda=27$) | 1024-bit MPFR | `SDPB` (end-to-end) |
| [`ore_thermal_mqm/`](ore_thermal_mqm/) | **ORE** ($\mathcal{K}_{\mathrm{ORE}}$) | Cho–Lin–Yin finite-temperature matrix quantum mechanics ($L=4$–$16$, $\beta=1$) | `f64`, 128, 256-bit | `QICS` |

## Quick Build & Run

Build `sdpx`, `sdpx-pmp2sdp`, and the C ABI library `libsdpx`:

```sh
cargo build --release -p sdpx-solver --bin sdpx
cargo build --release -p sdpx-pmp
cargo build --release -p sdpx-ffi
```

- **C++ zero-copy FFI benchmarks** (`lp_eft`, `socp_smatrix4d`, `sdp_matrix_quartic`):
  link against `target/release/libsdpx` with `-Iinclude -lsdpx -lmpfr -lgmp -lm`.
- **3D $\mathrm{SU}(2)$ Lattice Yang–Mills** (`sdp_su2_lym`):
  ```sh
  python3 benchmarks/sdp_su2_lym/generate_su2_lym.py --dim 3 --L 12 --beta 2.0 --out su2_L12.json
  target/release/sdpx su2_L12.json --precision 53 --threads 16 --output su2_L12.out.json
  ```
- **Thermal Matrix Quantum Mechanics** (`ore_thermal_mqm`):
  based on the `QICS` thermal bootstrap formulation kindly shared by Yuan Xin; run
  `python3 benchmarks/ore_thermal_mqm/run_thermal_mqm.py` with `sdpx` on `PATH`.
