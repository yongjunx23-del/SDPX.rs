# SDPX.rs Physics Bootstrap Benchmark Suite

Self-contained generators and benchmark drivers covering every conic family in the
`SDPX.rs` hierarchy (**LP → SOCP → SDP → PMP → ORE**), matching Section 4 (Tables 2–8
and Figures 6–8) of the accompanying JHEP paper.

| Directory | Cone Family | Physics Problem | Precision | Reference Solver(s) |
| :--- | :--- | :--- | :--- | :--- |
| [`lp_eft/`](lp_eft/) | **LP** ($\mathcal{K}_0 \times \mathbb{R}_+^m$) | 4D massless scalar EFT dispersive positivity bounds (high-order null constraints, Table 2) | `f64`, 128, 256-bit | MOSEK 11.1 |
| [`socp_smatrix4d/`](socp_smatrix4d/) | **SOCP** ($\mathcal{Q}_3$ unitarity discs) | 4D massive scalar $S$-matrix bootstrap: single-center $\rho$-ansatz + $\alpha_{\mathrm{th}}$ ($N_{\max}=20$–$52$, Table 3) & 2D $(-c_0, c_2)$ warm-start scan (Figure 6) | 256, 512-bit MPFR (original basis by default) | `scone 0.2.0` |
| [`sdp_matrix_quartic/`](sdp_matrix_quartic/) | **SDP** ($\mathbb{S}_+^r$, ill-conditioned) | Ground-state ($T=0$) 1D quartic oscillator ($H = -Q^2 + x^2 + g x^4$, $L=8,12,16$, Table 4) | 512-bit MPFR | `SDPA-OMP` (`sdpa-gmp-omp`) |
| [`ore_thermal_mqm/`](ore_thermal_mqm/) | **ORE** ($\mathcal{K}_{\mathrm{ORE}}$) | Finite-temperature ($\beta=1$) 1D quartic oscillator KMS bootstrap ($L=4$–$16$, Table 5) | `f64`, 128, 256-bit | `QICS` |
| [`sdp_su2_lym/`](sdp_su2_lym/) | **SDP** ($\mathbb{S}_+^r$, well-conditioned) | 3D $\mathrm{SU}(2)$ lattice Yang–Mills Wilson-loop bootstrap ($L=10,12,14$, Table 6) | `f64` | MOSEK 11.2.2 |
| [`pmp_ising3d/`](pmp_ising3d/) | **PMP** (sampled PSD) | 3D Ising $(\sigma,\epsilon)$ conformal bootstrap: $\Lambda=27$ precision ablation (Table 7, Figure 7), $1024$-bit scaling (Table 8), & $\Lambda=19$ closed-island warm-started $\Sigma$-navigator trace (Figure 8) | 256, 512, 1024-bit MPFR | `SDPB 3.1` |

## Quick Build & Run

Build `sdpx`, `sdpx-pmp2sdp`, `sdpx-bootstrap`, and the C-ABI v4 shared library `libsdpx`:

```sh
cargo build --release -p sdpx-solver --bin sdpx
cargo build --release -p sdpx-pmp
cargo build --release -p sdpx-ffi
```

- **C++ zero-copy FFI benchmarks** (`lp_eft`, `socp_smatrix4d`, `sdp_matrix_quartic`):
  link against `libsdpx` and Cargo's bundled MPFR and GMP. The 4D scalar
  S-matrix benchmark sends the original unitarity rows to SDPX by default.
  Set `--lcut` to a nonnegative even integer to preserve the even-spin
  schedule through the high-spin tail. Use `--qr 1` or `--dump-qr PATH`
  to compare with external QR. Both routes
  audit the returned point against the original rows.
  ```sh
  mpfr=$(find target/release/build -path '*/gmp-mpfr-sys-*/out/lib/libmpfr.a' -print -quit)
  test -n "$mpfr" || exit 1
  gmp=${mpfr%/lib/libmpfr.a}
  g++ -O3 -std=c++17 -fopenmp -Iinclude -I"$gmp/include" benchmarks/socp_smatrix4d/smatrix_rho_bench.cpp \
      -Ltarget/release -Wl,-rpath,'$ORIGIN/target/release' -lsdpx "$mpfr" "$gmp/lib/libgmp.a" -lm -o smatrix_rho_bench
  ./smatrix_rho_bench --nmax 28 --lcut 12 --ngrid 300 --prec 256 --threads 64 --warm-scan 1
  ```
- **3D $\mathrm{SU}(2)$ Lattice Yang–Mills** (`sdp_su2_lym`):
  ```sh
  python3 benchmarks/sdp_su2_lym/generate_su2_lym.py --dim 3 --L 12 --beta 2.0 --out su2_L12.json
  target/release/sdpx su2_L12.json --precision 53 --threads 16 --output su2_L12.out.json
  ```
- **Thermal Quantum Mechanics** (`ore_thermal_mqm`):
  based on the `QICS` thermal bootstrap formulation kindly shared by Yuan Xin; run:
  ```sh
  python3 benchmarks/ore_thermal_mqm/run_thermal_mqm.py target/release/sdpx ./work_thermal 16
  ```
- **3D Ising Conformal Bootstrap PMPs** (`pmp_ising3d`):
  ```sh
  # Lambda=27 end-to-end precision ablation (256 / 512 / 1024 bits) or multi-core scaling
  ./benchmarks/pmp_ising3d/run_ising3d_pmp_e2e.sh /path/to/ising_L27_pmp.xml 64 256
  ./benchmarks/pmp_ising3d/run_ising3d_pmp_e2e.sh /path/to/ising_L27_pmp.xml 64 1024

  # Lambda=11 81-point 2D (Delta_sigma, Delta_eps) island scan (16 workers x 4 cores)
  python3 benchmarks/pmp_ising3d/run_ising3d_island_scan.py \
      --pycftboot-dir /path/to/pycftboot --workers 16 --threads-per-worker 4

  # Lambda=19 (512-bit, unfixed OPE ratio) closed-island Sigma-navigator + cold-vs-warm trace (Figure 8)
  cd benchmarks/pmp_ising3d/ising3d_navigator_rs
  cargo run --release -- --lambda 19 --threads 64 --tol-gap 1e-16 --tol-feas 1e-26 --out navigator_L19.json
  cargo run --release -- --lambda 19 --threads 64 --tol-gap 1e-16 --tol-feas 1e-26 --warm-only --trace-only --dir -1 --start-ds 0.518229 --start-de 1.413168 --out navigator_L19_se.json
  ```
