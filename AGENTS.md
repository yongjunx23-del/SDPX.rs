# SDPX

One Rust conic solver (HSD interior point, Clarabel.rs-derived) generic over
`FloatT = Scalar + BlasFloatT + LDLConfiguration`, serving `f64` and arbitrary
MPFR widths (`128..1024+` bits) through one codebase.

Architecture details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Crates

- `crates/arithmetic` — `MpFloat<N>` (owned-limb MPFR scalar), inline rounded
  arithmetic, exact dot products (`exactdot`), decimal/wire formats.
- `crates/solver` — HSD IPM core (`solver/core`), unified single-node/MPI
  solver (`solver/default`, `mpi.rs`), cones (`solver/cones`), augmented &
  condensed KKT solvers (`solver/kkt`), sampled PSD operators (`solver/sampled`),
  dense/RNS-BLAS (`algebra/dense/blas`), CLI.
- `crates/pmp` — PMP JSON/XML reader, `sdpx-pmp2sdp` converter, and
  `sdpx-bootstrap` postprocessing (`spectrum`, `certify`, `sdpb-out`,
  `approx-objective`).
- `crates/ffi` — C ABI (`libsdpx.so`, header in `include/sdpx.h`).

## Engineering Rules

1. **Performance and accuracy first.** Favor a fast, memory-efficient solver at
   unchanged accuracy. Keep a speed optimization only with measured end-to-end
   gain or a clear correctness/memory benefit.
2. **No silent precision lowering.** Never lower working precision, use
   uncertified mixed-precision factorizations, or weaken convergence/refinement
   tolerances. Correctly rounded exact accumulation (`exactdot`, RNS-BLAS) and
   strictly certified full-precision refinement (`MixedF64Precond`) are
   encouraged.
3. **No over-design or over-defensive code.** Solve the concrete problem. Do not
   add speculative traits, feature flags, config knobs, or runtime fallbacks for
   impossible internal states. Validate external inputs once at the boundary;
   use `debug_assert!` for internal invariants.
4. **Keep code and docs compact.** Prefer deleting duplication over adding
   wrappers. Do not accumulate historical journals, stale plans, or ad-hoc
   `SDPX_TEST_*` env-var switches in production code.
5. **No benchmark-name branches.** Every algorithmic or scheduling rule must be
   general and based on problem structure/numerics.

## Build & Verification (Cluster-First)

- Always use `--locked --offline` and target the touched crate (`-p sdpx-solver`).
- On the UCAS HIAS cluster (`hpc`), stage source as a single tarball into
  `/dev/shm`, set `CARGO_TARGET_DIR=/dev/shm/...` and `CARGO_INCREMENTAL=0` to
  avoid ParaStor metadata stalls, and pin physical cores with
  `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
- Use `--profile fast` for development and `cargo test --lib --tests`; use
  `--release` for cluster deployment and reported timings.
- Verify solver changes on the cluster with `cargo test --lib --tests` plus
  end-to-end solves checking status, objective agreement, and original-coordinate
  residuals.

## Cluster Release Layout (`~/projects/SDPX.rs`)

- Immutable releases live in `~/projects/SDPX.rs/releases/<commit>/` with
  `source/target/release/{sdpx,sdpx-bootstrap,sdpx-pmp2sdp,libsdpx.so}`,
  `source.tar.gz`, `deployment.json`, and `abi-smoke`.
- `~/projects/SDPX.rs/current` symlinks to the active `releases/<commit>/source`.
- Never mutate an existing release directory in place; publish a new release
  and atomically swap `current` after cluster tests and smoke checks pass.
