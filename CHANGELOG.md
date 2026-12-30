# Changelog

All notable changes to SDPX are recorded here. Versions follow
[Semantic Versioning](https://semver.org/). Measurements identify full solves,
iteration-limited runs and diagnostics.

## Unreleased

- Rebuild native C clients with ABI 5. High-precision scalar arrays use
  little-endian wire data. The legacy `python/` wrapper, `active_set.rs`,
  Clarabel `examples/rust/` demos, `--progressive-precision`, `extra-cones`,
  and `tools/preprocess_sdp.py` were retired. Existing `.sdpxb` and
  checkpoint encodings for retained cones are unchanged.
- Construct sampled PSD plans directly and reuse them across related solves.
  Reduce packed Gram and Schur storage, and check mixed-precision directions
  against the original operator at working precision.
- Use one benchmark CLI for the six physics families. It audits original
  coordinates and supports incremental positivity and unitarity constraints.
- Simplified workspace build and solver internals: removed unused `rns_blas/qr.rs`,
  `sdpx_qr_factor_wire`, `dev-precisions`, `sdp-accelerate`, `enum_dispatch`,
  dead Clarabel legacy APIs/settings, and obsolete examples/docs; unified
  `benchmarks/build.py` and de-monomorphized hot closure/frontend codegen.
- Architecture hardening and simplification: eliminated dead multi-GiB MPFR
  `SparseParallel` allocation in `DirectLinearSolver::set_residual_pool` and
  unused ORE pattern index allocation; added coefficient-range validation to
  `try_update_sampled`; fixed XML multi-worker channel-ownership deadlock;
  centralized `.sdpxb` constants/header probing with 16 MiB metadata enforcement
  and automatic CLI wire-precision detection; completed Python ABI v5 bindings
  with `.sdpxb` sampled metadata support and extended-precision NumPy rejection;
  added incremental `DistBorder2D` leaf-product release; split optional `pmp`
  feature (kept enabled by default) and refreshed repository documentation.

## [1.0.0] - 2026-12-15

### Release highlights

- **Unified HSD interior-point architecture**: Removed the experimental
  `first_order` (`PDHG`/`SSNAL`/`Dual-BM`) solver module (−5,658 lines),
  leaving one lean, rigorously certified homogeneous self-dual interior-point
  engine across all cone families (`Zero`, `Nonnegative`, `SOC`, `PSD`,
  sampled `PMP`, `ORE`/`ORL`, and opt-in `extra-cones`).
- **Automatic 2-row $\mathcal{Q}_3$ compression (`Soc3Rank2`)**: Detects
  constant-$s_0$ unitarity-disc constraints inside standard 3D second-order
  cones, replacing each 3-row block with a closed-form $2\times 2$ Hessian
  kernel (`1.8×–8.0×` faster than `scone` and up to `20.5×` faster than `SDPB`
  on 512-bit 4D primal $S$-matrix bootstrap SOCPs).
- **Few-cone MPFR PSD parallelization & convergence polish**:
  - Guarded `tau_chase` against firing once the duality gap is already below
    `1e-6`, eliminating late-stage iteration stalls on ill-conditioned
    512-bit matrix bootstrap SDPs.
  - Extended `psd_assembly_work` in `CompositeCone` and `useful_width` to
    account for dense-column MPFR congruence transforms ($d^3/2$) with a
    single-NUMA 16-core cap for few-cone problems (`psd <= 4`), plus
    cross-block `outer_dense_cols` CRT prime-splitting coordination (`5.6×–20.2×`
    faster than `SDPA-OMP` at matched 16 cores on 512-bit quartic matrix QM).
- **Binary `.sdpxb` I/O, incremental warm-starting, and benchmark suite**:
  - Packaged all six physics bootstrap benchmark suites under `benchmarks/`
    (`lp_eft`, `socp_smatrix4d`, `sdp_matrix_quartic`, `sdp_su2_lym`,
    `pmp_ising3d`, `ore_thermal_mqm`) and refreshed `README.md` with the
    conic optimization hierarchy diagram (`docs/conic_hierarchy.png`).

## [0.9.5] - 2026-11-05

### Release highlights

- Hubbard thermal ORE programs (128-bit negated arrow) run faster and in
  less memory. Release ABBAs against 0.9.4 on all3 at 32 threads went from
  159.9 to 97.7 s for 3 iterations (−39%), and peak RSS from 37.9 to
  26.2 GB (−31%). Merged with the Ising line and the KKT-read arrows, the
  release measures 19.7 GB peak (−25%) at +3.9% time against that branch.
- 128-bit Ising (85/113 sites) is practical. An MPFR dense arrow leaf
  replaces serial QDLDL. local_113 takes 62 s per iteration, against about
  1197 s with QDLDL. Leaf-phase parallelism, exact Schur dots, NUMA
  first-touch spreading and tiled Schur left sums then cut a red85 iteration
  at 128 threads from 67.6/75.9 to 24.6/24.2 s (lower/upper).
- Generic arrows read their values from the KKT instead of keeping copies.
  BFSS t5 peaks at 63.3 GiB at 128 bits (0.9.4: 88.9) and 116.5 GiB at
  512 bits (0.9.4: 171.0), with identical points.

### Changed

- Arrow factor:
  - Generic (and negated) arrows load each leaf's block and couplings, and
    the border's C, from the synchronized KKT at every refactor. They keep
    no h, b or C copies, and `update_values` is a no-op for them.
  - Few-column leaf sweeps split by rows over the pool. Admitted
    contribution products of a worker's share take every worker.
  - Wide leaves solve Y by panels with exact products. Each panel rounds
    once per product instead of once per row dot, and the choice depends
    on the leaf's width only, so Y keeps its bits at every thread count.
    This changes MPFR iterates relative to 0.9.4.
  - A first pivot that is exactly zero skips the doomed leaf phase. When
    QDLDL meets the same pivot first, its fallback is not built. A failed
    fallback is dropped instead of staying allocated (Hubbard all3: 6.2 GiB).
  - Before QDLDL, an MPFR KKT tries one pooled dense leaf of all
    positive-sign variables, with the negative-sign ones as border. It does
    so when serial QDLDL flops times the worker count reach n³/6, under the
    dense_block element cap.
- The QDLDL elimination-tree plan is admitted by estimated speedup (at
  least 2), not by a 500k-entry cap.
- Condensed Schur assembly:
  - Wide entries sum as exact dots.
  - Long orthant rows form one dense panel and one SYRK.
  - Wide left sums are tiled over consecutive right columns.
  - dense_block also takes systems whose sparse factor keeps half the
    dense work.
- ORE rows keep A sparse and transform only the touched indices. Wide types
  skip the residual plan they never read, and S₀ inverse buffers are freed
  after their last use.
- Arrays the whole pool works on are first-touched by the pool's workers,
  so their pages spread over its NUMA nodes.
- On Linux, the solver trims the retained allocator heap at iteration
  starts once RSS has grown 256 MiB since the last trim. On 85-site Ising at 128 bits this
  cut peak RSS from 46 to 28 GB, at bitwise points and +4.5% time.

### Fixed

- Leaves that load from the KKT clear the −L rows the previous exact-dot
  factor staged in their upper triangle. Before, any leaf whose block is
  not dense factored stale fill on every later refactor.
- An escalated static shift computed its norm over the whole refinement
  buffer and could come out NaN. This ended 85-site Float64 Ising solves
  as AlmostSolved.
- Condensed panel columns need a strict majority of the narrow rows.
  Before, two columns in half the rows each could share none, and the
  Schur scatter panicked on the missing pair.

## [0.9.4] - 2026-10-30

### Release highlights

- Wide-precision bootstrap programs whose dense border was rejected now use
  the parallel arrow factor instead of serial QDLDL. BFSS L13 t5 at 128 bits
  on 64 threads takes 89–94 s per iteration, where the 0.9.3 first factor ran
  past 6 h; at 512 bits an iteration takes 8.4 min at a 187.5 GiB peak.
  Points agree with 0.9.3.
- PMP resampling also covers repeated or nearby poles and PMPs written with
  fewer digits: Λ19 written with 154 digits takes 89 iterations at 512 bits
  instead of 105 on its kept samples.
- The ORE limit cone `OpRelEntropyLimitConeT(n, m)` in the Rust API, CLI JSON
  and C ABI (kind 8).

### Added

- `OpRelEntropyLimitConeT(n, m)`: the closure of the ORE cone plus
  R+(0, −W, −W) in reduced coordinates. m = 0 reproduces the ORE cone and its
  iterates.
- `sdpx-primal-probe` (feature `serde`): an experimental feasible-primal
  continuation with QICS-inspired projected centering. The solver does not
  use it.

### Changed

- Arrow factor for wide types:
  - Generic leaves store only their coupled border columns. Admission is
    re-checked on the coupled sizes and bounds only the dense trunk.
  - A trunk pivot that cancels in rounding is recomputed as the exact
    difference rounded once. Wide trunks factor recursively, and a wide leaf
    whose recursive factor fails refactors by exact dots before the arrow
    gives up.
  - Contribution products no longer need the q² ≤ 8gt storage gate; a large
    product takes the whole pool.
  - The border Schur complement is assembled and factored in place: one t²
    array less (5.2 GiB at 128 bits and 12.9 GiB at 512 on BFSS L13 t5).
- Residue GEMM: stored-operand products run as output-tile × inner-slice
  tasks with bounded residue sums. Widely spread products use per-output
  exponent windows, bitwise equal to one global window.
- ORE systems: Δs rows run on a cached row plan over the cone workers, and
  the Hs and ORE row values scatter over the pool.
- Residue writers initialize spare capacity through `MaybeUninit`, retaining
  the no-clear encoding and decoding paths.
- Requested original-coordinate acceptance checks apply to sampled and
  owner-partitioned solves through the authoritative factors.
- Finite exact dots beyond the bounded accumulator use exact products and
  MPFR summation, including cancellation across wide exponent ranges.
- Presolve budgets count complete row merges. ORE row transforms publish in
  bounded waves; speculative step trials share a factor-workspace allowance.
  Heavy serial ORE trials stay outside Rayon's global pool.
- Serial MPFR JSON loading decodes values without retaining a token buffer.
- PMP prefactor recovery handles repeated and nearby poles. Valid explicit
  samples remain usable when a prefactor cannot be inferred. Automatic
  workers use the largest block's precision-dependent workspace and respect
  cgroup/PBS memory allocations.

### Fixed

- Finite PSD, SOC and equality offsets above the 1e20 infinity sentinel are
  preserved through singleton collapse and presolve and enter the
  original-coordinate audit (a feasible large PSD program was reported
  `PrimalInfeasible`). b must be finite, except +inf in `NonnegativeConeT`
  rows.
- Data updates rewrite the stored original-coordinate copy; an `update_q`
  re-solve ended `InsufficientProgress`. The original gate treats orthant
  bounds at presolve's sentinel contraction as infinite.
- PMP resampling kept every block of a PMP written with fewer digits (Λ19
  with 154): the degree cut now follows the input's noise level.
- Clustered MPFR SVD vectors at central PSD points: clustering and pivot
  thresholds keep the unshifted matrix scale.
- The ORE limit cone's batched dual trials share the ORE cone's 512 MiB
  allowance.
- The PMP qstat memory probe drains its pipe while waiting; CLI stdin decodes
  MPFR arrays on the pool; MPFR `xpotrf` 'U' splits only the trailing
  columns.
- An empty PSD block no longer calls BLAS from the symmetric upper product
  (Accelerate exits on LDA = 0).

## [0.9.3] - 2026-10-21

### Release highlights

- MPFR multi-threading for operator relative entropy (ORE) programs. BFSS L11u
  thermal bootstrap at 256 bits, 25 iterations, x86 EPYC 7742, is bitwise
  identical to the thermal-ore baseline 66e64b7 at every thread count:

  | Threads | 66e64b7 | 0.9.3 | Change |
  |---|---|---|---|
  | 8 | 716.5 s (28.73 s/it) | 471.7 s (18.83 s/it) | −34.2% |
  | 16 | 545.0 s (21.82 s/it) | 326.2 s (12.91 s/it) | −40.1% |
  | 32 | 445.1 s (17.98 s/it) | 244.0 s (9.75 s/it) | −45.2% |
  | 64 | 423.7 s (17.21 s/it) | 230.6 s (9.16 s/it) | −45.6% |

  The full 128-bit run (InsufficientProgress/107) falls from 1411.7 to 928.9 s,
  and 512 bits from 395.1 to 282.2 s per 10 iterations. Peak memory rises 12% at
  64 threads.
- Binary64 LP/SOCP/SDP kernels: supernode-run QDLDL factor and solve sweeps,
  upper-triangle symmetric products, Cholesky step admission and measured
  cone lanes. Points are bitwise unchanged except where a factor backend
  changes, and those cases are audited at unchanged iteration counts.

### Changed

- MPFR KKT update: each cone fills its Hs block in parallel, and the arrow
  solver caches one value plan per index map.
- Arrow leaf phase: when the factor is called from outside the pool, leaves
  run as one lane per worker, largest first. Split work goes on the board, and
  residue contribution products are formed in-phase within `BATCH_WORK_BYTES`.
- Residue GEMM (`rns_blas`):
  - Strided operands are copied dense.
  - Exponent scans, decode, chunk residues and zero fills run over the ways.
  - Prime groups give every way a panel and stay within `GROUP_SCRATCH_BYTES`.
  - Residues are encoded by 32-entry chunk panels (AVX2 when available).
- Exact dots (`exactdot`): a one-pass fixed-window kernel. On x86 with BMI2+ADX
  (runtime detection) it uses mulx/adcx/adox term kernels and 4×4 block adds
  for 8–16-limb terms.
- ORE cone: serial O(n²–n³) scaling passes run as pool items. Heavy cones split
  their step trials' S₀ preconditioner and Γ.
- Binary64:
  - QDLDL refactors replay the recorded row pattern and sweep supernode runs of
    up to eight columns; forward and backward solves pair independent columns.
  - Symmetric products and the H-apply use upper column panels.
  - Dense-block Schur dots are 16 outputs wide, and G·A uses register blocks.
  - PSD step admission uses Cholesky, with one slack projection per solve.
  - The local cone arrow has class panels behind a cost gate.
  - Refinement residual sweeps cover runs of dense constraint columns.
  - Cone pools are sized from measured work.
- `sdpx-pmp` resamples by default (`--keep-samples` opts out) and caps its
  default threads by memory.
- Presolve: exact rank images on sorted rows, a GMP-limb budget for rational
  updates, and equality rows that own a column are peeled first.

### Fixed

- An intermittent deadlock in the arrow leaf lanes (L10/128 at 16 threads).
  No lane claims a leaf before every worker has entered its lane.
- Scale-relative Jacobi tests in the 2×2 and 3×3 SVD and eigen kernels.
- Residue GEMM panel-fill scratch is bounded again, and the product buffer is
  zeroed only when it grows.
- The CLI keeps no input pool at one thread.

### Rejected or reverted (see the journal)

- Binary64 PSD corrector right-hand side via dsyevr (it made gpp250-1
  AlmostSolved on x86).
- A parallel ORE step search.
- σ from uncapped ORE steps, and wider ORE dual certificates.

## [0.9.2] - 2026-10-13

### Release highlights

- Native operator relative entropy cones in the Rust API, CLI and C ABI;
  ordinary and owner thermal solves pass original-coordinate and Arb audits.
- Fixed full MPFR SVD vector pairing, exact-product helper lifetimes,
  incomplete chunk dispatch, owner ORE coordinate maps and fresh-solve phase state.
- Packed upper congruence residues, reused SVD output storage, lazy ORE dual
  scratch, and released saved iterates after recovery.
- Linux MPI keepers respect disjoint CPU masks and worker budgets; receipts
  track active keeper instances. Ising11/512 remains Solved/54 with unchanged
  serial points and passed ordinary/owner MPI audits.
- Failed zero-base factor retries use a scale-aware shift floor; initial
  zero shifts, requested precision and accuracy gates are unchanged.
- Updated architecture, plan, working rules and LAPACK provenance. Detailed
  evidence and known failures remain in the plan and journal.

The changes and earlier measurements since 0.9.1 follow.

g0-min reproduction SOCP (106,175 SOC3 cones, fixed multipliers): Float64
solve 2.02 s/50 it (objective error 4.5e-7) → 9 ms/0 it (6.6e-14), whole CLI
0.06 s against MOSEK 11.1.3 0.12–0.14 s internal; MPFR256 26.7 s/33 it →
0.09 s, exact to 3e-77 against a 600-bit reference.

### Added

- Settings for the interior-point start and steps, all neutral by default:
  `initial_tau` (start the homogeneous embedding at τ = τ₀, κ = 1/τ₀, the
  counterpart of SDPA's lambdaStar / SDPB's initial matrix scale 1/τ₀),
  `centering_floor` (lower bound on Mehrotra's σ), `taukappa_proximity`
  (shorten steps to keep τκ ≥ β·μ, as MOSEK's homogeneous model and Hypatia
  do) and `iterative_refinement_gmres` (GMRES-IR on the reduced KKT,
  preconditioned by the factorization, aiming at the rounding floor
  `4u·‖|K||x|‖∞`). A solve started from τ₀ < 1 that stops on insufficient
  progress or a numerical error restarts with τ₀ 1e10 times larger within the
  same iteration budget. Λ27 spins 0–50 (768 bits, 64 threads): 451
  iterations / 832 s at τ₀ = 1, 295 / 529 s at 1e-20, 181 / 385 s at 1e-30
  (SDPB: 265 / 375 s); ising11 prefers the unit start (52 vs 77 iterations
  at 1e-20). `initial_tau` defaults to 1; the enabled `auto_initial_tau`
  rule can choose a smaller effective start from the problem scaling.

- Presolve merges second-order-cone tail coordinates whose rows of `A` are
  zero: `(s1, s_V, s_C) ∈ K` iff `(s1, s_V, ‖b_C‖) ∈ K`; a fully constant tail
  becomes the orthant row `s1 − ‖b_C‖ ≥ 0`. Postsolve lifts `s`, `z` (and
  certificates) back to the original cone.
- Presolve fixes a variable without quadratic terms whose only nonzero lies
  in a single-entry orthant or equality row when its multiplier `−q_j/a` is
  admissible; row and column leave, `q_j x_j` is an objective constant
  reported in both costs. Problems that reduce completely return in 0
  iterations.

### Performance

- MPI owner path on Linux: `sdpx` keeps each rank's allocated cores clocked
  with one `SCHED_IDLE` keeper thread per CPU in disjoint rank masks matching
  their worker budgets when the frequency governor follows load. Under
  `conservative`, cores that serve short parallel regions
  sat at 1.5 instead of 2.25 GHz. Multi-rank runs only (`SDPX_KEEP_CORES=0`
  disables, `1` forces): one busy 64-thread process ran 2.0% slower with
  keepers. Λ35 at 1024 bits, 60 it, 4 nodes × 16 ranks × 16 threads, points
  identical: 95.10 → 87.50 s. Idle cone-queue workers also run pending pool
  tasks when an owner rank has more workers than cones (98.74 → 96.35 s).
- Upper-only exact congruences compute their second residue product on the
  upper block triangle (16-column panels), about half its flops; every kept
  entry is the same exact integer, so results are bitwise identical.
- Exact residue products run on faer's GEMM kernel instead of the linked
  OpenBLAS (Accelerate stays on macOS; `SDPX_INT_GEMM=blas|faer` overrides).
  Concurrent single-thread OpenBLAS calls lost 8x per-thread throughput at
  64 callers. Λ19 spins 0–50/768, 30 it, EPYC 7742, points bitwise
  identical: 32/64/96 threads 62.2/59.0/59.8 → 53.5/44.2/45.5 s.
- MPI owner path: border coupling products, border correction rows and the
  reduced residual run on the rank's pool (they were serial). Spins 0–50,
  one node, points bitwise identical: 2 ranks x 32 threads 80.7 → 47.6 s,
  13 x 4 48.2 → 43.4 s.
- Wide pools on PSD problems: inner splits need one grain of work per task,
  the cone pool is no wider than its PSD work (the main thread stays on the
  workers' CPUs), split congruences share output columns, and in-process
  owners plan for their share of the pool. Idle-node EPYC 7742, points
  bitwise identical: ising11/512 64 threads 4.33 → 3.87 s; Λ19/768 64
  threads 121.3 → 112.6 s; one process with 26 owners on Λ19 spins 0–50
  (30 it) 183.5 → 125.7 s.
- MPFR standard-form conic problems: any mix of small orthant/SOC cones whose
  rows touch only their own variables is eliminated leaf by leaf around the
  equality rows (`local_cone_arrow`; oversized cones join the border), with
  the border ordered by coupling degree and an exact residue border Schur
  complement from 128 bits. Crossing SOCP (20,022 variables, 271 dense
  equality rows, 14,021 orthant and 2,000 SOC3 identity rows), MPFR128 at
  1e-18: Solved/63 as before, objective within 8e-24, native 698.8 → 19.3 s
  on four threads, refinements 1,357 → 88, peak RSS 953 → 728 MiB. Binary64
  keeps the augmented factorization (the binary64 border loses accuracy).
- Local and shared SOC arrows drop their 128-coordinate border limit (memory
  and density rules instead): 2,000 SOC3 cones with 300 equality rows solve
  in 7.6 s instead of 280 s on QDLDL at MPFR256 and 1.13 s instead of 1.32 s
  in Float64.
- Presolve proves full row rank from direct F_(2^31−1) images of the input
  values (no rational conversion, no exponent limit) over columns in stride
  order, for up to 1024 equality rows: crossing SOCP setup 4.3 → 0.4 s.
- Local SOC residue Schur: rows are sorted by exponent window and each group
  of 256 rows encodes against its own window with its own primes; the exact
  group integers are added before one rounding, so results are unchanged.
  csdr3 MPFR256 release A/B/B/A: −17.1% at four threads and −6.7% at one
  thread, identical points; with Z = D⁻¹Y formed while encoding instead of
  stored, peak RSS at four threads falls 234–237 → 186–197 MiB.
- Gondzio multiple centrality correctors (approved 2026-10-07) on orthant
  rows, second-order cones (spectral) and τκ, for symmetric problems with
  orthant or SOC rows: parity set iterations 993 → 849; larger gravity
  37 → 22 (−16% native); csdr3 MPFR256 57 → 36; sched SOCPs now all Solved.
  Pure PSD problems are unchanged. At its pinned 1e-8 tolerance csdr3 stops
  earlier with a larger objective error (2.9e-2 versus 1.6e-3); at a matched
  1e-12 tolerance it needs 79 instead of 103 iterations at equal time.
- Centrality corrections run on the cone pool (bitwise identical): csdr3
  MPFR256 −2.7% at 1e-8 and at 1e-12, four threads. Receipts count accepted
  correctors and time their right-hand sides and step lengths.
- Iterative refinement of the constant and affine right-hand sides shares
  one two-column correction solve, and on the parallel Float64 row plan one
  residual pass (−3–4% on the free-λ g0 SOCP and gravity in three alternating
  runs on a loaded host).
- Exact products: GEMM, congruence, quadratic and bilinear residue kernels
  share one CRT accumulator; the local SOC arrow Schur is one exact residue
  product over compact row supports; ordinary square GEMMs of side ≥ 12 use
  the residue kernel at ≥ 1024 bits; solver workspaces are reused. csdr3
  MPFR256: −13.1% at four threads and −26% at one thread with identical
  points, at +36–40% peak RSS at four threads (+6% at one).

- Binary64 local/shared SOC arrow Schur assembly streams each leaf once with
  fixed 1024-leaf partials summed in chunk order (thread-count invariant):
  84 → 4.4 ms per factorization on 106k leaves, border 16.

### Changed (regularization contract; approved 2026-10-07)

- The shared-SOC arrow eliminates each leaf's cone block before its single
  primal column, whose pivot `P_jj + aᵀH⁻¹a` is positive; that column keeps
  its true diagonal instead of the static shift. Any factorization failure
  escalates as before and restores the shift. Synthetic free-multiplier g0
  SOCP: 60 → 15 iterations, wrong objective (6e-5) → optimal.

### Code structure (bitwise-identical solves)

- The IPM driver is SDPX's own staged loop (`evaluate`, `terminate`,
  `scale`, `direction`, `step_length`, `finish`) with an explicit
  `IterationState` and control-flow `Flow`; the Hypatia-style curve search is
  a `CurveSearch` value instead of loose options. All 49 parity cases (46
  Float64 benchmark problems, ising11 MPFR512, csdr3 MPFR256, g0 cases) give
  bitwise-identical x, s, z, status and iterations.
- SDPX banner and presolve report (constraints removed, variables fixed,
  cones reduced); crate authors are "SDPX contributors"; upstream attribution
  moves to `NOTICE` and `provenance/`; upstream personal TODO notes removed.

### Removed

- `shared_soc_max_bytes` setting: the shared-SOC arrow uses the common
  512 MiB arrow workspace cap (the former default). Settings files that set
  it are rejected as unknown fields.
- Runtime re-validation of solver-built KKT shapes and pivot signs in the
  arrow and dense-block backend constructors (now `debug_assert!`).

### Build

- Without an `sdp-*` provider feature, `build.rs` links Accelerate on macOS
  and the system dynamic OpenBLAS on other Unix targets (`SDPX_BLAS_LINK=none`
  defers to RUSTFLAGS, `OPENBLAS_LIB_DIR` adds a search path); `faer-sparse`
  is a default feature, so a plain `cargo build` produces the tuned backend.

## [0.9.1] - 2026-10-06

Mixed Λ27 at 1024 bits, 32 threads per node: full solve on 4 nodes 1369 s
(0.9.0: 1608 s; SDPB 2592 s), 1 node 2106 s (SDPB 4014 s). Same-allocation
3-iteration A/B of the release head against the pre-repair head: 4 nodes
on par, 1 node +2.4% (removed refinement prediction, partly offset by
residue contributions). These SDPX runs were not audited, and the frozen
0.9.1 baseline's Λ27 point fails the original-coordinate 1e-30 audit (dual
residual 1.475e-23), so the SDPB comparison is not yet at matched accuracy
(see the plan's known failures).

### Fixed

- MPFR sparse products (pooled lanes, MPI-sharded products and residual
  products) now use exactly the CSC gemv arithmetic. In 0.9.0 a solve's
  point depended on the thread count for sampled MPFR problems.
- The aligned MPI exchange republishes the scaled values of rows that hold
  sampled linear entries outside zero blocks; before, non-owner ranks read
  zero there and refinement had to correct the first solve.
- Rollback to the accepted iterate refreshes residuals before the reduced
  convergence test; checkpoint readers reject nonfinite or nonpositive
  homogenization/scaling values; cone dimensions and parameters are
  validated once for all frontends (the C ABI keeps its last result when an
  update is rejected); empty arrow borders are handled under MPI.
- Refinement no longer predicts stalls across right-hand sides or
  factorizations (each right-hand side refines on its own residuals, as in
  Clarabel). This costs some MPFR solve time on one node.
- Sampled block files parse within `--threads` instead of every core.

### Performance

- Exact residue products for generic arrow leaf contributions when a rank
  holds at least one leaf per worker (Λ27 1 node: contributions 35 → 22 s).

### Performance

- Generic arrow leaves skip border columns they are not coupled to (Y
  columns, Schur contributions and solve dots), cutting refactor work about
  10% on mixed Λ27; points are unchanged.
- Sampled JSON block files are parsed in parallel (Λ11 load 0.30 → 0.07 s).
- MPI: condensed scaling and the sampled products share one block
  partition; prepare/recover/residual keep rank-local rows and exchange once,
  and the sampled linear part is sharded. Mixed Λ27 (1024 bits, 4 nodes ×
  32 threads, same allocation): 3 iterations 124.8 → 117 s (−6%).
- MPI cone partition balances measured per-cone scaling cost (SVD CPU per
  rank 148–202 s → 168–182 s), and sampled Grams are exchanged as packed
  upper triangles (`sync` 7.7 → 4.9 s); together about −3% more.
- Arrow border solve splits its forward sweep over the pool and leaf
  back-substitution splits its row couplings (both bitwise identical):
  Λ27 4 nodes 113–115 → 109 s, 8 nodes 103–104 → 97–98 s.
- Arrow contributions update the border Schur in parallel inside one pass
  over all owned leaves (no serial per-leaf apply), and a leaf whose factor
  outweighs an even per-thread share splits it over the pool. Bitwise
  identical; Λ27 1 node 192 → 181 s, 4 nodes −3%.

## [0.9.0] - 2026-10-04

### Performance: SOC elimination, dense panels, distributed arrow (2026-10-04)

- The condensed form eliminates second-order cones of dimension ≤ 16 through
  the explicit NT factor W⁻¹, so orthant and small SOC rows form one Gram
  BᵀB (dense-column SYRK plus a sparse pair plan; exact per entry at MPFR).
  The condensed shared-SOC arrow is no longer selected there; the augmented
  shared-SOC arrow is unchanged. g0 medium: Float64 0.20 → 0.024 s (MOSEK
  0.029 s), 256-bit 6.65 → 2.55 s, 256-bit audit still accepted.
- Binary64 products with A use a dense BLAS panel for columns at least a
  quarter full, in residuals and condensed solves, at every thread count.
- MPFR CSC products accumulate each long output row/column exactly, rounded
  once; MPFR panel-only orthant rows use a cached exact residue congruence.
- The generic arrow computes leaf contributions on the fly instead of storing
  them, parallelizes leaf columns, sizes its cap by KKT storage, and under
  MPI distributes leaves across ranks (border summed in rank order; exact
  refinement residual rows split by work). Λ27 1024-bit: ~670 → ~50 s per
  iteration on one node.
- Sampled operators fold unmatched one-dimensional blocks lying in orthant
  rows into the linear rows instead of dropping the factored operator.

### Simplification (2026-10-04)

- Removed the diagnostic `SDPX_TRACE_IR` and `SDPX_SERIAL_QDLDL` environment
  switches. Receipt timers use one `receipt::start/finish` form throughout.
- Sampled forward/adjoint pair kernels are shared between the serial and
  split paths instead of being written out per path; points are identical.
- `docs/ARCHITECTURE.md` now describes the design only; measurements live in
  the plan and journal.
- Removed the opt-in `snapshot` feature (KKT capture/replay, the `kkt_replay`
  example and `Scalar::scalar_exact_{encode,decode}`) and the `bench` feature
  with its test-only micro-benchmarks. Neither was part of any workflow.
- Removed dead internals: `DirectLDLSolver::offset_values` and the QDLDL
  method behind it, `Variables::rescale`, the unused `MultiplyGEMV`/`xgemv`
  chain, the unused `SVDEngineAlgorithm` selector, the default
  `KKTSolver::solve_many` column loop, the `AutoDirectLDLSolver` and
  `SpecializedLDL` wrappers, and the `cfg-if` and ffi `serde_json`
  dependencies. LDL backend selection now lives in `kkt/ldl/config.rs`.
- Removed leftover `#[allow(unused...)]` attributes and redundant nested
  blocks in the CLI; the build is warning-free with and without `faer-sparse`.
- Primitive `Scalar` math (`mul_add`, `sqrt`, ...) is `#[inline]` across the
  crate boundary. Release (thin LTO) already inlined it; non-LTO builds (the
  `fast` profile, downstream crates) ran the Float64 Schur kernels through a
  call per FMA. Results are bitwise identical.
- Consumed conic and sampled JSON transfer owned inputs into setup; CSC
  validation is shared, and exports stream through a buffered writer.
- KKT storage has one authoritative CSC. Dense-block refactors read it,
  condensed assembly writes its primal prefix, and dense Schur destinations
  are computed instead of stored. Exact residual rows retain incoming mirrors
  only. Sampled RHS snapshots and generic arrow contributions store one triangle.
- MPFR SVD reuses existing input/output storage, including caller Vt for
  compact tall/square factors. HSD solutions use their batch output directly,
  with RHS conic slices reused as step scratch.
- SVD reuses the shifted-QR quotient, and Ruiz skips norm work on an empty
  quadratic matrix. Both remove redundant computation with identical points.
- MPFR empty quadratic forms skip zero arithmetic for finite operands;
  nonfinite behavior and Float64 arithmetic are unchanged.
- Equality plus one MPFR orthant reuses the existing parallel cone chunks.
  Matched release gravity256/four-thread solves improve 5.70% small and 4.25%
  larger, with identical points and original-coordinate audits passing.
- Float64 local-bound leaf solves use disjoint solution slots for forward
  intermediates, removing their separate RHS work buffer.
- Parallel arrow refactors accumulate diagnostic regularization counts
  without a per-leaf counter vector and use `try_for_each` without collecting
  unit results.
- Leaf coupling scratch stores only its coupled suffix. Exact refinement
  residuals borrow and restore the mutable point instead of copying it.
- Higher-order sampled inverse adjoints write directly to output, removing
  their persistent quadratic buffer. Scalar projections and fallback writes
  are preserved; a768-bit matrix SDP matches its full accepted point/audit.
- CRT prime workers borrow one immutable output-index slice, removing their
  cloned index arrays. Ising512 complete points and original audit match.
- CRT accumulation compacts dead product residues in place, removing its
  separate residue buffer. Full Lambda19/768 and gravity256 points remain
  identical, with bound original-coordinate audits passing.
- Single-product diagonal scratch and balanced residue multiplication improve
  larger gravity256 by3.41%; small improves0.92%, Ising512 regresses0.66%.
  All12 matched full points and bound original audits pass.
- Declined slice-dot accumulations follow the generic dot's filtered FMA
  fallback, preserving its nonfinite and underflow zero behavior.
- Exact-dot classification handles regular pairs first. Matched gravity256
  release solves improve2.87% small and regress0.41% larger; full points and
  original-coordinate audits are preserved.
- Input validation stays at construction boundaries; sampled setup trusts its
  internally built CSC. Exact norms use the slice accumulator without pointer
  staging. PSD scaling reuses its second input for the lower factor, and leaf
  single-RHS buffers allocate only when called.
- Sampled scalar adjoints skip unused matrix panels. PSD scaling reuses dead
  SVD singular-value scratch for rounded roots shared by R and Rinv.
- Sampled setup releases numerical A before allocating initial residual and
  variable work, reducing their overlap without changing persistent storage.
- Sampled condensed setup also releases duplicate retained coefficient values
  after installing the factored operator; its CSC pattern remains available.
- Narrow MPFR scalar FMA uses exact stack arithmetic with one rounding;
  matched release gravity256 runs improve by 2.24% on the smaller case.
- Narrow two-product FMMA improves matched release Ising256 by 2.87%, with
  identical points. PSD synchronization copies only its authoritative triangle.
- MPFR eigenvalues-only requests omit unused reflector storage. PMP generated
  bases store only the Cholesky triangle; converted output stays identical.
- Exact diagonal congruences pack upper partial residues and bound CRT groups,
  reducing active scratch while retaining exact accumulation and one rounding.
- Diagonal congruences use the actual scaling spread instead of a duplicate
  fixed reserve. Matched gravity256 solves improve3.48% small/4.22% larger,
  with full audited point identity. Row blocks use one exact product and
  tile-sized scratch, removing the unused second buffer.
- Owner MPI steps reuse constant-RHS slack scratch for offsets; the frozen
  two-rank solve preserves complete points and original-coordinate audits.
- PMP conversion writes checked decimal coefficients directly and reuses one
  output row buffer per block, reducing allocations with identical output.
  Unchanged reduced prefactors and sample scalings borrow the original values,
  removing repeated parsing and duplicate vectors.
- Bound Schur diagonals reuse solve scratch, removing a duplicate MPFR
  vector and recurring Float64 temporary allocations.
- Float64 bound residuals borrow contiguous primal ranges, and one-RHS panel
  products use GEMV. Matched release gravity solves improve at unchanged
  convergence rules and accepted original-coordinate audits; see the journal.
- New [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); README, AGENTS.md and the
  plan point to it. Performance decisions and pending trials stay in the plan
  and journal.

### Earlier unreleased changes

- New KKT backends `local_bounds` (LPs with bound rows; packed faer kernels in
  binary64) and `shared_soc_arrow` (SOC3 leaves around a small shared border).
- Frontends compile Float64 plus MPFR 128/256/512/768/1024 by default;
  `all-precisions` restores every 64-bit width up to 2048.
- Integration tests are one binary (`--test it`).
- PSD scaling reports a non-converged SVD as `NumericalError` instead of
  panicking; a failed eigensolve in the step length gives a zero step.
- Presolve's exact redundant-equality elimination has an operation budget.
- Removed the `SDPX_DUMP_KKT`, `SDPX_DUMP_CONE`, `SDPX_FUSED_REDUCED` and
  `SDPX_RNS_OPS` switches (the last was slower where measured); the remaining
  diagnostics use `SDPX_RECEIPT` and `SDPX_PROFILE`.
- Checkpoint/restart: `--checkpoint FILE [--checkpoint-every N]`,
  `--restart FILE`. A file restarts the same problem exactly, or hot-starts a
  nearby problem of the same structure (e.g. the next point of a scan).
- Opt-in `tol_dual_qnorm`: audit-aligned dual residual `‖r_d‖∞/(1+‖q‖∞)`.
- MPI: the MPICH ABI (MPICH, Intel MPI, MVAPICH) is supported alongside
  OpenMPI.
- `sdp-openblas` builds OpenBLAS with `USE_LOCKING=1`; the default
  single-threaded build was not safe for concurrent calls from the solver
  pool and could give wrong multithreaded results.

## [0.8.0] — 2026-09-26

A performance release for large high-precision SDPs (conformal bootstrap),
multithreaded and multi-node runs, and for nonsymmetric cones and binary64.
Unless noted, changes keep results bitwise identical to the previous build.
Every non-bitwise change was accepted only after independent audits.

### Performance: high-precision SDP

- **Exact residue-number-system BLAS kernel** (`rns_blas`). It serves
  congruences, Schur products and sampled-operator products. Products
  accumulate exactly across primes and round once. Features:
  - thread-local `gemm` packing;
  - streamed CRT;
  - prime-range splitting for heavy blocks.
- **Iterative refinement:**
  - Corrections predicted to stall are skipped, measured per factorization.
  - Residual evaluation is skipped when a stall is predicted.
  - A persistent stall floor carries across factorizations.
- **Accuracy fix for large bootstrap SDPs:** equilibration bounds now scale
  with precision, and the inner refinement uses an exact residual. Λ19 spins
  0–50 now solves at 768 bits; it failed before.
- **SDPB-style per-block workers** when threads outnumber blocks. Pool
  workers are pinned when the affinity mask matches.
- **Arrow LDLᵀ:**
  - When the pool has spare threads, the leaf refactor, the L⁻¹B panels and
    the dense leaf factor run over columns in parallel.
  - A single large dense leaf is admitted to the arrow backend; it no longer
    falls back to scalar sparse LDL.
- **Less serial work on the control thread** (it was 20–23% of wall time;
  now roughly halved). Now on the solver pool:
  - long vector operations;
  - linear-part products;
  - componentwise error accumulation;
  - initialization cone margins.
  The exact inner residual is partitioned by entry count.
- **Certified binary64 step-length eigenvalue** (not bitwise; audited). The
  PSD step length needs only λmin. It is computed in binary64 with a
  rigorous backward-error bound and falls back to full precision when not
  certified. This removes the 768-bit eigensolve from the step phases.
- The SVD rotation replay, the largest cone-scaling kernel, is offered to
  idle workers. Its rotation log and replay buffer are reused per thread.
- **Allocation-free kernel reuse.** The residue kernel reuses per-thread
  buffers (encodings, scratch, CRT accumulators), and a split call encodes
  operand rows in parallel. On glibc Linux the CLI raises malloc's `mmap`
  and trim thresholds, so large buffers are not remapped on every call:
  Λ19 at 32 threads −4.8%.
- **Exact info norms** (not bitwise in reported norms): for MPFR they are
  computed from exactly accumulated squares.

### Performance: nonsymmetric cones and binary64

- **Exponential and power cones.** Every backtracking trial is screened in
  binary64 with a rigorous error bound. Only near-boundary trials evaluate
  the high-precision `log`/`exp`. With 64 or more nonsymmetric cones, step
  lengths run over cones in parallel, then are confirmed. Barrier
  evaluations run in parallel and are summed in the original order. At 256
  bits: power-cone problem 7.4 → 3.8 s, exponential 2.25 → 1.92 s.
- **binary64 KKT.** With the `faer-sparse` feature, high-fill factorizations
  (≥1e8 flops) use faer's supernodal multithreaded LDLᵀ; small ones keep
  QDLDL. On a sparse LP: 24.2 → 3.7–4.8 s.
- The vector pool also serves native floats (vectors of 65,536 entries or
  more).

### Fixes: binary64 accuracy

Three binary64 paths had inherited choices made for MPFR speed; each lost
accuracy near convergence. MPFR results are unchanged (bitwise).
- The condensed PSD scaling applies `H` and `H⁻¹` through the NT factor, in
  two congruences, instead of the squared `G = WᵀW`. Squaring costs cond(W)²
  of accuracy.
- Iterative refinement no longer predicts stalls in binary64. As upstream,
  each right-hand side stops on its own convergence or measured stall. A
  skipped correction left an unrefined direction from an ill-conditioned
  factorization, which broke primal feasibility.
- `Δs` uses the cones' `Hs·Δz` in binary64, not the KKT solver's product.

Results:
- The `dim2_signed_parities_ruiz_f64` integration test passes again.
- The Float64 `medium` benchmark now ends `Solved` in 18 iterations (was
  `AlmostSolved`, 19). Its external dual residual improves from 2.85e-6 to
  1.92e-6, but still exceeds the audit's 1.75e-6 (see Known limitations).

### MPI (owner-partitioned path)

- The layout balances a cubic work estimate: LPT, then move/swap
  refinement.
- Fused reduced-refinement passes: one all-gather per inner pass instead of
  two synchronizing rounds.
- Each collective's site / operation / length agreement is now one vector
  allreduce; allreduce count −85%.
- New `all_gather` collective.
- Collectives called from a non-control thread abort with a backtrace.
- Transport note: on clusters where OpenMPI's `openib` BTL loses or
  corrupts messages (observed with OpenMPI 4.1.4 without UCX), use
  `--mca btl self,vader,tcp`. SDPX's wire checks report corrupted payloads.

### Diagnostics

- Receipts record per-phase process CPU and control-thread CPU (`cpu_s`,
  `serial_s`) and per-site MPI entry time.
- `SDPX_RECEIPT_ALL_RANKS=1` writes one receipt per rank.
- `SDPX_TRACE_IR` traces inner refinement passes.
- Default-start stages and SVD stages are timed.

### Structure

- The repository publishes only the solver: benchmark inputs, harnesses and
  archived plans are no longer tracked (the tracked tree drops from 11.6 MB
  to 2.8 MB). The README is rewritten around Rust usage. A new
  `bootstrap` example solves a `pmp2sdp` directory at 768 bits.
- Solver modules were reorganized into a flat, responsibility-based layout,
  with dead code removed. The owner-partitioned MPI implementation is gated
  on the `sdp` feature.

### Results (768 bits, audited)

| Problem | 0.7 | 0.8 | SDPB |
|---|---|---|---|
| Λ19, 32 threads | 318 s | 102–106 s | 204 s |
| Λ19, 64 threads | — | 102 s | 153 s |
| Λ19 spins 0–50, 1 node × 52 threads | fails | 238 s | 328 s (64 ranks) |
| Λ19 spins 0–50, 2 nodes, 16 ranks × 8 threads | — | 239 s | — |

### Known limitations

- High-precision LP/SOCP are limited by serial sparse LDLᵀ: faer does not
  support MPFR.
- On the bootstrap SDPs above, two nodes are not faster than one well-used
  node. Per-block phases stop scaling beyond about two threads per block.
- The Float64 `medium` benchmark fails its external 1e-6 audit narrowly
  (dual residual 1.92e-6 > 1.75e-6), although the solver reports `Solved`.

## [0.7.0]

Initial Rust release of SDPX: native CLI, Rust API, versioned C ABI, MPFR
arithmetic, sampled SDPB input and the owner-partitioned MPI path.
