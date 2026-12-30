//! Cached, structurally weighted cone scheduling. Every task owns disjoint
//! cone state and row slices; joining a phase is its only synchronization.
use super::*;
use crate::algebra::CscMatrix;

pub(super) struct ConeThreading {
    pub(super) pool: std::sync::Arc<rayon::ThreadPool>,
    // KKT may widen the shared pool; cone planning keeps its original width.
    pub(super) cone_workers: usize,
    pub(super) cone_chunk: usize,
    pub(super) lanes: Vec<Lane>,
    pub(super) sym_step_lanes: Vec<Lane>,
    // Inner (within-cone) work re-offered to the ambient pool only pays
    // when the cone budget has spare workers beyond its lanes.
    pub(super) inner_parallel: bool,
    // Ways per lane (and per cone, for the scaling job queue) for
    // split-capable kernels inside a cone (residue congruences), planned
    // from the structural costs by `planned_ways`.
    pub(super) lane_ways: Vec<usize>,
    pub(super) step_lane_ways: Vec<usize>,
    pub(super) cone_ways: Vec<usize>,
    // Paired joins of two independent operations (e.g. the two cone
    // Choleskys) need only one stealer, so they activate with any spare
    // cone worker — a weaker condition than `inner_parallel`.
    pub(super) paired: bool,
    // Binary64 cone phases too light to pay for workers (see `build`).
    pub(super) light: bool,
    // Slowest cone of the last scaling phase (ns): how long idle workers
    // wait for inner items to be posted (see `update_scaling`).
    pub(super) slowest_cone: std::sync::atomic::AtomicU64,
    // Last measured seconds (f64 bits) of each step lane in the queued
    // affine [0] and combined [1] step bounds.
    pub(super) step_costs: [Vec<std::sync::atomic::AtomicU64>; 2],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Lane {
    cone_start: usize,
    row_start: usize,
}

// Conservative initial launch threshold, expressed in scalar work units.
// Costs depend only on dimensions and precision, never on problem identities.
const MIN_LANE_WORK: u128 = 4096;
// Initial KKT admission cutoff in precision-weighted neighbor products.
// Much more work is needed to amortize extra workers for short KKT phases.
const MIN_KKT_WORK: u128 = 8 << 20;
// Binary64 work (`cone_cost` units) of one cone lane: about a millisecond.
const F64_LANE_WORK: u128 = 1 << 20;

fn cone_cost<T: FloatT>(cone: &SupportedCone<T>) -> u128 {
    let dimension_cost = match cone {
        SupportedCone::PSDTriangleCone(k) => (k.n as u128).saturating_pow(3),
        // Matrix-free ORE uses O(n^3) Hessian products; factored builds S₀ of order n(n+1).
        SupportedCone::OpRelEntropyCone(k) => {
            if k.matrix_free() {
                12u128.saturating_mul((k.n as u128).saturating_pow(3))
            } else {
                ((k.n * (k.n + 1)) as u128).saturating_pow(3) / 2
            }
        }
        SupportedCone::HermitianOpRelEntropyCone(k) => {
            ((2 * k.d * k.d) as u128).saturating_pow(3) / 2
        }
        // Matrix-free ORL uses O(k^3 + n^3) LimitKernels; factored builds S₀ of order mk + k(k+1).
        SupportedCone::OpRelEntropyLimitCone(c) => {
            let k = c.n - c.m;
            if c.matrix_free() {
                16u128.saturating_mul(
                    (k as u128)
                        .saturating_pow(3)
                        .saturating_add((c.n as u128).saturating_pow(3)),
                )
            } else {
                ((c.m * k + k * (k + 1)) as u128).saturating_pow(3) / 2
            }
        }
        _ => cone.numel() as u128,
    };
    let words = ((T::precision_bits() + 63) / 64) as u128;
    dimension_cost.saturating_mul(words.saturating_mul(words))
}

impl ConeThreading {
    pub(super) fn new<T: FloatT>(
        cones: &[SupportedCone<T>],
        requested: usize,
        kkt: Option<(&CscMatrix<T>, &CscMatrix<T>)>,
        assembly: Option<u128>,
    ) -> Result<Option<Self>, rayon::ThreadPoolBuildError> {
        Self::build(cones, requested, kkt, assembly)
    }

    // Scale heavy PSD cones first. Whole cones remain independent; workers
    // pull the next largest job instead of waiting for a fixed lane's tail.
    // Workers left without a job help the running cones (see below).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn update_scaling<T: FloatT>(
        &self,
        cones: &mut [SupportedCone<T>],
        s: &[T],
        z: &[T],
        mu: T,
        tail: Option<&crate::algebra::TailJobs<'_>>,
        skip: impl Fn(usize, &Range<usize>) -> bool,
        measured: &[std::sync::atomic::AtomicU64],
    ) -> Option<bool> {
        let workers = self.pool.current_num_threads();
        if cones.len() < 2
            || !cones.iter().any(|c| {
                matches!(
                    c,
                    SupportedCone::PSDTriangleCone(_)
                        | SupportedCone::OpRelEntropyCone(_)
                        | SupportedCone::OpRelEntropyLimitCone(_)
                        | SupportedCone::HermitianOpRelEntropyCone(_)
                )
            })
        {
            return None;
        }
        let has_board = cones.iter().any(|c| match c {
            SupportedCone::OpRelEntropyCone(_) | SupportedCone::OpRelEntropyLimitCone(_) => true,
            SupportedCone::PSDTriangleCone(k) => T::IS_MPFR && k.n > 8,
            _ => false,
        });
        let mut row = 0;
        let mut jobs: Vec<_> = cones
            .iter_mut()
            .zip(&self.cone_ways)
            .enumerate()
            .filter_map(|(i, (cone, &ways))| {
                let rows = row..row + cone.numel();
                row = rows.end;
                (!skip(i, &rows)).then_some((cone_cost(cone), cone, rows, ways, measured.get(i)))
            })
            .collect();
        // Use only this shard in the grain estimate. A global plan can
        // reserve a core for cones that execute only on a remote rank.
        let sharded = T::IS_MPFR && jobs.len() < self.cone_ways.len();
        if sharded {
            let costs: Vec<_> = jobs.iter().map(|job| job.0 as f64).collect();
            for (job, ways) in jobs
                .iter_mut()
                .zip(crate::algebra::planned_ways(&costs, workers))
            {
                job.3 = ways;
            }
        }
        jobs.sort_unstable_by_key(|job| job.0);
        // Cones at or below this cost (e.g. PSD(2..4), SOC, orthant) are popped
        // in small batches under a single mutex lock so thousands of tiny cones
        // do not serialize on the queue lock or per-cone timers/atomics.
        let small_cutoff = {
            let words = T::precision_bits().div_ceil(64) as u128;
            64u128.saturating_mul(words.saturating_mul(words))
        };
        let total = jobs.len();
        let jobs = std::sync::Mutex::new(jobs);
        let done = std::sync::atomic::AtomicUsize::new(0);
        let start = std::time::Instant::now();
        let wait = std::time::Duration::from_nanos(
            self.slowest_cone.load(std::sync::atomic::Ordering::Relaxed),
        );
        let slowest = std::sync::atomic::AtomicU64::new(0);
        // With more workers than cones (owner ranks: a few cones per
        // component), idle helpers also run pending pool tasks: the running
        // cones' inner splits and other owners' queue items wait in Rayon
        // deques, which a spinning worker never steals from. With at least
        // one cone per worker the idle tail is short, and a stolen split
        // half leaves its cone's thread stealing other cones' pieces while
        // it waits (Λ35 plain, 72 cones on 64 workers: scale cones
        // 0.337 → 0.375 s/it), so those helpers only spin.
        let steal = workers > total;
        // A worker without a queued cone helps the running cones' posted
        // inner items (SVD rotation replay rows), largest post first: the
        // slowest cone otherwise sets the phase alone. A worker item that
        // starts nested in an item of this queue (stolen by a thread blocked
        // in a cone's inner join) returns at once instead of starting
        // another whole cone; the outer item still drains the queue. Owner
        // cone sets share one pool, so an item of another owner's queue
        // must run, or that owner's cones would keep a stale scaling.
        let queue = &jobs as *const _ as usize;
        Some(self.pool.install(|| {
            (0..workers)
                .into_par_iter()
                .map(|_| {
                    let outer = SCALING_ITEM.with(|c| c.get());
                    if outer == queue {
                        return true;
                    }
                    SCALING_ITEM.with(|c| c.set(queue));
                    struct Leave(usize);
                    impl Drop for Leave {
                        fn drop(&mut self) {
                            SCALING_ITEM.with(|c| c.set(self.0));
                        }
                    }
                    let _leave = Leave(outer);
                    let mut ok = true;
                    let mut batch = Vec::new();
                    loop {
                        batch.clear();
                        {
                            let mut guard = jobs.lock().unwrap();
                            let Some(top) = guard.last() else {
                                break;
                            };
                            if top.0 > small_cutoff || top.3 > 1 {
                                batch.push(guard.pop().unwrap());
                            } else {
                                let take = (guard.len() / (workers * 4)).clamp(1, 64);
                                let start_idx = guard.len() - take;
                                batch.extend(guard.drain(start_idx..));
                            }
                        }
                        if batch.len() == 1 {
                            let (_, cone, rows, ways, clock) = batch.pop().unwrap();
                            let _offer = has_board
                                .then(sdpx_arithmetic::inner_parallel::board::Offer::enter);
                            let extra = sharded && steal && ways > 1;
                            let _inner = (self.inner_parallel || self.paired || extra).then(|| {
                                sdpx_arithmetic::inner_parallel::Guard::enter_levels(
                                    self.inner_parallel || extra,
                                    self.paired || extra,
                                )
                            });
                            let began =
                                (has_board || clock.is_some()).then(std::time::Instant::now);
                            ok &= crate::algebra::with_split_hint(ways, || {
                                cone.update_scaling(&s[rows.clone()], &z[rows], mu)
                            });
                            if let Some(began) = began {
                                let ns = began.elapsed().as_nanos() as u64;
                                if let Some(clock) = clock {
                                    clock.store(ns, std::sync::atomic::Ordering::Relaxed);
                                }
                                slowest.fetch_max(ns, std::sync::atomic::Ordering::Relaxed);
                            }
                            if has_board {
                                done.fetch_add(1, std::sync::atomic::Ordering::Release);
                            }
                        } else {
                            let count = batch.len();
                            for (_, cone, rows, _, clock) in batch.drain(..).rev() {
                                let began = clock.map(|_| std::time::Instant::now());
                                ok &= cone.update_scaling(&s[rows.clone()], &z[rows], mu);
                                if let (Some(clock), Some(began)) = (clock, began) {
                                    clock.store(
                                        began.elapsed().as_nanos() as u64,
                                        std::sync::atomic::Ordering::Relaxed,
                                    );
                                }
                            }
                            if has_board {
                                done.fetch_add(count, std::sync::atomic::Ordering::Release);
                            }
                        }
                    }
                    // Out of cones: help the running cones' posted items (SVD
                    // replays start late in a cone), else run the caller's
                    // tail jobs, until all are scaled, but never longer than
                    // the last phase's slowest cone past the start or the
                    // last helped item: a thread that stole this item while
                    // blocked inside a cone would otherwise wait for that
                    // cone forever. A cone that keeps posting keeps its
                    // helpers: a fixed deadline left the ORE cone of a slower
                    // phase to run alone (one_L12/128, T=4: 1.66 s helped,
                    // 2.97 s after its helpers left at 1.08 s).
                    if !has_board {
                        while tail.is_some_and(|tail| tail.run_one()) {}
                        return ok;
                    }
                    let mut deadline = start + wait;
                    let mut idle_spins = 0u32;
                    loop {
                        if sdpx_arithmetic::inner_parallel::board::help() {
                            deadline = deadline.max(std::time::Instant::now() + wait);
                            idle_spins = 0;
                            continue;
                        }
                        if tail.is_some_and(|tail| tail.run_one()) {
                            idle_spins = 0;
                            continue;
                        }
                        if done.load(std::sync::atomic::Ordering::Acquire) == total
                            || std::time::Instant::now() >= deadline
                        {
                            break;
                        }
                        if steal && matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
                            idle_spins = 0;
                            continue;
                        }
                        // Back off from brief spin -> yield -> short park so idle
                        // helpers on 64-core pools do not burn millions of kernel
                        // sched_yield context switches waiting for the last cone.
                        idle_spins = idle_spins.saturating_add(1);
                        if idle_spins <= 16 {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                        } else if idle_spins <= 24 {
                            std::thread::yield_now();
                        } else {
                            let us = ((idle_spins - 24).min(4) as u64) * 50;
                            std::thread::sleep(std::time::Duration::from_micros(us));
                        }
                    }
                    ok
                })
                .reduce(|| true, |a, b| a && b)
        }))
        .inspect(|_| {
            self.slowest_cone.store(
                slowest.load(std::sync::atomic::Ordering::Relaxed),
                std::sync::atomic::Ordering::Relaxed,
            )
        })
    }

    fn build<T: FloatT>(
        cones: &[SupportedCone<T>],
        requested: usize,
        kkt: Option<(&CscMatrix<T>, &CscMatrix<T>)>,
        assembly: Option<u128>,
    ) -> Result<Option<Self>, rayon::ThreadPoolBuildError> {
        let budget = crate::solver::core::worker_budget(requested);
        let single_orthant = matches!(cones, [SupportedCone::NonnegativeCone(_)]);
        let single_zero = matches!(cones, [SupportedCone::ZeroCone(_)]);
        let orthant_size = cones
            .iter()
            .find(|c| matches!(c, SupportedCone::NonnegativeCone(_)))
            .filter(|_| {
                cones.iter().all(|c| {
                    matches!(
                        c,
                        SupportedCone::ZeroCone(_) | SupportedCone::NonnegativeCone(_)
                    )
                }) && cones
                    .iter()
                    .filter(|c| matches!(c, SupportedCone::NonnegativeCone(_)))
                    .count()
                    == 1
            })
            .filter(|c| c.numel() > 0)
            .filter(|_| single_orthant || T::IS_MPFR)
            .map(|c| c.numel());
        let has_psd = cones
            .iter()
            .any(|cone| matches!(cone, SupportedCone::PSDTriangleCone(_)));
        let has_heavy_inner = has_psd
            || cones.iter().any(|cone| {
                matches!(
                    cone,
                    SupportedCone::OpRelEntropyCone(_)
                        | SupportedCone::OpRelEntropyLimitCone(_)
                        | SupportedCone::HermitianOpRelEntropyCone(_)
                )
            });
        if budget <= 1
            || cones.is_empty()
            || (kkt.is_none()
                && cones.len() < 2
                && !single_orthant
                && !single_zero
                && !has_heavy_inner)
        {
            return Ok(None);
        }
        let mut prefix = Vec::with_capacity(cones.len() + 1);
        prefix.push(0_u128);
        for cone in cones {
            prefix.push(prefix.last().unwrap().saturating_add(cone_cost(cone)));
        }
        let total = *prefix.last().unwrap();
        // Preserve the measured PSD admission. Materialized PSD A columns
        // do not describe the condensed factor's work.
        let cap = useful_width(cones, kkt.map(|(_, a)| a.n), assembly);
        let cone_workers = budget
            .min(cap)
            .min(if single_orthant {
                cones[0].numel()
            } else {
                budget
            })
            .min((total / MIN_LANE_WORK).min(usize::MAX as u128) as usize);
        let cone_workers = if cones.len() < 2 && !single_orthant && !single_zero && !has_heavy_inner
        {
            1
        } else {
            cone_workers.max(1)
        };
        // Squared column-neighbor counts estimate Gram/initial factor work
        // from the validated, preprocessed CSC pattern without another AMD
        // ordering or a dense allocation. This is a proxy, not a fill count.
        let kkt_workers = if has_psd {
            0
        } else {
            let words = T::precision_bits().div_ceil(64) as u128;
            let work = kkt.map_or(0, |(p, a)| {
                a.colptr
                    .windows(2)
                    .zip(p.colptr.windows(2))
                    .fold(0u128, |work, (a, p)| {
                        let neighbors = (a[1] - a[0]) as u128 + (p[1] - p[0]) as u128;
                        work.saturating_add(neighbors.saturating_pow(2))
                    })
            });
            (work.saturating_mul(words * words) / MIN_KKT_WORK).min(budget as u128) as usize
        };
        // Binary64 cone kernels do not split inside a cone, so lanes save at
        // most the work outside the largest cone, and a worker woken for a
        // short phase runs on a core a load-following governor keeps at a
        // low clock (x86, conservative governor: arch0 at 16 threads 2.76 s
        // against 1.47 s with its one PSD cone on the solve thread; journal
        // 2026-10-18). Binary64 lanes pay when that saving is a fifth of the
        // work and the cones hold two F64_LANE_WORK (medium: four smaller
        // cones overlap the largest). Otherwise (`light`) PSD phases stay
        // serial and the pool stays only if the KKT factor runs on it
        // (`CompositeCone::release_idle_pool`).
        let lone_large_f64_psd = !T::IS_MPFR
            && cones
                .iter()
                .any(|c| matches!(c, SupportedCone::PSDTriangleCone(k) if k.n >= 128));
        // Binary64 ORE / ORE-Limit cones of order >= 8 split their S₀ assembly,
        // divided differences, and speculative step trials across the pool, so
        // they must never be flagged `light` (which would drop the idle pool).
        let has_large_f64_ore = !T::IS_MPFR
            && cones.iter().any(|c| match c {
                SupportedCone::OpRelEntropyCone(k) => k.n >= 8,
                SupportedCone::OpRelEntropyLimitCone(k) => k.n >= 8,
                _ => false,
            });
        let light = !T::IS_MPFR
            && orthant_size.is_none()
            && !single_zero
            && !lone_large_f64_psd
            && !has_large_f64_ore
            && {
                let largest = cones.iter().map(cone_cost).max().unwrap_or(0);
                4 * total < 5 * largest || total < 2 * F64_LANE_WORK
            };
        let workers = cone_workers.max(kkt_workers).min(cap);
        let cone_workers = if light && has_psd { 1 } else { cone_workers };
        if workers <= 1 {
            return Ok(None);
        }
        // Contiguous lanes preserve original cone/data ordering and permit
        // safe slice splitting, without raw pointers or per-call job vectors.
        // Deliberate over-splitting: balanced lanes follow a structural cost
        // model, so spare tasks are what lets work stealing absorb model error.
        // Measured worse when reduced to one lane per worker (w8 13.35 -> 14.37,
        // w16 12.47 -> 14.11), so the task budget stays as it was.
        let task_budget = cone_workers
            .saturating_mul(4)
            .min((total / MIN_LANE_WORK).min(usize::MAX as u128) as usize)
            .max(1);
        let lanes = balanced_lanes(cones, &prefix, task_budget.min(cones.len()));
        let lane_costs = lane_costs(&prefix, &lanes);
        // Any spare worker may steal a heavy cone's inner work (SVD rotation
        // replay rows, reflector columns); the slowest cone otherwise sets
        // the phase (Λ19 spins 0–50: 52 lanes on 64 workers, SVD 200 ms
        // median, 406 ms max). Inner splits are bitwise neutral. Workers are
        // also spare in the tail of a phase whose lanes do not pack evenly
        // (Λ35-rs: 72 equal cones on 64 workers run in two waves, the second
        // with 8 cones).
        let spare = cone_workers > lanes.len().max(1) || uneven_tail(&lane_costs, cone_workers);
        let inner_parallel = (spare && !lone_large_f64_psd) || (has_large_f64_ore && workers > 1);
        // Any spare worker can steal the second half of a paired join, including
        // a lone large binary64 PSD cone (order >= 128) or ORE cone (order >= 8).
        let paired = spare || ((lone_large_f64_psd || has_large_f64_ore) && workers > 1);
        let sym_step_lanes = {
            // Step-to-boundary bounds are cap-insensitive for symmetric
            // cones (Nonnegative/SOC/PSD/Zero): every cone is evaluated at
            // the same initial cap and the results fold into the running
            // minimum, bitwise identical to the serial pass.  Nonsymmetric
            // cones stay serial — their iterative searches use the cap.
            let mut prefix = Vec::with_capacity(cones.len() + 1);
            prefix.push(0u128);
            let mut active = 0usize;
            for cone in cones {
                let cost = if cone.is_symmetric() && cone.numel() > 0 {
                    active += 1;
                    cone_cost(cone)
                } else {
                    0
                };
                prefix.push(prefix.last().unwrap().saturating_add(cost));
            }
            let lanes = cone_workers
                .saturating_mul(4)
                .min(active)
                .min((*prefix.last().unwrap() / MIN_LANE_WORK).min(usize::MAX as u128) as usize);
            // One lane is worth the queue only when spare workers can take
            // its inner splits (a lone PSD block's congruences, Cholesky).
            if lanes > 1 || (lanes == 1 && paired) {
                balanced_lanes(cones, &prefix, lanes)
            } else {
                Vec::new()
            }
        };
        let stack_bytes = crate::algebra::min_worker_stack_bytes();
        let pool = std::sync::Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .stack_size(stack_bytes)
                .start_handler(pin_worker(budget, workers))
                .build()?,
        );
        let lane_ways = crate::algebra::planned_ways(&lane_costs, cone_workers);
        let step_lane_ways = if sym_step_lanes.is_empty() {
            Vec::new()
        } else {
            crate::algebra::planned_ways(&lane_costs_of(cones, &sym_step_lanes, true), cone_workers)
        };
        let mut cone_ways = vec![1; cones.len()];
        for (i, lane) in lanes.iter().enumerate() {
            let end = lanes.get(i + 1).map_or(cones.len(), |l| l.cone_start);
            cone_ways[lane.cone_start..end].fill(lane_ways[i]);
        }
        let cone_chunk = if workers > cone_workers {
            cones.len().div_ceil(cone_workers)
        } else {
            1
        };
        let step_lanes = sym_step_lanes.len();
        Ok(Some(Self {
            pool,
            cone_workers,
            cone_chunk,
            lanes,
            sym_step_lanes,
            inner_parallel,
            lane_ways,
            step_lane_ways,
            cone_ways,
            paired,
            light,
            slowest_cone: std::sync::atomic::AtomicU64::new(0),
            step_costs: std::array::from_fn(|_| {
                (0..step_lanes).map(|_| Default::default()).collect()
            }),
        }))
    }
}

/// Workers an MPFR problem with PSD cones can keep busy: one per PSD cone
/// up to `psd_unit` of cost, one more per further unit, and the other cones'
/// cost in the same units, times `WIDTH_FACTOR`. Idle workers beyond
/// this only spin between the many short parallel phases, and the busy-wait
/// lowers the clock of the cores doing the work: ising11 (22 PSD cones of
/// order 12–16) ran at 3.12 GHz / IPC 2.69 on 8 threads but 2.35 GHz / IPC
/// 0.83 on 64, with useful instructions unchanged (journal 2026-10-07).
/// Problems without PSD cones and binary64 keep the requested width.
/// `columns`: the primal columns, when the KKT is known (see [`lone_units`]).
/// `assembly`: the left-dot terms of the explicit condensed PSD blocks,
/// including models with retained equalities. With several cones, allow a
/// worker per 64³ terms when that exceeds the cone count. 12_min
/// (16 cones, 89.8M terms) at 512 bits on a 32-thread budget: 88.4 s on
/// 24 workers, 81.4 on 31–32 (assembly 54 → 45.5 s; journal 2026-11-08).
pub(super) fn useful_width<T: FloatT>(
    cones: &[SupportedCone<T>],
    columns: Option<usize>,
    assembly: Option<u128>,
) -> usize {
    if !T::IS_MPFR {
        return usize::MAX;
    }
    let unit = psd_unit::<T>();
    let lone = columns.filter(|_| {
        cones
            .iter()
            .filter(|c| matches!(c, SupportedCone::PSDTriangleCone(_)))
            .count()
            == 1
    });
    let (mut units, mut other, mut psd) = (0u128, 0u128, false);
    for cone in cones {
        if let SupportedCone::PSDTriangleCone(k) = cone {
            psd = true;
            let cubic = cone_cost(cone).div_ceil(unit).max(1);
            units += match lone {
                Some(nx) if k.n > 64 => cubic.min(lone_units(k.n, nx)),
                _ => cubic,
            };
        } else {
            other += cone_cost(cone);
        }
    }
    if !psd {
        return usize::MAX;
    }
    units += other.div_ceil(unit);
    if let Some(terms) = assembly {
        units = units.max(terms.div_ceil(64 * 64 * 64));
    }
    let width = (units as f64 * width_factor()).ceil();
    if width >= usize::MAX as f64 {
        usize::MAX
    } else {
        (width as usize).max(2)
    }
}

/// Units of a lone PSD cone of order `n` above 64 beside `nx` primal columns.
/// With no other cone to overlap, its phases are its own kernels' inner
/// splits, which divide each step's n² work (rank-one updates, rotations,
/// congruence columns) rather than the cone's n³; the condensed Schur over
/// the columns that touch it is dense (nx³/3). Both only narrow the cubic
/// count (theta2: 498 columns would widen 5 to 32, unmeasured). At 256 bits
/// on a 32-thread budget (node54, journal 2026-11-08): arch0 (n 161) 20.8 s
/// on 22 workers, 17.6 s on 8; gpp124-1 (124) 22.3 s on 10, 18.8 s on 4;
/// gpp250-1 (250) flat from 8 to 32 workers, 3.0 → 1.25 GB.
fn lone_units(n: usize, nx: usize) -> u128 {
    let (n, nx) = (n as u128, nx as u128);
    (n * n)
        .div_ceil(64 * 64)
        .max((nx * nx * nx / 3).div_ceil(64 * 64 * 64))
}

/// Cost (`cone_cost`) one worker absorbs per PSD cone: a cone of order 64.
fn psd_unit<T: FloatT>() -> u128 {
    let words = T::precision_bits().div_ceil(64) as u128;
    64u128.pow(3) * words * words
}

std::thread_local! {
    /// The scaling queue whose worker item this thread runs (its address),
    /// or 0.
    static SCALING_ITEM: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Width per useful unit.
const WIDTH_FACTOR: f64 = 1.25;

fn width_factor() -> f64 {
    WIDTH_FACTOR
}

/// Keep serial solve work on the first allocated CPU while existing worker
/// pools retain the full allocation. Restore the caller's mask on return.
pub(crate) struct SolveAffinityGuard {
    #[cfg(target_os = "linux")]
    original: Option<libc::cpu_set_t>,
}

impl SolveAffinityGuard {
    pub(crate) fn enter(budget: usize) -> Self {
        #[cfg(target_os = "linux")]
        unsafe {
            let mut original: libc::cpu_set_t = std::mem::zeroed();
            let size = std::mem::size_of::<libc::cpu_set_t>();
            if budget > 1
                && libc::sched_getaffinity(0, size, &mut original) == 0
                && libc::CPU_COUNT(&original) as usize == budget
            {
                let first = (0..libc::CPU_SETSIZE as usize)
                    .find(|&cpu| libc::CPU_ISSET(cpu, &original))
                    .unwrap();
                let mut pinned: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(first, &mut pinned);
                if libc::sched_setaffinity(0, size, &pinned) == 0 {
                    return Self {
                        original: Some(original),
                    };
                }
            }
            Self { original: None }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = budget;
            Self {}
        }
    }

    /// Callback-created workers must inherit the full allocation. Repin the
    /// calling thread when this returned guard drops, including on unwind.
    pub(crate) fn suspend(&self) -> Self {
        #[cfg(target_os = "linux")]
        unsafe {
            if let Some(allocation) = &self.original {
                let mut pinned: libc::cpu_set_t = std::mem::zeroed();
                let size = std::mem::size_of::<libc::cpu_set_t>();
                if libc::sched_getaffinity(0, size, &mut pinned) == 0
                    && libc::sched_setaffinity(0, size, allocation) == 0
                {
                    return Self {
                        original: Some(pinned),
                    };
                }
            }
            Self { original: None }
        }
        #[cfg(not(target_os = "linux"))]
        Self {}
    }
}

impl Drop for SolveAffinityGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(original) = &self.original {
            // This guard stays on Solver::solve's calling thread.
            unsafe {
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), original);
            }
        }
    }
}

/// SDPB-style static placement: when the process is bound to exactly as
/// many CPUs as the requested thread budget (numactl/taskset/MPI binding
/// gave it its own cores), worker `i` is bound to the i-th of them for its
/// lifetime. A wider mask is left alone, so unbound processes sharing a node
/// never collide on the same cores. Measured −4% at 52 threads (Λ19 spins 0–50). Unpinned workers migrate between cores and lose
/// their caches, and at high thread counts every phase (serial ones too)
/// measured 20–40% slower per call. A pool narrower than the budget takes
/// its CPUs round-robin over the allocation's last-level caches and
/// packages (64 threads spread over both sockets of a 2×64-core EPYC ran
/// 3–9% faster per iteration than packed on one). The caller keeps its mask, so later pools and
/// repeated handle calls inherit the original allocation. Linux only;
/// elsewhere a no-op.
pub(crate) fn pin_worker(budget: usize, workers: usize) -> impl Fn(usize) + Send + Sync + 'static {
    #[cfg(target_os = "linux")]
    let cpus: Vec<usize> = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&c| libc::CPU_ISSET(c, &set))
                .collect()
        } else {
            Vec::new()
        }
    };
    #[cfg(not(target_os = "linux"))]
    let cpus: Vec<usize> = Vec::new();
    let pin = cpus.len() == budget;
    let cpus = if pin && workers < budget {
        spread(cpus)
    } else {
        cpus
    };
    move |i: usize| {
        debug_assert!(i < workers);
        #[cfg(target_os = "linux")]
        if pin {
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_SET(cpus[i], &mut set);
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (i, pin, &cpus);
    }
}

/// `cpus` reordered round-robin over their (package, last-level cache)
/// groups, so a prefix of any length spreads over every group.
#[cfg(target_os = "linux")]
fn spread(cpus: Vec<usize>) -> Vec<usize> {
    let read = |path: String| {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
    };
    let mut groups: std::collections::BTreeMap<(i64, i64), Vec<usize>> = Default::default();
    for &cpu in &cpus {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}");
        let package = read(format!("{base}/topology/physical_package_id")).unwrap_or(0);
        let cache = read(format!("{base}/cache/index3/id")).unwrap_or(0);
        groups.entry((package, cache)).or_default().push(cpu);
    }
    let groups: Vec<Vec<usize>> = groups.into_values().collect();
    let mut out = Vec::with_capacity(cpus.len());
    for round in 0.. {
        let before = out.len();
        out.extend(groups.iter().filter_map(|g| g.get(round)));
        if out.len() == before {
            break;
        }
    }
    out
}

#[cfg(not(target_os = "linux"))]
fn spread(cpus: Vec<usize>) -> Vec<usize> {
    cpus
}

/// Structural cost of each lane: the `prefix` sums over its cones.
fn lane_costs(prefix: &[u128], lanes: &[Lane]) -> Vec<f64> {
    let n = prefix.len() - 1;
    lanes
        .iter()
        .enumerate()
        .map(|(i, lane)| {
            let end = lanes.get(i + 1).map_or(n, |l| l.cone_start);
            (prefix[end] - prefix[lane.cone_start]) as f64
        })
        .collect()
}

/// Lane costs from the cones (`symmetric_only`: other cones count zero, as
/// in the step-bound lanes).
fn lane_costs_of<T: FloatT>(
    cones: &[SupportedCone<T>],
    lanes: &[Lane],
    symmetric_only: bool,
) -> Vec<f64> {
    let mut prefix = Vec::with_capacity(cones.len() + 1);
    prefix.push(0u128);
    for cone in cones {
        let cost = if !symmetric_only || (cone.is_symmetric() && cone.numel() > 0) {
            cone_cost(cone)
        } else {
            0
        };
        prefix.push(prefix.last().unwrap().saturating_add(cost));
    }
    lane_costs(&prefix, lanes)
}

/// Whether whole lanes leave workers idle at the end of a phase: their
/// longest-processing-time makespan exceeds the even share by over 10%.
fn uneven_tail(costs: &[f64], workers: usize) -> bool {
    let total: f64 = costs.iter().sum();
    if workers <= 1 || !(total > 0.0) {
        return false;
    }
    let mut busy = vec![0f64; workers];
    let mut order = costs.to_vec();
    order.sort_unstable_by(|a, b| b.total_cmp(a));
    for c in order {
        let slot = busy
            .iter_mut()
            .min_by(|a, b| a.total_cmp(b))
            .expect("nonempty worker list");
        *slot += c;
    }
    let makespan = busy.into_iter().fold(0f64, f64::max);
    makespan > 1.1 * total / workers as f64
}

fn balanced_lanes<T: FloatT>(
    cones: &[SupportedCone<T>],
    prefix: &[u128],
    workers: usize,
) -> Vec<Lane> {
    let (mut next, mut row) = (0, 0);
    crate::utils::partition::contiguous_lanes(prefix, workers)
        .into_iter()
        .map(|cone_start| {
            row += cones[next..cone_start]
                .iter()
                .map(|c| c.numel())
                .sum::<usize>();
            next = cone_start;
            Lane {
                cone_start,
                row_start: row,
            }
        })
        .collect()
}

// Splitting consumes the borrowed bundle and returns nonoverlapping bundles.
// The type system prevents cross-lane aliasing, including MPFR-owned values.
pub(super) trait RowBuffers: Send + Sized {
    fn split(self, at: usize) -> (Self, Self);
}
impl RowBuffers for () {
    fn split(self, _at: usize) -> (Self, Self) {
        ((), ())
    }
}
impl<'a, T: Send> RowBuffers for &'a mut [T] {
    fn split(self, at: usize) -> (Self, Self) {
        self.split_at_mut(at)
    }
}
impl<T: Sync> RowBuffers for (&[T], &[T]) {
    fn split(self, at: usize) -> (Self, Self) {
        let (a, b) = self.0.split_at(at);
        let (c, d) = self.1.split_at(at);
        ((a, c), (b, d))
    }
}
impl<T: Send, B: RowBuffers> RowBuffers for (&mut [T], B) {
    fn split(self, at: usize) -> (Self, Self) {
        let (a, b) = self.0.split_at_mut(at);
        let (c, d) = self.1.split(at);
        ((a, c), (b, d))
    }
}
impl<T: Send> RowBuffers for (&mut [T], &mut [T], &mut [T]) {
    fn split(self, at: usize) -> (Self, Self) {
        let (a, b) = self.0.split_at_mut(at);
        let (c, d) = self.1.split_at_mut(at);
        let (e, f) = self.2.split_at_mut(at);
        ((a, c, e), (b, d, f))
    }
}

pub(super) fn apply<T, B, F>(
    cones: &mut [SupportedCone<T>],
    lanes: &[Lane],
    inner: bool,
    paired: bool,
    ways: &[usize],
    buffers: B,
    kernel: &F,
) -> bool
where
    T: FloatT,
    B: RowBuffers,
    F: Fn(&mut SupportedCone<T>, Range<usize>, B) -> bool + Sync,
{
    if lanes.len() == 1 {
        // This leaf runs on a solver-pool worker (apply is only ever invoked
        // under `pool.install`), so heavy per-cone kernels may re-offer
        // independent inner work to the ambient pool when spare workers exist.
        let _inner = (inner || paired)
            .then(|| sdpx_arithmetic::inner_parallel::Guard::enter_levels(inner, paired));
        let mut buffers = buffers;
        let mut row = lanes[0].row_start;
        let mut success = true;
        for cone in cones {
            let end = row + cone.numel();
            let (current, remaining) = buffers.split(end - row);
            // Do not short circuit: all block tasks finish before reporting
            // failure; the caller then discards the failed scaling phase.
            success &= crate::algebra::with_split_hint(ways[0], || kernel(cone, row..end, current));
            buffers = remaining;
            row = end;
        }
        success
    } else {
        let mid = lanes.len() / 2;
        let (left, right) = cones.split_at_mut(lanes[mid].cone_start - lanes[0].cone_start);
        let (left_buffers, right_buffers) =
            buffers.split(lanes[mid].row_start - lanes[0].row_start);
        let (a, b) = rayon::join(
            || {
                apply(
                    left,
                    &lanes[..mid],
                    inner,
                    paired,
                    &ways[..mid],
                    left_buffers,
                    kernel,
                )
            },
            || {
                apply(
                    right,
                    &lanes[mid..],
                    inner,
                    paired,
                    &ways[mid..],
                    right_buffers,
                    kernel,
                )
            },
        );
        a && b
    }
}

/// `(cones, rows)` of each lane of a top-level lane list over `cones` cones
/// and `rows` rows.
fn lane_extents(lanes: &[Lane], cones: usize, rows: usize) -> Vec<(usize, usize)> {
    lanes
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let (c, r) = lanes
                .get(i + 1)
                .map_or((cones, rows), |n| (n.cone_start, n.row_start));
            (c - l.cone_start, r - l.row_start)
        })
        .collect()
}

fn seconds(cost: &std::sync::atomic::AtomicU64) -> f64 {
    f64::from_bits(cost.load(std::sync::atomic::Ordering::Relaxed))
}

fn record(cost: &std::sync::atomic::AtomicU64, start: std::time::Instant) {
    let elapsed = start.elapsed().as_secs_f64().to_bits();
    cost.store(elapsed, std::sync::atomic::Ordering::Relaxed);
}

/// Evaluates symmetric-cone step bounds as one queued job per lane
/// ([`crate::algebra::run_queue`]), the longest last measured lane first.
/// Shared by [`queued_sym_step_bounds`] (`B = (&[T], &[T])`) and
/// [`queued_affine_bounds`] (`B = (&mut [T], &mut [T])`).
#[allow(clippy::too_many_arguments)]
fn queued_step_bounds<'a, T: FloatT, B: RowBuffers + 'a, F>(
    cones: &'a mut [SupportedCone<T>],
    bounds: &'a mut [(T, T)],
    lanes: &[Lane],
    inner: bool,
    paired: bool,
    ways: &[usize],
    costs: &'a [std::sync::atomic::AtomicU64],
    workers: usize,
    mut dz_ds: B,
    z: &'a [T],
    s: &'a [T],
    eval_cone: &'a F,
) where
    F: Fn(&mut SupportedCone<T>, B, &[T], &[T]) -> Option<(T, T)> + Sync,
{
    let extents = lane_extents(lanes, cones.len(), z.len());
    let (mut cones, mut bounds, mut row) = (cones, bounds, 0);
    let mut jobs = Vec::with_capacity(lanes.len());
    for (i, &(count, len)) in extents.iter().enumerate() {
        let (c, rest) = std::mem::take(&mut cones).split_at_mut(count);
        cones = rest;
        let (b, rest) = std::mem::take(&mut bounds).split_at_mut(count);
        bounds = rest;
        let (lane_dz_ds, rest) = dz_ds.split(len);
        dz_ds = rest;
        let (zl, sl) = (&z[row..row + len], &s[row..row + len]);
        row += len;
        let (way, cost) = (ways[i], &costs[i]);
        let job = move || {
            let start = std::time::Instant::now();
            let _inner = (inner || paired)
                .then(|| sdpx_arithmetic::inner_parallel::Guard::enter_levels(inner, paired));
            crate::algebra::with_split_hint(way, || {
                let mut cur = lane_dz_ds;
                let mut r = 0;
                for (cone, bound) in c.iter_mut().zip(b) {
                    let n = cone.numel();
                    let (cone_buf, next) = cur.split(n);
                    cur = next;
                    if let Some(pair) = eval_cone(cone, cone_buf, &zl[r..r + n], &sl[r..r + n]) {
                        *bound = pair;
                    }
                    r += n;
                }
            });
            record(cost, start);
        };
        jobs.push((
            seconds(cost),
            len,
            Box::new(job) as Box<dyn FnOnce() + Send + 'a>,
        ));
    }
    crate::algebra::run_queue(jobs, workers);
}

/// Evaluates symmetric-cone `step_length` as one queued job per lane.
#[allow(clippy::too_many_arguments)]
pub(super) fn queued_sym_step_bounds<T: FloatT>(
    cones: &mut [SupportedCone<T>],
    bounds: &mut [(T, T)],
    lanes: &[Lane],
    inner: bool,
    paired: bool,
    ways: &[usize],
    costs: &[std::sync::atomic::AtomicU64],
    workers: usize,
    dz: &[T],
    ds: &[T],
    z: &[T],
    s: &[T],
    settings: &CoreSettings<T>,
    alpha: T,
) {
    queued_step_bounds(
        cones,
        bounds,
        lanes,
        inner,
        paired,
        ways,
        costs,
        workers,
        (dz, ds),
        z,
        s,
        &|cone, (dz, ds), z, s| {
            cone.is_symmetric()
                .then(|| cone.step_length(dz, ds, z, s, settings, alpha))
        },
    );
}

/// Evaluates affine step bounds (with PSD `prepare_affine_bounds`) as one
/// queued job per lane.
#[allow(clippy::too_many_arguments)]
pub(super) fn queued_affine_bounds<T: FloatT>(
    cones: &mut [SupportedCone<T>],
    bounds: &mut [(T, T)],
    lanes: &[Lane],
    inner: bool,
    paired: bool,
    ways: &[usize],
    costs: &[std::sync::atomic::AtomicU64],
    workers: usize,
    dz: &mut [T],
    ds: &mut [T],
    z: &[T],
    s: &[T],
    settings: &CoreSettings<T>,
    alpha: T,
) {
    queued_step_bounds(
        cones,
        bounds,
        lanes,
        inner,
        paired,
        ways,
        costs,
        workers,
        (dz, ds),
        z,
        s,
        &|cone, (dz, ds), z, s| {
            if let SupportedCone::PSDTriangleCone(cone) = cone {
                Some(cone.prepare_affine_bounds(dz, ds, alpha))
            } else if cone.is_symmetric() {
                Some(cone.step_length(dz, ds, z, s, settings, alpha))
            } else {
                None
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_partition_and_joined_failure_own_each_row_once() {
        let kinds = vec![SupportedConeT::NonnegativeConeT(4096); 4];
        let mut cones: Vec<_> = kinds.iter().map(make_cone::<f64>).collect();
        let threading = ConeThreading::new(&cones, 2, None, None).unwrap().unwrap();
        assert_eq!(threading.pool.current_num_threads(), 2);
        assert_eq!(threading.lanes.len(), 4);
        for (i, lane) in threading.lanes.iter().enumerate() {
            assert_eq!(lane.cone_start, i);
            assert_eq!(lane.row_start, 4096 * i);
        }
        let mut a = vec![0.; 16384];
        let mut b = a.clone();
        let ok = threading.pool.install(|| {
            apply(
                &mut cones,
                &threading.lanes,
                false,
                false,
                &[1; 4],
                (&mut a[..], &mut b[..]),
                &|_cone, rows, (a, b)| {
                    assert!(rayon::current_thread_index().is_some());
                    a.fill((rows.start + 1) as f64);
                    b.fill((rows.end + 1) as f64);
                    rows.start != 0
                },
            )
        });
        assert!(!ok);
        // Even the failed first lane and every later lane completed before
        // the caller sees false; no shared reduction/writeback was required.
        for i in 0..16384 {
            assert_eq!(a[i], ((i / 4096) * 4096 + 1) as f64);
            assert_eq!(b[i], ((i / 4096 + 1) * 4096 + 1) as f64);
        }
    }
}
