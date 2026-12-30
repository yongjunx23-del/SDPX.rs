use super::*;
#[path = "parallel.rs"]
mod cone_parallel;
#[path = "mpi_shard.rs"]
mod mpi_shard;
use crate::algebra::{triangular_number, CscMatrix};
use cone_parallel::ConeThreading;
pub(crate) use cone_parallel::SolveAffinityGuard;
use rayon::prelude::*;
use std::iter::zip;
use std::ops::Range;

// -------------------------------------
// default composite cone type
// -------------------------------------

pub struct CompositeCone<T: FloatT = f64> {
    cones: Vec<SupportedCone<T>>,

    // Type count for each cone type, indexed by SupportedConeTag as usize.
    pub(crate) type_counts: [usize; SupportedConeTag::COUNT],

    //overall size of the composite cone
    pub(crate) numel: usize,
    pub(crate) degree: usize,

    //ranges for the indices of the constituent cones
    pub(crate) rng_cones: Vec<Range<usize>>,

    //ranges for the indices of the constituent Hs blocks
    //associated with each cone
    pub(crate) rng_blocks: Vec<Range<usize>>,

    // the flag for symmetric cone check
    _is_symmetric: bool,
    threading: Option<ConeThreading>,
    sym_step_bounds: Vec<(T, T)>,
    // A single comparison per PSD block with an earlier block of its order.
    psd_predecessors: Vec<(usize, usize)>,
    // Measured per-cone scaling cost (ns), identical on every MPI rank; the
    // rank partition balances it once available.
    mpi_costs: Option<Vec<u64>>,
    mpi_cost_step: u32,
    // Owner-packed scaling exchange. Empty outside distributed PSD solves.
    mpi_state: Vec<T>,
}

impl<T> CompositeCone<T>
where
    T: FloatT,
{
    pub fn new(types: &[SupportedConeT]) -> Self {
        // make an internal copy to protect from user modification
        let types = types.to_vec();
        let ncones = types.len();
        let mut cones: Vec<SupportedCone<T>> = Vec::with_capacity(ncones);

        let mut type_counts = [0usize; SupportedConeTag::COUNT];

        // assumed symmetric to start
        let mut _is_symmetric = true;

        // create cones with the given dims
        for t in types.iter() {
            //make a new cone
            let cone = make_cone(t);

            //update global problem symmetry
            _is_symmetric = _is_symmetric && cone.is_symmetric();

            //increment type counts
            type_counts[cone.as_tag() as usize] += 1;

            cones.push(cone);
        }

        // count up elements and degree
        let numel = cones.iter().map(|c| c.numel()).sum();
        let degree = cones.iter().map(|c| c.degree()).sum();

        //ranges for the subvectors associated with each cone,
        //and the ranges for the corresponding entries
        //in the Hs sparse block

        let rng_cones = make_rng_cones(&cones);
        let rng_blocks = make_rng_blocks(&cones);
        let mut previous = std::collections::HashMap::new();
        let mut psd_predecessors = Vec::new();
        for (i, cone) in cones.iter().enumerate() {
            if let SupportedCone::PSDTriangleCone(c) = cone {
                if c.n != 0 {
                    if let Some(j) = previous.insert(c.n, i) {
                        psd_predecessors.push((i, j));
                    }
                }
            }
        }

        Self {
            cones,
            //types,
            type_counts,
            numel,
            degree,
            rng_cones,
            rng_blocks,
            _is_symmetric,
            threading: None,
            sym_step_bounds: Vec::new(),
            psd_predecessors,
            mpi_costs: None,
            mpi_cost_step: 0,
            mpi_state: Vec::new(),
        }
    }

    pub(crate) fn cones_and_ranges_mut(&mut self) -> (&mut [SupportedCone<T>], &[Range<usize>]) {
        (&mut self.cones, &self.rng_cones)
    }
}

fn make_rng_cones<T>(cones: &[SupportedCone<T>]) -> Vec<Range<usize>>
where
    T: FloatT,
{
    let mut rngs = Vec::with_capacity(cones.len());

    if !cones.is_empty() {
        let mut start = 0;
        for cone in cones {
            let stop = start + cone.numel();
            rngs.push(start..stop);
            start = stop;
        }
    }
    rngs
}

fn make_rng_blocks<T>(cones: &[SupportedCone<T>]) -> Vec<Range<usize>>
where
    T: FloatT,
{
    let mut rngs = Vec::with_capacity(cones.len());

    if !cones.is_empty() {
        let mut start = 0;
        for cone in cones {
            let nvars = cone.numel();
            let stop = start + {
                if cone.Hs_is_diagonal() {
                    nvars
                } else if let Some([b0, b1]) = cone.hs_subblocks() {
                    triangular_number(b0) + triangular_number(b1)
                } else {
                    triangular_number(nvars)
                }
            };
            rngs.push(start..stop);
            start = stop;
        }
    }
    rngs
}

/// Unchanged step inputs (dz, ds, z, s, settings) for the parallel
/// nonsymmetric step pass.
type NonsymStep<'a, T> = (&'a [T], &'a [T], &'a [T], &'a [T], &'a CoreSettings<T>);

impl<T> CompositeCone<T>
where
    T: FloatT,
{
    fn fold_step_bounds(
        &mut self,
        αmax: T,
        cached_sym: bool,
        nonsym: Option<NonsymStep<'_, T>>,
        mut evaluate: impl FnMut(&mut SupportedCone<T>, std::ops::Range<usize>, T) -> (T, T),
    ) -> (T, T) {
        let all_symmetric = self.is_symmetric();

        // Force symmetric cones first.
        let mut α = self.fold_pass(αmax, true, cached_sym, &mut evaluate);

        // if we have any nonsymmetric cones, then back off from full steps slightly
        // so that centrality checks and logarithms don't fail right at the boundaries
        if !all_symmetric {
            let ceil = T::one() - T::sqrt(T::epsilon());
            α = T::min(α, ceil);
            // Apply matrix-free ORE KKT step fraction ONCE to the common cap
            // rather than once per cone (which previously compounded as f^B
            // across B cones and diverged between serial and parallel paths).
            let mut kkt_frac: Option<T> = None;
            for c in &self.cones {
                let f = match c {
                    SupportedCone::OpRelEntropyCone(o) => o.kkt_step_fraction(),
                    SupportedCone::OpRelEntropyLimitCone(o) => o.kkt_step_fraction(),
                    _ => None,
                };
                if let Some(f) = f {
                    kkt_frac = Some(kkt_frac.map_or(f, |cur| T::min(cur, f)));
                }
            }
            if let Some(f) = kkt_frac {
                α = f * α;
            }
        }

        // Force asymmetric cones last.
        if let Some(parallel) = nonsym.and_then(|args| self.nonsym_step_parallel(α, args)) {
            return (parallel, parallel);
        }
        α = self.fold_pass(α, false, cached_sym, &mut evaluate);

        (α, α)
    }

    fn fold_pass(
        &mut self,
        α: T,
        symcond: bool,
        cached_sym: bool,
        evaluate: &mut impl FnMut(&mut SupportedCone<T>, std::ops::Range<usize>, T) -> (T, T),
    ) -> T {
        let mut α = α;
        for (_index, (cone, rng)) in zip(&mut self.cones, &self.rng_cones).enumerate() {
            if cone.is_symmetric() != symcond {
                continue;
            }
            if cached_sym && cone.is_symmetric() {
                let (boundz, bounds) = self.sym_step_bounds[_index];
                // Preserve each component's clipping operand order,
                // including ties at signed zero, at the current cap.
                // Symmetric-cone step lengths are cap-insensitive, so
                // evaluating them at αmax folds to the same minimum.
                let (nextαz, nextαs) = (T::min(boundz, α), T::min(bounds, α));
                α = T::min(α, T::min(nextαz, nextαs));
                continue;
            }
            let (nextαz, nextαs) = evaluate(cone, rng.clone(), α);
            α = T::min(α, T::min(nextαz, nextαs));
        }
        α
    }

    /// Small sets of factored ORE cones preserve each sequential cap below.
    /// Other nonsymmetric cones backtrack along the common chain α0·stepᵏ. The
    /// sequential fold (each cone starting from the previous cap) ends at the
    /// smallest per-cone result when membership is monotone along the ray, as
    /// for convex cones. So evaluate every cone from α0 in the pool, take the
    /// minimum and confirm every cone at it (one trial each); on any
    /// disagreement return `None` and keep the sequential fold.
    fn nonsym_step_parallel(&mut self, α0: T, args: NonsymStep<'_, T>) -> Option<T> {
        const MIN_CONES: usize = 64;
        let threading = self.threading.as_ref().filter(|t| t.cone_workers > 1)?;
        let count = self.cones.iter().filter(|c| !c.is_symmetric()).count();
        let few = count < MIN_CONES;
        if few && (!T::IS_MPFR || count < 2) {
            return None;
        }
        let (dz, ds, z, s, settings) = args;
        let rng = &self.rng_cones;
        let cones = &mut self.cones;
        let step_at = |i: usize, cone: &mut SupportedCone<T>, cap: T| {
            let r = rng[i].clone();
            let (a, b) = match cone {
                SupportedCone::OpRelEntropyCone(o) => o.step_length_with_cap(
                    &dz[r.clone()],
                    &ds[r.clone()],
                    &z[r.clone()],
                    &s[r],
                    settings,
                    cap,
                    false,
                ),
                SupportedCone::OpRelEntropyLimitCone(o) => o.step_length_with_cap(
                    &dz[r.clone()],
                    &ds[r.clone()],
                    &z[r.clone()],
                    &s[r],
                    settings,
                    cap,
                    false,
                ),
                _ => cone.step_length(
                    &dz[r.clone()],
                    &ds[r.clone()],
                    &z[r.clone()],
                    &s[r],
                    settings,
                    cap,
                ),
            };
            T::min(cap, T::min(a, b))
        };
        if few {
            // Factored and matrix-free ORE trials evaluate the common cap α0
            // concurrently, sharing the pool via per-cone split hints. If any
            // cone shrinks the cap to `αstar < α0`, confirm all remaining ORE
            // cones at `αstar` in parallel before falling back to sequential
            // reconciliation on rare non-monotone Dikin disagreements.
            let per_cone_ways = threading.cone_workers.div_ceil(count).max(1);
            return Some(threading.pool.install(|| {
                let trials: Vec<_> = cones
                    .par_iter_mut()
                    .enumerate()
                    .filter(|(_, c)| c.is_ore())
                    .map(|(i, c)| {
                        let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                        let hint = match c {
                            SupportedCone::OpRelEntropyCone(o) => *o.trial_hint(),
                            _ => 0,
                        };
                        let trial =
                            crate::algebra::with_split_hint(per_cone_ways, || step_at(i, c, α0));
                        (i, hint, trial)
                    })
                    .collect();
                let αstar = trials
                    .iter()
                    .fold(α0, |acc, &(_, _, tr)| T::min(acc, tr));
                if αstar == α0 {
                    return α0;
                }
                let mut need_confirm = vec![false; cones.len()];
                let mut saved_hints = vec![0u32; cones.len()];
                let mut confirm_count = 0usize;
                for &(i, hint, trial) in &trials {
                    saved_hints[i] = hint;
                    if trial != αstar {
                        need_confirm[i] = true;
                        confirm_count += 1;
                    }
                }
                if confirm_count > 0 {
                    let confirm_ways = threading.cone_workers.div_ceil(confirm_count).max(1);
                    let confirms: Vec<_> = cones
                        .par_iter_mut()
                        .enumerate()
                        .filter(|(i, _)| need_confirm[*i])
                        .map(|(i, c)| {
                            let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                            if let SupportedCone::OpRelEntropyCone(o) = c {
                                *o.trial_hint() = saved_hints[i];
                            }
                            let tr = crate::algebra::with_split_hint(confirm_ways, || {
                                step_at(i, c, αstar)
                            });
                            (i, tr)
                        })
                        .collect();
                    let min_confirm = confirms
                        .iter()
                        .fold(αstar, |acc, &(_, tr)| T::min(acc, tr));
                    if min_confirm == αstar {
                        return αstar;
                    }
                    // Rare non-monotone shrink below αstar: reconcile sequentially.
                    let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                    let mut cap = min_confirm;
                    for &(i, hint, _) in &trials {
                        let c = &mut cones[i];
                        if let SupportedCone::OpRelEntropyCone(o) = c {
                            *o.trial_hint() = hint;
                        }
                        cap = step_at(i, c, cap);
                    }
                    return cap;
                }
                αstar
            }));
        }
        let αstar = threading.pool.install(|| {
            cones
                .par_iter_mut()
                .with_min_len(threading.cone_chunk)
                .enumerate()
                .filter(|(_, c)| !c.is_symmetric())
                .map(|(i, c)| step_at(i, c, α0))
                .reduce(|| α0, |a, b| T::min(a, b))
        });
        if αstar == α0 {
            return Some(α0);
        }
        let confirmed = threading.pool.install(|| {
            cones
                .par_iter_mut()
                .with_min_len(threading.cone_chunk)
                .enumerate()
                .filter(|(_, c)| !c.is_symmetric())
                .all(|(i, c)| step_at(i, c, αstar) == αstar)
        });
        confirmed.then_some(αstar)
    }

    fn shift_one(
        cone: &mut SupportedCone<T>,
        shift: &mut [T],
        dz: &mut [T],
        ds: &mut [T],
        σμ: T,
        prepared: bool,
    ) {
        if prepared {
            if let SupportedCone::PSDTriangleCone(cone) = cone {
                cone.combined_shift_prepared(shift, dz, ds, σμ);
                return;
            }
        }
        cone.combined_ds_shift(shift, dz, ds, σμ);
    }

    /// Gondzio corrections. Orthant rows: a trial product
    /// `(s + αΔs)(z + αΔz)` outside `[lo, hi]` adds `−t` to the scaled
    /// complementarity right-hand side (`zΔs + sΔz = −ds`). Second-order
    /// cones: the spectral values `v₀ ± ‖v̄‖` of the Jordan product of the
    /// NT-scaled trial point `W⁻ᵀ(s + αΔs) ∘ W(z + αΔz)` are pushed into the
    /// band (`λ ∘ (WΔz + W⁻ᵀΔs) = −ds`). Binary64 PSD cones do the same with
    /// the eigenvalues of the symmetrized product. Other cones keep their
    /// right-hand side.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn centrality_correction(
        &mut self,
        ds: &mut [T],
        s: &[T],
        z: &[T],
        step_s: &[T],
        step_z: &[T],
        α: T,
        lo: T,
        hi: T,
    ) -> bool {
        let serial = self.mpi_world().is_some() || self.cones.len() < 2;
        if !serial {
            if let Some(threading) = self.threading.as_ref().filter(|t| t.cone_workers > 1) {
                let changed = std::sync::atomic::AtomicBool::new(false);
                threading.pool.install(|| {
                    cone_parallel::apply(
                        &mut self.cones,
                        &threading.lanes,
                        threading.inner_parallel,
                        threading.paired,
                        &threading.lane_ways,
                        ds,
                        &|cone, rows, ds| {
                            let mut work: [Vec<T>; 3] = Default::default();
                            if correct_cone(
                                cone,
                                ds,
                                &s[rows.clone()],
                                &z[rows.clone()],
                                &step_s[rows.clone()],
                                &step_z[rows],
                                α,
                                lo,
                                hi,
                                &mut work,
                            ) {
                                changed.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            true
                        },
                    )
                });
                return changed.into_inner();
            }
        }
        let mut changed = false;
        let mut work: [Vec<T>; 3] = Default::default();
        for (cone, rows) in self.cones.iter_mut().zip(&self.rng_cones) {
            changed |= correct_cone(
                cone,
                &mut ds[rows.clone()],
                &s[rows.clone()],
                &z[rows.clone()],
                &step_s[rows.clone()],
                &step_z[rows.clone()],
                α,
                lo,
                hi,
                &mut work,
            );
        }
        changed
    }

    /// Runs a per-cone operation across the cone worker pool (a long orthant
    /// splits its own rows there, `row_chunk`). Returns `None` if no worker
    /// pool is active so the caller falls through to the serial loop.
    fn dispatch_parallel<B, FC>(&mut self, buffers: B, cone_fn: FC) -> Option<bool>
    where
        B: cone_parallel::RowBuffers,
        FC: Fn(&mut SupportedCone<T>, Range<usize>, B) -> bool + Sync,
    {
        let threading = self.threading.as_ref().filter(|t| t.cone_workers > 1)?;
        Some(threading.pool.install(|| {
            cone_parallel::apply(
                &mut self.cones,
                &threading.lanes,
                threading.inner_parallel,
                threading.paired,
                &threading.lane_ways,
                buffers,
                &cone_fn,
            )
        }))
    }

    pub(crate) fn combined_shift_impl(
        &mut self,
        shift: &mut [T],
        step_z: &mut [T],
        step_s: &mut [T],
        σμ: T,
        prepared: bool,
    ) {
        if let Some(world) = self.mpi_world() {
            return self.combined_shift_sharded(world, shift, step_z, step_s, σμ, prepared);
        }
        if self
            .dispatch_parallel(
                (&mut *shift, &mut *step_z, &mut *step_s),
                |cone, _, (sh, sz, ss)| {
                    Self::shift_one(cone, sh, sz, ss, σμ, prepared);
                    true
                },
            )
            .is_some()
        {
            return;
        }
        // As in `step_length`: an operator relative entropy shift (Hessian
        // products, mixed points) splits its kernels on the idle pool.
        let idle = self
            .threading
            .as_ref()
            .filter(|t| t.pool.current_num_threads() > 1);
        for (cone, rng) in zip(&mut self.cones, &self.rng_cones) {
            let shifti = &mut shift[rng.clone()];
            let step_zi = &mut step_z[rng.clone()];
            let step_si = &mut step_s[rng.clone()];
            match idle.filter(|_| cone.is_ore()) {
                Some(t) => t.pool.install(|| {
                    let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                    Self::shift_one(cone, shifti, step_zi, step_si, σμ, prepared)
                }),
                None => Self::shift_one(cone, shifti, step_zi, step_si, σμ, prepared),
            }
        }
    }

    pub(crate) fn prepare_affine_bounds(
        &mut self,
        dz: &mut [T],
        ds: &mut [T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        if self
            .cones
            .iter()
            .any(|c| matches!(c, SupportedCone::PSDTriangleCone(_)))
        {
            let estimate =
                |cone: &mut SupportedCone<T>, dz: &[T], ds: &[T], z: &[T], s: &[T], cap: T| {
                    match cone {
                        SupportedCone::OpRelEntropyCone(c) => {
                            if let Some(a) = c.affine_estimate(dz, ds, z, s, settings, cap) {
                                return (a, a);
                            }
                        }
                        SupportedCone::OpRelEntropyLimitCone(c) => {
                            if let Some(a) = c.affine_estimate(dz, ds, z, s, settings, cap) {
                                return (a, a);
                            }
                        }
                        _ => {}
                    }
                    cone.step_length(dz, ds, z, s, settings, cap)
                };
            if let Some(world) = self.mpi_world() {
                let writes = self.mpi_step_bounds(world, dz, ds, z, s, settings, αmax, true);
                for (i, values) in writes {
                    let r = self.rng_cones[i].clone();
                    let (wz, ws) = values.split_at(r.len());
                    dz[r.clone()].copy_from_slice(wz);
                    ds[r].copy_from_slice(ws);
                }
                return self.fold_step_bounds(αmax, true, None, |cone, rows, cap| {
                    estimate(
                        cone,
                        &dz[rows.clone()],
                        &ds[rows.clone()],
                        &z[rows.clone()],
                        &s[rows],
                        cap,
                    )
                });
            }
            let cached = if let Some(threading) =
                self.threading.as_ref().filter(|t| t.cone_workers > 1)
            {
                if αmax.is_finite() && αmax > T::zero() && !threading.sym_step_lanes.is_empty() {
                    self.sym_step_bounds.resize(self.cones.len(), (αmax, αmax));
                    threading.pool.install(|| {
                        cone_parallel::queued_affine_bounds(
                            &mut self.cones,
                            &mut self.sym_step_bounds,
                            &threading.sym_step_lanes,
                            threading.inner_parallel,
                            threading.paired,
                            &threading.step_lane_ways,
                            &threading.step_costs[0],
                            threading.cone_workers,
                            dz,
                            ds,
                            z,
                            s,
                            settings,
                            αmax,
                        )
                    });
                    true
                } else {
                    false
                }
            } else {
                false
            };
            // Parallelize ORE affine predictor estimates across cones when
            // multiple ORE cones exist on a multi-worker pool (these only
            // feed Mehrotra centering σ and never accept an actual step).
            let ore_count = self.cones.iter().filter(|c| c.is_ore()).count();
            if ore_count >= 2 {
                if let Some(threading) =
                    self.threading.as_ref().filter(|t| t.cone_workers > 1)
                {
                    let (mut αz, mut αs) = (αmax, αmax);
                    for (i, (cone, rows)) in
                        self.cones.iter_mut().zip(self.rng_cones.iter()).enumerate()
                    {
                        if cone.is_ore() {
                            continue;
                        }
                        let (a, b) = if cached && cone.is_symmetric() {
                            self.sym_step_bounds[i]
                        } else if let SupportedCone::PSDTriangleCone(cone) = cone {
                            let cap = T::min(αz, αs);
                            cone.prepare_affine_bounds(&mut dz[rows.clone()], &mut ds[rows.clone()], cap)
                        } else {
                            let cap = T::min(αz, αs);
                            estimate(
                                cone,
                                &dz[rows.clone()],
                                &ds[rows.clone()],
                                &z[rows.clone()],
                                &s[rows.clone()],
                                cap,
                            )
                        };
                        αz = T::min(αz, a);
                        αs = T::min(αs, b);
                    }
                    let cap0 = T::min(αz, αs);
                    let per_cone_ways = threading.cone_workers.div_ceil(ore_count).max(1);
                    let rng = &self.rng_cones;
                    let ore_cap = threading.pool.install(|| {
                        self.cones
                            .par_iter_mut()
                            .enumerate()
                            .filter(|(_, c)| c.is_ore())
                            .map(|(i, c)| {
                                let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                                let r = rng[i].clone();
                                let (a, b) = crate::algebra::with_split_hint(per_cone_ways, || {
                                    estimate(
                                        c,
                                        &dz[r.clone()],
                                        &ds[r.clone()],
                                        &z[r.clone()],
                                        &s[r],
                                        cap0,
                                    )
                                });
                                T::min(cap0, T::min(a, b))
                            })
                            .reduce(|| cap0, |a, b| T::min(a, b))
                    });
                    return (T::min(αz, ore_cap), T::min(αs, ore_cap));
                }
            }
            // As in `step_length`: a single operator relative entropy search on the
            // idle pool batches its trial chain and splits its kernels.
            let idle = self
                .threading
                .as_ref()
                .filter(|t| t.pool.current_num_threads() > 1)
                .map(|t| std::sync::Arc::clone(&t.pool));
            return self.fold_step_bounds(αmax, cached, None, |cone, rows, cap| {
                if let SupportedCone::PSDTriangleCone(cone) = cone {
                    cone.prepare_affine_bounds(&mut dz[rows.clone()], &mut ds[rows], cap)
                } else {
                    let pool = idle.as_ref().filter(|_| cone.is_ore());
                    let check = || {
                        estimate(
                            cone,
                            &dz[rows.clone()],
                            &ds[rows.clone()],
                            &z[rows.clone()],
                            &s[rows],
                            cap,
                        )
                    };
                    if let Some(pool) = pool {
                        pool.install(|| {
                            let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                            check()
                        })
                    } else {
                        check()
                    }
                }
            });
        }
        self.step_length(dz, ds, z, s, settings, αmax)
    }

    /// Whether every cone's step bound is at least `α` (symmetric cones in
    /// binary64). PSD cones answer by Cholesky instead of an eigensolve.
    pub(crate) fn step_admits(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        α: T,
    ) -> bool {
        debug_assert!(self.is_symmetric());
        fn set<T: FloatT>(cones: &mut [SupportedCone<T>], on: bool) {
            for cone in cones {
                if let SupportedCone::PSDTriangleCone(c) = cone {
                    c.admit = on;
                }
            }
        }
        set(&mut self.cones, true);
        let (αz, αs) = self.step_length(dz, ds, z, s, settings, α);
        set(&mut self.cones, false);
        αz >= α && αs >= α
    }

    /// [`Cone::step_length`] of the combined direction the KKT system just
    /// solved: at MPFR precision its PSD cones take W⁻ᵀΔs from the
    /// complementarity row (see `PSDTriangleCone::kkt_bounds`).
    pub(crate) fn kkt_step_length(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        // The combined offset and step bounds use the same cone owner.
        self.use_offsets(T::IS_MPFR);
        self.free_ore_kkt(Some(settings.max_step_fraction));
        let out = self.step_length(dz, ds, z, s, settings, αmax);
        self.free_ore_kkt(None);
        self.use_offsets(false);
        out
    }

    pub(crate) fn has_ore(&self) -> bool {
        self.get_type_count(SupportedConeTag::OpRelEntropyCone) != 0
            || self.get_type_count(SupportedConeTag::OpRelEntropyLimitCone) != 0
            || self.get_type_count(SupportedConeTag::HermitianOpRelEntropyCone) != 0
    }

    /// True if at least one operator relative entropy block uses Hessian
    /// products in place of a dense inverse-Hessian factor.
    pub fn has_free_ore(&self) -> bool {
        self.free_ore_ranges().next().is_some()
    }

    pub(crate) fn ore_corrector(&mut self, on: bool) {
        for c in self.iter_mut() {
            match c {
                SupportedCone::OpRelEntropyCone(c) => c.set_corrector(on),
                SupportedCone::OpRelEntropyLimitCone(c) => c.set_corrector(on),
                SupportedCone::HermitianOpRelEntropyCone(c) => c.set_corrector(on),
                _ => {}
            }
        }
    }

    pub(crate) fn free_ore_kkt(&mut self, fraction: Option<T>) {
        for cone in self.cones.iter_mut() {
            match cone {
                SupportedCone::OpRelEntropyCone(c) if c.matrix_free() => c.set_kkt(fraction),
                SupportedCone::OpRelEntropyLimitCone(c) if c.matrix_free() => c.set_kkt(fraction),
                _ => {}
            }
        }
    }

    pub(crate) fn free_ore_ranges(&self) -> impl Iterator<Item = &Range<usize>> {
        self.cones
            .iter()
            .zip(&self.rng_cones)
            .filter_map(|(cone, rows)| match cone {
                SupportedCone::OpRelEntropyCone(c) if c.matrix_free() => Some(rows),
                SupportedCone::OpRelEntropyLimitCone(c) if c.matrix_free() => Some(rows),
                _ => None,
            })
    }

    /// Choose one combined step certified on every matrix-free ORE block.
    /// An exact step already tested by a combined KKT search can be reused.
    pub(crate) fn certify_ore_step<'a>(
        blocks: impl IntoIterator<Item = (&'a mut Self, [&'a [T]; 4])>,
        settings: &CoreSettings<T>,
        mut alpha: T,
        kkt: bool,
        pool: Option<&rayon::ThreadPool>,
    ) -> T {
        let mut trials = Vec::new();
        for (block, [dz, ds, z, s]) in blocks {
            for (cone, rows) in block.cones.iter_mut().zip(&block.rng_cones) {
                let accepted = match cone {
                    SupportedCone::OpRelEntropyCone(c) if c.matrix_free() => c.take_certified(),
                    SupportedCone::OpRelEntropyLimitCone(c) if c.matrix_free() => {
                        c.take_certified()
                    }
                    _ => continue,
                };
                let values = [dz, ds, z, s].map(|v| &v[rows.clone()]);
                trials.push((&*cone, accepted, values));
            }
        }
        if !(kkt && alpha > T::zero() && trials.iter().any(|(_, a, _)| *a == alpha)) {
            alpha *= settings.max_step_fraction;
        }
        let pool = pool.filter(|p| p.current_num_threads() > 1);
        while alpha > settings.min_terminate_step_length {
            let ok = match pool {
                Some(pool) if trials.len() > 1 => pool.install(|| {
                    trials.par_iter().all(|(cone, accepted, [dz, ds, z, s])| {
                        if *accepted == alpha {
                            return true;
                        }
                        let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                        match cone {
                            SupportedCone::OpRelEntropyCone(c) => c.certifies(dz, ds, z, s, alpha),
                            SupportedCone::OpRelEntropyLimitCone(c) => {
                                c.certifies(dz, ds, z, s, alpha)
                            }
                            _ => unreachable!(),
                        }
                    })
                }),
                Some(pool) => trials.iter().all(|(cone, accepted, [dz, ds, z, s])| {
                    if *accepted == alpha {
                        return true;
                    }
                    pool.install(|| {
                        let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                        match cone {
                            SupportedCone::OpRelEntropyCone(c) => c.certifies(dz, ds, z, s, alpha),
                            SupportedCone::OpRelEntropyLimitCone(c) => {
                                c.certifies(dz, ds, z, s, alpha)
                            }
                            _ => unreachable!(),
                        }
                    })
                }),
                None => trials.iter().all(|(cone, accepted, [dz, ds, z, s])| {
                    if *accepted == alpha {
                        return true;
                    }
                    match cone {
                        SupportedCone::OpRelEntropyCone(c) => c.certifies(dz, ds, z, s, alpha),
                        SupportedCone::OpRelEntropyLimitCone(c) => c.certifies(dz, ds, z, s, alpha),
                        _ => unreachable!(),
                    }
                }),
            };
            if ok {
                return alpha;
            }
            alpha *= settings.linesearch_backtrack_step;
        }
        T::zero()
    }

    /// W·Δz = p1 + τ·p2 of the direction the KKT system just solved, on the
    /// PSD cones its solver formed it for (`blocks`, in cone order); each
    /// cone's next prepared affine or KKT bound consumes it. None clears.
    #[allow(clippy::type_complexity)]
    pub(crate) fn set_scaled_dz(&mut self, dz: Option<(&[T], Option<(T, &[T])>, &[bool])>) {
        let dz = dz.filter(|(_, _, blocks)| blocks.len() == self.cones.len());
        let ranges = &self.rng_cones;
        let set = |(i, cone): (usize, &mut SupportedCone<T>)| {
            if let SupportedCone::PSDTriangleCone(c) = cone {
                let rows = ranges[i].clone();
                c.set_scaled_dz(dz.filter(|(_, _, blocks)| blocks[i]).map(|(p1, p2, _)| {
                    (&p1[rows.clone()], p2.map(|(τ, p2)| (τ, &p2[rows.clone()])))
                }));
            }
        };
        match self
            .threading
            .as_ref()
            .filter(|t| t.cone_workers > 1 && dz.is_some())
        {
            Some(t) => t
                .pool
                .install(|| self.cones.par_iter_mut().enumerate().for_each(set)),
            None => self.cones.iter_mut().enumerate().for_each(set),
        }
    }

    fn use_offsets(&mut self, on: bool) {
        for cone in &mut self.cones {
            if let SupportedCone::PSDTriangleCone(c) = cone {
                c.use_offset(on);
            }
        }
    }

    /// Evaluate `y = Hs * x` only on cones with `mask[i] == true`, skipping
    /// cones whose outputs will be overwritten (e.g. ORE cones or eliminated
    /// binary64 condensed rows).
    pub(crate) fn mul_Hs_selected(&mut self, y: &mut [T], x: &[T], work: &mut [T], mask: &[bool]) {
        debug_assert_eq!(mask.len(), self.cones.len());
        if mask.iter().all(|&v| v) {
            return self.mul_Hs(y, x, work);
        }
        if !mask.iter().any(|&v| v) {
            return;
        }
        let selected_count = mask.iter().filter(|&&v| v).count();
        if selected_count > 1 {
            if let Some(threading) = self.threading.as_ref().filter(|t| t.cone_workers > 1) {
                let mut y_parts: Vec<&mut [T]> = Vec::with_capacity(self.cones.len());
                let mut w_parts: Vec<&mut [T]> = Vec::with_capacity(self.cones.len());
                let (mut y_rest, mut w_rest) = (y, work);
                for rng in &self.rng_cones {
                    let (yp, yt) = std::mem::take(&mut y_rest).split_at_mut(rng.len());
                    let (wp, wt) = std::mem::take(&mut w_rest).split_at_mut(rng.len());
                    y_parts.push(yp);
                    w_parts.push(wp);
                    y_rest = yt;
                    w_rest = wt;
                }
                let rngs = &self.rng_cones;
                threading.pool.install(|| {
                    self.cones
                        .par_iter_mut()
                        .zip(y_parts.into_par_iter())
                        .zip(w_parts.into_par_iter())
                        .enumerate()
                        .for_each(|(i, ((cone, yi), wi))| {
                            if mask[i] {
                                cone.mul_Hs(yi, &x[rngs[i].clone()], wi);
                            }
                        });
                });
                return;
            }
        }
        for (i, (cone, rng)) in zip(&mut self.cones, &self.rng_cones).enumerate() {
            if mask[i] {
                cone.mul_Hs(&mut y[rng.clone()], &x[rng.clone()], &mut work[rng.clone()]);
            }
        }
    }

    /// Configure the reusable cone worker pool. Zero chooses the available
    /// CPU budget; one and structurally small workloads keep the serial path.
    /// Native BLAS must use one thread when cone workers execute PSD kernels.
    pub fn configure_threads(&mut self, threads: usize) -> Result<(), rayon::ThreadPoolBuildError> {
        self.threading = ConeThreading::new(&self.cones, threads, None, None)?;
        Ok(())
    }

    /// Admit the shared pool for the preprocessed KKT as well as cone work.
    pub(crate) fn configure_threads_for_kkt(
        &mut self,
        threads: usize,
        p: &CscMatrix<T>,
        a: &CscMatrix<T>,
        condensed: bool,
    ) -> Result<(), rayon::ThreadPoolBuildError> {
        let needs_assembly_cost = condensed
            && crate::solver::core::worker_budget(threads)
                > cone_parallel::useful_width(&self.cones, Some(a.n), None);
        let assembly = needs_assembly_cost
            .then(|| self.psd_assembly_work(a))
            .flatten();
        self.threading = ConeThreading::new(&self.cones, threads, Some((p, a)), assembly)?;
        Ok(())
    }

    /// Exact products of a condensed PSD Schur's left dots, Σ_b Σ_{a≤b}
    /// nnz_a over each PSD cone's touching columns in order. Retained
    /// equalities and orthant rows contribute no PSD terms.
    #[cfg(test)]
    fn psd_left_dot_terms(&self, a: &CscMatrix<T>) -> Option<u128> {
        let mut owner = vec![usize::MAX; a.m];
        let mut psd = 0;
        for (cone, rows) in self.cones.iter().zip(&self.rng_cones) {
            match cone {
                SupportedCone::PSDTriangleCone(_) => {
                    owner[rows.clone()].fill(psd);
                    psd += 1;
                }
                SupportedCone::ZeroCone(_) | SupportedCone::NonnegativeCone(_) => {}
                _ => return None,
            }
        }
        if psd < 2 {
            return None;
        }
        let (mut running, mut count) = (vec![0u128; psd], vec![0u128; psd]);
        let (mut touched, mut terms) = (Vec::new(), 0u128);
        for j in 0..a.n {
            for &row in &a.rowval[a.colptr[j]..a.colptr[j + 1]] {
                let k = owner[row];
                if k != usize::MAX {
                    if count[k] == 0 {
                        touched.push(k);
                    }
                    count[k] += 1;
                }
            }
            for k in touched.drain(..) {
                running[k] += count[k];
                terms += running[k];
                count[k] = 0;
            }
        }
        Some(terms)
    }

    /// Condensed PSD Schur assembly work in scalar `T` operations: exact
    /// left-dot terms plus `2·d³` per dense column touching a PSD cone of
    /// order `d` (congruence `G⁻¹·A_j·G⁻¹`). Sparse single-PSD instances
    /// return `None` so `useful_width` preserves `lone_units`.
    fn psd_assembly_work(&self, a: &CscMatrix<T>) -> Option<u128> {
        let mut owner = vec![usize::MAX; a.m];
        let mut orders = Vec::new();
        for (cone, rows) in self.cones.iter().zip(&self.rng_cones) {
            match cone {
                SupportedCone::PSDTriangleCone(c) => {
                    let id = orders.len();
                    owner[rows.clone()].fill(id);
                    orders.push(c.n as u128);
                }
                SupportedCone::ZeroCone(_)
                | SupportedCone::NonnegativeCone(_)
                | SupportedCone::SecondOrderCone(_) => {}
                _ => return None,
            }
        }
        let psd = orders.len();
        if psd == 0 {
            return None;
        }
        let (mut running, mut count) = (vec![0u128; psd], vec![0u128; psd]);
        let (mut touched, mut terms, mut congruence_ops) = (Vec::new(), 0u128, 0u128);
        for j in 0..a.n {
            for &row in &a.rowval[a.colptr[j]..a.colptr[j + 1]] {
                let k = owner[row];
                if k != usize::MAX {
                    if count[k] == 0 {
                        touched.push(k);
                    }
                    count[k] += 1;
                }
            }
            for k in touched.drain(..) {
                let c = count[k];
                let d = orders[k];
                running[k] += c;
                terms = terms.saturating_add(running[k]);
                if d >= 16 && c >= d {
                    // Dense column congruence `G⁻¹·A_j·G⁻¹` uses RNS-BLAS AVX2
                    // arithmetic; pricing at d³/2 matches measured crossover.
                    congruence_ops = congruence_ops.saturating_add((d * d * d) / 2);
                }
                count[k] = 0;
            }
        }
        // For few-cone problems (`psd <= 4`), cap congruence-only widening to 16
        // workers (12 units * 1.25 = 15..16) to stay within one NUMA locality
        // and bound per-thread MPFR/RNS scratch RAM.
        let capped_cong = if psd <= 4 {
            congruence_ops.min(13u128 * 64 * 64 * 64)
        } else {
            congruence_ops
        };
        if psd >= 2 {
            Some(terms.saturating_add(capped_cong))
        } else if capped_cong > 0 {
            Some(capped_cong)
        } else {
            None
        }
    }

    /// Drop a pool whose binary64 cone phases are light when the KKT factor
    /// runs on one thread: its other users (short residual and vector
    /// phases) only wake cold cores.
    pub(crate) fn release_idle_pool(&mut self, kkt_threads: usize) {
        if kkt_threads <= 1 && self.threading.as_ref().is_some_and(|t| t.light) {
            self.threading = None;
        }
    }

    /// Number of workers actually selected after the small-work cutoff.
    pub fn cone_threads(&self) -> usize {
        self.threading
            .as_ref()
            .map_or(1, |t| t.pool.current_num_threads())
    }

    /// Share the same worker budget with sequential KKT block phases.
    #[doc(hidden)]
    pub fn thread_pool(&self) -> Option<std::sync::Arc<rayon::ThreadPool>> {
        self.threading.as_ref().map(|t| t.pool.clone())
    }

    /// Whether any member has rows the centrality correctors act on
    /// (nonnegative orthant, second-order cone, or PSD cone at any precision).
    pub(crate) fn has_correctable(&self) -> bool {
        self.iter().any(|c| {
            matches!(
                c,
                SupportedCone::NonnegativeCone(_)
                    | SupportedCone::SecondOrderCone(_)
                    | SupportedCone::PSDTriangleCone(_)
            )
        })
    }

    pub fn len(&self) -> usize {
        self.cones.len()
    }
    pub fn is_empty(&self) -> bool {
        self.cones.is_empty()
    }
    pub fn iter(&self) -> std::slice::Iter<'_, SupportedCone<T>> {
        self.cones.iter()
    }
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, SupportedCone<T>> {
        self.cones.iter_mut()
    }
    pub(crate) fn get_type_count(&self, tag: SupportedConeTag) -> usize {
        self.type_counts[tag as usize]
    }

    /// `update_scaling` whose idle cone-queue workers also run `tail`; every
    /// tail job has run when it returns. Without the cone queue the
    /// remaining jobs run on the shared pool.
    pub(crate) fn update_scaling_with_tail(
        &mut self,
        s: &[T],
        z: &[T],
        μ: T,
        tail: Vec<crate::algebra::Job<'_>>,
    ) -> bool {
        self.scale_with_tail(s, z, μ, Some(crate::algebra::TailJobs::new(tail)))
    }

    fn scale_with_tail(
        &mut self,
        s: &[T],
        z: &[T],
        μ: T,
        tail: Option<crate::algebra::TailJobs<'_>>,
    ) -> bool {
        let world = self.mpi_world();
        let mut copies = Vec::new();
        if world.is_none() {
            for &(i, j) in &self.psd_predecessors {
                let equal = |v: &[T]| {
                    v[self.rng_cones[i].clone()]
                        .iter()
                        .zip(&v[self.rng_cones[j].clone()])
                        .all(|(&a, &b)| crate::algebra::same_scalar(a, b))
                };
                if equal(s) && equal(z) {
                    copies.push((i, j));
                }
            }
        }
        let skip_starts: Vec<usize> = copies
            .iter()
            .map(|&(i, _)| self.rng_cones[i].start)
            .collect();
        let skip = |rows: &Range<usize>| {
            !rows.is_empty() && skip_starts.binary_search(&rows.start).is_ok()
        };
        let threading = self.threading.as_ref().filter(|t| t.cone_workers > 1);
        let queued = if let Some(world) = world {
            Some(self.update_scaling_sharded(world, s, z, μ, tail.as_ref()))
        } else {
            threading.and_then(|t| {
                t.update_scaling(
                    &mut self.cones,
                    s,
                    z,
                    μ,
                    tail.as_ref(),
                    |_, rows| skip(rows),
                    &[],
                )
            })
        };
        if let Some(tail) = tail {
            match self.thread_pool() {
                Some(pool) => pool.install(|| tail.finish(pool.current_num_threads())),
                None => tail.finish(1),
            }
        }
        let ok = if let Some(ok) = queued {
            ok
        } else if let Some(ok) = self.dispatch_parallel((), |cone, rows, ()| {
            skip(&rows) || cone.update_scaling(&s[rows.clone()], &z[rows], μ)
        }) {
            ok
        } else {
            self.cones.iter_mut().zip(&self.rng_cones).all(|(c, rows)| {
                skip(rows) || c.update_scaling(&s[rows.clone()], &z[rows.clone()], μ)
            })
        };
        if ok {
            // Ascending order also resolves chains of three or more equal cones.
            for (i, j) in copies {
                let (before, after) = self.cones.split_at_mut(i);
                let (SupportedCone::PSDTriangleCone(src), SupportedCone::PSDTriangleCone(dst)) =
                    (&before[j], &mut after[0])
                else {
                    unreachable!()
                };
                dst.copy_scaling_from(src);
            }
        }
        ok
    }
}

impl<T> Cone<T> for CompositeCone<T>
where
    T: FloatT,
{
    fn degree(&self) -> usize {
        self.degree
    }

    fn numel(&self) -> usize {
        self.numel
    }

    fn is_symmetric(&self) -> bool {
        self._is_symmetric
    }

    fn is_sparse_expandable(&self) -> bool {
        //This should probably never be called
        //self.cones.iter().any(|cone| cone.is_sparse_expandable())
        unreachable!();
    }

    fn rectify_equilibration(&self, δ: &mut [T], e: &[T]) -> bool {
        let mut any_changed = false;

        // we will update e <- δ .* e using return values
        // from this function.  default is to do nothing at all
        δ.fill(T::one());
        for (cone, rng) in zip(&self.cones, &self.rng_cones) {
            let δi = &mut δ[rng.clone()];
            let ei = &e[rng.clone()];
            if let Some((&first, rest)) = ei.split_first() {
                if rest.iter().all(|&v| v == first) {
                    continue;
                }
            }
            any_changed |= cone.rectify_equilibration(δi, ei);
        }
        any_changed
    }

    fn margins(&mut self, z: &mut [T], pd: PrimalOrDualCone) -> (T, T) {
        if let Some(world) = self.mpi_world() {
            return self.margins_sharded(world, z, pd);
        }
        let mut α = T::max_value();
        let mut β = T::zero();
        // Each PSD margin is a full eigendecomposition: evaluate the cones in
        // the pool, then fold in cone order (the same min and sum sequence).
        let contiguous = self
            .rng_cones
            .iter()
            .scan(0usize, |end, rng| {
                let ok = rng.start == *end;
                *end = rng.end;
                Some(ok)
            })
            .all(|ok| ok);
        if let Some(threading) = self
            .threading
            .as_ref()
            .filter(|t| t.cone_workers > 1 && self.cones.len() > 1 && contiguous)
        {
            let mut parts: Vec<&mut [T]> = Vec::with_capacity(self.cones.len());
            let mut rest = &mut *z;
            for rng in &self.rng_cones {
                let (part, tail) = std::mem::take(&mut rest).split_at_mut(rng.len());
                parts.push(part);
                rest = tail;
            }
            let margins: Vec<(T, T)> = threading.pool.install(|| {
                self.cones
                    .par_iter_mut()
                    .zip(parts.into_par_iter())
                    .with_min_len(threading.cone_chunk)
                    .map(|(cone, part)| cone.margins(part, pd))
                    .collect()
            });
            for (αi, βi) in margins {
                α = T::min(α, αi);
                β += βi;
            }
            return (α, β);
        }
        for (cone, rng) in zip(&mut self.cones, &self.rng_cones) {
            let (αi, βi) = cone.margins(&mut z[rng.clone()], pd);
            α = T::min(α, αi);
            β += βi;
        }
        (α, β)
    }

    fn scaled_unit_shift(&self, z: &mut [T], α: T, pd: PrimalOrDualCone) {
        for (cone, rng) in zip(&self.cones, &self.rng_cones) {
            cone.scaled_unit_shift(&mut z[rng.clone()], α, pd);
        }
    }

    fn unit_initialization(&self, z: &mut [T], s: &mut [T]) {
        for (cone, rng) in zip(&self.cones, &self.rng_cones) {
            cone.unit_initialization(&mut z[rng.clone()], &mut s[rng.clone()]);
        }
    }

    fn set_identity_scaling(&mut self) {
        for cone in self.iter_mut() {
            cone.set_identity_scaling();
        }
    }

    fn update_scaling(&mut self, s: &[T], z: &[T], μ: T) -> bool {
        self.scale_with_tail(s, z, μ, None)
    }

    fn Hs_is_diagonal(&self) -> bool {
        //This function should probably never be called since
        //we only us it to interrogate the blocks, but we can
        //implement something reasonable anyway
        self.cones.iter().all(|cone| cone.Hs_is_diagonal())
    }

    #[allow(non_snake_case)]
    fn get_Hs(&self, Hsblock: &mut [T]) {
        if let Some(threading) = self
            .threading
            .as_ref()
            .filter(|t| t.cone_workers > 1 && self.cones.len() >= 1024)
        {
            let contiguous = self
                .rng_blocks
                .iter()
                .scan(0usize, |end, rng| {
                    let ok = rng.start == *end;
                    *end = rng.end;
                    Some(ok)
                })
                .all(|ok| ok);
            if contiguous {
                let mut parts: Vec<&mut [T]> = Vec::with_capacity(self.cones.len());
                let mut rest = &mut *Hsblock;
                for rng in &self.rng_blocks {
                    let (part, tail) = std::mem::take(&mut rest).split_at_mut(rng.len());
                    parts.push(part);
                    rest = tail;
                }
                threading.pool.install(|| {
                    self.cones
                        .par_iter()
                        .zip(parts.into_par_iter())
                        .with_min_len(threading.cone_chunk.max(64))
                        .for_each(|(cone, part)| cone.get_Hs(part));
                });
                return;
            }
        }
        for (cone, rng) in zip(&self.cones, &self.rng_blocks) {
            cone.get_Hs(&mut Hsblock[rng.clone()]);
        }
    }

    fn mul_Hs(&mut self, y: &mut [T], x: &[T], work: &mut [T]) {
        if let Some(world) = self.mpi_world() {
            return self.mpi_vector(world, y, work, |cone, rows, y, work| {
                cone.mul_Hs(y, &x[rows], work);
            });
        }
        if self
            .dispatch_parallel((&mut *y, &mut *work), |cone, rows, (y, work)| {
                cone.mul_Hs(y, &x[rows], work);
                true
            })
            .is_some()
        {
            return;
        }
        for (cone, rng) in zip(&mut self.cones, &self.rng_cones) {
            cone.mul_Hs(&mut y[rng.clone()], &x[rng.clone()], &mut work[rng.clone()]);
        }
    }

    fn affine_ds(&self, ds: &mut [T], s: &[T]) {
        if let Some(threading) = self
            .threading
            .as_ref()
            .filter(|t| t.cone_workers > 1 && self.cones.len() >= 1024)
        {
            let contiguous = self
                .rng_cones
                .iter()
                .scan(0usize, |end, rng| {
                    let ok = rng.start == *end;
                    *end = rng.end;
                    Some(ok)
                })
                .all(|ok| ok);
            if contiguous {
                let mut parts: Vec<&mut [T]> = Vec::with_capacity(self.cones.len());
                let mut rest = &mut *ds;
                for rng in &self.rng_cones {
                    let (part, tail) = std::mem::take(&mut rest).split_at_mut(rng.len());
                    parts.push(part);
                    rest = tail;
                }
                let rngs = &self.rng_cones;
                threading.pool.install(|| {
                    self.cones
                        .par_iter()
                        .zip(parts.into_par_iter())
                        .zip(rngs.par_iter())
                        .with_min_len(threading.cone_chunk.max(64))
                        .for_each(|((cone, dsi), rng)| cone.affine_ds(dsi, &s[rng.clone()]));
                });
                return;
            }
        }
        for (cone, rng) in zip(&self.cones, &self.rng_cones) {
            let dsi = &mut ds[rng.clone()];
            let si = &s[rng.clone()];
            cone.affine_ds(dsi, si);
        }
    }

    fn combined_ds_shift(&mut self, shift: &mut [T], step_z: &mut [T], step_s: &mut [T], σμ: T) {
        self.combined_shift_impl(shift, step_z, step_s, σμ, false);
    }

    fn Δs_from_Δz_offset(&mut self, out: &mut [T], ds: &[T], work: &mut [T], z: &[T]) {
        if let Some(world) = self.mpi_world() {
            return self.mpi_vector(world, out, work, |cone, rows, out, work| {
                cone.Δs_from_Δz_offset(out, &ds[rows.clone()], work, &z[rows]);
            });
        }
        if self
            .dispatch_parallel((&mut *out, &mut *work), |cone, rows, (out, work)| {
                cone.Δs_from_Δz_offset(out, &ds[rows.clone()], work, &z[rows]);
                true
            })
            .is_some()
        {
            return;
        }
        for (cone, rng) in zip(&mut self.cones, &self.rng_cones) {
            cone.Δs_from_Δz_offset(
                &mut out[rng.clone()],
                &ds[rng.clone()],
                &mut work[rng.clone()],
                &z[rng.clone()],
            );
        }
    }

    fn step_length(
        &mut self,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
    ) -> (T, T) {
        let cached_sym = if let Some(world) = self.mpi_world() {
            self.mpi_step_bounds(world, dz, ds, z, s, settings, αmax, false);
            true
        } else if let Some(threading) = self.threading.as_ref().filter(|t| t.cone_workers > 1) {
            if αmax.is_finite() && αmax > T::zero() && !threading.sym_step_lanes.is_empty() {
                self.sym_step_bounds.resize(self.cones.len(), (αmax, αmax));
                threading.pool.install(|| {
                    cone_parallel::queued_sym_step_bounds(
                        &mut self.cones,
                        &mut self.sym_step_bounds,
                        &threading.sym_step_lanes,
                        threading.inner_parallel,
                        threading.paired,
                        &threading.step_lane_ways,
                        &threading.step_costs[1],
                        threading.cone_workers,
                        dz,
                        ds,
                        z,
                        s,
                        settings,
                        αmax,
                    )
                });
                true
            } else {
                false
            }
        } else {
            false
        };

        let nonsym = self
            .mpi_world()
            .is_none()
            .then_some((dz, ds, z, s, settings));
        // The serial fold blocks the caller: a nonsymmetric cone's search
        // runs on the idle pool, where its dense kernels may split.
        let idle = self
            .threading
            .as_ref()
            .filter(|t| t.pool.current_num_threads() > 1)
            .map(|t| std::sync::Arc::clone(&t.pool));
        self.fold_step_bounds(αmax, cached_sym, nonsym, |cone, rows, cap| {
            let eval_cone = |cone: &mut SupportedCone<T>| match cone {
                SupportedCone::OpRelEntropyCone(o) => o.step_length_with_cap(
                    &dz[rows.clone()],
                    &ds[rows.clone()],
                    &z[rows.clone()],
                    &s[rows.clone()],
                    settings,
                    cap,
                    false,
                ),
                SupportedCone::OpRelEntropyLimitCone(o) => o.step_length_with_cap(
                    &dz[rows.clone()],
                    &ds[rows.clone()],
                    &z[rows.clone()],
                    &s[rows.clone()],
                    settings,
                    cap,
                    false,
                ),
                _ => cone.step_length(
                    &dz[rows.clone()],
                    &ds[rows.clone()],
                    &z[rows.clone()],
                    &s[rows.clone()],
                    settings,
                    cap,
                ),
            };
            if let (Some(pool), true) = (&idle, cone.is_ore()) {
                return pool.install(|| {
                    let _inner = sdpx_arithmetic::inner_parallel::Guard::enter();
                    eval_cone(cone)
                });
            }
            eval_cone(cone)
        })
    }
}

/// One cone's Gondzio correction on its own row slices (see
/// `CompositeCone::centrality_correction`).
#[allow(clippy::too_many_arguments)]
fn correct_cone<T: FloatT>(
    cone: &mut SupportedCone<T>,
    ds: &mut [T],
    s: &[T],
    z: &[T],
    step_s: &[T],
    step_z: &[T],
    α: T,
    lo: T,
    hi: T,
    work: &mut [Vec<T>; 3],
) -> bool {
    use crate::algebra::{MatrixShape, VectorMath};
    use crate::solver::default::band_correction;
    let [trial, ss, zz] = work;
    match cone {
        SupportedCone::NonnegativeCone(_) => {
            let mut changed = false;
            for i in 0..ds.len() {
                let v = (s[i] + α * step_s[i]) * (z[i] + α * step_z[i]);
                if let Some(t) = band_correction(v, lo, hi) {
                    ds[i] -= t;
                    changed = true;
                }
            }
            changed
        }
        SupportedCone::SecondOrderCone(soc) => {
            let n = ds.len();
            if n == 3 {
                // Zero-allocation stack path for SOC3: apply α before W/W^{-T}
                // so large step directions cannot overflow prior to scaling.
                let ts3 = [
                    s[0] + α * step_s[0],
                    s[1] + α * step_s[1],
                    s[2] + α * step_s[2],
                ];
                let tz3 = [
                    z[0] + α * step_z[0],
                    z[1] + α * step_z[1],
                    z[2] + α * step_z[2],
                ];
                let mut ss3 = [T::zero(); 3];
                let mut zz3 = [T::zero(); 3];
                soc.mul_Winv(MatrixShape::T, &mut ss3, &ts3, T::one(), T::zero());
                soc.mul_W(MatrixShape::N, &mut zz3, &tz3, T::one(), T::zero());
                let v0 = ss3.dot(&zz3);
                let tail = [
                    ss3[0] * zz3[1] + zz3[0] * ss3[1],
                    ss3[0] * zz3[2] + zz3[0] * ss3[2],
                ];
                let norm = tail.norm();
                let (tp, tm) = (
                    band_correction(v0 + norm, lo, hi),
                    band_correction(v0 - norm, lo, hi),
                );
                if tp.is_none() && tm.is_none() {
                    return false;
                }
                let (tp, tm) = (tp.unwrap_or(T::zero()), tm.unwrap_or(T::zero()));
                let half = T::from_f64(0.5).unwrap();
                ds[0] -= half * (tp + tm);
                if norm > T::zero() {
                    let scale = half * (tp - tm) / norm;
                    ds[1] -= scale * tail[0];
                    ds[2] -= scale * tail[1];
                }
                return true;
            }
            (trial.resize(n, T::zero()), ss.resize(n, T::zero()), zz.resize(n, T::zero()));
            trial.waxpby(T::one(), s, α, step_s);
            soc.mul_Winv(MatrixShape::T, ss, trial, T::one(), T::zero());
            trial.waxpby(T::one(), z, α, step_z);
            soc.mul_W(MatrixShape::N, zz, trial, T::one(), T::zero());
            // v = ss ∘ zz = (ss·zz, ss₀ z̄ + zz₀ s̄)
            let v0 = ss.dot(zz);
            trial.clear();
            trial.extend((1..n).map(|k| ss[0] * zz[k] + zz[0] * ss[k]));
            let norm = trial.norm();
            let (tp, tm) = (
                band_correction(v0 + norm, lo, hi),
                band_correction(v0 - norm, lo, hi),
            );
            if tp.is_none() && tm.is_none() {
                return false;
            }
            let (tp, tm) = (tp.unwrap_or(T::zero()), tm.unwrap_or(T::zero()));
            let half = T::from_f64(0.5).unwrap();
            ds[0] -= half * (tp + tm);
            if norm > T::zero() {
                let scale = half * (tp - tm) / norm;
                for (k, &w) in trial.iter().enumerate() {
                    ds[1 + k] -= scale * w;
                }
            }
            true
        }
        SupportedCone::PSDTriangleCone(psd) => {
            psd.centrality_correction(ds, s, z, step_s, step_z, α, lo, hi)
        }
        _ => false,
    }
}

