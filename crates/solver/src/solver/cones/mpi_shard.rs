//! MPI rank-sharding for `CompositeCone<T>`: partitions PSD cones by
//! measured cost across ranks and allgathers per-cone outputs in cone order.
#![allow(non_snake_case)]

use super::*;

impl<T: FloatT> CompositeCone<T> {
    /// Per-cone scaling-state size exchanged between ranks: only PSD
    /// cones carry nontrivial state (R, Rinv, λ). Every other cone type
    /// recomputes its (cheap, deterministic) update on all ranks.
    pub(super) fn scaling_state_len(cone: &SupportedCone<T>) -> usize {
        match cone {
            SupportedCone::PSDTriangleCone(c) => c.scaling_state_len(),
            _ => 0,
        }
    }

    /// Shardable per-cone work ∝ n³ (SVD, congruence products, eig); svec
    /// numel ~ n², so `numel^1.5` is the cost proxy. Stateless cones carry
    /// unit cost — they run on every rank anyway.
    fn mpi_work_cost(cone: &SupportedCone<T>) -> u64 {
        let numel = cone.numel() as f64;
        if Self::scaling_state_len(cone) > 0 {
            numel.powf(1.5).max(1.0) as u64
        } else {
            1
        }
    }

    /// Cost-balanced contiguous cone partition shared by every sharded
    /// method and its field gather — all ranks derive identical bounds.
    fn mpi_blocks(&self, world: crate::mpi::World) -> Vec<(usize, usize)> {
        let costs: Vec<u64> = match &self.mpi_costs {
            Some(costs) => costs.clone(),
            None => self.cones.iter().map(Self::mpi_work_cost).collect(),
        };
        crate::mpi::cost_ranges(&costs, world.size())
    }

    fn pack_scaling_state(cone: &SupportedCone<T>, out: &mut Vec<T>) {
        if let SupportedCone::PSDTriangleCone(c) = cone {
            c.pack_scaling_state(out);
        }
    }

    fn unpack_scaling_state(cone: &mut SupportedCone<T>, src: &[T]) {
        if let SupportedCone::PSDTriangleCone(c) = cone {
            c.unpack_scaling_state(src);
        }
    }

    /// The shared MPI world when the problem has at least one PSD cone
    /// (the only cone type worth sharding). Stateless cones still run on
    /// every rank, so the gate is identical on all ranks.
    pub(super) fn mpi_world(&self) -> Option<crate::mpi::World> {
        crate::mpi::World::get()
            .filter(|_| self.cones.iter().any(|c| Self::scaling_state_len(c) > 0))
    }

    /// Allgather packed per-cone fields over `world`. `widths[i]` is
    /// cone `i`'s field count in `T` elements (zero for cones that carry
    /// no exchanged state); `blocks` is the shared per-rank cone partition
    /// (see [`Self::mpi_blocks`]); `fields` holds `(index, data)` pairs for
    /// this rank's owned cones in cone order. Returns every cone's
    /// fields concatenated in cone order, bitwise identical on all ranks.
    fn gather_fields(
        world: crate::mpi::World,
        ncones: usize,
        widths: &[usize],
        blocks: &[(usize, usize)],
        fields: &[(usize, Vec<T>)],
    ) -> Vec<T> {
        let mut offsets = Vec::with_capacity(ncones + 1);
        offsets.push(0usize);
        for &w in widths {
            offsets.push(offsets.last().unwrap() + w);
        }
        let gather_ranges: Vec<(usize, usize)> = blocks
            .iter()
            .map(|&(b0, len)| (offsets[b0], offsets[b0 + len] - offsets[b0]))
            .collect();
        let owned = blocks[world.rank()];
        let (g0, g1) = (offsets[owned.0], offsets[owned.0 + owned.1]);
        let mut local = Vec::with_capacity(g1 - g0);
        for &(i, ref data) in fields {
            if !(owned.0..owned.0 + owned.1).contains(&i) || widths[i] == 0 {
                continue;
            }
            debug_assert_eq!(data.len(), widths[i]);
            local.extend_from_slice(data);
        }
        debug_assert_eq!(local.len(), g1 - g0);
        let mut all = vec![T::zero(); *offsets.last().unwrap()];
        world.gather_slice(&local, &gather_ranges, &mut all);
        all
    }

    /// Prefix offsets matching `gather_fields`' layout, so callers can
    /// locate cone `i`'s fields inside the returned buffer.
    fn field_offsets(widths: &[usize]) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(widths.len() + 1);
        offsets.push(0usize);
        for &w in widths {
            offsets.push(offsets.last().unwrap() + w);
        }
        offsets
    }

    /// Runs `eval` on every cone this rank is responsible for under MPI —
    /// the owned range plus all stateless cones, which are cheap and
    /// needed locally on every rank — collecting `(index, fields)` pairs.
    /// `eval` receives the cone's slice range inside the shared vectors.
    fn mpi_eval_cones(
        &mut self,
        owned: &std::ops::Range<usize>,
        eval: impl Fn(usize, &mut SupportedCone<T>, std::ops::Range<usize>) -> Vec<T> + Sync,
    ) -> Vec<(usize, Vec<T>)> {
        let mask =
            |i: usize, c: &SupportedCone<T>| owned.contains(&i) || Self::scaling_state_len(c) == 0;
        let pool = self.threading.as_ref().map(|t| t.pool.clone());
        let (inner, paired) = self
            .threading
            .as_ref()
            .map_or((false, false), |t| (t.inner_parallel, t.paired));
        let rng = &self.rng_cones;
        let cones = &mut self.cones;
        match pool {
            Some(pool) => pool.install(|| {
                cones
                    .par_iter_mut()
                    .enumerate()
                    .filter(|(i, c)| mask(*i, c))
                    .map(|(i, c)| {
                        // Owned blocks can outnumber free workers; let heavy
                        // kernels offer inner work to the ambient pool when
                        // spare workers exist.
                        let _inner = (inner || paired).then(|| {
                            sdpx_arithmetic::inner_parallel::Guard::enter_levels(inner, paired)
                        });
                        (i, eval(i, c, rng[i].clone()))
                    })
                    .collect()
            }),
            None => cones
                .iter_mut()
                .enumerate()
                .filter(|(i, c)| mask(*i, c))
                .map(|(i, c)| (i, eval(i, c, rng[i].clone())))
                .collect(),
        }
    }

    /// Rank-sharded scaling update: each rank factorizes only its block
    /// range (the expensive SVD/W work), non-PSD cones still update on all
    /// ranks, then the packed `[R, Rinv, λ]` states are gathered in block
    /// order so every rank reconstructs the bitwise-serial cone state.
    pub(super) fn update_scaling_sharded(
        &mut self,
        world: crate::mpi::World,
        s: &[T],
        z: &[T],
        μ: T,
        scaling_strategy: ScalingStrategy,
    ) -> bool {
        let blocks = self.mpi_blocks(world);
        let owned = {
            let (b0, len) = blocks[world.rank()];
            b0..b0 + len
        };
        let rng = &self.rng_cones;
        let cones = &mut self.cones;
        let elapsed: Vec<std::sync::atomic::AtomicU64> = (0..cones.len())
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect();
        let update_one =
            |i: usize, cone: &mut SupportedCone<T>, inner: bool, paired: bool| -> bool {
                if owned.contains(&i) || Self::scaling_state_len(cone) == 0 {
                    let _inner = (inner || paired).then(|| {
                        sdpx_arithmetic::inner_parallel::Guard::enter_levels(inner, paired)
                    });
                    let start = std::time::Instant::now();
                    let ok = cone.update_scaling(
                        &s[rng[i].clone()],
                        &z[rng[i].clone()],
                        μ,
                        scaling_strategy,
                    );
                    elapsed[i].store(
                        start.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    ok
                } else {
                    true
                }
            };
        let (inner, paired) = self
            .threading
            .as_ref()
            .map_or((false, false), |t| (t.inner_parallel, t.paired));
        let ok = match &self.threading {
            Some(threading) => threading.pool.install(|| {
                cones
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, cone)| update_one(i, cone, inner, paired))
                    .reduce(|| true, |a, b| a & b)
            }),
            None => cones
                .iter_mut()
                .enumerate()
                .map(|(i, cone)| update_one(i, cone, false, false))
                .fold(true, |a, b| a & b),
        };
        // Scaling success must agree on every rank before any collective:
        // a rank that returned early while another gathers would deadlock.
        let failed = world.allreduce_max_f64(if ok { 0.0 } else { 1.0 }) > 0.0;
        if failed {
            return false;
        }
        let lens: Vec<usize> = self.cones.iter().map(Self::scaling_state_len).collect();
        let fields: Vec<(usize, Vec<T>)> = owned
            .clone()
            .map(|i| {
                let mut data = Vec::with_capacity(lens[i]);
                Self::pack_scaling_state(&self.cones[i], &mut data);
                (i, data)
            })
            .collect();
        let all = Self::gather_fields(world, self.cones.len(), &lens, &blocks, &fields);
        let offsets = Self::field_offsets(&lens);
        for (i, cone) in self.cones.iter_mut().enumerate() {
            if lens[i] > 0 && !owned.contains(&i) {
                Self::unpack_scaling_state(cone, &all[offsets[i]..offsets[i] + lens[i]]);
            }
        }
        // Share measured costs periodically (steps 0, 1, 2, then every 8th
        // iteration) to avoid a per-iteration timing allgatherv once balanced.
        // Never gate this collective on process-local SDPX_PROFILE env state.
        let step = self.mpi_cost_step;
        self.mpi_cost_step = step.wrapping_add(1);
        let refresh_costs = step < 3 || step % 8 == 0;
        if refresh_costs {
            let local: Vec<f64> = owned
                .clone()
                .map(|i| elapsed[i].load(std::sync::atomic::Ordering::Relaxed) as f64)
                .collect();
            let mut measured = vec![0.0f64; self.cones.len()];
            world.gather_slice(&local, &blocks, &mut measured);
            if world.rank() == 0 && crate::receipt::profile_requested() {
                // Observation only: the slowest cones bound the phase.
                let mut top: Vec<(f64, usize)> =
                    measured.iter().enumerate().map(|(i, &t)| (t, i)).collect();
                top.sort_by(|a, b| b.0.total_cmp(&a.0));
                let sums: Vec<f64> = blocks
                    .iter()
                    .map(|&(b0, len)| measured[b0..b0 + len].iter().sum::<f64>() * 1e-9)
                    .collect();
                eprintln!(
                    "CONE_COSTS rank_sums_s={:?} top_s={:?}",
                    sums,
                    top.iter()
                        .take(6)
                        .map(|&(t, i)| (i, self.cones[i].numel(), t * 1e-9))
                        .collect::<Vec<_>>()
                );
            }
            self.mpi_costs = Some(
                self.cones
                    .iter()
                    .zip(&measured)
                    .map(|(c, &t)| {
                        if Self::scaling_state_len(c) > 0 {
                            (t as u64).max(1)
                        } else {
                            1
                        }
                    })
                    .collect(),
            );
        }
        true
    }

    /// Common MPI evaluate + allgather step returning `(results, all, widths, offsets)`.
    #[allow(clippy::type_complexity)]
    fn mpi_sharded_eval(
        &mut self,
        world: crate::mpi::World,
        width_of: impl Fn(&SupportedCone<T>) -> usize,
        eval: impl Fn(usize, &mut SupportedCone<T>, std::ops::Range<usize>) -> Vec<T> + Sync,
    ) -> (Vec<(usize, Vec<T>)>, Vec<T>, Vec<usize>, Vec<usize>) {
        let blocks = self.mpi_blocks(world);
        let owned = {
            let (b0, len) = blocks[world.rank()];
            b0..b0 + len
        };
        let results = self.mpi_eval_cones(&owned, eval);
        let widths: Vec<usize> = self
            .cones
            .iter()
            .map(|c| {
                if Self::scaling_state_len(c) > 0 {
                    width_of(c)
                } else {
                    0
                }
            })
            .collect();
        let all = Self::gather_fields(world, self.cones.len(), &widths, &blocks, &results);
        let offsets = Self::field_offsets(&widths);
        (results, all, widths, offsets)
    }

    /// Common MPI evaluate + allgather + absorb driver for sharded cone phases.
    /// `width_of` returns the exchanged field length for stateful (PSD) cones;
    /// stateless cones are evaluated locally on every rank (`width == 0`) and
    /// passed directly to `absorb(..., false)`.
    fn mpi_sharded_gather(
        &mut self,
        world: crate::mpi::World,
        width_of: impl Fn(&SupportedCone<T>) -> usize,
        eval: impl Fn(usize, &mut SupportedCone<T>, std::ops::Range<usize>) -> Vec<T> + Sync,
        mut absorb: impl FnMut(&mut Self, usize, &[T], bool),
    ) {
        let (results, all, widths, offsets) = self.mpi_sharded_eval(world, width_of, eval);
        for (i, data) in &results {
            if widths[*i] == 0 {
                absorb(self, *i, data, false);
            }
        }
        for i in 0..self.cones.len() {
            if widths[i] > 0 {
                absorb(self, i, &all[offsets[i]..offsets[i] + widths[i]], true);
            }
        }
    }

    /// Rank-sharded `mul_Hs`: each rank evaluates only its owned PSD
    /// cones (two congruence products each) plus every stateless cone,
    /// then exchanges the `y` slices so all ranks hold the full output.
    pub(super) fn mul_Hs_sharded(&mut self, world: crate::mpi::World, y: &mut [T], x: &[T]) {
        self.mpi_sharded_gather(
            world,
            |c| c.numel(),
            |_i, cone, r| {
                let mut buf = vec![T::zero(); r.len()];
                let mut w = vec![T::zero(); r.len()];
                cone.mul_Hs(&mut buf, &x[r], &mut w);
                buf
            },
            |this, i, data, _| y[this.rng_cones[i].clone()].copy_from_slice(data),
        );
    }

    /// Rank-sharded `Δs_from_Δz_offset` with the same gather pattern.
    pub(super) fn Δs_sharded(
        &mut self,
        world: crate::mpi::World,
        out: &mut [T],
        ds: &[T],
        z: &[T],
    ) {
        self.mpi_sharded_gather(
            world,
            |c| c.numel(),
            |_i, cone, r| {
                let mut buf = vec![T::zero(); r.len()];
                let mut w = vec![T::zero(); r.len()];
                cone.Δs_from_Δz_offset(&mut buf, &ds[r.clone()], &mut w, &z[r]);
                buf
            },
            |this, i, data, _| out[this.rng_cones[i].clone()].copy_from_slice(data),
        );
    }

    /// Rank-sharded `combined_shift_impl`: `[shift | step_z | step_s]`
    /// per cone packed as one field.
    pub(super) fn combined_shift_sharded(
        &mut self,
        world: crate::mpi::World,
        shift: &mut [T],
        step_z: &mut [T],
        step_s: &mut [T],
        σμ: T,
        prepared: bool,
    ) {
        let (results, all, widths, offsets) = self.mpi_sharded_eval(
            world,
            |c| 3 * c.numel(),
            |_i, cone, r| {
                let n = r.len();
                let mut buf = vec![T::zero(); 3 * n];
                let (sh, rest) = buf.split_at_mut(n);
                let (sz, ss) = rest.split_at_mut(n);
                // step_z/step_s carry the affine directions as inputs in both
                // prepared and unprepared modes; shift is pure scratch.
                sz.copy_from_slice(&step_z[r.clone()]);
                ss.copy_from_slice(&step_s[r]);
                Self::shift_one(cone, sh, sz, ss, σμ, prepared);
                buf
            },
        );
        let mut scatter = |i: usize, data: &[T]| {
            let r = self.rng_cones[i].clone();
            let n = r.len();
            shift[r.clone()].copy_from_slice(&data[..n]);
            step_z[r.clone()].copy_from_slice(&data[n..2 * n]);
            step_s[r].copy_from_slice(&data[2 * n..3 * n]);
        };
        for (i, data) in &results {
            if widths[*i] == 0 {
                scatter(*i, data);
            }
        }
        for i in 0..self.cones.len() {
            if widths[i] > 0 {
                scatter(i, &all[offsets[i]..offsets[i] + widths[i]]);
            }
        }
    }

    /// Rank-sharded `margins`: per-cone `(αi, βi)` exchanged and folded
    /// in cone order — bitwise identical to the serial fold.
    pub(super) fn margins_sharded(
        &mut self,
        world: crate::mpi::World,
        z: &[T],
        pd: PrimalOrDualCone,
    ) -> (T, T) {
        let mut per_cone: Vec<Option<(T, T)>> = vec![None; self.cones.len()];
        self.mpi_sharded_gather(
            world,
            |_| 2,
            |_i, cone, r| {
                let mut zi = z[r].to_vec();
                let (αi, βi) = cone.margins(&mut zi, pd);
                vec![αi, βi]
            },
            |_, i, data, _| per_cone[i] = Some((data[0], data[1])),
        );
        let mut α = T::max_value();
        let mut β = T::zero();
        for v in per_cone.iter().flatten() {
            α = T::min(α, v.0);
            β += v.1;
        }
        (α, β)
    }

    /// Rank-sharded `compute_barrier`: per-cone barrier exchanged and
    /// summed in cone order on every rank.
    pub(super) fn compute_barrier_sharded(
        &mut self,
        world: crate::mpi::World,
        z: &[T],
        s: &[T],
        dz: &[T],
        ds: &[T],
        α: T,
    ) -> T {
        let mut per_cone: Vec<Option<T>> = vec![None; self.cones.len()];
        self.mpi_sharded_gather(
            world,
            |_| 1,
            |_i, cone, r| {
                vec![cone.compute_barrier(&z[r.clone()], &s[r.clone()], &dz[r.clone()], &ds[r], α)]
            },
            |_, i, data, _| per_cone[i] = Some(data[0]),
        );
        let mut barrier = T::zero();
        for v in per_cone.iter().flatten() {
            barrier += *v;
        }
        barrier
    }

    /// Rank-sharded symmetric-cone step evaluation shared by
    /// `step_length` and `prepare_affine_bounds`. Each rank evaluates
    /// only its owned PSD cones (at the global cap — the min-fold is
    /// cap-insensitive, so the result is bitwise identical) plus every
    /// stateless symmetric cone, then exchanges per-cone bounds. Fills
    /// `sym_step_bounds` for every symmetric cone and, for `prepared`,
    /// returns the rewritten `(dz, ds)` slices of every PSD cone for the
    /// caller to scatter.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mpi_step_bounds(
        &mut self,
        world: crate::mpi::World,
        dz: &[T],
        ds: &[T],
        z: &[T],
        s: &[T],
        settings: &CoreSettings<T>,
        αmax: T,
        prepared: bool,
    ) -> Vec<(usize, Vec<T>, Vec<T>)> {
        self.sym_step_bounds.resize(self.cones.len(), (αmax, αmax));
        let mut writes = Vec::new();
        self.mpi_sharded_gather(
            world,
            |c| if prepared { 2 * c.numel() + 2 } else { 2 },
            |_i, cone, r| {
                if !cone.is_symmetric() {
                    return Vec::new();
                }
                if let SupportedCone::PSDTriangleCone(cone) = cone {
                    if prepared {
                        let n = r.len();
                        let mut buf = vec![T::zero(); 2 * n + 2];
                        let (dz_i, rest) = buf.split_at_mut(n);
                        let (ds_i, tail) = rest.split_at_mut(n);
                        // dz/ds are in/out: seed them with the affine directions.
                        dz_i.copy_from_slice(&dz[r.clone()]);
                        ds_i.copy_from_slice(&ds[r]);
                        let (αz, αs) = cone.prepare_affine_bounds(dz_i, ds_i, αmax);
                        tail[0] = αz;
                        tail[1] = αs;
                        return buf;
                    }
                }
                let (αz, αs) = cone.step_length(
                    &dz[r.clone()],
                    &ds[r.clone()],
                    &z[r.clone()],
                    &s[r],
                    settings,
                    αmax,
                );
                vec![αz, αs]
            },
            |this, i, data, sharded| {
                if !this.cones[i].is_symmetric() {
                    return;
                }
                if sharded && prepared {
                    let n = this.rng_cones[i].len();
                    writes.push((i, data[..n].to_vec(), data[n..2 * n].to_vec()));
                }
                let len = data.len();
                this.sym_step_bounds[i] = (data[len - 2], data[len - 1]);
            },
        );
        writes
    }
}
