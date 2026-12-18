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

    fn pack_scaling_state(cone: &SupportedCone<T>, out: &mut [T]) {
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

    fn field_offsets(widths: &[usize]) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(widths.len() + 1);
        offsets.push(0usize);
        for &w in widths {
            offsets.push(offsets.last().unwrap() + w);
        }
        offsets
    }

    /// Split caller-owned rows before entering the pool. A stateful cone
    /// runs on its owner; replicated cones run locally on every rank.
    fn mpi_eval_cones<B: cone_parallel::RowBuffers, R: Send>(
        &mut self,
        owned: &Range<usize>,
        mut buffers: B,
        eval: impl Fn(usize, &mut SupportedCone<T>, Range<usize>, B) -> R + Sync,
    ) -> Vec<R> {
        let mut jobs = Vec::new();
        for (i, (c, r)) in self.cones.iter_mut().zip(&self.rng_cones).enumerate() {
            let (current, next) = buffers.split(r.len());
            buffers = next;
            if owned.contains(&i) || Self::scaling_state_len(c) == 0 {
                jobs.push((i, c, r.clone(), current));
            }
        }
        if let Some(t) = &self.threading {
            let (inner, paired) = (t.inner_parallel, t.paired);
            t.pool.install(|| {
                jobs.into_par_iter()
                    .map(|(i, cone, r, current)| {
                        let _guard = (inner || paired).then(|| {
                            sdpx_arithmetic::inner_parallel::Guard::enter_levels(inner, paired)
                        });
                        eval(i, cone, r, current)
                    })
                    .collect()
            })
        } else {
            jobs.into_iter()
                .map(|(i, c, r, current)| eval(i, c, r, current))
                .collect()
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
        tail: Option<&crate::algebra::TailJobs<'_>>,
    ) -> bool {
        let blocks = self.mpi_blocks(world);
        let owned = {
            let (b0, len) = blocks[world.rank()];
            b0..b0 + len
        };
        // Share the same longest-first queue and SVD helpers as local
        // execution. A fresh cost sample is needed only on refresh steps.
        let step = self.mpi_cost_step;
        let refresh_costs = step < 3 || step % 8 == 0;
        let elapsed: Vec<std::sync::atomic::AtomicU64> = if refresh_costs {
            (0..self.cones.len()).map(|_| Default::default()).collect()
        } else {
            Vec::new()
        };
        let lens: Vec<usize> = self.cones.iter().map(Self::scaling_state_len).collect();
        let skip = |i: usize, _: &std::ops::Range<usize>| lens[i] > 0 && !owned.contains(&i);
        let queued = self
            .threading
            .as_ref()
            .filter(|t| t.cone_workers > 1)
            .and_then(|t| {
                t.update_scaling(
                    &mut self.cones,
                    s,
                    z,
                    μ,
                    scaling_strategy,
                    tail,
                    skip,
                    &elapsed,
                )
            });
        let ok = queued.unwrap_or_else(|| {
            let mut ok = true;
            for (i, (c, r)) in self.cones.iter_mut().zip(&self.rng_cones).enumerate() {
                if skip(i, r) {
                    continue;
                }
                let start = refresh_costs.then(std::time::Instant::now);
                ok &= c.update_scaling(&s[r.clone()], &z[r.clone()], μ, scaling_strategy);
                if let Some(start) = start {
                    elapsed[i].store(
                        start.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
            }
            ok
        });
        // Scaling success must agree on every rank before any collective:
        // a rank that returned early while another gathers would deadlock.
        let failed = world.allreduce_max_f64(if ok { 0.0 } else { 1.0 }) > 0.0;
        if failed {
            return false;
        }
        let offsets = Self::field_offsets(&lens);
        // Scaling and sampled Gram exchanges run in sequence on the MPI
        // thread. Reuse the same staging area for these two large fields.
        crate::algebra::scratch::with_scratch(|all: &mut Vec<T>| {
            let timer = crate::receipt::start();
            world.gather_blocks(&blocks, &offsets, all, |local| {
                for i in owned.clone() {
                    Self::pack_scaling_state(
                        &self.cones[i],
                        &mut local[offsets[i]..offsets[i + 1]],
                    );
                }
            });
            crate::receipt::finish("mpi.scale_exchange", timer);
            // Reconstruct G = R R' and the inverse square roots on the cone
            // pool. Doing every remote SYRK on the MPI thread serializes the
            // entire end of a distributed scaling phase.
            let timer = crate::receipt::start();
            let unpack = |(i, cone): (usize, &mut SupportedCone<T>)| {
                if lens[i] > 0 && !owned.contains(&i) {
                    Self::unpack_scaling_state(cone, &all[offsets[i]..offsets[i + 1]]);
                }
            };
            match &self.threading {
                Some(t) => t
                    .pool
                    .install(|| self.cones.par_iter_mut().enumerate().for_each(unpack)),
                None => self.cones.iter_mut().enumerate().for_each(unpack),
            }
            crate::receipt::finish("mpi.scale_restore", timer);
        });
        // Share measured costs periodically (steps 0, 1, 2, then every 8th
        // iteration) to avoid a per-iteration timing allgatherv once balanced.
        // Never gate this collective on process-local SDPX_PROFILE env state.
        self.mpi_cost_step = step.wrapping_add(1);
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

    /// Exchange each owner's trailing `width_of` values. Any prefix of a
    /// result stays local, for instance a prepared affine direction.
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
        let results = self.mpi_eval_cones(&owned, (), |i, c, r, ()| (i, eval(i, c, r)));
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
        let offsets = Self::field_offsets(&widths);
        let mut all = std::mem::take(&mut self.mpi_state);
        world.gather_blocks(&blocks, &offsets, &mut all, |local| {
            for (i, data) in &results {
                if widths[*i] > 0 {
                    local[offsets[*i]..offsets[*i + 1]]
                        .copy_from_slice(&data[data.len() - widths[*i]..]);
                }
            }
        });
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
        self.mpi_state = all;
    }

    /// Split caller-owned buffers at cone boundaries. Stateful blocks run on
    /// their owner and the cheap, replicated fields stay on each rank.
    pub(super) fn mpi_vector<B: cone_parallel::RowBuffers>(
        &mut self,
        world: crate::mpi::World,
        out: &mut [T],
        work: B,
        kernel: impl Fn(&mut SupportedCone<T>, Range<usize>, &mut [T], B) + Sync,
    ) {
        let blocks = self.mpi_blocks(world);
        let (first, count) = blocks[world.rank()];
        let owned = first..first + count;
        self.mpi_eval_cones(&owned, (&mut *out, work), |_, c, r, (y, tmp)| {
            kernel(c, r, y, tmp)
        });

        // Gather contiguous PSD outputs directly in place. At most one
        // interval per rank can be represented by MPI_Allgatherv.
        let widths: Vec<_> = self
            .cones
            .iter()
            .map(|c| {
                if Self::scaling_state_len(c) == 0 {
                    0
                } else {
                    c.numel()
                }
            })
            .collect();
        let offsets = Self::field_offsets(&widths);
        let mut ranges = Vec::with_capacity(blocks.len());
        for &(a, n) in &blocks {
            let width = offsets[a + n] - offsets[a];
            let mut rows = (a..a + n)
                .filter(|&i| widths[i] > 0)
                .map(|i| &self.rng_cones[i]);
            let start = rows.next().map_or(0, |r| r.start);
            if rows.next_back().is_some_and(|r| r.end - start != width) {
                break;
            }
            ranges.push((start, width));
        }
        if ranges.len() == blocks.len() {
            let (start, width) = ranges[world.rank()];
            world.gather_subslice(out, start..start + width, &ranges);
        } else {
            // Interleaved cones: keep the replicated holes off the wire.
            let rows = &self.rng_cones;
            world.gather_blocks(&blocks, &offsets, &mut self.mpi_state, |buf| {
                for i in owned.clone().filter(|&i| widths[i] > 0) {
                    buf[offsets[i]..offsets[i + 1]].copy_from_slice(&out[rows[i].clone()]);
                }
            });
            for i in 0..widths.len() {
                if widths[i] > 0 && !owned.contains(&i) {
                    out[rows[i].clone()]
                        .copy_from_slice(&self.mpi_state[offsets[i]..offsets[i + 1]]);
                }
            }
        }
    }

    /// A prepared PSD shift reads its owner's transformed directions
    /// without modifying them, so only the shift crosses ranks.
    pub(super) fn combined_shift_sharded(
        &mut self,
        world: crate::mpi::World,
        shift: &mut [T],
        step_z: &mut [T],
        step_s: &mut [T],
        σμ: T,
        prepared: bool,
    ) {
        if prepared {
            return self.mpi_vector(world, shift, (step_z, step_s), |cone, _, sh, (sz, ss)| {
                Self::shift_one(cone, sh, sz, ss, σμ, true);
            });
        }
        let (results, all, widths, offsets) = self.mpi_sharded_eval(
            world,
            |c| 3 * c.numel(),
            |_i, cone, r| {
                let n = r.len();
                let mut buf = vec![T::zero(); 3 * n];
                let (sh, rest) = buf.split_at_mut(n);
                let (sz, ss) = rest.split_at_mut(n);
                sz.copy_from_slice(&step_z[r.clone()]);
                ss.copy_from_slice(&step_s[r]);
                cone.combined_ds_shift(sh, sz, ss, σμ);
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
        self.mpi_state = all;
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
    /// returns the local `[dz | ds]` slices for the following shift.
    /// Ownership is fixed between the affine and corrector calculations.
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
    ) -> Vec<(usize, Vec<T>)> {
        self.sym_step_bounds.resize(self.cones.len(), (αmax, αmax));
        let (mut local, all, widths, offsets) = self.mpi_sharded_eval(
            world,
            |_| 2,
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
        );
        for (i, values) in &local {
            if widths[*i] == 0 && self.cones[*i].is_symmetric() {
                self.sym_step_bounds[*i] = (values[0], values[1]);
            }
        }
        for (i, &width) in widths.iter().enumerate() {
            if width > 0 {
                self.sym_step_bounds[i] = (all[offsets[i]], all[offsets[i] + 1]);
            }
        }
        self.mpi_state = all;
        local.retain_mut(|(_, values)| {
            if values.len() <= 2 {
                return false;
            }
            values.truncate(values.len() - 2);
            true
        });
        local
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "run on two MPI ranks"]
    fn mpi_probe_two_rank_cone_rows() {
        use SupportedConeT::{NonnegativeConeT as N, PSDTriangleConeT as P};
        let mpi = crate::MpiContext::initialize();
        assert_eq!(mpi.size(), 2);
        let rank = mpi.rank();
        let world = crate::mpi::World::get().unwrap();
        // Contiguous ranges, replicated holes inside both ranges, then a
        // rank with no stateful output at all. Gaps must stay rank-local.
        for kinds in [
            vec![N(2), P(3), P(3), N(2)],
            vec![P(2), N(3), P(2), P(2), N(3), P(2)],
            vec![N(7), P(2)],
        ] {
            let mut cones = CompositeCone::<f64>::new(&kinds);
            cones.mpi_costs = Some(vec![1; kinds.len()]);
            let parts = cones.mpi_blocks(world);
            let mut out = vec![-1.; cones.numel()];
            let mut work = out.clone();
            for workers in [1, 2] {
                cones.configure_threads(workers).unwrap();
                out.fill(-1.);
                cones.mpi_vector(world, &mut out, &mut work[..], |_, r, dst, tmp| {
                    tmp.fill((100 * rank + r.start) as f64);
                    dst.copy_from_slice(tmp);
                });
                for (i, r) in cones.rng_cones.iter().enumerate() {
                    let owner = if matches!(kinds[i], P(_)) {
                        usize::from(i >= parts[1].0)
                    } else {
                        mpi.rank()
                    };
                    assert!(out[r.clone()]
                        .iter()
                        .all(|&v| v == (100 * owner + r.start) as f64));
                }
            }
        }
        mpi.finish();
    }
}
