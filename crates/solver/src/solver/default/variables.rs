use super::*;
use crate::algebra::*;
use crate::solver::{
    cones::{CompositeCone, Cone, PrimalOrDualCone, SupportedCone},
    core::{checkpoint, Checkpoint, StepDirection},
};
use rayon::prelude::*;

/// Only internally captured, nearby disc iterates keep their centering
/// through a change of objective. File checkpoints remain ordinary starts.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum RestartKind {
    Exact,
    Warm,
    CenteredDisc,
}

// ---------------
// Variables type for default problem format
// ---------------

/// Primal, slack, dual, and homogenization variables for a standard-form conic program.
pub struct DefaultVariables<T> {
    /// scaled primal variables
    pub x: Vec<T>,
    /// slack variables
    pub s: Vec<T>,
    /// scaled dual variables
    pub z: Vec<T>,
    /// homogenization scalar τ
    pub τ: T,
    /// homogenization scalar κ
    pub κ: T,
    /// Fixed-τ end phase: directions keep `Δτ = Δκ = 0` and μ counts the
    /// cones only, so the iterate follows an infeasible-start path of the
    /// original problem at the current scale. Not copied by `copy_from`.
    pub fixed_tau: bool,
}

impl<T: std::fmt::Display + std::fmt::Debug> std::fmt::Debug for DefaultVariables<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "x: {:?}\ns: {:?}\nz: {:?}\nτ: {:?}\nκ: {:?}\n",
            self.x, self.s, self.z, self.τ, self.κ
        )
    }
}

impl<T> DefaultVariables<T>
where
    T: FloatT,
{
    /// Create a new `DefaultVariables` object
    pub fn new(n: usize, m: usize) -> Self {
        let x = vec![T::zero(); n];
        let s = vec![T::zero(); m];
        let z = vec![T::zero(); m];
        let τ = T::one();
        let κ = T::one();

        Self {
            x,
            s,
            z,
            τ,
            κ,
            fixed_tau: false,
        }
    }
}

impl<T> DefaultVariables<T>
where
    T: FloatT,
{
    /// Write the iterate to a checkpoint file (`SDPXCKP1`).
    pub fn write_checkpoint(
        &self,
        data: &DefaultProblemData<T>,
        path: &std::path::Path,
        iter: u32,
    ) -> std::io::Result<()> {
        self.write_checkpoint_with_id(data, path, iter, data.checkpoint_identity())
    }

    pub(crate) fn write_checkpoint_with_id(
        &self,
        data: &DefaultProblemData<T>,
        path: &std::path::Path,
        iter: u32,
        id: checkpoint::Identity,
    ) -> std::io::Result<()> {
        let eq = &data.equilibration;
        checkpoint::write(
            path,
            id,
            iter,
            data.presolver.is_some(),
            self.fixed_tau,
            &data.cones,
            [self.τ, self.κ, eq.c],
            [&self.x, &self.s, &self.z, &eq.d, &eq.e],
            &eq.soc3_boosts,
            &eq.lin_shifts,
        )
    }

    /// Pull a primal guess in original coordinates into the scaled problem.
    /// Keep the affine slack wherever possible and move boundary blocks
    /// strictly inside before forming their Jordan inverses.
    pub(crate) fn from_primal(data: &DefaultProblemData<T>, x: &[T]) -> std::io::Result<Self> {
        Self::from_guess(data, x, None)
    }

    pub(crate) fn from_guess(
        data: &DefaultProblemData<T>,
        x: &[T],
        linear: Option<(&[T], T)>,
    ) -> std::io::Result<Self> {
        use crate::solver::SupportedConeT::*;
        let bad = |msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg);
        let keep = data
            .presolver
            .as_ref()
            .and_then(|p| p.keep_columns.as_deref());
        if x.len() != keep.map_or(data.n, <[bool]>::len) || !x.is_finite() {
            return Err(bad("expected one finite value per original variable"));
        }
        if data.sampled_input
            || !data
                .cones
                .iter()
                .all(|c| matches!(c, ZeroConeT(_) | NonnegativeConeT(_) | SecondOrderConeT(_)))
        {
            return Err(bad(
                "primal starts support equality, nonnegative and second-order cones",
            ));
        }
        let mut v = Self::new(data.n, data.m);
        let (one, zero) = (T::one(), T::zero());
        let retained = x
            .iter()
            .enumerate()
            .filter(|(j, _)| keep.is_none_or(|k| k[*j]));
        for ((xi, &di), (_, &x0)) in v.x.iter_mut().zip(&data.equilibration.dinv).zip(retained) {
            *xi = di * x0;
        }
        v.s.copy_from_slice(&data.b);
        if v.x.iter().any(|&a| a != zero) {
            data.A.gemv(&mut v.s, &v.x, -one, one);
        }
        if !v.s.is_finite() {
            return Err(bad("nonfinite affine slack at the supplied primal point"));
        }
        if let Some((z, mu)) = linear {
            if data.presolver.is_some()
                || z.len() != data.m
                || !z.is_finite()
                || !mu.is_finite()
                || mu <= zero
                || data.cones.iter().any(|c| matches!(c, SecondOrderConeT(_)))
            {
                return Err(bad(
                    "expected an unreduced orthant model, a finite dual and positive centrality",
                ));
            }
            let eq = &data.equilibration;
            v.z.copy_from_slice(z);
            eq.apply_row_unboost(&mut v.z);
            v.z.hadamard(&eq.einv).scale(eq.c);
            v.κ = mu * eq.c;
            if !v.z.is_finite() || !v.κ.is_finite() || v.κ <= zero {
                return Err(bad("invalid equilibrated primal-dual guess"));
            }
        }
        let scale = v.κ.sqrt();
        let mut offset = 0;
        for cone in &data.cones {
            let end = offset + cone.nvars();
            let s = &mut v.s[offset..end];
            let z = &mut v.z[offset..end];
            offset = end;
            match cone {
                ZeroConeT(_) => s.fill(zero),
                NonnegativeConeT(_) => {
                    for (si, zi) in s.iter_mut().zip(z) {
                        // Keep a predicted active multiplier or the inactive
                        // affine slack, with the other coordinate on s*z=μ.
                        if linear.is_some() && *zi > scale {
                            *si = v.κ / *zi;
                        } else {
                            *si = T::max(*si, scale);
                            *zi = v.κ / *si;
                        }
                        if !(*si > zero && *zi > zero) {
                            return Err(bad("cannot form a positive orthant pair at this scale"));
                        }
                    }
                }
                SecondOrderConeT(_) => {
                    let r = s[1..].norm();
                    s[0] = T::max(s[0], r + T::max(one, r) / (4.0).as_T());
                    // (s0, -s_tail) / (s0² - r²) without squaring s0.
                    z[0] = (s[0] - r).recip() / (one + r / s[0]);
                    for i in 1..s.len() {
                        z[i] = -(s[i] / s[0]) * z[0];
                    }
                    if !(s[0] > r && z[0] > z[1..].norm()) {
                        return Err(bad(
                            "cannot form an interior primal-dual pair at this scale",
                        ));
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(v)
    }

    /// Validate that iterate vectors and scaling factors are finite/positive
    /// before capturing or writing a checkpoint.
    pub(crate) fn validate_checkpoint_state(
        &self,
        data: &DefaultProblemData<T>,
    ) -> std::io::Result<()> {
        let bad = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        let eq = &data.equilibration;
        if !(self.τ.is_finite()
            && self.κ.is_finite()
            && eq.c.is_finite()
            && self.τ > T::zero()
            && self.κ > T::zero()
            && eq.c > T::zero())
        {
            return Err(bad("iterate homogenization and scaling must be positive"));
        }
        if !self.x.is_finite()
            || !self.s.is_finite()
            || !self.z.is_finite()
            || eq.d.iter().any(|v| !v.is_finite() || *v <= T::zero())
            || eq.e.iter().any(|v| !v.is_finite() || *v <= T::zero())
        {
            return Err(bad(
                "iterate or scaling contains nonfinite/nonpositive entries",
            ));
        }
        Ok(())
    }

    /// Capture an in-memory checkpoint snapshot of this internal iterate.
    pub(crate) fn snapshot_checkpoint(
        &self,
        data: &DefaultProblemData<T>,
        iter: u32,
        id: checkpoint::Identity,
    ) -> std::io::Result<Checkpoint<T>> {
        self.validate_checkpoint_state(data)?;
        let eq = &data.equilibration;
        Ok(Checkpoint {
            structure: id.structure,
            values: id.values,
            iter,
            presolved: data.presolver.is_some(),
            fixed_tau: self.fixed_tau,
            cross_precision: false,
            cones: data.cones.clone(),
            tau: self.τ,
            kappa: self.κ,
            c: eq.c,
            x: self.x.clone(),
            s: self.s.clone(),
            z: self.z.clone(),
            d: eq.d.clone(),
            e: eq.e.clone(),
            soc3_boosts: eq.soc3_boosts.clone(),
            lin_shifts: eq.lin_shifts.clone(),
        })
    }

    /// Replace the iterate from a checkpoint file of a problem with the same
    /// structure or a compatible cone prefix (append-cone warm start); returns
    /// whether the problem data was identical (exact continuation).
    pub fn read_checkpoint(
        &mut self,
        data: &DefaultProblemData<T>,
        path: &std::path::Path,
    ) -> std::io::Result<bool> {
        let (n, m) = (self.x.len(), self.s.len());
        let loaded = checkpoint::read::<T>(path, n, m);
        if !crate::mpi::all_succeeded(loaded.is_ok()) {
            return Err(loaded.err().unwrap_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "another MPI rank failed to read the checkpoint",
                )
            }));
        }
        let ck = loaded?;
        if crate::mpi::World::get().is_some() {
            let sig = Checkpoint::mpi_signature(Some(&ck), false, false)?;
            if !crate::mpi::agree_signature(sig) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "MPI ranks disagree on checkpoint payload",
                ));
            }
        }
        let mut cones = CompositeCone::new(&data.cones);
        self.apply_checkpoint(data, &mut cones, None, &ck, false, false)
            .map(|kind| kind == RestartKind::Exact)
    }

    /// Validate that `ck` is structurally and numerically compatible with `data`
    /// without mutating solver state or computing residuals.
    pub(crate) fn validate_checkpoint_with_id(
        data: &DefaultProblemData<T>,
        ck: &Checkpoint<T>,
        id: checkpoint::Identity,
    ) -> std::io::Result<()> {
        let bad = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        let (n, m) = (data.n, data.m);
        checkpoint::match_cones(
            ck,
            id.structure,
            n,
            m,
            &data.cones,
            data.presolver.is_some(),
        )?;
        let m_old = ck.s.len();
        let eq = &data.equilibration;
        if !(ck.tau.is_finite()
            && ck.kappa.is_finite()
            && ck.c.is_finite()
            && ck.tau > T::zero()
            && ck.kappa > T::zero()
            && ck.c > T::zero())
        {
            return Err(bad(
                "checkpoint homogenization and scaling must be positive",
            ));
        }
        let kappa_mapped = (ck.kappa / ck.c) * eq.c;
        if !kappa_mapped.is_finite() || kappa_mapped <= T::zero() {
            return Err(bad(
                "mapped checkpoint kappa overflowed or became nonpositive",
            ));
        }
        for i in 0..n {
            if !((ck.d[i] * ck.x[i]) * eq.dinv[i]).is_finite() {
                return Err(bad("mapped checkpoint x overflowed"));
            }
        }
        if ck.soc3_boosts.is_empty()
            && eq.soc3_boosts.is_empty()
            && ck.lin_shifts.is_empty()
            && eq.lin_shifts.is_empty()
        {
            for i in 0..m_old {
                let sm = (ck.s[i] / ck.e[i]) * eq.e[i];
                let zm = ((ck.e[i] * ck.z[i]) / ck.c) * (eq.c * eq.einv[i]);
                if !sm.is_finite() || !zm.is_finite() {
                    return Err(bad("mapped checkpoint s/z overflowed"));
                }
            }
        } else {
            let mut sm: Vec<T> = (0..m_old).map(|i| (ck.s[i] / ck.e[i]) * eq.e[i]).collect();
            let mut zm: Vec<T> = (0..m_old)
                .map(|i| ((ck.e[i] * ck.z[i]) / ck.c) * (eq.c * eq.einv[i]))
                .collect();
            eq.remap_row_automorphisms(&ck.soc3_boosts, &ck.lin_shifts, &mut sm, &mut zm, m_old);
            if !sm.is_finite() || !zm.is_finite() {
                return Err(bad("mapped checkpoint s/z overflowed"));
            }
        }
        Ok(())
    }

    /// Apply a validated [`Checkpoint`] (exact continuation, nearby hot start,
    /// or append-cone warm start). Transactional: fails atomically without
    /// mutating `self` or `residuals`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn apply_checkpoint(
        &mut self,
        data: &DefaultProblemData<T>,
        cones: &mut CompositeCone<T>,
        residuals: Option<&mut DefaultResiduals<T>>,
        ck: &Checkpoint<T>,
        centered_disc: bool,
        skip_pullback: bool,
    ) -> std::io::Result<RestartKind> {
        let id = data.checkpoint_identity();
        self.apply_checkpoint_with_id(data, cones, residuals, ck, centered_disc, skip_pullback, id)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_checkpoint_with_id(
        &mut self,
        data: &DefaultProblemData<T>,
        cones: &mut CompositeCone<T>,
        residuals: Option<&mut DefaultResiduals<T>>,
        ck: &Checkpoint<T>,
        centered_disc: bool,
        skip_pullback: bool,
        id: checkpoint::Identity,
    ) -> std::io::Result<RestartKind> {
        let bad = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, msg);
        let (n, m) = (self.x.len(), self.s.len());
        let cone_match = checkpoint::match_cones(
            ck,
            id.structure,
            n,
            m,
            &data.cones,
            data.presolver.is_some(),
        )?;
        let m_old = ck.s.len();
        let eq = &data.equilibration;
        let exact = !ck.cross_precision
            && cone_match == checkpoint::ConeMatch::SameCones
            && m_old == m
            && ck.structure == id.structure
            && ck.values == id.values
            && ck.soc3_boosts == eq.soc3_boosts
            && ck.lin_shifts == eq.lin_shifts
            && ck.c == eq.c
            && ck.d == eq.d
            && ck.e == eq.e;
        let remap_automorphisms = |s_vec: &mut [T], z_vec: &mut [T], limit: usize| {
            eq.remap_row_automorphisms(&ck.soc3_boosts, &ck.lin_shifts, s_vec, z_vec, limit);
        };

        let mut cand = self.new_like();
        if exact {
            cand.x.copy_from_slice(&ck.x);
            cand.s.copy_from_slice(&ck.s);
            cand.z.copy_from_slice(&ck.z);
            cand.τ = ck.tau;
            cand.κ = ck.kappa;
            cand.fixed_tau = ck.fixed_tau;
            if !(cand.τ.is_finite()
                && cand.κ.is_finite()
                && cand.τ > T::zero()
                && cand.κ > T::zero()
                && cand.x.is_finite()
                && cand.s.is_finite()
                && cand.z.is_finite())
            {
                return Err(bad("exact checkpoint iterate contains invalid entries"));
            }
            if cand.fixed_tau && !(cand.κ <= cand.τ) {
                return Err(bad(
                    "exact checkpoint has fixed_tau enabled with kappa > tau",
                ));
            }
            // Verify strict cone membership on every cone before committing
            // (prevents forged or corrupted checkpoints from returning false
            // Solved at iteration 0).
            let deg = cones.degree();
            let sz = cand.s.dot(&cand.z);
            let mu = if cand.fixed_tau && deg > 0 {
                sz / T::from_usize(deg).unwrap()
            } else {
                (sz + cand.τ * cand.κ) / T::from_usize(deg + 1).unwrap()
            };
            if !(mu.is_finite() && mu >= T::zero()) {
                return Err(bad("exact checkpoint complementarity is nonfinite"));
            }
            let mu_test = if mu > T::zero() { mu } else { T::epsilon() };
            let pool = cones.thread_pool();
            let mpi_world = crate::mpi::World::get().filter(|w| w.size() > 1);
            let (rank, ranks) = mpi_world.map_or((0, 1), |w| (w.rank(), w.size()));
            let (cone_list, rng_cones) = cones.cones_and_ranges_mut();
            let cand_s = &cand.s;
            let cand_z = &cand.z;
            let verify_one =
                |(idx, (cone, rng)): (usize, (&mut SupportedCone<T>, &std::ops::Range<usize>))| -> Result<(), &'static str> {
                    if idx % ranks != rank {
                        return Ok(());
                    }
                    match cone {
                        SupportedCone::ZeroCone(_) => {
                            if cand_s[rng.clone()].iter().any(|&v| v != T::zero()) {
                                return Err("exact checkpoint has nonzero ZeroCone slack");
                            }
                        }
                        SupportedCone::NonnegativeCone(_) => {
                            if cand_s[rng.clone()]
                                .iter()
                                .chain(&cand_z[rng.clone()])
                                .any(|&v| !(v > T::zero()))
                            {
                                return Err(
                                    "exact checkpoint is outside NonnegativeCone interior",
                                );
                            }
                        }
                        SupportedCone::SecondOrderCone(_) => {
                            if !is_strictly_soc(&cand_s[rng.clone()])
                                || !is_strictly_soc(&cand_z[rng.clone()])
                                || !cone.update_scaling(
                                    &cand_s[rng.clone()],
                                    &cand_z[rng.clone()],
                                    mu_test,
                                )
                            {
                                return Err(
                                    "exact checkpoint is outside SecondOrderCone interior",
                                );
                            }
                        }
                        SupportedCone::PSDTriangleCone(c) => {
                            if !c.verify_primal_dual_interior(
                                &cand_s[rng.clone()],
                                &cand_z[rng.clone()],
                            ) {
                                return Err("exact checkpoint is outside PSD cone interior");
                            }
                        }
                        SupportedCone::OpRelEntropyCone(c) => {
                            if !c.verify_primal_dual_interior(
                                &cand_s[rng.clone()],
                                &cand_z[rng.clone()],
                                mu_test,
                            ) {
                                return Err("exact checkpoint is outside ORE cone interior");
                            }
                        }
                        SupportedCone::OpRelEntropyLimitCone(c) => {
                            if !c.verify_primal_dual_interior(
                                &cand_s[rng.clone()],
                                &cand_z[rng.clone()],
                                mu_test,
                            ) {
                                return Err("exact checkpoint is outside ORE-limit cone interior");
                            }
                        }
                        SupportedCone::HermitianOpRelEntropyCone(c) => {
                            if !c.verify_primal_dual_interior(
                                &cand_s[rng.clone()],
                                &cand_z[rng.clone()],
                                mu_test,
                            ) {
                                return Err(
                                    "exact checkpoint is outside Hermitian ORE cone interior",
                                );
                            }
                        }
                    }
                    Ok(())
                };
            let local_res: Result<(), &'static str> = match pool.as_deref().filter(|p| p.current_num_threads() > 1) {
                Some(p) => {
                    use rayon::prelude::*;
                    p.install(|| {
                        cone_list
                            .par_iter_mut()
                            .zip(rng_cones.par_iter())
                            .enumerate()
                            .try_for_each(verify_one)
                    })
                }
                None => cone_list
                    .iter_mut()
                    .zip(rng_cones.iter())
                    .enumerate()
                    .try_for_each(verify_one),
            };
            let all_ok = match mpi_world {
                Some(w) => w.all_true(local_res.is_ok()),
                None => local_res.is_ok(),
            };
            if !all_ok {
                return Err(bad(local_res
                    .err()
                    .unwrap_or("exact checkpoint is outside cone interior")));
            }
            std::mem::swap(self, &mut cand);
            return Ok(RestartKind::Exact);
        }

        // Map old variables through original coordinates into the new scaling:
        // x̂ = d∘x, ŝ = L_dst L_src^{-1}(s/e_src * e_dst), ẑ = L_dst^{-1} L_src(e_src∘z/c_src * c_dst/e_dst), κ̂ = κ/c.
        for i in 0..n {
            cand.x[i] = (ck.d[i] * ck.x[i]) * eq.dinv[i];
        }
        for i in 0..m_old {
            cand.s[i] = (ck.s[i] / ck.e[i]) * eq.e[i];
            cand.z[i] = ((ck.e[i] * ck.z[i]) / ck.c) * (eq.c * eq.einv[i]);
        }
        remap_automorphisms(&mut cand.s, &mut cand.z, m_old);
        let tau_mapped = ck.tau;
        let kappa_mapped = (ck.kappa / ck.c) * eq.c;
        if !(tau_mapped.is_finite()
            && kappa_mapped.is_finite()
            && tau_mapped > T::zero()
            && kappa_mapped > T::zero()
            && cand.x.is_finite()
            && cand.s[..m_old].is_finite()
            && cand.z[..m_old].is_finite())
        {
            return Err(bad(
                "mapped checkpoint iterate overflowed or became nonpositive",
            ));
        }

        // Normalize homogeneous scaling by τ so τ = 1 in the warm start;
        // (x, s, z, τ, κ) is positive-scale invariant in HSD IPM, and τ = 1
        // ensures interior pullback and new-cone initialization are properly scaled.
        let tau_inv = T::recip(tau_mapped);
        cand.x.scale(tau_inv);
        cand.s[..m_old].scale(tau_inv);
        cand.z[..m_old].scale(tau_inv);
        cand.τ = T::one();
        cand.κ = kappa_mapped * tau_inv;
        cand.fixed_tau = skip_pullback && ck.fixed_tau && cand.κ <= cand.τ;
        if !(cand.κ.is_finite()
            && cand.κ > T::zero()
            && cand.x.is_finite()
            && cand.s[..m_old].is_finite()
            && cand.z[..m_old].is_finite())
        {
            return Err(bad(
                "normalized checkpoint iterate overflowed or became nonpositive",
            ));
        }

        // Degree and layout of old prefix cones (rows 0..m_old).
        let (old_cone_end, merged_nn_tail, first_new_cone) = match cone_match {
            checkpoint::ConeMatch::SameCones => (cones.rng_cones.len(), None, cones.rng_cones.len()),
            checkpoint::ConeMatch::AppendPrefix {
                merged_nn_tail,
                first_new_cone,
            } => (first_new_cone, merged_nn_tail, first_new_cone),
        };

        // ZeroCone slacks must be identically zero BEFORE residual evaluation
        // so equality violations are never hidden in s.
        {
            let (cone_list, rng_cones) = cones.cones_and_ranges_mut();
            for ci in 0..old_cone_end {
                if matches!(cone_list[ci], SupportedCone::ZeroCone(_)) {
                    let rng = rng_cones[ci].clone();
                    if skip_pullback && cand.s[rng.clone()].iter().any(|&v| v != T::zero()) {
                        return Err(bad("warm-start checkpoint has nonzero ZeroCone slack"));
                    }
                    cand.s[rng].fill(T::zero());
                }
            }
        }

        // Evaluate residuals on temporary candidate workspace (never mutating
        // caller's `residuals` until commit).
        let mut cand_res = DefaultResiduals::new(n, m);
        cand_res.update_with_pool(&cand, data, cones.thread_pool());
        if !(cand_res.rx.is_finite() && cand_res.rz.is_finite()) {
            return Err(bad("warm-start residuals contain nonfinite values"));
        }

        let hot_pool = cones.thread_pool();
        let (cone_list, rng_cones) = cones.cones_and_ranges_mut();

        // Compute normalized perturbation scale across rx, old rz, and actual
        // cone violation on newly appended rows (already-feasible cuts contribute 0).
        let q_scale = T::max(
            T::one(),
            T::max(cand.τ * data.q.norm_inf(), cand.z[..m_old].norm_inf()),
        );
        let b_old_scale = T::max(
            T::one(),
            T::max(
                cand.τ * data.b[..m_old].norm_inf(),
                cand.s[..m_old].norm_inf(),
            ),
        );
        let res_rx = cand_res.rx.norm_inf() / q_scale;
        let res_rz_old = if m_old > 0 {
            cand_res.rz[..m_old].norm_inf() / b_old_scale
        } else {
            T::zero()
        };
        let mut res_new = T::zero();
        if m_old < m {
            let b_new_scale = T::max(
                T::one(),
                T::max(cand.τ * data.b[m_old..m].norm_inf(), cand.x.norm_inf()),
            );
            let mut max_viol = T::zero();
            match cone_match {
                checkpoint::ConeMatch::AppendPrefix {
                    merged_nn_tail,
                    first_new_cone,
                } => {
                    if let Some(ci) = merged_nn_tail {
                        let tail_end = rng_cones[ci].end;
                        for &r in &cand_res.rz[m_old..tail_end] {
                            if r > max_viol {
                                max_viol = r;
                            }
                        }
                    }
                    for ci in first_new_cone..cone_list.len() {
                        let rng = rng_cones[ci].clone();
                        match &mut cone_list[ci] {
                            SupportedCone::NonnegativeCone(_) => {
                                for &r in &cand_res.rz[rng] {
                                    if r > max_viol {
                                        max_viol = r;
                                    }
                                }
                            }
                            SupportedCone::SecondOrderCone(_) => {
                                let s0 = -cand_res.rz[rng.start];
                                let tail_norm = cand_res.rz[rng.start + 1..rng.end].norm();
                                let viol = tail_norm - s0;
                                if viol > max_viol {
                                    max_viol = viol;
                                }
                            }
                            SupportedCone::PSDTriangleCone(_) => {
                                // Only count violation if the affine slack `-rz` is not
                                // already strictly positive definite (fallible Cholesky).
                                let slack_tmp: Vec<T> =
                                    cand_res.rz[rng.clone()].iter().map(|&r| -r).collect();
                                let mut unit_tmp = vec![T::zero(); rng.len()];
                                cone_list[ci].scaled_unit_shift(
                                    &mut unit_tmp,
                                    T::one(),
                                    PrimalOrDualCone::DualCone,
                                );
                                if !cone_list[ci].update_scaling(
                                    &slack_tmp,
                                    &unit_tmp,
                                    T::epsilon(),
                                ) {
                                    let v = cand_res.rz[rng].norm_inf();
                                    if v > max_viol {
                                        max_viol = v;
                                    }
                                }
                            }
                            _ => {
                                let v = cand_res.rz[rng].norm_inf();
                                if v > max_viol {
                                    max_viol = v;
                                }
                            }
                        }
                    }
                }
                checkpoint::ConeMatch::SameCones => {}
            }
            res_new = max_viol / b_new_scale;
        }
        let perturbation = T::max(res_rx, T::max(res_rz_old, res_new));

        // A centered iterate is already interior. A trace pullback here
        // can swamp its small complementarity after a nearby objective
        // change. Check the mapped point with exact Lorentz interiority.
        if centered_disc
            && m_old == m
            && ck.structure == id.structure
            && data.has_wide_disc_boost()
            && perturbation.is_finite()
            && perturbation <= (1e-2).as_T()
            && [&cand.s, &cand.z]
                .iter()
                .all(|v| v.chunks_exact(3).all(is_strictly_soc))
            && cone_list
                .iter_mut()
                .zip(rng_cones.iter())
                .all(|(cone, rng)| {
                    cone.update_scaling(&cand.s[rng.clone()], &cand.z[rng.clone()], T::epsilon())
                })
        {
            if let Some(res_out) = residuals {
                std::mem::swap(res_out, &mut cand_res);
            }
            std::mem::swap(self, &mut cand);
            return Ok(RestartKind::CenteredDisc);
        }

        let mut deg_old = 0usize;
        for ci in 0..old_cone_end {
            if Some(ci) == merged_nn_tail {
                deg_old += m_old - rng_cones[ci].start;
            } else {
                deg_old += cone_list[ci].degree();
            }
        }
        let sz_old = if m_old > 0 {
            cand.s[..m_old].dot(&cand.z[..m_old])
        } else {
            T::zero()
        };
        let mu_old = (sz_old + cand.τ * cand.κ) / T::from_usize(deg_old + 1).unwrap();
        let mu_probe = if mu_old.is_finite() && mu_old > T::zero() {
            mu_old
        } else {
            T::epsilon()
        };

        // Enforce strict cone interior on all old non-Zero cones before any
        // perturbation pullback using fallible checks (exact Lorentz check for
        // SOC, fallible `update_scaling` / Cholesky for PSD and nonsymmetric
        // cones — never panicking `margins()`).
        // Pre-verify all old PSD cones in parallel (and sharded across MPI
        // ranks) via Cholesky-only `verify_primal_dual_interior`, avoiding a
        // serial 768-bit Golub-Kahan SVD sweep across hundreds of PSD blocks.
        let psd_ok: Vec<bool> = {
            let mpi_world = crate::mpi::World::get().filter(|w| w.size() > 1);
            let (rank, ranks) = mpi_world.map_or((0, 1), |w| (w.rank(), w.size()));
            let cand_s = &cand.s;
            let cand_z = &cand.z;
            let check_one =
                |(ci, (cone, rng)): (usize, (&mut SupportedCone<T>, &std::ops::Range<usize>))| -> u8 {
                    if ci % ranks != rank {
                        return 1;
                    }
                    match cone {
                        SupportedCone::PSDTriangleCone(c) => {
                            u8::from(c.verify_primal_dual_interior(
                                &cand_s[rng.clone()],
                                &cand_z[rng.clone()],
                            ))
                        }
                        _ => 1,
                    }
                };
            let local_flags: Vec<u8> = match hot_pool.as_deref().filter(|p| p.current_num_threads() > 1) {
                Some(p) => {
                    use rayon::prelude::*;
                    p.install(|| {
                        cone_list[..old_cone_end]
                            .par_iter_mut()
                            .zip(rng_cones[..old_cone_end].par_iter())
                            .enumerate()
                            .map(check_one)
                            .collect()
                    })
                }
                None => cone_list[..old_cone_end]
                    .iter_mut()
                    .zip(rng_cones[..old_cone_end].iter())
                    .enumerate()
                    .map(check_one)
                    .collect(),
            };
            if let Some(w) = mpi_world {
                let mut all = vec![1u8; ranks * old_cone_end];
                w.allgather_bytes(&local_flags, &mut all);
                (0..old_cone_end)
                    .map(|ci| all[(ci % ranks) * old_cone_end + ci] != 0)
                    .collect()
            } else {
                local_flags.into_iter().map(|b| b != 0).collect()
            }
        };

        let eps_sqrt = T::epsilon().sqrt();
        let mut interior_repaired = false;
        for ci in 0..old_cone_end {
            let rng = rng_cones[ci].clone();
            let is_nn_merged = Some(ci) == merged_nn_tail;
            if is_nn_merged || matches!(cone_list[ci], SupportedCone::NonnegativeCone(_)) {
                let end = if is_nn_merged { m_old } else { rng.end };
                for i in rng.start..end {
                    if !(cand.s[i] > T::zero()) || !(cand.z[i] > T::zero()) {
                        if skip_pullback {
                            return Err(bad(
                                "warm-start iterate is outside NonnegativeCone interior",
                            ));
                        }
                        if !(cand.s[i] > T::zero()) {
                            cand.s[i] = eps_sqrt;
                        }
                        if !(cand.z[i] > T::zero()) {
                            cand.z[i] = eps_sqrt;
                        }
                        interior_repaired = true;
                    }
                }
                continue;
            }
            match &mut cone_list[ci] {
                SupportedCone::ZeroCone(_) | SupportedCone::NonnegativeCone(_) => continue,
                SupportedCone::SecondOrderCone(_) => {
                    let s_ok = is_strictly_soc(&cand.s[rng.clone()]);
                    let z_ok = is_strictly_soc(&cand.z[rng.clone()]);
                    let scale_ok = s_ok
                        && z_ok
                        && cone_list[ci].update_scaling(
                            &cand.s[rng.clone()],
                            &cand.z[rng.clone()],
                            mu_probe,
                        );
                    if !scale_ok {
                        if skip_pullback {
                            return Err(bad(
                                "warm-start iterate is outside SecondOrderCone interior",
                            ));
                        }
                        if !s_ok || (s_ok && z_ok) {
                            let tail = cand.s[rng.start + 1..rng.end].norm();
                            let floor = T::max(eps_sqrt, cand.s[rng.clone()].norm_inf() * eps_sqrt);
                            cand.s[rng.start] = tail + floor;
                        }
                        if !z_ok || (s_ok && z_ok) {
                            let tail = cand.z[rng.start + 1..rng.end].norm();
                            let floor = T::max(eps_sqrt, cand.z[rng.clone()].norm_inf() * eps_sqrt);
                            cand.z[rng.start] = tail + floor;
                        }
                        if !is_strictly_soc(&cand.s[rng.clone()])
                            || !is_strictly_soc(&cand.z[rng.clone()])
                            || !cone_list[ci].update_scaling(
                                &cand.s[rng.clone()],
                                &cand.z[rng.clone()],
                                mu_probe,
                            )
                        {
                            return Err(bad("SOC interior repair failed"));
                        }
                        interior_repaired = true;
                    }
                }
                SupportedCone::PSDTriangleCone(_) => {
                    if !psd_ok[ci] {
                        if skip_pullback {
                            return Err(bad("warm-start iterate is outside PSD interior"));
                        }
                        let s_shift = cand.s[rng.clone()].norm()
                            + T::max(eps_sqrt, cand.s[rng.clone()].norm_inf() * eps_sqrt);
                        let z_shift = cand.z[rng.clone()].norm()
                            + T::max(eps_sqrt, cand.z[rng.clone()].norm_inf() * eps_sqrt);
                        cone_list[ci].scaled_unit_shift(
                            &mut cand.s[rng.clone()],
                            s_shift,
                            PrimalOrDualCone::PrimalCone,
                        );
                        cone_list[ci].scaled_unit_shift(
                            &mut cand.z[rng.clone()],
                            z_shift,
                            PrimalOrDualCone::DualCone,
                        );
                        let repaired_ok = if let SupportedCone::PSDTriangleCone(c_rep) =
                            &mut cone_list[ci]
                        {
                            cand.s[rng.clone()].is_finite()
                                && cand.z[rng.clone()].is_finite()
                                && c_rep.verify_primal_dual_interior(
                                    &cand.s[rng.clone()],
                                    &cand.z[rng.clone()],
                                )
                        } else {
                            false
                        };
                        if !repaired_ok {
                            return Err(bad("PSD interior repair failed"));
                        }
                        interior_repaired = true;
                    }
                }
                SupportedCone::OpRelEntropyCone(c) => {
                    if !c.verify_primal_dual_interior(
                        &cand.s[rng.clone()],
                        &cand.z[rng.clone()],
                        mu_probe,
                    ) {
                        return Err(bad("warm-start iterate is outside ORE cone interior"));
                    }
                }
                SupportedCone::OpRelEntropyLimitCone(c) => {
                    if !c.verify_primal_dual_interior(
                        &cand.s[rng.clone()],
                        &cand.z[rng.clone()],
                        mu_probe,
                    ) {
                        return Err(bad(
                            "warm-start iterate is outside ORE-limit cone interior",
                        ));
                    }
                }
                SupportedCone::HermitianOpRelEntropyCone(c) => {
                    if !c.verify_primal_dual_interior(
                        &cand.s[rng.clone()],
                        &cand.z[rng.clone()],
                        mu_probe,
                    ) {
                        return Err(bad(
                            "warm-start iterate is outside Hermitian ORE cone interior",
                        ));
                    }
                }
            }
        }
        if interior_repaired {
            cand.fixed_tau = false;
        }

        // Adaptive trace-balanced interior pullback on old cones when warm-starting
        // a perturbed problem from a near-boundary (e.g., converged) iterate.
        //
        // - `NonnegativeCone` is a product of independent 1D cones: apply a
        //   per-component complementarity floor `s_i z_i >= Δμ` (enforced after
        //   floating-point rounding) so a single large Ruiz-scaled row cannot
        //   starve boundary rows via a global sum, while already-interior rows
        //   remain untouched.
        // - Multi-dimensional cones (`SOC`, `PSD`, ...) with `⟨s_c, z_c⟩ < Δμ d_c`
        //   receive the trace-balanced unit shift
        //     r_s = (Δμ d_c) / max(t_z, d_c sqrt(Δμ)),
        //     r_z = (Δμ d_c) / max(t_s, d_c sqrt(Δμ)),
        //   which bounds added complementarity by `3 Δμ d_c` unconditionally.
        // Homogeneous self-dual scaling: setting `Δμ = min(0.5 · perturbation, 1e-4)`
        // matches the pullback complementarity `μ` and `κ/τ` directly to the
        // cut/problem perturbation scale `O(perturbation)` so the homogeneous
        // IPM does not waste iterations growing `κ/τ` from `O(perturbation²)`
        // up to `O(perturbation)`. On active constraints (`z_i = O(1)`), the
        // trace-balanced formula gives `r_s = Δμ / z_i = O(perturbation)`,
        // keeping primal residuals at the perturbation scale while scalar shift
        // coefficients remain bounded by `√Δμ` (and individual coordinate
        // displacements scaled by each cone's unit-direction components).
        if !skip_pullback && perturbation.is_finite() && perturbation > T::zero() {
            let delta_mu = T::min(perturbation * (0.5).as_T(), (1e-4).as_T());
            if delta_mu > T::zero() {
                let sqrt_dmu = delta_mu.sqrt();
                let round_bump = T::one() + T::epsilon() * (4.0).as_T();
                let mut touched = false;
                let mut su = Vec::new();
                let mut zu = Vec::new();
                for ci in 0..old_cone_end {
                    let rng = rng_cones[ci].clone();
                    let is_nn_merged = Some(ci) == merged_nn_tail;
                    if is_nn_merged || matches!(cone_list[ci], SupportedCone::NonnegativeCone(_)) {
                        let end = if is_nn_merged { m_old } else { rng.end };
                        for i in rng.start..end {
                            let si = cand.s[i];
                            let zi = cand.z[i];
                            if !(si > T::zero() && zi > T::zero() && si * zi >= delta_mu) {
                                let rs = delta_mu / T::max(zi, sqrt_dmu);
                                let rz = delta_mu / T::max(si, sqrt_dmu);
                                let mut s_new = T::max(si, T::zero()) + rs;
                                let mut z_new = T::max(zi, T::zero()) + rz;
                                if s_new * z_new < delta_mu {
                                    if s_new >= z_new {
                                        z_new = T::max(z_new, delta_mu / s_new) * round_bump;
                                    } else {
                                        s_new = T::max(s_new, delta_mu / z_new) * round_bump;
                                    }
                                }
                                cand.s[i] = s_new;
                                cand.z[i] = z_new;
                                touched = true;
                            }
                        }
                        continue;
                    }
                    if matches!(cone_list[ci], SupportedCone::ZeroCone(_)) {
                        continue;
                    }
                    let d_c = T::from_usize(cone_list[ci].degree()).unwrap();
                    if d_c <= T::zero() {
                        continue;
                    }
                    let sz_c = cand.s[rng.clone()].dot(&cand.z[rng.clone()]);
                    if sz_c.is_finite() && sz_c >= delta_mu * d_c {
                        continue;
                    }
                    let len = rng.len();
                    su.resize(len, T::zero());
                    zu.resize(len, T::zero());
                    cone_list[ci].unit_initialization(&mut zu, &mut su);
                    let mut ts = T::zero();
                    let mut tz = T::zero();
                    for (k, i) in rng.clone().enumerate() {
                        ts += cand.s[i] * zu[k];
                        tz += cand.z[i] * su[k];
                    }
                    let floor = d_c * sqrt_dmu;
                    let num = delta_mu * d_c;
                    let rs = num / T::max(tz, floor);
                    let rz = num / T::max(ts, floor);
                    for (k, i) in rng.enumerate() {
                        cand.s[i] += rs * su[k];
                        cand.z[i] += rz * zu[k];
                    }
                    touched = true;
                }
                if touched || delta_mu > T::max(mu_old, T::zero()) * (4.0).as_T() {
                    let sz_after = if m_old > 0 {
                        cand.s[..m_old].dot(&cand.z[..m_old])
                    } else {
                        T::zero()
                    };
                    let mu_after = sz_after / T::from_usize(deg_old + 1).unwrap();
                    if mu_after.is_finite() && mu_after > T::zero() {
                        cand.κ = T::max(cand.κ, mu_after);
                    }
                }
            }
        }

        // Initialize newly appended rows m_old..m in strict cone interior matched
        // to the warm iterate's complementarity scale μ_warm.
        if m_old < m {
            let sz_warm = if m_old > 0 {
                cand.s[..m_old].dot(&cand.z[..m_old])
            } else {
                T::zero()
            };
            let mu_raw = if cand.fixed_tau && deg_old > 0 {
                sz_warm / T::from_usize(deg_old).unwrap()
            } else {
                (sz_warm + cand.τ * cand.κ) / T::from_usize(deg_old + 1).unwrap()
            };
            let mu_warm = T::min(T::max(mu_raw, eps_sqrt), (1e6).as_T());
            let scale = mu_warm.sqrt();
            let max_ratio_root = T::max_value().sqrt();
            let init_nn_row = |slack: T| -> std::io::Result<(T, T)> {
                if !slack.is_finite() {
                    return Err(bad("appended orthant affine slack is nonfinite"));
                }
                if slack > scale {
                    let z_exact = mu_warm / slack;
                    if z_exact > T::zero()
                        && z_exact.is_finite()
                        && (slack / z_exact).is_finite()
                        && (slack * z_exact).is_finite()
                    {
                        Ok((slack, z_exact))
                    } else {
                        let z_lo = T::max(slack / max_ratio_root, T::min_positive_value());
                        let z_hi = T::max_value() / T::max(slack, T::one());
                        if !(z_lo <= z_hi
                            && z_lo > T::zero()
                            && (slack / z_lo).is_finite()
                            && (slack * z_lo).is_finite())
                        {
                            return Err(bad(
                                "appended orthant slack exceeds representable scaling range",
                            ));
                        }
                        Ok((slack, z_lo))
                    }
                } else {
                    Ok((scale, scale))
                }
            };

            if let Some(ci) = merged_nn_tail {
                let tail_end = rng_cones[ci].end;
                for i in m_old..tail_end {
                    let (si, zi) = init_nn_row(-cand_res.rz[i])?;
                    cand.s[i] = si;
                    cand.z[i] = zi;
                }
            }
            for ci in first_new_cone..cone_list.len() {
                let rng = rng_cones[ci].clone();
                match &mut cone_list[ci] {
                    SupportedCone::NonnegativeCone(_) => {
                        for i in rng {
                            let (si, zi) = init_nn_row(-cand_res.rz[i])?;
                            cand.s[i] = si;
                            cand.z[i] = zi;
                        }
                    }
                    SupportedCone::SecondOrderCone(_) => {
                        for i in rng.clone() {
                            cand.s[i] = -cand_res.rz[i];
                        }
                        let s_floor = T::max(scale, cand.s[rng.clone()].norm_inf() * eps_sqrt);
                        let tail = cand.s[rng.start + 1..rng.end].norm();
                        if !is_strictly_soc(&cand.s[rng.clone()])
                            || cand.s[rng.start] - tail < s_floor
                        {
                            cand.s[rng.start] = tail + s_floor;
                        }
                        if !is_strictly_soc(&cand.s[rng.clone()]) {
                            return Err(bad("appended SOC interior initialization failed"));
                        }
                        cand.z[rng.clone()].fill(T::zero());
                        cone_list[ci].scaled_unit_shift(
                            &mut cand.z[rng.clone()],
                            T::one(),
                            PrimalOrDualCone::DualCone,
                        );
                        let se = cand.s[rng.clone()].dot(&cand.z[rng.clone()]);
                        let deg = T::from_usize(cone_list[ci].degree().max(1)).unwrap();
                        let z_mult = if se > T::zero() && se.is_finite() {
                            let raw = (mu_warm * deg) / se;
                            T::min(T::max(raw, scale * (1e-6).as_T()), scale * (1e6).as_T())
                        } else {
                            scale
                        };
                        cand.z[rng.clone()].scale(z_mult);
                        if !is_strictly_soc(&cand.z[rng.clone()])
                            || !cone_list[ci].update_scaling(
                                &cand.s[rng.clone()],
                                &cand.z[rng.clone()],
                                mu_warm,
                            )
                        {
                            return Err(bad("appended SOC dual initialization failed"));
                        }
                    }
                    SupportedCone::PSDTriangleCone(_) => {
                        for i in rng.clone() {
                            cand.s[i] = -cand_res.rz[i];
                        }
                        let s_floor = T::max(scale, cand.s[rng.clone()].norm_inf() * eps_sqrt);
                        cand.z[rng.clone()].fill(T::zero());
                        cone_list[ci].scaled_unit_shift(
                            &mut cand.z[rng.clone()],
                            T::one(),
                            PrimalOrDualCone::DualCone,
                        );
                        if !cone_list[ci].update_scaling(
                            &cand.s[rng.clone()],
                            &cand.z[rng.clone()],
                            mu_warm,
                        ) {
                            let shift = cand.s[rng.clone()].norm() + s_floor;
                            cone_list[ci].scaled_unit_shift(
                                &mut cand.s[rng.clone()],
                                shift,
                                PrimalOrDualCone::PrimalCone,
                            );
                        } else {
                            cone_list[ci].scaled_unit_shift(
                                &mut cand.s[rng.clone()],
                                s_floor,
                                PrimalOrDualCone::PrimalCone,
                            );
                        }
                        let se = cand.s[rng.clone()].dot(&cand.z[rng.clone()]);
                        let deg = T::from_usize(cone_list[ci].degree().max(1)).unwrap();
                        let z_mult = if se > T::zero() && se.is_finite() {
                            let raw = (mu_warm * deg) / se;
                            T::min(T::max(raw, scale * (1e-6).as_T()), scale * (1e6).as_T())
                        } else {
                            scale
                        };
                        cand.z[rng.clone()].scale(z_mult);
                        if !cone_list[ci].update_scaling(
                            &cand.s[rng.clone()],
                            &cand.z[rng.clone()],
                            mu_warm,
                        ) {
                            return Err(bad("appended PSD interior initialization failed"));
                        }
                    }
                    _ => {
                        cone_list[ci].unit_initialization(
                            &mut cand.z[rng.clone()],
                            &mut cand.s[rng.clone()],
                        );
                        cand.s[rng.clone()].scale(scale);
                        cand.z[rng].scale(scale);
                    }
                }
            }
        }

        if !(cand.x.is_finite() && cand.s.is_finite() && cand.z.is_finite() && cand.κ.is_finite())
        {
            return Err(bad("warm-start iterate became nonfinite"));
        }

        if let Some(res_out) = residuals {
            std::mem::swap(res_out, &mut cand_res);
        }
        std::mem::swap(self, &mut cand);
        Ok(RestartKind::Warm)
    }

    pub(crate) fn calc_mu(
        &mut self,
        residuals: &DefaultResiduals<T>,
        cones: &CompositeCone<T>,
    ) -> T {
        if self.fixed_tau {
            return residuals.products.sz / T::from_usize(cones.degree().max(1)).unwrap();
        }
        let denom = T::from_usize(cones.degree() + 1).unwrap();
        (residuals.products.sz + self.τ * self.κ) / denom
    }

    pub(crate) fn affine_step_rhs(
        &mut self,
        residuals: &DefaultResiduals<T>,
        variables: &Self,
        cones: &CompositeCone<T>,
    ) {
        self.x.copy_from(&residuals.rx);
        self.z.copy_from(&residuals.rz);
        cones.affine_ds(&mut self.s, &variables.s);
        self.τ = residuals.rτ;
        self.κ = variables.τ * variables.κ;
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn combined_step_rhs(
        &mut self,
        residuals: &DefaultResiduals<T>,
        variables: &Self,
        cones: &mut CompositeCone<T>,
        step: &mut Self,
        σ: T,
        μ: T,
        m: T,
    ) {
        self.combined_rhs_impl(residuals, variables, cones, step, σ, μ, m, false);
    }

    pub(crate) fn combined_step_rhs_prepared(
        &mut self,
        residuals: &DefaultResiduals<T>,
        variables: &Self,
        cones: &mut CompositeCone<T>,
        step: &mut Self,
        σ: T,
        μ: T,
    ) {
        self.combined_rhs_impl(residuals, variables, cones, step, σ, μ, T::one(), true);
    }

    pub(crate) fn centrality_correction(
        &mut self,
        step: &Self,
        variables: &Self,
        cones: &mut CompositeCone<T>,
        α: T,
        σμ: T,
    ) -> bool {
        let (lo, hi) = (σμ * (0.1).as_T(), σμ * (10.0).as_T());
        let mut changed = cones.centrality_correction(
            &mut self.s,
            &variables.s,
            &variables.z,
            &step.s,
            &step.z,
            α,
            lo,
            hi,
        );
        // κΔτ + τΔκ = −rhs.κ, as the orthant rows' zΔs + sΔz = −ds.
        // The fixed-τ phase holds the pair, so it has nothing to correct.
        let v = (variables.τ + α * step.τ) * (variables.κ + α * step.κ);
        if let (false, Some(t)) = (variables.fixed_tau, band_correction(v, lo, hi)) {
            self.κ -= t;
            changed = true;
        }
        changed
    }

    pub(crate) fn prepare_affine_step_length(
        &self,
        step: &mut Self,
        cones: &mut CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> T {
        let ατ = if step.τ < T::zero() {
            -self.τ / step.τ
        } else {
            T::max_value()
        };
        let ακ = if step.κ < T::zero() {
            -self.κ / step.κ
        } else {
            T::max_value()
        };
        let α = [ατ, ακ, T::one()].minimum();
        let (αz, αs) =
            cones.prepare_affine_bounds(&mut step.z, &mut step.s, &self.z, &self.s, settings, α);
        T::min(αz, αs)
    }

    pub(crate) fn calc_step_length(
        &self,
        step: &Self,
        cones: &mut CompositeCone<T>,
        settings: &DefaultSettings<T>,
        step_direction: StepDirection,
    ) -> T {
        self.step_length_in(step, cones, settings, step_direction, false)
    }

    pub(crate) fn step_admits(
        &self,
        step: &Self,
        cones: &mut CompositeCone<T>,
        settings: &DefaultSettings<T>,
        α: T,
    ) -> Option<bool> {
        // Only PSD cones have a test cheaper than their step length, and
        // only from n = 8: below, the W congruence the test repeats costs
        // as much as the eigensolve it saves (SDP_truss2, n = 4: an
        // accepted corrector paid twice).
        use crate::solver::cones::SupportedCone;
        if !cones.is_symmetric()
            || T::IS_MPFR
            || !cones
                .iter()
                .any(|c| matches!(c, SupportedCone::PSDTriangleCone(p) if p.n >= 8))
        {
            return None;
        }
        // calc_step_length's bound is f·min(ατ, ακ, 1, cone bounds).
        let a = α / settings.max_step_fraction;
        Some(
            a <= T::one()
                && self.τ + a * step.τ >= T::zero()
                && self.κ + a * step.κ >= T::zero()
                && cones.step_admits(&step.z, &step.s, &self.z, &self.s, settings, a),
        )
    }

    pub(crate) fn calc_kkt_step_length(
        &self,
        step: &Self,
        cones: &mut CompositeCone<T>,
        settings: &DefaultSettings<T>,
    ) -> T {
        self.step_length_in(step, cones, settings, StepDirection::Combined, true)
    }

    pub(crate) fn add_step(&mut self, step: &Self, α: T) {
        self.x.axpby(α, &step.x, T::one());
        self.s.axpby(α, &step.s, T::one());
        self.z.axpby(α, &step.z, T::one());
        self.τ += α * step.τ;
        self.κ += α * step.κ;
    }

    pub(crate) fn advance_from(
        &mut self,
        prev: &mut Self,
        step: &Self,
        α: T,
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    ) {
        assert_eq!(self.x.len(), prev.x.len());
        assert_eq!(self.s.len(), prev.s.len());
        assert_eq!(self.z.len(), prev.z.len());
        assert_eq!(self.x.len(), step.x.len());
        assert_eq!(self.s.len(), step.s.len());
        assert_eq!(self.z.len(), step.z.len());
        // The current buffers become the previous iterate, and the step is
        // written into the other ones with `add_step`'s expression (avoids
        // copying `self` into `prev` on both serial and pooled paths).
        std::mem::swap(&mut self.x, &mut prev.x);
        std::mem::swap(&mut self.s, &mut prev.s);
        std::mem::swap(&mut self.z, &mut prev.z);
        (prev.τ, prev.κ) = (self.τ, self.κ);
        if let Some(pool) = pool.as_ref() {
            const CHUNK: usize = 2048;
            fn par_step<T: FloatT>(w: &mut [T], a: T, x: &[T], y: &[T]) {
                w.par_chunks_mut(CHUNK)
                    .zip(x.par_chunks(CHUNK))
                    .zip(y.par_chunks(CHUNK))
                    .for_each(|((w, x), y)| {
                        for ((w, &x), &y) in w.iter_mut().zip(x).zip(y) {
                            *w = crate::algebra::fast_fma(a, x, y);
                        }
                    });
            }
            let (x, s, z) = (&mut self.x, &mut self.s, &mut self.z);
            pool.install(|| {
                rayon::join(
                    || par_step(x, α, &step.x, &prev.x),
                    || {
                        rayon::join(
                            || par_step(s, α, &step.s, &prev.s),
                            || par_step(z, α, &step.z, &prev.z),
                        )
                    },
                );
            });
        } else {
            self.x.waxpby(α, &step.x, T::one(), &prev.x);
            self.s.waxpby(α, &step.s, T::one(), &prev.s);
            self.z.waxpby(α, &step.z, T::one(), &prev.z);
        }
        self.τ += α * step.τ;
        self.κ += α * step.κ;
    }

    pub(crate) fn symmetric_initialization(&mut self, cones: &mut CompositeCone<T>) {
        _shift_to_cone_interior(&mut self.s, cones, PrimalOrDualCone::PrimalCone);
        _shift_to_cone_interior(&mut self.z, cones, PrimalOrDualCone::DualCone);

        self.τ = T::one();
        self.κ = T::one();
        self.fixed_tau = false;
    }

    pub(crate) fn unit_initialization(&mut self, cones: &CompositeCone<T>) {
        cones.unit_initialization(&mut self.z, &mut self.s);

        self.x.set(T::zero());
        self.τ = T::one();
        self.κ = T::one();
        self.fixed_tau = false;
    }

    pub(crate) fn unit_primal_initialization(&mut self, cones: &CompositeCone<T>) -> bool {
        if !self.z.is_finite() {
            return false;
        }
        let z = self.z.clone();
        cones.unit_initialization(&mut self.z, &mut self.s);
        self.z.copy_from(&z);
        self.x.set(T::zero());
        self.τ = T::one();
        self.κ = T::one();
        self.fixed_tau = false;
        true
    }

    pub(crate) fn set_initial_tau(&mut self, tau: T) {
        self.τ = tau;
        self.κ = T::recip(tau);
    }

    pub(crate) fn keep_start_side(&mut self, dual: bool) {
        let tau = self.τ;
        if dual {
            self.z.scale(tau);
        } else {
            self.x.scale(tau);
            self.s.scale(tau);
        }
        self.κ = T::one();
    }

    pub(crate) fn slack_dual_norms(&self) -> (T, T) {
        (self.s.norm_inf(), self.z.norm_inf())
    }

    pub(crate) fn slack_dual_scale(&self) -> T {
        let (s, z) = self.slack_dual_norms();
        s * z
    }

    pub(crate) fn new_like(&self) -> Self {
        Self::new(self.x.len(), self.s.len())
    }

    pub(crate) fn copy_from(&mut self, src: &Self) {
        self.x.copy_from(&src.x);
        self.s.copy_from(&src.s);
        self.z.copy_from(&src.z);
        self.τ = src.τ;
        self.κ = src.κ;
    }

    pub(crate) fn scale_cones(&self, cones: &mut CompositeCone<T>, μ: T) -> bool {
        cones.update_scaling(&self.s, &self.z, μ)
    }

    pub(crate) fn scale_cones_with_tail(
        &self,
        cones: &mut CompositeCone<T>,
        μ: T,
        tail: Vec<crate::algebra::Job<'_>>,
    ) -> bool {
        cones.update_scaling_with_tail(&self.s, &self.z, μ, tail)
    }
}

fn _shift_to_cone_interior<T>(z: &mut [T], cones: &mut CompositeCone<T>, pd: PrimalOrDualCone)
where
    T: FloatT,
{
    let (min_margin, pos_margin) = cones.margins(z, pd);
    let (first, second) = interior_shifts(min_margin, pos_margin, cones.degree());
    cones.scaled_unit_shift(z, first, pd);
    if let Some(second) = second {
        cones.scaled_unit_shift(z, second, pd);
    }
}

/// Shared scalar decision for serial and owned symmetric initialization.
pub(crate) fn interior_shifts<T: FloatT>(
    min_margin: T,
    pos_margin: T,
    degree: usize,
) -> (T, Option<T>) {
    let target = T::max(T::one(), (pos_margin * (0.1).as_T()) / degree.as_T());
    if min_margin <= T::zero() {
        // Two shifts avoid losing the positive target when -min is large.
        (-min_margin, Some(target))
    } else if min_margin < target {
        (target - min_margin, None)
    } else {
        (T::zero(), None)
    }
}

impl<T> DefaultVariables<T>
where
    T: FloatT,
{
    pub(crate) fn unscale(&mut self, data: &DefaultProblemData<T>, is_infeasible: bool) {
        // if we have an infeasible problem, normalize
        // using κ to get an infeasibility certificate.
        // Otherwise use τ to get an unscaled solution.
        let scaleinv = {
            if is_infeasible {
                T::recip(self.κ)
            } else {
                T::recip(self.τ)
            }
        };

        // also undo the equilibration (and any exact `Q_3` Lorentz boosts)
        let eq = &data.equilibration;
        let d = &eq.d;
        let (e, einv) = (&eq.e, &eq.einv);
        let cinv = T::recip(eq.c);

        self.x.hadamard(d).scale(scaleinv);
        self.z.hadamard(e).scale(scaleinv * cinv);
        self.s.hadamard(einv).scale(scaleinv);
        if eq.has_row_automorphisms() {
            eq.apply_forward_rows(&mut self.z, !is_infeasible);
            if is_infeasible {
                eq.apply_row_unboost(&mut self.s);
            } else {
                eq.apply_row_unboost_cone(&mut self.s);
            }
        }

        self.τ *= scaleinv;
        self.κ *= scaleinv;
    }

    /// An independent copy of the iterate.
    pub(crate) fn copy_of(&self) -> Self {
        Self {
            x: self.x.clone(),
            s: self.s.clone(),
            z: self.z.clone(),
            τ: self.τ,
            κ: self.κ,
            fixed_tau: self.fixed_tau,
        }
    }
}

impl<T: FloatT> DefaultVariables<T> {
    /// `kkt`: `step` is the combined direction the KKT system just solved.
    fn step_length_in(
        &self,
        step: &Self,
        cones: &mut CompositeCone<T>,
        settings: &DefaultSettings<T>,
        step_direction: StepDirection,
        kkt: bool,
    ) -> T {
        let ατ = {
            if step.τ < T::zero() {
                -self.τ / step.τ
            } else {
                T::max_value()
            }
        };

        let ακ = {
            if step.κ < T::zero() {
                -self.κ / step.κ
            } else {
                T::max_value()
            }
        };

        let α = [ατ, ακ, T::one()].minimum();
        let (αz, αs) = if kkt {
            cones.kkt_step_length(&step.z, &step.s, &self.z, &self.s, settings, α)
        } else {
            cones.step_length(&step.z, &step.s, &self.z, &self.s, settings, α)
        };

        // itself only allows for a single maximum value.
        // To enable split lengths, we need to also pass a
        // tuple of limits to the step_length function of
        // every cone
        let mut α = T::min(αz, αs);

        if step_direction == StepDirection::Combined {
            if cones.has_free_ore() {
                let pool = cones.thread_pool();
                α = CompositeCone::certify_ore_step(
                    [(cones, [&step.z[..], &step.s, &self.z, &self.s])],
                    settings,
                    α,
                    kkt,
                    pool.as_deref(),
                );
            } else {
                α *= settings.max_step_fraction;
            }
        }

        α
    }

    fn combined_rhs_impl(
        &mut self,
        residuals: &DefaultResiduals<T>,
        variables: &Self,
        cones: &mut CompositeCone<T>,
        step: &mut Self,
        σ: T,
        μ: T,
        m: T,
        prepared: bool,
    ) {
        let dotσμ = σ * μ;

        self.x.axpby(T::one() - σ, &residuals.rx, T::zero()); //self.x  = (1 - σ)*rx
        self.τ = (T::one() - σ) * residuals.rτ;
        self.κ = -dotσμ + m * step.τ * step.κ + variables.τ * variables.κ;

        // ds is different for symmetric and asymmetric cones:
        // Symmetric cones: d.s = λ ◦ λ + W⁻¹Δs ∘ WΔz − σμe
        // Asymmetric cones: d.s = s + σμ*g(z)

        // we want to scale the Mehotra correction in the symmetric
        // case by M, so just scale step_z by M.  This is an unnecessary
        // vector operation (since it amounts to M*z'*s), but it
        // doesn't happen very often
        if m != T::one() {
            step.z.scale(m);
        }

        cones.combined_shift_impl(&mut self.z, &mut step.z, &mut step.s, dotσμ, prepared);

        //We are relying on d.s = affine_ds already here
        self.s.axpby(T::one(), &self.z, T::one());

        // now we copy the scaled res for rz and d.z is no longer work
        self.z.axpby(T::one() - σ, &residuals.rz, T::zero());
    }
}

#[cfg(test)]
#[path = "tests/affine_prepared.rs"]
mod affine_prepared_tests;

/// Exact strict Lorentz cone interior check `v[0] > ||v[1..]||_2` without
/// floating-point rounding loss near the SOC boundary.
pub(crate) fn is_strictly_soc<T: FloatT>(v: &[T]) -> bool {
    if v.is_empty() || !(v[0].is_finite() && v[0] > T::zero()) {
        return false;
    }
    if v[1..]
        .iter()
        .any(|&xi| !(xi.is_finite() && xi.abs() < v[0]))
    {
        return false;
    }
    if v.len() <= 2 {
        return true;
    }
    if T::IS_MPFR {
        let mut a = Vec::with_capacity(v.len());
        let mut b = Vec::with_capacity(v.len());
        a.push(v[0]);
        b.push(v[0]);
        for &xi in &v[1..] {
            a.push(-xi);
            b.push(xi);
        }
        let margin = T::dot_slices(&a, &b);
        margin.is_finite() && margin > T::zero()
    } else {
        use num_traits::{FromPrimitive, Zero};
        use sdpx_arithmetic::{Bits256, Scalar};
        let to_b = |val: T| {
            Bits256::from_f64(val.to_f64().unwrap_or(f64::NAN)).unwrap_or_else(Bits256::nan)
        };
        let mut a = Vec::with_capacity(v.len());
        let mut b = Vec::with_capacity(v.len());
        let v0 = to_b(v[0]);
        a.push(v0);
        b.push(v0);
        for &xi in &v[1..] {
            let bx = to_b(xi);
            a.push(-bx);
            b.push(bx);
        }
        let margin = Bits256::dot_slices(&a, &b);
        margin.is_finite() && margin > Bits256::zero()
    }
}

/// Gondzio's target change for a trial complementarity product `v`: back
/// to the band `[lo, hi]`, large products capped at `−hi` (Colombo &
/// Gondzio, 2008). `None` inside the band.
pub(crate) fn band_correction<T: FloatT>(v: T, lo: T, hi: T) -> Option<T> {
    if v < lo {
        Some(lo - v)
    } else if v > hi {
        Some(T::max(hi - v, -hi))
    } else {
        None
    }
}
