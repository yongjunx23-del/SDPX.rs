#![allow(non_snake_case)]
use crate::algebra::*;
use crate::solver::DefaultSolver;
use core::iter::{zip, Zip};
use core::slice::Iter;
use thiserror::Error;

/// Error type returned by user data update utilities.
#[derive(Error, Debug)]
pub enum DataUpdateError {
    #[error("Data updates are not allowed when presolver is active")]
    /// Data updates are not allowed when presolver is active
    PresolveIsActive,
    #[error("Data updates are not allowed if structural zeros have been dropped")]
    /// Data updates are not allowed if structural zeros have been dropped
    DroppedStructuralZeros,
    #[error("Data formatting error")]
    /// Data formatting error. See [`SparseFormatError`]
    BadFormat(#[from] SparseFormatError),
    #[error("Updated data overflows or underflows to zero under existing equilibration")]
    /// Updated data overflows or underflows to zero under existing equilibration
    ScalingOutOfRange,
    #[error("Updated data contains invalid nonfinite values")]
    /// Updated data contains invalid nonfinite values
    NonFiniteData,
}

/// Match constructor RHS rules against the original uncollapsed cone layout:
/// every entry must be finite except `+inf` in original `NonnegativeConeT`
/// rows, and orthant entries above `get_infinity()` are capped to `infbound`.
fn validate_and_cap_b<T: FloatT>(
    cones: &[crate::solver::SupportedConeT],
    b: &mut [T],
) -> Result<(), DataUpdateError> {
    let infbound: T = crate::get_infinity().as_T();
    let mut p = 0usize;
    for cone in cones {
        let size = cone.nvars();
        let orthant = matches!(cone, crate::solver::SupportedConeT::NonnegativeConeT(_));
        let rows = &mut b[p..p + size];
        for v in rows.iter_mut() {
            if !(v.is_finite() || (orthant && *v == T::infinity())) {
                return Err(DataUpdateError::NonFiniteData);
            }
            if orthant && *v > infbound {
                *v = infbound;
            }
        }
        p += size;
    }
    Ok(())
}

/// Check that a light-cone sum/difference `a ± b` did not suffer underflow
/// rounding near `min_positive_value()`. When `|a ± b|` drops near `min_positive`,
/// scaling both operands up by `2^(prec_bits + 16)` moves even the smallest
/// possible nonzero `p`-bit cancellation (`2^-(p-1) * h`) strictly into normal
/// range (`>= 2^17 * h`), so `res * 2^up == (a * 2^up) ± (b * 2^up)` certifies
/// zero underflow rounding for every precision.
#[inline]
fn boost_sum_exact<T: FloatT>(a: T, b: T, add: bool) -> Option<T> {
    let res = if add { a + b } else { a - b };
    if !res.is_finite() {
        return None;
    }
    let min_safe = T::min_positive_value().scale_pow2(4);
    if res.abs() < min_safe {
        let up = (T::precision_bits() as i64) + 16;
        let a_up = a.scale_pow2(up);
        let b_up = b.scale_pow2(up);
        if a_up.is_finite() && b_up.is_finite() {
            let exact_up = if add { a_up + b_up } else { a_up - b_up };
            if res.scale_pow2(up) != exact_up {
                return None;
            }
        } else {
            let roundtrip = if add { res - b } else { res + b };
            if roundtrip != a {
                return None;
            }
        }
    }
    Some(res)
}

/// Validate that a SOC3 Lorentz boost + Ruiz row scaling of `src` (3 rows at
/// `boost.r0`) loses neither sign nor nonzero components due to underflow or
/// overflow, returning the 3 scaled entries on success.
fn validate_boosted_soc3<T: FloatT>(
    boost: &super::equilibration::Soc3Boost,
    src: &[T],
    e_slice: &[T],
) -> Result<[T; 3], DataUpdateError> {
    let half = T::from_f64(0.5).unwrap();
    let v0 = src[0];
    let k_off = boost.axis as usize;
    let j_off = 3 - k_off;
    let vk = src[k_off];
    let vj = src[j_off];
    let svk = if boost.sign_pos { vk } else { -vk };
    let vp = boost_sum_exact(v0, svk, true).ok_or(DataUpdateError::ScalingOutOfRange)?;
    let diff = boost_sum_exact(v0, svk, false).ok_or(DataUpdateError::ScalingOutOfRange)?;
    let vm = diff.scale_pow2(2 * i64::from(boost.shift));
    if !vm.is_finite() || vm.scale_pow2(-2 * i64::from(boost.shift)) != diff {
        return Err(DataUpdateError::ScalingOutOfRange);
    }
    let p_sum = boost_sum_exact(vp, vm, true).ok_or(DataUpdateError::ScalingOutOfRange)?;
    let p_diff = boost_sum_exact(vp, vm, false).ok_or(DataUpdateError::ScalingOutOfRange)?;
    let post0 = half * p_sum;
    let post_svk = half * p_diff;
    let post_k = if boost.sign_pos { post_svk } else { -post_svk };
    let post_j = vj.scale_pow2(i64::from(boost.shift));
    let mut post = [T::zero(); 3];
    post[0] = post0;
    post[k_off] = post_k;
    post[j_off] = post_j;
    if !post0.is_finite()
        || !post_svk.is_finite()
        || !post_j.is_finite()
        || post0.scale_pow2(1) != p_sum
        || post_svk.scale_pow2(1) != p_diff
        || post_j.scale_pow2(-i64::from(boost.shift)) != vj
    {
        return Err(DataUpdateError::ScalingOutOfRange);
    }
    let mut scaled = [T::zero(); 3];
    for idx in 0..3 {
        let s = post[idx] * e_slice[idx];
        if !s.is_finite() || (!post[idx].is_zero() && s.is_zero()) {
            return Err(DataUpdateError::ScalingOutOfRange);
        }
        scaled[idx] = s;
    }
    Ok(scaled)
}

/// Trait for updating problem data vectors (`q` and `b`) from various data types.
pub trait VectorProblemDataUpdate<T: FloatT> {
    /// Update vector entries using associated elementwise and overall scaling terms.
    fn update_vector(
        &self,
        v: &mut [T],
        vscale: &[T],
        cscale: Option<T>,
    ) -> Result<(), SparseFormatError>;
}

impl<T> DefaultSolver<T>
where
    T: FloatT,
{
    /// Refresh a fixed-pattern, equality-constrained sampled PSD model
    /// in original coordinates. Reuse the current Ruiz scales and KKT graph.
    /// Returns false without modifying the solver if setup must be repeated
    /// (e.g. presolve changed the layout). Call warm_start_from_self after
    /// a successful refresh to use the previous centered iterate.
    #[cfg(feature = "serde")]
    pub fn try_update_sampled(
        &mut self,
        p: &super::JsonProblem<T>,
    ) -> Result<bool, super::SolverError> {
        use crate::solver::{SampledOperator, SolverError, SupportedConeT};
        use std::sync::Arc;
        let d = &self.data;
        let Some(old) = &d.sampled else {
            return Ok(false);
        };
        if !self.is_data_update_allowed()
            || d.jump.is_some()
            || p.cones != d.cones
            || d.P.nnz() != 0
            || p.P.nnz() != 0
            || p.P.m != d.n
            || p.P.n != d.n
            || p.q.len() != d.n
            || p.b.len() != d.m
            || p.A.m != d.m
            || p.A.n != d.n
            || p.A.colptr != old.linear().colptr
            || p.A.rowval != old.linear().rowval
            || p.sampled.len() != old.blocks().len()
            || !p.cones.iter().all(|c| {
                matches!(
                    c,
                    SupportedConeT::ZeroConeT(_) | SupportedConeT::PSDTriangleConeT(_)
                )
            })
            || !old.covers_all_psd(&d.cones)
        {
            return Ok(false);
        }
        if !p.q.iter().chain(&p.b).all(|v| v.is_finite()) {
            return Err(SolverError::BadInputData(
                "nonfinite sampled objective or rhs",
            ));
        }
        let mut op = SampledOperator::new(p.A.clone(), p.sampled.clone())
            .map_err(SolverError::SampledInput)?;
        let mut new_basis = false;
        for (a, b) in old.blocks().iter().zip(op.blocks()) {
            if (
                a.row_start,
                a.column_start,
                a.dim,
                a.basis_rows,
                a.basis_cols,
            ) != (
                b.row_start,
                b.column_start,
                b.dim,
                b.basis_rows,
                b.basis_cols,
            ) || a
                .weights
                .iter()
                .zip(&b.weights)
                .any(|(v, w)| v.is_zero() != w.is_zero())
                || a.basis
                    .iter()
                    .zip(&b.basis)
                    .any(|(v, w)| v.is_zero() != w.is_zero())
            {
                return Ok(false);
            }
            new_basis |= a.basis != b.basis;
        }
        if op.linear().rowval != old.linear().rowval {
            return Ok(false);
        }
        // Validate unscaled coefficient range first (matching cold `new_sampled`),
        // then validate again under the existing equilibration (returning
        // `Ok(false)` if reusing old scaling causes a nonzero weight to underflow
        // to zero or pushes any coefficient out of range).
        op.validated_max_entry()
            .map_err(|e| SolverError::SampledInput(e.to_string()))?;
        let eq = &d.equilibration;
        let pool = self.cones.thread_pool();
        let Ok(peak) = op.scale_checked_with(&eq.d, &eq.e, |linear| {
            crate::solver::default::problemdata::lrscale_pooled(
                linear,
                &eq.e,
                Some(&eq.d),
                pool.as_deref(),
            )
            .1
        }) else {
            return Ok(false);
        };
        let valid = peak.is_finite()
            && p.q.iter().zip(&eq.d).all(|(&x, &s)| {
                let scaled = crate::solver::default::problemdata::mul_scaled_3(x, s, eq.c);
                scaled.is_finite() && (x.is_zero() || !scaled.is_zero())
            })
            && p.b.iter().zip(&eq.e).all(|(&x, &s)| {
                let scaled = x * s;
                scaled.is_finite() && (x.is_zero() || !scaled.is_zero())
            });
        if !valid {
            return Ok(false);
        }
        let op = Arc::new(op);
        if !self.kktsystem.refresh_sampled(Arc::clone(&op), new_basis) {
            return Ok(false);
        }
        let d = &mut self.data;
        if d.A.nzval.len() == op.linear().nzval.len() {
            d.A.nzval.copy_from_slice(&op.linear().nzval);
        }
        d.sampled_matrix_stats.as_mut().unwrap().0 = peak;
        d.sampled = Some(op);
        if new_basis {
            self.residuals.sampled_workspace = None;
            self.residuals.prepare_sparse(d, self.cones.thread_pool());
        }
        self.step_lhs_cones_scaled = false;
        self.step_lhs_kkt_valid = false;
        // Shapes and the update policy were checked before changing the KKT.
        self.update_q(&p.q[..]).expect("valid sampled objective");
        self.update_b(&p.b[..]).expect("valid sampled rhs");
        Ok(true)
    }

    /// Atomically update both `q` and `b`, validating both vectors before
    /// committing either so a rejected update leaves the solver state untouched.
    pub fn update_q_and_b<
        Dq: VectorProblemDataUpdate<T> + ?Sized,
        Db: VectorProblemDataUpdate<T> + ?Sized,
    >(
        &mut self,
        q_data: &Dq,
        b_data: &Db,
    ) -> Result<(), DataUpdateError> {
        self.check_data_update_allowed()?;
        let (next_q, scaled_q) = self.stage_q_update(q_data)?;
        let (next_b, scaled_b) = self.stage_b_update(b_data)?;
        self.commit_q_update(next_q, scaled_q);
        self.commit_b_update(next_b, scaled_b);
        Ok(())
    }

    fn stage_q_update<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &self,
        data: &Data,
    ) -> Result<(Vec<T>, Vec<T>), DataUpdateError> {
        let d = &self.data.equilibration.d;
        let c = self.data.equilibration.c;
        let raw = self
            .data
            .unscaled_q
            .as_deref()
            .expect("unscaled_q retained whenever data updates are allowed");
        let mut next = raw.to_vec();
        let unit = vec![T::one(); raw.len()];
        data.update_vector(&mut next, &unit, None)?;
        let mut scaled = Vec::with_capacity(next.len());
        for (&src, &di) in next.iter().zip(d.iter()) {
            if !src.is_finite() {
                return Err(DataUpdateError::NonFiniteData);
            }
            let s = crate::solver::default::problemdata::mul_scaled_3(src, di, c);
            if !s.is_finite() || (!src.is_zero() && s.is_zero()) {
                return Err(DataUpdateError::ScalingOutOfRange);
            }
            scaled.push(s);
        }
        Ok((next, scaled))
    }

    fn commit_q_update(&mut self, next: Vec<T>, scaled: Vec<T>) {
        if let Some(raw) = self.data.unscaled_q.as_mut() {
            *raw = next;
            self.data.q = scaled;
            if let Some(boost_q) = self.data.boost_input.as_mut().map(|r| r.q_mut()) {
                boost_q.copy_from_slice(raw);
            }
            if let Some((jump_q, _, _)) = self.data.jump.as_mut() {
                jump_q.copy_from_slice(raw);
            }
        }
        self.data.clear_normq();
        self.step_lhs_kkt_valid = false;
    }

    fn stage_b_update<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &self,
        data: &Data,
    ) -> Result<(Vec<T>, Vec<T>), DataUpdateError> {
        let eq = &self.data.equilibration;
        let cones = if self.data.orig_cones.is_empty() {
            &self.data.cones
        } else {
            &self.data.orig_cones
        };
        if let Some(input) = self.data.boost_input.as_deref() {
            let raw = input.b();
            let mut next = raw.to_vec();
            let unit = vec![T::one(); raw.len()];
            data.update_vector(&mut next, &unit, None)?;
            validate_and_cap_b(cones, &mut next)?;
            let mut next_scaled = self.data.b.clone();
            let mut soc = eq.soc3_boosts.iter().peekable();
            let mut lin = eq.lin_shifts.iter().peekable();
            let mut i = 0;
            while i < raw.len() {
                if let Some(boost) = soc.next_if(|s| s.r0 == i) {
                    let rows = i..i + 3;
                    if raw[rows.clone()] != next[rows.clone()] {
                        let s = validate_boosted_soc3(boost, &next[rows.clone()], &eq.e[rows.clone()])?;
                        next_scaled[rows].copy_from_slice(&s);
                    }
                    i += 3;
                } else {
                    let shift = lin.next_if(|&&(r, _)| r == i);
                    if raw[i] != next[i] {
                        let shifted = match shift {
                            Some(&(_, sh)) => {
                                let v = next[i].scale_pow2(sh);
                                if !v.is_finite()
                                    || (!next[i].is_zero() && (v.is_zero() || v.scale_pow2(-sh) != next[i]))
                                {
                                    return Err(DataUpdateError::ScalingOutOfRange);
                                }
                                v
                            }
                            None => next[i],
                        };
                        let s = shifted * eq.e[i];
                        if !s.is_finite() || (!shifted.is_zero() && s.is_zero()) {
                            return Err(DataUpdateError::ScalingOutOfRange);
                        }
                        next_scaled[i] = s;
                    }
                    i += 1;
                }
            }
            Ok((next, next_scaled))
        } else {
            debug_assert!(!eq.has_row_automorphisms());
            let raw = self
                .data
                .unscaled_b
                .as_deref()
                .expect("unscaled_b retained whenever data updates are allowed");
            let mut next = raw.to_vec();
            let unit = vec![T::one(); raw.len()];
            data.update_vector(&mut next, &unit, None)?;
            validate_and_cap_b(cones, &mut next)?;
            let mut scaled = Vec::with_capacity(next.len());
            for (&src, &ei) in next.iter().zip(eq.e.iter()) {
                let s = src * ei;
                if !s.is_finite() || (!src.is_zero() && s.is_zero()) {
                    return Err(DataUpdateError::ScalingOutOfRange);
                }
                scaled.push(s);
            }
            Ok((next, scaled))
        }
    }

    fn commit_b_update(&mut self, next: Vec<T>, scaled: Vec<T>) {
        if let Some(input) = self.data.boost_input.as_mut() {
            input.b_mut().copy_from_slice(&next);
        }
        if let Some(raw_unscaled) = self.data.unscaled_b.as_mut() {
            *raw_unscaled = next;
        }
        self.data.b = scaled;
        self.data.clear_normb();
        self.step_lhs_kkt_valid = false;
    }

    /// Overwrites the `q` vector data in an existing solver object. No action is taken if the input is empty.
    pub fn update_q<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &mut self,
        data: &Data,
    ) -> Result<(), DataUpdateError> {
        self.check_data_update_allowed()?;
        let (next, scaled) = self.stage_q_update(data)?;
        self.commit_q_update(next, scaled);
        Ok(())
    }

    /// Overwrites the `b` vector data in an existing solver object. No action is taken if the input is empty.
    pub fn update_b<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &mut self,
        data: &Data,
    ) -> Result<(), DataUpdateError> {
        self.check_data_update_allowed()?;
        let (next, scaled) = self.stage_b_update(data)?;
        self.commit_b_update(next, scaled);
        Ok(())
    }

    fn check_data_update_allowed(&self) -> Result<(), DataUpdateError> {
        if self.data.is_presolved() {
            return Err(DataUpdateError::PresolveIsActive);
        }
        if self.data.is_dropped_zeros() {
            return Err(DataUpdateError::DroppedStructuralZeros);
        }
        Ok(())
    }

    /// Returns `true` if problem structure has not been modified by
    /// presolving or zero dropping.
    pub fn is_data_update_allowed(&self) -> bool {
        self.check_data_update_allowed().is_ok()
    }
}

impl<T> VectorProblemDataUpdate<T> for [T]
where
    T: FloatT,
{
    fn update_vector(
        &self,
        v: &mut [T],
        vscale: &[T],
        cscale: Option<T>,
    ) -> Result<(), SparseFormatError> {
        let data = self;
        if data.is_empty() {
            return Ok(());
        }

        if data.len() != v.len() {
            return Err(SparseFormatError::IncompatibleDimension);
        }

        // reapply original equilibration without intermediate overflow/underflow
        if let Some(c) = cscale {
            for ((dst, &src), &s) in v.iter_mut().zip(data.iter()).zip(vscale.iter()) {
                *dst = crate::solver::default::problemdata::mul_scaled_3(src, s, c);
            }
        } else {
            v.copy_from_slice(data);
            v.hadamard(vscale);
        }

        Ok(())
    }
}

impl<T: FloatT> VectorProblemDataUpdate<T> for Vec<T> {
    fn update_vector(
        &self,
        v: &mut [T],
        vscale: &[T],
        cscale: Option<T>,
    ) -> Result<(), SparseFormatError> {
        self.as_slice().update_vector(v, vscale, cscale)
    }
}

impl<T: FloatT> VectorProblemDataUpdate<T> for [T; 0] {
    fn update_vector(
        &self,
        _v: &mut [T],
        _vscale: &[T],
        _cscale: Option<T>,
    ) -> Result<(), SparseFormatError> {
        Ok(())
    }
}

// Can't write a single impl for [T], Vec<T> and [T;0] above because
// bounding by AsRef<[T]> is not specific enough to distinguish it from
// the zip iterator for partial updates implemented next.

impl<'a, T> VectorProblemDataUpdate<T> for Zip<Iter<'a, usize>, Iter<'a, T>>
where
    T: FloatT,
{
    fn update_vector(
        &self,
        v: &mut [T],
        vscale: &[T],
        cscale: Option<T>,
    ) -> Result<(), SparseFormatError> {
        if self.clone().any(|(&idx, _)| idx >= v.len()) {
            return Err(SparseFormatError::IncompatibleDimension);
        }
        for (&idx, &value) in self.clone() {
            if let Some(c) = cscale {
                v[idx] = crate::solver::default::problemdata::mul_scaled_3(value, vscale[idx], c);
            } else {
                v[idx] = value * vscale[idx];
            }
        }
        Ok(())
    }
}

impl<T> VectorProblemDataUpdate<T> for (Vec<usize>, Vec<T>)
where
    T: FloatT,
{
    fn update_vector(
        &self,
        v: &mut [T],
        vscale: &[T],
        cscale: Option<T>,
    ) -> Result<(), SparseFormatError> {
        if self.0.len() != self.1.len() {
            return Err(SparseFormatError::IncompatibleDimension);
        }
        let z = zip(self.0.iter(), self.1.iter());
        z.update_vector(v, vscale, cscale)
    }
}
