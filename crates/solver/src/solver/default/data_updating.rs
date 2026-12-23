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
            || p.A.colptr != d.A.colptr
            || p.A.rowval != d.A.rowval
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
        if op.linear().rowval != d.A.rowval {
            return Ok(false);
        }
        // Validate unscaled coefficient range first (matching cold `new_sampled`),
        // then validate again under the existing equilibration (returning
        // `Ok(false)` if reusing old scaling causes a nonzero weight to underflow
        // to zero or pushes any coefficient out of range).
        op.validated_max_entry()
            .map_err(|e| SolverError::SampledInput(e.to_string()))?;
        let eq = &d.equilibration;
        op.scale(&eq.d, &eq.e);
        let scaled_weight_underflow = op.blocks().iter().zip(&p.sampled).any(|(scaled, raw)| {
            scaled
                .weights
                .iter()
                .zip(&raw.weights)
                .any(|(sw, rw)| !rw.is_zero() && sw.is_zero())
        });
        if scaled_weight_underflow {
            return Ok(false);
        }
        let Ok(peak) = op.validated_max_entry() else {
            return Ok(false);
        };
        let valid = peak.is_finite()
            && p.q
                .iter()
                .zip(&eq.d)
                .all(|(&x, &s)| (x * s * eq.c).is_finite())
            && p.b.iter().zip(&eq.e).all(|(&x, &s)| (x * s).is_finite());
        if !valid {
            return Ok(false);
        }
        let op = Arc::new(op);
        if !self.kktsystem.refresh_sampled(Arc::clone(&op), new_basis) {
            return Ok(false);
        }
        let d = &mut self.data;
        d.A.nzval.copy_from_slice(&op.linear().nzval);
        d.clear_checkpoint_identity();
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

    /// Overwrites the `q` vector data in an existing solver object. No action is taken if the input is empty.
    pub fn update_q<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &mut self,
        data: &Data,
    ) -> Result<(), DataUpdateError> {
        self.check_data_update_allowed()?;
        let d = &self.data.equilibration.d;
        let c = self.data.equilibration.c;
        data.update_vector(&mut self.data.q, d, Some(c))?;
        let unscaled_q = self
            .data
            .boost_input
            .as_mut()
            .map(|raw| &mut raw.q)
            .or_else(|| self.data.jump.as_mut().map(|(q, _, _)| q));
        if let Some(raw) = unscaled_q {
            crate::algebra::scratch::with_scratch(|unit: &mut Vec<T>| {
                unit.clear();
                unit.resize(raw.len(), T::one());
                data.update_vector(raw, unit, None)
            })?;
        }

        // flush unscaled norm. Will be recalculated during solve
        self.data.clear_normq();
        self.step_lhs_kkt_valid = false;

        Ok(())
    }

    /// Overwrites the `b` vector data in an existing solver object. No action is taken if the input is empty.
    pub fn update_b<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &mut self,
        data: &Data,
    ) -> Result<(), DataUpdateError> {
        self.check_data_update_allowed()?;
        let eq = &self.data.equilibration;
        if let Some(input) = self.data.boost_input.as_mut() {
            let raw = &mut input.b;
            // A large Q3 boost can make the inverse unrecoverable at the
            // working precision. Apply the user's update once in original
            // coordinates. Keep every unchanged scaled block bit for bit.
            let b = &mut self.data.b;
            crate::algebra::scratch::with_scratch(|(next, unit): &mut (Vec<T>, Vec<T>)| {
                next.clone_from(raw);
                unit.clear();
                unit.resize(raw.len(), T::one());
                data.update_vector(next, unit, None)?;
                let mut soc = eq.soc3_boosts.iter().peekable();
                let mut lin = eq.lin_shifts.iter().peekable();
                let mut i = 0;
                while i < raw.len() {
                    if let Some(boost) = soc.next_if(|s| s.r0 == i) {
                        let rows = i..i + 3;
                        if raw[rows.clone()] != next[rows.clone()] {
                            b[rows.clone()].copy_from_slice(&next[rows.clone()]);
                            boost.apply_forward(b);
                            b[rows.clone()].hadamard(&eq.e[rows]);
                        }
                        i += 3;
                    } else {
                        let shift = lin.next_if(|&&(r, _)| r == i);
                        if raw[i] != next[i] {
                            b[i] =
                                shift.map_or(next[i], |&(_, sh)| next[i].scale_pow2(sh)) * eq.e[i];
                        }
                        i += 1;
                    }
                }
                std::mem::swap(raw, next);
                Ok::<_, SparseFormatError>(())
            })?;
        } else {
            debug_assert!(!eq.has_row_automorphisms());
            data.update_vector(&mut self.data.b, &eq.e, None)?;
        }

        // flush unscaled norm. Will be recalculated during solve
        self.data.clear_normb();
        self.step_lhs_kkt_valid = false;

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

        v.copy_from_slice(data);

        // reapply original equilibration
        v.hadamard(vscale);

        if let Some(c) = cscale {
            v.scale(c);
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
                v[idx] = value * vscale[idx] * c;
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
