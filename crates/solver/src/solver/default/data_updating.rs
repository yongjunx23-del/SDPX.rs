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
    /// Overwrites the `q` vector data in an existing solver object. No action is taken if the input is empty.
    pub fn update_q<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &mut self,
        data: &Data,
    ) -> Result<(), DataUpdateError> {
        self.check_data_update_allowed()?;
        let d = &self.data.equilibration.d;
        let c = self.data.equilibration.c;
        data.update_vector(&mut self.data.q, d, Some(c))?;
        if let Some((jump_q, _, _)) = &mut self.data.jump {
            let ones = vec![T::one(); jump_q.len()];
            data.update_vector(jump_q, &ones, None)?;
        }

        // flush unscaled norm. Will be recalculated during solve
        self.data.clear_normq();

        Ok(())
    }

    /// Overwrites the `b` vector data in an existing solver object. No action is taken if the input is empty.
    pub fn update_b<Data: VectorProblemDataUpdate<T> + ?Sized>(
        &mut self,
        data: &Data,
    ) -> Result<(), DataUpdateError> {
        self.check_data_update_allowed()?;
        let eq = &self.data.equilibration;
        if !eq.has_row_automorphisms() {
            data.update_vector(&mut self.data.b, &eq.e, None)?;
        } else {
            let m = self.data.b.len();
            // Probe touched indices without modifying `self.data.b`: for every scalar
            // `v` (finite, +-inf, or NaN), `v * 0` is either `+-0` or `NaN`, never `1`.
            let zeros = vec![T::zero(); m];
            let mut touched = vec![T::one(); m];
            data.update_vector(&mut touched, &zeros, None)?;
            if touched.iter().any(|&t| !(t == T::one())) {
                let ones = vec![T::one(); m];
                let mut raw = vec![T::zero(); m];
                data.update_vector(&mut raw, &ones, None)?;
                let is_touched = |r: usize| !(touched[r] == T::one());

                let mut special = vec![false; m];
                for boost in &eq.soc3_boosts {
                    let r0 = boost.r0;
                    special[r0] = true;
                    special[r0 + 1] = true;
                    special[r0 + 2] = true;
                    let (t0, t1, t2) = (is_touched(r0), is_touched(r0 + 1), is_touched(r0 + 2));
                    if !(t0 || t1 || t2) {
                        continue;
                    }
                    let local_boost = crate::solver::default::Soc3Boost { r0: 0, ..*boost };
                    let mut blk = if t0 && t1 && t2 {
                        [raw[r0], raw[r0 + 1], raw[r0 + 2]]
                    } else {
                        let mut cur = [
                            self.data.b[r0] * eq.einv[r0],
                            self.data.b[r0 + 1] * eq.einv[r0 + 1],
                            self.data.b[r0 + 2] * eq.einv[r0 + 2],
                        ];
                        local_boost.apply_inverse(&mut cur);
                        if t0 {
                            cur[0] = raw[r0];
                        }
                        if t1 {
                            cur[1] = raw[r0 + 1];
                        }
                        if t2 {
                            cur[2] = raw[r0 + 2];
                        }
                        cur
                    };
                    local_boost.apply_forward(&mut blk);
                    self.data.b[r0] = blk[0] * eq.e[r0];
                    self.data.b[r0 + 1] = blk[1] * eq.e[r0 + 1];
                    self.data.b[r0 + 2] = blk[2] * eq.e[r0 + 2];
                }
                for &(r, sh) in &eq.lin_shifts {
                    special[r] = true;
                    if is_touched(r) {
                        self.data.b[r] = raw[r].scale_pow2(sh) * eq.e[r];
                    }
                }
                for r in 0..m {
                    if !special[r] && is_touched(r) {
                        self.data.b[r] = raw[r] * eq.e[r];
                    }
                }
            }
        }

        // flush unscaled norm. Will be recalculated during solve
        self.data.clear_normb();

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
