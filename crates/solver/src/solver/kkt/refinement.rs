//! Acceptance policy and shared Krylov primitives for original-operator
//! iterative refinement (stationary IR and restarted GMRES-IR).
use crate::algebra::{FloatT, VectorMath};

/// Acceptance outcome for a stationary iterative-refinement trial step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepOutcome {
    /// Residual improved by at least `stop_ratio`: accept and keep refining.
    AcceptContinue,
    /// Residual improved, but by less than `stop_ratio`: accept and stop.
    AcceptStop,
    /// Residual did not improve: reject candidate and stop.
    Reject,
}

/// Shared stationary-IR acceptance rule used by both direct and condensed KKT solvers.
pub(crate) fn step_outcome<T: FloatT>(previous: T, trial: T, stop_ratio: T) -> StepOutcome {
    let ratio = previous / trial;
    if ratio < stop_ratio {
        if ratio > T::one() {
            StepOutcome::AcceptStop
        } else {
            StepOutcome::Reject
        }
    } else {
        StepOutcome::AcceptContinue
    }
}

/// Upper-Hessenberg QR factor (rotated in place via Givens rotations) for
/// right-preconditioned restarted GMRES-IR.
pub(crate) struct Hessenberg<T> {
    h: Vec<Vec<T>>,
    rot: Vec<(T, T)>,
    g: Vec<T>,
}

impl<T: FloatT> Hessenberg<T> {
    pub(crate) fn new(beta: T) -> Self {
        Self {
            h: Vec::new(),
            rot: Vec::new(),
            g: vec![beta],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.h.len()
    }

    /// Append Hessenberg column `col` (length `self.len() + 2`), apply stored
    /// Givens rotations plus one new rotation to eliminate its subdiagonal,
    /// and return the updated 2-norm residual estimate `|g[j + 1]|`.
    pub(crate) fn push_column(&mut self, mut col: Vec<T>) -> T {
        let j = self.h.len();
        debug_assert_eq!(col.len(), j + 2);
        for (i, &(cs, sn)) in self.rot.iter().enumerate() {
            let (a, b) = (col[i], col[i + 1]);
            col[i] = cs * a + sn * b;
            col[i + 1] = -sn * a + cs * b;
        }
        let (a, b) = (col[j], col[j + 1]);
        let rho = T::sqrt(a * a + b * b);
        let (cs, sn) = if rho == T::zero() {
            (T::one(), T::zero())
        } else {
            (a / rho, b / rho)
        };
        col[j] = rho;
        col[j + 1] = T::zero();
        self.rot.push((cs, sn));
        let gj = self.g[j];
        self.g[j] = cs * gj;
        self.g.push(-sn * gj);
        self.h.push(col);
        T::abs(self.g[j + 1])
    }

    /// Twice-applied Modified Gram–Schmidt orthogonalization of `w` against
    /// `v_basis`, appending the resulting Arnoldi column to `self` and
    /// returning `(h_next, residual_estimate)`.
    pub(crate) fn arnoldi_mgs2_step(&mut self, w: &mut [T], v_basis: &[Vec<T>]) -> (T, T) {
        let j = self.h.len();
        let mut col = vec![T::zero(); j + 2];
        for _ in 0..2 {
            for (i, vi) in v_basis.iter().enumerate() {
                let hij = w.dot(vi);
                col[i] += hij;
                w.axpby(-hij, vi, T::one());
            }
        }
        let hnext = w.norm();
        col[j + 1] = hnext;
        let estimate = self.push_column(col);
        (hnext, estimate)
    }

    /// Back-substitute the upper-triangular system `R y = g[..k]`.
    pub(crate) fn solve(&self) -> Vec<T> {
        let k = self.h.len();
        let mut y = vec![T::zero(); k];
        for i in (0..k).rev() {
            let mut s = self.g[i];
            for l in i + 1..k {
                s -= self.h[l][i] * y[l];
            }
            y[i] = s / self.h[i][i];
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_refinement_acceptance_policy() {
        assert_eq!(step_outcome(1.0_f64, 0.1, 5.0), StepOutcome::AcceptContinue);
        assert_eq!(step_outcome(1.0_f64, 0.2, 5.0), StepOutcome::AcceptContinue);
        assert_eq!(step_outcome(1.0_f64, 0.5, 5.0), StepOutcome::AcceptStop);
        assert_eq!(step_outcome(1.0_f64, 1.0, 5.0), StepOutcome::Reject);
        assert_eq!(step_outcome(1.0_f64, 2.0, 5.0), StepOutcome::Reject);
    }
}
