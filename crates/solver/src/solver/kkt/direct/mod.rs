use crate::{algebra::*, solver::kkt::HasLinearSolverInfo};

mod datamaps;
mod kkt_assembly;
mod mixed_precond;
mod refinement;
mod solver;
use datamaps::*;
pub(super) use kkt_assembly::KktPrimal;
use kkt_assembly::{allocate_kkt_Hsblocks, assemble_kkt_matrix};
pub use solver::*;

pub trait DirectLDLSolver<T: FloatT>: HasLinearSolverInfo {
    /// Packed Schur storage owned by the factor. In this case the leading
    /// CSC block stores only a copy of the diagonal for regularization.
    fn packed_schur_mut(&mut self) -> Option<(&[usize], &mut [T])> {
        None
    }
    fn update_values(&mut self, index: &[usize], values: &[T]);
    /// Synchronize entries at `index` directly from `kkt.nzval` without a
    /// caller-side staging buffer. Backends that read `kkt` at `refactor`
    /// override this as a no-op.
    fn update_from_kkt(&mut self, kkt: &CscMatrix<T>, index: &[usize]) {
        let mut buf = [T::zero(); 256];
        for chunk in index.chunks(buf.len()) {
            for (dst, &pos) in buf[..chunk.len()].iter_mut().zip(chunk) {
                *dst = kkt.nzval[pos];
            }
            self.update_values(chunk, &buf[..chunk.len()]);
        }
    }
    /// Publish a contiguous primal block. Backends that reorder the matrix
    /// can consume the corresponding prefix of their permutation directly.
    fn update_prefix(&mut self, values: &[T]) {
        let mut indices = [0; 256];
        for (chunk, values) in values.chunks(indices.len()).enumerate() {
            let start = chunk * indices.len();
            for (offset, index) in indices[..values.len()].iter_mut().enumerate() {
                *index = start + offset;
            }
            self.update_values(&indices[..values.len()], values);
        }
    }
    fn scale_values(&mut self, index: &[usize], scale: T);
    fn solve(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T]);
    /// Column-major RHS panel, sharing the current factors. Backends may fuse
    /// traversal; the portable implementation preserves each scalar solve.
    fn solve_many(&mut self, kkt: &CscMatrix<T>, x: &mut [T], b: &mut [T], ncols: usize) {
        assert_eq!(x.len(), kkt.n * ncols);
        assert_eq!(b.len(), x.len());
        if ncols == 0 || kkt.n == 0 {
            return;
        }
        for (x, b) in x.chunks_mut(kkt.n).zip(b.chunks_mut(kkt.n)) {
            self.solve(kkt, x, b);
        }
    }
    /// Optional structure-aware residual `rhs - K*point` against the complete
    /// unshifted KKT (`rhs = None` means zero RHS).
    fn residual(
        &self,
        _kkt: &CscMatrix<T>,
        _out: &mut [T],
        _rhs: Option<&[T]>,
        _point: &[T],
    ) -> Option<T> {
        None
    }
    /// The structured factor costs less than preparing a generic
    /// preconditioner. Keep full working-precision refinement active.
    fn prefer_direct_factor(&self) -> bool {
        false
    }

    fn refactor(&mut self, kkt: &CscMatrix<T>) -> bool;
    /// A factor-only perturbation must never bypass the original-system test.
    fn requires_residual_check(&self) -> bool {
        false
    }
    /// Share the solver thread pool with factorisation/solve kernels that
    /// support it.  Solvers without a parallel path ignore the pool.
    fn set_pool(&mut self, _pool: Option<std::sync::Arc<rayon::ThreadPool>>) {}

    /// Share the factorization over the ranks of `world` where the backend
    /// supports it; every rank must make the same call.
    fn set_world(&mut self, _world: crate::MpiContext) {}
}
