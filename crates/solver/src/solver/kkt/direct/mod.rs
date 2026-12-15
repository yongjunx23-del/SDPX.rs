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
    fn refactor(&mut self, kkt: &CscMatrix<T>) -> bool;
    /// Share the solver thread pool with factorisation/solve kernels that
    /// support it.  Solvers without a parallel path ignore the pool.
    fn set_pool(&mut self, _pool: Option<std::sync::Arc<rayon::ThreadPool>>) {}

    /// Share the factorization over the ranks of `world` where the backend
    /// supports it; every rank must make the same call.
    fn set_world(&mut self, _world: crate::MpiContext) {}

    /// Prepare persistent GPU DenseBlock handle for direct VRAM Schur accumulation (`f64` only).
    #[cfg(feature = "cuda")]
    fn gpu_db_prepare_schur(&mut self, _n: usize) -> Option<&mut sdpx_cuda::GpuDenseBlock> {
        None
    }

    /// Mark that GPU DenseBlock `d_L` holds the assembled unshifted upper Schur matrix with
    /// diagonal `base_diag`.
    #[cfg(feature = "cuda")]
    fn gpu_db_mark_preloaded(&mut self, _base_diag: Vec<f64>) {}

    /// Ensure `kkt.nzval` reflects the full unshifted leading block if it was assembled
    /// directly in GPU VRAM (called lazily only by GMRES rounding-floor fallback).
    #[cfg(feature = "cuda")]
    fn ensure_kkt_synced(&self, _kkt: &mut CscMatrix<T>) {}
}
