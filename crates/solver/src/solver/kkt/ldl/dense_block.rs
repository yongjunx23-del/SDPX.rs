//! Dense quasi-definite block elimination using the configured BLAS/LAPACK.
//! K = [H B; B' -C], H = L L', Y = L^-1 B, S = C + Y'Y.
use crate::algebra::{CscMatrix, VectorMath};
use crate::solver::{
    core::CoreSettings,
    kkt::{
        direct::{BoxedDirectLDLSolver, DirectLDLSolver},
        HasLinearSolverInfo, LinearSolverInfo,
    },
};
use rayon::prelude::*;
use std::sync::Arc;

pub(in crate::solver::kkt) type UpperTiles = Vec<Vec<Vec<f64>>>;

pub(super) struct DenseBlockSolver {
    nnz: usize,
    signs: Vec<i8>,
    settings: CoreSettings<f64>,
    n: usize,
    m: usize,
    h: Vec<f64>,
    // Keep large packed primal factors in their native Cholesky tiles.
    h_tiles: Option<UpperTiles>,
    world: Option<crate::mpi::World>,
    y: Vec<f64>,
    s: Vec<f64>,
    fallback: Option<BoxedDirectLDLSolver<f64>>,
    use_dense: bool,
    retry_shift: f64,
    packed_leading: bool,
    // Typical packed columns have row indices 0..=j. The equality-only
    // condensed path needs neither these indices nor a second value copy.
    schur: Option<(Vec<usize>, Vec<f64>)>,
    large: bool,
    spread_done: bool,
    pool: Option<Arc<rayon::ThreadPool>>,
    // Pooled factorization tiles, kept across refactors (fully overwritten).
    tiles: UpperTiles,
    // Reusable scratch for `solve_many` (n * ncols and m * ncols).
    many_u: Vec<f64>,
    many_v: Vec<f64>,
}

impl DenseBlockSolver {
    /// Look up the leading dimension without allocating H, Y, S or a pool.
    /// A cheaper multi-leaf arrow can still win after this test.
    pub(super) fn eligible(
        k: &CscMatrix<f64>,
        signs: &[i8],
        settings: &CoreSettings<f64>,
        amd: &mut Option<super::AmdOrdering>,
    ) -> Option<usize> {
        debug_assert!(k.m == k.n && signs.len() == k.n);
        let n = signs.iter().take_while(|&&s| s == 1).count();
        let m = k.n - n;
        if n < 128 || k.n > i32::MAX as usize || signs[n..].iter().any(|&s| s != -1) {
            return None;
        }
        let large = large_factor(n, m);
        if large {
            if k.colptr[n] != n * (n + 1) / 2
                || !packed_fits(n, m, k.nzval.len(), settings.max_threads as usize, false)
            {
                return None;
            }
        }
        // Structural admission only: the values are populated after
        // construction, and a failed dense factorization falls back to the
        // sparse solver, so over-admission costs memory, not correctness.
        // Dense block elimination wins when the matrix is mostly dense
        // (scalar sparse elimination pays index overhead on every entry) or
        // the tail is small and the leading block is dense (classic QP form).
        let leading_fill = k.colptr[n] as f64 / ((n * (n + 1) / 2) as f64);
        let total_fill = k.colptr[k.n] as f64 / ((k.n as f64) * (k.n as f64 + 1.) / 2.);
        if !(total_fill >= 0.4 || (m <= 256 && m <= n / 4 && leading_fill >= 0.8))
            && !super::dense_factor(k, settings, amd, false)
        {
            return None;
        }
        Some(n)
    }

    pub(super) fn new(
        k: &CscMatrix<f64>,
        signs: &[i8],
        settings: &CoreSettings<f64>,
        n: usize,
    ) -> Self {
        Self::from_upper(k, signs, settings, n, false)
    }

    /// Only bypass the ordinary CSC selection for the same leading clique
    /// that already rules out flipping into an arrow. Its tail is diagonal.
    pub(super) fn implicit_fits(n: usize, m: usize, nnz_a: usize, workers: usize) -> bool {
        n + m <= i32::MAX as usize
            && large_factor(n, m)
            && 5 * (n as u128).pow(3) >= 3 * ((n + m) as u128).pow(3)
            && packed_fits(n, m, n * (n + 1) / 2 + nnz_a + m, workers, true)
    }

    pub(super) fn from_upper(
        k: &CscMatrix<f64>,
        signs: &[i8],
        settings: &CoreSettings<f64>,
        n: usize,
        implicit: bool,
    ) -> Self {
        let m = k.n - n;
        let len = n * (n + 1) / 2;
        let packed_leading = implicit || k.colptr[n] == len;
        let nnz = if implicit { len + k.nnz() - n } else { k.nnz() };
        let large = implicit || large_factor(n, m);
        // Start the blocked kernels' worker before the solve, so receipts
        // see a multi-threaded process from its first phase.
        serial_pool();
        let compact = large && n >= m && packed_leading;
        Self {
            nnz,
            signs: signs.to_vec(),
            settings: settings.clone(),
            n,
            m,
            h: if compact { Vec::new() } else { vec![0.; n * n] },
            h_tiles: compact.then(Vec::new),
            world: None,
            y: vec![0.; n * m],
            s: vec![0.; m * m],
            fallback: None,
            use_dense: false,
            retry_shift: 0.,
            packed_leading,
            schur: implicit.then(|| {
                let ptr = (0..=n).map(|j| j * (j + 1) / 2).collect();
                (ptr, vec![0.; len])
            }),
            large,
            spread_done: false,
            pool: None,
            tiles: Vec::new(),
            many_u: Vec::new(),
            many_v: Vec::new(),
        }
    }

    fn factor_dense(&mut self, k: &CscMatrix<f64>, extra_reg: f64) -> bool {
        let (n, m) = (self.n, self.m);
        // Every blocked kernel runs the same tiles whatever the worker count
        // (a single-worker pool when there is no pool), so the factor does
        // not depend on the number of threads.
        let pool = self
            .pool
            .as_deref()
            .filter(|pool| pool.current_num_threads() > 1);
        let blocked = pool.unwrap_or(serial_pool());
        let packed = self.packed_leading;
        let primal = |(j, col): (usize, &mut [f64])| {
            let col = &mut col[..=j];
            let span = k.colptr[j]..k.colptr[j + 1];
            if packed {
                col.copy_from_slice(&k.nzval[span]);
            } else {
                col.fill(0.);
                for p in span {
                    col[k.rowval[p]] = k.nzval[p];
                }
            }
            if extra_reg != 0. {
                col[j] += extra_reg;
            }
            col.iter().all(|x| x.is_finite())
        };
        let border = |(j, (y, s)): (usize, (&mut [f64], &mut [f64]))| {
            y.fill(0.);
            s[..=j].fill(0.);
            for p in k.colptr[n + j]..k.colptr[n + j + 1] {
                let i = k.rowval[p];
                let v = k.nzval[p];
                if !v.is_finite() {
                    return false;
                }
                if i < n {
                    y[i] = v
                } else {
                    s[i - n] = -v
                }
            }
            // S starts at -K22, so both Cholesky factors get a positive shift.
            if extra_reg != 0. {
                s[j] += extra_reg;
            }
            s[j].is_finite()
        };
        let filled = blocked.install(|| {
            self.h.par_chunks_mut(n).enumerate().all(primal)
                && (m == 0
                    || self
                        .y
                        .par_chunks_mut(n)
                        .zip(self.s.par_chunks_mut(m))
                        .enumerate()
                        .all(border))
        });
        if !self.world.map_or(filled, |w| w.all_true(filled)) {
            return false;
        }
        let rule = self.pivot_rule();
        let timer = crate::receipt::start();
        if let Some(tiles) = &mut self.h_tiles {
            let tile = tile_size(n);
            let (values, diagonal) = match &self.schur {
                Some((_, values)) => (&values[..], Some(&k.nzval[..n])),
                None => (&k.nzval[..k.colptr[n]], None),
            };
            pack_shifted_upper(values, n, tile, blocked, tiles, diagonal, extra_reg);
            crate::receipt::finish("dense.pack", timer);
            let diag_time = crate::receipt::start();
            if !cholesky_tiles(n, tile, blocked, tiles, rule, self.world) {
                return false;
            }
            crate::receipt::finish("dense.cholesky", diag_time);
            let eps = rule.map_or(0., |(eps, _)| eps);
            let valid = blocked.install(|| {
                tiles.par_iter().enumerate().all(|(j, column)| {
                    let w = tile.min(n - j * tile);
                    (0..w).all(|i| {
                        let d = column[j][i * (w + 1)];
                        d > 0. && (rule.is_none() || d * d > eps)
                    }) && column.iter().flatten().all(|v| v.is_finite())
                })
            });
            if !self.world.map_or(valid, |w| w.all_true(valid)) {
                return false;
            }
        } else if !factor_block(&mut self.h, n, blocked, &mut self.tiles, rule)
            || !self.valid_factor(&self.h, n)
        {
            return false;
        }
        if m == 0 {
            return true;
        }
        let timer = crate::receipt::start();
        // Columns of Y are independent right-hand sides, solved in fixed
        // tile-column chunks (split across the pool when there is one).
        let h = &self.h;
        let tile_m = tile_size(m);
        let trsm = |y: &mut [f64]| unsafe {
            blas::dtrsm(
                b'L',
                b'U',
                b'T',
                b'N',
                n as i32,
                (y.len() / n) as i32,
                1.,
                h,
                n as i32,
                y,
                n as i32,
            );
        };
        if let Some(tiles) = &self.h_tiles {
            if let Some(w) = self.world.filter(|w| m / RHS_PANEL >= w.size()) {
                // Preserve each BLAS call's full panel shape, even when a
                // short final panel would otherwise become a vector solve.
                let mut ranges = crate::mpi::ranges(m / RHS_PANEL, w.size());
                for (offset, len) in &mut ranges {
                    *offset *= n * RHS_PANEL;
                    *len *= n * RHS_PANEL;
                }
                ranges.last_mut().unwrap().1 += (m % RHS_PANEL) * n;
                let (first, count) = ranges[w.rank()];
                let own = first..first + count;
                solve_border_rows(tiles, n, &mut self.y[own.clone()], blocked);
                w.gather_subslice(&mut self.y, own, &ranges);
            } else {
                solve_border_rows(tiles, n, &mut self.y, blocked);
            }
        } else {
            match pool {
                Some(pool) => pool.install(|| self.y.par_chunks_mut(tile_m * n).for_each(trsm)),
                None => self.y.chunks_mut(tile_m * n).for_each(trsm),
            }
        }
        crate::receipt::finish("dense.border_y", timer);
        let timer = crate::receipt::start();
        // S += Y'Y: 2D tile x tile upper blocks are independent and balanced.
        if m >= 2 * tile_m {
            let p = m.div_ceil(tile_m);
            let size = |b: usize| tile_m.min(m - b * tile_m);
            let y = &self.y;
            pack_upper_tiles(&self.s, m, tile_m, blocked, &mut self.tiles);
            {
                let mut tile_jobs: Vec<(usize, usize, &mut Vec<f64>)> =
                    Vec::with_capacity(p * (p + 1) / 2);
                for (b, column) in self.tiles[..p].iter_mut().enumerate() {
                    for (a, tile) in column.iter_mut().enumerate() {
                        tile_jobs.push((a, b, tile));
                    }
                }
                let eval_tile = |(a, b, tile): &mut (usize, usize, &mut Vec<f64>)| {
                    let (a, b) = (*a, *b);
                    let (r0, ra) = (a * tile_m, size(a));
                    let (c0, cb) = (b * tile_m, size(b));
                    if a == b {
                        tile_syrk(cb, n, &y[c0 * n..], n, tile, ra);
                    } else {
                        tile_gemm(ra, cb, n, &y[r0 * n..], n, &y[c0 * n..], n, tile, ra);
                    }
                };
                match pool {
                    Some(pool) => pool.install(|| tile_jobs.par_iter_mut().for_each(eval_tile)),
                    None => tile_jobs.iter_mut().for_each(eval_tile),
                }
            }
            if !tiled_potrf_from_tiles(&mut self.s, m, tile_m, blocked, &mut self.tiles, rule) {
                return false;
            }
        } else {
            unsafe {
                blas::dsyrk(
                    b'U',
                    b'T',
                    m as i32,
                    n as i32,
                    1.,
                    &self.y,
                    n as i32,
                    1.,
                    &mut self.s,
                    m as i32,
                );
            }
            if !factor_block(&mut self.s, m, blocked, &mut self.tiles, rule) {
                return false;
            }
        }
        crate::receipt::finish("dense.border_s", timer);
        let y_ok = match pool {
            Some(pool) => pool.install(|| {
                self.y
                    .par_chunks(tile_m * n)
                    .all(|chunk| chunk.iter().all(|v| v.is_finite()))
            }),
            None => self.y.iter().all(|v| v.is_finite()),
        };
        y_ok && self.valid_factor(&self.s, m)
    }

    /// `(eps, delta)` of the dynamic pivot rule, when enabled: a Cholesky
    /// pivot at or below `eps` is replaced by `delta`, as in the sparse LDL.
    fn pivot_rule(&self) -> Option<(f64, f64)> {
        self.settings.dynamic_regularization_enable.then_some((
            self.settings.dynamic_regularization_eps,
            self.settings.dynamic_regularization_delta,
        ))
    }

    fn valid_factor(&self, a: &[f64], n: usize) -> bool {
        let dyn_en = self.settings.dynamic_regularization_enable;
        let dyn_eps = self.settings.dynamic_regularization_eps;
        let diag_ok = (0..n).all(|i| {
            let d = a[i + i * n];
            d > 0. && (!dyn_en || d * d > dyn_eps)
        });
        if !diag_ok {
            return false;
        }
        // Only the upper triangle of `a` holds the Cholesky factor; avoid
        // scanning the untouched lower half.
        let tile = tile_size(n);
        let check_col = |(j, col): (usize, &[f64])| col[..=j].iter().all(|v| v.is_finite());
        match self
            .pool
            .as_deref()
            .filter(|p| p.current_num_threads() > 1 && n >= 2 * tile)
        {
            Some(pool) => pool.install(|| a.par_chunks(n).enumerate().all(check_col)),
            None => a.chunks(n).enumerate().all(check_col),
        }
    }

    // The shift belongs to this factor only. Each attempt rebuilds H, Y and
    // S from the same CSC; refinement must certify the unshifted equations.
    fn retry_dense(&mut self, k: &CscMatrix<f64>) -> bool {
        let cfg = &self.settings;
        if !cfg.iterative_refinement_enable
            || cfg.iterative_refinement_max_iter == 0
            || !(cfg.static_regularization_enable || cfg.dynamic_regularization_enable)
        {
            return false;
        }
        let finite = k.nzval.iter().all(|v| v.is_finite())
            && self
                .schur
                .as_ref()
                .is_none_or(|(_, a)| a.iter().all(|v| v.is_finite()));
        if !self.world.map_or(finite, |w| w.all_true(finite)) {
            return false;
        }
        // Sorted upper CSC, with a possibly implicit zero diagonal.
        let mut scale = 0_f64;
        for j in 0..k.n {
            let end = k.colptr[j + 1];
            if end > k.colptr[j] && k.rowval[end - 1] == j {
                scale = scale.max(k.nzval[end - 1].abs());
            }
        }
        let cap = 1e-5 * scale;
        let mut shift = (10. * cfg.static_regularization_constant.max(1e-8))
            .max(64. * f64::EPSILON * scale)
            .min(cap);
        for _ in 0..3 {
            if shift == 0. {
                break;
            }
            if self.factor_dense(k, shift) {
                self.retry_shift = shift;
                return true;
            }
            if shift == cap {
                break;
            }
            shift = (10. * shift).min(cap);
        }
        false
    }

    /// QDLDL needs explicit indices only if all dense attempts failed.
    /// Borrow the packed numeric allocation and restore the unshifted
    /// diagonal afterwards. The sparse factor owns its permuted entries.
    fn factor_fallback(&mut self, k: &CscMatrix<f64>) -> bool {
        let Some((mut ptr, mut values)) = self.schur.take() else {
            return self.factor_csc(k);
        };
        let n = self.n;
        let len = ptr[n];
        let mut rows = Vec::with_capacity(self.nnz);
        let mut diag = Vec::with_capacity(n);
        for j in 0..n {
            rows.extend(0..=j);
            diag.push(std::mem::replace(&mut values[ptr[j + 1] - 1], k.nzval[j]));
        }
        let tail = k.colptr[n];
        ptr.extend(k.colptr[n + 1..].iter().map(|&p| len + (p - tail)));
        rows.extend_from_slice(&k.rowval[tail..]);
        values.reserve_exact(k.nzval.len() - tail);
        values.extend_from_slice(&k.nzval[tail..]);
        let mut full = CscMatrix::new(k.n, k.n, ptr, rows, values);
        let ok = self.factor_csc(&full);
        full.colptr.truncate(n + 1);
        full.nzval.truncate(len);
        for (d, &end) in diag.into_iter().zip(&full.colptr[1..]) {
            full.nzval[end - 1] = d;
        }
        self.schur = Some((full.colptr, full.nzval));
        ok
    }

    fn factor_csc(&mut self, k: &CscMatrix<f64>) -> bool {
        if self.fallback.is_none() {
            let solver: BoxedDirectLDLSolver<f64> = Box::new(
                super::qdldl::QDLDLDirectLDLSolver::new(k, &self.signs, &self.settings, None),
            );
            self.fallback = Some(solver);
        }
        let solver = self.fallback.as_mut().unwrap();
        solver.set_pool(self.pool.clone());
        // Fallback can be dormant across many dense updates. Synchronize all
        // current values, including the caller's temporary static shift.
        solver.update_prefix(&k.nzval);
        solver.refactor(k)
    }
}

#[cfg(test)]
const TILE: usize = 64;
// Retain parallel factorization. Use the one-worker kernels for small
// single/paired solves, Y products and packed residuals at all worker counts.
const SERIAL_RHS_MAX: usize = 1024;

/// Tile width of the pooled Cholesky. Depends only on `n` (never on worker
/// count), and every tile operation is one BLAS call, so factors are bitwise
/// identical at every thread count while smaller blocks (n = 128..1023) expose
/// 4× as many tiles for 16-core parallelism.
#[inline]
pub(in crate::solver::kkt) fn tile_size(n: usize) -> usize {
    match n {
        0..1024 => 64,
        1024..16384 => 128,
        _ => 384,
    }
}

/// Test the padded, dense storage plan before counting any Schur pairs.
/// The caller supplies an upper bound on nonzeros of the retained rows.
pub(in crate::solver::kkt) fn may_pack_primal(
    n: usize,
    m: usize,
    retained_nnz: usize,
    workers: usize,
) -> bool {
    if n < 128 || m > n / 4 {
        return false;
    }
    if !large_factor(n, m) {
        return m <= 256;
    }
    let nnz = n * (n + 1) / 2 + retained_nnz + m * (m + 1) / 2;
    packed_fits(n, m, nnz, workers, false)
}

/// Account for both the packed CSC and live factor workspace. A compact
/// factor needs no n-by-n staging matrix, only its upper tiles (including
/// each padded diagonal), the border, and the smaller Schur workspace.
fn packed_fits(n: usize, m: usize, nnz: usize, workers: usize, implicit: bool) -> bool {
    if super::factor_workers(workers) < 2 {
        return false;
    }
    let h = n as u128;
    let s = m as u128;
    let tile = tile_size(n.max(m)) as u128;
    let factors = if n >= m {
        h * (h + tile) / 2 + h * s + s * s + s * (s + tile) / 2 + h * s.min(BORDER_STRIPE as u128)
    } else {
        h * h + h * s + s * s + s * (s + tile) / 2
    };
    let mut bytes = nnz as u128 * std::mem::size_of::<(usize, f64)>() as u128 + 8 * factors;
    if implicit {
        // One numeric triangle plus a separate diagonal in the border CSC.
        bytes -= h * (h + 1) / 2 * std::mem::size_of::<usize>() as u128;
        bytes += h * std::mem::size_of::<(usize, f64)>() as u128;
    }
    super::super::condensed::effective_memory_bytes()
        .is_some_and(|limit| 8 * bytes <= 7 * limit as u128 && 5 * 8 * factors <= 3 * limit as u128)
}

fn large_factor(n: usize, m: usize) -> bool {
    let (n, m) = (n as u128, m as u128);
    n * n + n * m + m * m > 256 * 1024 * 1024
}

/// Cholesky of the upper triangle of `a` (n x n): tiled on `pool` from
/// `2 * tile_size(n)`, where the tile boundaries alone fix the arithmetic, so
/// any worker count gives the same factor; LAPACK below that. A pivot rejected
/// by LAPACK reruns tiled with the dynamic pivot rule.
fn factor_block(
    a: &mut [f64],
    n: usize,
    pool: &rayon::ThreadPool,
    tiles: &mut Vec<Vec<Vec<f64>>>,
    rule: Option<(f64, f64)>,
) -> bool {
    let tile = tile_size(n);
    if n >= 2 * tile {
        return tiled_potrf(a, n, tile, pool, tiles, rule);
    }
    if let Some(rule) = rule {
        return crate::algebra::scratch::with_scratch(|saved: &mut Vec<f64>| {
            saved.clear();
            saved.extend_from_slice(a);
            let mut info = 0;
            unsafe { lapack::dpotrf(b'U', n as i32, a, n as i32, &mut info) };
            let rejected = info != 0
                || !(0..n).all(|j| a[j * n..j * n + j + 1].iter().all(|v| v.is_finite()))
                || (0..n).any(|i| a[i + i * n] * a[i + i * n] <= rule.0);
            if rejected {
                a.copy_from_slice(saved);
                tiled_potrf(a, n, tile, serial_pool(), tiles, Some(rule))
            } else {
                true
            }
        });
    }
    let mut info = 0;
    unsafe { lapack::dpotrf(b'U', n as i32, a, n as i32, &mut info) };
    info == 0
}

/// Single-worker pool for the blocked kernels when no pool is set.
fn serial_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("serial pool")
    })
}

/// Unblocked upper Cholesky of the `n x n` leading part of `a` (leading
/// dimension `lda`) with the dynamic pivot rule: a pivot at or below `eps`
/// becomes `delta` when it is within rounding of zero relative to the
/// unfactored diagonal `diag`. A clearly negative pivot (indefinite block)
/// or a non-finite one fails this attempt.
fn potrf_dynamic(
    a: &mut [f64],
    n: usize,
    lda: usize,
    (eps, delta): (f64, f64),
    diag: &[f64],
) -> bool {
    for k in 0..n {
        let mut d = a[k + k * lda];
        if !d.is_finite() {
            return false;
        }
        if d <= eps {
            if d < -64. * f64::EPSILON * (n as f64) * diag[k].abs() {
                return false;
            }
            d = delta;
        }
        let r = d.sqrt();
        a[k + k * lda] = r;
        for j in k + 1..n {
            a[k + j * lda] /= r;
        }
        for j in k + 1..n {
            let akj = a[k + j * lda];
            for i in k + 1..=j {
                a[i + j * lda] -= a[k + i * lda] * akj;
            }
        }
    }
    true
}

/// Factor one diagonal tile: LAPACK, then the dynamic rule on a rejected
/// pivot. Without the rule a failed or nonpositive pivot fails the tile.
fn potrf_tile(
    t: &mut [f64],
    n: usize,
    rule: Option<(f64, f64)>,
    diag: &[f64],
    saved: &mut Vec<f64>,
) -> bool {
    if rule.is_some() {
        saved.clear();
        saved.extend_from_slice(t);
    }
    let mut info = 0;
    unsafe { lapack::dpotrf(b'U', n as i32, t, n as i32, &mut info) };
    let Some((eps, delta)) = rule else {
        return info == 0;
    };
    if info == 0 && (0..n).all(|i| t[i + i * n] * t[i + i * n] > eps) {
        return true;
    }
    t.copy_from_slice(saved);
    potrf_dynamic(t, n, n, (eps, delta), diag)
}

/// `C(m x n) -= A' B` with `A` (k x m) and `B` (k x n) column-major.
#[allow(clippy::too_many_arguments)]
fn tile_gemm_sub(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    tile_product(m, n, k, a, lda, b, ldb, c, ldc, -1.)
}

/// `C(m x n) += A' B` (border update `S += Y'Y`, off-diagonal part).
#[allow(clippy::too_many_arguments)]
fn tile_gemm(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    tile_product(m, n, k, a, lda, b, ldb, c, ldc, 1.)
}

/// Upper `C(n x n) += A' A` with `A` (k x n).
fn tile_syrk(n: usize, k: usize, a: &[f64], lda: usize, c: &mut [f64], ldc: usize) {
    if n == 0 || k == 0 {
        return;
    }
    unsafe {
        blas::dsyrk(
            b'U', b'T', n as i32, k as i32, 1., a, lda as i32, 1., c, ldc as i32,
        )
    };
}

/// Tile products through the linked BLAS. faer tile products (tried for
/// OpenBLAS contention at 64 workers) changed the rounding enough that the
/// medium Float64 SDP stalled at `AlmostSolved`/28 instead of `Solved`/21;
/// with BLAS the tiled factor matches LAPACK's `dpotrf` result.
#[allow(clippy::too_many_arguments)]
fn tile_product(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    alpha: f64,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    assert!((k - 1) + (m - 1) * lda < a.len() && (k - 1) + (n - 1) * ldb < b.len());
    assert!((m - 1) + (n - 1) * ldc < c.len());
    unsafe {
        blas::dgemm(
            b'T', b'N', m as i32, n as i32, k as i32, alpha, a, lda as i32, b, ldb as i32, 1., c,
            ldc as i32,
        );
    }
}

/// Pack the upper triangle of column-major `a` (`n × n`) into `tiles[j][i]`
/// (`i <= j`, leading dimension `size(i)`), reusing existing tile allocations.
fn pack_upper_tiles(
    a: &[f64],
    n: usize,
    tile: usize,
    pool: &rayon::ThreadPool,
    tiles: &mut Vec<Vec<Vec<f64>>>,
) {
    pack_shifted_upper(a, n, tile, pool, tiles, None, 0.);
}

// With a packed source, copy only the stored half of each diagonal tile.
// An attempted shift is applied to the tiles, never to the input matrix.
fn pack_shifted_upper(
    a: &[f64],
    n: usize,
    tile: usize,
    pool: &rayon::ThreadPool,
    tiles: &mut UpperTiles,
    diagonal: Option<&[f64]>,
    shift: f64,
) {
    let packed = a.len() == n * (n + 1) / 2;
    let p = n.div_ceil(tile);
    let size = |b: usize| tile.min(n - b * tile);
    if tiles.len() < p {
        tiles.resize_with(p, Vec::new);
    }
    let tiles = &mut tiles[..p];
    pool.install(|| {
        tiles.par_iter_mut().enumerate().for_each(|(j, column)| {
            column.resize_with(j + 1, Vec::new);
            for (i, t) in column.iter_mut().enumerate() {
                let (ri, cj) = (size(i), size(j));
                t.resize(ri * cj, 0.);
                for c in 0..cj {
                    let col = j * tile + c;
                    let start = if packed { col * (col + 1) / 2 } else { col * n };
                    let src = start + i * tile;
                    let count = if packed && i == j { c + 1 } else { ri };
                    let dst = &mut t[c * ri..][..ri];
                    dst[..count].copy_from_slice(&a[src..src + count]);
                    if i == j && packed {
                        dst[count..].fill(0.);
                        if let Some(d) = diagonal {
                            dst[c] = d[col];
                        }
                        dst[c] += shift;
                    }
                }
            }
        })
    });
}

/// Right-looking tiled Cholesky `A = U'U` of the upper triangle of the
/// column-major `a` (n x n), run on `pool`. Tiles are packed into separate
/// buffers so lanes borrow disjoint storage. Returns false on a failed pivot.
fn tiled_potrf(
    a: &mut [f64],
    n: usize,
    tile: usize,
    pool: &rayon::ThreadPool,
    tiles: &mut Vec<Vec<Vec<f64>>>,
    rule: Option<(f64, f64)>,
) -> bool {
    pack_upper_tiles(a, n, tile, pool, tiles);
    tiled_potrf_from_tiles(a, n, tile, pool, tiles, rule)
}

/// [`tiled_potrf`] operating on `tiles` already populated by [`pack_upper_tiles`]
/// (or by an in-tile Schur update), unpacking the upper factor back into `a`.
fn tiled_potrf_from_tiles(
    a: &mut [f64],
    n: usize,
    tile: usize,
    pool: &rayon::ThreadPool,
    tiles: &mut Vec<Vec<Vec<f64>>>,
    rule: Option<(f64, f64)>,
) -> bool {
    let p = n.div_ceil(tile);
    let size = |b: usize| tile.min(n - b * tile);
    let tiles = &mut tiles[..p];
    if !cholesky_tiles(n, tile, pool, tiles, rule, None) {
        return false;
    }
    pool.install(|| {
        a.par_chunks_mut(tile * n)
            .zip(tiles.par_iter())
            .enumerate()
            .for_each(|(j, (slab, column))| {
                for (i, t) in column.iter().enumerate() {
                    let (ri, cj) = (size(i), size(j));
                    for c in 0..cj {
                        let dst = c * n + i * tile;
                        slab[dst..dst + ri].copy_from_slice(&t[c * ri..][..ri]);
                    }
                }
            })
    });
    true
}

pub(in crate::solver::kkt) fn cholesky_tiles(
    n: usize,
    tile: usize,
    pool: &rayon::ThreadPool,
    tiles: &mut [Vec<Vec<f64>>],
    rule: Option<(f64, f64)>,
    world: Option<crate::mpi::World>,
) -> bool {
    let p = n.div_ceil(tile);
    let size = |b: usize| tile.min(n - b * tile);
    let mut diag = Vec::with_capacity(n);
    for k in 0..p {
        let kk = size(k);
        let t = &tiles[k][k];
        for i in 0..kk {
            diag.push(t[i + i * kk]);
        }
    }
    let mut saved = if rule.is_some() {
        Vec::with_capacity(tile * tile)
    } else {
        Vec::new()
    };
    // A tile stays on one rank throughout its updates. Every diagonal is
    // replicated, with the same SYRK and pivot order as the local factor.
    let mut exchange = Vec::new();
    let (rank, ranks) = world.map_or((0, 1), |w| (w.rank(), w.size()));
    // Splitting off the next row adds a second trip through the pool.
    // Overlap only when the opening panel has a column per MPI worker.
    // A single decision per factor pairs each deferred update with its
    // completion, even when the last panel is narrower than a full tile.
    let overlap = ranks > 1 && p > ranks.saturating_mul(pool.current_num_threads());
    let mut factor = || {
        for k in 0..p {
            let kk = size(k) as i32;
            let good = potrf_tile(
                &mut tiles[k][k],
                kk as usize,
                rule,
                &diag[k * tile..],
                &mut saved,
            );
            if !world.map_or(good, |w| w.all_true(good)) {
                return false;
            }
            // Panel row k: U_kk' X = A_kj for every later block column.
            let (done, rest) = tiles.split_at_mut(k + 1);
            let diag = &done[k][k];
            pool.install(|| {
                rest.par_iter_mut().enumerate().for_each(|(r, column)| {
                    if ranks > 1 && (2 * k + 1 + r) % ranks != rank {
                        return;
                    }
                    let cj = size(k + 1 + r) as i32;
                    unsafe {
                        blas::dtrsm(
                            b'L',
                            b'U',
                            b'T',
                            b'N',
                            kk,
                            cj,
                            1.,
                            diag,
                            kk,
                            &mut column[k],
                            kk,
                        )
                    };
                })
            });
            // Trailing update A_ij -= A_ki' A_kj, k < i <= j.
            let mut panel: Vec<Vec<f64>> =
                rest.iter_mut().map(|c| std::mem::take(&mut c[k])).collect();
            let update = |rest: &mut [Vec<Vec<f64>>], panel: &[Vec<f64>], rows: usize| {
                rest.par_iter_mut().enumerate().for_each(|(r, column)| {
                    let j = k + 1 + r;
                    let cj = size(j) as i32;
                    let akj = &panel[r];
                    column[k + 1..=(k + rows).min(j)]
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(s, tile)| {
                            let i = k + 1 + s;
                            let ri = size(i) as i32;
                            if i == j {
                                unsafe {
                                    blas::dsyrk(b'U', b'T', cj, kk, -1., akj, kk, 1., tile, cj)
                                };
                            } else if ranks == 1 || (i + j) % ranks == rank {
                                let (ri, cj, kk) = (ri as usize, cj as usize, kk as usize);
                                tile_gemm_sub(ri, cj, kk, &panel[s], kk, akj, kk, tile, ri);
                            }
                        });
                });
            };
            if let Some(w) = world.filter(|_| !panel.is_empty()) {
                // While MPI exchanges panel k, finish the previous pivot's
                // updates strictly below row k. Only row k+1 must consume the
                // new panel before the next pivot. Every tile still sees all
                // updates in increasing pivot order.
                let mut previous = Vec::new();
                if overlap && k > 0 {
                    previous.extend(rest.iter_mut().map(|c| std::mem::take(&mut c[k - 1])));
                }
                let pending = (!previous.is_empty()).then_some(|| update(rest, &previous, p));
                exchange_panel(k, tile, &mut panel, &mut exchange, w, pool, pending);
                for (c, prev) in rest.iter_mut().zip(previous) {
                    c[k - 1] = prev;
                }
            }
            pool.install(|| update(rest, &panel, if overlap { 1 } else { p }));
            for (column, tile) in rest.iter_mut().zip(panel) {
                column[k] = tile;
            }
        }
        true
    };
    // Collectives must run on the solver's MPI thread.
    if world.is_some() {
        factor()
    } else {
        pool.install(factor)
    }
}

// Allgather the newly solved row in rank order. Only the last tile may
// be narrow. Keep the same U on every rank for subsequent triangular solves.
fn exchange_panel(
    k: usize,
    tile: usize,
    panel: &mut [Vec<f64>],
    buffer: &mut Vec<f64>,
    world: crate::mpi::World,
    pool: &rayon::ThreadPool,
    finish_previous: Option<impl FnOnce() + Send>,
) {
    let (rank, ranks) = (world.rank(), world.size());
    let first = |r| (r + ranks - (2 * k + 1) % ranks) % ranks;
    let mut ranges = Vec::with_capacity(ranks);
    let mut total = 0;
    for r in 0..ranks {
        let n = (first(r)..panel.len())
            .step_by(ranks)
            .map(|i| panel[i].len())
            .sum();
        ranges.push((total, n));
        total += n;
    }
    buffer.resize(total, 0.);
    let (start, len) = ranges[rank];
    let width = tile * tile;
    pool.install(|| {
        buffer[start..start + len]
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(j, dst)| {
                dst.copy_from_slice(&panel[first(rank) + j * ranks]);
            });
    });
    // Keep MPI_THREAD_FUNNELED: only the invoking solver thread enters
    // MPI. Rayon workers need no MPI calls and touch disjoint tiles.
    let mut gather = || world.gather_subslice(buffer, start..start + len, &ranges);
    if let Some(finish) = finish_previous {
        pool.in_place_scope(|scope| {
            scope.spawn(move |_| finish());
            gather();
        });
    } else {
        gather();
    }
    pool.install(|| {
        panel.par_iter_mut().enumerate().for_each(|(j, dst)| {
            let owner = (2 * k + 1 + j) % ranks;
            if owner != rank {
                let start = ranges[owner].0 + (j / ranks) * width;
                let n = dst.len();
                dst.copy_from_slice(&buffer[start..][..n]);
            }
        });
    });
}

const RHS_PANEL: usize = 64;
const BORDER_STRIPE: usize = 16 * RHS_PANEL;

/// Pack a bounded stripe of a wide equality RHS by tile rows. In one wave
/// the workers share the solved row and own disjoint output rectangles.
/// Keep the diagonal solve panel shape and the pivot update order.
fn solve_border_rows(u: &[Vec<Vec<f64>>], n: usize, rhs: &mut [f64], pool: &rayon::ThreadPool) {
    if pool.current_num_threads() == 1 || rhs.len() / n <= 4 {
        return solve_tiles::<true>(u, n, rhs, pool, None);
    }
    let tile = tile_size(n);
    let mut buffer = vec![0.; rhs.len().min(n * BORDER_STRIPE)];
    pool.install(|| {
        for stripe in rhs.chunks_mut(n * BORDER_STRIPE) {
            let cols = stripe.len() / n;
            let block = tile * cols;
            let rows = &mut buffer[..stripe.len()];
            rows.par_chunks_mut(block).enumerate().for_each(|(j, row)| {
                let m = row.len() / cols;
                for (dst, src) in row.chunks_mut(m).zip(stripe.chunks(n)) {
                    dst.copy_from_slice(&src[j * tile..][..m]);
                }
            });
            for k in 0..n.div_ceil(tile) {
                let d = tile.min(n - k * tile);
                let (solved, rest) = rows[k * block..].split_at_mut(d * cols);
                solved.par_chunks_mut(d * RHS_PANEL).for_each(|x| unsafe {
                    blas::dtrsm(
                        b'L',
                        b'U',
                        b'T',
                        b'N',
                        d as i32,
                        (x.len() / d) as i32,
                        1.,
                        &u[k][k],
                        d as i32,
                        x,
                        d as i32,
                    );
                });
                let solved = &*solved;
                rest.par_chunks_mut(block).enumerate().for_each(|(r, row)| {
                    let m = row.len() / cols;
                    let a = &u[k + 1 + r][k];
                    row.par_chunks_mut(m * RHS_PANEL)
                        .enumerate()
                        .for_each(|(part, dst)| {
                            let count = dst.len() / m;
                            let src = &solved[part * RHS_PANEL * d..];
                            if count == 1 {
                                unsafe {
                                    blas::dgemv(
                                        b'T', d as i32, m as i32, -1., a, d as i32, src, 1, 1.,
                                        dst, 1,
                                    );
                                }
                            } else {
                                tile_gemm_sub(m, count, d, a, d, src, d, dst, m);
                            }
                        });
                });
            }
            stripe.par_chunks_mut(n).enumerate().for_each(|(c, dst)| {
                for (out, row) in dst.chunks_mut(tile).zip(rows.chunks(block)) {
                    let m = out.len();
                    out.copy_from_slice(&row[c * m..][..m]);
                }
            });
        }
    });
}

/// Solve a few RHSs with cyclic row ownership. Broadcast only the newly
/// solved pivot, after its owner's preceding updates. All ranks receive
/// the same final RHS and each row retains the local GEMV order.
fn solve_distributed<const TRANS: bool>(
    u: &[Vec<Vec<f64>>],
    n: usize,
    rhs: &mut [f64],
    pool: &rayon::ThreadPool,
    world: crate::mpi::World,
) {
    let tile = tile_size(n);
    let p = n.div_ceil(tile);
    let op = if TRANS { b'T' } else { b'N' };
    let (rank, ranks) = (world.rank(), world.size());
    let mut panel = vec![0.; rhs.len() / n * tile];
    for step in 0..p {
        let i = if TRANS { step } else { p - 1 - step };
        let off = i * tile;
        let w = tile.min(n - off);
        let d = w as i32;
        let root = i % ranks;
        let active = &mut panel[..w * (rhs.len() / n)];
        if rank == root {
            for (src, dst) in rhs.chunks_exact(n).zip(active.chunks_exact_mut(w)) {
                dst.copy_from_slice(&src[off..off + w]);
                unsafe {
                    blas::dtrsm(b'L', b'U', op, b'N', d, 1, 1., &u[i][i], d, dst, d);
                }
            }
        }
        world.broadcast(root, active);
        for (x, src) in rhs.chunks_exact_mut(n).zip(active.chunks_exact(w)) {
            x[off..off + w].copy_from_slice(src);
        }
        let (first, end) = if TRANS { (i + 1, p) } else { (0, i) };
        if first == end {
            continue;
        }
        // MPI stays on the solver thread. Consecutive row groups contain
        // exactly one tile of this rank each, except for the short tail.
        let first = first + (rank + ranks - first % ranks) % ranks;
        if first >= end {
            continue;
        }
        pool.install(|| {
            rhs.par_chunks_mut(n)
                .zip(active.par_chunks(w))
                .for_each(|(x, src)| {
                    x[first * tile..n.min(end * tile)]
                        .par_chunks_mut(tile * ranks)
                        .enumerate()
                        .for_each(|(idx, group)| {
                            let j = first + idx * ranks;
                            let r = tile.min(group.len());
                            let (a, m, k) = if TRANS {
                                (&u[j][i], d, r as i32)
                            } else {
                                (&u[i][j], r as i32, d)
                            };
                            unsafe {
                                blas::dgemv(op, m, k, -1., a, m, src, 1, 1., &mut group[..r], 1);
                            }
                        });
                });
        });
    }
}

/// Solve U' X = B or U X = B without unpacking U. With a narrow RHS the
/// workers update disjoint row blocks, with a wide border they own panels
/// of columns. Each output block sees pivots in the same order.
pub(in crate::solver::kkt) fn solve_tiles<const TRANS: bool>(
    u: &[Vec<Vec<f64>>],
    n: usize,
    rhs: &mut [f64],
    pool: &rayon::ThreadPool,
    world: Option<crate::mpi::World>,
) {
    if let Some(w) = world.filter(|_| rhs.len() / n <= 4) {
        return solve_distributed::<TRANS>(u, n, rhs, pool, w);
    }
    let tile = tile_size(n);
    let p = n.div_ceil(tile);
    let width = if rhs.len() / n <= 4 { 1 } else { RHS_PANEL };
    let op = if TRANS { b'T' } else { b'N' };
    pool.install(|| {
        rhs.par_chunks_mut(n * width).for_each(|x| {
            let cols = x.len() / n;
            let mut panel = vec![0.; cols * tile];
            for k in 0..p {
                let i = if TRANS { k } else { p - 1 - k };
                let off = i * tile;
                let w = tile.min(n - off);
                let d = w as i32;
                // Each solved row is read-only for the remainder of this
                // step. Pack it once so the updates never alias their input.
                unsafe {
                    blas::dtrsm(
                        b'L',
                        b'U',
                        op,
                        b'N',
                        d,
                        cols as i32,
                        1.,
                        &u[i][i],
                        d,
                        &mut x[off..],
                        n as i32,
                    );
                }
                for (dst, src) in panel.chunks_mut(w).zip(x.chunks(n)) {
                    dst.copy_from_slice(&src[off..off + w]);
                }
                let (first, end) = if TRANS { (i + 1, p) } else { (0, i) };
                let update = |j: usize, dest: &mut [f64]| {
                    let r = tile.min(n - j * tile) as i32;
                    let (a, lda) = if TRANS { (&u[j][i], d) } else { (&u[i][j], r) };
                    unsafe {
                        if cols == 1 {
                            let (m, k) = if TRANS { (d, r) } else { (r, d) };
                            blas::dgemv(op, m, k, -1., a, lda, &panel, 1, 1., dest, 1);
                        } else {
                            blas::dgemm(
                                op,
                                b'N',
                                r,
                                cols as i32,
                                d,
                                -1.,
                                a,
                                lda,
                                &panel,
                                d,
                                1.,
                                dest,
                                n as i32,
                            );
                        }
                    }
                };
                if first >= end {
                    continue;
                }
                if cols == 1 {
                    x[first * tile..n.min(end * tile)]
                        .par_chunks_mut(tile)
                        .enumerate()
                        .for_each(|(j, dst)| update(first + j, dst));
                } else {
                    for j in first..end {
                        update(j, &mut x[j * tile..]);
                    }
                }
            }
        })
    });
}

impl HasLinearSolverInfo for DenseBlockSolver {
    fn linear_solver_info(&self) -> LinearSolverInfo {
        if !self.use_dense {
            if let Some(solver) = &self.fallback {
                return solver.linear_solver_info();
            }
        }
        LinearSolverInfo {
            name: "dense_block".into(),
            threads: self.pool.as_ref().map_or(1, |pool| {
                if self.n >= 2 * tile_size(self.n) {
                    pool.current_num_threads()
                } else {
                    1
                }
            }),
            direct: true,
            nnzA: self.nnz,
            nnzL: self.n * (self.n + 1) / 2 + self.n * self.m + self.m * (self.m + 1) / 2,
        }
    }
}
/// Solve `Uᵀ x = x` (`TRANS = true`) or `U x = x` (`TRANS = false`) in place
/// for an upper-triangular `n × n` column-major matrix `u`.
unsafe fn blocked_trsv<const TRANS: bool>(
    n: usize,
    u: &[f64],
    x: &mut [f64],
    tile: usize,
    pool: Option<&rayon::ThreadPool>,
) {
    if n == 0 {
        return;
    }
    let trans = if TRANS { b'T' } else { b'N' };
    let Some(pool) = pool.filter(|_| n >= 2 * tile) else {
        blas::dtrsv(b'U', trans, b'N', n as i32, u, n as i32, x, 1);
        return;
    };
    let blocks = n.div_ceil(tile);
    for step in 0..blocks {
        let bi = if TRANS { step } else { blocks - 1 - step };
        let k = bi * tile;
        let bk = (n - k).min(tile);
        blas::dtrsv(
            b'U',
            trans,
            b'N',
            bk as i32,
            &u[k + k * n..],
            n as i32,
            &mut x[k..k + bk],
            1,
        );
        if TRANS {
            let next = k + bk;
            if next < n {
                let (head, tail) = x.split_at_mut(next);
                let xk = &head[k..next];
                if n - next >= 2 * tile {
                    pool.install(|| {
                        tail.par_chunks_mut(tile)
                            .enumerate()
                            .for_each(|(ci, chunk)| {
                                let col = next + ci * tile;
                                blas::dgemv(
                                    b'T',
                                    bk as i32,
                                    chunk.len() as i32,
                                    -1.0,
                                    &u[k + col * n..],
                                    n as i32,
                                    xk,
                                    1,
                                    1.0,
                                    chunk,
                                    1,
                                );
                            });
                    });
                } else {
                    blas::dgemv(
                        b'T',
                        bk as i32,
                        (n - next) as i32,
                        -1.0,
                        &u[k + next * n..],
                        n as i32,
                        xk,
                        1,
                        1.0,
                        tail,
                        1,
                    );
                }
            }
        } else if k > 0 {
            let (head, tail) = x.split_at_mut(k);
            let xk = &tail[..bk];
            if k >= 2 * tile {
                pool.install(|| {
                    head.par_chunks_mut(tile)
                        .enumerate()
                        .for_each(|(ri, chunk)| {
                            let row = ri * tile;
                            blas::dgemv(
                                b'N',
                                chunk.len() as i32,
                                bk as i32,
                                -1.0,
                                &u[row + k * n..],
                                n as i32,
                                xk,
                                1,
                                1.0,
                                chunk,
                                1,
                            );
                        });
                });
            } else {
                blas::dgemv(
                    b'N',
                    k as i32,
                    bk as i32,
                    -1.0,
                    &u[k * n..],
                    n as i32,
                    xk,
                    1,
                    1.0,
                    head,
                    1,
                );
            }
        }
    }
}

/// Parallel row-striped `C[c_off..c_off+m_out, :] = alpha * op(A) * B + beta * C[...]`
/// where `B` is `k × nrhs` (`ldb`, read at row `b_off`) and `C` is `ldc × nrhs`.
#[allow(clippy::too_many_arguments)]
unsafe fn par_row_gemm(
    transa: u8,
    m_out: usize,
    nrhs: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b_ptr: *const f64,
    ldb: usize,
    b_off: usize,
    beta: f64,
    c_ptr: *mut f64,
    ldc: usize,
    c_off: usize,
    tile: usize,
    pool: &rayon::ThreadPool,
) {
    struct Ptr(*mut f64);
    struct CPtr(*const f64);
    // SAFETY: parallel workers read `b_ptr` and write strictly disjoint row strips of `c_ptr`.
    unsafe impl Sync for Ptr {}
    unsafe impl Sync for CPtr {}
    let cp = Ptr(c_ptr);
    let bp = CPtr(b_ptr);
    // Zero-copy lock-free skinny-RHS kernel (`nrhs <= 8`, the IPM common case of
    // 2-3 RHS) avoids copying `B`/`C` and avoids OpenBLAS global buffer-lock
    // contention across 16-32 Rayon workers.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn skinny_tile<const HW_FMA: bool>(
        transa: u8,
        rb: usize,
        nrhs: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        lda: usize,
        b_base: *const f64,
        ldb: usize,
        b_off: usize,
        beta: f64,
        c_base: *mut f64,
        ldc: usize,
        c_off_r0: usize,
    ) {
        if transa == b'T' {
            for r in 0..rb {
                let acol = &a[r * lda..r * lda + k];
                for c in 0..nrhs {
                    let bcol = std::slice::from_raw_parts(b_base.add(c * ldb + b_off), k);
                    let mut s0 = 0.0;
                    let mut s1 = 0.0;
                    let mut s2 = 0.0;
                    let mut s3 = 0.0;
                    let mut p = 0;
                    while p + 4 <= k {
                        if HW_FMA {
                            s0 = acol[p].mul_add(bcol[p], s0);
                            s1 = acol[p + 1].mul_add(bcol[p + 1], s1);
                            s2 = acol[p + 2].mul_add(bcol[p + 2], s2);
                            s3 = acol[p + 3].mul_add(bcol[p + 3], s3);
                        } else {
                            s0 += acol[p] * bcol[p];
                            s1 += acol[p + 1] * bcol[p + 1];
                            s2 += acol[p + 2] * bcol[p + 2];
                            s3 += acol[p + 3] * bcol[p + 3];
                        }
                        p += 4;
                    }
                    let mut sum = (s0 + s1) + (s2 + s3);
                    while p < k {
                        sum = if HW_FMA {
                            acol[p].mul_add(bcol[p], sum)
                        } else {
                            sum + acol[p] * bcol[p]
                        };
                        p += 1;
                    }
                    let dst = c_base.add(c * ldc + c_off_r0 + r);
                    *dst = if beta == 0.0 {
                        alpha * sum
                    } else if HW_FMA {
                        alpha.mul_add(sum, beta * *dst)
                    } else {
                        alpha * sum + beta * *dst
                    };
                }
            }
        } else {
            for c in 0..nrhs {
                let dst = std::slice::from_raw_parts_mut(c_base.add(c * ldc + c_off_r0), rb);
                if beta == 0.0 {
                    dst.fill(0.0);
                } else if beta != 1.0 {
                    for v in dst.iter_mut() {
                        *v *= beta;
                    }
                }
                let bcol = std::slice::from_raw_parts(b_base.add(c * ldb + b_off), k);
                for p in 0..k {
                    let s = alpha * bcol[p];
                    let acol = &a[p * lda..p * lda + rb];
                    for (d, &av) in dst.iter_mut().zip(acol) {
                        *d = if HW_FMA {
                            av.mul_add(s, *d)
                        } else {
                            *d + av * s
                        };
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn skinny_tile_avx2(
        transa: u8,
        rb: usize,
        nrhs: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        lda: usize,
        b_base: *const f64,
        ldb: usize,
        b_off: usize,
        beta: f64,
        c_base: *mut f64,
        ldc: usize,
        c_off_r0: usize,
    ) {
        use std::arch::x86_64::*;
        #[inline(always)]
        unsafe fn hsum256(v: __m256d) -> f64 {
            let hi = _mm256_extractf128_pd(v, 1);
            let lo = _mm256_castpd256_pd128(v);
            let s = _mm_add_pd(lo, hi);
            let shuf = _mm_unpackhi_pd(s, s);
            _mm_cvtsd_f64(_mm_add_sd(s, shuf))
        }

        if transa == b'T' {
            let mut c0 = 0;
            while c0 + 4 <= nrhs {
                let b0 = b_base.add(c0 * ldb + b_off);
                let b1 = b_base.add((c0 + 1) * ldb + b_off);
                let b2 = b_base.add((c0 + 2) * ldb + b_off);
                let b3 = b_base.add((c0 + 3) * ldb + b_off);
                for r in 0..rb {
                    let ap = a.as_ptr().add(r * lda);
                    let mut v0 = _mm256_setzero_pd();
                    let mut v1 = _mm256_setzero_pd();
                    let mut v2 = _mm256_setzero_pd();
                    let mut v3 = _mm256_setzero_pd();
                    let mut p = 0;
                    while p + 4 <= k {
                        let av = _mm256_loadu_pd(ap.add(p));
                        v0 = _mm256_fmadd_pd(av, _mm256_loadu_pd(b0.add(p)), v0);
                        v1 = _mm256_fmadd_pd(av, _mm256_loadu_pd(b1.add(p)), v1);
                        v2 = _mm256_fmadd_pd(av, _mm256_loadu_pd(b2.add(p)), v2);
                        v3 = _mm256_fmadd_pd(av, _mm256_loadu_pd(b3.add(p)), v3);
                        p += 4;
                    }
                    let mut s0 = hsum256(v0);
                    let mut s1 = hsum256(v1);
                    let mut s2 = hsum256(v2);
                    let mut s3 = hsum256(v3);
                    while p < k {
                        let av = *ap.add(p);
                        s0 = av.mul_add(*b0.add(p), s0);
                        s1 = av.mul_add(*b1.add(p), s1);
                        s2 = av.mul_add(*b2.add(p), s2);
                        s3 = av.mul_add(*b3.add(p), s3);
                        p += 1;
                    }
                    for (j, sum) in [(0, s0), (1, s1), (2, s2), (3, s3)] {
                        let dst = c_base.add((c0 + j) * ldc + c_off_r0 + r);
                        *dst = if beta == 0.0 {
                            alpha * sum
                        } else {
                            alpha.mul_add(sum, beta * *dst)
                        };
                    }
                }
                c0 += 4;
            }
            while c0 + 2 <= nrhs {
                let b0 = b_base.add(c0 * ldb + b_off);
                let b1 = b_base.add((c0 + 1) * ldb + b_off);
                for r in 0..rb {
                    let ap = a.as_ptr().add(r * lda);
                    let mut v0 = _mm256_setzero_pd();
                    let mut v1 = _mm256_setzero_pd();
                    let mut p = 0;
                    while p + 4 <= k {
                        let av = _mm256_loadu_pd(ap.add(p));
                        v0 = _mm256_fmadd_pd(av, _mm256_loadu_pd(b0.add(p)), v0);
                        v1 = _mm256_fmadd_pd(av, _mm256_loadu_pd(b1.add(p)), v1);
                        p += 4;
                    }
                    let mut s0 = hsum256(v0);
                    let mut s1 = hsum256(v1);
                    while p < k {
                        let av = *ap.add(p);
                        s0 = av.mul_add(*b0.add(p), s0);
                        s1 = av.mul_add(*b1.add(p), s1);
                        p += 1;
                    }
                    for (j, sum) in [(0, s0), (1, s1)] {
                        let dst = c_base.add((c0 + j) * ldc + c_off_r0 + r);
                        *dst = if beta == 0.0 {
                            alpha * sum
                        } else {
                            alpha.mul_add(sum, beta * *dst)
                        };
                    }
                }
                c0 += 2;
            }
            if c0 < nrhs {
                skinny_tile::<true>(
                    transa,
                    rb,
                    nrhs - c0,
                    k,
                    alpha,
                    a,
                    lda,
                    b_base.add(c0 * ldb),
                    ldb,
                    b_off,
                    beta,
                    c_base.add(c0 * ldc),
                    ldc,
                    c_off_r0,
                );
            }
        } else {
            let betav = _mm256_set1_pd(beta);
            let mut c0 = 0;
            while c0 + 4 <= nrhs {
                let mut r = 0;
                while r + 8 <= rb {
                    let d0 = c_base.add(c0 * ldc + c_off_r0 + r);
                    let d1 = c_base.add((c0 + 1) * ldc + c_off_r0 + r);
                    let d2 = c_base.add((c0 + 2) * ldc + c_off_r0 + r);
                    let d3 = c_base.add((c0 + 3) * ldc + c_off_r0 + r);
                    let (mut c00, mut c10, mut c01, mut c11, mut c02, mut c12, mut c03, mut c13) =
                        if beta == 0.0 {
                            let z = _mm256_setzero_pd();
                            (z, z, z, z, z, z, z, z)
                        } else if beta == 1.0 {
                            (
                                _mm256_loadu_pd(d0),
                                _mm256_loadu_pd(d0.add(4)),
                                _mm256_loadu_pd(d1),
                                _mm256_loadu_pd(d1.add(4)),
                                _mm256_loadu_pd(d2),
                                _mm256_loadu_pd(d2.add(4)),
                                _mm256_loadu_pd(d3),
                                _mm256_loadu_pd(d3.add(4)),
                            )
                        } else {
                            (
                                _mm256_mul_pd(_mm256_loadu_pd(d0), betav),
                                _mm256_mul_pd(_mm256_loadu_pd(d0.add(4)), betav),
                                _mm256_mul_pd(_mm256_loadu_pd(d1), betav),
                                _mm256_mul_pd(_mm256_loadu_pd(d1.add(4)), betav),
                                _mm256_mul_pd(_mm256_loadu_pd(d2), betav),
                                _mm256_mul_pd(_mm256_loadu_pd(d2.add(4)), betav),
                                _mm256_mul_pd(_mm256_loadu_pd(d3), betav),
                                _mm256_mul_pd(_mm256_loadu_pd(d3.add(4)), betav),
                            )
                        };
                    let b0 = b_base.add(c0 * ldb + b_off);
                    let b1 = b_base.add((c0 + 1) * ldb + b_off);
                    let b2 = b_base.add((c0 + 2) * ldb + b_off);
                    let b3 = b_base.add((c0 + 3) * ldb + b_off);
                    for p in 0..k {
                        let ap = a.as_ptr().add(p * lda + r);
                        let a0 = _mm256_loadu_pd(ap);
                        let a1 = _mm256_loadu_pd(ap.add(4));
                        let s0 = _mm256_set1_pd(alpha * *b0.add(p));
                        let s1 = _mm256_set1_pd(alpha * *b1.add(p));
                        let s2 = _mm256_set1_pd(alpha * *b2.add(p));
                        let s3 = _mm256_set1_pd(alpha * *b3.add(p));
                        c00 = _mm256_fmadd_pd(a0, s0, c00);
                        c10 = _mm256_fmadd_pd(a1, s0, c10);
                        c01 = _mm256_fmadd_pd(a0, s1, c01);
                        c11 = _mm256_fmadd_pd(a1, s1, c11);
                        c02 = _mm256_fmadd_pd(a0, s2, c02);
                        c12 = _mm256_fmadd_pd(a1, s2, c12);
                        c03 = _mm256_fmadd_pd(a0, s3, c03);
                        c13 = _mm256_fmadd_pd(a1, s3, c13);
                    }
                    _mm256_storeu_pd(d0, c00);
                    _mm256_storeu_pd(d0.add(4), c10);
                    _mm256_storeu_pd(d1, c01);
                    _mm256_storeu_pd(d1.add(4), c11);
                    _mm256_storeu_pd(d2, c02);
                    _mm256_storeu_pd(d2.add(4), c12);
                    _mm256_storeu_pd(d3, c03);
                    _mm256_storeu_pd(d3.add(4), c13);
                    r += 8;
                }
                if r < rb {
                    skinny_tile::<true>(
                        transa,
                        rb - r,
                        4,
                        k,
                        alpha,
                        &a[r..],
                        lda,
                        b_base.add(c0 * ldb),
                        ldb,
                        b_off,
                        beta,
                        c_base.add(c0 * ldc),
                        ldc,
                        c_off_r0 + r,
                    );
                }
                c0 += 4;
            }
            if c0 < nrhs {
                skinny_tile::<true>(
                    transa,
                    rb,
                    nrhs - c0,
                    k,
                    alpha,
                    a,
                    lda,
                    b_base.add(c0 * ldb),
                    ldb,
                    b_off,
                    beta,
                    c_base.add(c0 * ldc),
                    ldc,
                    c_off_r0,
                );
            }
        }
    }

    if nrhs <= 8 {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = crate::algebra::has_avx2_fma();
        pool.install(|| {
            (0..m_out.div_ceil(tile)).into_par_iter().for_each(|ti| {
                let r0 = ti * tile;
                let rb = tile.min(m_out - r0);
                let c_base = (&cp).0;
                let b_base = (&bp).0;
                let a_off = if transa == b'T' { r0 * lda } else { r0 };
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    skinny_tile_avx2(
                        transa,
                        rb,
                        nrhs,
                        k,
                        alpha,
                        &a[a_off..],
                        lda,
                        b_base,
                        ldb,
                        b_off,
                        beta,
                        c_base,
                        ldc,
                        c_off + r0,
                    );
                    return;
                }
                if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
                    skinny_tile::<true>(
                        transa,
                        rb,
                        nrhs,
                        k,
                        alpha,
                        &a[a_off..],
                        lda,
                        b_base,
                        ldb,
                        b_off,
                        beta,
                        c_base,
                        ldc,
                        c_off + r0,
                    );
                } else {
                    skinny_tile::<false>(
                        transa,
                        rb,
                        nrhs,
                        k,
                        alpha,
                        &a[a_off..],
                        lda,
                        b_base,
                        ldb,
                        b_off,
                        beta,
                        c_base,
                        ldc,
                        c_off + r0,
                    );
                }
            });
        });
        return;
    }
    pool.install(|| {
        (0..m_out.div_ceil(tile)).into_par_iter().for_each(|ti| {
            let r0 = ti * tile;
            let rb = tile.min(m_out - r0);
            let c_base = (&cp).0;
            let b_base = (&bp).0;
            crate::algebra::scratch::with_scratch(
                |(bk_buf, dst_buf): &mut (Vec<f64>, Vec<f64>)| {
                    let b_contiguous = ldb == k && b_off == 0 && !std::ptr::eq(b_base, c_base);
                    let (b_slice, b_ld) = if b_contiguous {
                        (std::slice::from_raw_parts(b_base, k * nrhs), k as i32)
                    } else {
                        bk_buf.resize(k * nrhs, 0.0);
                        for c in 0..nrhs {
                            std::ptr::copy_nonoverlapping(
                                b_base.add(c * ldb + b_off),
                                bk_buf.as_mut_ptr().add(c * k),
                                k,
                            );
                        }
                        (&bk_buf[..k * nrhs], k as i32)
                    };
                    dst_buf.resize(rb * nrhs, 0.0);
                    for c in 0..nrhs {
                        std::ptr::copy_nonoverlapping(
                            c_base.add(c * ldc + c_off + r0),
                            dst_buf.as_mut_ptr().add(c * rb),
                            rb,
                        );
                    }
                    let a_off = if transa == b'T' { r0 * lda } else { r0 };
                    blas::dgemm(
                        transa,
                        b'N',
                        rb as i32,
                        nrhs as i32,
                        k as i32,
                        alpha,
                        &a[a_off..],
                        lda as i32,
                        b_slice,
                        b_ld,
                        beta,
                        &mut dst_buf[..rb * nrhs],
                        rb as i32,
                    );
                    for c in 0..nrhs {
                        std::ptr::copy_nonoverlapping(
                            dst_buf.as_ptr().add(c * rb),
                            c_base.add(c * ldc + c_off + r0),
                            rb,
                        );
                    }
                },
            );
        });
    });
}

/// Solve `Uᵀ X = X` (`TRANS = true`) or `U X = X` (`TRANS = false`) in place
/// for an upper-triangular `n × n` column-major matrix `u` and `n × nrhs` `x`.
unsafe fn blocked_trsm<const TRANS: bool>(
    n: usize,
    nrhs: usize,
    u: &[f64],
    x: &mut [f64],
    tile: usize,
    pool: Option<&rayon::ThreadPool>,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let trans = if TRANS { b'T' } else { b'N' };
    let Some(pool) = pool.filter(|_| n >= 2 * tile) else {
        blas::dtrsm(
            b'L',
            b'U',
            trans,
            b'N',
            n as i32,
            nrhs as i32,
            1.0,
            u,
            n as i32,
            x,
            n as i32,
        );
        return;
    };
    let xp = x.as_mut_ptr();
    let xlen = x.len();
    let blocks = n.div_ceil(tile);
    for step in 0..blocks {
        let bi = if TRANS { step } else { blocks - 1 - step };
        let k = bi * tile;
        let bk = (n - k).min(tile);
        blas::dtrsm(
            b'L',
            b'U',
            trans,
            b'N',
            bk as i32,
            nrhs as i32,
            1.0,
            &u[k + k * n..],
            n as i32,
            std::slice::from_raw_parts_mut(xp.add(k), xlen - k),
            n as i32,
        );
        let (m_out, c_off, a_off) = if TRANS {
            let next = k + bk;
            (n - next, next, k + next * n)
        } else {
            (k, 0, k * n)
        };
        if m_out >= 2 * tile {
            par_row_gemm(
                trans,
                m_out,
                nrhs,
                bk,
                -1.0,
                &u[a_off..],
                n,
                xp,
                n,
                k,
                1.0,
                xp,
                n,
                c_off,
                tile,
                pool,
            );
        } else if m_out > 0 {
            // Stage `X[k..k+bk, :]` into scratch so `blas::dgemm` never receives
            // overlapping `&[f64]` and `&mut [f64]` slices (Rust `noalias` UB).
            crate::algebra::scratch::with_scratch(|bk_buf: &mut Vec<f64>| {
                bk_buf.resize(bk * nrhs, 0.0);
                for c in 0..nrhs {
                    std::ptr::copy_nonoverlapping(
                        xp.add(c * n + k),
                        bk_buf.as_mut_ptr().add(c * bk),
                        bk,
                    );
                }
                blas::dgemm(
                    trans,
                    b'N',
                    m_out as i32,
                    nrhs as i32,
                    bk as i32,
                    -1.0,
                    &u[a_off..],
                    n as i32,
                    &bk_buf[..bk * nrhs],
                    bk as i32,
                    1.0,
                    std::slice::from_raw_parts_mut(xp.add(c_off), xlen - c_off),
                    n as i32,
                );
            });
        }
    }
}

impl DirectLDLSolver<f64> for DenseBlockSolver {
    fn packed_schur_mut(&mut self) -> Option<(&[usize], &mut [f64])> {
        let (ptr, values) = self.schur.as_mut()?;
        Some((ptr, values))
    }

    // Refactor reads the caller's complete KKT, including temporary shifts.
    // A dormant sparse fallback is synchronized there before factorization.
    fn update_values(&mut self, _indices: &[usize], _values: &[f64]) {}
    fn update_from_kkt(&mut self, _kkt: &CscMatrix<f64>, _indices: &[usize]) {}
    fn update_prefix(&mut self, _values: &[f64]) {}

    fn scale_values(&mut self, _indices: &[usize], _scale: f64) {}
    fn set_world(&mut self, world: crate::MpiContext) {
        self.world = world
            .world()
            .filter(|w| self.h_tiles.is_some() && w.size() > 1);
    }

    fn set_pool(&mut self, pool: Option<Arc<rayon::ThreadPool>>) {
        if let Some(solver) = &mut self.fallback {
            solver.set_pool(pool.clone());
        }
        if !self.spread_done {
            if let Some(p) = pool.as_deref().filter(|p| p.current_num_threads() > 1) {
                for v in [&mut self.h, &mut self.y, &mut self.s] {
                    if let Some(copy) = crate::algebra::scratch::spread_vec(v.len(), |i| v[i], p) {
                        *v = copy;
                    }
                }
                self.spread_done = true;
            }
        }
        self.pool = pool;
    }
    fn residual(
        &self,
        k: &CscMatrix<f64>,
        out: &mut [f64],
        rhs: Option<&[f64]>,
        point: &[f64],
    ) -> Option<f64> {
        if !self.packed_leading {
            return None;
        }
        let n = self.n;
        let beta = if let Some(rhs) = rhs {
            out.copy_from_slice(rhs);
            1.
        } else {
            out[n..].fill(0.0);
            0.
        };
        let tile = tile_size(n);
        let (cp, nz) = match &self.schur {
            Some((ptr, values)) => (&ptr[..], &values[..]),
            None => (&k.colptr[..=n], &k.nzval[..k.colptr[n]]),
        };
        // BLAS dspmv uses signed LP64 offsets. The slab kernel uses usize
        // and must also handle a large packed prefix on a serial solve.
        let pool = self.pool.as_deref().unwrap_or_else(|| serial_pool());
        if self.world.is_some()
            || nz.len() > i32::MAX as usize
            || (self.n.max(self.m) > SERIAL_RHS_MAX
                && pool.current_num_threads() > 1
                && n >= 2 * tile)
        {
            if beta == 0.0 {
                out[..n].fill(0.0);
            }
            #[inline(always)]
            fn residual_slab<const HW_FMA: bool>(
                r0: usize,
                n: usize,
                nz: &[f64],
                cp: &[usize],
                point: &[f64],
                slab: &mut [f64],
            ) {
                let r1 = r0 + slab.len();
                for r in r0..r1 {
                    let col = &nz[cp[r]..cp[r + 1]];
                    let p_slice = &point[..=r];
                    let len = col.len();
                    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
                    let mut i = 0;
                    while i + 4 <= len {
                        if HW_FMA {
                            s0 = col[i].mul_add(p_slice[i], s0);
                            s1 = col[i + 1].mul_add(p_slice[i + 1], s1);
                            s2 = col[i + 2].mul_add(p_slice[i + 2], s2);
                            s3 = col[i + 3].mul_add(p_slice[i + 3], s3);
                        } else {
                            s0 += col[i] * p_slice[i];
                            s1 += col[i + 1] * p_slice[i + 1];
                            s2 += col[i + 2] * p_slice[i + 2];
                            s3 += col[i + 3] * p_slice[i + 3];
                        }
                        i += 4;
                    }
                    let mut sum = (s0 + s1) + (s2 + s3);
                    while i < len {
                        sum = if HW_FMA {
                            col[i].mul_add(p_slice[i], sum)
                        } else {
                            sum + col[i] * p_slice[i]
                        };
                        i += 1;
                    }
                    slab[r - r0] -= sum;
                }
                for col in r0 + 1..n {
                    let pc = -point[col];
                    let hi = r1.min(col);
                    let col_slice = &nz[cp[col] + r0..cp[col] + hi];
                    for (o, &v) in slab[..hi - r0].iter_mut().zip(col_slice) {
                        *o = if HW_FMA {
                            v.mul_add(pc, *o)
                        } else {
                            *o + v * pc
                        };
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            unsafe fn residual_slab_avx2(
                r0: usize,
                n: usize,
                nz: &[f64],
                cp: &[usize],
                point: &[f64],
                slab: &mut [f64],
            ) {
                residual_slab::<true>(r0, n, nz, cp, point, slab);
            }
            #[cfg(target_arch = "x86_64")]
            let use_avx2 = crate::algebra::has_avx2_fma();
            // Slabs cover complete output rows. No partial sum crosses ranks.
            let ranges = self.world.map(|w| crate::mpi::ranges(n, w.size()));
            let (first, len) = match (self.world, &ranges) {
                (Some(w), Some(ranges)) => ranges[w.rank()],
                _ => (0, n),
            };
            pool.install(|| {
                out[first..first + len]
                    .par_chunks_mut(tile)
                    .enumerate()
                    .for_each(|(ti, slab)| {
                        let r0 = first + ti * tile;
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            // SAFETY: CPU supports AVX2+FMA.
                            unsafe { residual_slab_avx2(r0, n, nz, cp, point, slab) };
                            return;
                        }
                        if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
                            residual_slab::<true>(r0, n, nz, cp, point, slab);
                        } else {
                            residual_slab::<false>(r0, n, nz, cp, point, slab);
                        }
                    });
            });
            if let (Some(w), Some(ranges)) = (self.world, ranges) {
                w.gather_subslice(&mut out[..n], first..first + len, &ranges);
            }
        } else {
            unsafe {
                blas::dspmv(
                    b'U',
                    n as i32,
                    -1.,
                    nz,
                    &point[..n],
                    1,
                    beta,
                    &mut out[..n],
                    1,
                );
            }
        }
        for col in n..k.n {
            for p in k.colptr[col]..k.colptr[col + 1] {
                let row = k.rowval[p];
                let value = -k.nzval[p];
                out[row] = crate::algebra::fast_fma(value, point[col], out[row]);
                if row != col {
                    out[col] = crate::algebra::fast_fma(value, point[row], out[col]);
                }
            }
        }
        Some(out.norm_inf())
    }

    fn requires_residual_check(&self) -> bool {
        self.retry_shift != 0.
    }

    fn refactor(&mut self, k: &CscMatrix<f64>) -> bool {
        self.retry_shift = 0.;
        if self.large && self.fallback.is_some() {
            // Never keep two large factors live. A rejected pivot in a
            // previous Newton system says nothing about this one.
            self.fallback = None;
            if self.h_tiles.is_none() {
                self.h = vec![0.; self.n * self.n];
            }
            self.y = vec![0.; self.n * self.m];
            self.s = vec![0.; self.m * self.m];
        }
        self.use_dense = self.factor_dense(k, 0.) || self.retry_dense(k);
        if !self.use_dense && self.large {
            // Permuting a structural clique cannot remove its edges from
            // the symbolic L. If the CSC plus just this part of L cannot
            // fit, let the caller boost regularization using these buffers.
            if self.packed_leading {
                let entries = self.nnz as u128 + (self.n as u128 * (self.n - 1) as u128) / 2;
                let bytes = entries * std::mem::size_of::<(usize, f64)>() as u128;
                if super::super::condensed::effective_memory_bytes()
                    .is_some_and(|limit| bytes > limit as u128)
                {
                    return false;
                }
            }
            self.h = Vec::new();
            if let Some(tiles) = &mut self.h_tiles {
                *tiles = Vec::new();
            }
            self.y = Vec::new();
            self.s = Vec::new();
            self.tiles = Vec::new();
        }
        self.use_dense || self.factor_fallback(k)
    }
    fn solve(&mut self, k: &CscMatrix<f64>, x: &mut [f64], b: &mut [f64]) {
        if !self.use_dense {
            self.fallback.as_mut().unwrap().solve(k, x, b);
            return;
        }
        x.copy_from_slice(b);
        let (u, v) = x.split_at_mut(self.n);
        let (n, m) = (self.n as i32, self.m as i32);
        let pool_trsv = self
            .pool
            .as_deref()
            .filter(|p| self.n.max(self.m) > SERIAL_RHS_MAX && p.current_num_threads() > 1);
        let pool_y = pool_trsv.filter(|_| self.y.len() >= 1 << 16);
        unsafe {
            let tile_n = tile_size(self.n);
            let tile_m = tile_size(self.m);
            if let Some(tiles) = &self.h_tiles {
                solve_tiles::<true>(
                    tiles,
                    self.n,
                    u,
                    pool_trsv.unwrap_or_else(|| serial_pool()),
                    self.world,
                );
            } else {
                blocked_trsv::<true>(self.n, &self.h, u, tile_n, pool_trsv);
            }
            if m > 0 {
                if let Some(pool) = pool_y {
                    pool.install(|| {
                        v.par_chunks_mut(tile_m)
                            .zip(self.y.par_chunks(tile_m * self.n))
                            .for_each(|(v, y)| {
                                blas::dgemv(b'T', n, v.len() as i32, 1., y, n, u, 1, -1., v, 1);
                            })
                    });
                } else {
                    blas::dgemv(b'T', n, m, 1., &self.y, n, u, 1, -1., v, 1);
                }
                blocked_trsv::<true>(self.m, &self.s, v, tile_m, pool_trsv);
                blocked_trsv::<false>(self.m, &self.s, v, tile_m, pool_trsv);
                if let Some(pool) = pool_y {
                    pool.install(|| {
                        u.par_chunks_mut(tile_n).enumerate().for_each(|(i, u)| {
                            blas::dgemv(
                                b'N',
                                u.len() as i32,
                                m,
                                -1.,
                                &self.y[i * tile_n..],
                                n,
                                v,
                                1,
                                1.,
                                u,
                                1,
                            );
                        })
                    });
                } else {
                    blas::dgemv(b'N', n, m, -1., &self.y, n, v, 1, 1., u, 1);
                }
            }
            if let Some(tiles) = &self.h_tiles {
                solve_tiles::<false>(
                    tiles,
                    self.n,
                    u,
                    pool_trsv.unwrap_or_else(|| serial_pool()),
                    self.world,
                );
            } else {
                blocked_trsv::<false>(self.n, &self.h, u, tile_n, pool_trsv);
            }
        }
    }

    fn solve_many(&mut self, k: &CscMatrix<f64>, x: &mut [f64], b: &mut [f64], ncols: usize) {
        if !self.use_dense {
            self.fallback.as_mut().unwrap().solve_many(k, x, b, ncols);
            return;
        }
        if ncols <= 1 {
            if ncols == 1 {
                self.solve(k, x, b);
            }
            return;
        }
        let (nu, mu) = (self.n, self.m);
        let total = nu + mu;
        assert_eq!(x.len(), total * ncols);
        assert_eq!(b.len(), x.len());
        self.many_u.resize(nu * ncols, 0.0);
        self.many_v.resize(mu * ncols, 0.0);
        for c in 0..ncols {
            self.many_u[c * nu..(c + 1) * nu].copy_from_slice(&b[c * total..c * total + nu]);
            if mu > 0 {
                self.many_v[c * mu..(c + 1) * mu]
                    .copy_from_slice(&b[c * total + nu..(c + 1) * total]);
            }
        }
        let (n, m, nrhs) = (nu as i32, mu as i32, ncols as i32);
        let pool_trsm = self
            .pool
            .as_deref()
            .filter(|p| (ncols > 2 || nu.max(mu) > SERIAL_RHS_MAX) && p.current_num_threads() > 1)
            // Use identical border tiling even without a multi-worker pool.
            .or_else(|| self.h_tiles.as_ref().map(|_| serial_pool()));
        let pool = pool_trsm.filter(|_| self.y.len() >= 1 << 16);
        let tile_n = tile_size(nu);
        let tile_m = tile_size(mu);
        unsafe {
            if let Some(tiles) = &self.h_tiles {
                solve_tiles::<true>(
                    tiles,
                    self.n,
                    &mut self.many_u,
                    pool_trsm.unwrap_or_else(|| serial_pool()),
                    self.world,
                );
            } else {
                blocked_trsm::<true>(nu, ncols, &self.h, &mut self.many_u, tile_n, pool_trsm);
            }
            if mu > 0 {
                if let Some(pool) = pool {
                    par_row_gemm(
                        b'T',
                        mu,
                        ncols,
                        nu,
                        1.0,
                        &self.y,
                        nu,
                        self.many_u.as_ptr(),
                        nu,
                        0,
                        -1.0,
                        self.many_v.as_mut_ptr(),
                        mu,
                        0,
                        tile_m,
                        pool,
                    );
                } else {
                    blas::dgemm(
                        b'T',
                        b'N',
                        m,
                        nrhs,
                        n,
                        1.,
                        &self.y,
                        n,
                        &self.many_u,
                        n,
                        -1.,
                        &mut self.many_v,
                        m,
                    );
                }
                blocked_trsm::<true>(mu, ncols, &self.s, &mut self.many_v, tile_m, pool_trsm);
                blocked_trsm::<false>(mu, ncols, &self.s, &mut self.many_v, tile_m, pool_trsm);
                if let Some(pool) = pool {
                    par_row_gemm(
                        b'N',
                        nu,
                        ncols,
                        mu,
                        -1.0,
                        &self.y,
                        nu,
                        self.many_v.as_ptr(),
                        mu,
                        0,
                        1.0,
                        self.many_u.as_mut_ptr(),
                        nu,
                        0,
                        tile_n,
                        pool,
                    );
                } else {
                    blas::dgemm(
                        b'N',
                        b'N',
                        n,
                        nrhs,
                        m,
                        -1.,
                        &self.y,
                        n,
                        &self.many_v,
                        m,
                        1.,
                        &mut self.many_u,
                        n,
                    );
                }
            }
            if let Some(tiles) = &self.h_tiles {
                solve_tiles::<false>(
                    tiles,
                    self.n,
                    &mut self.many_u,
                    pool_trsm.unwrap_or_else(|| serial_pool()),
                    self.world,
                );
            } else {
                blocked_trsm::<false>(nu, ncols, &self.h, &mut self.many_u, tile_n, pool_trsm);
            }
        }
        for c in 0..ncols {
            x[c * total..c * total + nu].copy_from_slice(&self.many_u[c * nu..(c + 1) * nu]);
            if mu > 0 {
                x[c * total + nu..(c + 1) * total]
                    .copy_from_slice(&self.many_v[c * mu..(c + 1) * mu]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check(s: &mut DenseBlockSolver, k: &CscMatrix<f64>) {
        assert!(s.refactor(k));
        let rhs = vec![1., -2., 3., 4.];
        let mut b = rhs.clone();
        let mut x = vec![0.; 4];
        // Caller restores original diagonals after refactor; factors must
        // still represent the shifted matrix passed to refactor.
        let mut restored = k.clone();
        restored.nzval[0] -= 0.01;
        s.solve(&restored, &mut x, &mut b);
        assert_eq!(rhs, b);
        let mut ax = vec![0.; 4];
        for j in 0..4 {
            for p in k.colptr[j]..k.colptr[j + 1] {
                let i = k.rowval[p];
                let a = k.nzval[p];
                ax[i] += a * x[j];
                if i != j {
                    ax[j] += a * x[i];
                }
            }
        }
        for i in 0..4 {
            assert!((ax[i] - rhs[i]).abs() < 1e-10, "{ax:?} != {rhs:?}");
        }
    }
    // Exactly SPD as stored: det of the first 3x3 block is
    // 5*2^-56 - 2^-72 > 0. Rounding a² up in the dynamic kernel makes
    // its second pivot 2^-40 and its third pivot 1 - (1 + 2^-16)² < 0.
    fn fragile_spd(n: usize) -> CscMatrix<f64> {
        let mut k = CscMatrix::zeros((n, n));
        for j in 0..n {
            for i in 0..=j {
                k.rowval.push(i);
                k.nzval.push(match (i, j) {
                    (0, 1) => 1. + 3. * 2f64.powi(-28),
                    (1, 1) => 1. + 6. * 2f64.powi(-28) + 2f64.powi(-40) + 2f64.powi(-52),
                    (1, 2) => 2f64.powi(-20) + 2f64.powi(-36),
                    // Force a dynamic replay also on LAPACKs using FMA.
                    (3, 3) => 2f64.powi(-50),
                    _ if i == j => 1.,
                    _ => 0.,
                });
            }
            k.colptr[j + 1] = k.nzval.len();
        }
        k
    }

    #[test]
    fn dense_retry_certifies_the_original_equation() {
        use crate::algebra::*;
        use crate::solver::{
            cones::CompositeCone,
            kkt::{direct::DirectLDLKKTSolver, KKTSolver},
        };
        let n = 128;
        let k = fragile_spd(n);
        let original = k.nzval.clone();
        let mut cfg = CoreSettings::default();
        cfg.static_regularization_constant = 0.;
        cfg.static_regularization_proportional = 0.;
        let mut s = DenseBlockSolver::new(&k, &vec![1; n], &cfg, n);
        assert!(!s.factor_dense(&k, 0.));
        assert!(s.refactor(&k));
        assert!(s.use_dense && s.fallback.is_none() && s.requires_residual_check());
        assert_eq!(k.nzval, original);

        let mut expected = vec![1.; n];
        expected[1] = k.nzval[1];
        expected[2..4].fill(0.);
        let mut rhs = vec![0.; n];
        k.sym(MatrixTriangle::Triu)
            .symv(&mut rhs, &expected, 1., 0.);
        let tol =
            cfg.iterative_refinement_abstol + cfg.iterative_refinement_reltol * rhs.norm_inf();
        let residual = |x: &[f64]| {
            let mut r = rhs.clone();
            k.sym(MatrixTriangle::Triu).symv(&mut r, x, -1., 1.);
            r.norm_inf()
        };
        let mut x = vec![0.; n];
        s.solve(&k, &mut x, &mut rhs.clone());
        assert!(residual(&x) > tol);
        // A packed refactor must also reconstruct every rejected tile
        // from the original CSC, including the shifted diagonal.
        let shift = s.retry_shift;
        s.h = Vec::new();
        s.h_tiles = Some(Vec::new());
        assert!(!s.factor_dense(&k, 0.));
        assert!(s.refactor(&k) && s.use_dense && s.fallback.is_none());
        assert_eq!(s.retry_shift, shift);
        assert_eq!(k.nzval, original);
        assert_eq!(s.h_tiles.as_ref().unwrap()[0][0][0], (1. + shift).sqrt());
        let cones = CompositeCone::new(&[]);
        let mut direct = DirectLDLKKTSolver::new(&k, &CscMatrix::zeros((0, n)), &cones, 0, n, &cfg);
        assert!(direct.update(&cones, &cfg));
        assert_eq!(direct.linear_solver_info().name, "dense_block");
        direct.setrhs(&rhs, &[]);
        assert!(direct.solve(Some(&mut x), None, &cfg));
        assert!(direct.counters().refinements > 0);
        assert!(residual(&x) <= tol);

        // A finite answer in the nearly null direction is not a certificate.
        let mut bad = vec![0.; n];
        bad[3] = 1.;
        direct.setrhs(&bad, &[]);
        let saved = x.clone();
        assert!(!direct.solve(Some(&mut x), None, &cfg));
        assert_eq!(x, saved);
    }

    #[test]
    fn dense_retry_shifts_both_signs_and_rearms_after_sparse_fallback() {
        // H = I, B = 0, C = fragile_spd. Exercise the large allocation
        // policy without putting gigabytes in the normal test suite.
        let mut k = fragile_spd(4);
        k.colptr.insert(0, 0);
        for c in &mut k.colptr[1..] {
            *c += 1;
        }
        for i in &mut k.rowval {
            *i += 1;
        }
        for a in &mut k.nzval {
            *a = -*a;
        }
        k.rowval.insert(0, 0);
        k.nzval.insert(0, 1.);
        k.m += 1;
        k.n += 1;
        let mut s = DenseBlockSolver::new(&k, &[1, -1, -1, -1, -1], &CoreSettings::default(), 1);
        s.large = true;
        assert!(!s.factor_dense(&k, 0.));
        assert!(s.refactor(&k) && s.use_dense && s.fallback.is_none());
        assert!(s.retry_shift > 0.);
        assert_eq!(s.s[0], (1. + s.retry_shift).sqrt());
        assert_eq!(s.h[0], s.s[0]);
        // A genuinely indefinite leading block must exhaust the cap.
        k.nzval[0] = -4.;
        assert!(s.refactor(&k));
        assert!(!s.use_dense && s.fallback.is_some() && !s.requires_residual_check());
        assert!(s.h.is_empty() && s.y.is_empty() && s.s.is_empty() && s.tiles.is_empty());
        k.nzval[0] = 1.;
        for j in 1..k.n {
            let end = k.colptr[j + 1];
            k.nzval[k.colptr[j]..end - 1].fill(0.);
            k.nzval[end - 1] = -1.;
        }
        assert!(s.refactor(&k) && s.use_dense && s.fallback.is_none());
        assert!(!s.requires_residual_check());
        assert_eq!((s.h[0], s.s[0]), (1., 1.));
    }

    #[test]
    fn dense_block_updates_and_fallback() {
        let mut k = CscMatrix::new(
            4,
            4,
            vec![0, 1, 3, 6, 10],
            vec![0, 0, 1, 0, 1, 2, 0, 1, 2, 3],
            vec![4., 1., 3., 1., 2., -3., 2., -1., -0.5, -2.],
        );
        let mut s = DenseBlockSolver::new(&k, &[1, 1, -1, -1], &CoreSettings::default(), 2);
        check(&mut s, &k);
        assert!(s.use_dense);
        k.nzval[0] *= 2.;
        s.scale_values(&[0], 2.);
        k.nzval[2] += 0.5;
        s.update_values(&[2], &[k.nzval[2]]);
        check(&mut s, &k);
        // H indefinite but full K invertible: sparse fallback and later recovery.
        k.nzval[0] = -4.;
        s.update_values(&[0], &[-4.]);
        assert!(!s.factor_dense(&k, 0.));
        assert!(s.refactor(&k));
        assert!(!s.use_dense);
        k.nzval[0] = 5.;
        s.update_values(&[0], &[5.]);
        check(&mut s, &k);
        assert!(s.use_dense);
        k.nzval[0] = -5.;
        s.update_values(&[0], &[-5.]);
        k.nzval[3] *= 0.5;
        s.scale_values(&[3], 0.5);
        k.nzval[9] -= 1.;
        s.update_values(&[9], &[k.nzval[9]]);
        assert!(s.refactor(&k));
        assert!(!s.use_dense);
        let mut fresh = DenseBlockSolver::new(&k, &s.signs, &s.settings, 2);
        assert!(fresh.refactor(&k));
        let mut b = vec![1., 2., 3., 4.];
        let mut b2 = b.clone();
        let mut x = vec![0.; 4];
        let mut x2 = x.clone();
        s.solve(&k, &mut x, &mut b);
        fresh.solve(&k, &mut x2, &mut b2);
        assert_eq!(x, x2);
    }
    fn dense_fixture(n: usize, m: usize) -> (CscMatrix<f64>, Vec<i8>) {
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let total = n + m;
        let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..total {
            for i in 0..=j {
                let v = if i == j {
                    if j < n {
                        n as f64
                    } else {
                        -(m as f64)
                    }
                } else if (i < n) == (j < n) || i < n {
                    next() * 0.1
                } else {
                    0.
                };
                rows.push(i);
                cols.push(j);
                vals.push(v);
            }
        }
        let k = CscMatrix::new_from_triplets(total, total, rows, cols, vals);
        let signs: Vec<i8> = (0..total).map(|i| if i < n { 1 } else { -1 }).collect();
        (k, signs)
    }

    #[test]
    #[ignore = "launch on at least two MPI ranks"]
    fn mpi_probe_two_rank_dense_panels() {
        let mpi = crate::MpiContext::initialize();
        assert!(mpi.size() >= 2);
        // More ranks than trailing tiles, a short last tile and a short last RHS panel.
        let (n, m) = (1024 + 5, mpi.size() * RHS_PANEL + 3);
        let (mut k, signs) = dense_fixture(n, m);
        let make = || {
            let mut s = DenseBlockSolver::new(&k, &signs, &CoreSettings::default(), n);
            s.h = Vec::new();
            s.h_tiles = Some(Vec::new());
            s
        };
        let mut serial = make();
        let mut shared = make();
        shared.set_pool(Some(Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap(),
        )));
        shared.set_world(mpi);
        // Nine tile columns and two workers per rank cover the pipelined
        // schedule at two ranks and the synchronous schedule at six.
        // Refactor the same storage to catch any lost or stale panel.
        for shift in [1e-7, 0.] {
            assert!(serial.factor_dense(&k, shift) && shared.factor_dense(&k, shift));
            assert_eq!(serial.h_tiles, shared.h_tiles);
            assert_eq!(serial.y, shared.y);
            assert_eq!(serial.s, shared.s);
        }
        for width in [1, 2, 3, 4] {
            let mut a: Vec<f64> = (0..n * width)
                .map(|j| ((j * 7 % 41) as f64 - 15.) / 7.)
                .collect();
            let mut b = a.clone();
            let tiles = shared.h_tiles.as_ref().unwrap();
            let pool = shared.pool.as_ref().unwrap();
            solve_tiles::<true>(tiles, n, &mut a, pool, None);
            solve_tiles::<true>(tiles, n, &mut b, pool, shared.world);
            assert!(a == b);
            solve_tiles::<false>(tiles, n, &mut a, pool, None);
            solve_tiles::<false>(tiles, n, &mut b, pool, shared.world);
            assert!(a == b);
        }
        // A packed residual covers the original matrix, including a
        // right border. Exercise both r = f - Kx and r = -Kx.
        serial.set_pool(shared.pool.clone());
        let x: Vec<_> = (0..n + m)
            .map(|j| ((j * 17 % 101) as f64 - 31.) / 19.)
            .collect();
        let f: Vec<_> = (0..n + m)
            .map(|j| ((j * 31 % 29) as f64 - 3.) / 7.)
            .collect();
        for rhs in [None, Some(f.as_slice())] {
            let mut a = vec![f64::NAN; n + m];
            let mut b = a.clone();
            let norm = serial.residual(&k, &mut a, rhs, &x).unwrap();
            assert_eq!(Some(norm), shared.residual(&k, &mut b, rhs, &x));
            assert!(a == b);
        }
        // A locally rejected input must not strand the other ranks in a panel exchange.
        let pos = k.colptr[n];
        let value = k.nzval[pos];
        if mpi.rank() == 0 {
            k.nzval[pos] = f64::NAN;
        }
        assert!(!shared.factor_dense(&k, 0.));
        k.nzval[pos] = value;
        k.nzval[0] = -1.;
        assert!(!shared.factor_dense(&k, 0.));
        k.nzval[0] = n as f64;
        assert!(shared.factor_dense(&k, 0.));
        assert_eq!(serial.h_tiles, shared.h_tiles);
        mpi.finish();
    }

    #[test]
    fn striped_border_matches_panel_order_including_short_tails() {
        let n = 197;
        let t = tile_size(n);
        let (k, _) = dense_fixture(n, 0);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut tiles = Vec::new();
        pack_upper_tiles(&k.nzval, n, t, &pool, &mut tiles);
        assert!(cholesky_tiles(n, t, &pool, &mut tiles, None, None));
        for m in [1, 4, 5, RHS_PANEL, RHS_PANEL + 1, BORDER_STRIPE + 7] {
            let mut a: Vec<f64> = (0..n * m).map(|j| (j % 179) as f64 / 17.).collect();
            let mut b = a.clone();
            solve_tiles::<true>(&tiles, n, &mut a, &pool, None);
            solve_border_rows(&tiles, n, &mut b, &pool);
            assert!(a == b, "different border solve at {m} columns");
        }
    }

    #[test]
    fn implicit_rows_preserve_shifts_residuals_and_sparse_recovery() {
        let (n, m) = (133, 3);
        let (mut full, signs) = dense_fixture(n, m);
        // Isolate the pivot so the fallback's small dynamic replacement
        // cannot itself make the rest of this synthetic system overflow.
        for j in 1..full.n {
            full.nzval[full.colptr[j]] = 0.;
        }
        let prefix = full.colptr[n];
        let mut ptr: Vec<_> = (0..=n).collect();
        ptr.extend(full.colptr[n + 1..].iter().map(|&p| p - prefix + n));
        let mut rows: Vec<_> = (0..n).collect();
        rows.extend_from_slice(&full.rowval[prefix..]);
        let mut values: Vec<_> = (1..=n).map(|j| full.nzval[full.colptr[j] - 1]).collect();
        values.extend_from_slice(&full.nzval[prefix..]);
        let mut border = CscMatrix::new(n + m, n + m, ptr, rows, values);
        let cfg = CoreSettings::default();
        let mut solver = DenseBlockSolver::from_upper(&border, &signs, &cfg, n, true);
        let mut reference = DenseBlockSolver::new(&full, &signs, &cfg, n);
        reference.h_tiles = Some(Vec::new());
        reference.h.clear();
        reference.large = true;
        let original = full.nzval[..prefix].to_vec();
        let rhs = vec![1.; n + m];
        for &(shift, dense) in &[(0.01, true), (-200., false), (0., true)] {
            solver
                .packed_schur_mut()
                .unwrap()
                .1
                .copy_from_slice(&original);
            border.nzval[0] = original[0] + shift;
            full.nzval[0] = border.nzval[0];
            let expected = reference.refactor(&full);
            assert_eq!(solver.refactor(&border), expected, "shift={shift}");
            assert!(expected, "explicit CSC failed at shift={shift}");
            assert_eq!(solver.use_dense, dense);
            assert_eq!(reference.use_dense, dense);
            assert_eq!(solver.fallback.is_none(), dense);
            assert_eq!(solver.packed_schur_mut().unwrap().1, original);
            border.nzval[0] = original[0];
            full.nzval[0] = original[0];
            let (mut x, mut y) = (vec![0.; n + m], vec![0.; n + m]);
            solver.solve(&border, &mut x, &mut rhs.clone());
            reference.solve(&full, &mut y, &mut rhs.clone());
            assert_eq!(x, y);
            for b in [Some(&rhs[..]), None] {
                let (mut r, mut q) = (vec![0.; n + m], vec![0.; n + m]);
                let norm = solver.residual(&border, &mut r, b, &x).unwrap();
                assert_eq!(Some(norm), reference.residual(&full, &mut q, b, &x));
                assert_eq!(r, q);
            }
        }
    }

    #[test]
    fn dense_block_factor_is_thread_invariant() {
        // Leading block above the tiling threshold and a border above it too:
        // with and without a pool the factor runs the same tiles.
        let (n, m) = (2 * TILE + 9, 2 * TILE + 3);
        let total = n + m;
        let (k, signs) = dense_fixture(n, m);
        let settings = CoreSettings::default();
        let run = |threads: usize, compact: bool| {
            let mut s = DenseBlockSolver::new(&k, &signs, &settings, n);
            // Exercise the large storage layout at a non-aligned size,
            // including a border wider than one triangular solve panel.
            if compact {
                s.h = Vec::new();
                s.h_tiles = Some(Vec::new());
            }
            if threads > 1 {
                s.set_pool(Some(Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap(),
                )));
            }
            assert!(s.refactor(&k) && s.use_dense);
            let mut b: Vec<f64> = (0..2 * total).map(|i| (i as f64 - 37.) / 31.).collect();
            let mut x = vec![0.; 2 * total];
            s.solve_many(&k, &mut x, &mut b, 2);
            let mut u = vec![0.; total];
            let mut r = vec![0.; total];
            s.solve(&k, &mut u, &mut b[..total]);
            assert!(s.residual(&k, &mut r, Some(&b[..total]), &u).unwrap() < 1e-10);
            if compact {
                assert!(s.h.is_empty() && s.fallback.is_none());
                let (mut wide, mut out) = (b.repeat(3), vec![0.; total * 6]);
                let mut wide_r = vec![0.; total];
                s.solve_many(&k, &mut out, &mut wide, 6);
                for (xi, bi) in out.chunks(total).zip(wide.chunks(total)) {
                    assert!(s.residual(&k, &mut wide_r, Some(bi), xi).unwrap() < 1e-10);
                }
                x.extend(out);
            }
            (s.h, s.y, s.s, x, u, r)
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for compact in [false, true] {
            let (h1, y1, s1, x1, u1, r1) = run(1, compact);
            for threads in [2, 5] {
                let (h, y, s, x, u, r) = run(threads, compact);
                assert_eq!(bits(&h1), bits(&h));
                assert_eq!(bits(&y1), bits(&y));
                assert_eq!(bits(&s1), bits(&s));
                assert_eq!(bits(&x1), bits(&x));
                assert_eq!(bits(&u1), bits(&u));
                assert_eq!(bits(&r1), bits(&r));
            }
        }
    }

    #[test]
    fn tiled_potrf_matches_lapack_and_is_thread_invariant() {
        let n = 2 * TILE + 45;
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let b: Vec<f64> = (0..n * n).map(|_| next()).collect();
        let mut a = vec![0.; n * n];
        for j in 0..n {
            for i in 0..=j {
                a[i + j * n] = (0..n).map(|k| b[k + i * n] * b[k + j * n]).sum::<f64>()
                    + if i == j { n as f64 } else { 0. };
            }
        }
        let mut reference = a.clone();
        let mut info = 0;
        unsafe { lapack::dpotrf(b'U', n as i32, &mut reference, n as i32, &mut info) };
        assert_eq!(info, 0);
        let factor = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut u = a.clone();
            assert!(tiled_potrf(
                &mut u,
                n,
                tile_size(n),
                &pool,
                &mut Vec::new(),
                None
            ));
            u
        };
        let (two, five) = (factor(2), factor(5));
        assert!(two
            .iter()
            .zip(&five)
            .all(|(x, y)| x.to_bits() == y.to_bits()));
        for j in 0..n {
            for i in 0..=j {
                let (x, y) = (two[i + j * n], reference[i + j * n]);
                assert!(
                    (x - y).abs() <= 1e-12 * y.abs().max(1.),
                    "({i},{j}) {x} vs {y}"
                );
            }
        }
        let mut indefinite = a.clone();
        indefinite[(n - 1) * (n + 1)] = -1e6;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        assert!(!tiled_potrf(
            &mut indefinite,
            n,
            tile_size(n),
            &pool,
            &mut Vec::new(),
            None
        ));
    }
    #[test]
    fn dense_block_replaces_tiny_pivot() {
        // A tiny pivot takes the dynamic rule inside the dense factor
        // (as in the sparse LDL) instead of forcing the sparse fallback.
        let k = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![1e-30]);
        let settings = CoreSettings::default();
        let mut s = DenseBlockSolver::new(&k, &[1], &settings, 1);
        assert!(s.factor_dense(&k, 0.));
        assert_eq!(s.h[0], settings.dynamic_regularization_delta.sqrt());
        // Without the rule it is still rejected.
        let mut off = settings.clone();
        off.dynamic_regularization_enable = false;
        let k = CscMatrix::new(1, 1, vec![0, 1], vec![0], vec![-1e-30]);
        let mut s = DenseBlockSolver::new(&k, &[1], &off, 1);
        assert!(!s.factor_dense(&k, 0.));
    }

    #[test]
    fn tiled_dynamic_pivot_matches_serial_rerun() {
        // Rank-deficient PSD H: rounding-level pivots get the rule in both
        // the pooled tiles and the serial rerun, with the same factor.
        let n = 2 * TILE + 7;
        let r = 40;
        let g: Vec<f64> = (0..n * r)
            .map(|i| ((i * 37 % 101) as f64 - 50.) / 50.)
            .collect();
        let mut h = vec![0.; n * n];
        for j in 0..n {
            for i in 0..=j {
                h[i + j * n] = (0..r).map(|t| g[i * r + t] * g[j * r + t]).sum();
            }
        }
        let rule = Some((1e-13, 2e-7));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let mut a = h.clone();
        assert!(tiled_potrf(
            &mut a,
            n,
            tile_size(n),
            &pool,
            &mut Vec::new(),
            rule
        ));
        let mut b = h.clone();
        assert!(tiled_potrf(
            &mut b,
            n,
            tile_size(n),
            serial_pool(),
            &mut Vec::new(),
            rule
        ));
        assert_eq!(a, b);
        assert!((0..n).all(|i| a[i + i * n] > 0.));
    }
}
