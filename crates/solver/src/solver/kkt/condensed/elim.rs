//! Eliminated orthant and small second-order cone panels and Schur accumulation.

use super::*;

/// Second-order cones up to this dimension are eliminated into the Schur
/// complement through their explicit `W⁻¹` instead of being retained.
pub(super) fn eliminated_soc(dim: usize) -> bool {
    dim <= 16
}

/// Small non-sampled PSD cones (2×2 -> 3 svec rows) are eliminated through
/// their explicit 3×3 `W⁻¹` map into the batched `ElimPanel`, avoiding
/// per-block `PsdBlock` allocations, serial/contended dispatch, and
/// separate tiny Schur accumulations.
pub(super) fn eliminated_psd(n: usize) -> bool {
    n == 2
}

/// Exact 3×3 matrix `M` representing `X ↦ svec(A · smat(X) · Aᵀ)` for a 2×2
/// matrix `A = [[a00, a01], [a10, a11]]` (column-major `[a00, a10, a01, a11]`).
#[inline]
pub(super) fn psd2_map<T: FloatT>(a00: T, a10: T, a01: T, a11: T, sqrt2: T) -> [[T; 3]; 3] {
    let m11 = if T::IS_MPFR {
        T::dot_slices(&[a00, a01], &[a11, a10])
    } else {
        a00.mul_add(a11, a01 * a10)
    };
    [
        [a00 * a00, sqrt2 * (a00 * a01), a01 * a01],
        [sqrt2 * (a00 * a10), m11, sqrt2 * (a01 * a11)],
        [a10 * a10, sqrt2 * (a10 * a11), a11 * a11],
    ]
}

/// Apply `H = WᵀW` (`inverse = false`) or `H⁻¹ = W⁻ᵀW⁻¹` (`inverse = true`)
/// for an eliminated 2×2 PSD cone in factored form (18 multiplies, zero
/// workspace allocations, never squaring `cond(R)`).
#[inline]
pub(super) fn apply_psd2<T: FloatT>(
    r: &[T; 4],
    rinv: &[T; 4],
    y: &mut [T],
    x: &[T],
    inverse: bool,
) {
    let sqrt2 = T::SQRT_2();
    // Column-major 2×2: [a00, a10, a01, a11].
    // inverse: A = Rinv; forward: A = Rᵀ => [r[0], r[2], r[1], r[3]].
    let m = if inverse {
        psd2_map(rinv[0], rinv[1], rinv[2], rinv[3], sqrt2)
    } else {
        psd2_map(r[0], r[2], r[1], r[3], sqrt2)
    };
    let (x0, x1, x2) = (x[0], x[1], x[2]);
    let t0 = crate::algebra::fast_fma(
        m[0][2],
        x2,
        crate::algebra::fast_fma(m[0][1], x1, m[0][0] * x0),
    );
    let t1 = crate::algebra::fast_fma(
        m[1][2],
        x2,
        crate::algebra::fast_fma(m[1][1], x1, m[1][0] * x0),
    );
    let t2 = crate::algebra::fast_fma(
        m[2][2],
        x2,
        crate::algebra::fast_fma(m[2][1], x1, m[2][0] * x0),
    );
    // y = Mᵀ * t
    y[0] = crate::algebra::fast_fma(
        m[2][0],
        t2,
        crate::algebra::fast_fma(m[1][0], t1, m[0][0] * t0),
    );
    y[1] = crate::algebra::fast_fma(
        m[2][1],
        t2,
        crate::algebra::fast_fma(m[1][1], t1, m[0][1] * t0),
    );
    y[2] = crate::algebra::fast_fma(
        m[2][2],
        t2,
        crate::algebra::fast_fma(m[1][2], t1, m[0][2] * t0),
    );
}

/// Eliminated rows `B` of orthants (`A_r/w_r`) and small second-order cones
/// (`W⁻¹A_k`), whose Schur contribution is `BᵀB`. Columns present in at least
/// half of the rows form a dense panel handled by one SYRK; every other
/// product goes through a precomputed per-position plan. Binary64 long rows
/// may instead form their own row panel (`RowPanel`).
fn scatter_upper_gram<T: FloatT>(
    gram: &Matrix<T>,
    d: usize,
    out: &[usize],
    schur: &mut [T],
    mpi: Option<(&mut [T], &mut [T], Option<&rayon::ThreadPool>)>,
) {
    if let Some((local_tri, total_tri, pool)) = mpi {
        let world = crate::mpi::World::get().unwrap();
        let mut p = 0;
        for c in 0..d {
            for i in 0..=c {
                local_tri[p] = gram[(i, c)];
                p += 1;
            }
        }
        world.allreduce_sum_ordered(local_tri, total_tri, pool);
        for (p, &v) in total_tri.iter().enumerate() {
            schur[out[p]] += v;
        }
    } else {
        let mut p = 0;
        for c in 0..d {
            for i in 0..=c {
                schur[out[p]] += gram[(i, c)];
                p += 1;
            }
        }
    }
}

/// Reusable upper-triangle Gram workspace owned by [`EliminatedRows`] and
/// shared sequentially by `FixedRows`, `SocPanel`, and the ordinary `panel`.
///
/// Allocation of the MPI triangle buffers is decoupled from whether a given
/// accumulation performs an MPI reduction: each caller passes its own
/// `sharded` flag to [`Self::add_upper`].
pub(super) struct GramWorkspace<T> {
    gram: Matrix<T>,
    local_tri: Vec<T>,
    total_tri: Vec<T>,
}

impl<T: FloatT> GramWorkspace<T> {
    fn new(d: usize, need_gram: bool, need_mpi: bool) -> Self {
        let gram = if d > 0 && need_gram {
            Matrix::zeros((d, d))
        } else {
            Matrix::zeros((0, 0))
        };
        let tri_len = if need_mpi { d * (d + 1) / 2 } else { 0 };
        Self {
            gram,
            local_tri: vec![T::zero(); tri_len],
            total_tri: vec![T::zero(); tri_len],
        }
    }

    /// Compute one upper-triangle Gram contribution into the shared scratch
    /// matrix and immediately scatter-add it into `schur` (with ordered MPI
    /// reduction iff `sharded` is true).
    fn add_upper(
        &mut self,
        k: usize,
        sharded: bool,
        out: &[usize],
        schur: &mut [T],
        pool: Option<&rayon::ThreadPool>,
        write: impl FnOnce(&mut [T]),
    ) {
        let d = self.gram.ncols();
        if d == 0 {
            if sharded {
                scatter_upper_gram(
                    &self.gram,
                    0,
                    out,
                    schur,
                    Some((&mut self.local_tri, &mut self.total_tri, pool)),
                );
            }
            return;
        }
        if k == 0 {
            if !sharded {
                return;
            }
            self.gram.data_mut().fill(T::zero());
        } else {
            write(self.gram.data_mut());
        }
        let mpi = sharded.then_some((
            self.local_tri.as_mut_slice(),
            self.total_tri.as_mut_slice(),
            pool,
        ));
        scatter_upper_gram(&self.gram, d, out, schur, mpi);
    }
}

pub(super) struct EliminatedRows<T> {
    /// Per source block: orthant rows or one SOC; entries index `values`.
    pub(super) sources: Vec<Source>,
    pub(super) values: Vec<T>,
    /// Virtual rows as `values` ranges, with their columns.
    pub(super) rows: Vec<(usize, usize)>,
    pub(super) wide: Option<RowPanel<T>>,
    pub(super) dense: Vec<usize>,
    /// Panel cells `(row + slot·rows, value index)` of the dense entries of
    /// rows that also have sparse entries (their values feed the plan too)
    /// and of every cone row.
    pub(super) cells: Vec<(usize, usize)>,
    /// Panel cell of each value index (`usize::MAX` off the panel), and
    /// whether a virtual row lies entirely in the panel (written directly).
    pub(super) cell_of: Vec<usize>,
    pub(super) panel_only: Vec<bool>,
    pub(super) panel: Matrix<T>,
    pub(super) gram_work: GramWorkspace<T>,
    pub(super) out: Vec<usize>,
    pub(super) plan: OrthantPlan,
    /// Wide precision: panel-only orthant rows keep their constant A rows and
    /// enter as `Aᵀdiag(1/w²)A` with cached residues.
    pub(super) fixed: Option<FixedRows<T>>,
    /// Wide precision: panel-only eliminated SOC blocks keep their constant
    /// row-major A rows, form `B_k = W_k⁻¹A_k` in parallel, and sum `BᵀB`
    /// through one exact row-major residue SYRK.
    pub(super) soc_panel: Option<SocPanel<T>>,
}

pub(super) struct FixedRows<T> {
    /// `(block, orthant row)` of each fixed row owned by this rank.
    pub(super) w_index: Vec<(usize, usize)>,
    /// True for EVERY fixed row across all ranks (so `Source::Orthant` skips it).
    pub(super) member: Vec<bool>,
    /// True only for fixed rows owned by this rank (written into `a`).
    pub(super) owned_member: Vec<bool>,
    /// Column-major `fixed rows × panel columns` copy of A (filled on first
    /// assembly; the solver rebuilds this plan when A changes).
    pub(super) a: Vec<T>,
    pub(super) weights: Vec<T>,
    pub(super) cache: ResidueCache,
    pub(super) filled: bool,
    pub(super) sharded: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PanelBlockKind {
    Soc,
    /// A 3D second-order cone whose first row in `A` is a scalar multiple of
    /// row 1 (`a_0 = rho * a_1` with `|rho| < 1`), covering both constant-`s_0`
    /// discs (`rho = 0`, e.g. `|1 + i g.a| <= 1`) and Lorentz-boosted unitarity
    /// discs (`rho = -(gamma^-2 - 1)/(gamma^-2 + 1)`). Compressed to 2 panel
    /// rows via the exact closed-form 2×2 Cholesky factor of `Pᵀ W⁻² P`.
    Soc3Rank2,
    Psd2,
}

pub(super) struct SocPanelBlock<T> {
    pub(super) kind: PanelBlockKind,
    pub(super) block: usize,
    pub(super) dim: usize,
    pub(super) width: usize,
    /// For `Soc3Rank2`: exact ratio `rho` with `a_0 = rho * a_1` (`0` when row 0 is empty),
    /// and precomputed `one_minus_rho2 = (1 - rho) * (1 + rho) > 0`.
    pub(super) rho: T,
    pub(super) one_minus_rho2: T,
    /// Panel column slot of each local column (`None` after fill when every
    /// `0..d` panel column is active).
    pub(super) col_slots: Option<Vec<u32>>,
    /// A-matrix value indices (`dim × width`, row-major); released after fill.
    pub(super) positions: Vec<usize>,
}

pub(super) struct SocPanel<T> {
    pub(super) blocks: Vec<SocPanelBlock<T>>,
    pub(super) k: usize,
    pub(super) uniform_dim: Option<usize>,
    /// Row-major `k × d` copy of constant A rows (filled on first assembly).
    pub(super) a_rows: Vec<T>,
    /// Row-major `k × d` workspace for `B_k = W_k⁻¹A_k`.
    pub(super) b_rows: Vec<T>,
    pub(super) filled: bool,
    /// True when blocks are distributed across MPI ranks (`world.size() > 1`).
    pub(super) sharded: bool,
    /// Row offset inside `a_rows` and global row start of each block (for
    /// contiguous `A*x`), plus sorted global row indices not covered by this panel.
    pub(super) block_row_offsets: Vec<usize>,
    pub(super) block_global_starts: Vec<usize>,
    pub(super) non_panel_rows: Vec<usize>,
    #[cfg(feature = "cuda")]
    pub(super) gpu_panel: Option<sdpx_cuda::GpuSocPanel>,
    #[cfg(feature = "cuda")]
    pub(super) gpu_panel_failed: bool,
    #[cfg(feature = "cuda")]
    pub(super) gpu_mat_off: Vec<i32>,
    #[cfg(feature = "cuda")]
    pub(super) gpu_m_buf: Vec<T>,
}

#[inline]
pub(super) fn scale_psd2_panel_block<T: FloatT>(
    blk: &SocPanelBlock<T>,
    rinv: &[T; 4],
    sqrt2: T,
    a_blk: &[T],
    b_blk: &mut [T],
    d: usize,
) {
    let m = psd2_map(rinv[0], rinv[1], rinv[2], rinv[3], sqrt2);
    let (a0, rest) = a_blk.split_at(d);
    let (a1, a2) = rest.split_at(d);
    let (b0, rest) = b_blk.split_at_mut(d);
    let (b1, b2) = rest.split_at_mut(d);
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);
    let mut apply_col = |c: usize| {
        let v0 = a0[c];
        let v1 = a1[c];
        let v2 = a2[c];
        b0[c] = crate::algebra::fast_fma(m02, v2, crate::algebra::fast_fma(m01, v1, m00 * v0));
        b1[c] = crate::algebra::fast_fma(m12, v2, crate::algebra::fast_fma(m11, v1, m10 * v0));
        b2[c] = crate::algebra::fast_fma(m22, v2, crate::algebra::fast_fma(m21, v1, m20 * v0));
    };
    match &blk.col_slots {
        None => {
            for c in 0..d {
                apply_col(c);
            }
        }
        Some(slots) => {
            for &s in slots {
                apply_col(s as usize);
            }
        }
    }
}

#[inline]
pub(super) fn scale_soc3_rank2_panel_block<T: FloatT>(
    blk: &SocPanelBlock<T>,
    w: &[T],
    eta: T,
    a_blk: &[T],
    b_blk: &mut [T],
    d: usize,
) {
    // For a 3D SOC with `A_k = [rho*a1; a1; a2] = P [a1; a2]`, `|rho| <= 1`:
    //   Pᵀ W⁻² P = η⁻² [[(1 - rho²) + 2 u1², 2 u1 u2], [2 u1 u2, 1 + 2 u2²]] = Lᵀ L
    // where `u1 = rho * w0 - w1`, `u2 = -w2`, `c = (1 - rho)(1 + rho) >= 0`.
    // When `c > 0`:
    //   l00 = sqrt(c + 2 u1²),  l01 = (2 u1 u2) / l00,
    //   l11 = sqrt(c * (1 + 2 u2²) + 2 u1²) / l00.
    // When `c == 0` (exact paraboloid limit `|rho| == 1`):
    //   u1 is strictly nonzero (`w0 > |w1|`) and computed subtraction-free via
    //   `w0 ± w1 = (1 + w2²) / (w0 ∓ w1)`, giving `l00 = sqrt(2)|u1|`,
    //   `l01 = sgn(u1) sqrt(2) u2`, `l11 = 1`.
    let inv = eta.recip();
    let two: T = (2.0).as_T();
    let u2 = -w[2];
    let c = blk.one_minus_rho2;
    let (l00, l01, l11) = if c == T::zero() {
        let u1 = if blk.rho < T::zero() {
            // rho == -1 => u1 = -(w0 + w1)
            if w[1] < T::zero() {
                -((T::one() + w[2] * w[2]) / (w[0] - w[1]))
            } else {
                -(w[0] + w[1])
            }
        } else {
            // rho == +1 => u1 = w0 - w1
            if w[1] > T::zero() {
                (T::one() + w[2] * w[2]) / (w[0] + w[1])
            } else {
                w[0] - w[1]
            }
        };
        let sqrt2 = T::SQRT_2();
        let l00 = sqrt2 * u1.abs();
        let l01 = if u1 < T::zero() {
            -(sqrt2 * u2)
        } else {
            sqrt2 * u2
        };
        (l00, l01, T::one())
    } else {
        let u1 = if blk.rho == T::zero() {
            -w[1]
        } else {
            blk.rho * w[0] - w[1]
        };
        let u1sq2 = two * (u1 * u1);
        let u2sq2 = two * (u2 * u2);
        let l00 = (c + u1sq2).sqrt();
        let l00_inv = l00.recip();
        let l01 = (two * u1 * u2) * l00_inv;
        let l11 = (c * (T::one() + u2sq2) + u1sq2).sqrt() * l00_inv;
        (l00, l01, l11)
    };
    let s00 = l00 * inv;
    let s01 = l01 * inv;
    let s11 = l11 * inv;

    let (a1, a2) = a_blk.split_at(d);
    let (b0, b1) = b_blk.split_at_mut(d);
    let mut apply_col = |c_idx: usize| {
        let v1 = a1[c_idx];
        let v2 = a2[c_idx];
        b0[c_idx] = crate::algebra::fast_fma(s01, v2, s00 * v1);
        b1[c_idx] = s11 * v2;
    };
    match &blk.col_slots {
        None => {
            for c_idx in 0..d {
                apply_col(c_idx);
            }
        }
        Some(slots) => {
            for &s in slots {
                apply_col(s as usize);
            }
        }
    }
}

#[inline]
pub(super) fn scale_soc_panel_block<T: FloatT>(
    blk: &SocPanelBlock<T>,
    w: &[T],
    eta: T,
    a_blk: &[T],
    b_blk: &mut [T],
    d: usize,
) {
    // W⁻¹ = η⁻¹[w0, -w1ᵀ; -w1, I + w1w1ᵀ/(1+w0)], column by column.
    let inv = eta.recip();
    let tail = (T::one() + w[0]).recip();
    if blk.dim == 4 {
        let (w0, w1, w2, w3) = (w[0], w[1], w[2], w[3]);
        let (a0, rest) = a_blk.split_at(d);
        let (a1, rest) = rest.split_at(d);
        let (a2, a3) = rest.split_at(d);
        let (b0, rest) = b_blk.split_at_mut(d);
        let (b1, rest) = rest.split_at_mut(d);
        let (b2, b3) = rest.split_at_mut(d);
        let mut apply_col = |c: usize| {
            let v0 = a0[c];
            let v1 = a1[c];
            let v2 = a2[c];
            let v3 = a3[c];
            let t = crate::algebra::fast_fma(w3, v3, crate::algebra::fast_fma(w2, v2, w1 * v1));
            b0[c] = (w0 * v0 - t) * inv;
            let shift = t * tail - v0;
            b1[c] = crate::algebra::fast_fma(w1, shift, v1) * inv;
            b2[c] = crate::algebra::fast_fma(w2, shift, v2) * inv;
            b3[c] = crate::algebra::fast_fma(w3, shift, v3) * inv;
        };
        match &blk.col_slots {
            None => {
                for c in 0..d {
                    apply_col(c);
                }
            }
            Some(slots) => {
                for &s in slots {
                    apply_col(s as usize);
                }
            }
        }
        return;
    }
    let dim = blk.dim;
    let w0 = w[0];
    let mut apply_col = |c: usize| {
        let a0 = a_blk[c];
        let mut t = T::zero();
        for r in 1..dim {
            t = crate::algebra::fast_fma(w[r], a_blk[r * d + c], t);
        }
        b_blk[c] = (w0 * a0 - t) * inv;
        let shift = t * tail - a0;
        for r in 1..dim {
            b_blk[r * d + c] = crate::algebra::fast_fma(w[r], shift, a_blk[r * d + c]) * inv;
        }
    };
    match &blk.col_slots {
        None => {
            for c in 0..d {
                apply_col(c);
            }
        }
        Some(slots) => {
            for &s in slots {
                apply_col(s as usize);
            }
        }
    }
}

pub(super) enum Source {
    /// Orthant block `block`: row `r` uses `positions[r]` (A positions).
    Orthant {
        block: usize,
        first: usize,
        positions: Vec<Vec<usize>>,
    },
    /// SOC block `block` with `dim` rows over the union of its columns;
    /// `positions[r·width + c]` is the A position or `usize::MAX`.
    Soc {
        block: usize,
        first: usize,
        width: usize,
        positions: Vec<usize>,
    },
    /// Eliminated 2×2 PSD block `block` (3 svec rows) over its column union.
    Psd2 {
        block: usize,
        first: usize,
        width: usize,
        positions: Vec<usize>,
    },
}

/// Detect whether a 3D SOC block has `a_0 = rho * a_1` across all columns
/// with `|rho| <= 1`. Returns `Some((rho, 1 - rho^2))`.
///
/// For `|rho| == 1` we require exact signed equality across every column so
/// row 0 is never discarded when it differs from `±row 1`.
fn detect_soc3_rank2<T: FloatT>(positions: &[usize], width: usize, a: &[T]) -> Option<(T, T)> {
    let row0 = &positions[..width];
    let row1 = &positions[width..2 * width];
    let get = |q: usize| if q == usize::MAX { T::zero() } else { a[q] };
    if row0.iter().all(|&q| q == usize::MAX) {
        return Some((T::zero(), T::one()));
    }
    // Pick the largest-magnitude entry of row 1 as pivot to estimate rho.
    let mut piv_c = usize::MAX;
    let mut piv_v = T::zero();
    for c in 0..width {
        let v = get(row1[c]).abs();
        if v > piv_v {
            piv_v = v;
            piv_c = c;
        }
    }
    if piv_c == usize::MAX || piv_v == T::zero() {
        return None;
    }
    let rho = get(row0[piv_c]) / get(row1[piv_c]);
    if !rho.is_finite() || rho.abs() > T::one() {
        return None;
    }
    if rho == T::one() {
        if (0..width).any(|c| get(row0[c]) != get(row1[c])) {
            return None;
        }
        return Some((rho, T::zero()));
    }
    if rho == -T::one() {
        if (0..width).any(|c| get(row0[c]) != -get(row1[c])) {
            return None;
        }
        return Some((rho, T::zero()));
    }
    let one_minus_rho2 = (T::one() - rho) * (T::one() + rho);
    if !(one_minus_rho2 > T::epsilon() * (1e6).as_T()) {
        return None;
    }
    let tol = T::epsilon() * (32.0).as_T();
    for c in 0..width {
        let v0 = get(row0[c]);
        let v1 = get(row1[c]);
        let pred = rho * v1;
        let diff = (v0 - pred).abs();
        let scale = T::max(v0.abs(), pred.abs());
        if diff > tol * scale {
            return None;
        }
    }
    Some((rho, one_minus_rho2))
}

impl<T: FloatT> EliminatedRows<T> {
    pub(super) fn new(
        blocks: &[Block<T>],
        a_values: &[T],
        position: impl Fn(usize, usize) -> usize + Sync,
        pool: Option<&rayon::ThreadPool>,
    ) -> Self {
        let (mut sources, mut rows, mut cols) = (Vec::new(), Vec::new(), Vec::new());
        let mut orthant_of: Vec<Option<(usize, usize)>> = Vec::new();
        for (bi, block) in blocks.iter().enumerate() {
            match &block.scaling {
                Scaling::Orthant { rows: entries, .. } => {
                    let first = rows.len();
                    for (r, row) in entries.iter().enumerate() {
                        rows.push((cols.len(), cols.len() + row.len()));
                        cols.extend(row.iter().map(|&(j, _)| j));
                        orthant_of.push(Some((bi, r)));
                    }
                    let positions = entries
                        .iter()
                        .map(|row| row.iter().map(|&(_, q)| q).collect())
                        .collect();
                    sources.push(Source::Orthant {
                        block: bi,
                        first,
                        positions,
                    });
                }
                Scaling::SocElim { rows: entries, .. } => {
                    let mut union: Vec<usize> = entries.iter().flatten().map(|&(j, _)| j).collect();
                    union.sort_unstable();
                    union.dedup();
                    let width = union.len();
                    let mut positions = vec![usize::MAX; entries.len() * width];
                    for (r, row) in entries.iter().enumerate() {
                        for &(j, q) in row {
                            positions[r * width + union.binary_search(&j).unwrap()] = q;
                        }
                    }
                    let first = rows.len();
                    for _ in 0..entries.len() {
                        rows.push((cols.len(), cols.len() + width));
                        cols.extend(&union);
                        orthant_of.push(None);
                    }
                    sources.push(Source::Soc {
                        block: bi,
                        first,
                        width,
                        positions,
                    });
                }
                Scaling::Psd2Elim { rows: entries, .. } => {
                    let mut union: Vec<usize> = entries.iter().flatten().map(|&(j, _)| j).collect();
                    union.sort_unstable();
                    union.dedup();
                    let width = union.len();
                    let mut positions = vec![usize::MAX; entries.len() * width];
                    for (r, row) in entries.iter().enumerate() {
                        for &(j, q) in row {
                            positions[r * width + union.binary_search(&j).unwrap()] = q;
                        }
                    }
                    let first = rows.len();
                    for _ in 0..entries.len() {
                        rows.push((cols.len(), cols.len() + width));
                        cols.extend(&union);
                        orthant_of.push(None);
                    }
                    sources.push(Source::Psd2 {
                        block: bi,
                        first,
                        width,
                        positions,
                    });
                }
                _ => {}
            }
        }
        let n = cols.iter().max().map_or(0, |&j| j + 1);
        // Row-panel rows take part in neither the column panel nor the plan.
        let wide = RowPanel::select(&rows, &cols, n, &position);
        let is_wide = |i: usize| wide.as_ref().is_some_and(|w| w.member[i]);
        let mut count = vec![0usize; n];
        let mut narrow = 0;
        for (i, &(start, end)) in rows.iter().enumerate() {
            if !is_wide(i) {
                narrow += 1;
                for &j in &cols[start..end] {
                    count[j] += 1;
                }
            }
        }
        // A strict majority: any two panel columns share a row, so every
        // pair `out` scatters is a structural Schur entry.
        let threshold = (narrow / 2 + 1).max(16);
        let mut dense: Vec<usize> = (0..n).filter(|&j| count[j] >= threshold).collect();
        // Zero-fill clique completion: if a few remaining columns (e.g., an
        // l=0 constant column in S-matrix bootstrap) co-occur in narrow rows
        // with EVERY column already in `dense`, adding them preserves the
        // structural Schur clique with zero fill-in while keeping 100% of
        // blocks inside `soc_panel` and enabling `d == n` row-major GEMVs.
        if !dense.is_empty() && dense.len() < n {
            let mut in_dense = vec![false; n];
            for &j in &dense {
                in_dense[j] = true;
            }
            let mut cands: Vec<usize> = (0..n).filter(|&j| !in_dense[j] && count[j] > 0).collect();
            cands.sort_unstable_by(|&a, &b| count[b].cmp(&count[a]));
            if cands.len() <= 64 {
                let mut cand_id = vec![usize::MAX; n];
                for (ci, &j) in cands.iter().enumerate() {
                    cand_id[j] = ci;
                }
                let mut cand_rows: Vec<Vec<usize>> = vec![Vec::new(); cands.len()];
                for (i, &(start, end)) in rows.iter().enumerate() {
                    if !is_wide(i) {
                        for &j in &cols[start..end] {
                            let ci = cand_id[j];
                            if ci != usize::MAX {
                                cand_rows[ci].push(i);
                            }
                        }
                    }
                }
                let mut stamp = vec![0usize; n];
                let mut cur_stamp = 0usize;
                for (ci, &j) in cands.iter().enumerate() {
                    cur_stamp += 1;
                    let mut hit = 0usize;
                    let need = dense.len();
                    for &ri in &cand_rows[ci] {
                        let (start, end) = rows[ri];
                        for &col in &cols[start..end] {
                            if in_dense[col] && stamp[col] != cur_stamp {
                                stamp[col] = cur_stamp;
                                hit += 1;
                            }
                        }
                        if hit == need {
                            break;
                        }
                    }
                    if hit == need {
                        in_dense[j] = true;
                        dense.push(j);
                    }
                }
                dense.sort_unstable();
            }
        }
        let mut slot = vec![usize::MAX; n];
        for (d, &j) in dense.iter().enumerate() {
            slot[j] = d;
        }
        let out = (0..dense.len())
            .flat_map(|c| (0..=c).map(move |i| (i, c)))
            .map(|(i, c)| position(dense[i], dense[c]))
            .collect();
        // Every product with at least one non-panel column. The triples are
        // distinct, so the pool's sort gives the serial plan; built on the
        // pool, the plan's pages also spread over its NUMA nodes.
        let plan = {
            let (slot, cols, position) = (&slot, &cols, &position);
            let products = move |&(start, end): &(usize, usize)| {
                (start..end)
                    .flat_map(move |b| (start..=b).map(move |a| (a, b)))
                    .filter(move |&(a, b)| {
                        slot[cols[a]] == usize::MAX || slot[cols[b]] == usize::MAX
                    })
                    .map(move |(a, b)| {
                        let (i, j) = (cols[a], cols[b]);
                        (position(i.min(j), i.max(j)), a as u32, b as u32)
                    })
            };
            let narrow: Vec<(usize, usize)> = rows
                .iter()
                .enumerate()
                .filter(|&(i, _)| !is_wide(i))
                .map(|(_, &r)| r)
                .collect();
            match pool.filter(|p| p.current_num_threads() > 1) {
                Some(pool) => pool.install(|| {
                    let triples = narrow.par_iter().flat_map_iter(products).collect();
                    OrthantPlan::from_triples(triples, true)
                }),
                None => {
                    OrthantPlan::from_triples(narrow.iter().flat_map(products).collect(), false)
                }
            }
        };
        let in_panel = |e: usize| slot[cols[e]] != usize::MAX;
        let panel_only: Vec<bool> = rows
            .iter()
            .enumerate()
            .map(|(i, &(start, end))| {
                !is_wide(i) && !dense.is_empty() && (start..end).all(in_panel)
            })
            .collect();
        let mut soc_row = vec![false; rows.len()];
        let mut soc_blocks = Vec::new();
        if !dense.is_empty() {
            let mut kept = Vec::with_capacity(sources.len());
            for source in sources {
                match source {
                    Source::Soc {
                        block,
                        first,
                        width,
                        positions,
                    } => {
                        let dim = if width == 0 {
                            0
                        } else {
                            positions.len() / width
                        };
                        if dim > 0 && (first..first + dim).all(|i| panel_only[i]) {
                            soc_row[first..first + dim].fill(true);
                            let (r0, r1) = rows[first];
                            let col_slots: Vec<u32> =
                                cols[r0..r1].iter().map(|&j| slot[j] as u32).collect();
                            debug_assert_eq!(col_slots.len(), width);
                            if dim == 3 {
                                if let Some((rho, one_minus_rho2)) =
                                    detect_soc3_rank2(&positions, width, a_values)
                                {
                                    soc_blocks.push(SocPanelBlock {
                                        kind: PanelBlockKind::Soc3Rank2,
                                        block,
                                        dim: 2,
                                        width,
                                        rho,
                                        one_minus_rho2,
                                        col_slots: Some(col_slots),
                                        positions: positions[width..].to_vec(),
                                    });
                                    continue;
                                }
                            }
                            soc_blocks.push(SocPanelBlock {
                                kind: PanelBlockKind::Soc,
                                block,
                                dim,
                                width,
                                rho: T::zero(),
                                one_minus_rho2: T::one(),
                                col_slots: Some(col_slots),
                                positions,
                            });
                        } else {
                            kept.push(Source::Soc {
                                block,
                                first,
                                width,
                                positions,
                            });
                        }
                    }
                    Source::Psd2 {
                        block,
                        first,
                        width,
                        positions,
                    } => {
                        let dim = if width == 0 {
                            0
                        } else {
                            positions.len() / width
                        };
                        if dim == 3 && (first..first + dim).all(|i| panel_only[i]) {
                            soc_row[first..first + dim].fill(true);
                            let (r0, r1) = rows[first];
                            let col_slots: Vec<u32> =
                                cols[r0..r1].iter().map(|&j| slot[j] as u32).collect();
                            debug_assert_eq!(col_slots.len(), width);
                            soc_blocks.push(SocPanelBlock {
                                kind: PanelBlockKind::Psd2,
                                block,
                                dim,
                                width,
                                rho: T::zero(),
                                one_minus_rho2: T::one(),
                                col_slots: Some(col_slots),
                                positions,
                            });
                        } else {
                            kept.push(Source::Psd2 {
                                block,
                                first,
                                width,
                                positions,
                            });
                        }
                    }
                    other => kept.push(other),
                }
            }
            sources = kept;
        }
        let world = crate::mpi::World::get().filter(|w| w.size() > 1);
        let soc_sharded = world.is_some_and(|w| soc_blocks.len() >= w.size().saturating_mul(2));
        if let Some(w) = world.filter(|_| soc_sharded) {
            let costs: Vec<u64> = soc_blocks.iter().map(|b| b.dim as u64).collect();
            let (b0, blen) = crate::mpi::cost_ranges(&costs, w.size())[w.rank()];
            soc_blocks = soc_blocks.into_iter().skip(b0).take(blen).collect();
        }
        let k_soc: usize = soc_blocks.iter().map(|b| b.dim).sum();
        let fixed_row: Vec<bool> = (0..rows.len())
            .map(|i| T::IS_MPFR && panel_only[i] && orthant_of[i].is_some())
            .collect();
        let all_fixed_members: Vec<usize> = (0..rows.len()).filter(|&i| fixed_row[i]).collect();
        let fixed_sharded = world.is_some_and(|_| all_fixed_members.len() >= 256);
        let owned_fixed_members: Vec<usize> = if let Some(w) = world.filter(|_| fixed_sharded) {
            let (m0, mlen) = crate::mpi::ranges(all_fixed_members.len(), w.size())[w.rank()];
            all_fixed_members[m0..m0 + mlen].to_vec()
        } else {
            all_fixed_members.clone()
        };
        let mut owned_fixed_row = vec![false; rows.len()];
        for &i in &owned_fixed_members {
            owned_fixed_row[i] = true;
        }
        // Panel rows (rebuilt every assembly), fixed rows, and SOC/PSD2 panel
        // rows are numbered apart.
        let mut index = vec![usize::MAX; rows.len()];
        let (mut k, mut k_fixed) = (0, 0);
        for i in 0..rows.len() {
            if dense.is_empty() || is_wide(i) || soc_row[i] {
                continue;
            }
            if fixed_row[i] {
                if owned_fixed_row[i] {
                    index[i] = k_fixed;
                    k_fixed += 1;
                }
            } else {
                index[i] = k;
                k += 1;
            }
        }
        let mut cell_of = vec![usize::MAX; cols.len()];
        for (i, &(start, end)) in rows.iter().enumerate() {
            if is_wide(i) || soc_row[i] || (fixed_row[i] && !owned_fixed_row[i]) {
                continue;
            }
            let height = if owned_fixed_row[i] { k_fixed } else { k };
            for e in start..end {
                if in_panel(e) {
                    cell_of[e] = index[i] + slot[cols[e]] * height;
                }
            }
        }
        let fixed = (!all_fixed_members.is_empty()).then(|| FixedRows {
            w_index: owned_fixed_members
                .iter()
                .map(|&i| orthant_of[i].unwrap())
                .collect(),
            member: fixed_row.clone(),
            owned_member: owned_fixed_row,
            a: vec![T::zero(); k_fixed * dense.len()],
            weights: vec![T::zero(); k_fixed],
            cache: ResidueCache::default(),
            filled: false,
            sharded: fixed_sharded,
        });
        let has_soc_panel = soc_row.iter().any(|&v| v);
        let soc_panel = has_soc_panel.then(|| {
            let uniform_dim = soc_blocks
                .first()
                .map(|b| (b.kind, b.dim))
                .filter(|&(kind, dim)| soc_blocks.iter().all(|b| b.kind == kind && b.dim == dim))
                .map(|(_, dim)| dim);
            let d = dense.len();
            let mut block_row_offsets = Vec::with_capacity(soc_blocks.len());
            let mut block_global_starts = Vec::with_capacity(soc_blocks.len());
            let mut off = 0usize;
            for blk in &soc_blocks {
                block_row_offsets.push(off);
                block_global_starts.push(blocks[blk.block].rows.start);
                off += blk.dim;
            }
            let total_rows = blocks.last().map_or(0, |b| b.rows.end);
            let non_panel_rows = if !soc_sharded && total_rows > 0 {
                let mut covered = vec![false; total_rows];
                for blk in &soc_blocks {
                    covered[blocks[blk.block].rows.clone()].fill(true);
                }
                (0..total_rows).filter(|&r| !covered[r]).collect()
            } else {
                Vec::new()
            };
            SocPanel {
                blocks: soc_blocks,
                k: k_soc,
                uniform_dim,
                a_rows: vec![T::zero(); k_soc * d],
                b_rows: vec![T::zero(); k_soc * d],
                filled: false,
                sharded: soc_sharded,
                block_row_offsets,
                block_global_starts,
                non_panel_rows,
                #[cfg(feature = "cuda")]
                gpu_panel: None,
                #[cfg(feature = "cuda")]
                gpu_panel_failed: false,
                #[cfg(feature = "cuda")]
                gpu_mat_off: Vec::new(),
                #[cfg(feature = "cuda")]
                gpu_m_buf: Vec::new(),
            }
        });
        let need_gram = fixed.is_some() || soc_panel.is_some() || k > 0;
        let need_mpi = fixed_sharded || soc_sharded;
        let gram_work = GramWorkspace::new(dense.len(), need_gram, need_mpi);
        // Panel-only orthant rows are written to the panel directly; cone
        // rows always go through `values` unless handled by `soc_panel`.
        let cells = rows
            .iter()
            .enumerate()
            .filter(|&(i, _)| {
                (!panel_only[i] || orthant_of[i].is_none()) && !fixed_row[i] && !soc_row[i]
            })
            .flat_map(|(_, &(start, end))| start..end)
            .filter(|&e| cell_of[e] != usize::MAX)
            .map(|e| (cell_of[e], e))
            .collect();
        let need_values = (0..rows.len())
            .any(|i| !fixed_row[i] && !soc_row[i] && !(panel_only[i] && orthant_of[i].is_some()));
        if crate::receipt::profile_requested() {
            eprintln!(
                "ELIM_STATS rows={} sources={} dense={} panel_rows={k} fixed_rows={k_fixed} soc_rows={k_soc} wide={}",
                rows.len(),
                sources.len(),
                dense.len(),
                wide.is_some()
            );
        }
        Self {
            sources,
            values: if need_values {
                vec![T::zero(); cols.len()]
            } else {
                Vec::new()
            },
            rows,
            wide,
            panel: Matrix::zeros((k, dense.len())),
            gram_work,
            dense,
            cells,
            cell_of,
            panel_only,
            out,
            plan,
            fixed,
            soc_panel,
        }
    }

    /// `schur += BᵀB` for the current scalings.
    pub(super) fn accumulate(
        &mut self,
        schur: &mut [T],
        blocks: &[Block<T>],
        a: &[T],
        pool: Option<&rayon::ThreadPool>,
    ) {
        let timer = crate::receipt::start();
        // Each row writes only its own values and panel cells (and, on the
        // first assembly, its owned fixed copy of A): sources, and the rows
        // of a long orthant (`row_chunk`), run in parallel.
        let values = Base(self.values.as_mut_ptr());
        let panel = Base(self.panel.data_mut().as_mut_ptr());
        let fixed_a = self
            .fixed
            .as_mut()
            .filter(|f| !f.filled)
            .map(|f| Base(f.a.as_mut_ptr()));
        let fixed_rows = self
            .fixed
            .as_ref()
            .map(|f| (&f.member[..], &f.owned_member[..]));
        let (rows, cell_of, panel_only) = (&self.rows, &self.cell_of, &self.panel_only);
        let fill = |source: &Source| match source {
            Source::Orthant {
                block,
                first,
                positions,
            } => {
                let Scaling::Orthant { w, .. } = &blocks[*block].scaling else {
                    unreachable!()
                };
                let row = |(r, row): (usize, &Vec<usize>)| {
                    let start = rows[first + r].0;
                    if let Some((_, owned)) = fixed_rows.filter(|(member, _)| member[first + r]) {
                        if let Some(fixed_a) = fixed_a.as_ref().filter(|_| owned[first + r]) {
                            for (&cell, &q) in cell_of[start..].iter().zip(row) {
                                // SAFETY: an owned fixed row alone writes its cells.
                                unsafe { fixed_a.put(cell, a[q]) };
                            }
                        }
                        return;
                    }
                    let inv = w[r].recip();
                    if panel_only[first + r] {
                        for (&cell, &q) in cell_of[start..].iter().zip(row) {
                            // SAFETY: a panel-only row alone writes its cells.
                            unsafe { panel.put(cell, a[q] * inv) };
                        }
                    } else {
                        for (e, &q) in (start..).zip(row) {
                            // SAFETY: row `r` alone owns values `start..`.
                            unsafe { values.put(e, a[q] * inv) };
                        }
                    }
                };
                match crate::algebra::row_chunk::<T>(positions.len()) {
                    Some(chunk) => positions
                        .par_iter()
                        .enumerate()
                        .with_min_len(chunk)
                        .for_each(row),
                    None => positions.iter().enumerate().for_each(row),
                }
            }
            Source::Soc {
                block,
                first,
                width,
                positions,
            } => {
                let Scaling::SocElim { w, eta, .. } = &blocks[*block].scaling else {
                    unreachable!()
                };
                // W⁻¹ = η⁻¹[w0, -w1ᵀ; -w1, I + w1w1ᵀ/(1+w0)], column by column.
                let dim = w.len();
                let inv = eta.recip();
                let tail = (T::one() + w[0]).recip();
                let start = rows[*first].0;
                let entry = |r: usize, c: usize| match positions[r * width + c] {
                    usize::MAX => T::zero(),
                    q => a[q],
                };
                for c in 0..*width {
                    let a0 = entry(0, c);
                    let mut t = T::zero();
                    for r in 1..dim {
                        t = crate::algebra::fast_fma(w[r], entry(r, c), t);
                    }
                    // SAFETY: this cone alone owns its values (here and below).
                    unsafe { values.put(start + c, (w[0] * a0 - t) * inv) };
                    let shift = t * tail - a0;
                    for r in 1..dim {
                        let v = crate::algebra::fast_fma(w[r], shift, entry(r, c)) * inv;
                        unsafe { values.put(start + r * width + c, v) };
                    }
                }
            }
            Source::Psd2 {
                block,
                first,
                width,
                positions,
            } => {
                let Scaling::Psd2Elim { rinv, .. } = &blocks[*block].scaling else {
                    unreachable!()
                };
                let m = psd2_map(rinv[0], rinv[1], rinv[2], rinv[3], T::SQRT_2());
                let start = rows[*first].0;
                let entry = |r: usize, c: usize| match positions[r * width + c] {
                    usize::MAX => T::zero(),
                    q => a[q],
                };
                for c in 0..*width {
                    let (v0, v1, v2) = (entry(0, c), entry(1, c), entry(2, c));
                    for (r, m) in m.iter().enumerate() {
                        let v = crate::algebra::fast_fma(
                            m[2],
                            v2,
                            crate::algebra::fast_fma(m[1], v1, m[0] * v0),
                        );
                        // SAFETY: this cone alone owns its values.
                        unsafe { values.put(start + r * width + c, v) };
                    }
                }
            }
        };
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| self.sources.par_iter().with_min_len(16).for_each(fill)),
            None => self.sources.iter().for_each(fill),
        }
        crate::receipt::finish("elim.values", timer);
        let timer = crate::receipt::start();
        let d = self.dense.len();
        if let Some(fixed) = self.fixed.as_mut() {
            debug_assert!(T::IS_MPFR);
            fixed.filled = true;
            for (v, &(block, r)) in fixed.weights.iter_mut().zip(&fixed.w_index) {
                let Scaling::Orthant { w, .. } = &blocks[block].scaling else {
                    unreachable!()
                };
                let inv = w[r].recip();
                *v = inv * inv;
            }
            let k = fixed.weights.len();
            self.gram_work
                .add_upper(k, fixed.sharded, &self.out, schur, pool, |dst| {
                    exact_gram_upper(
                        d,
                        k,
                        &fixed.a,
                        GramLayout::Columns,
                        Some(&fixed.weights[..]),
                        dst,
                        pool,
                        Some(&mut fixed.cache),
                    );
                });
        }
        crate::receipt::finish("elim.fixed", timer);
        let timer = crate::receipt::start();
        if let Some(soc) = self.soc_panel.as_mut() {
            let d = self.dense.len();
            if !soc.filled {
                let mut rest = soc.a_rows.as_mut_slice();
                let mut pairs: Vec<(&mut SocPanelBlock<T>, &mut [T])> =
                    Vec::with_capacity(soc.blocks.len());
                for blk in &mut soc.blocks {
                    let (a_blk, tail) = std::mem::take(&mut rest).split_at_mut(blk.dim * d);
                    rest = tail;
                    pairs.push((blk, a_blk));
                }
                let fill_blk = |(blk, a_blk): (&mut SocPanelBlock<T>, &mut [T])| {
                    let all_dense = {
                        let slots = blk.col_slots.as_ref().unwrap();
                        for r in 0..blk.dim {
                            let row = &mut a_blk[r * d..(r + 1) * d];
                            let pos = &blk.positions[r * blk.width..(r + 1) * blk.width];
                            for (c, &q) in pos.iter().enumerate() {
                                if q != usize::MAX {
                                    row[slots[c] as usize] = a[q];
                                }
                            }
                        }
                        blk.width == d && slots.iter().enumerate().all(|(i, &s)| s as usize == i)
                    };
                    blk.positions = Vec::new();
                    if all_dense {
                        blk.col_slots = None;
                    }
                };
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| pairs.into_par_iter().for_each(fill_blk)),
                    None => pairs.into_iter().for_each(fill_blk),
                }
                soc.filled = true;
            }
            #[cfg(feature = "cuda")]
            let gpu_soc_done = {
                let k_soc = soc.k;
                let n_limbs = T::precision_bits() / 64;
                let eligible = T::IS_MPFR
                    && !soc.sharded
                    && !soc.gpu_panel_failed
                    && n_limbs >= 2
                    && n_limbs <= 16
                    && std::mem::size_of::<T>() == n_limbs * 8 + 8
                    && d >= 64
                    && k_soc >= 512
                    && d.saturating_mul(d).saturating_mul(k_soc)
                        >= sdpx_cuda::min_mpfr_work(n_limbs) / 2
                    && soc.blocks.iter().all(|b| b.dim <= 8)
                    && sdpx_cuda::available();
                if eligible {
                    if soc.gpu_panel.is_none() {
                        let row_off: Vec<i32> =
                            soc.block_row_offsets.iter().map(|&r| r as i32).collect();
                        let blk_dim: Vec<i32> =
                            soc.blocks.iter().map(|b| b.dim as i32).collect();
                        let mut mat_off = Vec::with_capacity(soc.blocks.len());
                        let mut total_m = 0usize;
                        for b in &soc.blocks {
                            mat_off.push(total_m as i32);
                            total_m += b.dim * b.dim;
                        }
                        // SAFETY: T::IS_MPFR && size_of::<T>() == n_limbs * 8 + 8.
                        let created = unsafe {
                            sdpx_cuda::GpuSocPanel::new_raw(
                                n_limbs,
                                k_soc,
                                d,
                                &row_off,
                                &blk_dim,
                                &mat_off,
                                total_m,
                                &soc.a_rows,
                            )
                        };
                        if let Some(gp) = created {
                            soc.gpu_mat_off = mat_off;
                            soc.gpu_m_buf.resize(total_m, T::zero());
                            soc.gpu_panel = Some(gp);
                        } else {
                            soc.gpu_panel_failed = true;
                        }
                    }
                    if let Some(gp) = soc.gpu_panel.as_mut() {
                        let gpu_timer = crate::receipt::start();
                        let sqrt2 = T::SQRT_2();
                        let two: T = (2.0).as_T();
                        let fill_m = |bi: usize, m_out: &mut [T]| {
                            let blk = &soc.blocks[bi];
                            match blk.kind {
                                PanelBlockKind::Soc3Rank2 => {
                                    let Scaling::SocElim { w, eta, .. } =
                                        &blocks[blk.block].scaling
                                    else {
                                        unreachable!()
                                    };
                                    let inv = eta.recip();
                                    let u2 = -w[2];
                                    let c = blk.one_minus_rho2;
                                    let (l00, l01, l11) = if c == T::zero() {
                                        let u1 = if blk.rho < T::zero() {
                                            if w[1] < T::zero() {
                                                -((T::one() + w[2] * w[2]) / (w[0] - w[1]))
                                            } else {
                                                -(w[0] + w[1])
                                            }
                                        } else if w[1] > T::zero() {
                                            (T::one() + w[2] * w[2]) / (w[0] + w[1])
                                        } else {
                                            w[0] - w[1]
                                        };
                                        let l00 = sqrt2 * u1.abs();
                                        let l01 = if u1 < T::zero() {
                                            -(sqrt2 * u2)
                                        } else {
                                            sqrt2 * u2
                                        };
                                        (l00, l01, T::one())
                                    } else {
                                        let u1 = if blk.rho == T::zero() {
                                            -w[1]
                                        } else {
                                            blk.rho * w[0] - w[1]
                                        };
                                        let u1sq2 = two * (u1 * u1);
                                        let u2sq2 = two * (u2 * u2);
                                        let l00 = (c + u1sq2).sqrt();
                                        let l00_inv = l00.recip();
                                        let l01 = (two * u1 * u2) * l00_inv;
                                        let l11 =
                                            (c * (T::one() + u2sq2) + u1sq2).sqrt() * l00_inv;
                                        (l00, l01, l11)
                                    };
                                    m_out[0] = l00 * inv;
                                    m_out[1] = l01 * inv;
                                    m_out[2] = T::zero();
                                    m_out[3] = l11 * inv;
                                }
                                PanelBlockKind::Psd2 => {
                                    let Scaling::Psd2Elim { rinv, .. } =
                                        &blocks[blk.block].scaling
                                    else {
                                        unreachable!()
                                    };
                                    let m = psd2_map(rinv[0], rinv[1], rinv[2], rinv[3], sqrt2);
                                    for r in 0..3 {
                                        for c in 0..3 {
                                            m_out[r * 3 + c] = m[r][c];
                                        }
                                    }
                                }
                                PanelBlockKind::Soc => {
                                    let Scaling::SocElim { w, eta, .. } =
                                        &blocks[blk.block].scaling
                                    else {
                                        unreachable!()
                                    };
                                    let dim = blk.dim;
                                    let inv = eta.recip();
                                    let tail = (T::one() + w[0]).recip();
                                    m_out[0] = w[0] * inv;
                                    for r in 1..dim {
                                        let v = -(w[r] * inv);
                                        m_out[r] = v;
                                        m_out[r * dim] = v;
                                    }
                                    for r in 1..dim {
                                        let wr_t = w[r] * tail;
                                        for c in 1..dim {
                                            let base = if r == c { T::one() } else { T::zero() };
                                            m_out[r * dim + c] =
                                                crate::algebra::fast_fma(wr_t, w[c], base) * inv;
                                        }
                                    }
                                }
                            }
                        };
                        if let Some(dim) = soc.uniform_dim {
                            let stride = dim * dim;
                            match pool.filter(|p| p.current_num_threads() > 1) {
                                Some(pool) => pool.install(|| {
                                    soc.gpu_m_buf
                                        .par_chunks_exact_mut(stride)
                                        .enumerate()
                                        .for_each(|(bi, chunk)| fill_m(bi, chunk));
                                }),
                                None => soc
                                    .gpu_m_buf
                                    .chunks_exact_mut(stride)
                                    .enumerate()
                                    .for_each(|(bi, chunk)| fill_m(bi, chunk)),
                            }
                        } else {
                            let mut rest = soc.gpu_m_buf.as_mut_slice();
                            for bi in 0..soc.blocks.len() {
                                let sz = soc.blocks[bi].dim * soc.blocks[bi].dim;
                                let (chunk, tail) = std::mem::take(&mut rest).split_at_mut(sz);
                                rest = tail;
                                fill_m(bi, chunk);
                            }
                        }
                        let mut gpu_ok = false;
                        self.gram_work.add_upper(
                            k_soc,
                            soc.sharded,
                            &self.out,
                            schur,
                            pool,
                            |dst| {
                                // SAFETY: T::IS_MPFR && size_of::<T>() == n_limbs * 8 + 8.
                                gpu_ok = unsafe { gp.eval_gram_raw(&soc.gpu_m_buf, dst) };
                                if !gpu_ok {
                                    dst.fill(T::zero());
                                }
                            },
                        );
                        crate::receipt::finish("elim.soc_gpu", gpu_timer);
                        gpu_ok
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            #[cfg(not(feature = "cuda"))]
            let gpu_soc_done = false;
            if !gpu_soc_done {
            let scale_timer = crate::receipt::start();
            let sqrt2 = T::SQRT_2();
            let run_one =
                |(blk, (a_blk, b_blk)): (&SocPanelBlock<T>, (&[T], &mut [T]))| match blk.kind {
                    PanelBlockKind::Soc => {
                        let Scaling::SocElim { w, eta, .. } = &blocks[blk.block].scaling else {
                            unreachable!()
                        };
                        scale_soc_panel_block(blk, w, *eta, a_blk, b_blk, d);
                    }
                    PanelBlockKind::Soc3Rank2 => {
                        let Scaling::SocElim { w, eta, .. } = &blocks[blk.block].scaling else {
                            unreachable!()
                        };
                        scale_soc3_rank2_panel_block(blk, w, *eta, a_blk, b_blk, d);
                    }
                    PanelBlockKind::Psd2 => {
                        let Scaling::Psd2Elim { rinv, .. } = &blocks[blk.block].scaling else {
                            unreachable!()
                        };
                        scale_psd2_panel_block(blk, rinv, sqrt2, a_blk, b_blk, d);
                    }
                };
            if let Some(dim) = soc.uniform_dim {
                let stride = dim * d;
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| {
                        soc.blocks
                            .par_iter()
                            .zip(
                                soc.a_rows
                                    .par_chunks_exact(stride)
                                    .zip(soc.b_rows.par_chunks_exact_mut(stride)),
                            )
                            .for_each(run_one);
                    }),
                    None => soc
                        .blocks
                        .iter()
                        .zip(
                            soc.a_rows
                                .chunks_exact(stride)
                                .zip(soc.b_rows.chunks_exact_mut(stride)),
                        )
                        .for_each(run_one),
                }
            } else {
                let mut a_rest = soc.a_rows.as_slice();
                let mut b_rest = soc.b_rows.as_mut_slice();
                let mut items: Vec<(&SocPanelBlock<T>, (&[T], &mut [T]))> =
                    Vec::with_capacity(soc.blocks.len());
                for blk in &soc.blocks {
                    let len = blk.dim * d;
                    let (a_blk, at) = a_rest.split_at(len);
                    let (b_blk, bt) = std::mem::take(&mut b_rest).split_at_mut(len);
                    a_rest = at;
                    b_rest = bt;
                    items.push((blk, (a_blk, b_blk)));
                }
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| items.into_par_iter().for_each(run_one)),
                    None => items.into_iter().for_each(run_one),
                }
            }
            crate::receipt::finish("elim.soc_scale", scale_timer);
            let k_soc = soc.k;
            self.gram_work
                .add_upper(k_soc, soc.sharded, &self.out, schur, pool, |dst| {
                    if T::IS_MPFR {
                        exact_gram_upper(
                            d,
                            k_soc,
                            &soc.b_rows,
                            GramLayout::Rows,
                            None,
                            dst,
                            pool,
                            None,
                        );
                    } else {
                        // `soc.b_rows` is row-major `k × d`, which is column-major `d × k` (`Bᵀ`),
                        // so `BᵀB = M·Mᵀ` via `xsyrk('U', 'N', d, k, ...)` with zero copy/transpose.
                        let tile = pool.map_or(1, |p| d.div_ceil(p.current_num_threads()).max(1));
                        crate::algebra::syrk_upper_dispatch(
                            b'N',
                            d,
                            k_soc,
                            T::one(),
                            &soc.b_rows,
                            d,
                            dst,
                            pool,
                            tile,
                        );
                    }
                });
            }
        }
        crate::receipt::finish("elim.soc", timer);
        let timer = crate::receipt::start();
        if self.panel.nrows() > 0 {
            // Written cells are structurally fixed and fully rewritten; all
            // others stay zero from construction.
            let panel = self.panel.data_mut();
            for &(cell, e) in &self.cells {
                panel[cell] = self.values[e];
            }
            let k = self.panel.nrows();
            let panel_data = self.panel.data();
            self.gram_work
                .add_upper(k, false, &self.out, schur, pool, |dst| {
                    if T::IS_MPFR {
                        exact_gram_upper(
                            d,
                            k,
                            panel_data,
                            GramLayout::Columns,
                            None,
                            dst,
                            pool,
                            None,
                        );
                    } else {
                        let tile = pool.map_or(1, |p| d.div_ceil(p.current_num_threads()).max(1));
                        crate::algebra::syrk_upper_dispatch(
                            b'T',
                            d,
                            k,
                            T::one(),
                            panel_data,
                            k,
                            dst,
                            pool,
                            tile,
                        );
                    }
                });
        }
        if let Some(wide) = self.wide.as_mut() {
            wide.accumulate(schur, &self.values);
        }
        crate::receipt::finish("elim.panel", timer);
        let timer = crate::receipt::start();
        if !T::IS_MPFR {
            self.plan.accumulate_rounded(schur, &self.values, pool);
        } else {
            self.plan.accumulate(schur, &self.values, pool);
        }
        crate::receipt::finish("elim.plan", timer);
    }

    /// Contiguous row-major MPFR `y = alpha·A·x + beta·y` reusing `soc_panel.a_rows`
    /// when all `n` columns are in the dense panel and `A` uses exact row sums.
    /// Eliminates CSC column-stride cache/TLB misses on tall-dense Q4/PSD2 matrices
    /// while matching `SparseParallel::output` bitwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_gemv(
        &self,
        a: &CscMatrix<T>,
        plan: Option<&crate::algebra::sparse_parallel::SparseParallel>,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        if !T::IS_MPFR || a.nnz() < 4 * a.m {
            return false;
        }
        let Some(soc) = self.soc_panel.as_ref() else {
            return false;
        };
        let d = self.dense.len();
        if !soc.filled
            || soc.sharded
            || soc.k == 0
            || d != x.len()
            || !self.dense.iter().enumerate().all(|(i, &c)| i == c)
            || (!soc.non_panel_rows.is_empty() && plan.is_none())
        {
            return false;
        }
        let one = T::one();
        let zero = T::zero();
        let eval_row = |yr: &mut T, row: &[T]| {
            if beta == zero {
                *yr = zero;
            } else if beta == -one {
                *yr = -*yr;
            } else if beta != one {
                *yr *= beta;
            }
            if alpha == zero {
                return;
            }
            if beta == zero && alpha == one {
                let s = T::dot_slices(row, x);
                // Preserve exact `+0.0` sign when all terms cancel (matching `wide_output(0, ...)`).
                *yr = if s.is_zero() { zero } else { s };
            } else {
                *yr = crate::algebra::wide_output(*yr, row.iter().zip(x), alpha, one);
            }
        };
        let scale_zero_row = |yr: &mut T| {
            if beta == zero {
                *yr = zero;
            } else if beta == -one {
                *yr = -*yr;
            } else if beta != one {
                *yr *= beta;
            }
        };
        let eval_rank2_pair = |y0: &mut T, y1: &mut T, row1: &[T], rho: T| {
            scale_zero_row(y0);
            scale_zero_row(y1);
            if alpha == zero {
                return;
            }
            if rho == zero {
                if beta == zero && alpha == one {
                    let s = T::dot_slices(row1, x);
                    *y1 = if s.is_zero() { zero } else { s };
                } else {
                    *y1 = crate::algebra::wide_output(*y1, row1.iter().zip(x), alpha, one);
                }
            } else if rho == one {
                *y0 = crate::algebra::wide_output(*y0, row1.iter().zip(x), alpha, one);
                *y1 = crate::algebra::wide_output(*y1, row1.iter().zip(x), alpha, one);
            } else {
                // rho == -one (guaranteed exact by try_forward_gemv guard below)
                *y0 = crate::algebra::wide_output(*y0, row1.iter().zip(x), -alpha, one);
                *y1 = crate::algebra::wide_output(*y1, row1.iter().zip(x), alpha, one);
            }
        };
        // Only use the compressed forward path when every Soc3Rank2 block is
        // bitwise exact (rho == 0 or exact ±1). Near-proportional general rho
        // stays in Schur assembly only; forward products read original CSC `a`.
        if soc.blocks.iter().any(|b| {
            b.kind == PanelBlockKind::Soc3Rank2 && b.rho != zero && b.rho != one && b.rho != -one
        }) {
            return false;
        }
        let has_rank2 = soc
            .blocks
            .iter()
            .any(|b| b.kind == PanelBlockKind::Soc3Rank2);
        if soc.non_panel_rows.is_empty() && !has_rank2 && soc.k == y.len() {
            // Fast check: blocks in exact row order covering 0..m contiguously.
            let contiguous = soc
                .block_global_starts
                .iter()
                .zip(&soc.block_row_offsets)
                .all(|(&g, &off)| g == off);
            if contiguous {
                #[cfg(feature = "cuda")]
                if alpha != zero {
                    if let Some(gp) = soc.gpu_panel.as_ref() {
                        let ok = crate::algebra::scratch::with_scratch(|tmp: &mut Vec<T>| {
                            tmp.resize(soc.k, zero);
                            // SAFETY: GpuSocPanel was created with verified T == MpFloat<n_limbs>.
                            if unsafe { gp.gemv_raw(false, x, &mut tmp[..soc.k]) } {
                                for (yr, &v) in y.iter_mut().zip(&tmp[..soc.k]) {
                                    if beta == zero {
                                        let s = if alpha == one { v } else { alpha * v };
                                        *yr = if s.is_zero() { zero } else { s };
                                    } else {
                                        scale_zero_row(yr);
                                        *yr = crate::algebra::fast_fma(alpha, v, *yr);
                                    }
                                }
                                true
                            } else {
                                false
                            }
                        });
                        if ok {
                            return true;
                        }
                    }
                }
                let a_rows = &soc.a_rows;
                let work = |(yr, row): (&mut T, &[T])| eval_row(yr, row);
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| {
                        y.par_iter_mut()
                            .zip(a_rows.par_chunks_exact(d))
                            .with_min_len(64)
                            .for_each(work);
                    }),
                    None => y.iter_mut().zip(a_rows.chunks_exact(d)).for_each(work),
                }
                return true;
            }
        }
        if soc.non_panel_rows.is_empty()
            && has_rank2
            && soc.uniform_dim == Some(2)
            && soc.blocks.len() * 3 == y.len()
        {
            // Fast path: all blocks are contiguous 2-row compressed Soc3Rank2
            // cones covering 0..m. Row 0 uses `rho * (a1 . x)` with zero extra dot product.
            let contiguous = soc
                .block_global_starts
                .iter()
                .enumerate()
                .all(|(i, &g)| g == 3 * i);
            if contiguous {
                #[cfg(feature = "cuda")]
                if alpha != zero {
                    if let Some(gp) = soc.gpu_panel.as_ref() {
                        let ok = crate::algebra::scratch::with_scratch(|tmp: &mut Vec<T>| {
                            tmp.resize(soc.k, zero);
                            // SAFETY: GpuSocPanel was created with verified T == MpFloat<n_limbs>.
                            if unsafe { gp.gemv_raw(false, x, &mut tmp[..soc.k]) } {
                                for ((yb, tv), blk) in y
                                    .chunks_exact_mut(3)
                                    .zip(tmp[..soc.k].chunks_exact(2))
                                    .zip(&soc.blocks)
                                {
                                    let (v1, v2) = (tv[0], tv[1]);
                                    scale_zero_row(&mut yb[0]);
                                    scale_zero_row(&mut yb[1]);
                                    scale_zero_row(&mut yb[2]);
                                    let av1 = if alpha == one {
                                        v1
                                    } else if alpha == -one {
                                        -v1
                                    } else {
                                        alpha * v1
                                    };
                                    let av2 = if alpha == one {
                                        v2
                                    } else if alpha == -one {
                                        -v2
                                    } else {
                                        alpha * v2
                                    };
                                    if blk.rho == one {
                                        yb[0] = if beta == zero {
                                            if av1.is_zero() { zero } else { av1 }
                                        } else {
                                            yb[0] + av1
                                        };
                                    } else if blk.rho == -one {
                                        yb[0] = if beta == zero {
                                            if av1.is_zero() { zero } else { -av1 }
                                        } else {
                                            yb[0] - av1
                                        };
                                    }
                                    yb[1] = if beta == zero {
                                        if av1.is_zero() { zero } else { av1 }
                                    } else {
                                        yb[1] + av1
                                    };
                                    yb[2] = if beta == zero {
                                        if av2.is_zero() { zero } else { av2 }
                                    } else {
                                        yb[2] + av2
                                    };
                                }
                                true
                            } else {
                                false
                            }
                        });
                        if ok {
                            return true;
                        }
                    }
                }
                let a_rows = &soc.a_rows;
                let blocks = &soc.blocks;
                let work = |((yb, ab), blk): ((&mut [T], &[T]), &SocPanelBlock<T>)| {
                    let (y0, rest) = yb.split_at_mut(1);
                    let (y1, y2) = rest.split_at_mut(1);
                    eval_rank2_pair(&mut y0[0], &mut y1[0], &ab[..d], blk.rho);
                    eval_row(&mut y2[0], &ab[d..2 * d]);
                };
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| {
                        y.par_chunks_exact_mut(3)
                            .zip(a_rows.par_chunks_exact(2 * d))
                            .zip(blocks.par_iter())
                            .with_min_len(32)
                            .for_each(work);
                    }),
                    None => y
                        .chunks_exact_mut(3)
                        .zip(a_rows.chunks_exact(2 * d))
                        .zip(blocks.iter())
                        .for_each(work),
                }
                return true;
            }
        }
        // Mixed panel + non-panel rows (e.g. orthant + SOC/PSD2): build disjoint
        // row slices for panel blocks, run in parallel, then finish remaining rows.
        {
            let mut rest = &mut *y;
            let mut at = 0usize;
            let mut items: Vec<(&mut [T], &[T], Option<T>)> = Vec::with_capacity(soc.blocks.len());
            let mut non_panel_handled = true;
            for ((blk, &off), &start) in soc
                .blocks
                .iter()
                .zip(&soc.block_row_offsets)
                .zip(&soc.block_global_starts)
            {
                let rank2_rho = (blk.kind == PanelBlockKind::Soc3Rank2).then_some(blk.rho);
                let y_len = if rank2_rho.is_some() { 3 } else { blk.dim };
                let a_len = blk.dim;
                if start < at {
                    non_panel_handled = false;
                    break;
                }
                let (_, tail) = std::mem::take(&mut rest).split_at_mut(start - at);
                let (rows_y, tail) = tail.split_at_mut(y_len);
                rest = tail;
                at = start + y_len;
                items.push((rows_y, &soc.a_rows[off * d..(off + a_len) * d], rank2_rho));
            }
            if !non_panel_handled {
                return false;
            }
            let run_blk = |(rows_y, rows_a, rank2_rho): (&mut [T], &[T], Option<T>)| {
                if let Some(rho) = rank2_rho {
                    let (y0, rest) = rows_y.split_at_mut(1);
                    let (y1, y2) = rest.split_at_mut(1);
                    eval_rank2_pair(&mut y0[0], &mut y1[0], &rows_a[..d], rho);
                    eval_row(&mut y2[0], &rows_a[d..2 * d]);
                } else {
                    for (yr, row) in rows_y.iter_mut().zip(rows_a.chunks_exact(d)) {
                        eval_row(yr, row);
                    }
                }
            };
            match pool.filter(|p| p.current_num_threads() > 1) {
                Some(pool) => pool.install(|| items.into_par_iter().for_each(run_blk)),
                None => items.into_iter().for_each(run_blk),
            }
        }
        if !soc.non_panel_rows.is_empty() {
            plan.unwrap()
                .forward_rows_local(a, &soc.non_panel_rows, y, x, alpha, beta);
        }
        true
    }

    /// Parallel row-major transpose GEMV `y = alpha * Aᵀ * x + beta * y` using
    /// Column-parallel exact MPFR `y = alpha * A^T * x + beta * y` directly over
    /// the original CSC matrix `a`. Bit-for-bit identical to `a.t().gemv` for
    /// every worker count, avoiding both compressed-panel discrepancies and
    /// worker-dependent chunk reductions.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_transpose_gemv(
        &self,
        a: &CscMatrix<T>,
        y: &mut [T],
        x: &[T],
        alpha: T,
        beta: T,
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        #[cfg(feature = "cuda")]
        if T::IS_MPFR {
            if let Some(soc) = self.soc_panel.as_ref() {
                if let Some(gp) = soc.gpu_panel.as_ref() {
                    let d = self.dense.len();
                    let zero = T::zero();
                    let one = T::one();
                    let ok_panel = soc.filled
                        && !soc.sharded
                        && soc.k > 0
                        && d == y.len()
                        && soc.non_panel_rows.is_empty()
                        && self.dense.iter().enumerate().all(|(i, &c)| i == c)
                        && !soc.blocks.iter().any(|b| {
                            b.kind == PanelBlockKind::Soc3Rank2
                                && b.rho != zero
                                && b.rho != one
                                && b.rho != -one
                        });
                    if ok_panel && alpha != zero {
                        let has_rank2 = soc
                            .blocks
                            .iter()
                            .any(|b| b.kind == PanelBlockKind::Soc3Rank2);
                        let ok = crate::algebra::scratch::with_scratch(
                            |(x_comp, tmp): &mut (Vec<T>, Vec<T>)| {
                                tmp.resize(d, zero);
                                let mut ran = false;
                                if !has_rank2
                                    && soc.k == x.len()
                                    && soc
                                        .block_global_starts
                                        .iter()
                                        .zip(&soc.block_row_offsets)
                                        .all(|(&g, &off)| g == off)
                                {
                                    // SAFETY: GpuSocPanel was created with verified T == MpFloat<n_limbs>.
                                    ran = unsafe { gp.gemv_raw(true, x, &mut tmp[..d]) };
                                } else if has_rank2
                                    && soc.uniform_dim == Some(2)
                                    && soc.blocks.len() * 3 == x.len()
                                    && soc
                                        .block_global_starts
                                        .iter()
                                        .enumerate()
                                        .all(|(i, &g)| g == 3 * i)
                                {
                                    x_comp.resize(soc.k, zero);
                                    for ((xc, xb), blk) in x_comp[..soc.k]
                                        .chunks_exact_mut(2)
                                        .zip(x.chunks_exact(3))
                                        .zip(&soc.blocks)
                                    {
                                        xc[0] = if blk.rho == zero {
                                            xb[1]
                                        } else if blk.rho == one {
                                            xb[0] + xb[1]
                                        } else {
                                            xb[1] - xb[0]
                                        };
                                        xc[1] = xb[2];
                                    }
                                    // SAFETY: GpuSocPanel was created with verified T == MpFloat<n_limbs>.
                                    ran = unsafe { gp.gemv_raw(true, &x_comp[..soc.k], &mut tmp[..d]) };
                                }
                                if ran {
                                    for (yj, &v) in y.iter_mut().zip(&tmp[..d]) {
                                        if beta == zero {
                                            let s = if alpha == one {
                                                v
                                            } else if alpha == -one {
                                                -v
                                            } else {
                                                alpha * v
                                            };
                                            *yj = if s.is_zero() { zero } else { s };
                                        } else {
                                            if beta == -one {
                                                *yj = -*yj;
                                            } else if beta != one {
                                                *yj *= beta;
                                            }
                                            *yj = crate::algebra::fast_fma(alpha, v, *yj);
                                        }
                                    }
                                }
                                ran
                            },
                        );
                        if ok {
                            return true;
                        }
                    }
                }
            }
        }
        parallel_csc_transpose_gemv(a, y, x, alpha, beta, pool)
    }
}

/// Column-parallel exact MPFR `y = alpha * A^T * x + beta * y` directly over
/// the original CSC matrix `a`. Bit-for-bit identical to `a.t().gemv` for
/// every worker count, avoiding both compressed-panel discrepancies and
/// worker-dependent chunk reductions.
pub(super) fn parallel_csc_transpose_gemv<T: FloatT>(
    a: &CscMatrix<T>,
    y: &mut [T],
    x: &[T],
    alpha: T,
    beta: T,
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    if !T::IS_MPFR || a.nnz() < 4 * a.m {
        return false;
    }
    let Some(pool) = pool.filter(|p| p.current_num_threads() > 1) else {
        return false;
    };
    let zero = T::zero();
    let one = T::one();
    let eval_col = |(j, yj): (usize, &mut T)| {
        if beta == zero {
            *yj = zero;
        } else if beta == -one {
            *yj = -*yj;
        } else if beta != one {
            *yj *= beta;
        }
        if alpha == zero {
            return;
        }
        let (s, e) = (a.colptr[j], a.colptr[j + 1]);
        if e - s < 4 {
            for k in s..e {
                let (v, xv) = (a.nzval[k], x[a.rowval[k]]);
                if alpha == one {
                    *yj += v * xv;
                } else if alpha == -one {
                    *yj -= v * xv;
                } else {
                    *yj += alpha * v * xv;
                }
            }
            return;
        }
        let terms = (s..e).map(|k| (&a.nzval[k], &x[a.rowval[k]]));
        *yj = crate::algebra::wide_output(*yj, terms, alpha, one);
    };
    pool.install(|| {
        y.par_iter_mut()
            .enumerate()
            .take(a.n)
            .with_min_len(4)
            .for_each(eval_col);
    });
    true
}

/// Shortest eliminated row a `RowPanel` considers.
pub(super) const WIDE_ROW: usize = 64;

/// Binary64 long eliminated rows: one SYRK of their dense `rows × union`
/// panel forms all their products. The pair plan grows with Σ L(L+1)/2 and
/// is summed serially: the 41-site Ising model's 54 dense loop/probability
/// rows (~4,300 entries) gave 494M plan terms, built in the first assembly
/// (48 s, ~12 GB) and summed on every iteration.
pub(super) struct RowPanel<T> {
    pub(super) member: Vec<bool>,
    /// `(row + slot·rows, value index)` of every entry of a member row.
    pub(super) cells: Vec<(usize, usize)>,
    pub(super) panel: Matrix<T>,
    pub(super) gram: Matrix<T>,
    /// `(Gram index, Schur position)` of every pair sharing a member row.
    pub(super) out: Vec<(usize, usize)>,
}

impl<T: FloatT> RowPanel<T> {
    pub(super) fn select(
        rows: &[(usize, usize)],
        cols: &[usize],
        n: usize,
        position: &impl Fn(usize, usize) -> usize,
    ) -> Option<Self> {
        if T::IS_MPFR {
            return None;
        }
        let member: Vec<bool> = rows.iter().map(|&(s, e)| e - s >= WIDE_ROW).collect();
        let (mut k, mut pairs) = (0, 0u128);
        let mut slot = vec![usize::MAX; n];
        for (&(start, end), _) in rows.iter().zip(&member).filter(|(_, &m)| m) {
            k += 1;
            let l = (end - start) as u128;
            pairs += l * (l + 1) / 2;
            for &j in &cols[start..end] {
                slot[j] = 0;
            }
        }
        let union: Vec<usize> = (0..n).filter(|&j| slot[j] == 0).collect();
        let d = union.len();
        // The SYRK may take a few times the flops of the products it replaces.
        if k == 0 || (k * d) as u128 * (d as u128 + 1) / 2 > 8 * pairs {
            return None;
        }
        for (s, &j) in union.iter().enumerate() {
            slot[j] = s;
        }
        let mut cells = Vec::new();
        // Orthant rows are the Schur pattern's cliques: only pairs sharing a
        // member row are structural, and every other Gram entry is zero.
        let words = k.div_ceil(64);
        let mut mask = vec![0u64; d * words];
        for (r, (&(start, end), _)) in rows.iter().zip(&member).filter(|(_, &m)| m).enumerate() {
            for e in start..end {
                let s = slot[cols[e]];
                cells.push((r + s * k, e));
                mask[s * words + r / 64] |= 1 << (r % 64);
            }
        }
        let shares =
            |i: usize, c: usize| (0..words).any(|w| mask[i * words + w] & mask[c * words + w] != 0);
        let out = (0..d)
            .flat_map(|c| (0..=c).map(move |i| (i, c)))
            .filter(|&(i, c)| shares(i, c))
            .map(|(i, c)| (i + c * d, position(union[i], union[c])))
            .collect();
        Some(Self {
            member,
            cells,
            panel: Matrix::zeros((k, d)),
            gram: Matrix::zeros((d, d)),
            out,
        })
    }

    /// `schur += PᵀP` for the panel `P` of the current scaled `values`.
    pub(super) fn accumulate(&mut self, schur: &mut [T], values: &[T]) {
        if T::IS_MPFR {
            unreachable!("RowPanel is binary64-only");
        }
        let panel = self.panel.data_mut();
        for &(cell, e) in &self.cells {
            panel[cell] = values[e];
        }
        self.gram
            .syrk(&self.panel.t(), T::one(), T::zero(), MatrixTriangle::Triu);
        let gram = self.gram.data();
        for &(g, p) in &self.out {
            schur[p] += gram[g];
        }
    }
}

/// Orthant Schur terms grouped by destination: group `g` adds the products
/// `scaled[a]·scaled[b]` for `(a, b)` in `terms[starts[g].1..starts[g + 1].1]`
/// to Schur value `starts[g].0`.
#[derive(Default)]
pub(super) struct OrthantPlan {
    pub(super) starts: Vec<(usize, usize)>,
    pub(super) terms: Vec<(u32, u32)>,
}

impl OrthantPlan {
    /// Groups the triples `(position, a, b)`; `parallel` runs on the current pool.
    pub(super) fn from_triples(mut triples: Vec<(usize, u32, u32)>, parallel: bool) -> Self {
        if parallel {
            triples.par_sort_unstable();
        } else {
            triples.sort_unstable();
        }
        let t = &triples;
        let first = move |&k: &usize| k == 0 || t[k - 1].0 != t[k].0;
        let group = move |k: usize| (t[k].0, k);
        let pair = |&(_, a, b): &(usize, u32, u32)| (a, b);
        let (mut starts, terms): (Vec<_>, Vec<_>) = if parallel {
            rayon::join(
                || {
                    (0..t.len())
                        .into_par_iter()
                        .filter(first)
                        .map(group)
                        .collect()
                },
                || t.par_iter().map(pair).collect(),
            )
        } else {
            (
                (0..t.len()).filter(first).map(group).collect(),
                t.iter().map(pair).collect(),
            )
        };
        starts.push((usize::MAX, t.len()));
        Self { starts, terms }
    }

    #[cfg(target_arch = "x86_64")]
    fn accumulate_rounded_f64_fma(
        &self,
        vf: &mut [f64],
        sf: &[f64],
        pool: Option<&rayon::ThreadPool>,
    ) {
        #[target_feature(enable = "fma")]
        unsafe fn run_range(
            starts: &[(usize, usize)],
            terms: &[(u32, u32)],
            scaled: &[f64],
            vals: &[f64],
            out: &mut [f64],
            g0: usize,
        ) {
            for (k, slot) in out.iter_mut().enumerate() {
                let g = g0 + k;
                let mut v = vals[starts[g].0];
                for &(a, b) in &terms[starts[g].1..starts[g + 1].1] {
                    v = scaled[a as usize].mul_add(scaled[b as usize], v);
                }
                *slot = v;
            }
        }
        #[target_feature(enable = "fma")]
        unsafe fn run_serial(
            starts: &[(usize, usize)],
            terms: &[(u32, u32)],
            scaled: &[f64],
            values: &mut [f64],
            groups: usize,
        ) {
            for g in 0..groups {
                let p = starts[g].0;
                let mut v = values[p];
                for &(a, b) in &terms[starts[g].1..starts[g + 1].1] {
                    v = scaled[a as usize].mul_add(scaled[b as usize], v);
                }
                values[p] = v;
            }
        }
        let groups = self.starts.len().saturating_sub(1);
        if let Some(pool) =
            pool.filter(|p| p.current_num_threads() > 1 && self.terms.len() >= 16384)
        {
            crate::algebra::scratch::with_scratch(|sums: &mut Vec<f64>| {
                sums.resize(groups, 0.0);
                let starts = &self.starts;
                let terms = &self.terms;
                let vals: &[f64] = &*vf;
                pool.install(|| {
                    sums[..groups]
                        .par_chunks_mut(64)
                        .enumerate()
                        .for_each(|(ci, chunk)| unsafe {
                            run_range(starts, terms, sf, vals, chunk, ci * 64);
                        });
                });
                for g in 0..groups {
                    vf[starts[g].0] = sums[g];
                }
            });
        } else {
            unsafe { run_serial(&self.starts, &self.terms, sf, vf, groups) };
        }
    }

    /// Binary64: `values[p] += Σ scaled[a]·scaled[b]` as an FMA chain.
    /// On x86_64 with hardware FMA, dispatches to a non-generic
    /// `#[target_feature(enable = "fma")]` helper compiled once for `f64`.
    pub(super) fn accumulate_rounded<T: FloatT>(
        &self,
        values: &mut [T],
        scaled: &[T],
        pool: Option<&rayon::ThreadPool>,
    ) {
        let groups = self.starts.len().saturating_sub(1);
        if groups == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>()
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: `T == f64` checked by TypeId and CPU supports FMA.
            let vf = unsafe {
                std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<f64>(), values.len())
            };
            let sf =
                unsafe { std::slice::from_raw_parts(scaled.as_ptr().cast::<f64>(), scaled.len()) };
            self.accumulate_rounded_f64_fma(vf, sf, pool);
            return;
        }
        if let Some(pool) =
            pool.filter(|p| p.current_num_threads() > 1 && self.terms.len() >= 16384)
        {
            crate::algebra::scratch::with_scratch(|sums: &mut Vec<T>| {
                sums.resize(groups, T::zero());
                let starts = &self.starts;
                let terms = &self.terms;
                let vals: &[T] = &*values;
                pool.install(|| {
                    sums[..groups]
                        .par_iter_mut()
                        .enumerate()
                        .with_min_len(64)
                        .for_each(|(g, out)| {
                            let mut v = vals[starts[g].0];
                            for &(a, b) in &terms[starts[g].1..starts[g + 1].1] {
                                v = scaled[a as usize].mul_add(scaled[b as usize], v);
                            }
                            *out = v;
                        });
                });
                for g in 0..groups {
                    values[starts[g].0] = sums[g];
                }
            });
            return;
        }
        for g in 0..groups {
            let p = self.starts[g].0;
            let mut v = values[p];
            for &(a, b) in &self.terms[self.starts[g].1..self.starts[g + 1].1] {
                v = scaled[a as usize].mul_add(scaled[b as usize], v);
            }
            values[p] = v;
        }
    }

    /// `values[p] += Σ scaled[a]·scaled[b]`, one exact accumulation per entry.
    pub(super) fn accumulate<T: FloatT>(
        &self,
        values: &mut [T],
        scaled: &[T],
        pool: Option<&rayon::ThreadPool>,
    ) {
        let one = T::one();
        let groups = self.starts.len() - 1;
        let entry = |g: usize, current: T| {
            let range = self.starts[g].1..self.starts[g + 1].1;
            T::dot_fma(
                std::iter::once((&current, &one)).chain(
                    self.terms[range]
                        .iter()
                        .map(|&(a, b)| (&scaled[a as usize], &scaled[b as usize])),
                ),
            )
        };
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => {
                crate::algebra::scratch::with_scratch(|sums: &mut Vec<T>| {
                    sums.resize(groups, T::zero());
                    pool.install(|| {
                        sums.par_iter_mut().enumerate().for_each(|(g, s)| {
                            *s = entry(g, values[self.starts[g].0]);
                        });
                    });
                    for (g, &v) in sums.iter().enumerate() {
                        values[self.starts[g].0] = v;
                    }
                });
            }
            None => {
                for g in 0..groups {
                    let p = self.starts[g].0;
                    values[p] = entry(g, values[p]);
                }
            }
        }
    }
}

#[cfg(test)]
mod soc3_rank2_tests {
    use super::*;

    #[test]
    fn soc3_rank2_matches_full_soc_gram_f64_and_mpfr() {
        fn check<T: FloatT>(rho_val: f64) {
            // Valid Lorentz vector w with w0 = sqrt(1 + w1^2 + w2^2)
            let w1: T = (1.75).as_T();
            let w2: T = (-2.3).as_T();
            let w0: T = (T::one() + w1 * w1 + w2 * w2).sqrt();
            let w = [w0, w1, w2];
            let eta: T = (0.37).as_T();
            let rho: T = rho_val.as_T();
            let one_minus_rho2: T = (T::one() - rho) * (T::one() + rho);
            let d = 4;

            let a1: Vec<T> = [0.5, -1.2, 3.1, 0.7].iter().map(|&v| v.as_T()).collect();
            let a0: Vec<T> = a1.iter().map(|&v| rho * v).collect();
            let a2: Vec<T> = [-0.9, 2.4, -0.3, 1.8].iter().map(|&v| v.as_T()).collect();

            // Full 3-row SOC scaling: B_full = W^{-1} [rho*a1; a1; a2]
            let mut a_full = vec![T::zero(); 3 * d];
            a_full[..d].copy_from_slice(&a0);
            a_full[d..2 * d].copy_from_slice(&a1);
            a_full[2 * d..3 * d].copy_from_slice(&a2);
            let mut b_full = vec![T::zero(); 3 * d];
            let blk_full = SocPanelBlock {
                kind: PanelBlockKind::Soc,
                block: 0,
                dim: 3,
                width: d,
                rho: T::zero(),
                one_minus_rho2: T::one(),
                col_slots: None,
                positions: Vec::new(),
            };
            scale_soc_panel_block(&blk_full, &w, eta, &a_full, &mut b_full, d);

            // Compressed 2-row Soc3Rank2 scaling: B_r2 = L [a1; a2]
            let mut a_r2 = vec![T::zero(); 2 * d];
            a_r2[..d].copy_from_slice(&a1);
            a_r2[d..2 * d].copy_from_slice(&a2);
            let mut b_r2 = vec![T::zero(); 2 * d];
            let blk_r2 = SocPanelBlock {
                kind: PanelBlockKind::Soc3Rank2,
                block: 0,
                dim: 2,
                width: d,
                rho,
                one_minus_rho2,
                col_slots: None,
                positions: Vec::new(),
            };
            scale_soc3_rank2_panel_block(&blk_r2, &w, eta, &a_r2, &mut b_r2, d);

            // Compare Gram matrices B_full^T B_full vs B_r2^T B_r2
            let tol = T::epsilon() * (1e3).as_T();
            for i in 0..d {
                for j in 0..=i {
                    let mut g_full = T::zero();
                    for r in 0..3 {
                        g_full += b_full[r * d + i] * b_full[r * d + j];
                    }
                    let g_r2 = b_r2[i] * b_r2[j] + b_r2[d + i] * b_r2[d + j];
                    let err = (g_full - g_r2).abs();
                    let scale = T::max(T::one(), g_full.abs());
                    assert!(
                        err <= tol * scale,
                        "gram mismatch (rho={rho_val}) at ({i},{j}): err={err:?}"
                    );
                }
            }
        }
        for &rho in &[0.0, -0.5, -0.999999, -1.0, 0.75, 1.0] {
            check::<f64>(rho);
            check::<sdpx_arithmetic::Bits128>(rho);
            check::<sdpx_arithmetic::Bits512>(rho);
        }
    }

    #[test]
    fn detect_soc3_rank2_rejects_near_unit_proportionality_4b() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Scalar;
        // Review 4b counterexample at 256 bits:
        // a_0 = (1, 1 + eps, 1, 1), a_1 = (1, 1, 1, 1), v = (1/eps, -1/eps, 0, 0).
        // rho = 1 must require exact signed equality; a 1-ulp deviation must be rejected.
        type T = sdpx_arithmetic::Bits256;
        let one = T::one();
        let eps = T::epsilon();
        let a_vals = vec![
            one,
            one + eps,
            one,
            one, // row 0
            one,
            one,
            one,
            one, // row 1
        ];
        let positions: Vec<usize> = (0..8).collect();
        assert!(
            detect_soc3_rank2(&positions, 4, &a_vals).is_none(),
            "rho=1 with 1-ulp deviation must NOT discard row 0"
        );
        // Exact signed equality for rho = +1 and rho = -1 must be accepted.
        let exact_pos = vec![one, one, one, one, one, one, one, one];
        assert_eq!(
            detect_soc3_rank2(&positions, 4, &exact_pos),
            Some((one, T::zero()))
        );
        let exact_neg = vec![-one, -one, -one, -one, one, one, one, one];
        assert_eq!(
            detect_soc3_rank2(&positions, 4, &exact_neg),
            Some((-one, T::zero()))
        );
    }

    #[test]
    fn transpose_gemv_exact_across_worker_counts_4a() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Scalar;
        // Review 4a counterexample at 256 bits:
        // 64 consecutive 3D SOC blocks, 4 dense columns, a_0 = a_1, a_2[0] = 1,
        // x has H = 2^260 at row 3*0+2, -H at row 3*32+2, 1 at row 3*33+2.
        // Exact dot product = 1; must be bit-for-bit identical for 1, 2, 4 workers
        // and match CSC reference for both beta = 0 and nonzero initial output.
        type T = sdpx_arithmetic::Bits256;
        let n_blocks = 64usize;
        let m = 3 * n_blocks;
        let n = 4usize;
        let one = T::one();
        let zero = T::zero();
        let two = one + one;
        let h = two.powi(260);

        let mut colptr = Vec::with_capacity(n + 1);
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        colptr.push(0);
        for c in 0..n {
            for b in 0..n_blocks {
                rowval.push(3 * b);
                nzval.push(one);
                rowval.push(3 * b + 1);
                nzval.push(one);
                rowval.push(3 * b + 2);
                nzval.push(if c == 0 { one } else { zero });
            }
            colptr.push(rowval.len());
        }
        let a = CscMatrix::new(m, n, colptr, rowval, nzval);
        let mut x = vec![zero; m];
        x[2] = h;
        x[3 * 32 + 2] = -h;
        x[3 * 33 + 2] = one;

        for &(alpha, beta, init0) in &[(one, zero, zero), (-one, one, two)] {
            let mut y_ref = vec![init0; n];
            a.t().gemv(&mut y_ref, &x, alpha, beta);
            let expected0 = if beta == zero { one } else { two - one };
            assert_eq!(y_ref[0], expected0);

            for workers in [1usize, 2, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap();
                let mut y = vec![init0; n];
                let handled = parallel_csc_transpose_gemv(&a, &mut y, &x, alpha, beta, Some(&pool));
                if !handled {
                    a.t().gemv(&mut y, &x, alpha, beta);
                }
                assert_eq!(
                    y, y_ref,
                    "transpose gemv mismatch for workers={workers}, alpha={alpha}, beta={beta}"
                );
            }
        }
    }

    #[test]
    fn gram_workspace_sequential_three_panel_accumulation_and_sentinels() {
        // Phase 1 hand-calculated 2-column sequential example:
        //   A_f = [[1, 2], [0, 1]], D = diag(4, 1) -> upper (4, 8, 17)
        //   B   = [[1, -1], [2, 0]]                -> upper (5, -1, 1)
        //   P   = [[1, 3]]                         -> upper (1, 3, 9)
        // Initial Schur entries at non-contiguous positions [1, 4, 6] are (100, 200, 300),
        // surrounded by sentinel values (-777) that must remain untouched.
        fn run<T: FloatT>() {
            let c = |v: i32| T::from_i32(v).unwrap();
            let d = 2usize;
            let mut work = GramWorkspace::<T>::new(d, true, false);
            assert!(work.local_tri.is_empty());
            assert!(work.total_tri.is_empty());

            let out = vec![1usize, 4, 6];
            let sentinel = c(-777);
            let mut schur = vec![
                sentinel,
                c(100),
                sentinel,
                sentinel,
                c(200),
                sentinel,
                c(300),
                sentinel,
            ];

            // Poison lower triangle (index 1 in 2×2 col-major) with a sentinel that must never be read.
            work.gram.data_mut()[1] = c(99999);

            // 1. Fixed: A_f = [[1, 2], [0, 1]] (col-major: [1, 0, 2, 1]), D = [4, 1] -> (4, 8, 17).
            let a_f = vec![c(1), c(0), c(2), c(1)];
            let w_f = vec![c(4), c(1)];
            work.add_upper(2, false, &out, &mut schur, None, |dst| {
                if T::IS_MPFR {
                    exact_gram_upper(d, 2, &a_f, GramLayout::Columns, Some(&w_f), dst, None, None);
                } else {
                    // Direct weighted Gram for f64 unit test
                    dst[0] = c(4);
                    dst[2] = c(8);
                    dst[3] = c(17);
                }
            });
            assert_eq!((schur[1], schur[4], schur[6]), (c(104), c(208), c(317)));
            assert_eq!(
                (schur[0], schur[2], schur[3], schur[5], schur[7]),
                (sentinel, sentinel, sentinel, sentinel, sentinel)
            );

            // 2. SOC: B = [[1, -1], [2, 0]] (row-major: [1, -1, 2, 0]) -> (5, -1, 1).
            let b_rows = vec![c(1), c(-1), c(2), c(0)];
            work.gram.data_mut()[1] = c(-88888);
            work.add_upper(2, false, &out, &mut schur, None, |dst| {
                if T::IS_MPFR {
                    exact_gram_upper(d, 2, &b_rows, GramLayout::Rows, None, dst, None, None);
                } else {
                    crate::algebra::syrk_upper_dispatch(b'N', d, 2, c(1), &b_rows, d, dst, None, 1);
                }
            });
            assert_eq!((schur[1], schur[4], schur[6]), (c(109), c(207), c(318)));

            // 3. Ordinary panel: P = [[1, 3]] (col-major: [1, 3]) -> (1, 3, 9).
            let p_cols = vec![c(1), c(3)];
            work.add_upper(1, false, &out, &mut schur, None, |dst| {
                if T::IS_MPFR {
                    exact_gram_upper(d, 1, &p_cols, GramLayout::Columns, None, dst, None, None);
                } else {
                    crate::algebra::syrk_upper_dispatch(b'T', d, 1, c(1), &p_cols, 1, dst, None, 1);
                }
            });
            assert_eq!((schur[1], schur[4], schur[6]), (c(110), c(210), c(327)));

            // 4. Subsequent k = 0 call must leave Schur unchanged (no stale residual from panel).
            work.add_upper(0, false, &out, &mut schur, None, |_| {
                panic!("write closure must not be called when k == 0");
            });
            assert_eq!((schur[1], schur[4], schur[6]), (c(110), c(210), c(327)));
            assert_eq!(
                (schur[0], schur[2], schur[3], schur[5], schur[7]),
                (sentinel, sentinel, sentinel, sentinel, sentinel)
            );
        }
        run::<f64>();
        run::<sdpx_arithmetic::Bits256>();
    }
}
