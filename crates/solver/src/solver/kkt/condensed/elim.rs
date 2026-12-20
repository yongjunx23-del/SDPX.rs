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

// One group of diagonal columns per rank. Between two groups exactly
// one rank owns their rectangle. Place that rank's peer columns before
// its own, so its whole job is a suffix of a smaller triangular SYRK.
struct GramOwner {
    order: Vec<usize>,
    first: usize,
}

impl GramOwner {
    fn plan(n: usize, ranks: usize, price: usize) -> Vec<Self> {
        debug_assert!(n >= ranks && ranks > 1);
        // Two ranks have only one off-diagonal rectangle to share. Keep
        // ascending prefixes and the original balanced cut in that case.
        if ranks == 2 || price == 0 {
            let cost: Vec<_> = (1..=n as u64).collect();
            return crate::mpi::cost_ranges_with_prefix(&cost, ranks, price as u64)
                .into_iter()
                .map(|(first, len)| Self {
                    order: (0..first + len).collect(),
                    first,
                })
                .collect();
        }
        let wins = |i: usize, j: usize| {
            let distance = (j + ranks - i) % ranks;
            distance != 0 && (2 * distance < ranks || (2 * distance == ranks && i < j))
        };
        let mut count = vec![1; ranks];
        let mut prefix: Vec<usize> = (0..ranks)
            .map(|i| (0..ranks).filter(|&j| wins(i, j)).count())
            .collect();
        // Charge upper-triangle dots plus encoding of the required input.
        // All ranks make the same choices using integer arithmetic.
        for _ in ranks..n {
            let j = (0..ranks)
                .min_by_key(|&i| {
                    let k = count[i] + 1;
                    triangular_number(k) + prefix[i] * k + price * (prefix[i] + k)
                })
                .unwrap();
            count[j] += 1;
            for (i, p) in prefix.iter_mut().enumerate() {
                *p += usize::from(wins(i, j));
            }
        }
        let mut at = 0;
        let groups: Vec<_> = count
            .into_iter()
            .map(|k| {
                let lo = at;
                at += k;
                lo..at
            })
            .collect();
        (0..ranks)
            .map(|i| {
                let order = (0..ranks)
                    .filter(|&j| wins(i, j))
                    .chain(std::iter::once(i))
                    .flat_map(|j| groups[j].clone())
                    .collect();
                Self {
                    order,
                    first: prefix[i],
                }
            })
            .collect()
    }

    fn length(&self) -> usize {
        triangular_number(self.order.len()) - triangular_number(self.first)
    }

    fn targets(&self) -> impl Iterator<Item = usize> + '_ {
        self.order
            .iter()
            .enumerate()
            .skip(self.first)
            .flat_map(|(k, &v)| {
                self.order[..=k]
                    .iter()
                    .map(move |&u| triangular_number(u.max(v)) + u.min(v))
            })
    }

    fn restrict<T: FloatT>(&self, n: usize, blocks: &mut [SocPanelBlock<T>]) {
        if self.order.iter().copied().eq(0..n) {
            return;
        }
        let mut location = vec![usize::MAX; n];
        let mut gather = Vec::with_capacity(self.order.len());
        for b in blocks {
            if b.width == 0 {
                continue;
            }
            let slots = b.col_slots.as_mut().unwrap();
            for (i, &s) in slots.iter().enumerate() {
                location[s as usize] = i;
            }
            // Collect the original slot for each kept entry once, then
            // apply the same permutation to every row of this cone.
            gather.clear();
            let mut selected = Vec::with_capacity(self.order.len().min(b.width));
            for (i, &j) in self.order.iter().enumerate() {
                if location[j] != usize::MAX {
                    selected.push(i as u32);
                    gather.push(location[j]);
                }
            }
            for &s in slots.iter() {
                location[s as usize] = usize::MAX;
            }
            let mut positions = Vec::with_capacity(b.dim * gather.len());
            for row in b.positions.chunks_exact(b.width) {
                positions.extend(gather.iter().map(|&i| row[i]));
            }
            *slots = selected;
            b.width = slots.len();
            b.positions = positions;
        }
    }
}

enum GramSplit {
    Local,
    Rows,
    // Each permuted column window covers all rows and rounds once.
    Columns(Vec<GramOwner>),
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
    /// matrix and scatter-add it into `schur`. Gather column owners or
    /// reduce row owners before adding this contribution.
    fn add_upper(
        &mut self,
        k: usize,
        split: &GramSplit,
        out: &[usize],
        schur: &mut [T],
        pool: Option<&rayon::ThreadPool>,
        write: impl FnOnce(&mut [T]),
    ) {
        let d = self.gram.ncols();
        let sharded = matches!(split, GramSplit::Rows);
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
        if let GramSplit::Columns(parts) = split {
            let world = crate::mpi::World::get().unwrap();
            let mut offsets = Vec::with_capacity(parts.len() + 1);
            offsets.push(0);
            for o in parts {
                offsets.push(offsets.last().unwrap() + o.length());
            }
            debug_assert_eq!(offsets[parts.len()], triangular_number(d));
            let runs = (0..parts.len()).map(|i| (i, 1)).collect::<Vec<_>>();
            let rank = world.rank();
            let owner = &parts[rank];
            let local_d = owner.order.len();
            world.gather_blocks(&runs, &offsets, &mut self.total_tri, |local| {
                let mut start = offsets[rank];
                for j in owner.first..local_d {
                    local[start..start + j + 1]
                        .copy_from_slice(&self.gram.data()[j * local_d..j * local_d + j + 1]);
                    start += j + 1;
                }
            });
            for (k, &value) in parts
                .iter()
                .flat_map(GramOwner::targets)
                .zip(&self.total_tri)
            {
                schur[out[k]] += value;
            }
            return;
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
    /// A-matrix value indices (`dim × width`, row-major). Keep these instead
    /// of a matrix copy when a streamed rank-two panel reads A directly.
    pub(super) positions: Vec<usize>,
}

impl<T: FloatT> SocPanelBlock<T> {
    /// Expand the active columns only. Scratch may contain a different block.
    fn gather(&self, a: &[T], dst: &mut [T], d: usize) {
        if self.width == 0 {
            dst.fill(T::zero());
            return;
        }
        let slots = self.col_slots.as_ref().unwrap();
        for (row, indices) in dst
            .chunks_exact_mut(d)
            .zip(self.positions.chunks_exact(self.width))
        {
            for (&col, &q) in slots.iter().zip(indices) {
                row[col as usize] = if q == usize::MAX { T::zero() } else { a[q] };
            }
        }
    }
}

pub(super) struct SocPanel<T> {
    pub(super) blocks: Vec<SocPanelBlock<T>>,
    pub(super) k: usize,
    pub(super) uniform_dim: Option<usize>,
    /// Row-major `k × d` cache, empty for direct indexed panel reads.
    pub(super) a_rows: Vec<T>,
    /// Reusable, block-aligned window of the scaled rows `B = W⁻¹A`.
    pub(super) b_rows: Vec<T>,
    pub(super) filled: bool,
    split: GramSplit,
    /// Offset of each block in the unscaled panel, in rows.
    pub(super) block_row_offsets: Vec<usize>,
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

    let (b0, b1) = b_blk.split_at_mut(d);
    let mut apply_col = |j: usize, v1: T, v2: T| {
        b0[j] = crate::algebra::fast_fma(s01, v2, s00 * v1);
        b1[j] = s11 * v2;
    };
    if !blk.positions.is_empty() {
        let at = |p: usize| if p == usize::MAX { T::zero() } else { a_blk[p] };
        let (p1, p2) = blk.positions.split_at(blk.width);
        for ((&j, &i1), &i2) in blk.col_slots.as_ref().unwrap().iter().zip(p1).zip(p2) {
            apply_col(j as usize, at(i1), at(i2));
        }
    } else {
        let (a1, a2) = a_blk.split_at(d);
        if let Some(slots) = &blk.col_slots {
            for &slot in slots {
                let j = slot as usize;
                apply_col(j, a1[j], a2[j]);
            }
        } else {
            for j in 0..d {
                apply_col(j, a1[j], a2[j]);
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

/// Null direction shared by the dense columns of a Lorentz block.
/// Private columns are free to have all three components.
#[derive(Copy, Clone)]
pub(super) struct NullAxis {
    axis: usize,
    negative: bool,
}

impl NullAxis {
    fn detect<T: FloatT>(
        pos: &[usize],
        a: &[T],
        width: usize,
        dense: impl Fn(usize) -> bool,
    ) -> Option<(Self, usize)> {
        if !T::IS_MPFR || width == 0 || pos.len() != 3 * width {
            return None;
        }
        let entry = |r: usize, c: usize| match pos[r * width + c] {
            usize::MAX => T::zero(),
            i => a[i],
        };
        let first = (0..width).find(|&j| dense(j) && !entry(0, j).is_zero())?;
        for axis in [1, 2] {
            let negative = entry(axis, first) == -entry(0, first);
            let signed = |x: T| if negative { -x } else { x };
            if (0..width).all(|j| !dense(j) || signed(entry(axis, j)) == entry(0, j)) {
                let other = (0..width).any(|j| dense(j) && !entry(3 - axis, j).is_zero());
                return Some((Self { axis, negative }, 1 + usize::from(other)));
            }
        }
        None
    }

    /// Rotate the square root of W⁻² so the last coordinate vanishes
    /// on the dense panel. Writing (x,y,z) in signed axis order, set
    /// a = w₀ − wᵧ, h = (x − y)/a, r = z − w_z h. The rows
    /// [(a(x+y) − w_z(z+r))/√2, r, h/√2] / η have squared norm
    /// (2(w₀x − wᵧy − w_z z)² − x² + y² + z²) / η².
    fn rotate<T: FloatT>(self, w: &[T], inv: T) -> impl Fn(T, T, T) -> [T; 3] {
        let signed = move |x: T| if self.negative { -x } else { x };
        let wy = signed(w[self.axis]);
        let wz = w[3 - self.axis];
        let a = if wy > T::zero() {
            (T::one() + wz * wz) / (w[0] + wy)
        } else {
            w[0] - wy
        };
        let ai = a.recip();
        let half = T::FRAC_1_SQRT_2() * inv;
        let scale = T::SQRT_2() * inv;
        move |x, y, z| {
            let y = signed(y);
            if x == y {
                return [scale * a.mul_add(x, -(wz * z)), z * inv, T::zero()];
            }
            let h = (x - y) * ai;
            let r = (-wz).mul_add(h, z);
            [half * a.mul_add(x + y, -(wz * (z + r))), r * inv, half * h]
        }
    }
}

// Each column restricted to one cone can be eliminated locally. A change
// of variables separates the scalar pivots from the dense Schur system.
// No sparse coupling or second weighted Gram has to be formed.
struct Single<T> {
    block: usize,
    local: usize,
    basis: NullAxis,
    tail: T,
    aux: [usize; 3],
    pos: Vec<[usize; 2]>,
    pivot: usize,
    diag: T,
    cross: Vec<T>,
}

struct Ortho {
    block: usize,
    row: usize,
}
pub(super) struct Projected<T> {
    fixed: Vec<Ortho>,
    sparse: Vec<Ortho>,
    number: Vec<usize>,
    global: Vec<usize>,
    single: Vec<Single<T>>,
    secondary: Vec<(Vec<usize>, Vec<usize>)>,
    extra: Vec<T>,
    gram: GramWorkspace<T>,
    panel: Vec<T>,
    out: Vec<usize>,
}

impl<T: FloatT> Projected<T> {
    pub(super) fn new(a: &CscMatrix<T>, blocks: &[Block<T>]) -> Option<Self> {
        let mut private = vec![usize::MAX; a.n];
        let mut count = 0;
        let mut first_row = 0usize;
        for (idx, b) in blocks.iter().enumerate() {
            let rows = match &b.scaling {
                Scaling::SocElim { rows, .. } if rows.len() == 3 => rows,
                Scaling::Orthant { .. } => continue,
                _ => return None,
            };
            first_row += rows[0].len();
            let mut p = None;
            for &(j, _) in rows.iter().flatten() {
                let r = &a.rowval[a.colptr[j]..a.colptr[j + 1]];
                if r[0] >= b.rows.start && r[r.len() - 1] < b.rows.end {
                    if p.is_some_and(|i| i != j) {
                        return None;
                    }
                    p = Some(j);
                }
            }
            private[p?] = idx;
            count += 1;
        }
        let n = a.n;
        let t = n - count;
        // Only build a rectangular panel when the independent pivots
        // outnumber the shared variables and touch most of them.
        if t < 2 || count < 16 || count < t || 2 * first_row < count * t {
            return None;
        }
        let mut global = Vec::with_capacity(t);
        let mut number = vec![t; n];
        for (j, &i) in private.iter().enumerate() {
            if i == usize::MAX {
                number[j] = global.len();
                global.push(j);
            }
        }

        let mut single = Vec::with_capacity(count);
        let mut wide = Vec::new();
        let mut links = 0;
        for (j, &block) in private.iter().enumerate() {
            if block == usize::MAX {
                continue;
            }
            let Scaling::SocElim { rows, .. } = &blocks[block].scaling else {
                unreachable!()
            };
            let mut pos = vec![usize::MAX; 3 * (t + 1)];
            for (r, row) in rows.iter().enumerate() {
                for &(col, q) in row {
                    pos[r * (t + 1) + number[col]] = q;
                }
            }
            let (basis, rank) = NullAxis::detect(&pos, &a.nzval, t + 1, |i| i < t)?;
            links += pos[..t].iter().filter(|&&q| q != usize::MAX).count();
            let aux = [t, t + basis.axis * (t + 1), t + (3 - basis.axis) * (t + 1)].map(|i| pos[i]);
            if aux.iter().all(|&q| q == usize::MAX || a.nzval[q].is_zero()) {
                return None;
            }
            let pos = (0..t)
                .map(|i| [pos[i], pos[i + (3 - basis.axis) * (t + 1)]])
                .collect();
            let s = Single {
                block,
                local: j,
                basis,
                pos,
                aux,
                tail: T::zero(),
                pivot: 0,
                diag: T::zero(),
                cross: vec![T::zero(); t],
            };
            if rank == 1 {
                single.push(s);
            } else {
                wide.push(s);
            }
        }
        if links * 2 < count * t {
            return None;
        }
        let split = single.len();
        single.append(&mut wide);
        if crate::receipt::profile_requested() {
            eprintln!(
                "LOCAL_GRAM pivots={count} shared={t} rows={}",
                2 * count - split
            );
        }
        let mut fixed = Vec::new();
        let mut sparse = Vec::new();
        let mut entries = 0usize;
        for (block, b) in blocks.iter().enumerate() {
            if let Scaling::Orthant { rows, .. } = &b.scaling {
                for (row, items) in rows.iter().enumerate() {
                    if items.len() <= t.isqrt() {
                        sparse.push(Ortho { block, row });
                    } else {
                        fixed.push(Ortho { block, row });
                        entries += items.len();
                    }
                }
            }
        }
        if 4 * entries < t * fixed.len() {
            return None;
        }
        let panel = vec![T::zero(); t * (count + fixed.len())];
        // The second projected row is a multiple of a fixed input row.
        // Group identical supports so a narrow row never pays for a
        // full-width Gram. Cap fragmented plans at one dense tail.
        let mut groups = std::collections::BTreeMap::<Vec<usize>, Vec<usize>>::new();
        for (i, s) in single.iter().enumerate().skip(split) {
            let col = s
                .pos
                .iter()
                .enumerate()
                .filter_map(|(j, p)| (p[1] != usize::MAX).then_some(j))
                .collect();
            groups.entry(col).or_default().push(i);
        }
        let secondary: Vec<_> = if groups.values().map(Vec::len).sum::<usize>() >= groups.len() * 2
        {
            groups.into_iter().collect()
        } else {
            vec![((0..t).collect(), (split..count).collect())]
        };
        let extra = vec![
            T::zero();
            secondary
                .iter()
                .map(|(c, r)| c.len() * r.len())
                .max()
                .unwrap_or(0)
        ];
        Some(Self {
            global,
            single,
            secondary,
            extra,
            gram: GramWorkspace::new(t, true, false),
            number,
            fixed,
            sparse,
            panel,
            out: Vec::new(),
        })
    }

    pub(super) fn pattern(&mut self) -> (Vec<usize>, Vec<usize>) {
        let n = self.global.len() + self.single.len();
        let mut ptr = vec![0];
        let mut rows = Vec::new();
        let mut g = 0;
        for j in 0..n {
            if self.global.get(g) == Some(&j) {
                self.out.extend(rows.len()..rows.len() + g + 1);
                rows.extend_from_slice(&self.global[..=g]);
                g += 1;
            } else {
                rows.push(j);
            }
            ptr.push(rows.len());
        }
        for s in &mut self.single {
            s.pivot = ptr[s.local];
        }
        (ptr, rows)
    }

    pub(super) fn accumulate(
        &mut self,
        schur: &mut [T],
        blocks: &[Block<T>],
        a: &[T],
        pool: Option<&rayon::ThreadPool>,
    ) -> bool {
        let t = self.global.len();
        let n = self.single.len();
        let timer = crate::receipt::start();
        let project = |(s, panel): (&mut Single<T>, &mut [T])| {
            let Scaling::SocElim { w, eta, .. } = &blocks[s.block].scaling else {
                unreachable!()
            };
            let basis = s.basis;
            let rotate = basis.rotate(w, eta.recip());
            let value = |q: usize| if q == usize::MAX { T::zero() } else { a[q] };
            // For a private column p and a shared panel G, use
            // d=pᵀp, V=pᵀG/d and ĜᵀĜ=Gᵀ(I−ppᵀ/d)G. Build Ĝ through
            // two orthogonal directions normal to p, avoiding downdates.
            let [x, y, z] = s.aux.map(value);
            let [ax, b, c] = rotate(x, y, z);
            let r2 = b.mul_add(b, c * c);
            let d = ax.mul_add(ax, r2);
            if !(d > T::zero()) {
                return false;
            }
            s.diag = d;
            let inv = d.recip();
            let (u, v, w) = if r2.is_zero() {
                (T::zero(), T::one(), T::zero())
            } else {
                let r = r2.sqrt();
                let h = d.sqrt().recip();
                (r * h, -ax * h * (b / r), c / r)
            };
            // All shared columns are (x, ±x, z) before rotation.
            // Compose the two maps once, then read only x and z.
            let one = T::one();
            let zero = T::zero();
            let sx = rotate(one, if basis.negative { -one } else { one }, zero)[0];
            let [zx, zy, _] = rotate(zero, zero, one);
            let (xx, xz, zz) = (u * sx, T::dot_slices(&[u, v], &[zx, zy]), w * zy);
            let (cx, cz) = (ax * sx * inv, T::dot_slices(&[ax, b], &[zx, zy]) * inv);
            s.tail = zz;
            let left = panel;
            for (j, &[x, z]) in s.pos.iter().enumerate() {
                let x = value(x);
                if z == usize::MAX {
                    left[j] = xx * x;
                    s.cross[j] = cx * x;
                } else {
                    let z = value(z);
                    left[j] = xx.mul_add(x, xz * z);
                    s.cross[j] = cx.mul_add(x, cz * z);
                }
            }
            true
        };
        let (top, bottom) = self.panel.split_at_mut(t * n);
        let ok = match pool {
            Some(pool) => pool.install(|| {
                self.single
                    .par_iter_mut()
                    .zip(top.par_chunks_mut(t))
                    .all(project)
            }),
            None => self.single.iter_mut().zip(top.chunks_mut(t)).all(project),
        };
        if !ok {
            return false;
        }
        for s in &self.single {
            schur[s.pivot] = s.diag;
        }
        crate::receipt::finish("elim.project", timer);
        let timer = crate::receipt::start();
        let linear = |(o, dst): (&Ortho, &mut [T])| {
            let Scaling::Orthant { rows, w } = &blocks[o.block].scaling else {
                unreachable!()
            };
            let v = w[o.row].recip();
            for &(j, q) in &rows[o.row] {
                dst[self.number[j]] = v * a[q];
            }
        };
        match pool {
            Some(pool) => pool.install(|| {
                self.fixed
                    .par_iter()
                    .zip(bottom.par_chunks_mut(t))
                    .for_each(linear)
            }),
            None => self.fixed.iter().zip(bottom.chunks_mut(t)).for_each(linear),
        }
        for o in &self.sparse {
            let Scaling::Orthant { rows, w } = &blocks[o.block].scaling else {
                unreachable!()
            };
            let v = w[o.row].recip();
            let items = &rows[o.row];
            for (k, &(j, q)) in items.iter().enumerate() {
                let x = a[q] * v;
                let col = triangular_number(self.number[j]);
                for &(i, p) in &items[..=k] {
                    let h = self.out[col + self.number[i]];
                    schur[h] = x.mul_add(a[p] * v, schur[h]);
                }
            }
        }
        crate::receipt::finish("elim.orthant", timer);
        let timer = crate::receipt::start();
        let rows = n + self.fixed.len();
        self.gram
            .add_upper(rows, &GramSplit::Local, &self.out, schur, pool, |dst| {
                exact_gram_upper(
                    t,
                    rows,
                    &self.panel,
                    GramLayout::Rows,
                    None,
                    dst,
                    pool,
                    None,
                );
            });
        crate::receipt::finish("elim.panel", timer);
        let timer = crate::receipt::start();
        for (cols, ids) in &self.secondary {
            let d = cols.len();
            let k = ids.len();
            let vals = &mut self.extra[..d * k];
            let fill = |(&i, dst): (&usize, &mut [T])| {
                let s = &self.single[i];
                for (&j, v) in cols.iter().zip(dst) {
                    let q = s.pos[j][1];
                    *v = if q == usize::MAX {
                        T::zero()
                    } else {
                        s.tail * a[q]
                    };
                }
            };
            match pool {
                Some(p) => p.install(|| ids.par_iter().zip(vals.par_chunks_mut(d)).for_each(fill)),
                None => ids.iter().zip(vals.chunks_mut(d)).for_each(fill),
            }
            let g = &mut self.gram.gram.data_mut()[..d * d];
            exact_gram_upper(d, k, vals, GramLayout::Rows, None, g, pool, None);
            for (j, &b) in cols.iter().enumerate() {
                for (i, &a) in cols[..=j].iter().enumerate() {
                    schur[self.out[triangular_number(b) + a]] += g[j * d + i];
                }
            }
        }
        crate::receipt::finish("elim.tail", timer);
        true
    }

    /// In the new variables u' = u + Vx, the local system is
    /// diag(ĜᵀĜ, d). Apply bₓ − Vᵀ bᵤ on entry and u' − Vx on exit.
    pub(super) fn transform(&self, x: &mut [T], adjoint: bool, pool: Option<&rayon::ThreadPool>) {
        let timer = crate::receipt::start();
        let vals: Vec<T> = if adjoint {
            self.single.iter().map(|s| x[s.local]).collect()
        } else {
            self.global.iter().map(|&j| x[j]).collect()
        };
        let dot = |i: usize| {
            if adjoint {
                T::dot_fma(self.single.iter().zip(&vals).map(|(s, a)| (&s.cross[i], a)))
            } else {
                T::dot_slices(&self.single[i].cross, &vals)
            }
        };
        let n = if adjoint {
            self.global.len()
        } else {
            self.single.len()
        };
        let shifts: Vec<_> = match pool {
            Some(pool) => pool.install(|| (0..n).into_par_iter().map(dot).collect()),
            None => (0..n).map(dot).collect(),
        };
        for (i, v) in shifts.into_iter().enumerate() {
            x[if adjoint {
                self.global[i]
            } else {
                self.single[i].local
            }] -= v;
        }
        crate::receipt::finish("elim.transform", timer);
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
        light: Option<NullAxis>,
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
                        light: None,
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
        // Complete the clique only with columns that co-occur with every
        // dense column. This puts more whole blocks in the Gram panel
        // without introducing any new structural Schur entries.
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
                        light: _,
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
                                light: None,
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
        let split = match world.filter(|w| soc_blocks.len() >= w.size().saturating_mul(2)) {
            Some(w) if T::IS_MPFR && dense.len() >= w.size() => {
                let k = soc_blocks.iter().map(|b| b.dim).sum();
                let price = if T::residue_gram_applies(dense.len(), k, false) {
                    128
                } else {
                    0
                };
                let parts = GramOwner::plan(dense.len(), w.size(), price);
                parts[w.rank()].restrict(dense.len(), &mut soc_blocks);
                GramSplit::Columns(parts)
            }
            Some(w) => {
                let costs: Vec<u64> = soc_blocks.iter().map(|b| b.dim as u64).collect();
                let (b0, blen) = crate::mpi::cost_ranges(&costs, w.size())[w.rank()];
                soc_blocks = soc_blocks.into_iter().skip(b0).take(blen).collect();
                GramSplit::Rows
            }
            None => GramSplit::Local,
        };
        let soc_sharded = matches!(split, GramSplit::Rows);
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
        let has_soc_panel = soc_row.iter().any(|&v| v);
        // Mixed blocks still feed the sparse plan, including their
        // diagonal and off-panel couplings. Only omit proven zero rows
        // from the dense Gram matrix.
        if T::IS_MPFR && !dense.is_empty() {
            for source in &mut sources {
                if let Source::Soc {
                    light,
                    first,
                    width,
                    positions,
                    ..
                } = source
                {
                    let start = rows[*first].0;
                    if let Some((basis, count)) =
                        NullAxis::detect(positions, a_values, *width, |c| in_panel(start + c))
                    {
                        *light = Some(basis);
                        soc_row[*first + count..*first + 3].fill(true);
                    }
                }
            }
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

        let soc_panel = has_soc_panel.then(|| {
            let uniform_dim = soc_blocks
                .first()
                .map(|b| (b.kind, b.dim))
                .filter(|&(kind, dim)| soc_blocks.iter().all(|b| b.kind == kind && b.dim == dim))
                .map(|(_, dim)| dim);
            let d = match &split {
                GramSplit::Columns(o) => o[world.unwrap().rank()].order.len(),
                _ => dense.len(),
            };
            let mut block_row_offsets = Vec::with_capacity(soc_blocks.len());
            let mut off = 0usize;
            for blk in &soc_blocks {
                block_row_offsets.push(off);
                off += blk.dim;
            }
            // A wide pool needs several independent row groups per
            // window. Balance the windows so the last one is not a tiny,
            // serial tail. Never split an individual cone across windows.
            let panel_rows = if T::IS_MPFR
                && T::residue_gram_applies(d, k_soc, false)
                && k_soc * d >= (192 << 20) / std::mem::size_of::<T>()
            {
                let max_dim = soc_blocks.iter().map(|b| b.dim).max().unwrap_or(0);
                let threads = pool.map_or(1, |p| p.current_num_threads());
                let rows = (96 * threads).max(6144);
                let cap = rows
                    .min((384 << 20) / std::mem::size_of::<T>() / d)
                    .max(max_dim);
                let balanced = k_soc.div_ceil(k_soc.div_ceil(cap));
                k_soc.min(match uniform_dim {
                    Some(dim) => balanced.next_multiple_of(dim),
                    None => balanced + max_dim - 1, // slack for a variable-height boundary
                })
            } else {
                k_soc
            };
            let panel = |rows| {
                let len = rows * d;
                pool.and_then(|p| crate::algebra::scratch::spread_vec(len, |_| T::zero(), p))
                    .unwrap_or_else(|| vec![T::zero(); len])
            };
            // Rank-two blocks read directly from CSC. When they cover most
            // rows, gather the remaining blocks into per-worker scratch
            // instead of caching a second MPFR copy of the whole panel.
            let indexed = panel_rows < k_soc
                || (T::IS_MPFR
                    && soc_blocks
                        .iter()
                        .filter(|b| b.kind == PanelBlockKind::Soc3Rank2)
                        .map(|b| b.dim)
                        .sum::<usize>()
                        > k_soc / 2);
            SocPanel {
                blocks: soc_blocks,
                k: k_soc,
                uniform_dim,
                a_rows: if indexed { Vec::new() } else { panel(k_soc) },
                b_rows: panel(panel_rows),
                filled: false,
                split,
                block_row_offsets,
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
                light,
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
                if let Some(basis) = light {
                    let rotate = basis.rotate(w, inv);
                    for c in 0..*width {
                        let col =
                            rotate(entry(0, c), entry(basis.axis, c), entry(3 - basis.axis, c));
                        for (r, v) in col.into_iter().enumerate() {
                            // SAFETY: the block owns these three row spans.
                            unsafe {
                                values.put(start + r * width + c, v);
                            }
                        }
                    }
                    return;
                }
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
            self.gram_work.add_upper(
                k,
                if fixed.sharded {
                    &GramSplit::Rows
                } else {
                    &GramSplit::Local
                },
                &self.out,
                schur,
                pool,
                |dst| {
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
                },
            );
        }
        crate::receipt::finish("elim.fixed", timer);
        let timer = crate::receipt::start();
        if let Some(soc) = self.soc_panel.as_mut() {
            let d = match &soc.split {
                GramSplit::Columns(o) => o[crate::mpi::World::get().unwrap().rank()].order.len(),
                _ => self.dense.len(),
            };
            if !soc.filled && !soc.a_rows.is_empty() {
                let mut rest = soc.a_rows.as_mut_slice();
                let mut pairs: Vec<(&mut SocPanelBlock<T>, &mut [T])> =
                    Vec::with_capacity(soc.blocks.len());
                for blk in &mut soc.blocks {
                    let (a_blk, tail) = std::mem::take(&mut rest).split_at_mut(blk.dim * d);
                    rest = tail;
                    pairs.push((blk, a_blk));
                }
                let fill_blk = |(blk, a_blk): (&mut SocPanelBlock<T>, &mut [T])| {
                    blk.gather(a, a_blk, d);
                    let slots = blk.col_slots.as_ref().unwrap();
                    let all_dense =
                        blk.width == d && slots.iter().enumerate().all(|(i, &s)| s as usize == i);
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
            let sqrt2 = T::SQRT_2();
            let streamed = soc.b_rows.len() < soc.k * d;
            let scale = |blk: &SocPanelBlock<T>, a_blk: &[T], b_blk: &mut [T]| {
                // The previous tile may have stored a different set of columns.
                if streamed && blk.width < d {
                    b_blk.fill(T::zero());
                }
                match blk.kind {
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
                }
            };
            let k_soc = soc.k;
            let input = &soc.a_rows;
            let descriptors = &soc.blocks;
            let uniform_dim = soc.uniform_dim;
            let offsets = &soc.block_row_offsets;
            let run_one = |(i, out): (usize, &mut [T])| {
                let blk = &descriptors[i];
                if blk.width == 0 {
                    out.fill(T::zero());
                    return;
                }
                if !input.is_empty() {
                    let start = offsets[i] * d;
                    scale(blk, &input[start..start + out.len()], out);
                } else if blk.kind == PanelBlockKind::Soc3Rank2 {
                    scale(blk, a, out);
                } else {
                    crate::algebra::scratch::with_scratch(|tmp: &mut Vec<T>| {
                        tmp.resize(out.len(), T::zero());
                        blk.gather(a, tmp, d);
                        scale(blk, tmp, out);
                    });
                }
            };
            let mut fill = |row: usize, dst: &mut [T]| {
                let mut used = dst.len();
                let timer = crate::receipt::start();
                if let Some(dim) = uniform_dim {
                    let stride = dim * d;
                    let fill_block = |(i, out): (usize, &mut [T])| run_one((row / dim + i, out));
                    match pool.filter(|p| p.current_num_threads() > 1) {
                        Some(pool) => pool.install(|| {
                            dst.par_chunks_exact_mut(stride)
                                .enumerate()
                                .for_each(fill_block);
                        }),
                        None => dst
                            .chunks_exact_mut(stride)
                            .enumerate()
                            .for_each(fill_block),
                    }
                } else {
                    let first = if row == 0 {
                        0
                    } else {
                        offsets.binary_search(&row).unwrap()
                    };
                    let mut b_rest = dst;
                    let mut items = Vec::with_capacity(descriptors.len().min(used / d));
                    for (i, blk) in descriptors.iter().enumerate().skip(first) {
                        let len = blk.dim * d;
                        if len > b_rest.len() {
                            break;
                        }
                        let (b_blk, tail) = b_rest.split_at_mut(len);
                        b_rest = tail;
                        items.push((i, b_blk));
                    }
                    used -= b_rest.len();
                    match pool.filter(|p| p.current_num_threads() > 1) {
                        Some(pool) => pool.install(|| items.into_par_iter().for_each(run_one)),
                        None => items.into_iter().for_each(run_one),
                    }
                }
                crate::receipt::finish("elim.soc_scale", timer);
                used / d
            };
            let panel = &mut soc.b_rows;
            self.gram_work
                .add_upper(k_soc, &soc.split, &self.out, schur, pool, |dst| {
                    let dst = &mut dst[..d * d];
                    let panel_len = panel.len();
                    let columns = match &soc.split {
                        GramSplit::Columns(parts) => {
                            parts[crate::mpi::World::get().unwrap().rank()].first..d
                        }
                        _ => 0..d,
                    };
                    if streamed || columns.len() < d {
                        if T::xsyrk_row_panels_exact(d, k_soc, columns, panel, dst, pool, &mut fill)
                        {
                            return;
                        }
                        // Out-of-range exponents: reconstruct the operand for
                        // the existing exact fallback, never add rounded tiles.
                        panel.resize(k_soc * d, T::zero());
                    }
                    fill(0, panel);
                    if T::IS_MPFR {
                        exact_gram_upper(d, k_soc, panel, GramLayout::Rows, None, dst, pool, None);
                        // Exponent ranges depend on the current scaling. One
                        // exceptional step must not disable future streaming.
                        if streamed {
                            panel.truncate(panel_len);
                            panel.shrink_to_fit();
                        }
                    } else {
                        // Row-major B is column-major Bᵀ.
                        let tile = pool.map_or(1, |p| d.div_ceil(p.current_num_threads()).max(1));
                        crate::algebra::syrk_upper_dispatch(
                            b'N',
                            d,
                            k_soc,
                            T::one(),
                            panel,
                            d,
                            dst,
                            pool,
                            tile,
                        );
                    }
                });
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
                .add_upper(k, &GramSplit::Local, &self.out, schur, pool, |dst| {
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
    fn mixed_soc_null_axis_preserves_all_gram_entries() {
        use num_traits::{FloatConst, One, Zero};
        use sdpx_arithmetic::{Bits512 as T, Scalar};
        let one = T::one();
        let zero = T::zero();
        let two = one + one;
        let eps = two.powi(-430);
        let pos: Vec<_> = (0..9).collect();
        for axis in [1, 2] {
            for sign in [one, -one] {
                let mut a = vec![zero; 9];
                a[..3].copy_from_slice(&[one, -two, one]);
                a[axis * 3..axis * 3 + 3].copy_from_slice(&[sign, -sign * two, -sign]);
                let other = 3 - axis;
                a[other * 3 + 2] = two;
                let dense = |j| j < 2;
                let (_, rank) = NullAxis::detect(&pos, &a, 3, dense).unwrap();
                assert_eq!(rank, 1);
                a[other * 3 + 1] = -one;
                let (basis, rank) = NullAxis::detect(&pos, &a, 3, dense).unwrap();
                assert_eq!(rank, 2);
                assert_eq!(basis.axis, axis);
                assert!(NullAxis::detect(&pos, &a, 3, |_| true).is_none());
                let mut w = [zero, two, -one];
                w[0] = (one + w[1] * w[1] + w[2] * w[2]).sqrt();
                let inv = one / two;
                let rotate = basis.rotate(&w, inv);
                let cols: Vec<_> = (0..3)
                    .map(|c| rotate(a[c], a[axis * 3 + c], a[other * 3 + c]))
                    .collect();
                for i in 0..3 {
                    if i < 2 {
                        assert_eq!(cols[i][2], zero);
                    }
                    let r = |j| w[0] * a[j] - w[1] * a[j + 3] - w[2] * a[j + 6];
                    for j in 0..3 {
                        let full = inv
                            * inv
                            * (two * r(i) * r(j) - a[i] * a[j]
                                + a[i + 3] * a[j + 3]
                                + a[i + 6] * a[j + 6]);
                        assert!((full - T::dot_slices(&cols[i], &cols[j])).abs() < eps);
                    }
                }
                // Near a null direction, direct subtraction would lose the leading term.
                let h = two.powi(300);
                let mut w = [h, zero, zero];
                w[axis] = sign * h;
                let v = basis.rotate(&w, one)(one, sign, zero);
                assert_eq!(v[0], T::SQRT_2() / (h + h));
                a[axis * 3] += eps;
                assert!(NullAxis::detect(&pos, &a, 3, dense).is_none());
            }
        }
    }

    #[test]
    fn cyclic_owners_cover_triangle_once() {
        for ranks in 2..=11 {
            for n in [ranks, ranks + 1, 31, 67, 192] {
                for price in [0, 128] {
                    let mut counts = vec![0u8; triangular_number(n)];
                    for owner in GramOwner::plan(n, ranks, price) {
                        assert!(owner.first < owner.order.len());
                        assert_eq!(owner.length(), owner.targets().count());
                        for target in owner.targets() {
                            counts[target] += 1;
                        }
                    }
                    assert!(counts.iter().all(|&x| x == 1));
                }
            }
        }
    }

    #[test]
    fn cyclic_owners_reconstruct_sparse_gram_windows() {
        use num_traits::{One, Zero};
        type T = sdpx_arithmetic::Bits256;
        const D: usize = 91;
        const K: usize = 86;
        let a: Vec<T> = (0..K * D)
            .map(|i| ((i * 73 % 211) as f64 / 19. - 4.).as_T())
            .collect();
        let make = || {
            (0..K / 2)
                .map(|b| {
                    let slots: Vec<_> = (0..D)
                        .rev()
                        .filter(|&j| match b % 3 {
                            0 => j % 13 != 0,
                            1 => j % 7 == 0,
                            _ => j == b,
                        })
                        .map(|j| j as u32)
                        .collect();
                    let indices = (2 * b..2 * b + 2)
                        .flat_map(|i| {
                            slots.iter().map(move |&j| {
                                let p = i * D + j as usize;
                                if p % 23 == 0 {
                                    usize::MAX
                                } else {
                                    p
                                }
                            })
                        })
                        .collect();
                    SocPanelBlock::<T> {
                        kind: PanelBlockKind::Soc3Rank2,
                        block: b,
                        dim: 2,
                        width: slots.len(),
                        rho: T::zero(),
                        one_minus_rho2: T::one(),
                        col_slots: Some(slots),
                        positions: indices,
                    }
                })
                .collect::<Vec<_>>()
        };
        let unpack = |blocks: &[SocPanelBlock<T>], d| {
            let mut bytes = vec![T::zero(); K * d];
            for (b, row) in blocks.iter().zip(bytes.chunks_exact_mut(2 * d)) {
                b.gather(&a, row, d);
            }
            bytes
        };
        let global = unpack(&make(), D);
        let mut expected = vec![T::zero(); D * D];
        exact_gram_upper(
            D,
            K,
            &global,
            GramLayout::Rows,
            None,
            &mut expected,
            None,
            None,
        );
        for ranks in [2, 3, 4, 5, 8] {
            for plan in GramOwner::plan(D, ranks, 128) {
                let mut blocks = make();
                plan.restrict(D, &mut blocks);
                let d = plan.order.len();
                let local = unpack(&blocks, d);
                for i in 0..K {
                    for (j, &k) in plan.order.iter().enumerate() {
                        assert_eq!(local[i * d + j], global[i * D + k]);
                    }
                }
                let mut out = vec![T::zero(); d * d];
                let mut scratch = vec![T::zero(); 26 * d];
                assert!(T::xsyrk_row_panels_exact(
                    d,
                    K,
                    plan.first..d,
                    &mut scratch,
                    &mut out,
                    None,
                    &mut |row, buf| {
                        buf.copy_from_slice(&local[row * d..row * d + buf.len()]);
                        buf.len() / d
                    }
                ));
                for j in plan.first..d {
                    for i in 0..=j {
                        let (u, v) = (plan.order[i], plan.order[j]);
                        assert_eq!(out[i + j * d], expected[u.min(v) + D * u.max(v)]);
                    }
                }
            }
        }
    }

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

            // Reordered CSC slots and an implicit zero in each source row.
            let mut indexed = blk_r2;
            indexed.col_slots = Some(vec![2, 0, 3, 1]);
            indexed.positions = vec![2, 0, usize::MAX, 1, d + 2, usize::MAX, d + 3, d + 1];
            let mut direct = vec![T::infinity(); 2 * d];
            scale_soc3_rank2_panel_block(&indexed, &w, eta, &a_r2, &mut direct, d);
            let mut cached = vec![T::infinity(); 2 * d];
            indexed.gather(&a_r2, &mut cached, d);
            indexed.positions.clear();
            let mut expected = vec![T::zero(); 2 * d];
            scale_soc3_rank2_panel_block(&indexed, &w, eta, &cached, &mut expected, d);
            assert_eq!(direct, expected);
            assert_eq!(cached[3], T::zero());
            assert_eq!(cached[d], T::zero());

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
    fn transpose_gemv_balances_dense_and_short_columns() {
        use num_traits::{One, Zero};
        use sdpx_arithmetic::Scalar;
        // A long dot with catastrophic cancellation, followed by singletons.
        // 64 consecutive 3D SOC blocks, 4 dense columns, a_0 = a_1, a_2[0] = 1,
        // x has H = 2^260 at row 3*0+2, -H at row 3*32+2, 1 at row 3*33+2.
        // Exact dot product = 1; must be bit-for-bit identical for 1, 2, 4 workers
        // and match CSC reference for both beta = 0 and nonzero initial output.
        type T = sdpx_arithmetic::Bits256;
        let n_blocks = 64usize;
        let m = 3 * n_blocks;
        let n = 260usize;
        let one = T::one();
        let zero = T::zero();
        let two = one + one;
        let h = two.powi(260);

        let mut colptr = Vec::with_capacity(n + 1);
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        colptr.push(0);
        for c in 0..4 {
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
        for j in 4..n {
            if j % 5 != 0 {
                rowval.push(j % m);
                nzval.push(one);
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
                let mut plan = crate::algebra::sparse_parallel::SparseParallel::new(&a);
                plan.configure(&a, Some(Arc::new(pool)));
                CondensedKKTSolver::sparse_gemv(
                    None,
                    Some(&plan),
                    &a,
                    None,
                    true,
                    &mut y,
                    &x,
                    alpha,
                    beta,
                );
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
            work.add_upper(2, &GramSplit::Local, &out, &mut schur, None, |dst| {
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
            work.add_upper(2, &GramSplit::Local, &out, &mut schur, None, |dst| {
                if T::IS_MPFR {
                    exact_gram_upper(d, 2, &b_rows, GramLayout::Rows, None, dst, None, None);
                } else {
                    crate::algebra::syrk_upper_dispatch(b'N', d, 2, c(1), &b_rows, d, dst, None, 1);
                }
            });
            assert_eq!((schur[1], schur[4], schur[6]), (c(109), c(207), c(318)));

            // 3. Ordinary panel: P = [[1, 3]] (col-major: [1, 3]) -> (1, 3, 9).
            let p_cols = vec![c(1), c(3)];
            work.add_upper(1, &GramSplit::Local, &out, &mut schur, None, |dst| {
                if T::IS_MPFR {
                    exact_gram_upper(d, 1, &p_cols, GramLayout::Columns, None, dst, None, None);
                } else {
                    crate::algebra::syrk_upper_dispatch(b'T', d, 1, c(1), &p_cols, 1, dst, None, 1);
                }
            });
            assert_eq!((schur[1], schur[4], schur[6]), (c(110), c(210), c(327)));

            // 4. Subsequent k = 0 call must leave Schur unchanged (no stale residual from panel).
            work.add_upper(0, &GramSplit::Local, &out, &mut schur, None, |_| {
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
