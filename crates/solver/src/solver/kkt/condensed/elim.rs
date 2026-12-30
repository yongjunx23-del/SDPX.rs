//! Eliminated orthant and small second-order cone panels and Schur accumulation.

use super::*;

/// Second-order cones up to this dimension are eliminated into the Schur
/// complement through their explicit `W⁻¹` instead of being retained.
pub(super) fn eliminated_soc(dim: usize) -> bool {
    dim <= 16
}

/// Small non-sampled PSD cones (`2×2`, or `3×3..=8×8` when many coupled
/// blocks exist, e.g. Primal S-Matrix multi-channel unitarity) are eliminated
/// through their explicit `W⁻¹` map into the batched `SocPanel`, avoiding
/// per-block `PsdBlock` allocations and enabling cross-cone BLAS-3 / RNS-SYRK.
pub(super) fn eliminated_psd(n: usize) -> bool {
    n == 2
}

pub(super) fn eliminated_small_psd(n: usize) -> bool {
    (3..=8).contains(&n)
}

/// Apply `X ↦ svec(A · smat(X) · Aᵀ)` for an `n × n` column-major matrix `A`
/// (`3 <= n <= 8`, `dim = n(n+1)/2 <= 36`) using stack-only buffers.
#[inline]
pub(super) fn small_psd_congruence<T: FloatT>(
    n: usize,
    a: &[T],
    a_transposed: bool,
    x: &[T],
    y: &mut [T],
) {
    debug_assert!((2..=8).contains(&n));
    let mut xm = [T::zero(); 64];
    let mut tm = [T::zero(); 64];
    let inv_sqrt2 = T::FRAC_1_SQRT_2();
    let sqrt2 = T::SQRT_2();
    let mut p = 0usize;
    for j in 0..n {
        for i in 0..j {
            let v = x[p] * inv_sqrt2;
            xm[i + j * n] = v;
            xm[j + i * n] = v;
            p += 1;
        }
        xm[j + j * n] = x[p];
        p += 1;
    }
    // T = op(A) * X (col-major `n × n`).
    for j in 0..n {
        for i in 0..n {
            let mut sum = T::zero();
            if !a_transposed {
                for k in 0..n {
                    sum = crate::algebra::fast_fma(a[i + k * n], xm[k + j * n], sum);
                }
            } else {
                for k in 0..n {
                    sum = crate::algebra::fast_fma(a[k + i * n], xm[k + j * n], sum);
                }
            }
            tm[i + j * n] = sum;
        }
    }
    // Y = T * op(A)ᵀ, upper triangle packed into `y`.
    p = 0;
    for j in 0..n {
        for i in 0..=j {
            let mut sum = T::zero();
            if !a_transposed {
                for k in 0..n {
                    sum = crate::algebra::fast_fma(tm[i + k * n], a[j + k * n], sum);
                }
            } else {
                for k in 0..n {
                    sum = crate::algebra::fast_fma(tm[i + k * n], a[k + j * n], sum);
                }
            }
            y[p] = if i == j { sum } else { sum * sqrt2 };
            p += 1;
        }
    }
}

/// Apply `H = WᵀW` (`inverse = false`) or `H⁻¹ = W⁻ᵀW⁻¹` (`inverse = true`)
/// for an eliminated `n × n` PSD cone (`3 <= n <= 8`) in factored form.
#[inline]
pub(super) fn apply_small_psd<T: FloatT>(
    n: usize,
    r: &[T],
    rinv: &[T],
    y: &mut [T],
    x: &[T],
    inverse: bool,
) {
    let dim = triangular_number(n);
    let mut tmp = [T::zero(); 36];
    if inverse {
        // M(X) = svec(Rinv X Rinvᵀ), Mᵀ(T) = svec(Rinvᵀ T Rinv).
        small_psd_congruence(n, rinv, false, x, &mut tmp[..dim]);
        small_psd_congruence(n, rinv, true, &tmp[..dim], y);
    } else {
        // M(X) = svec(Rᵀ X R), Mᵀ(T) = svec(R T Rᵀ).
        small_psd_congruence(n, r, true, x, &mut tmp[..dim]);
        small_psd_congruence(n, r, false, &tmp[..dim], y);
    }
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
    fn new(d: usize, need_gram: bool, need_local_tri: bool, need_total_tri: bool) -> Self {
        let gram = if d > 0 && need_gram {
            Matrix::zeros((d, d))
        } else {
            Matrix::zeros((0, 0))
        };
        let tri_len = d * (d + 1) / 2;
        Self {
            gram,
            local_tri: if need_local_tri {
                vec![T::zero(); tri_len]
            } else {
                Vec::new()
            },
            total_tri: if need_total_tri {
                vec![T::zero(); tri_len]
            } else {
                Vec::new()
            },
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
    /// Eliminated small PSD cone (`3 <= n <= 8`, `dim = n(n+1)/2`) stacked into
    /// the unified cross-cone BLAS-3 / RNS-SYRK panel.
    SmallPsd,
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

/// Per-cone projection mode for eliminating a private variable from a 3D SOC
/// (plus any purely-private singleton orthant rows touching only that variable).
enum SingleMode<T> {
    /// Dense columns share a null direction (`a_axis = ±a_0`): after rotating
    /// `W⁻¹`, only 1 or 2 projected rows remain.
    NullAxis {
        basis: NullAxis,
        xx: T,
        xz: T,
        tail: T,
        cx: T,
        cz: T,
    },
    /// General 3D SOC without a null axis: exact cancellation-free 3×3 Cholesky
    /// of `I_3 - p̃ p̃ᵀ / d` composed with `W⁻¹`, yielding 2 or 3 projected rows.
    General {
        c_mat: [[T; 3]; 3],
        v_row: [T; 3],
        active_rows: u8,
    },
}

// Each column restricted to one SOC3 (plus optional singleton orthant rows
// touching only that column) can be eliminated locally. A congruence transform
// separates the scalar pivots from the dense shared Schur system without
// forming any sparse coupling or second weighted Gram.
struct Single<T> {
    block: usize,
    local: usize,
    /// First private singleton orthant row `(orthant_block, local_row, a_pos)`
    /// (inline for the common 1-row epigraph case, zero extra heap allocation).
    priv_orthant: Option<(u32, u32, u32)>,
    /// Any additional private singleton orthant rows beyond the first.
    priv_orthant_extra: Vec<(u32, u32, u32)>,
    /// CSC positions of the private column's 3 entries in its SOC3 block
    /// (ordered `[0, axis, 3-axis]` for `NullAxis`, `[0, 1, 2]` for `General`).
    aux: [usize; 3],
    mode: SingleMode<T>,
    pivot: usize,
    diag: T,
}

struct Ortho {
    block: usize,
    row: usize,
}

/// Source of one virtual row in the unified streamed Gram panel.
#[derive(Clone, Copy)]
enum StreamRow {
    Primary(usize),
    Secondary(usize),
    GeneralThird(usize),
    FixedOrtho(usize),
}

pub(super) struct Projected<T> {
    fixed: Vec<Ortho>,
    sparse: Vec<Ortho>,
    number: Vec<usize>,
    global: Vec<usize>,
    single: Vec<Single<T>>,
    /// Narrow shared-support secondary groups (empty when secondary rows are
    /// merged directly into `stream_rows` for unified panel streaming).
    secondary: Vec<(Vec<usize>, Vec<usize>)>,
    /// Virtual rows streamed through `xsyrk_row_panels_exact`.
    stream_rows: Vec<StreamRow>,
    /// Bounded streaming panel (`<= 192 MiB`) reused across all Gram passes.
    stream_panel: Vec<T>,
    gram: GramWorkspace<T>,
    split: GramSplit,
    /// Maps global shared-column id `g in 0..t` to this rank's local column
    /// index `0..local_d` (or `usize::MAX` if not needed by this rank).
    local_col: Vec<usize>,
    local_d: usize,
    out: Vec<usize>,
}

impl<T: FloatT> Projected<T> {
    pub(super) fn new(
        a: &CscMatrix<T>,
        blocks: &[Block<T>],
        retained_rows: &[usize],
    ) -> Option<Self> {
        // Every non-retained block must be an orthant or a 3D eliminated SOC.
        // Retained blocks (e.g. ZeroCone equalities) are allowed as long as no
        // private variable touches any retained row.
        for b in blocks {
            match &b.scaling {
                Scaling::SocElim { rows, .. } if rows.num_rows() == 3 => {}
                Scaling::Orthant { .. }
                | Scaling::Zero
                | Scaling::Soc { .. }
                | Scaling::Ore(_)
                | Scaling::OreLimit(_)
                | Scaling::HermitianOre(_) => {}
                _ => return None,
            }
        }
        let n = a.n;
        let m = a.m;
        // Identify singleton orthant rows (touching exactly one column) so an
        // epigraph variable touching 1 SOC3 + singleton NN row(s) is recognized
        // as private and its NN diagonal is folded into the scalar pivot.
        let mut singleton_orthant: Vec<Option<(u32, u32, u32)>> = vec![None; m];
        for (bi, b) in blocks.iter().enumerate() {
            if let Scaling::Orthant { rows, .. } = &b.scaling {
                for r in 0..rows.num_rows() {
                    if rows.row_len(b.rows.start, r) == 1 {
                        let mut pos = 0usize;
                        rows.for_each(b.rows.start, r, |_, q| pos = q);
                        if bi <= u32::MAX as usize
                            && r <= u32::MAX as usize
                            && pos <= u32::MAX as usize
                        {
                            singleton_orthant[b.rows.start + r] =
                                Some((bi as u32, r as u32, pos as u32));
                        }
                    }
                }
            }
        }
        let mut is_retained = vec![false; m];
        for &r in retained_rows {
            is_retained[r] = true;
        }

        let mut private = vec![usize::MAX; n];
        let mut is_global = vec![false; n];
        let mut consumed_orthant = vec![false; m];
        let mut count = 0usize;
        let mut soc_row_nnz = 0usize;
        let mut priv_nn_first: Vec<Option<(u32, u32, u32)>> = vec![None; n];
        let mut priv_nn_extra: Vec<Vec<(u32, u32, u32)>> = Vec::new();
        let mut priv_nn_extra_idx: Vec<usize> = vec![usize::MAX; n];

        for (idx, b) in blocks.iter().enumerate() {
            let Scaling::SocElim { rows, .. } = &b.scaling else {
                continue;
            };
            // Measure shared coverage across all 3 SOC3 rows rather than only
            // row 0 (apex), so unboosted or sparse-apex formulations still qualify.
            let max_row_len = (0..3)
                .map(|r| rows.row_len(b.rows.start, r))
                .max()
                .unwrap_or(0);
            soc_row_nnz += max_row_len;
            let mut p = None;
            let mut valid = true;
            for r in 0..3 {
                rows.for_each(b.rows.start, r, |j, _| {
                    if !valid || is_global[j] {
                        return;
                    }
                    let col_rows = &a.rowval[a.colptr[j]..a.colptr[j + 1]];
                    let is_priv = !col_rows.is_empty()
                        && col_rows.iter().all(|&row| {
                            !is_retained[row]
                                && ((row >= b.rows.start && row < b.rows.end)
                                    || singleton_orthant[row].is_some())
                        });
                    if is_priv {
                        if p.is_some_and(|i| i != j) {
                            valid = false;
                            return;
                        }
                        p = Some(j);
                    } else {
                        is_global[j] = true;
                    }
                });
            }
            if !valid {
                return None;
            }
            let j = p?;
            if private[j] != usize::MAX {
                return None;
            }
            private[j] = idx;
            for &row in &a.rowval[a.colptr[j]..a.colptr[j + 1]] {
                if let Some(info) = singleton_orthant[row] {
                    consumed_orthant[row] = true;
                    if priv_nn_first[j].is_none() {
                        priv_nn_first[j] = Some(info);
                    } else {
                        let slot = if priv_nn_extra_idx[j] == usize::MAX {
                            let id = priv_nn_extra.len();
                            priv_nn_extra.push(Vec::new());
                            priv_nn_extra_idx[j] = id;
                            id
                        } else {
                            priv_nn_extra_idx[j]
                        };
                        priv_nn_extra[slot].push(info);
                    }
                }
            }
            count += 1;
        }
        let t = n - count;
        // Only build a rectangular panel when the independent pivots
        // outnumber the shared variables and touch a meaningful fraction of them
        // across any of the three SOC3 rows.
        if t < 2 || count < 16 || count < t || 4 * soc_row_nnz < count * t {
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

        let mut single_rank1 = Vec::new();
        let mut single_rank2 = Vec::new();
        let mut single_general = Vec::new();
        let mut links = 0usize;
        let mut pos_buf = vec![usize::MAX; 3 * (t + 1)];

        for (j, &block) in private.iter().enumerate() {
            if block == usize::MAX {
                continue;
            }
            let b = &blocks[block];
            let Scaling::SocElim { rows, .. } = &b.scaling else {
                unreachable!()
            };
            pos_buf.fill(usize::MAX);
            for r in 0..3 {
                rows.for_each(b.rows.start, r, |col, q| {
                    pos_buf[r * (t + 1) + number[col]] = q;
                });
            }
            // Count shared columns touched by any of the three SOC3 rows.
            let mut touched_shared = 0usize;
            for g in 0..t {
                if pos_buf[g] != usize::MAX
                    || pos_buf[(t + 1) + g] != usize::MAX
                    || pos_buf[2 * (t + 1) + g] != usize::MAX
                {
                    touched_shared += 1;
                }
            }
            links += touched_shared;
            let extra = if priv_nn_extra_idx[j] == usize::MAX {
                Vec::new()
            } else {
                std::mem::take(&mut priv_nn_extra[priv_nn_extra_idx[j]])
            };
            if let Some((basis, rank)) = NullAxis::detect(&pos_buf, &a.nzval, t + 1, |i| i < t) {
                let aux =
                    [t, t + basis.axis * (t + 1), t + (3 - basis.axis) * (t + 1)].map(|i| pos_buf[i]);
                if aux.iter().all(|&q| q == usize::MAX || a.nzval[q].is_zero())
                    && priv_nn_first[j].is_none()
                {
                    return None;
                }
                let s = Single {
                    block,
                    local: j,
                    priv_orthant: priv_nn_first[j],
                    priv_orthant_extra: extra,
                    aux,
                    mode: SingleMode::NullAxis {
                        basis,
                        xx: T::zero(),
                        xz: T::zero(),
                        tail: T::zero(),
                        cx: T::zero(),
                        cz: T::zero(),
                    },
                    pivot: 0,
                    diag: T::zero(),
                };
                if rank == 1 {
                    single_rank1.push(s);
                } else {
                    single_rank2.push(s);
                }
            } else {
                let aux = [t, t + (t + 1), t + 2 * (t + 1)].map(|i| pos_buf[i]);
                if aux.iter().all(|&q| q == usize::MAX || a.nzval[q].is_zero())
                    && priv_nn_first[j].is_none()
                {
                    return None;
                }
                let has_nn = priv_nn_first[j].is_some();
                single_general.push(Single {
                    block,
                    local: j,
                    priv_orthant: priv_nn_first[j],
                    priv_orthant_extra: extra,
                    aux,
                    mode: SingleMode::General {
                        c_mat: [[T::zero(); 3]; 3],
                        v_row: [T::zero(); 3],
                        active_rows: if has_nn { 3 } else { 2 },
                    },
                    pivot: 0,
                    diag: T::zero(),
                });
            }
        }
        if links * 4 < count * t {
            return None;
        }
        let rank1_end = single_rank1.len();
        let rank2_end = rank1_end + single_rank2.len();
        let mut single = Vec::with_capacity(count);
        single.append(&mut single_rank1);
        single.append(&mut single_rank2);
        single.append(&mut single_general);

        let mut fixed = Vec::new();
        let mut sparse = Vec::new();
        for (block, b) in blocks.iter().enumerate() {
            if let Scaling::Orthant { rows, .. } = &b.scaling {
                for row in 0..rows.num_rows() {
                    if consumed_orthant[b.rows.start + row] {
                        continue;
                    }
                    let len = rows.row_len(b.rows.start, row);
                    if len == 0 {
                        continue;
                    }
                    if len <= t.isqrt() || 4 * len < t {
                        sparse.push(Ortho { block, row });
                    } else {
                        fixed.push(Ortho { block, row });
                    }
                }
            }
        }

        // Check if NullAxis rank-2 secondary rows share narrow column supports.
        // When supports are fragmented or wide, merge them into the unified
        // streamed panel so zero extra memory is allocated.
        let mut groups = std::collections::BTreeMap::<Vec<usize>, Vec<usize>>::new();
        let mut wide_secondary = false;
        let max_groups = (rank2_end - rank1_end) / 2;
        for (i, s) in single.iter().enumerate().take(rank2_end).skip(rank1_end) {
            let SingleMode::NullAxis { basis, .. } = &s.mode else {
                unreachable!()
            };
            let b = &blocks[s.block];
            let Scaling::SocElim { rows, .. } = &b.scaling else {
                unreachable!()
            };
            let other = 3 - basis.axis;
            let mut col = Vec::with_capacity(rows.row_len(b.rows.start, other));
            rows.for_each(b.rows.start, other, |c, _| {
                let g = number[c];
                if g < t {
                    col.push(g);
                }
            });
            col.sort_unstable();
            if col.len() * 2 >= t {
                wide_secondary = true;
                break;
            }
            groups.entry(col).or_default().push(i);
            if groups.len() > max_groups.max(1) {
                wide_secondary = true;
                break;
            }
        }
        let secondary: Vec<_> = if !wide_secondary
            && !groups.is_empty()
            && groups.values().map(Vec::len).sum::<usize>() >= groups.len() * 2
        {
            groups.into_iter().collect()
        } else {
            Vec::new()
        };

        let mut stream_rows = Vec::with_capacity(
            count
                + if secondary.is_empty() {
                    rank2_end - rank1_end
                } else {
                    0
                }
                + (count - rank2_end) * 2
                + fixed.len(),
        );
        for i in 0..count {
            stream_rows.push(StreamRow::Primary(i));
        }
        if secondary.is_empty() {
            for i in rank1_end..rank2_end {
                stream_rows.push(StreamRow::Secondary(i));
            }
        }
        for (i, s) in single.iter().enumerate().skip(rank2_end) {
            stream_rows.push(StreamRow::Secondary(i));
            if matches!(s.mode, SingleMode::General { active_rows: 3, .. }) {
                stream_rows.push(StreamRow::GeneralThird(i));
            }
        }
        for i in 0..fixed.len() {
            stream_rows.push(StreamRow::FixedOrtho(i));
        }

        if crate::receipt::profile_requested() {
            eprintln!(
                "LOCAL_GRAM pivots={count} shared={t} stream_rows={} fixed_ortho={} sparse_ortho={} narrow_sec_groups={} general_soc={}",
                stream_rows.len(),
                fixed.len(),
                sparse.len(),
                secondary.len(),
                count - rank2_end
            );
        }

        let mpi_split = crate::mpi::World::get()
            .filter(|w| w.size() > 1 && t >= w.size())
            .map(|w| GramSplit::Columns(GramOwner::plan(t, w.size(), 128)));
        let need_mpi = mpi_split.is_some();
        let (local_col, local_d) = match &mpi_split {
            Some(GramSplit::Columns(parts)) => {
                let owner = &parts[crate::mpi::World::get().unwrap().rank()];
                let mut map = vec![usize::MAX; t];
                for (loc, &g) in owner.order.iter().enumerate() {
                    map[g] = loc;
                }
                (map, owner.order.len())
            }
            _ => ((0..t).collect(), t),
        };
        Some(Self {
            global,
            single,
            secondary,
            stream_rows,
            stream_panel: Vec::new(),
            gram: GramWorkspace::new(t, true, false, need_mpi),
            split: mpi_split.unwrap_or(GramSplit::Local),
            local_col,
            local_d,
            number,
            fixed,
            sparse,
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
        let timer = crate::receipt::start();
        let project = |s: &mut Single<T>| {
            let Scaling::SocElim { w, eta, .. } = &blocks[s.block].scaling else {
                unreachable!()
            };
            let value = |q: usize| if q == usize::MAX { T::zero() } else { a[q] };
            let mut c_nn = T::zero();
            let mut add_nn = |(ob, or, q): (u32, u32, u32)| {
                let Scaling::Orthant { w: ow, .. } = &blocks[ob as usize].scaling else {
                    unreachable!()
                };
                let ratio = a[q as usize] / ow[or as usize];
                c_nn = ratio.mul_add(ratio, c_nn);
            };
            if let Some(nn) = s.priv_orthant {
                add_nn(nn);
            }
            for &nn in &s.priv_orthant_extra {
                add_nn(nn);
            }
            match &mut s.mode {
                SingleMode::NullAxis {
                    basis,
                    xx,
                    xz,
                    tail,
                    cx,
                    cz,
                    ..
                } => {
                    let rotate = basis.rotate(w, eta.recip());
                    let [x, y, z] = s.aux.map(value);
                    let [ax, b, c] = rotate(x, y, z);
                    let s2 = c.mul_add(c, c_nn);
                    let r2 = b.mul_add(b, s2);
                    let d = ax.mul_add(ax, r2);
                    if !(d > T::zero()) {
                        return false;
                    }
                    s.diag = d;
                    let inv = d.recip();
                    let (u, v, w_tail) = if r2.is_zero() {
                        (T::zero(), T::one(), T::zero())
                    } else {
                        let r = r2.sqrt();
                        let h = d.sqrt().recip();
                        let wt = if s2.is_zero() {
                            T::zero()
                        } else {
                            s2.sqrt() / r
                        };
                        (r * h, -ax * h * (b / r), wt)
                    };
                    let one = T::one();
                    let zero = T::zero();
                    let sx = rotate(one, if basis.negative { -one } else { one }, zero)[0];
                    let [zx, zy, _] = rotate(zero, zero, one);
                    *xx = u * sx;
                    *xz = T::dot_slices(&[u, v], &[zx, zy]);
                    *tail = w_tail * zy;
                    *cx = ax * sx * inv;
                    *cz = T::dot_slices(&[ax, b], &[zx, zy]) * inv;
                    true
                }
                SingleMode::General {
                    c_mat,
                    v_row,
                    active_rows,
                } => {
                    let inv_eta = eta.recip();
                    let tail_w = (T::one() + w[0]).recip();
                    let m00 = w[0] * inv_eta;
                    let m01 = -w[1] * inv_eta;
                    let m02 = -w[2] * inv_eta;
                    let m11 = (T::one() + w[1] * w[1] * tail_w) * inv_eta;
                    let m12 = (w[1] * w[2] * tail_w) * inv_eta;
                    let m22 = (T::one() + w[2] * w[2] * tail_w) * inv_eta;
                    let winv = [[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]];
                    let p_raw = s.aux.map(value);
                    let p = [
                        T::dot_slices(&winv[0], &p_raw),
                        T::dot_slices(&winv[1], &p_raw),
                        T::dot_slices(&winv[2], &p_raw),
                    ];
                    let t3 = c_nn;
                    let t2 = p[2].mul_add(p[2], t3);
                    let t1 = p[1].mul_add(p[1], t2);
                    let d = p[0].mul_add(p[0], t1);
                    if !(d > T::zero()) {
                        return false;
                    }
                    s.diag = d;
                    let inv = d.recip();
                    *v_row = [
                        T::dot_slices(&winv[0], &p) * inv,
                        T::dot_slices(&winv[1], &p) * inv,
                        T::dot_slices(&winv[2], &p) * inv,
                    ];
                    let zero = T::zero();
                    let one = T::one();
                    let mut r_mat = [[zero; 3]; 3];
                    if t1.is_zero() {
                        r_mat[0] = [zero, one, zero];
                        r_mat[1] = [zero, zero, one];
                        *active_rows = 2;
                    } else {
                        let d0 = (d * t1).sqrt().recip();
                        r_mat[0] = [t1 * d0, -p[0] * p[1] * d0, -p[0] * p[2] * d0];
                        if t2.is_zero() {
                            r_mat[1] = [zero, zero, one];
                            *active_rows = 2;
                        } else {
                            let d1 = (t1 * t2).sqrt().recip();
                            r_mat[1] = [zero, t2 * d1, -p[1] * p[2] * d1];
                            if t3.is_zero() {
                                *active_rows = 2;
                            } else {
                                r_mat[2] = [zero, zero, (t3 / t2).sqrt()];
                                *active_rows = 3;
                            }
                        }
                    }
                    for r in 0..(*active_rows as usize) {
                        for c in 0..3 {
                            c_mat[r][c] = T::dot_slices(&r_mat[r], &winv[c]);
                        }
                    }
                    true
                }
            }
        };
        let local_ok = match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| self.single.par_iter_mut().all(project)),
            None => self.single.iter_mut().all(project),
        };
        let ok = crate::mpi::World::get().map_or(local_ok, |w| w.all_true(local_ok));
        if !ok {
            return false;
        }
        for s in &self.single {
            schur[s.pivot] = s.diag;
        }
        crate::receipt::finish("elim.project", timer);

        let timer = crate::receipt::start();
        for o in &self.sparse {
            let b = &blocks[o.block];
            let Scaling::Orthant { rows, w } = &b.scaling else {
                unreachable!()
            };
            let v = w[o.row].recip();
            let mut items = Vec::with_capacity(rows.row_len(b.rows.start, o.row));
            rows.for_each(b.rows.start, o.row, |j, q| items.push((j, q)));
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
        let total_rows = self.stream_rows.len();
        let ld = self.local_d;
        if total_rows > 0 && ld > 0 {
            let threads = pool.map_or(1, |p| p.current_num_threads());
            let cap_rows = ((192usize << 20) / (ld * std::mem::size_of::<T>()).max(1)).max(128);
            let target_rows = (96 * threads).max(4096).min(cap_rows).min(total_rows);
            let panel_elems = target_rows * ld;
            if self.stream_panel.len() < panel_elems {
                self.stream_panel = pool
                    .and_then(|p| {
                        crate::algebra::scratch::spread_vec(panel_elems, |_| T::zero(), p)
                    })
                    .unwrap_or_else(|| vec![T::zero(); panel_elems]);
            }
            let stream_rows = &self.stream_rows;
            let single = &self.single;
            let fixed = &self.fixed;
            let number = &self.number;
            let local_col = &self.local_col;
            let fill_row = |(idx, dst): (usize, &mut [T])| {
                dst.fill(T::zero());
                match stream_rows[idx] {
                    StreamRow::Primary(si) => {
                        let s = &single[si];
                        let b = &blocks[s.block];
                        let Scaling::SocElim { rows, .. } = &b.scaling else {
                            unreachable!()
                        };
                        match &s.mode {
                            SingleMode::NullAxis { basis, xx, xz, .. } => {
                                let xx = *xx;
                                let xz = *xz;
                                let other = 3 - basis.axis;
                                if !xx.is_zero() {
                                    rows.for_each(b.rows.start, 0, |c, q| {
                                        let g = number[c];
                                        if g < t {
                                            let lc = local_col[g];
                                            if lc < ld {
                                                dst[lc] = xx * a[q];
                                            }
                                        }
                                    });
                                }
                                if !xz.is_zero() {
                                    rows.for_each(b.rows.start, other, |c, q| {
                                        let g = number[c];
                                        if g < t {
                                            let lc = local_col[g];
                                            if lc < ld {
                                                dst[lc] = xz.mul_add(a[q], dst[lc]);
                                            }
                                        }
                                    });
                                }
                            }
                            SingleMode::General { c_mat, .. } => {
                                let row_c = c_mat[0];
                                for r in 0..3 {
                                    let cr = row_c[r];
                                    if !cr.is_zero() {
                                        rows.for_each(b.rows.start, r, |c, q| {
                                            let g = number[c];
                                            if g < t {
                                                let lc = local_col[g];
                                                if lc < ld {
                                                    dst[lc] = cr.mul_add(a[q], dst[lc]);
                                                }
                                            }
                                        });
                                    }
                                }
                            }
                        }
                    }
                    StreamRow::Secondary(si) => {
                        let s = &single[si];
                        let b = &blocks[s.block];
                        let Scaling::SocElim { rows, .. } = &b.scaling else {
                            unreachable!()
                        };
                        match &s.mode {
                            SingleMode::NullAxis { basis, tail, .. } => {
                                let tail = *tail;
                                if !tail.is_zero() {
                                    let other = 3 - basis.axis;
                                    rows.for_each(b.rows.start, other, |c, q| {
                                        let g = number[c];
                                        if g < t {
                                            let lc = local_col[g];
                                            if lc < ld {
                                                dst[lc] = tail * a[q];
                                            }
                                        }
                                    });
                                }
                            }
                            SingleMode::General { c_mat, .. } => {
                                let row_c = c_mat[1];
                                for r in 0..3 {
                                    let cr = row_c[r];
                                    if !cr.is_zero() {
                                        rows.for_each(b.rows.start, r, |c, q| {
                                            let g = number[c];
                                            if g < t {
                                                let lc = local_col[g];
                                                if lc < ld {
                                                    dst[lc] = cr.mul_add(a[q], dst[lc]);
                                                }
                                            }
                                        });
                                    }
                                }
                            }
                        }
                    }
                    StreamRow::GeneralThird(si) => {
                        let s = &single[si];
                        let b = &blocks[s.block];
                        let Scaling::SocElim { rows, .. } = &b.scaling else {
                            unreachable!()
                        };
                        let SingleMode::General {
                            c_mat,
                            active_rows,
                            ..
                        } = &s.mode
                        else {
                            unreachable!()
                        };
                        if *active_rows >= 3 {
                            let row_c = c_mat[2];
                            for r in 0..3 {
                                let cr = row_c[r];
                                if !cr.is_zero() {
                                    rows.for_each(b.rows.start, r, |c, q| {
                                        let g = number[c];
                                        if g < t {
                                            let lc = local_col[g];
                                            if lc < ld {
                                                dst[lc] = cr.mul_add(a[q], dst[lc]);
                                            }
                                        }
                                    });
                                }
                            }
                        }
                    }
                    StreamRow::FixedOrtho(oi) => {
                        let o = &fixed[oi];
                        let b = &blocks[o.block];
                        let Scaling::Orthant { rows, w } = &b.scaling else {
                            unreachable!()
                        };
                        let inv = w[o.row].recip();
                        rows.for_each(b.rows.start, o.row, |c, q| {
                            let lc = local_col[number[c]];
                            if lc < ld {
                                dst[lc] = inv * a[q];
                            }
                        });
                    }
                }
            };
            let mut fill = |row: usize, dst: &mut [T]| {
                let count = dst.len() / ld;
                let fill_timer = crate::receipt::start();
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(pool) => pool.install(|| {
                        dst.par_chunks_exact_mut(ld)
                            .enumerate()
                            .for_each(|(i, out)| fill_row((row + i, out)));
                    }),
                    None => {
                        for (i, out) in dst.chunks_exact_mut(ld).enumerate() {
                            fill_row((row + i, out));
                        }
                    }
                }
                crate::receipt::finish("elim.proj_fill", fill_timer);
                count
            };
            let panel = &mut self.stream_panel[..panel_elems];
            let columns = match &self.split {
                GramSplit::Columns(parts) => {
                    parts[crate::mpi::World::get().unwrap().rank()].first..ld
                }
                _ => 0..ld,
            };
            self.gram
                .add_upper(total_rows, &self.split, &self.out, schur, pool, |dst| {
                    let dst = &mut dst[..ld * ld];
                    if !T::xsyrk_row_panels_exact(
                        ld,
                        total_rows,
                        columns.clone(),
                        panel,
                        dst,
                        pool,
                        &mut fill,
                    ) {
                        // Bounded-memory fallback: never materialize a multi-GB
                        // `total_rows × ld` dense matrix. When the whole operand
                        // fits in 64 MiB use a single exact_gram_upper; otherwise
                        // stream panel-by-panel reusing `panel` and accumulate.
                        let full_bytes = total_rows
                            .saturating_mul(ld)
                            .saturating_mul(std::mem::size_of::<T>());
                        if full_bytes <= (64usize << 20) {
                            let mut full = vec![T::zero(); total_rows * ld];
                            fill(0, &mut full);
                            exact_gram_upper(
                                ld,
                                total_rows,
                                &full,
                                GramLayout::Rows,
                                None,
                                dst,
                                pool,
                                None,
                            );
                        } else {
                            dst.fill(T::zero());
                            let mut chunk_gram = vec![T::zero(); ld * ld];
                            let max_chunk_rows = (panel.len() / ld).max(1);
                            let mut row = 0usize;
                            while row < total_rows {
                                let take = max_chunk_rows.min(total_rows - row);
                                let slice = &mut panel[..take * ld];
                                fill(row, slice);
                                chunk_gram.fill(T::zero());
                                exact_gram_upper(
                                    ld,
                                    take,
                                    slice,
                                    GramLayout::Rows,
                                    None,
                                    &mut chunk_gram,
                                    pool,
                                    None,
                                );
                                for j in 0..ld {
                                    for i in 0..=j {
                                        dst[j * ld + i] += chunk_gram[j * ld + i];
                                    }
                                }
                                row += take;
                            }
                        }
                    }
                });
        }
        crate::receipt::finish("elim.panel", timer);

        let timer = crate::receipt::start();
        for (cols, ids) in &self.secondary {
            let d = cols.len();
            let k = ids.len();
            if d == 0 || k == 0 {
                continue;
            }
            let mut col_slot = vec![usize::MAX; t];
            for (slot, &g) in cols.iter().enumerate() {
                col_slot[g] = slot;
            }
            let single = &self.single;
            let number = &self.number;
            let fill_sec = |(i, dst): (usize, &mut [T])| {
                dst.fill(T::zero());
                let s = &single[ids[i]];
                let SingleMode::NullAxis { basis, tail, .. } = &s.mode else {
                    unreachable!()
                };
                let tail = *tail;
                if tail.is_zero() {
                    return;
                }
                let b = &blocks[s.block];
                let Scaling::SocElim { rows, .. } = &b.scaling else {
                    unreachable!()
                };
                rows.for_each(b.rows.start, 3 - basis.axis, |c, q| {
                    let g = number[c];
                    if g < t {
                        let slot = col_slot[g];
                        if slot != usize::MAX {
                            dst[slot] = tail * a[q];
                        }
                    }
                });
            };
            let cap_rows = ((64usize << 20) / (d * std::mem::size_of::<T>()).max(1)).max(64);
            let panel_elems = k.min(cap_rows) * d;
            if self.stream_panel.len() < panel_elems {
                self.stream_panel.resize(panel_elems, T::zero());
            }
            let mut fill = |row: usize, dst: &mut [T]| {
                let count = dst.len() / d;
                match pool.filter(|p| p.current_num_threads() > 1) {
                    Some(p) => p.install(|| {
                        dst.par_chunks_exact_mut(d)
                            .enumerate()
                            .for_each(|(i, out)| fill_sec((row + i, out)));
                    }),
                    None => {
                        for (i, out) in dst.chunks_exact_mut(d).enumerate() {
                            fill_sec((row + i, out));
                        }
                    }
                }
                count
            };
            let g = &mut self.gram.gram.data_mut()[..d * d];
            if !T::xsyrk_row_panels_exact(
                d,
                k,
                0..d,
                &mut self.stream_panel[..panel_elems],
                g,
                pool,
                &mut fill,
            ) {
                let full_bytes = d.saturating_mul(k).saturating_mul(std::mem::size_of::<T>());
                if full_bytes <= (64usize << 20) {
                    let mut full = vec![T::zero(); d * k];
                    fill(0, &mut full);
                    exact_gram_upper(d, k, &full, GramLayout::Rows, None, g, pool, None);
                } else {
                    g.fill(T::zero());
                    let mut chunk_gram = vec![T::zero(); d * d];
                    let panel_slice = &mut self.stream_panel[..panel_elems];
                    let max_chunk_rows = (panel_slice.len() / d).max(1);
                    let mut row = 0usize;
                    while row < k {
                        let take = max_chunk_rows.min(k - row);
                        let slice = &mut panel_slice[..take * d];
                        fill(row, slice);
                        chunk_gram.fill(T::zero());
                        exact_gram_upper(d, take, slice, GramLayout::Rows, None, &mut chunk_gram, pool, None);
                        for j in 0..d {
                            for i in 0..=j {
                                g[j * d + i] += chunk_gram[j * d + i];
                            }
                        }
                        row += take;
                    }
                }
            }
            for (j, &b_col) in cols.iter().enumerate() {
                for (i, &a_col) in cols[..=j].iter().enumerate() {
                    schur[self.out[triangular_number(b_col) + a_col]] += g[j * d + i];
                }
            }
        }
        crate::receipt::finish("elim.tail", timer);
        true
    }

    /// Fused `workx = bx + Aᵀ·workz` followed by `workx[g] -= Vᵀ·workx[u]` in
    /// ONE single pass over `A`: computes private columns `u` first (2–3 nnz
    /// each), folds `−z_soc` directly into `workz` in place, then evaluates
    /// `A_globalᵀ·workz` across the `t` global columns only.
    pub(super) fn prepare_rhs_fused(
        &self,
        workx: &mut [T],
        bx: &[T],
        workz: &mut [T],
        blocks: &[Block<T>],
        a: &CscMatrix<T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        let timer = crate::receipt::start();
        // 1. Private columns: workx[u] = bx[u] + A_uᵀ·workz (2–3 nnz/col),
        //    and fold -workx[u] * cross_coeff directly into workz's disjoint
        //    3-row SOC3 slices.
        let wx_ptr = Base(workx.as_mut_ptr());
        let wz_ptr = Base(workz.as_mut_ptr());
        let step1 = |s: &Single<T>| {
            let u = s.local;
            let c0 = a.colptr[u];
            let c1 = a.colptr[u + 1];
            let mut val = bx[u];
            for p in c0..c1 {
                // SAFETY: `s.local` columns read their own disjoint SOC3 /
                // singleton orthant rows before any other single writes them.
                let z = unsafe { *wz_ptr.ptr(a.rowval[p]) };
                val += a.nzval[p] * z;
            }
            // SAFETY: each `Single` owns a unique `s.local` index.
            unsafe { wx_ptr.put(u, val) };
            if val.is_zero() {
                return;
            }
            let r0 = blocks[s.block].rows.start;
            // SAFETY: each `Single` owns a unique 3-row SOC3 block `r0..r0+3`.
            unsafe {
                match &s.mode {
                    SingleMode::NullAxis { basis, cx, cz, .. } => {
                        let p0 = wz_ptr.ptr(r0);
                        *p0 -= val * *cx;
                        let p1 = wz_ptr.ptr(r0 + (3 - basis.axis));
                        *p1 -= val * *cz;
                    }
                    SingleMode::General { v_row, .. } => {
                        for k in 0..3 {
                            let pk = wz_ptr.ptr(r0 + k);
                            *pk -= val * v_row[k];
                        }
                    }
                }
            }
        };
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| self.single.par_iter().for_each(step1)),
            None => self.single.iter().for_each(step1),
        }
        // 2. Global columns: single contiguous CSC column pass over `A_global`.
        let wz_ro: &[T] = &*workz;
        let one = T::one();
        let col_val = |&col: &usize| {
            let c0 = a.colptr[col];
            let c1 = a.colptr[col + 1];
            if T::IS_MPFR && c1 - c0 >= 4 {
                T::dot_fma(
                    std::iter::once((&bx[col], &one))
                        .chain((c0..c1).map(|p| (&a.nzval[p], &wz_ro[a.rowval[p]]))),
                )
            } else {
                let mut v = bx[col];
                for p in c0..c1 {
                    v += a.nzval[p] * wz_ro[a.rowval[p]];
                }
                v
            }
        };
        let globals: Vec<T> = match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| self.global.par_iter().map(col_val).collect()),
            None => self.global.iter().map(col_val).collect(),
        };
        for (&col, v) in self.global.iter().zip(globals) {
            workx[col] = v;
        }
        crate::receipt::finish("prepare_rhs.gemv", timer);
    }

    /// Paired two-RHS version of [`Self::prepare_rhs_fused`]: reads the dense
    /// global columns of `A` ONCE for both RHS columns simultaneously via
    /// `T::dot_fma_pair`, halving DRAM bandwidth in `solve_many(cols = 2)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_rhs_fused_pair(
        &self,
        workx0: &mut [T],
        workx1: &mut [T],
        bx0: &[T],
        bx1: &[T],
        workz0: &mut [T],
        workz1: &mut [T],
        blocks: &[Block<T>],
        a: &CscMatrix<T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        let timer = crate::receipt::start();
        let wx0_ptr = Base(workx0.as_mut_ptr());
        let wx1_ptr = Base(workx1.as_mut_ptr());
        let wz0_ptr = Base(workz0.as_mut_ptr());
        let wz1_ptr = Base(workz1.as_mut_ptr());
        let step1 = |s: &Single<T>| {
            let u = s.local;
            let c0 = a.colptr[u];
            let c1 = a.colptr[u + 1];
            let mut val0 = bx0[u];
            let mut val1 = bx1[u];
            for p in c0..c1 {
                let av = a.nzval[p];
                let row = a.rowval[p];
                // SAFETY: each `Single` owns disjoint private SOC3/orthant rows.
                unsafe {
                    val0 += av * *wz0_ptr.ptr(row);
                    val1 += av * *wz1_ptr.ptr(row);
                }
            }
            // SAFETY: each `Single` owns a unique `s.local` index.
            unsafe {
                wx0_ptr.put(u, val0);
                wx1_ptr.put(u, val1);
            }
            if val0.is_zero() && val1.is_zero() {
                return;
            }
            let r0 = blocks[s.block].rows.start;
            // SAFETY: each `Single` owns a unique 3-row SOC3 block `r0..r0+3`.
            unsafe {
                match &s.mode {
                    SingleMode::NullAxis { basis, cx, cz, .. } => {
                        let r1 = r0 + (3 - basis.axis);
                        if !val0.is_zero() {
                            *wz0_ptr.ptr(r0) -= val0 * *cx;
                            *wz0_ptr.ptr(r1) -= val0 * *cz;
                        }
                        if !val1.is_zero() {
                            *wz1_ptr.ptr(r0) -= val1 * *cx;
                            *wz1_ptr.ptr(r1) -= val1 * *cz;
                        }
                    }
                    SingleMode::General { v_row, .. } => {
                        for k in 0..3 {
                            if !val0.is_zero() {
                                *wz0_ptr.ptr(r0 + k) -= val0 * v_row[k];
                            }
                            if !val1.is_zero() {
                                *wz1_ptr.ptr(r0 + k) -= val1 * v_row[k];
                            }
                        }
                    }
                }
            }
        };
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| self.single.par_iter().for_each(step1)),
            None => self.single.iter().for_each(step1),
        }
        let wz0_ro: &[T] = &*workz0;
        let wz1_ro: &[T] = &*workz1;
        let one = T::one();
        let col_pair = |&col: &usize| -> (T, T) {
            let c0 = a.colptr[col];
            let c1 = a.colptr[col + 1];
            if T::IS_MPFR && c1 - c0 >= 4 {
                T::dot_fma_pair(
                    std::iter::once((&one, &bx0[col], &bx1[col])).chain((c0..c1).map(|p| {
                        let r = a.rowval[p];
                        (&a.nzval[p], &wz0_ro[r], &wz1_ro[r])
                    })),
                )
            } else {
                let mut v0 = bx0[col];
                let mut v1 = bx1[col];
                for p in c0..c1 {
                    let av = a.nzval[p];
                    let r = a.rowval[p];
                    v0 += av * wz0_ro[r];
                    v1 += av * wz1_ro[r];
                }
                (v0, v1)
            }
        };
        let globals: Vec<(T, T)> = match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| self.global.par_iter().map(col_pair).collect()),
            None => self.global.iter().map(col_pair).collect(),
        };
        for (&col, (v0, v1)) in self.global.iter().zip(globals) {
            workx0[col] = v0;
            workx1[col] = v1;
        }
        crate::receipt::finish("prepare_rhs.gemv", timer);
    }

    /// Fused `u = u' - V·x_g` and `workz = A·x - bz` in ONE pass over `A`:
    /// caller first computes `workz = A_g·x_g` (with `x[u] = 0`); this recovers
    /// `x[u]` from `workz`'s SOC3 rows in O(count), adds `A_u·x[u]` into
    /// `workz` in place, and subtracts `bz`.
    pub(super) fn finish_recover_fused(
        &self,
        x: &mut [T],
        u_prime: &[T],
        workz: &mut [T],
        bz: &[T],
        blocks: &[Block<T>],
        a: &CscMatrix<T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        let timer = crate::receipt::start();
        let x_ptr = Base(x.as_mut_ptr());
        let wz_ptr = Base(workz.as_mut_ptr());
        let step = |(i, s): (usize, &Single<T>)| {
            let r0 = blocks[s.block].rows.start;
            // SAFETY: each `Single` owns its unique SOC3 block `r0..r0+3`, its
            // unique singleton orthant rows, and its unique `s.local` index.
            let u_val = unsafe {
                let shift = match &s.mode {
                    SingleMode::NullAxis { basis, cx, cz, .. } => {
                        let w0 = *wz_ptr.ptr(r0);
                        let w1 = *wz_ptr.ptr(r0 + (3 - basis.axis));
                        cx.mul_add(w0, *cz * w1)
                    }
                    SingleMode::General { v_row, .. } => {
                        let w0 = *wz_ptr.ptr(r0);
                        let w1 = *wz_ptr.ptr(r0 + 1);
                        let w2 = *wz_ptr.ptr(r0 + 2);
                        T::dot_slices(v_row, &[w0, w1, w2])
                    }
                };
                let u_val = u_prime[i] - shift;
                x_ptr.put(s.local, u_val);
                u_val
            };
            if !u_val.is_zero() {
                for p in a.colptr[s.local]..a.colptr[s.local + 1] {
                    let row = a.rowval[p];
                    // SAFETY: private column `s.local` touches only its own
                    // SOC3 rows and singleton orthant rows (disjoint across `s`).
                    unsafe {
                        let dst = wz_ptr.ptr(row);
                        *dst += a.nzval[p] * u_val;
                    }
                }
            }
        };
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| self.single.par_iter().enumerate().for_each(step)),
            None => self.single.iter().enumerate().for_each(step),
        }
        let sub = |(v, b): (&mut [T], &[T])| v.iter_mut().zip(b).for_each(|(v, &b)| *v -= b);
        match pool.filter(|p| p.current_num_threads() > 1) {
            Some(pool) => pool.install(|| match crate::algebra::row_chunk::<T>(bz.len()) {
                Some(c) => workz
                    .par_chunks_mut(c)
                    .zip(bz.par_chunks(c))
                    .for_each(sub),
                None => sub((workz, bz)),
            }),
            None => sub((workz, bz)),
        }
        crate::receipt::finish("elim.transform", timer);
    }

    /// Save `x[s.local]` into `u_prime` and zero them in `x` prior to
    /// evaluating `A_g · x_g`.
    pub(super) fn split_private(&self, x: &mut [T], u_prime: &mut Vec<T>) {
        u_prime.clear();
        u_prime.reserve(self.single.len());
        for s in &self.single {
            u_prime.push(x[s.local]);
            x[s.local] = T::zero();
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
    /// Eliminated small PSD block (`3 <= n <= 8`) over its column union.
    SmallPsd {
        block: usize,
        n: usize,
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
                    let n_rows = entries.num_rows();
                    let mut positions = Vec::with_capacity(n_rows);
                    for r in 0..n_rows {
                        let start = cols.len();
                        let mut row_pos = Vec::with_capacity(entries.row_len(block.rows.start, r));
                        entries.for_each(block.rows.start, r, |j, q| {
                            cols.push(j);
                            row_pos.push(q);
                        });
                        rows.push((start, cols.len()));
                        positions.push(row_pos);
                        orthant_of.push(Some((bi, r)));
                    }
                    sources.push(Source::Orthant {
                        block: bi,
                        first,
                        positions,
                    });
                }
                Scaling::SocElim { rows: entries, .. } => {
                    let n_rows = entries.num_rows();
                    let mut union: Vec<usize> = Vec::new();
                    for r in 0..n_rows {
                        entries.for_each(block.rows.start, r, |j, _| union.push(j));
                    }
                    union.sort_unstable();
                    union.dedup();
                    let width = union.len();
                    let mut positions = vec![usize::MAX; n_rows * width];
                    for r in 0..n_rows {
                        entries.for_each(block.rows.start, r, |j, q| {
                            positions[r * width + union.binary_search(&j).unwrap()] = q;
                        });
                    }
                    let first = rows.len();
                    for _ in 0..n_rows {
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
                    let n_rows = entries.num_rows();
                    let mut union: Vec<usize> = Vec::new();
                    for r in 0..n_rows {
                        entries.for_each(block.rows.start, r, |j, _| union.push(j));
                    }
                    union.sort_unstable();
                    union.dedup();
                    let width = union.len();
                    let mut positions = vec![usize::MAX; n_rows * width];
                    for r in 0..n_rows {
                        entries.for_each(block.rows.start, r, |j, q| {
                            positions[r * width + union.binary_search(&j).unwrap()] = q;
                        });
                    }
                    let first = rows.len();
                    for _ in 0..n_rows {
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
                Scaling::SmallPsdElim {
                    n: side,
                    rows: entries,
                    ..
                } => {
                    let n_rows = entries.num_rows();
                    let mut union: Vec<usize> = Vec::new();
                    for r in 0..n_rows {
                        entries.for_each(block.rows.start, r, |j, _| union.push(j));
                    }
                    union.sort_unstable();
                    union.dedup();
                    let width = union.len();
                    let mut positions = vec![usize::MAX; n_rows * width];
                    for r in 0..n_rows {
                        entries.for_each(block.rows.start, r, |j, q| {
                            positions[r * width + union.binary_search(&j).unwrap()] = q;
                        });
                    }
                    let first = rows.len();
                    for _ in 0..n_rows {
                        rows.push((cols.len(), cols.len() + width));
                        cols.extend(&union);
                        orthant_of.push(None);
                    }
                    sources.push(Source::SmallPsd {
                        block: bi,
                        n: *side,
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
                    Source::SmallPsd {
                        block,
                        n: side,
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
                            soc_blocks.push(SocPanelBlock {
                                kind: PanelBlockKind::SmallPsd,
                                block,
                                dim,
                                width,
                                rho: T::zero(),
                                one_minus_rho2: T::one(),
                                col_slots: Some(col_slots),
                                positions,
                            });
                        } else {
                            kept.push(Source::SmallPsd {
                                block,
                                n: side,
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
        let gram_work = GramWorkspace::new(dense.len(), need_gram, need_mpi, need_mpi);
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
            Source::SmallPsd {
                block,
                n: side,
                first,
                width,
                positions,
            } => {
                let Scaling::SmallPsdElim { rinv, .. } = &blocks[*block].scaling else {
                    unreachable!()
                };
                let dim = triangular_number(*side);
                let start = rows[*first].0;
                let entry = |r: usize, c: usize| match positions[r * width + c] {
                    usize::MAX => T::zero(),
                    q => a[q],
                };
                let mut col_in = [T::zero(); 36];
                let mut col_out = [T::zero(); 36];
                for c in 0..*width {
                    for r in 0..dim {
                        col_in[r] = entry(r, c);
                    }
                    small_psd_congruence(*side, rinv, false, &col_in[..dim], &mut col_out[..dim]);
                    for r in 0..dim {
                        // SAFETY: this cone alone owns its values.
                        unsafe { values.put(start + r * width + c, col_out[r]) };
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
            if self.panel.nrows() == 0 && !self.cell_of.is_empty() {
                self.cell_of = Vec::new();
            }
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
                    PanelBlockKind::SmallPsd => {
                        let Scaling::SmallPsdElim { n: side, rinv, .. } = &blocks[blk.block].scaling
                        else {
                            unreachable!()
                        };
                        let dim = blk.dim;
                        let mut col_in = [T::zero(); 36];
                        let mut col_out = [T::zero(); 36];
                        let cols_iter: &[u32] = blk.col_slots.as_deref().unwrap_or(&[]);
                        if cols_iter.is_empty() {
                            for c in 0..d {
                                for r in 0..dim {
                                    col_in[r] = a_blk[r * d + c];
                                }
                                small_psd_congruence(
                                    *side,
                                    rinv,
                                    false,
                                    &col_in[..dim],
                                    &mut col_out[..dim],
                                );
                                for r in 0..dim {
                                    b_blk[r * d + c] = col_out[r];
                                }
                            }
                        } else {
                            for &slot_u32 in cols_iter {
                                let c = slot_u32 as usize;
                                for r in 0..dim {
                                    col_in[r] = a_blk[r * d + c];
                                }
                                small_psd_congruence(
                                    *side,
                                    rinv,
                                    false,
                                    &col_in[..dim],
                                    &mut col_out[..dim],
                                );
                                for r in 0..dim {
                                    b_blk[r * d + c] = col_out[r];
                                }
                            }
                        }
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
            if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1 && self.cells.len() >= 65536) {
                let p_ptr = Base(panel.as_mut_ptr());
                let vals = &self.values;
                pool.install(|| {
                    self.cells.par_chunks(4096).for_each(|chunk| {
                        for &(cell, e) in chunk {
                            // SAFETY: each cell appears at most once in `self.cells`.
                            unsafe { p_ptr.put(cell, vals[e]) };
                        }
                    });
                });
            } else {
                for &(cell, e) in &self.cells {
                    panel[cell] = self.values[e];
                }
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
                // `starts[g].0` are strictly distinct destination indices (sorted
                // and grouped in `from_triples`), so every worker owns its slot
                // exclusively without allocating an O(groups) temporary buffer.
                let base = Base(values.as_mut_ptr());
                let starts = &self.starts;
                pool.install(|| {
                    (0..groups).into_par_iter().for_each(|g| {
                        let p = starts[g].0;
                        // SAFETY: each `g` maps to a unique index `p < values.len()`.
                        unsafe {
                            let cur = *base.0.add(p);
                            base.put(p, entry(g, cur));
                        }
                    });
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
            let mut work = GramWorkspace::<T>::new(d, true, false, false);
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

    #[test]
    fn projected_epigraph_soc3_with_retained_equality_and_static_reg_matches_unprojected() {
        use crate::solver::SupportedConeT::*;
        use num_traits::{FromPrimitive, One, ToPrimitive, Zero};
        use sdpx_arithmetic::{Bits512 as T, Scalar};

        // Build a dual S-matrix-shaped problem:
        //   1 ZeroCone(1) on shared cols 0..t,
        //   NonnegativeCone(count + dense_nn + 1):
        //     - `count` singleton epigraph rows (one per private col),
        //     - `dense_nn` dense rows on shared cols,
        //     - 1 sparse row on 1 shared col,
        //   `count` SOC3 cones: half NullAxis (`a2 == a0`), half General 3D.
        let t = 6usize;
        let count = 20usize;
        let dense_nn = 8usize;
        let n = t + count;
        let nn_len = count + dense_nn + 1;
        let m = 1 + nn_len + 3 * count;
        let kinds = {
            let mut v = vec![ZeroConeT(1), NonnegativeConeT(nn_len)];
            v.extend(std::iter::repeat_n(SecondOrderConeT(3), count));
            v
        };
        let val = |k: i64| T::from_f64(k as f64).unwrap() / T::from_f64(7.0).unwrap();
        let mut colptr = vec![0usize];
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        for j in 0..t {
            rowval.push(0);
            nzval.push(val((j as i64) + 2));
            for r in 0..dense_nn {
                rowval.push(1 + count + r);
                nzval.push(val(((j * 5 + r * 3) % 11) as i64 - 5));
            }
            if j == 0 {
                rowval.push(1 + count + dense_nn);
                nzval.push(T::one());
            }
            for k in 0..count {
                let r0 = 1 + nn_len + 3 * k;
                let a0 = val(((j * 7 + k * 13 + 1) % 17) as i64 - 8);
                let a1 = val(((j * 3 + k * 5 + 2) % 13) as i64 - 6);
                let a2 = if k < count / 2 {
                    a0
                } else {
                    val(((j * 11 + k * 2 + 3) % 19) as i64 - 9)
                };
                rowval.push(r0);
                nzval.push(a0);
                if (j + k) % 3 != 0 || k >= count / 2 {
                    rowval.push(r0 + 1);
                    nzval.push(a1);
                }
                rowval.push(r0 + 2);
                nzval.push(a2);
            }
            colptr.push(rowval.len());
        }
        for k in 0..count {
            rowval.push(1 + k);
            nzval.push(-T::one());
            let r0 = 1 + nn_len + 3 * k;
            rowval.push(r0);
            nzval.push(T::one());
            if k % 2 == 0 {
                rowval.push(r0 + 2);
                nzval.push(-T::one());
            }
            colptr.push(rowval.len());
        }
        let a = CscMatrix::new(m, n, colptr, rowval, nzval);
        let p = CscMatrix::zeros((n, n));
        let mut cones = CompositeCone::<T>::new(&kinds);
        let mut s = vec![T::zero(); m];
        let mut z = vec![T::zero(); m];
        cones.unit_initialization(&mut z, &mut s);
        for i in 1..1 + nn_len {
            s[i] = val((i % 7) as i64 + 3);
            z[i] = val(((i * 3) % 5) as i64 + 2);
        }
        for k in 0..count {
            let r0 = 1 + nn_len + 3 * k;
            s[r0] = T::from_f64(3.0 + (k % 4) as f64).unwrap();
            s[r0 + 1] = T::from_f64(0.3 * ((k % 3) as f64 - 1.0)).unwrap();
            s[r0 + 2] = T::from_f64(-0.4).unwrap();
            z[r0] = T::from_f64(2.5 + (k % 5) as f64).unwrap();
            z[r0 + 1] = T::from_f64(-0.2).unwrap();
            z[r0 + 2] = T::from_f64(0.5).unwrap();
        }
        assert!(cones.update_scaling(&s, &z, T::one()));

        let mut settings_proj = CoreSettings::<T>::default();
        settings_proj.static_regularization_enable = true;
        settings_proj.static_regularization_constant = T::from_f64(1e-95).unwrap();
        settings_proj.static_regularization_proportional = T::zero();
        settings_proj.dynamic_regularization_enable = false;
        settings_proj.iterative_refinement_reltol = T::from_f64(1e-78).unwrap();
        settings_proj.iterative_refinement_abstol = T::from_f64(1e-82).unwrap();

        let shared_graph = Some(Arc::new(crate::algebra::sparse_parallel::SparseGraph::new(
            &a,
        )));
        let mut proj = CondensedKKTSolver::new_borrowing_a(
            &p,
            &a,
            &kinds,
            &cones,
            &settings_proj,
            None,
            None,
            shared_graph,
        );
        assert!(proj.projected.is_some(), "generalized Projected must trigger");

        let mut settings_ref = settings_proj.clone();
        settings_ref.direct_solve_method = "qdldl".to_string();
        let mut reference = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings_ref);
        assert!(reference.projected.is_none());

        assert!(proj.update_with_a(&a, &cones, &settings_proj));
        assert!(reference.update(&cones, &settings_ref));

        let width = n + m;
        let rhs: Vec<T> = (0..2 * width)
            .map(|i| val(((i * 11 + 3) % 19) as i64 - 9))
            .collect();
        let mut out_proj = vec![T::zero(); 2 * width];
        let mut out_ref = vec![T::zero(); 2 * width];
        assert_eq!(
            proj.solve_many_with_a(&a, n, &rhs, &mut out_proj, 2, &settings_proj),
            [true, true]
        );
        assert_eq!(
            reference.solve_many(n, &rhs, &mut out_ref, 2, &settings_ref),
            [true, true]
        );
        // At `static_reg = 1e-95` with `ir_abstol = 1e-82`, both solvers accept
        // their regularized direct solve (residual ~1e-95 << 1e-82) and agree
        // to O(static_reg).
        let tol_reg = T::from_f64(1e-90).unwrap();
        for (a_val, b_val) in out_proj.iter().zip(&out_ref) {
            assert!(
                (*a_val - *b_val).abs() <= tol_reg * (T::one() + b_val.abs()),
                "projected vs unprojected (reg) mismatch: diff={:?}",
                (*a_val - *b_val).abs().to_f64()
            );
        }

        // Tightening IR below static_reg refines both to the exact unregularized
        // augmented solution, matching to < 1e-130.
        let mut settings_tight = settings_proj.clone();
        settings_tight.iterative_refinement_reltol = T::from_f64(1e-135).unwrap();
        settings_tight.iterative_refinement_abstol = T::from_f64(1e-135).unwrap();
        let mut settings_ref_tight = settings_ref.clone();
        settings_ref_tight.iterative_refinement_reltol = T::from_f64(1e-135).unwrap();
        settings_ref_tight.iterative_refinement_abstol = T::from_f64(1e-135).unwrap();
        assert_eq!(
            proj.solve_many_with_a(&a, n, &rhs, &mut out_proj, 2, &settings_tight),
            [true, true]
        );
        assert_eq!(
            reference.solve_many(n, &rhs, &mut out_ref, 2, &settings_ref_tight),
            [true, true]
        );
        let tol = T::from_f64(1e-130).unwrap();
        for (a_val, b_val) in out_proj.iter().zip(&out_ref) {
            assert!(
                (*a_val - *b_val).abs() <= tol * (T::one() + b_val.abs()),
                "projected vs unprojected (tight IR) mismatch: diff={:?}",
                (*a_val - *b_val).abs().to_f64()
            );
        }

        cones.configure_threads(4).unwrap();
        assert!(proj.update_with_a(&a, &cones, &settings_tight));
        let mut out_pool = vec![T::zero(); 2 * width];
        assert_eq!(
            proj.solve_many_with_a(&a, n, &rhs, &mut out_pool, 2, &settings_tight),
            [true, true]
        );
        for (a_val, b_val) in out_pool.iter().zip(&out_ref) {
            assert!(
                (*a_val - *b_val).abs() <= tol * (T::one() + b_val.abs()),
                "pooled projected mismatch"
            );
        }
    }
}
