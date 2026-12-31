//! Residue-resident `Q = P^T P` → Tiled Cholesky with deterministic power-of-2
//! column scaling, adapted from SDPB `experimental-cpu` (`Q_System.cxx`,
//! `Tile_Cholesky.hxx`, `Gram_Matrix.hxx`).
//!
//! Because power-of-2 column scaling ensures `||P_scaled[:, j]||_2 < 1` with
//! zero rounding error, Cauchy-Schwarz guarantees `|Q_ij| < 1`, `|R_ij| < 1`,
//! and `||R[:, j]||_2^2 <= 1`. Every tile therefore shares fixed exponent `0`
//! and one fixed prime set: `Q` stays in residue form from SYRK straight into
//! right-looking tiled Cholesky, performing CRT **only** when a pivot panel is
//! factored.
use super::*;
use crate::solver::core::direction_precision::SplitMix64;
use num_traits::One;

pub(crate) const TILE_SIZE: usize = 64;

/// Deterministic power-of-2 column scaling `2^{-exponents[j]}` so every scaled
/// column of stacked blocks `P` satisfies `||P_scaled[:, j]||_2 < 1` (exact
/// exponent shift, zero rounding error; deterministic integer accumulation
/// matching SDPB `Q_System.cxx:73-153`).
///
/// Each block is `(col_major_data, global_cols, n_rows)` where column `c` of
/// the block has length `n_rows` and maps to global column `global_cols[c]`.
pub(crate) fn scale_columns_pow2<const N: usize>(
    blocks: &[(&[F<N>], &[usize], usize)],
    diag_add: Option<&[F<N>]>,
    n_cols: usize,
) -> Option<Vec<i64>> {
    const UNIT_BITS: i64 = 30;
    if n_cols == 0 {
        return Some(Vec::new());
    }
    // Pass 1: global maximum binary exponent per column.
    let mut largest = vec![i64::MIN; n_cols];
    if let Some(diag) = diag_add {
        if diag.len() != n_cols {
            return None;
        }
        for (j, v) in diag.iter().enumerate() {
            let dv = v.dyadic_view();
            match dv.kind {
                DyadicKind::Zero => {}
                DyadicKind::Finite { negative, .. } => {
                    if negative {
                        return None;
                    }
                    let e_sqrt = (dv.exponent as i64).div_euclid(2) + 1;
                    largest[j] = largest[j].max(e_sqrt);
                }
                _ => return None,
            }
        }
    }
    for &(data, cols, rows) in blocks {
        for (c, &gcol) in cols.iter().enumerate() {
            debug_assert!(gcol < n_cols);
            let slice = &data[c * rows..(c + 1) * rows];
            let mut local_max = i64::MIN;
            for v in slice {
                let dv = v.dyadic_view();
                match dv.kind {
                    DyadicKind::Zero => {}
                    DyadicKind::Finite { .. } => {
                        let e = dv.exponent as i64;
                        if e > local_max {
                            local_max = e;
                        }
                    }
                    _ => return None,
                }
            }
            if local_max > largest[gcol] {
                largest[gcol] = local_max;
            }
        }
    }

    // Pass 2: deterministic fixed-point squared norm sum in units of 2^{2*largest[j] - UNIT_BITS}.
    let mut fixed_sq = vec![0u128; n_cols];
    if let Some(diag) = diag_add {
        for (j, v) in diag.iter().enumerate() {
            let max_e = largest[j];
            if max_e == i64::MIN {
                continue;
            }
            let Some((m, e)) = v.frexp_f64() else {
                continue;
            };
            if m <= 0.0 {
                continue;
            }
            let shift = UNIT_BITS + e - 2 * max_e;
            if shift < -60 {
                continue;
            }
            let contrib = (m * (1.0 + 2.0_f64.powi(-30)) * 2.0_f64.powi(shift.min(120) as i32))
                .ceil()
                .max(1.0) as u128;
            fixed_sq[j] = fixed_sq[j].saturating_add(contrib);
        }
    }
    for &(data, cols, rows) in blocks {
        let len_margin = if rows > (1usize << 20) {
            1.0 + 2.0_f64.powi(-20)
        } else {
            1.0
        };
        for (c, &gcol) in cols.iter().enumerate() {
            let max_e = largest[gcol];
            if max_e == i64::MIN {
                continue;
            }
            let slice = &data[c * rows..(c + 1) * rows];
            let mut local_max = i64::MIN;
            for v in slice {
                let dv = v.dyadic_view();
                if let DyadicKind::Finite { .. } = dv.kind {
                    local_max = local_max.max(dv.exponent as i64);
                }
            }
            if local_max == i64::MIN {
                continue;
            }
            let mut sq = 0.0_f64;
            for v in slice {
                let Some((m, e)) = v.frexp_f64() else {
                    continue;
                };
                if m == 0.0 {
                    continue;
                }
                let diff = local_max - e;
                if diff > 60 {
                    continue;
                }
                let scaled = m * 2.0_f64.powi(-(diff as i32));
                sq += scaled * scaled;
            }
            if sq <= 0.0 {
                continue;
            }
            let shift = UNIT_BITS - 2 * (max_e - local_max).min(100);
            let contrib = (sq * len_margin * (1.0 + 2.0_f64.powi(-30)) * 2.0_f64.powi(shift as i32))
                .ceil()
                .max(1.0) as u128;
            fixed_sq[gcol] = fixed_sq[gcol].saturating_add(contrib);
        }
    }

    let mut exponents = vec![0i64; n_cols];
    for j in 0..n_cols {
        if largest[j] == i64::MIN || fixed_sq[j] == 0 {
            exponents[j] = 0;
            continue;
        }
        let bit_len = (128 - fixed_sq[j].leading_zeros()) as i64;
        let e = bit_len - UNIT_BITS;
        // ceil(e / 2) + 1 guarantees strictly < 1 even with rounding headroom.
        let half_ceil = if e >= 0 { (e + 1) / 2 } else { e / 2 };
        exponents[j] = largest[j] + half_ceil + 1;
    }
    Some(exponents)
}

/// Encode a single scalar `val * 2^{-col_exp}` (guaranteed `|v| < 1`) into
/// exact integer scaled by `2^{num_bits}` modulo every prime in `plan`,
/// returning balanced residues in `(-p/2, p/2]`.
fn encode_unit_matrix<const N: usize>(
    data: &[F<N>],
    rows: usize,
    cols: usize,
    col_exps: &[i64],
    num_bits: usize,
    plan: &Plan,
    pool: Option<&rayon::ThreadPool>,
) -> Vec<Vec<f64>> {
    // Shift every entry by `-(col_exps[c])` and quantize at `lo = -(num_bits as i64)`.
    let lo = -(num_bits as i64);
    let spread = (num_bits as i64) - (F::<N>::PRECISION_BITS as i64);
    let (chunks, width) = ChunkMatrix::layout::<N>(spread, plan);
    let n_elem = rows * cols;
    let mut chunk_mat = vec![0.0_f64; n_elem.div_ceil(PANEL) * PANEL * chunks];
    for c in 0..cols {
        let shift = -col_exps[c];
        for r in 0..rows {
            let idx = c * rows + r;
            let scaled = data[idx].scale_pow2(shift);
            let slot = chunk_slot(idx, chunks);
            fill_chunk(&scaled, &mut chunk_mat[slot..], chunks, lo, width);
        }
    }

    // Weight table W[j, p] = 2^(width * j) mod p_m (centered).
    let n_primes = plan.count();
    let mut out = vec![vec![0.0_f64; n_elem]; n_primes];
    let mut weights = vec![0.0_f64; chunks * n_primes];
    for (pi, &prime) in plan.primes.iter().enumerate() {
        for j in 0..chunks {
            let r = pow2_mod((width as u64) * (j as u64), prime);
            weights[pi * chunks + j] = symmetric(r, prime);
        }
    }
    let panels = n_elem.div_ceil(PANEL);
    let encode_prime = |(pi, dst): (usize, &mut Vec<f64>)| {
        let p = plan.p[pi];
        let pinv = plan.pinv[pi];
        let w_col = &weights[pi * chunks..(pi + 1) * chunks];
        for pan in 0..panels {
            let r0 = pan * PANEL;
            let len = (n_elem - r0).min(PANEL);
            let src_pan = &chunk_mat[pan * PANEL * chunks..(pan + 1) * PANEL * chunks];
            for r in 0..len {
                let mut acc = 0.0_f64;
                for j in 0..chunks {
                    acc += src_pan[j * PANEL + r] * w_col[j];
                }
                dst[r0 + r] = reduce_with_fma::<NATIVE_FMA>(acc, p, pinv);
            }
        }
    };
    if let Some(p) = pool.filter(|p| p.current_num_threads() > 1 && n_elem >= 256) {
        p.install(|| out.par_iter_mut().enumerate().for_each(encode_prime));
    } else {
        out.iter_mut().enumerate().for_each(encode_prime);
    }
    out
}

/// CRT-reconstruct a slice of fixed-point residues (scaled by `2^{-exp_shift}`)
/// into `F<N>` scalars using exact multi-word CRT.
fn crt_decode_fixed<const N: usize>(
    res_per_prime: &[Vec<f64>],
    indices: &[usize],
    exp_shift: i64,
    crt: &CrtTable,
) -> Vec<F<N>> {
    let n_primes = crt.primes.len();
    let n_out = indices.len();
    if n_out == 0 {
        return Vec::new();
    }
    let mut res_col = vec![0.0_f64; n_primes];
    let mut out = vec![F::<N>::zero(); n_out];
    for (k, &idx) in indices.iter().enumerate() {
        for pi in 0..n_primes {
            res_col[pi] = res_per_prime[pi][idx];
        }
        out[k] = crt.reconstruct_single::<N>(&res_col, exp_shift);
    }
    out
}

/// Lightweight exact CRT helper for fixed-point tile strips (runs only on the
/// O(N^2) pivot tiles of `R`, never on the O(N^3) trailing updates!).
struct CrtTable {
    primes: Vec<u64>,
    pinv_f64: Vec<f64>,
    inv_m_i: Vec<u64>,
    /// `M / p_i` in little-endian base-2^64 limbs.
    m_over_p: Vec<Vec<u64>>,
    /// Total modulus `M = prod p_i` in little-endian base-2^64 limbs.
    m_limbs: Vec<u64>,
}

impl CrtTable {
    fn for_plan(plan: &Plan) -> Self {
        let primes = plan.primes.clone();
        let n = primes.len();
        let mut m_limbs = vec![1u64];
        for &p in &primes {
            mul_assign_u64(&mut m_limbs, p);
        }
        let mut m_over_p = Vec::with_capacity(n);
        let mut inv_m_i = Vec::with_capacity(n);
        for &p in &primes {
            let (q, rem) = div_rem_u64(&m_limbs, p);
            debug_assert_eq!(rem, 0);
            let mi_mod_p = mod_u64(&q, p);
            inv_m_i.push(inverse(mi_mod_p, p));
            m_over_p.push(q);
        }
        Self {
            pinv_f64: plan.pinv.clone(),
            primes,
            inv_m_i,
            m_over_p,
            m_limbs,
        }
    }

    fn reconstruct_single<const N: usize>(&self, residues: &[f64], exp_shift: i64) -> F<N> {
        let n = self.primes.len();
        let w = self.m_limbs.len() + 1;
        let mut sum = vec![0i128; w];
        let mut frac = 0.0_f64;
        for i in 0..n {
            let p = self.primes[i];
            let mut r = residues[i] as i64;
            r %= p as i64;
            if r < 0 {
                r += p as i64;
            }
            let yi_u = mulmod(r as u64, self.inv_m_i[i], p);
            let yi = if yi_u > p / 2 {
                yi_u as i64 - p as i64
            } else {
                yi_u as i64
            };
            frac += (yi as f64) * self.pinv_f64[i];
            let yi128 = yi as i128;
            for (k, &limb) in self.m_over_p[i].iter().enumerate() {
                sum[k] += yi128 * (limb as i128);
            }
        }
        let k_q = fast_round_int(frac) as i64;
        if k_q != 0 {
            let k128 = k_q as i128;
            for (k, &limb) in self.m_limbs.iter().enumerate() {
                sum[k] -= k128 * (limb as i128);
            }
        }
        // Propagate signed carries in base 2^64.
        let mut carry: i128 = 0;
        let mut mag = vec![0u64; w];
        for k in 0..w {
            let v = sum[k] + carry;
            mag[k] = (v as i64) as u64;
            carry = v >> 64;
        }
        let negative = carry < 0;
        if negative {
            // Two's complement negate.
            let mut borrow = 1u128;
            for limb in &mut mag {
                let v = (!*limb as u128) + borrow;
                *limb = v as u64;
                borrow = v >> 64;
            }
        }
        while mag.last() == Some(&0) {
            mag.pop();
        }
        if mag.is_empty() {
            return F::<N>::zero();
        }
        F::<N>::from_dyadic(negative, &mag, exp_shift).unwrap_or_else(F::<N>::zero)
    }
}

fn mul_assign_u64(limbs: &mut Vec<u64>, rhs: u64) {
    let mut carry = 0u128;
    for l in limbs.iter_mut() {
        let v = (*l as u128) * (rhs as u128) + carry;
        *l = v as u64;
        carry = v >> 64;
    }
    if carry > 0 {
        limbs.push(carry as u64);
    }
}

fn div_rem_u64(limbs: &[u64], d: u64) -> (Vec<u64>, u64) {
    let mut q = vec![0u64; limbs.len()];
    let mut rem = 0u128;
    for i in (0..limbs.len()).rev() {
        let cur = (rem << 64) | (limbs[i] as u128);
        q[i] = (cur / d as u128) as u64;
        rem = cur % d as u128;
    }
    while q.last() == Some(&0) {
        q.pop();
    }
    (q, rem as u64)
}

fn mod_u64(limbs: &[u64], d: u64) -> u64 {
    let mut rem = 0u128;
    for &l in limbs.iter().rev() {
        rem = ((rem << 64) | (l as u128)) % (d as u128);
    }
    rem as u64
}

/// Factored upper-triangular Cholesky `R^T R = D Q D` (`D = diag(2^{-exponents})`)
/// produced directly from residue-resident tiles without ever materializing `Q`.
pub(crate) struct ScaledCholeskyFactor<const N: usize> {
    pub(crate) n: usize,
    pub(crate) exponents: Vec<i64>,
    /// Upper-triangular `R` stored column-major (`n × n`, lower triangle zero).
    pub(crate) r_upper: Vec<F<N>>,
}

#[allow(dead_code)]
impl<const N: usize> ScaledCholeskyFactor<N> {
    /// Solve `Q x = rhs` in place (`D R^{-1} R^{-T} D rhs`, where `D = diag(2^{-exponents})`).
    pub(crate) fn solve_in_place(&self, rhs: &mut [F<N>]) {
        let n = self.n;
        debug_assert_eq!(rhs.len(), n);
        for j in 0..n {
            rhs[j] = rhs[j].scale_pow2(-self.exponents[j]);
        }
        self.solve_rt_scaled(rhs);
        // Backward solve R x = z (upper triangular R, column-major).
        for j in (0..n).rev() {
            let xj = rhs[j] / self.r_upper[j + j * n];
            rhs[j] = xj;
            for i in 0..j {
                rhs[i] -= self.r_upper[i + j * n] * xj;
            }
        }
        for j in 0..n {
            rhs[j] = rhs[j].scale_pow2(-self.exponents[j]);
        }
    }

    /// Forward solve `R^T z = v` in place on the scaled system.
    pub(crate) fn solve_rt_scaled(&self, v: &mut [F<N>]) {
        let n = self.n;
        for j in 0..n {
            let mut s = v[j];
            if j > 0 {
                let col = &self.r_upper[j * n..j * n + j];
                s -= F::<N>::dot_slices(col, &v[..j]);
            }
            v[j] = s / self.r_upper[j + j * n];
        }
    }

    /// SDPB `Q_System.cxx:536-559` 3-probe deterministic `v^T Q_scaled^{-1} v`
    /// condition-loss estimator (returns estimated lost bits).
    pub(crate) fn estimate_factor_loss(&self, seed: u64) -> usize {
        let n = self.n;
        if n == 0 {
            return 0;
        }
        let mut rng = SplitMix64::new(seed);
        let mut v = vec![F::<N>::zero(); n];
        let mut max_exp = 0usize;
        for _ in 0..3 {
            for slot in &mut v {
                *slot = F::<N>::from_f64(rng.next_unit_f64()).unwrap_or_else(F::<N>::zero);
            }
            self.solve_rt_scaled(&mut v);
            let sq = F::<N>::dot_slices(&v, &v);
            if let Some((m, e)) = sq.frexp_f64() {
                if m > 0.0 {
                    let lg = (m.log2() + e as f64).floor();
                    if lg > 0.0 {
                        max_exp = max_exp.max(lg as usize);
                    }
                }
            }
        }
        max_exp
    }
}

/// Accumulate `Q = sum_b P_b^T P_b` directly into residue-resident `64 × 64`
/// upper-triangular tiles (with power-of-2 column scaling) and factor `Q = R^T R`
/// directly in residue space without ever materializing `Q` in floating point.
///
/// Returns `None` if `Q` is not positive definite or fails the modular wraparound
/// soundness guard (`|R_ij| < 1` and `||R[:, j]||_2^2 <= 1 + 2^{-13}`), so the
/// caller can fall back or escalate precision cleanly.
pub(crate) fn gram_and_tile_cholesky<const N: usize>(
    blocks: &[(&[F<N>], &[usize], usize)],
    diag_add: Option<&[F<N>]>,
    n_cols: usize,
    pool: Option<&rayon::ThreadPool>,
) -> Option<ScaledCholeskyFactor<N>> {
    if n_cols == 0 {
        return Some(ScaledCholeskyFactor {
            n: 0,
            exponents: Vec::new(),
            r_upper: Vec::new(),
        });
    }
    let exponents = scale_columns_pow2(blocks, diag_add, n_cols)?;
    let num_bits = active_rns_bits()
        .filter(|&b| b < F::<N>::PRECISION_BITS)
        .unwrap_or(F::<N>::PRECISION_BITS)
        .max(96);
    // All entries of scaled Q and R lie in (-1, 1); product residues are scaled
    // by 2^{2*num_bits}, so M > 2 * (1 + 2^{-12}) * 2^{2*num_bits} guarantees zero wraparound.
    let needed_bits = (2 * num_bits) as f64 + (n_cols.max(1) as f64).log2() + 8.0;
    let plan = Plan::new(n_cols.max(TILE_SIZE), needed_bits)?;
    let n_primes = plan.count();

    let n_tiles = n_cols.div_ceil(TILE_SIZE);
    let tile_count = n_tiles * (n_tiles + 1) / 2;
    let tile_idx = |bi: usize, bj: usize| -> usize { bi + bj * (bj + 1) / 2 };

    // Upper-triangular residue tiles: tiles[t][prime][r + c * TILE_SIZE].
    let mut tiles: Vec<Vec<Vec<f64>>> = (0..tile_count)
        .map(|_| vec![vec![0.0_f64; TILE_SIZE * TILE_SIZE]; n_primes])
        .collect();

    // 1. Accumulate Q = sum_b P_b_scaled^T P_b_scaled directly into residue tiles (no CRT!).
    let mut local_exps = Vec::new();
    let par_pool = pool.filter(|p| p.current_num_threads() > 1);
    for &(data, gcols, rows) in blocks {
        if rows == 0 || gcols.is_empty() {
            continue;
        }
        let q = gcols.len();
        local_exps.clear();
        local_exps.extend(gcols.iter().map(|&g| exponents[g]));
        let p_res = encode_unit_matrix(data, rows, q, &local_exps, num_bits, &plan, par_pool);
        // Group block's columns by tile index for contiguous tile GEMMs.
        let mut by_tile: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (lc, &gc) in gcols.iter().enumerate() {
            let bt = gc / TILE_SIZE;
            let off = gc % TILE_SIZE;
            if let Some(slot) = by_tile.iter_mut().find(|(t, _)| *t == bt) {
                slot.1.push((lc, off));
            } else {
                by_tile.push((bt, vec![(lc, off)]));
            }
        }
        by_tile.sort_unstable_by_key(|(t, _)| *t);

        let k_chunk = plan.k_chunk.max(1);
        let mut tile_work: Vec<Option<(usize, usize)>> = vec![None; tile_count];
        for ai in 0..by_tile.len() {
            let bi = by_tile[ai].0;
            for bj_idx in ai..by_tile.len() {
                let bj = by_tile[bj_idx].0;
                tile_work[tile_idx(bi, bj)] = Some((ai, bj_idx));
            }
        }
        let accum_prime =
            |cols_a: &[(usize, usize)], cols_b: &[(usize, usize)], pi: usize, dst: &mut [f64]| {
                let wa = cols_a.len();
                let wb = cols_b.len();
                let p = plan.p[pi];
                let pinv = plan.pinv[pi];
                let src = &p_res[pi];
                let mut a_sub = vec![0.0_f64; rows * wa];
                let mut b_sub = vec![0.0_f64; rows * wb];
                let mut c_sub = vec![0.0_f64; wa * wb];
                for (la, &(lc, _)) in cols_a.iter().enumerate() {
                    a_sub[la * rows..(la + 1) * rows]
                        .copy_from_slice(&src[lc * rows..(lc + 1) * rows]);
                }
                for (lb, &(lc, _)) in cols_b.iter().enumerate() {
                    b_sub[lb * rows..(lb + 1) * rows]
                        .copy_from_slice(&src[lc * rows..(lc + 1) * rows]);
                }
                let mut r0 = 0usize;
                while r0 < rows {
                    let k_len = (rows - r0).min(k_chunk);
                    c_sub.fill(0.0);
                    local_gemm(
                        b'T',
                        b'N',
                        wa,
                        wb,
                        k_len,
                        &a_sub[r0..],
                        rows,
                        &b_sub[r0..],
                        rows,
                        &mut c_sub,
                        wa,
                        false,
                    );
                    for (lb, &(_, ob)) in cols_b.iter().enumerate() {
                        for (la, &(_, oa)) in cols_a.iter().enumerate() {
                            let cur = dst[oa + ob * TILE_SIZE] + c_sub[la + lb * wa];
                            dst[oa + ob * TILE_SIZE] =
                                reduce_with_fma::<NATIVE_FMA>(cur, p, pinv);
                        }
                    }
                    r0 += k_len;
                }
            };
        if let Some(p) = par_pool {
            p.install(|| {
                tiles
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(t, dst_tile)| {
                        if let Some((ai, bj_idx)) = tile_work[t] {
                            let cols_a = &by_tile[ai].1;
                            let cols_b = &by_tile[bj_idx].1;
                            dst_tile.par_iter_mut().enumerate().for_each(|(pi, dst)| {
                                accum_prime(cols_a, cols_b, pi, dst);
                            });
                        }
                    });
            });
        } else {
            for (t, dst_tile) in tiles.iter_mut().enumerate() {
                if let Some((ai, bj_idx)) = tile_work[t] {
                    let cols_a = &by_tile[ai].1;
                    let cols_b = &by_tile[bj_idx].1;
                    for (pi, dst) in dst_tile.iter_mut().enumerate() {
                        accum_prime(cols_a, cols_b, pi, dst);
                    }
                }
            }
        }
    }

    // 2. Right-looking residue-resident Tiled Cholesky (`Q_scaled = R^T R`).
    let mut r_upper = vec![F::<N>::zero(); n_cols * n_cols];
    let mut r_res_tiles: Vec<Vec<Vec<f64>>> = vec![Vec::new(); tile_count];
    let total_rows: usize = blocks.iter().map(|b| b.2).sum::<usize>().max(n_cols);
    let diag_err_tol = F::<N>::from_f64(2.0 * (total_rows as f64).sqrt())
        .unwrap_or_else(F::<N>::one)
        .scale_pow2(-(num_bits as i64));
    let norm_guard = F::<N>::one() + F::<N>::one().scale_pow2(-13);
    let zero_exps = vec![0i64; TILE_SIZE];
    let exp_shift = -(2 * num_bits as i64);
    let mut col_sq_norms = vec![F::<N>::zero(); n_cols];
    let crt = CrtTable::for_plan(&plan);

    for bk in 0..n_tiles {
        let k0 = bk * TILE_SIZE;
        let kb = (n_cols - k0).min(TILE_SIZE);

        // 2a. CRT-decode ONLY diagonal tile (bk, bk).
        let mut idx_list = Vec::with_capacity(kb * (kb + 1) / 2);
        for c in 0..kb {
            for r in 0..=c {
                idx_list.push(r + c * TILE_SIZE);
            }
        }
        let decoded = crt_decode_fixed::<N>(&tiles[tile_idx(bk, bk)], &idx_list, exp_shift, &crt);
        let mut d_mat = vec![F::<N>::zero(); kb * kb];
        let mut pos = 0usize;
        for c in 0..kb {
            for r in 0..=c {
                d_mat[r + c * kb] = decoded[pos];
                pos += 1;
            }
        }
        if let Some(diag) = diag_add {
            for i in 0..kb {
                let d_val = diag[k0 + i];
                if !d_val.is_zero() {
                    d_mat[i + i * kb] += d_val.scale_pow2(-2 * exponents[k0 + i]);
                }
            }
        }
        // Upper Cholesky R_kk^T R_kk = D_kk.
        for j in 0..kb {
            for i in 0..=j {
                let mut sum = d_mat[i + j * kb];
                if i > 0 {
                    sum -= F::<N>::dot_slices(&d_mat[i * kb..i * kb + i], &d_mat[j * kb..j * kb + i]);
                }
                if i == j {
                    if !(sum.is_finite() && sum > diag_err_tol) {
                        return None;
                    }
                    d_mat[i + j * kb] = sum.sqrt();
                } else {
                    d_mat[i + j * kb] = sum / d_mat[i + i * kb];
                }
            }
            // Modular wraparound soundness check: |R_ij| < 1 and ||R[:, j]||_2^2 <= 1 + 2^{-13}.
            let col = &d_mat[j * kb..j * kb + j + 1];
            for &val in col {
                if !val.is_finite() || val.abs() >= F::<N>::one() {
                    return None;
                }
            }
            col_sq_norms[k0 + j] += F::<N>::dot_slices(col, col);
            if col_sq_norms[k0 + j] > norm_guard {
                return None;
            }
            for i in 0..=j {
                r_upper[(k0 + i) + (k0 + j) * n_cols] = d_mat[i + j * kb];
            }
        }

        // 2b. Solve panel tiles (bk, bj) for bj > bk: CRT -> R_kk^{-T} -> encode residues once!
        let panel_tiles: Vec<(usize, Vec<F<N>>, Vec<Vec<f64>>)> = {
            let solve_panel = |bj: usize| -> Option<(usize, Vec<F<N>>, Vec<Vec<f64>>)> {
                let j0 = bj * TILE_SIZE;
                let jb = (n_cols - j0).min(TILE_SIZE);
                let mut p_idx = Vec::with_capacity(kb * jb);
                for c in 0..jb {
                    for r in 0..kb {
                        p_idx.push(r + c * TILE_SIZE);
                    }
                }
                let mut p_mat =
                    crt_decode_fixed::<N>(&tiles[tile_idx(bk, bj)], &p_idx, exp_shift, &crt);
                for c in 0..jb {
                    let col = &mut p_mat[c * kb..(c + 1) * kb];
                    for i in 0..kb {
                        let mut s = col[i];
                        if i > 0 {
                            s -= F::<N>::dot_slices(&d_mat[i * kb..i * kb + i], &col[..i]);
                        }
                        let v = s / d_mat[i + i * kb];
                        if !v.is_finite() || v.abs() >= F::<N>::one() {
                            return None;
                        }
                        col[i] = v;
                    }
                }
                let res =
                    encode_unit_matrix(&p_mat, kb, jb, &zero_exps[..jb], num_bits, &plan, None);
                Some((bj, p_mat, res))
            };
            if let Some(p) = pool.filter(|p| p.current_num_threads() > 1 && n_tiles - bk > 2) {
                p.install(|| ((bk + 1)..n_tiles).into_par_iter().map(solve_panel).collect::<Option<Vec<_>>>())?
            } else {
                ((bk + 1)..n_tiles).map(solve_panel).collect::<Option<Vec<_>>>()?
            }
        };

        for (bj, p_mat, res) in panel_tiles {
            let j0 = bj * TILE_SIZE;
            let jb = (n_cols - j0).min(TILE_SIZE);
            for c in 0..jb {
                let col = &p_mat[c * kb..(c + 1) * kb];
                col_sq_norms[j0 + c] += F::<N>::dot_slices(col, col);
                if col_sq_norms[j0 + c] > norm_guard {
                    return None;
                }
                for r in 0..kb {
                    r_upper[(k0 + r) + (j0 + c) * n_cols] = col[r];
                }
            }
            r_res_tiles[tile_idx(bk, bj)] = res;
        }

        // 2c. Trailing residue updates C_{bi, bj} -= R_{bk, bi}^T R_{bk, bj} mod p_m (NO CRT!).
        let mut pairs = Vec::new();
        for bi in (bk + 1)..n_tiles {
            for bj in bi..n_tiles {
                pairs.push((bi, bj));
            }
        }
        let update_pair = |(bi, bj): (usize, usize), dst_tile: &mut Vec<Vec<f64>>, par_primes: bool| {
            let ib = (n_cols - bi * TILE_SIZE).min(TILE_SIZE);
            let jb = (n_cols - bj * TILE_SIZE).min(TILE_SIZE);
            let left_res = &r_res_tiles[tile_idx(bk, bi)];
            let right_res = &r_res_tiles[tile_idx(bk, bj)];
            let run_prime = |(pi, dst): (usize, &mut Vec<f64>)| {
                let p = plan.p[pi];
                let pinv = plan.pinv[pi];
                let mut prod = vec![0.0_f64; ib * jb];
                local_gemm(
                    b'T',
                    b'N',
                    ib,
                    jb,
                    kb,
                    &left_res[pi],
                    kb,
                    &right_res[pi],
                    kb,
                    &mut prod,
                    ib,
                    false,
                );
                for c in 0..jb {
                    let r_end = if bi == bj { c + 1 } else { ib };
                    for r in 0..r_end {
                        let cur = dst[r + c * TILE_SIZE] - prod[r + c * ib];
                        dst[r + c * TILE_SIZE] = reduce_with_fma::<NATIVE_FMA>(cur, p, pinv);
                    }
                }
            };
            if par_primes {
                dst_tile.par_iter_mut().enumerate().for_each(run_prime);
            } else {
                dst_tile.iter_mut().enumerate().for_each(run_prime);
            }
        };
        if let Some(p) = par_pool.filter(|_| !pairs.is_empty()) {
            // Collect disjoint tile pointers safely by mutably iterating tiles in parallel,
            // and also parallelize across primes inside each tile so small trailing
            // tile counts still saturate all 32–128 cores.
            let pair_set: Vec<Option<(usize, usize)>> = {
                let mut map = vec![None; tile_count];
                for &(bi, bj) in &pairs {
                    map[tile_idx(bi, bj)] = Some((bi, bj));
                }
                map
            };
            p.install(|| {
                tiles
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(t, dst_tile)| {
                        if let Some(pair) = pair_set[t] {
                            update_pair(pair, dst_tile, true);
                        }
                    });
            });
        } else {
            for pair in pairs {
                update_pair(pair, &mut tiles[tile_idx(pair.0, pair.1)], false);
            }
        }
        // Release finished row-bk panel residues immediately to keep memory minimal.
        for bj in (bk + 1)..n_tiles {
            r_res_tiles[tile_idx(bk, bj)] = Vec::new();
        }
    }

    Some(ScaledCholeskyFactor {
        n: n_cols,
        exponents,
        r_upper,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::ToPrimitive;
    use sdpx_arithmetic::Bits256;

    #[test]
    fn residue_tile_cholesky_matches_exact_gram_solve_and_probes() {
        let n = 72usize; // spans 2 tiles of 64 (64 + 8)
        let rows = 96usize;
        let mut rng = SplitMix64::new(42);
        let mut p_mat = vec![Bits256::zero(); rows * n];
        for c in 0..n {
            let scale = if c % 5 == 0 { 1e6 } else { 1e-3 };
            for r in 0..rows {
                let v = rng.next_unit_f64() * scale;
                p_mat[c * rows + r] = Bits256::from_f64(v).unwrap();
            }
        }
        let cols: Vec<usize> = (0..n).collect();
        let factor = gram_and_tile_cholesky(&[(&p_mat, &cols, rows)], None, n, None)
            .expect("SPD Gram must factor in residue space");

        // Build exact x_true and rhs = (P^T P) x_true = P^T (P x_true).
        let x_true: Vec<Bits256> = (0..n)
            .map(|i| Bits256::from_f64((i as f64 + 1.0) * 0.125).unwrap())
            .collect();
        let mut px = vec![Bits256::zero(); rows];
        for r in 0..rows {
            let mut acc = Bits256::zero();
            for c in 0..n {
                acc += p_mat[c * rows + r] * x_true[c];
            }
            px[r] = acc;
        }
        let mut rhs = vec![Bits256::zero(); n];
        for c in 0..n {
            rhs[c] = Bits256::dot_slices(&p_mat[c * rows..(c + 1) * rows], &px);
        }
        factor.solve_in_place(&mut rhs);
        let max_err = rhs
            .iter()
            .zip(&x_true)
            .map(|(&a, &b)| (a - b).abs().to_f64().unwrap())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-60, "residue tile Cholesky solve error {max_err:e}");
        let loss = factor.estimate_factor_loss(1);
        assert!(loss < 128);
    }
}
