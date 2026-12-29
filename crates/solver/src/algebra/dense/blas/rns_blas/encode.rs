//! Exponent scanning, chunk encoding, and cached residue tables.

use super::*;

/// Dense operand view: `rows × cols` stored column-major with leading dimension `ld`.
#[derive(Clone, Copy)]
pub(super) struct View<'a, const N: usize> {
    pub(super) data: &'a [F<N>],
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) ld: usize,
}

#[inline]
pub(super) fn scan_exponent<const N: usize>(value: &F<N>, lo: &mut i64, hi: &mut i64) -> Option<bool> {
    let view = value.dyadic_view();
    match view.kind {
        DyadicKind::Zero => Some(false),
        DyadicKind::Finite { .. } => {
            let x = view.exponent as i64 - F::<N>::PRECISION_BITS as i64;
            *lo = (*lo).min(x);
            *hi = (*hi).max(x);
            Some(true)
        }
        _ => None,
    }
}

impl<const N: usize> View<'_, N> {
    pub(super) fn len(&self) -> usize {
        if self.rows == 0 || self.cols == 0 {
            0
        } else {
            (self.cols - 1) * self.ld + self.rows
        }
    }
    #[inline(always)]
    pub(super) fn stored(&self, e: usize) -> bool {
        self.ld == self.rows || e % self.ld < self.rows
    }
    /// `(min, max)` of `exponent - PRECISION_BITS` over non-zero entries;
    /// `None` for a non-finite entry. An all-zero operand gives `(MAX, MIN)`.
    pub(super) fn exponent_range(&self) -> Option<(i64, i64)> {
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        if self.ld == self.rows {
            for v in &self.data[..self.len()] {
                scan_exponent(v, &mut lo, &mut hi)?;
            }
        } else {
            for c in 0..self.cols {
                let col = &self.data[c * self.ld..c * self.ld + self.rows];
                for v in col {
                    scan_exponent(v, &mut lo, &mut hi)?;
                }
            }
        }
        Some((lo, hi))
    }

    /// [`Self::exponent_range`] over `split`'s ways (a minimum and a
    /// maximum do not depend on the order).
    pub(super) fn exponent_range_split(&self, split: &Split<'_>) -> Option<(i64, i64)> {
        use std::sync::atomic::{AtomicBool, AtomicI64, Ordering::Relaxed};
        let len = self.len();
        let ways = split_ways(split).min(len / SCAN_PER_WAY).max(1);
        if ways <= 1 {
            return self.exponent_range();
        }
        let (lo, hi, finite) = (
            AtomicI64::new(i64::MAX),
            AtomicI64::new(i64::MIN),
            AtomicBool::new(true),
        );
        let dense = self.ld == self.rows;
        run_ways(split, ways, |w| {
            let (mut l, mut h) = (i64::MAX, i64::MIN);
            let (e0, e1) = (w * len / ways, (w + 1) * len / ways);
            if dense {
                for v in &self.data[e0..e1] {
                    if scan_exponent(v, &mut l, &mut h).is_none() {
                        finite.store(false, Relaxed);
                        return;
                    }
                }
            } else {
                for e in e0..e1 {
                    if self.stored(e) && scan_exponent(&self.data[e], &mut l, &mut h).is_none() {
                        finite.store(false, Relaxed);
                        return;
                    }
                }
            }
            lo.fetch_min(l, Relaxed);
            hi.fetch_max(h, Relaxed);
        });
        finite
            .into_inner()
            .then(|| (lo.into_inner(), hi.into_inner()))
    }
}

/// Entries one way scans for exponents, at least.
pub(super) const SCAN_PER_WAY: usize = 1 << 16;

impl<'a, const N: usize> View<'a, N> {
    /// A dense copy (`ld = rows`) in `store` of a view whose strided span
    /// holds over a quarter more entries than it stores (a block of a larger
    /// matrix): residues are then encoded, kept and decoded for stored
    /// entries only. The values are the same, so the product is too.
    pub(super) fn compact<'b>(self, store: &'b mut Vec<F<N>>, split: &Split<'_>) -> View<'b, N>
    where
        'a: 'b,
    {
        let stored = self.rows * self.cols;
        if 4 * self.len() <= 5 * stored {
            return self;
        }
        store.clear();
        store.reserve(stored);
        let base = SendValues(store.spare_capacity_mut().as_mut_ptr().cast::<F<N>>());
        let ways = split_ways(split).min(stored / COPY_PER_WAY).max(1);
        run_ways(split, ways, |w| {
            for c in w * self.cols / ways..(w + 1) * self.cols / ways {
                for r in 0..self.rows {
                    // SAFETY: column c of the copy is written by way w alone.
                    unsafe { base.get().add(c * self.rows + r).write(self.data[c * self.ld + r]) };
                }
            }
        });
        // SAFETY: the ways wrote every entry 0..stored.
        unsafe { store.set_len(stored) };
        View {
            data: store,
            rows: self.rows,
            cols: self.cols,
            ld: self.rows,
        }
    }

    /// Always copy into contiguous `ld == rows` storage whenever `self.ld != self.rows`
    /// so streamed residue tiles never encode strided padding beyond their byte budget.
    pub(super) fn compact_dense<'b>(self, store: &'b mut Vec<F<N>>, split: &Split<'_>) -> View<'b, N>
    where
        'a: 'b,
    {
        if self.ld == self.rows || self.cols <= 1 {
            return View {
                data: self.data,
                rows: self.rows,
                cols: self.cols,
                ld: self.rows,
            };
        }
        let stored = self.rows * self.cols;
        store.clear();
        store.reserve(stored);
        let base = SendValues(store.spare_capacity_mut().as_mut_ptr().cast::<F<N>>());
        let ways = split_ways(split).min(stored / COPY_PER_WAY).max(1);
        run_ways(split, ways, |w| {
            for c in w * self.cols / ways..(w + 1) * self.cols / ways {
                for r in 0..self.rows {
                    // SAFETY: column c of the copy is written by way w alone.
                    unsafe { base.get().add(c * self.rows + r).write(self.data[c * self.ld + r]) };
                }
            }
        });
        // SAFETY: the ways wrote every entry 0..stored.
        unsafe { store.set_len(stored) };
        View {
            data: store,
            rows: self.rows,
            cols: self.cols,
            ld: self.rows,
        }
    }
}

/// Entries one way copies when compacting a view, at least.
pub(super) const COPY_PER_WAY: usize = 1 << 14;

/// Pairwise coprime moduli and derived constants for one product.
pub(super) struct Plan {
    pub(super) bits: u32,
    pub(super) p: Vec<f64>,
    pub(super) pinv: Vec<f64>,
    pub(super) primes: Vec<u64>,
    /// Inner-dimension chunk that keeps one per-prime `dgemm` exact.
    pub(super) k_chunk: usize,
}

impl Plan {
    /// Zero-allocation check matching [`Plan::new`] admission.
    pub(super) fn admits(k: usize, needed_bits: f64) -> bool {
        let bits = prime_bits(k);
        let table = primes(bits);
        let (mut have, mut count) = (0.0f64, 0usize);
        while have < needed_bits {
            if count == table.len() {
                return false;
            }
            have += (table[count] as f64).log2();
            count += 1;
        }
        true
    }

    pub(super) fn new(k: usize, needed_bits: f64) -> Option<Self> {
        let bits = prime_bits(k);
        Self::from_basis(bits, &primes(bits), needed_bits)
    }

    // The first modulus distinguishes the prime prefixes (one per width)
    // and the coprime composite prefix used only for row-panel SYRK.
    pub(super) fn basis_key(&self) -> u32 {
        self.primes.first().copied().unwrap_or_default() as u32
    }

    pub(super) fn from_basis(bits: u32, table: &[u64], needed_bits: f64) -> Option<Self> {
        let (mut have, mut count) = (0.0f64, 0usize);
        while have < needed_bits {
            if count == table.len() {
                return None;
            }
            have += (table[count] as f64).log2();
            count += 1;
        }
        Some(Self::from_moduli(bits, table[..count].to_vec()))
    }

    pub(super) fn count(&self) -> usize {
        self.primes.len()
    }

    /// The ordinary prime prefix used by the reusable operand cache.
    pub(super) fn with_count(bits: u32, count: usize) -> Self {
        Self::from_moduli(bits, primes(bits)[..count].to_vec())
    }

    fn from_moduli(bits: u32, primes: Vec<u64>) -> Self {
        let p: Vec<f64> = primes.iter().map(|&q| q as f64).collect();
        let pinv = p.iter().map(|q| 1.0 / q).collect();
        Self {
            bits,
            p,
            pinv,
            primes,
            k_chunk: 1usize << (53 + 2 - 2 * bits).min(40),
        }
    }
}

/// Primes per streamed group: small enough that one group's residues,
/// products and CRT update stay in a core's share of a 16 MB CCX L3.
pub(super) const STREAM_GROUP: usize = 16;

/// Total streamed operand bytes allowed per way per group. Caps the group
/// width so that very tall operands keep peak RSS near the streamed size
/// instead of multiplying it by `STREAM_GROUP` and the way count.
pub(super) const GROUP_SCRATCH_BYTES: usize = 8 << 20;

pub(super) fn stream_group_cap(entries: usize) -> usize {
    (GROUP_SCRATCH_BYTES / (entries.max(1) * 8)).clamp(1, STREAM_GROUP)
}

/// Entries per chunk panel.
pub(super) const PANEL: usize = 32;

/// An operand's exact integer image split into `width`-bit chunks, in panels
/// of [`PANEL`] entries stored chunk-major: chunk `j` of entry `r` is
/// `e[(r / PANEL)·PANEL·chunks + j·PANEL + r % PANEL]`. Residues of any prime
/// group follow from the panels and the weights `2^(width·j) mod p`
/// ([`panel_residues`]), so the chunk matrix is built once and reused by
/// every group.
pub(super) struct ChunkMatrix {
    pub(super) e: Vec<f64>,
    pub(super) chunks: usize,
    pub(super) width: u32,
    pub(super) len: usize,
}

/// Rows `r0..r1` of way `w` of `ways` over `len` rows, cut at whole panels.
pub(super) fn panel_rows(len: usize, ways: usize, w: usize) -> (usize, usize) {
    let panels = len.div_ceil(PANEL);
    let cut = |w: usize| (w * panels / ways * PANEL).min(len);
    (cut(w), cut(w + 1))
}

impl ChunkMatrix {
    pub(super) fn layout<const N: usize>(spread: i64, plan: &Plan) -> (usize, u32) {
        let int_bits = F::<N>::PRECISION_BITS as i64 + spread;
        let mut width = 30u32;
        let chunks = loop {
            let j = (int_bits as usize).div_ceil(width as usize);
            if (j as f64).log2() + width as f64 + (plan.bits - 1) as f64 <= EXACT_BITS - 0.5
                || width == 8
            {
                break j;
            }
            width -= 1;
        };
        (chunks, width)
    }

    pub(super) fn new<const N: usize>(
        len: usize,
        spread: i64,
        plan: &Plan,
        split: &Split<'_>,
    ) -> Self {
        let (chunks, width) = Self::layout::<N>(spread, plan);
        Self {
            e: take_zeroed(len.div_ceil(PANEL) * PANEL * chunks, split, false),
            chunks,
            width,
            len,
        }
    }

    pub(super) fn view(&self) -> ChunkView<'_> {
        self.rows(0, self.len)
    }
    /// Entries `r0..r1`, `r0` at a panel start: whole panels are contiguous.
    pub(super) fn rows(&self, r0: usize, r1: usize) -> ChunkView<'_> {
        debug_assert!(r0 % PANEL == 0 && r1 <= self.len);
        ChunkView {
            e: &self.e[r0 * self.chunks..r1.div_ceil(PANEL) * PANEL * self.chunks],
            len: r1 - r0,
            chunks: self.chunks,
            width: self.width,
        }
    }
}

/// Borrowed panel chunk view, optionally covering a row range.
#[derive(Clone, Copy)]
pub(super) struct ChunkView<'a> {
    pub(super) e: &'a [f64],
    pub(super) len: usize,
    pub(super) chunks: usize,
    pub(super) width: u32,
}

impl Drop for ChunkMatrix {
    fn drop(&mut self) {
        release_buffer(std::mem::take(&mut self.e));
    }
}

/// Rows encoded per way, at least; below this a split costs more than it saves.
pub(super) const MIN_ROWS_PER_WAY: usize = 256;

/// Precomputed `ceil(2^32 / w)` for `w in 1..=32`: exact division `(x * INV_WIDTH[w]) >> 32`
/// for all `0 <= x < 2^26`, avoiding two hardware `idiv` instructions per nonzero in `fill_chunk`.
const INV_WIDTH: [u64; 33] = {
    let mut t = [0u64; 33];
    let mut w = 1usize;
    while w <= 32 {
        t[w] = ((1u64 << 32) + (w as u64) - 1) / (w as u64);
        w += 1;
    }
    t
};

/// Chunks `0..chunks` of `value` into `row[j·PANEL]` (its panel column slot).
#[inline]
pub(super) fn fill_chunk<const N: usize>(value: &F<N>, row: &mut [f64], chunks: usize, lo: i64, width: u32) {
    let view = value.dyadic_view();
    let negative = match view.kind {
        DyadicKind::Finite { negative } => negative,
        _ => return,
    };
    let delta = view.exponent as i64 - F::<N>::PRECISION_BITS as i64 - lo;
    let limbs = value.exact_encode().2;
    let hi = delta + F::<N>::PRECISION_BITS as i64;
    let (j0, j1) = if delta >= 0 && hi < (1i64 << 26) && (width as usize) <= 32 {
        let inv = INV_WIDTH[width as usize];
        let j0 = ((delta as u64 * inv) >> 32) as usize;
        let j1 = (((hi as u64 + width as u64 - 1) * inv) >> 32) as usize;
        (j0, j1.min(chunks))
    } else {
        (
            (delta / width as i64) as usize,
            (hi as usize).div_ceil(width as usize).min(chunks),
        )
    };
    if j0 >= j1 {
        return;
    }
    let mut j = j0;
    // Only the first chunk can start below bit 0.
    if width as i64 * (j as i64) < delta {
        let v = bits_at(limbs, width as i64 * j as i64 - delta, width) as f64;
        row[j * PANEL] = if negative { -v } else { v };
        j += 1;
    }
    if j >= j1 {
        return;
    }
    // Read limbs directly without copying/zeroing a 264-byte stack buffer:
    // split `j..j1` into a branchless main loop where `li + 1 < n_limbs` is
    // statically guaranteed, plus the final 1–2 chunks near the top limb.
    let mask = (1u64 << width) - 1;
    let mut s = width as usize * j - delta as usize;
    let step = width as usize;
    assert!((j1 - 1) * PANEL < row.len());
    let row_ptr = row.as_mut_ptr();
    let limbs_ptr = limbs.as_ptr();
    let n_limbs = limbs.len();
    let safe_bits = n_limbs.saturating_sub(1) * 64;
    let j_fast = if s < safe_bits {
        (j + (safe_bits - s).div_ceil(step)).min(j1)
    } else {
        j
    };
    if negative {
        for j in j..j_fast {
            let li = s >> 6;
            let off = (s & 63) as u32;
            // SAFETY: `s < (n_limbs - 1) * 64` guarantees `li + 1 < n_limbs`.
            let x = unsafe {
                let lo = *limbs_ptr.add(li) as u128;
                let hi = *limbs_ptr.add(li + 1) as u128;
                (((lo | (hi << 64)) >> off) as u64) & mask
            };
            unsafe { *row_ptr.add(j * PANEL) = -(x as f64) };
            s += step;
        }
        for j in j_fast..j1 {
            let li = s >> 6;
            let off = (s & 63) as u32;
            let x = if li < n_limbs {
                // SAFETY: `li < n_limbs`.
                unsafe { (*limbs_ptr.add(li) >> off) & mask }
            } else {
                0
            };
            unsafe { *row_ptr.add(j * PANEL) = -(x as f64) };
            s += step;
        }
    } else {
        for j in j..j_fast {
            let li = s >> 6;
            let off = (s & 63) as u32;
            // SAFETY: `s < (n_limbs - 1) * 64` guarantees `li + 1 < n_limbs`.
            let x = unsafe {
                let lo = *limbs_ptr.add(li) as u128;
                let hi = *limbs_ptr.add(li + 1) as u128;
                (((lo | (hi << 64)) >> off) as u64) & mask
            };
            unsafe { *row_ptr.add(j * PANEL) = x as f64 };
            s += step;
        }
        for j in j_fast..j1 {
            let li = s >> 6;
            let off = (s & 63) as u32;
            let x = if li < n_limbs {
                // SAFETY: `li < n_limbs`.
                unsafe { (*limbs_ptr.add(li) >> off) & mask }
            } else {
                0
            };
            unsafe { *row_ptr.add(j * PANEL) = x as f64 };
            s += step;
        }
    }
}

/// Chunk slot of entry `r` (its chunk `j` is `j·PANEL` further).
#[inline]
pub(super) fn chunk_slot(r: usize, chunks: usize) -> usize {
    (r / PANEL) * PANEL * chunks + r % PANEL
}

/// Encoding origins of an operand: entry `r` of its view (stored row
/// `r % ld`, column `r / ld`) is encoded from bit `lo + row[r % ld] +
/// col[r / ld]`; an empty list adds nothing. A plain operand has one origin.
pub(super) struct Windows {
    pub(super) lo: i64,
    pub(super) row: Vec<i64>,
    pub(super) col: Vec<i64>,
    pub(super) ld: usize,
}

impl From<i64> for Windows {
    fn from(lo: i64) -> Self {
        Self {
            lo,
            row: Vec::new(),
            col: Vec::new(),
            ld: usize::MAX,
        }
    }
}

impl Windows {
    /// Origins of entries `r0, r0 + 1, …`.
    pub(super) fn from_entry(&self, r0: usize) -> impl Iterator<Item = i64> + '_ {
        let (mut r, mut c) = (r0 % self.ld, r0 / self.ld);
        std::iter::repeat_with(move || {
            let at = |v: &[i64], i: usize| v.get(i).copied().unwrap_or(0);
            let lo = self.lo + at(&self.row, r) + at(&self.col, c);
            r += 1;
            if r == self.ld {
                (r, c) = (0, c + 1);
            }
            lo
        })
    }
}

pub(super) fn chunk_matrix<const N: usize>(
    x: View<'_, N>,
    lo: impl Into<Windows>,
    spread: i64,
    plan: &Plan,
    split: &Split<'_>,
) -> ChunkMatrix {
    let (len, lo) = (x.len(), lo.into());
    let mut matrix = ChunkMatrix::new::<N>(len, spread, plan, split);
    let (chunks, width) = (matrix.chunks, matrix.width);
    // Rows are independent; a split call encodes whole panels over its ways.
    let fill = |r0: usize, panels: &mut [f64]| {
        let entries = r0..(r0 + panels.len() / chunks).min(len);
        for (r, lo) in entries.zip(lo.from_entry(r0)) {
            if x.stored(r) {
                fill_chunk(&x.data[r], &mut panels[chunk_slot(r - r0, chunks)..], chunks, lo, width);
            }
        }
    };
    let ways = split_ways(split).min(len / MIN_ROWS_PER_WAY).max(1);
    if ways <= 1 || chunks == 0 {
        fill(0, &mut matrix.e);
    } else {
        let per = len.div_ceil(PANEL).div_ceil(ways) * PANEL;
        ways_chunks(split, &mut matrix.e, per * chunks, |w, panels| {
            fill(w * per, panels)
        });
    }
    matrix
}

pub(super) fn weights(plan: &Plan, width: u32, chunks: usize) -> Arc<Vec<f64>> {
    static WEIGHTS: OnceLock<RwLock<HashMap<(u32, usize, u32, usize), Arc<Vec<f64>>>>> =
        OnceLock::new();
    let kp = plan.count();
    cached(&WEIGHTS, (plan.basis_key(), kp, width, chunks), || {
        let mut w = vec![0.0f64; chunks * kp];
        for (q, &p) in plan.primes.iter().enumerate() {
            let step = (1u64 << width) % p;
            let mut v = 1 % p;
            for j in 0..chunks {
                w[j + q * chunks] = symmetric(v, p);
                v = mulmod(v, step, p);
            }
        }
        w
    })
}

/// Symmetric residues of primes `q0..q1`, prime-major: `out[(q-q0)·len + e]`.
pub(super) fn group_residues(m: ChunkView<'_>, plan: &Plan, q0: usize, q1: usize, out: &mut Vec<f64>) {
    let w = weights(plan, m.width, m.chunks);
    group_residues_with_weights(m, plan, &w, q0, q1, out);
}

/// [`group_residues`] reusing a pre-fetched weight table across streamed groups.
pub(super) fn group_residues_with_weights(
    m: ChunkView<'_>,
    plan: &Plan,
    w: &[f64],
    q0: usize,
    q1: usize,
    out: &mut Vec<f64>,
) {
    // No clearing: the kernel writes every entry.
    ensure_scratch(out, m.len * (q1 - q0));
    let len = m.len;
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        #[target_feature(enable = "avx512f")]
        unsafe fn wide512_out(
            m: ChunkView<'_>,
            plan: &Plan,
            w: &[f64],
            q0: usize,
            q1: usize,
            out: &mut [f64],
            len: usize,
        ) {
            use std::arch::x86_64::_mm512_storeu_pd;
            let base = out.as_mut_ptr();
            unsafe {
                panel_residues_wide512(m, plan, w, q0, q1, |qi, r0, take, v| {
                    let dst = base.add(qi * len + r0);
                    if take == PANEL {
                        _mm512_storeu_pd(dst, v[0]);
                        _mm512_storeu_pd(dst.add(8), v[1]);
                        _mm512_storeu_pd(dst.add(16), v[2]);
                        _mm512_storeu_pd(dst.add(24), v[3]);
                    } else {
                        let mut tmp = [0.0f64; PANEL];
                        let tp = tmp.as_mut_ptr();
                        _mm512_storeu_pd(tp, v[0]);
                        _mm512_storeu_pd(tp.add(8), v[1]);
                        _mm512_storeu_pd(tp.add(16), v[2]);
                        _mm512_storeu_pd(tp.add(24), v[3]);
                        std::ptr::copy_nonoverlapping(tp, dst, take);
                    }
                });
            }
        }
        // SAFETY: CPU supports AVX-512F and `out` has length `len * (q1 - q0)`.
        unsafe { wide512_out(m, plan, w, q0, q1, out, len) };
        return;
    }
    panel_residues_with_weights(m, plan, w, q0, q1, |qi, r0, res| {
        out[qi * len + r0..][..res.len()].copy_from_slice(res)
    });
}

/// A bounded per-call palette avoids encoding repeated congruence coefficients.
/// The generic constructor retains the original exponent window and physical X span.
pub(super) enum CongruenceX {
    Dense(ChunkMatrix),
    Palette { chunks: ChunkMatrix, map: Vec<u8> },
}

impl CongruenceX {
    pub(super) fn new<const N: usize>(
        x: View<'_, N>,
        lo: i64,
        spread: i64,
        plan: &Plan,
        split: &Split<'_>,
    ) -> Self {
        let palette = || {
            // At most two panels, with at least fourfold value compression.
            let cap = 64.min(x.len() / 4);
            if cap == 0 {
                return None;
            }
            let mut ids = HashMap::with_capacity(cap);
            let mut values = Vec::with_capacity(cap);
            let mut map = Vec::with_capacity(x.len());
            for e in 0..x.len() {
                // Padding is zero even when its unused storage is non-finite.
                // Zero signs may also carry stale exponents and limbs.
                let key = if x.stored(e) && !x.data[e].is_zero() {
                    Some(x.data[e].exact_encode())
                } else {
                    None
                };
                let id = match ids.get(&key) {
                    Some(&id) => id,
                    None => {
                        if values.len() == cap {
                            return None;
                        }
                        let id = values.len() as u8;
                        values.push(if key.is_some() { x.data[e] } else { F::zero() });
                        ids.insert(key, id);
                        id
                    }
                };
                map.push(id);
            }
            let len = values.len();
            let view = View {
                data: &values,
                rows: len,
                cols: 1,
                ld: len,
            };
            Some(Self::Palette {
                chunks: chunk_matrix(view, lo, spread, plan, split),
                map,
            })
        };
        palette().unwrap_or_else(|| Self::Dense(chunk_matrix(x, lo, spread, plan, split)))
    }

    pub(super) fn residues(&self, plan: &Plan, q0: usize, q1: usize, out: &mut Vec<f64>) {
        match self {
            Self::Dense(chunks) => group_residues(chunks.view(), plan, q0, q1, out),
            Self::Palette { chunks, map } => {
                let mut compact = take_scratch(chunks.len * (q1 - q0));
                group_residues(chunks.view(), plan, q0, q1, &mut compact);
                ensure_scratch(out, map.len() * (q1 - q0));
                for (dest, source) in out
                    .chunks_exact_mut(map.len())
                    .zip(compact.chunks_exact(chunks.len))
                {
                    for (dest, &id) in dest.iter_mut().zip(map) {
                        *dest = source[id as usize];
                    }
                }
                release_buffer(compact);
            }
        }
    }
}

/// Whether the CPU runs AVX2. x86-64 builds target baseline SSE2; the hot
/// residue loops are exact integer arithmetic in binary64, so their AVX2
/// instances return the same bits.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn avx2() -> bool {
    crate::algebra::has_avx2()
}

/// Reduced residues of `m`'s entries for primes `q0..q1`: `sink(q - q0, r0,
/// residues)` once per prime and panel, for the panel's entries `r0..` (the
/// last panel may be short). Each residue is the exact integer dot of an
/// entry's chunks with the weights `2^(width·j) mod p` (every partial sum is
/// below 2^53, see [`ChunkMatrix::new`]), reduced once, so it does not depend
/// on the evaluation order. Panel columns stay in L1 across the primes, and
/// results come out entry-contiguous, with no packed copy or extra pass.
pub(super) fn panel_residues(
    m: ChunkView<'_>,
    plan: &Plan,
    q0: usize,
    q1: usize,
    sink: impl FnMut(usize, usize, &[f64]),
) {
    let w = weights(plan, m.width, m.chunks);
    panel_residues_with_weights(m, plan, &w, q0, q1, sink);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn panel_residues_wide512(
    m: ChunkView<'_>,
    plan: &Plan,
    w: &[f64],
    q0: usize,
    q1: usize,
    mut emit: impl FnMut(usize, usize, usize, [std::arch::x86_64::__m512d; 4]),
) {
    use std::arch::x86_64::{
        __m512d, _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
        _mm512_cmp_pd_mask, _mm512_fmadd_pd, _mm512_fnmadd_pd, _mm512_loadu_pd,
        _mm512_mask_add_pd, _mm512_mask_sub_pd, _mm512_mul_pd, _mm512_roundscale_pd,
        _mm512_set1_pd, _mm512_setzero_pd,
    };
    #[inline(always)]
    unsafe fn reduce_zmm(
        v: __m512d,
        vp: __m512d,
        vpinv: __m512d,
        vhalf: __m512d,
        vnhalf: __m512d,
    ) -> __m512d {
        let q = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm512_mul_pd(v, vpinv),
        );
        let r = _mm512_fnmadd_pd(q, vp, v);
        let gt = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(r, vhalf);
        let r = _mm512_mask_sub_pd(r, gt, r, vp);
        let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(r, vnhalf);
        _mm512_mask_add_pd(r, lt, r, vp)
    }
    let chunks = m.chunks;
    for (i, panel) in m.e.chunks_exact(PANEL * chunks).enumerate() {
        let r0 = i * PANEL;
        if r0 >= m.len {
            break;
        }
        let take = PANEL.min(m.len - r0);
        let (columns, _) = panel.as_chunks::<PANEL>();
        let mut q = q0;
        // Process 4 primes per column stream (16 ZMM accumulators, 4x fewer L1 loads).
        while q + 4 <= q1 {
            let mut a0 = [_mm512_setzero_pd(); 4];
            let mut a1 = [_mm512_setzero_pd(); 4];
            let mut a2 = [_mm512_setzero_pd(); 4];
            let mut a3 = [_mm512_setzero_pd(); 4];
            let w0 = &w[q * chunks..(q + 1) * chunks];
            let w1 = &w[(q + 1) * chunks..(q + 2) * chunks];
            let w2 = &w[(q + 2) * chunks..(q + 3) * chunks];
            let w3 = &w[(q + 3) * chunks..(q + 4) * chunks];
            for (j, column) in columns.iter().enumerate() {
                let ptr = column.as_ptr();
                // SAFETY: `column` has length `PANEL == 32 == 4 * 8`.
                let (c0, c1, c2, c3) = unsafe {
                    (
                        _mm512_loadu_pd(ptr),
                        _mm512_loadu_pd(ptr.add(8)),
                        _mm512_loadu_pd(ptr.add(16)),
                        _mm512_loadu_pd(ptr.add(24)),
                    )
                };
                let k0 = _mm512_set1_pd(w0[j]);
                a0[0] = _mm512_fmadd_pd(c0, k0, a0[0]);
                a0[1] = _mm512_fmadd_pd(c1, k0, a0[1]);
                a0[2] = _mm512_fmadd_pd(c2, k0, a0[2]);
                a0[3] = _mm512_fmadd_pd(c3, k0, a0[3]);
                let k1 = _mm512_set1_pd(w1[j]);
                a1[0] = _mm512_fmadd_pd(c0, k1, a1[0]);
                a1[1] = _mm512_fmadd_pd(c1, k1, a1[1]);
                a1[2] = _mm512_fmadd_pd(c2, k1, a1[2]);
                a1[3] = _mm512_fmadd_pd(c3, k1, a1[3]);
                let k2 = _mm512_set1_pd(w2[j]);
                a2[0] = _mm512_fmadd_pd(c0, k2, a2[0]);
                a2[1] = _mm512_fmadd_pd(c1, k2, a2[1]);
                a2[2] = _mm512_fmadd_pd(c2, k2, a2[2]);
                a2[3] = _mm512_fmadd_pd(c3, k2, a2[3]);
                let k3 = _mm512_set1_pd(w3[j]);
                a3[0] = _mm512_fmadd_pd(c0, k3, a3[0]);
                a3[1] = _mm512_fmadd_pd(c1, k3, a3[1]);
                a3[2] = _mm512_fmadd_pd(c2, k3, a3[2]);
                a3[3] = _mm512_fmadd_pd(c3, k3, a3[3]);
            }
            for (off, acc) in [a0, a1, a2, a3].iter().enumerate() {
                let qq = q + off;
                let p = plan.p[qq];
                let vp = _mm512_set1_pd(p);
                let vpinv = _mm512_set1_pd(plan.pinv[qq]);
                let vhalf = _mm512_set1_pd(0.5 * p);
                let vnhalf = _mm512_set1_pd(-0.5 * p);
                let reduced = unsafe {
                    [
                        reduce_zmm(acc[0], vp, vpinv, vhalf, vnhalf),
                        reduce_zmm(acc[1], vp, vpinv, vhalf, vnhalf),
                        reduce_zmm(acc[2], vp, vpinv, vhalf, vnhalf),
                        reduce_zmm(acc[3], vp, vpinv, vhalf, vnhalf),
                    ]
                };
                emit(qq - q0, r0, take, reduced);
            }
            q += 4;
        }
        while q < q1 {
            let mut a0 = [_mm512_setzero_pd(); 4];
            let w0 = &w[q * chunks..(q + 1) * chunks];
            for (j, column) in columns.iter().enumerate() {
                let ptr = column.as_ptr();
                let (c0, c1, c2, c3) = unsafe {
                    (
                        _mm512_loadu_pd(ptr),
                        _mm512_loadu_pd(ptr.add(8)),
                        _mm512_loadu_pd(ptr.add(16)),
                        _mm512_loadu_pd(ptr.add(24)),
                    )
                };
                let k0 = _mm512_set1_pd(w0[j]);
                a0[0] = _mm512_fmadd_pd(c0, k0, a0[0]);
                a0[1] = _mm512_fmadd_pd(c1, k0, a0[1]);
                a0[2] = _mm512_fmadd_pd(c2, k0, a0[2]);
                a0[3] = _mm512_fmadd_pd(c3, k0, a0[3]);
            }
            let p = plan.p[q];
            let vp = _mm512_set1_pd(p);
            let vpinv = _mm512_set1_pd(plan.pinv[q]);
            let vhalf = _mm512_set1_pd(0.5 * p);
            let vnhalf = _mm512_set1_pd(-0.5 * p);
            let reduced = unsafe {
                [
                    reduce_zmm(a0[0], vp, vpinv, vhalf, vnhalf),
                    reduce_zmm(a0[1], vp, vpinv, vhalf, vnhalf),
                    reduce_zmm(a0[2], vp, vpinv, vhalf, vnhalf),
                    reduce_zmm(a0[3], vp, vpinv, vhalf, vnhalf),
                ]
            };
            emit(q - q0, r0, take, reduced);
            q += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_residues_wide_avx2(
    m: ChunkView<'_>,
    plan: &Plan,
    w: &[f64],
    q0: usize,
    q1: usize,
    mut sink: impl FnMut(usize, usize, &[f64]),
) {
    use std::arch::x86_64::{
        __m256d, _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_pd, _mm256_blendv_pd, _mm256_cmp_pd,
        _mm256_fmadd_pd, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_round_pd,
        _mm256_set1_pd, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };
    #[inline(always)]
    unsafe fn reduce_ymm(
        v: __m256d,
        vp: __m256d,
        vpinv: __m256d,
        vhalf: __m256d,
        vnhalf: __m256d,
    ) -> __m256d {
        let q = _mm256_round_pd::<8>(_mm256_mul_pd(v, vpinv));
        let r = _mm256_fnmadd_pd(q, vp, v);
        let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(r, vhalf);
        let r = _mm256_blendv_pd(r, _mm256_sub_pd(r, vp), gt);
        let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(r, vnhalf);
        _mm256_blendv_pd(r, _mm256_add_pd(r, vp), lt)
    }
    let chunks = m.chunks;
    let mut res = [0.0f64; PANEL];
    let rptr = res.as_mut_ptr();
    for (i, panel) in m.e.chunks_exact(PANEL * chunks).enumerate() {
        let r0 = i * PANEL;
        if r0 >= m.len {
            break;
        }
        let take = PANEL.min(m.len - r0);
        let (columns, _) = panel.as_chunks::<PANEL>();
        // Process 2 primes per half-panel (16 entries = 4 YMMs × 2 primes = 8 YMM accumulators,
        // fitting comfortably in 16 YMM registers with zero spills and 2x fewer L1 loads).
        let mut q = q0;
        while q + 2 <= q1 {
            let w0 = &w[q * chunks..(q + 1) * chunks];
            let w1 = &w[(q + 1) * chunks..(q + 2) * chunks];
            let mut a0_lo = [_mm256_setzero_pd(); 4];
            let mut a1_lo = [_mm256_setzero_pd(); 4];
            for (j, column) in columns.iter().enumerate() {
                let ptr = column.as_ptr();
                let (c0, c1, c2, c3) = unsafe {
                    (
                        _mm256_loadu_pd(ptr),
                        _mm256_loadu_pd(ptr.add(4)),
                        _mm256_loadu_pd(ptr.add(8)),
                        _mm256_loadu_pd(ptr.add(12)),
                    )
                };
                let k0 = _mm256_set1_pd(w0[j]);
                a0_lo[0] = _mm256_fmadd_pd(c0, k0, a0_lo[0]);
                a0_lo[1] = _mm256_fmadd_pd(c1, k0, a0_lo[1]);
                a0_lo[2] = _mm256_fmadd_pd(c2, k0, a0_lo[2]);
                a0_lo[3] = _mm256_fmadd_pd(c3, k0, a0_lo[3]);
                let k1 = _mm256_set1_pd(w1[j]);
                a1_lo[0] = _mm256_fmadd_pd(c0, k1, a1_lo[0]);
                a1_lo[1] = _mm256_fmadd_pd(c1, k1, a1_lo[1]);
                a1_lo[2] = _mm256_fmadd_pd(c2, k1, a1_lo[2]);
                a1_lo[3] = _mm256_fmadd_pd(c3, k1, a1_lo[3]);
            }
            let mut a0_hi = [_mm256_setzero_pd(); 4];
            let mut a1_hi = [_mm256_setzero_pd(); 4];
            if take > 16 {
                for (j, column) in columns.iter().enumerate() {
                    let ptr = column.as_ptr();
                    let (c0, c1, c2, c3) = unsafe {
                        (
                            _mm256_loadu_pd(ptr.add(16)),
                            _mm256_loadu_pd(ptr.add(20)),
                            _mm256_loadu_pd(ptr.add(24)),
                            _mm256_loadu_pd(ptr.add(28)),
                        )
                    };
                    let k0 = _mm256_set1_pd(w0[j]);
                    a0_hi[0] = _mm256_fmadd_pd(c0, k0, a0_hi[0]);
                    a0_hi[1] = _mm256_fmadd_pd(c1, k0, a0_hi[1]);
                    a0_hi[2] = _mm256_fmadd_pd(c2, k0, a0_hi[2]);
                    a0_hi[3] = _mm256_fmadd_pd(c3, k0, a0_hi[3]);
                    let k1 = _mm256_set1_pd(w1[j]);
                    a1_hi[0] = _mm256_fmadd_pd(c0, k1, a1_hi[0]);
                    a1_hi[1] = _mm256_fmadd_pd(c1, k1, a1_hi[1]);
                    a1_hi[2] = _mm256_fmadd_pd(c2, k1, a1_hi[2]);
                    a1_hi[3] = _mm256_fmadd_pd(c3, k1, a1_hi[3]);
                }
            }
            for (off, (lo, hi)) in [(a0_lo, a0_hi), (a1_lo, a1_hi)].into_iter().enumerate() {
                let qq = q + off;
                let p = plan.p[qq];
                let vp = _mm256_set1_pd(p);
                let vpinv = _mm256_set1_pd(plan.pinv[qq]);
                let vhalf = _mm256_set1_pd(0.5 * p);
                let vnhalf = _mm256_set1_pd(-0.5 * p);
                unsafe {
                    for g in 0..4 {
                        _mm256_storeu_pd(
                            rptr.add(g * 4),
                            reduce_ymm(lo[g], vp, vpinv, vhalf, vnhalf),
                        );
                    }
                    if take > 16 {
                        for g in 0..4 {
                            _mm256_storeu_pd(
                                rptr.add(16 + g * 4),
                                reduce_ymm(hi[g], vp, vpinv, vhalf, vnhalf),
                            );
                        }
                    }
                }
                sink(qq - q0, r0, &res[..take]);
            }
            q += 2;
        }
        while q < q1 {
            let w0 = &w[q * chunks..(q + 1) * chunks];
            let mut acc = [_mm256_setzero_pd(); 8];
            for (j, column) in columns.iter().enumerate() {
                let ptr = column.as_ptr();
                let k0 = _mm256_set1_pd(w0[j]);
                unsafe {
                    for g in 0..8 {
                        acc[g] = _mm256_fmadd_pd(_mm256_loadu_pd(ptr.add(g * 4)), k0, acc[g]);
                    }
                }
            }
            let p = plan.p[q];
            let vp = _mm256_set1_pd(p);
            let vpinv = _mm256_set1_pd(plan.pinv[q]);
            let vhalf = _mm256_set1_pd(0.5 * p);
            let vnhalf = _mm256_set1_pd(-0.5 * p);
            unsafe {
                for g in 0..8 {
                    _mm256_storeu_pd(
                        rptr.add(g * 4),
                        reduce_ymm(acc[g], vp, vpinv, vhalf, vnhalf),
                    );
                }
            }
            sink(q - q0, r0, &res[..take]);
            q += 1;
        }
    }
}

pub(super) fn panel_residues_with_weights(
    m: ChunkView<'_>,
    plan: &Plan,
    w: &[f64],
    q0: usize,
    q1: usize,
    sink: impl FnMut(usize, usize, &[f64]),
) {
    #[inline(always)]
    fn body<const FMA: bool>(
        m: ChunkView<'_>,
        plan: &Plan,
        w: &[f64],
        q0: usize,
        q1: usize,
        mut sink: impl FnMut(usize, usize, &[f64]),
    ) {
        let chunks = m.chunks;
        for (i, panel) in m.e.chunks_exact(PANEL * chunks).enumerate() {
            let r0 = i * PANEL;
            if r0 >= m.len {
                break;
            }
            let take = PANEL.min(m.len - r0);
            let (columns, _) = panel.as_chunks::<PANEL>();
            for q in q0..q1 {
                let (p, pinv) = (plan.p[q], plan.pinv[q]);
                let mut acc = [0.0f64; PANEL];
                for (column, &wj) in columns.iter().zip(&w[q * chunks..(q + 1) * chunks]) {
                    for (a, &c) in acc.iter_mut().zip(column) {
                        if FMA {
                            *a = c.mul_add(wj, *a);
                        } else {
                            *a += c * wj;
                        }
                    }
                }
                // A separate result keeps `acc` out of memory on every target.
                let mut res = [0.0f64; PANEL];
                for (r, &a) in res.iter_mut().zip(&acc) {
                    *r = reduce_with_fma::<FMA>(a, p, pinv);
                }
                sink(q - q0, r0, &res[..take]);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        #[target_feature(enable = "avx512f")]
        unsafe fn wide512(
            m: ChunkView<'_>,
            plan: &Plan,
            w: &[f64],
            q0: usize,
            q1: usize,
            mut sink: impl FnMut(usize, usize, &[f64]),
        ) {
            use std::arch::x86_64::_mm512_storeu_pd;
            let mut res = [0.0f64; PANEL];
            unsafe {
                panel_residues_wide512(m, plan, w, q0, q1, |qi, r0, take, v| {
                    let rptr = res.as_mut_ptr();
                    _mm512_storeu_pd(rptr, v[0]);
                    _mm512_storeu_pd(rptr.add(8), v[1]);
                    _mm512_storeu_pd(rptr.add(16), v[2]);
                    _mm512_storeu_pd(rptr.add(24), v[3]);
                    sink(qi, r0, &res[..take]);
                });
            }
        }
        // SAFETY: the CPU supports AVX-512F.
        return unsafe { wide512(m, plan, w, q0, q1, sink) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: the CPU supports AVX2 and FMA.
        return unsafe { panel_residues_wide_avx2(m, plan, w, q0, q1, sink) };
    }
    body::<NATIVE_FMA>(m, plan, w, q0, q1, sink)
}

/// Residues of an operand that stays constant across many products (the
/// sampled basis for a whole solve, a scaling factor for an iteration),
/// stored as signed 24-bit integers or f32, both exact at their prime width.
/// General products match the exact-bit fingerprint, alignment and prime
/// width, re-encoding changed operands. Constant-A diagonal congruences skip
/// the operand scan; their owner must reset the cache when A changes.
/// Maximum number of distinct `(fingerprint, prime_width, alignment)` encodings kept per cache.
/// Prevents thrashing when the same operand is multiplied at oscillating prime widths
/// (e.g. ORE/MQM blocks alternating between 23-, 24-, and 25-bit prime plans).
const CACHE_MAX_SLOTS: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct ResidueCache {
    pub(super) entries: Arc<Mutex<Vec<Arc<CacheEntry>>>>,
    /// Single-flight build lock used for shared (cloned) caches. Callers
    /// carrying `Split::Pool(p)` enter `p.install` BEFORE acquiring this lock
    /// so the lock holder is always a worker inside the pool and runs
    /// `CachedResidues::from_view` in full work-stealing parallel without
    /// risking deadlock or serializing builds to 1 thread.
    pub(super) build_gate: Arc<Mutex<()>>,
}

#[derive(Debug)]
pub(super) struct CacheEntry {
    /// 256-bit cryptographic SHA-256 digest of `(rows, cols, N)` and every
    /// stored entry's exact `(kind, exponent, limbs[0..N])` representation.
    pub(super) fingerprint: [u8; 32],
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) n_limbs: usize,
    pub(super) bits: u32,
    pub(super) lo: i64,
    pub(super) spread: i64,
    pub(super) len: usize,
    pub(super) count: usize,
    pub(super) res: CachedResidues,
}

#[derive(Debug)]
pub(super) enum CachedResidues {
    /// Balanced residues for primes below 2^24 lie strictly inside ±2^23:
    /// their low 16 bits and signed high byte, kept apart so that storing
    /// and loading them vectorize.
    Narrow(Vec<u16>, Vec<i8>),
    Wide(Vec<f32>),
}

/// Raw destination of [`CachedResidues`] writers on disjoint entries.
#[derive(Clone, Copy)]
pub(super) enum Store {
    Narrow(*mut u16, *mut i8),
    Wide(*mut f32),
}
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

impl Store {
    /// Residues `values` to entries `at..`.
    ///
    /// SAFETY: the entries are allocated and written by this caller alone.
    #[inline(always)]
    unsafe fn put(self, at: usize, values: &[f64]) {
        #[cfg(target_arch = "x86_64")]
        if values.len() >= 8 {
            if crate::algebra::has_avx512f() {
                // SAFETY: CPU supports AVX-512F and caller guarantees `at..at + n` is writable.
                unsafe { self.put_avx512(at, values) };
                return;
            }
            if avx2() {
                // SAFETY: CPU supports AVX2 and caller guarantees `at..at + n` is writable.
                unsafe { self.put_avx2(at, values) };
                return;
            }
        }
        unsafe { self.put_scalar(at, values) };
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn put_avx2(self, at: usize, values: &[f64]) {
        use std::arch::x86_64::{
            __m128i, _mm_and_si128, _mm_packs_epi16, _mm_packs_epi32, _mm_packus_epi32,
            _mm_set1_epi32, _mm_srai_epi32, _mm_storel_epi64, _mm_storeu_ps, _mm_storeu_si128,
            _mm256_cvtpd_ps, _mm256_cvttpd_epi32, _mm256_loadu_pd,
        };
        let mut rem = values.len();
        let mut vp = values.as_ptr();
        match self {
            Store::Narrow(lo, hi) => {
                let mut lp = unsafe { lo.add(at) };
                let mut hp = unsafe { hi.add(at) };
                let mask16 = _mm_set1_epi32(0xFFFF);
                while rem >= 8 {
                    let i0 = _mm256_cvttpd_epi32(unsafe { _mm256_loadu_pd(vp) });
                    let i1 = _mm256_cvttpd_epi32(unsafe { _mm256_loadu_pd(vp.add(4)) });
                    // Low 16 bits packed unsigned: 8 × u16 = 128 bits.
                    let lo0 = _mm_and_si128(i0, mask16);
                    let lo1 = _mm_and_si128(i1, mask16);
                    let vlo = _mm_packus_epi32(lo0, lo1);
                    // High signed byte (bits 16..23): arithmetic shift right 16 -> signed i16 -> signed i8.
                    let hi0 = _mm_srai_epi32::<16>(i0);
                    let hi1 = _mm_srai_epi32::<16>(i1);
                    let vhi16 = _mm_packs_epi32(hi0, hi1);
                    let vhi = _mm_packs_epi16(vhi16, vhi16);
                    unsafe {
                        _mm_storeu_si128(lp as *mut __m128i, vlo);
                        _mm_storel_epi64(hp as *mut __m128i, vhi);
                        vp = vp.add(8);
                        lp = lp.add(8);
                        hp = hp.add(8);
                    }
                    rem -= 8;
                }
                while rem > 0 {
                    unsafe {
                        let v = *vp as i32;
                        lp.write(v as u16);
                        hp.write((v >> 16) as i8);
                        vp = vp.add(1);
                        lp = lp.add(1);
                        hp = hp.add(1);
                    }
                    rem -= 1;
                }
            }
            Store::Wide(w) => {
                let mut wp = unsafe { w.add(at) };
                while rem >= 4 {
                    let v0 = unsafe { _mm256_loadu_pd(vp) };
                    unsafe {
                        _mm_storeu_ps(wp, _mm256_cvtpd_ps(v0));
                        vp = vp.add(4);
                        wp = wp.add(4);
                    }
                    rem -= 4;
                }
                while rem > 0 {
                    unsafe {
                        wp.write(*vp as f32);
                        vp = vp.add(1);
                        wp = wp.add(1);
                    }
                    rem -= 1;
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn put_scalar(self, at: usize, values: &[f64]) {
        let n = values.len();
        match self {
            Store::Narrow(lo, hi) => {
                let (lo, hi) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(lo.add(at).cast::<MaybeUninit<u16>>(), n),
                        std::slice::from_raw_parts_mut(hi.add(at).cast::<MaybeUninit<i8>>(), n),
                    )
                };
                for ((lo, hi), &v) in lo.iter_mut().zip(hi).zip(values) {
                    let v = v as i32;
                    lo.write(v as u16);
                    hi.write((v >> 16) as i8);
                }
            }
            Store::Wide(w) => {
                let w = unsafe {
                    std::slice::from_raw_parts_mut(w.add(at).cast::<MaybeUninit<f32>>(), n)
                };
                for (w, &v) in w.iter_mut().zip(values) {
                    w.write(v as f32);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn put_avx512(self, at: usize, values: &[f64]) {
        use std::arch::x86_64::{
            __m128i, __m256i, _mm_storel_epi64, _mm_storeu_si128, _mm256_castsi256_si128,
            _mm256_storeu_ps, _mm256_storeu_si256, _mm512_castsi256_si512, _mm512_cvtepi32_epi16,
            _mm512_cvtepi32_epi8, _mm512_cvtpd_ps, _mm512_cvttpd_epi32, _mm512_inserti64x4,
            _mm512_loadu_pd, _mm512_srai_epi32,
        };
        let mut rem = values.len();
        let mut vp = values.as_ptr();
        match self {
            Store::Narrow(lo, hi) => {
                let mut lp = unsafe { lo.add(at) };
                let mut hp = unsafe { hi.add(at) };
                while rem >= 16 {
                    let v0 = unsafe { _mm512_loadu_pd(vp) };
                    let v1 = unsafe { _mm512_loadu_pd(vp.add(8)) };
                    let i0 = _mm512_cvttpd_epi32(v0);
                    let i1 = _mm512_cvttpd_epi32(v1);
                    let iv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(i0), i1);
                    let vlo = _mm512_cvtepi32_epi16(iv);
                    let vhi = _mm512_cvtepi32_epi8(_mm512_srai_epi32::<16>(iv));
                    unsafe {
                        _mm256_storeu_si256(lp as *mut __m256i, vlo);
                        _mm_storeu_si128(hp as *mut __m128i, vhi);
                        vp = vp.add(16);
                        lp = lp.add(16);
                        hp = hp.add(16);
                    }
                    rem -= 16;
                }
                if rem >= 8 {
                    let v0 = unsafe { _mm512_loadu_pd(vp) };
                    let i0 = _mm512_cvttpd_epi32(v0);
                    let iv = _mm512_castsi256_si512(i0);
                    let vlo = _mm512_cvtepi32_epi16(iv);
                    let vhi = _mm512_cvtepi32_epi8(_mm512_srai_epi32::<16>(iv));
                    unsafe {
                        _mm_storeu_si128(lp as *mut __m128i, _mm256_castsi256_si128(vlo));
                        _mm_storel_epi64(hp as *mut __m128i, vhi);
                        vp = vp.add(8);
                        lp = lp.add(8);
                        hp = hp.add(8);
                    }
                    rem -= 8;
                }
                while rem > 0 {
                    unsafe {
                        let v = *vp as i32;
                        lp.write(v as u16);
                        hp.write((v >> 16) as i8);
                        vp = vp.add(1);
                        lp = lp.add(1);
                        hp = hp.add(1);
                    }
                    rem -= 1;
                }
            }
            Store::Wide(w) => {
                let mut wp = unsafe { w.add(at) };
                while rem >= 8 {
                    let v0 = unsafe { _mm512_loadu_pd(vp) };
                    unsafe {
                        _mm256_storeu_ps(wp, _mm512_cvtpd_ps(v0));
                        vp = vp.add(8);
                        wp = wp.add(8);
                    }
                    rem -= 8;
                }
                while rem > 0 {
                    unsafe {
                        wp.write(*vp as f32);
                        vp = vp.add(1);
                        wp = wp.add(1);
                    }
                    rem -= 1;
                }
            }
        }
    }
}

impl CachedResidues {
    #[inline]
    fn alloc_cap(bits: u32, len: usize) -> usize {
        let unit = if bits <= 24 { 3usize } else { 4usize };
        let bytes = len.saturating_mul(unit);
        if bytes >= (32 << 20) && bytes <= LARGE_POOL_MAX_SINGLE_BYTES {
            let max_entries = LARGE_POOL_MAX_SINGLE_BYTES / unit;
            len.saturating_add(len / 8).min(max_entries)
        } else {
            len
        }
    }

    pub(super) fn with_capacity(bits: u32, len: usize) -> Self {
        let cap = Self::alloc_cap(bits, len);
        if bits <= 24 {
            Self::Narrow(Vec::with_capacity(cap), Vec::with_capacity(cap))
        } else {
            Self::Wide(Vec::with_capacity(cap))
        }
    }

    #[inline]
    pub(super) fn is_narrow(&self) -> bool {
        matches!(self, Self::Narrow(_, _))
    }

    #[inline]
    pub(super) fn capacity_entries(&self) -> usize {
        match self {
            Self::Narrow(lo, hi) => lo.capacity().min(hi.capacity()),
            Self::Wide(w) => w.capacity(),
        }
    }

    #[inline]
    pub(super) fn capacity_bytes(&self) -> usize {
        match self {
            Self::Narrow(lo, hi) => lo.capacity().saturating_mul(2).saturating_add(hi.capacity()),
            Self::Wide(w) => w.capacity().saturating_mul(4),
        }
    }

    #[inline]
    pub(super) fn clear_for_reuse(&mut self) {
        match self {
            Self::Narrow(lo, hi) => {
                lo.clear();
                hi.clear();
            }
            Self::Wide(w) => w.clear(),
        }
    }

    #[inline]
    pub(super) fn ensure_capacity(&mut self, len: usize) {
        self.clear_for_reuse();
        match self {
            Self::Narrow(lo, hi) => {
                let cap = Self::alloc_cap(24, len);
                if lo.capacity() < len {
                    *lo = Vec::with_capacity(cap);
                }
                if hi.capacity() < len {
                    *hi = Vec::with_capacity(cap);
                }
            }
            Self::Wide(w) => {
                let cap = Self::alloc_cap(25, len);
                if w.capacity() < len {
                    *w = Vec::with_capacity(cap);
                }
            }
        }
    }

    /// `len` residues of `bits`-bit primes (in `reusable` when given),
    /// written by `fill` through the raw store; `fill` writes every entry,
    /// so nothing is cleared first.
    pub(super) fn filled(bits: u32, len: usize, reusable: Option<Self>, fill: impl FnOnce(Store)) -> Self {
        let mut stored = match reusable {
            Some(mut s) if s.is_narrow() == (bits <= 24) => {
                s.ensure_capacity(len);
                s
            }
            _ => Self::with_capacity(bits, len),
        };
        fill(match &mut stored {
            Self::Narrow(lo, hi) => Store::Narrow(lo.as_mut_ptr(), hi.as_mut_ptr()),
            Self::Wide(w) => Store::Wide(w.as_mut_ptr()),
        });
        // SAFETY: `fill` wrote entries 0..len of the capacity.
        unsafe {
            match &mut stored {
                Self::Narrow(lo, hi) => (lo.set_len(len), hi.set_len(len)),
                Self::Wide(w) => (w.set_len(len), ()),
            };
        }
        stored
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Narrow(lo, _) => lo.len(),
            Self::Wide(w) => w.len(),
        }
    }

    /// Expand the packed upper triangle inside the final prime-major
    /// allocation. Walk primes and columns backwards, since each column
    /// moves to the right. Mirror only after that prime has been unpacked.
    pub(super) fn expand_symmetric_upper(&mut self, m: usize, count: usize) {
        fn expand<T: Copy + Default>(data: &mut Vec<T>, m: usize, count: usize) {
            let tri = m * (m + 1) / 2;
            let sq = m * m;
            debug_assert_eq!(data.len(), count * tri);
            data.resize(count * sq, T::default());
            for q in (0..count).rev() {
                let dst = q * sq;
                for j in (0..m).rev() {
                    let src = q * tri + j * (j + 1) / 2;
                    data.copy_within(src..src + j + 1, dst + j * m);
                }
                let square = &mut data[dst..dst + sq];
                for j in 0..m {
                    for i in 0..j {
                        square[j + i * m] = square[i + j * m];
                    }
                }
            }
        }
        match self {
            Self::Narrow(lo, hi) => {
                expand(lo, m, count);
                expand(hi, m, count);
            }
            Self::Wide(w) => expand(w, m, count),
        }
    }

    /// Every prime's residues of `x` (prime-major, each prime's entries in
    /// the view's layout; in `reusable` when given) over `split`'s ways by
    /// whole panels, a block of each way's entries at a time: the block's
    /// chunks stay in the core's cache, and no chunk matrix of the whole
    /// operand is written, read back and unmapped (BFSS L13 t5: 4 GB per
    /// leaf Y). Each residue is its entry's exact chunk sum reduced once,
    /// so blocks and ways do not change the store.
    pub(super) fn from_view<const N: usize>(
        x: View<'_, N>,
        lo: &Windows,
        spread: i64,
        plan: &Plan,
        primes: std::ops::Range<usize>,
        split: &Split<'_>,
        reusable: Option<Self>,
    ) -> Self {
        let len = x.len();
        let probe = ChunkMatrix::new::<N>(0, spread, plan, &Split::Serial);
        let (chunks, width) = (probe.chunks, probe.width);
        let w_table = weights(plan, width, chunks);
        // Keep each worker's chunk matrix within ~256 KiB (L2-resident) and
        // tile primes in groups of 16 to avoid dTLB/write-stream thrashing.
        let block = ((32768 / chunks.max(1)).clamp(PANEL, 64 * PANEL) / PANEL) * PANEL;
        let dense = x.ld == x.rows;
        Self::filled(plan.bits, len * primes.len(), reusable, |store| {
            let ways = split_ways(split).min(len / MIN_ROWS_PER_WAY).max(1);
            run_ways(split, ways, |w| {
                let (r0, r1) = panel_rows(len, ways, w);
                let mut m = ChunkMatrix::new::<N>(block.min(r1 - r0), spread, plan, &Split::Serial);
                for b0 in (r0..r1).step_by(block) {
                    let rows = block.min(r1 - b0);
                    if b0 > r0 {
                        m.e.fill(0.0);
                    }
                    if dense {
                        for (r, lo) in (b0..b0 + rows).zip(lo.from_entry(b0)) {
                            let slot = chunk_slot(r - b0, chunks);
                            fill_chunk(&x.data[r], &mut m.e[slot..], chunks, lo, width);
                        }
                    } else {
                        for (r, lo) in (b0..b0 + rows).zip(lo.from_entry(b0)) {
                            if x.stored(r) {
                                let slot = chunk_slot(r - b0, chunks);
                                fill_chunk(&x.data[r], &mut m.e[slot..], chunks, lo, width);
                            }
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    let used_avx512 = if crate::algebra::has_avx512f() {
                        #[target_feature(enable = "avx512f")]
                        unsafe fn wide512_store(
                            m: ChunkView<'_>,
                            plan: &Plan,
                            w_table: &[f64],
                            primes: std::ops::Range<usize>,
                            store: Store,
                            len: usize,
                            b0: usize,
                        ) {
                            use std::arch::x86_64::{
                                __m128i, __m256i, _mm_storeu_si128, _mm256_storeu_ps,
                                _mm256_storeu_si256, _mm512_castsi256_si512,
                                _mm512_cvtepi32_epi16, _mm512_cvtepi32_epi8, _mm512_cvtpd_ps,
                                _mm512_cvttpd_epi32, _mm512_inserti64x4, _mm512_srai_epi32,
                                _mm512_storeu_pd,
                            };
                            match store {
                                Store::Narrow(lo, hi) => {
                                    for q0 in (primes.start..primes.end).step_by(16) {
                                        let q1 = (q0 + 16).min(primes.end);
                                        let q_base = q0 - primes.start;
                                        unsafe {
                                            panel_residues_wide512(
                                                m,
                                                plan,
                                                w_table,
                                                q0,
                                                q1,
                                                |qi, r, take, v| {
                                                    let at = (q_base + qi) * len + b0 + r;
                                                    if take == PANEL {
                                                        let i0 = _mm512_cvttpd_epi32(v[0]);
                                                        let i1 = _mm512_cvttpd_epi32(v[1]);
                                                        let iv01 = _mm512_inserti64x4::<1>(
                                                            _mm512_castsi256_si512(i0),
                                                            i1,
                                                        );
                                                        let lp = lo.add(at);
                                                        let hp = hi.add(at);
                                                        _mm256_storeu_si256(
                                                            lp as *mut __m256i,
                                                            _mm512_cvtepi32_epi16(iv01),
                                                        );
                                                        _mm_storeu_si128(
                                                            hp as *mut __m128i,
                                                            _mm512_cvtepi32_epi8(
                                                                _mm512_srai_epi32::<16>(iv01),
                                                            ),
                                                        );
                                                        let i2 = _mm512_cvttpd_epi32(v[2]);
                                                        let i3 = _mm512_cvttpd_epi32(v[3]);
                                                        let iv23 = _mm512_inserti64x4::<1>(
                                                            _mm512_castsi256_si512(i2),
                                                            i3,
                                                        );
                                                        _mm256_storeu_si256(
                                                            lp.add(16) as *mut __m256i,
                                                            _mm512_cvtepi32_epi16(iv23),
                                                        );
                                                        _mm_storeu_si128(
                                                            hp.add(16) as *mut __m128i,
                                                            _mm512_cvtepi32_epi8(
                                                                _mm512_srai_epi32::<16>(iv23),
                                                            ),
                                                        );
                                                    } else {
                                                        let mut tmp = [0.0f64; PANEL];
                                                        let tp = tmp.as_mut_ptr();
                                                        _mm512_storeu_pd(tp, v[0]);
                                                        _mm512_storeu_pd(tp.add(8), v[1]);
                                                        _mm512_storeu_pd(tp.add(16), v[2]);
                                                        _mm512_storeu_pd(tp.add(24), v[3]);
                                                        store.put_avx512(at, &tmp[..take]);
                                                    }
                                                },
                                            );
                                        }
                                    }
                                }
                                Store::Wide(wptr) => {
                                    for q0 in (primes.start..primes.end).step_by(16) {
                                        let q1 = (q0 + 16).min(primes.end);
                                        let q_base = q0 - primes.start;
                                        unsafe {
                                            panel_residues_wide512(
                                                m,
                                                plan,
                                                w_table,
                                                q0,
                                                q1,
                                                |qi, r, take, v| {
                                                    let at = (q_base + qi) * len + b0 + r;
                                                    if take == PANEL {
                                                        let wp = wptr.add(at);
                                                        _mm256_storeu_ps(wp, _mm512_cvtpd_ps(v[0]));
                                                        _mm256_storeu_ps(
                                                            wp.add(8),
                                                            _mm512_cvtpd_ps(v[1]),
                                                        );
                                                        _mm256_storeu_ps(
                                                            wp.add(16),
                                                            _mm512_cvtpd_ps(v[2]),
                                                        );
                                                        _mm256_storeu_ps(
                                                            wp.add(24),
                                                            _mm512_cvtpd_ps(v[3]),
                                                        );
                                                    } else {
                                                        let mut tmp = [0.0f64; PANEL];
                                                        let tp = tmp.as_mut_ptr();
                                                        _mm512_storeu_pd(tp, v[0]);
                                                        _mm512_storeu_pd(tp.add(8), v[1]);
                                                        _mm512_storeu_pd(tp.add(16), v[2]);
                                                        _mm512_storeu_pd(tp.add(24), v[3]);
                                                        store.put_avx512(at, &tmp[..take]);
                                                    }
                                                },
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        // SAFETY: CPU supports AVX-512F and way w alone writes entries r0..r1 of every prime.
                        unsafe {
                            wide512_store(
                                m.rows(0, rows),
                                plan,
                                &w_table,
                                primes.clone(),
                                store,
                                len,
                                b0,
                            );
                        }
                        true
                    } else {
                        false
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let used_avx512 = false;
                    if !used_avx512 {
                        for q0 in (primes.start..primes.end).step_by(16) {
                            let q1 = (q0 + 16).min(primes.end);
                            let q_base = q0 - primes.start;
                            panel_residues_with_weights(
                                m.rows(0, rows),
                                plan,
                                &w_table,
                                q0,
                                q1,
                                |qi, r, res| {
                                    // SAFETY: way w alone writes entries r0..r1 of every prime.
                                    unsafe { store.put((q_base + qi) * len + b0 + r, res) }
                                },
                            );
                        }
                    }
                }
            });
        })
    }

    fn append(base: &Self, extra: Self) -> Self {
        match (base, extra) {
            (Self::Narrow(lo0, hi0), Self::Narrow(lo1, hi1)) => {
                let mut lo = Vec::with_capacity(lo0.len() + lo1.len());
                lo.extend_from_slice(lo0);
                lo.extend_from_slice(&lo1);
                let mut hi = Vec::with_capacity(hi0.len() + hi1.len());
                hi.extend_from_slice(hi0);
                hi.extend_from_slice(&hi1);
                Self::Narrow(lo, hi)
            }
            (Self::Wide(w0), Self::Wide(w1)) => {
                let mut w = Vec::with_capacity(w0.len() + w1.len());
                w.extend_from_slice(w0);
                w.extend_from_slice(&w1);
                Self::Wide(w)
            }
            _ => unreachable!("matching prime width uses identical CachedResidues variant"),
        }
    }

    pub(super) fn extend(&self, range: std::ops::Range<usize>, out: &mut Vec<f64>) {
        let (at, n) = (out.len(), range.len());
        out.reserve(n);
        self.decode(range.start, &mut out.spare_capacity_mut()[..n]);
        // SAFETY: `decode` writes all n reserved entries before they are exposed.
        unsafe {
            out.set_len(at + n);
        }
    }

    /// [`Self::decode`] into initialized storage.
    pub(super) fn decode_to(&self, start: usize, out: &mut [f64]) {
        // SAFETY: `decode` overwrites every entry with an initialized value.
        self.decode(start, unsafe { &mut *(out as *mut [f64] as *mut [MaybeUninit<f64>]) });
    }

    /// Stored residues `start..start + out.len()` into `out`.
    pub(super) fn decode(&self, start: usize, out: &mut [MaybeUninit<f64>]) {
        #[inline(always)]
        fn body(res: &CachedResidues, start: usize, out: &mut [MaybeUninit<f64>]) {
            let range = start..start + out.len();
            match res {
                CachedResidues::Narrow(lo, hi) => {
                    for ((o, &l), &h) in out.iter_mut().zip(&lo[range.clone()]).zip(&hi[range]) {
                        o.write(((h as i32) << 16 | l as i32) as f64);
                    }
                }
                CachedResidues::Wide(w) => {
                    for (o, &v) in out.iter_mut().zip(&w[range]) {
                        o.write(v as f64);
                    }
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if crate::algebra::has_avx512f() && avx2() {
            #[target_feature(enable = "avx512f,avx2")]
            unsafe fn wide512(res: &CachedResidues, start: usize, out: &mut [MaybeUninit<f64>]) {
                use std::arch::x86_64::{
                    __m128i, _mm_loadl_epi64, _mm_loadu_si128, _mm256_cvtepi8_epi32,
                    _mm256_cvtepu16_epi32, _mm256_loadu_ps, _mm256_or_si256, _mm256_slli_epi32,
                    _mm512_cvtepi32_pd, _mm512_cvtps_pd, _mm512_storeu_pd,
                };
                let len = out.len();
                let mut op = out.as_mut_ptr().cast::<f64>();
                let mut rem = len;
                match res {
                    CachedResidues::Narrow(lo, hi) => {
                        let lo_s = &lo[start..start + len];
                        let hi_s = &hi[start..start + len];
                        let mut lp = lo_s.as_ptr();
                        let mut hp = hi_s.as_ptr();
                        while rem >= 8 {
                            let vlo =
                                _mm256_cvtepu16_epi32(unsafe { _mm_loadu_si128(lp as *const __m128i) });
                            let vhi = _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                                _mm_loadl_epi64(hp as *const __m128i)
                            }));
                            let iv = _mm256_or_si256(vlo, vhi);
                            let fv = _mm512_cvtepi32_pd(iv);
                            unsafe { _mm512_storeu_pd(op, fv) };
                            lp = unsafe { lp.add(8) };
                            hp = unsafe { hp.add(8) };
                            op = unsafe { op.add(8) };
                            rem -= 8;
                        }
                        for i in 0..rem {
                            unsafe {
                                op.add(i).write((((*hp.add(i) as i32) << 16) | *lp.add(i) as i32) as f64);
                            }
                        }
                    }
                    CachedResidues::Wide(w) => {
                        let ws = &w[start..start + len];
                        let mut wp = ws.as_ptr();
                        while rem >= 8 {
                            let fv = _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(wp) });
                            unsafe { _mm512_storeu_pd(op, fv) };
                            wp = unsafe { wp.add(8) };
                            op = unsafe { op.add(8) };
                            rem -= 8;
                        }
                        for i in 0..rem {
                            unsafe {
                                op.add(i).write(*wp.add(i) as f64);
                            }
                        }
                    }
                }
            }
            // SAFETY: the CPU supports AVX-512F and AVX2.
            return unsafe { wide512(self, start, out) };
        }
        #[cfg(target_arch = "x86_64")]
        if avx2() {
            #[target_feature(enable = "avx2")]
            unsafe fn wide_avx2(res: &CachedResidues, start: usize, out: &mut [MaybeUninit<f64>]) {
                use std::arch::x86_64::{
                    __m128i, _mm_cvtepi8_epi32, _mm_cvtepu16_epi32, _mm_loadl_epi64,
                    _mm_loadu_ps, _mm_or_si128, _mm_slli_epi32, _mm256_cvtepi32_pd,
                    _mm256_cvtps_pd, _mm256_storeu_pd,
                };
                let len = out.len();
                let mut op = out.as_mut_ptr().cast::<f64>();
                let mut rem = len;
                match res {
                    CachedResidues::Narrow(lo, hi) => {
                        let lo_s = &lo[start..start + len];
                        let hi_s = &hi[start..start + len];
                        let mut lp = lo_s.as_ptr();
                        let mut hp = hi_s.as_ptr();
                        while rem >= 8 {
                            let vlo0 = _mm_cvtepu16_epi32(unsafe {
                                _mm_loadl_epi64(lp as *const __m128i)
                            });
                            let vlo1 = _mm_cvtepu16_epi32(unsafe {
                                _mm_loadl_epi64(lp.add(4) as *const __m128i)
                            });
                            let h8 = unsafe { _mm_loadl_epi64(hp as *const __m128i) };
                            let vhi0 = _mm_slli_epi32::<16>(_mm_cvtepi8_epi32(h8));
                            let h_hi = std::arch::x86_64::_mm_srli_si128::<4>(h8);
                            let vhi1 = _mm_slli_epi32::<16>(_mm_cvtepi8_epi32(h_hi));
                            let iv0 = _mm_or_si128(vlo0, vhi0);
                            let iv1 = _mm_or_si128(vlo1, vhi1);
                            unsafe {
                                _mm256_storeu_pd(op, _mm256_cvtepi32_pd(iv0));
                                _mm256_storeu_pd(op.add(4), _mm256_cvtepi32_pd(iv1));
                            }
                            lp = unsafe { lp.add(8) };
                            hp = unsafe { hp.add(8) };
                            op = unsafe { op.add(8) };
                            rem -= 8;
                        }
                        for i in 0..rem {
                            unsafe {
                                op.add(i)
                                    .write((((*hp.add(i) as i32) << 16) | *lp.add(i) as i32) as f64);
                            }
                        }
                    }
                    CachedResidues::Wide(w) => {
                        let ws = &w[start..start + len];
                        let mut wp = ws.as_ptr();
                        while rem >= 8 {
                            let fv0 = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(wp) });
                            let fv1 = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(wp.add(4)) });
                            unsafe {
                                _mm256_storeu_pd(op, fv0);
                                _mm256_storeu_pd(op.add(4), fv1);
                            }
                            wp = unsafe { wp.add(8) };
                            op = unsafe { op.add(8) };
                            rem -= 8;
                        }
                        for i in 0..rem {
                            unsafe {
                                op.add(i).write(*wp.add(i) as f64);
                            }
                        }
                    }
                }
            }
            // SAFETY: the CPU supports AVX2.
            return unsafe { wide_avx2(self, start, out) };
        }
        body(self, start, out)
    }
}

/// Spare primes encoded beyond the current plan, so later calls whose other
/// operand has a slightly wider exponent spread still hit the cache.
pub(super) const CACHE_SPARE_PRIMES: usize = 24;
pub(super) const CACHE_MAX_BITS: u32 = 25;

/// 256-bit cryptographic SHA-256 digest of every stored entry's exact
/// representation `(kind, exponent, limbs[0..N])`. Uses fixed 4096-entry
/// chunks (or per-column hashes when strided) so parallel and serial digests
/// match identically while eliminating multi-GB `exact_key` copies and double
/// hit scans.
pub(super) fn fingerprint<const N: usize>(x: View<'_, N>, split: &Split<'_>) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    const CHUNK: usize = 4096;

    #[inline]
    fn hash_slice<const N: usize>(slice: &[F<N>]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update((slice.len() as u64).to_le_bytes());
        let mut buf = [0u8; 4096];
        let mut pos = 0usize;
        let rec_bytes = 12 + N * 8;
        if rec_bytes <= buf.len() {
            for v in slice {
                if pos + rec_bytes > buf.len() {
                    h.update(&buf[..pos]);
                    pos = 0;
                }
                let (kind, exponent, limbs) = v.exact_encode();
                buf[pos..pos + 4].copy_from_slice(&kind.to_le_bytes());
                buf[pos + 4..pos + 12].copy_from_slice(&exponent.to_le_bytes());
                pos += 12;
                for &l in limbs.iter() {
                    buf[pos..pos + 8].copy_from_slice(&l.to_le_bytes());
                    pos += 8;
                }
            }
            if pos > 0 {
                h.update(&buf[..pos]);
            }
        } else {
            for v in slice {
                let (kind, exponent, limbs) = v.exact_encode();
                h.update(kind.to_le_bytes());
                h.update(exponent.to_le_bytes());
                for &l in limbs.iter() {
                    h.update(l.to_le_bytes());
                }
            }
        }
        h.finalize().into()
    }

    let mut top = Sha256::new();
    top.update((x.rows as u64).to_le_bytes());
    top.update((x.cols as u64).to_le_bytes());
    top.update((N as u64).to_le_bytes());
    top.update((x.len() as u64).to_le_bytes());

    let granted = split_ways(split);
    if x.ld == x.rows {
        let slice = &x.data[..x.len()];
        let nchunks = slice.len().div_ceil(CHUNK);
        let ways = granted.min(nchunks);
        if slice.len() >= 4 * CHUNK && ways > 1 {
            let mut digests = vec![[0u8; 32]; nchunks];
            let ptr = SendValues(digests.as_mut_ptr());
            run_ways(split, ways, |w| {
                let c0 = w * nchunks / ways;
                let c1 = (w + 1) * nchunks / ways;
                for ci in c0..c1 {
                    let s0 = ci * CHUNK;
                    let s1 = (s0 + CHUNK).min(slice.len());
                    let d = hash_slice(&slice[s0..s1]);
                    // SAFETY: each chunk index `ci` is written by exactly one way.
                    unsafe { *ptr.get().add(ci) = d };
                }
            });
            for d in &digests {
                top.update(d);
            }
        } else {
            for chunk in slice.chunks(CHUNK) {
                top.update(hash_slice(chunk));
            }
        }
    } else if x.cols >= 16 && x.rows * x.cols >= 4 * CHUNK && granted > 1 {
        let ways = granted.min(x.cols);
        let mut digests = vec![[0u8; 32]; x.cols];
        let ptr = SendValues(digests.as_mut_ptr());
        run_ways(split, ways, |w| {
            let c0 = w * x.cols / ways;
            let c1 = (w + 1) * x.cols / ways;
            for c in c0..c1 {
                let d = hash_slice(&x.data[c * x.ld..c * x.ld + x.rows]);
                // SAFETY: each column index `c` is written by exactly one way.
                unsafe { *ptr.get().add(c) = d };
            }
        });
        for d in &digests {
            top.update(d);
        }
    } else {
        for c in 0..x.cols {
            top.update(hash_slice(&x.data[c * x.ld..c * x.ld + x.rows]));
        }
    }
    top.finalize().into()
}

/// RAII guard returning transient [`CachedResidues`] storage to the large-GEMM
/// scratch pool on drop without requiring `Operand` itself to implement `Drop`.
pub(super) struct PooledResidues(CachedResidues);

impl std::ops::Deref for PooledResidues {
    type Target = CachedResidues;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for PooledResidues {
    fn drop(&mut self) {
        release_cached_residues(std::mem::replace(
            &mut self.0,
            CachedResidues::Wide(Vec::new()),
        ));
    }
}

/// Where one operand's per-group residues come from.
pub(super) enum Operand {
    Chunks(ChunkMatrix),
    /// Transient compressed residues (this call only): the per-way group
    /// refill copies scalars instead of re-running the chunk kernel, which
    /// keeps tall skinny operands cheap at small `stream_group_cap` widths.
    Packed(PooledResidues, usize),
    Cached(Arc<CacheEntry>),
}

/// Operands streaming at least this many residues go through the packed
/// store; below it the per-group chunk kernel is already cheap.
pub(super) const PACK_OPERAND_MIN: usize = 1 << 20;

/// Stored residues one product holds at once (dE3's 966-column root-front
/// products take 96 primes: 537 MB for both operands in one piece).
pub(super) const PACK_GROUP_BYTES: usize = 256 << 20;

/// Residues one way decodes, at least.
pub(super) const DECODE_PER_WAY: usize = 1 << 16;

pub(super) fn packed_operand<const N: usize>(
    x: View<'_, N>,
    lo: Windows,
    spread: i64,
    plan: &Plan,
    split: &Split<'_>,
) -> Operand {
    if plan.bits > CACHE_MAX_BITS || x.len().saturating_mul(plan.count()) < PACK_OPERAND_MIN {
        return Operand::Chunks(chunk_matrix(x, lo, spread, plan, split));
    }
    let reusable = take_cached_residues(plan.bits, x.len().saturating_mul(plan.count()));
    Operand::Packed(
        PooledResidues(CachedResidues::from_view(
            x,
            &lo,
            spread,
            plan,
            0..plan.count(),
            split,
            reusable,
        )),
        x.len(),
    )
}

impl Operand {
    /// The compact residue store (prime-major, each prime's entries in the
    /// operand view's layout) and its entries per prime; `None` for a chunk
    /// matrix, whose residues are computed per prime group.
    pub(super) fn stored(&self) -> Option<(&CachedResidues, usize)> {
        match self {
            Operand::Packed(res, len) => Some((&**res, *len)),
            Operand::Cached(c) => Some((&c.res, c.len)),
            Operand::Chunks(_) => None,
        }
    }

    /// [`Self::residues`] for a caller whose split ways are otherwise idle:
    /// stored residues decode over the ways, a chunk matrix's kernel runs by
    /// panel ranges (each residue is copied or computed alone, so the split
    /// never changes it).
    pub(super) fn residues_split(&self, plan: &Plan, q0: usize, q1: usize, out: &mut Vec<f64>, split: &Split<'_>) {
        let (res, len) = match self {
            Operand::Packed(res, len) => (Some(&**res), *len),
            Operand::Cached(c) => (Some(&c.res), c.len),
            Operand::Chunks(m) => (None, m.len),
        };
        let total = (q1 - q0) * len;
        let ways = split_ways(split).min(total / DECODE_PER_WAY).max(1);
        if ways <= 1 {
            return self.residues(plan, q0, q1, out);
        }
        ensure_scratch(out, total);
        out.clear();
        let base = SendValues(out.spare_capacity_mut().as_mut_ptr().cast::<f64>());
        run_ways(split, ways, |w| {
            if let Some(res) = res {
                let (a, b) = (w * total / ways, (w + 1) * total / ways);
                // SAFETY: way w alone writes entries a..b of the reserved capacity.
                res.decode(q0 * len + a, unsafe {
                    std::slice::from_raw_parts_mut(base.get().add(a).cast(), b - a)
                });
            } else if let Operand::Chunks(m) = self {
                let (r0, r1) = panel_rows(len, ways, w);
                panel_residues(m.rows(r0, r1), plan, q0, q1, |qi, r, res| {
                    // SAFETY: way w alone writes rows r0..r1 of every prime.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            res.as_ptr(),
                            base.get().add(qi * len + r0 + r),
                            res.len(),
                        )
                    };
                });
            }
        });
        // SAFETY: the ways wrote every entry 0..total.
        unsafe { out.set_len(total) };
    }

    pub(super) fn residues(&self, plan: &Plan, q0: usize, q1: usize, out: &mut Vec<f64>) {
        match self {
            Operand::Chunks(m) => group_residues(m.view(), plan, q0, q1, out),
            Operand::Packed(res, len) => {
                ensure_scratch(out, (q1 - q0) * len);
                out.clear();
                res.extend(q0 * len..q1 * len, out);
            }
            Operand::Cached(c) => {
                ensure_scratch(out, (q1 - q0) * c.len);
                out.clear();
                c.res.extend(q0 * c.len..q1 * c.len, out);
            }
        }
    }
}

impl ResidueCache {
    /// Release all cached residue encodings outside the mutex so large payload
    /// deallocations do not block the lock. Call only from exclusive workspace
    /// update sites when a dynamic operand (`V`, `Rinv`, `G`, `Ginv`) changes.
    pub(crate) fn clear(&self) {
        let dropped = std::mem::take(&mut *self.entries.lock().unwrap());
        drop(dropped);
    }

    /// True if `self` and `other` alias the same underlying cache storage.
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.entries, &other.entries)
    }

    /// Products with these inner dimensions use the same prime sequence, so
    /// one operand cache can serve both without alternating prime widths.
    pub(crate) fn same_prime_width(first: usize, second: usize) -> bool {
        prime_bits(first) == prime_bits(second)
    }

    /// Exponent range `(lo, lo + spread)` from the most recently cached entry, if any.
    /// Used by constant-A diagonal congruences to avoid re-scanning `A`.
    pub(super) fn latest_exponent_range(&self) -> Option<(i64, i64)> {
        let entries = self.entries.lock().unwrap();
        entries.last().map(|e| (e.lo, e.lo + e.spread))
    }

    /// Look up a cached constant-A encoding matching `(bits, >= count)` without
    /// fingerprinting, promoting the hit to MRU order.
    pub(super) fn lookup_by_plan(&self, bits: u32, count: usize) -> Option<Arc<CacheEntry>> {
        let mut entries = self.entries.lock().unwrap();
        let idx = entries
            .iter()
            .rposition(|c| c.bits == bits && c.count >= count)?;
        let hit = entries[idx].clone();
        if idx + 1 < entries.len() {
            let item = entries.remove(idx);
            entries.push(item);
        }
        Some(hit)
    }

    /// The operand's residues for `plan` (`lo`/`spread` are its alignment),
    /// from the cache when it matches, otherwise freshly encoded and stored.
    pub(super) fn operand<const N: usize>(
        &mut self,
        x: View<'_, N>,
        lo: i64,
        spread: i64,
        plan: &Plan,
        split: &Split<'_>,
    ) -> Operand {
        if plan.bits > CACHE_MAX_BITS {
            return Operand::Chunks(chunk_matrix(x, lo, spread, plan, split));
        }
        let timer = crate::receipt::profile_requested()
            .then(crate::receipt::start)
            .flatten();
        let fp = fingerprint(x, split);
        let lookup = |entries_mtx: &Mutex<Vec<Arc<CacheEntry>>>| -> Option<Arc<CacheEntry>> {
            let mut entries = entries_mtx.lock().unwrap();
            let idx = entries.iter().rposition(|c| {
                c.fingerprint == fp
                    && c.rows == x.rows
                    && c.cols == x.cols
                    && c.n_limbs == N
                    && c.bits == plan.bits
                    && c.lo == lo
                    && c.spread == spread
                    && c.len == x.len()
                    && c.count >= plan.count()
            })?;
            let hit = entries[idx].clone();
            if idx + 1 < entries.len() {
                let item = entries.remove(idx);
                entries.push(item);
            }
            Some(hit)
        };
        if let Some(cached) = lookup(&self.entries) {
            crate::receipt::finish("rns.cache.hit", timer);
            return Operand::Cached(cached);
        }
        // Exclusive (`strong_count == 1`) caches cannot race and build directly
        // with `split`. Shared (cloned) caches serialize misses under
        // `build_gate`, entering `Split::Pool(p)` BEFORE locking so the holder
        // is always a worker inside `p` and encodes in full work-stealing
        // parallel (`Split::Ways`) without risking pool-entry deadlock.
        let is_shared = Arc::strong_count(&self.entries) > 1;
        if is_shared {
            if let Split::Pool(p) = *split {
                let ways = p.current_num_threads();
                return p.install(|| {
                    let inner = if ways > 1 { Split::Ways(ways) } else { Split::Serial };
                    self.operand_build_miss(x, lo, spread, plan, &inner, fp, true, timer)
                });
            }
        }
        self.operand_build_miss(x, lo, spread, plan, split, fp, is_shared, timer)
    }

    #[allow(clippy::too_many_arguments)]
    fn operand_build_miss<const N: usize>(
        &self,
        x: View<'_, N>,
        lo: i64,
        spread: i64,
        plan: &Plan,
        build_split: &Split<'_>,
        fp: [u8; 32],
        is_shared: bool,
        timer: Option<std::time::Instant>,
    ) -> Operand {
        let _build_guard = is_shared.then(|| self.build_gate.lock().unwrap());
        if is_shared {
            let mut entries = self.entries.lock().unwrap();
            if let Some(idx) = entries.iter().rposition(|c| {
                c.fingerprint == fp
                    && c.rows == x.rows
                    && c.cols == x.cols
                    && c.n_limbs == N
                    && c.bits == plan.bits
                    && c.lo == lo
                    && c.spread == spread
                    && c.len == x.len()
                    && c.count >= plan.count()
            }) {
                let hit = entries[idx].clone();
                if idx + 1 < entries.len() {
                    let item = entries.remove(idx);
                    entries.push(item);
                }
                drop(entries);
                crate::receipt::finish("rns.cache.hit", timer);
                return Operand::Cached(hit);
            }
        }
        // Only consider genuinely narrower entries (`count < plan.count()`) for
        // incremental prime extension so a smaller request can never displace a
        // larger encoding.
        let (stale, matched_ext) = {
            let mut entries = self.entries.lock().unwrap();
            if let Some(ext_idx) = entries.iter().rposition(|c| {
                c.fingerprint == fp
                    && c.rows == x.rows
                    && c.cols == x.cols
                    && c.n_limbs == N
                    && c.bits == plan.bits
                    && c.lo == lo
                    && c.spread == spread
                    && c.len == x.len()
                    && c.count > 0
                    && c.count < plan.count()
            }) {
                (Some(entries.remove(ext_idx)), true)
            } else if entries.len() >= CACHE_MAX_SLOTS {
                (Some(entries.remove(0)), false)
            } else {
                (None, false)
            }
        };
        let count = (plan.count() + CACHE_SPARE_PRIMES).min(primes(plan.bits).len());
        let wide = Plan::with_count(plan.bits, count);
        // Incremental prime extension: when only the prime count grew on the
        // exact same operand, preserve already-encoded primes `0..c.count` and
        // encode only `c.count..count`.
        let extendable = if matched_ext {
            stale.as_ref().filter(|c| c.count < count && c.count > 0)
        } else {
            None
        };
        let res = if let Some(prev) = extendable {
            let extra = CachedResidues::from_view(
                x,
                &lo.into(),
                spread,
                &wide,
                prev.count..count,
                build_split,
                None,
            );
            CachedResidues::append(&prev.res, extra)
        } else {
            // Reuse only a sole-owned, equal-sized payload: the encoder overwrites
            // every residue. Release other invalid storage before encoding,
            // outside the lock; active products retain their own Arc.
            let reusable = stale
                .and_then(|entry| Arc::try_unwrap(entry).ok())
                .map(|entry| entry.res)
                .filter(|res| {
                    matches!(res, CachedResidues::Narrow(..)) == (plan.bits <= 24)
                        && res.len() == x.len() * count
                });
            CachedResidues::from_view(
                x,
                &lo.into(),
                spread,
                &wide,
                0..count,
                build_split,
                reusable,
            )
        };
        let entry = Arc::new(CacheEntry {
            fingerprint: fp,
            rows: x.rows,
            cols: x.cols,
            n_limbs: N,
            bits: plan.bits,
            lo,
            spread,
            len: x.len(),
            count,
            res,
        });
        let mut dropped_entry: Option<Arc<CacheEntry>> = None;
        let chosen = {
            let mut entries = self.entries.lock().unwrap();
            if let Some(idx) = entries.iter().rposition(|c| {
                c.fingerprint == entry.fingerprint
                    && c.bits == entry.bits
                    && c.lo == entry.lo
                    && c.spread == entry.spread
                    && c.len == entry.len
                    && c.rows == entry.rows
                    && c.cols == entry.cols
                    && c.n_limbs == entry.n_limbs
            }) {
                if entries[idx].count >= entry.count {
                    let existing = entries.remove(idx);
                    entries.push(existing.clone());
                    dropped_entry = Some(entry);
                    existing
                } else {
                    dropped_entry = Some(entries.remove(idx));
                    entries.push(entry.clone());
                    entry
                }
            } else {
                if entries.len() >= CACHE_MAX_SLOTS {
                    dropped_entry = Some(entries.remove(0));
                }
                entries.push(entry.clone());
                entry
            }
        };
        drop(dropped_entry);
        crate::receipt::finish("rns.cache.rebuild", timer);
        if crate::receipt::profile_requested() {
            eprintln!(
                "RNS_CACHE_REBUILD rows={} cols={} primes={count} ways={}",
                x.rows,
                x.cols,
                split_ways(build_split),
            );
        }
        Operand::Cached(chosen)
    }
}

#[cfg(test)]
mod multi_slot_cache_tests {
    use super::*;

    #[test]
    fn residue_cache_retains_multiple_prime_widths_without_eviction() {
        let data: Vec<F<4>> = (0..64)
            .map(|i| F::<4>::from_f64(1.0 + (i as f64) * 0.125).unwrap())
            .collect();
        let view = View {
            data: &data,
            rows: 8,
            cols: 8,
            ld: 8,
        };
        let (lo, hi) = view.exponent_range().unwrap();
        let spread = hi - lo;
        let plan23 = Plan::with_count(23, 12);
        let plan24 = Plan::with_count(24, 12);
        let plan25 = Plan::with_count(25, 12);
        let mut cache = ResidueCache::default();

        let _ = cache.operand(view, lo, spread, &plan23, &Split::Serial);
        let _ = cache.operand(view, lo, spread, &plan24, &Split::Serial);
        let _ = cache.operand(view, lo, spread, &plan25, &Split::Serial);
        assert_eq!(cache.entries.lock().unwrap().len(), 3);

        // Alternating widths must hit existing slots without adding or rebuilding.
        for plan in [&plan23, &plan24, &plan25, &plan23, &plan24] {
            let Operand::Cached(entry) = cache.operand(view, lo, spread, plan, &Split::Serial)
            else {
                panic!("expected cached operand");
            };
            assert_eq!(entry.bits, plan.bits);
            assert!(entry.count >= plan.count());
        }
        assert_eq!(cache.entries.lock().unwrap().len(), 3);
    }
}
