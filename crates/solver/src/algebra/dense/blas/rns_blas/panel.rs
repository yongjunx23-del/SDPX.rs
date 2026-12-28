//! Panel-cached exact RNS matrix-vector products for blocked Householder
//! reductions (symmetric tridiagonalization and bidiagonalization).
//!
//! During a blocked panel of width `NB` (typically 24–32), the trailing matrix
//! block `A_raw` is read `NB` to `2*NB` times by matrix-vector products
//! `A_sub * v` and `A_sub^T * v` without being modified. Encoding `A_raw` into
//! [`CachedResidues`] once per panel turns those `O(NB * m * n)` MPFR exact
//! dots into AVX-512F `f64` GEMVs over the prime residues plus a single CRT
//! reconstruction of the length-`m` output vector — bit-for-bit identical to
//! [`MpFloat::dot_slices`].

use super::*;

pub(crate) struct PanelResidues {
    rows: usize,
    cols: usize,
    ld: usize,
    prime_stride: usize,
    lo_a: i64,
    db_budget: i64,
    plan: Plan,
    residues: CachedResidues,
    v_res: Vec<f64>,
    y_acc: Vec<f64>,
    prod: Vec<i32>,
}

/// Choose parallel prime-level work splitting when running inside an active
/// inner-parallel Rayon worker pool.
fn panel_split(work: u128) -> Split<'static> {
    if rayon::current_thread_index().is_some() {
        let ways = sdpx_arithmetic::inner_parallel::tasks(work, usize::MAX);
        if ways > 1 {
            return Split::Ways(ways);
        }
    }
    Split::Serial
}

impl PanelResidues {
    /// Pre-encode `a` (`rows × cols`, column-major, leading dimension `lda`)
    /// into RNS residues with headroom for input vectors whose exponent spread
    /// is at most `db_budget` bits. Returns `None` if `a` is non-finite, zero,
    /// exceeds `MAX_SPREAD`, or does not fit the cached prime width.
    pub(crate) fn new<const N: usize>(
        a: &[F<N>],
        rows: usize,
        cols: usize,
        lda: usize,
        db_budget: i64,
    ) -> Option<Self> {
        if rows == 0 || cols == 0 {
            return None;
        }
        let split = panel_split((rows * cols) as u128 * (N as u128) * 16);
        let av_raw = View {
            data: a,
            rows,
            cols,
            ld: lda,
        };
        let mut store_a = Vec::new();
        let av = av_raw.compact(&mut store_a, &split);
        Self::encode(av, rows, cols, db_budget, false, &split)
    }

    /// Symmetric specialization of [`Self::new`] for an `m × m` symmetric
    /// matrix `a` (leading dimension `lda`, upper triangle read): encodes only
    /// the `m * (m + 1) / 2` upper-triangle entries into RNS residues and
    /// mirrors the compact prime residues into the full `m × m` store, halving
    /// chunk extraction and prime-projection work.
    pub(crate) fn new_symmetric<const N: usize>(
        a: &[F<N>],
        m: usize,
        lda: usize,
        db_budget: i64,
    ) -> Option<Self> {
        if m == 0 {
            return None;
        }
        debug_assert!(lda >= m);
        let split = panel_split((m * m / 2) as u128 * (N as u128) * 16);
        let tri = m * (m + 1) / 2;
        let mut store_tri = Vec::with_capacity(tri);
        for j in 0..m {
            store_tri.extend_from_slice(&a[j * lda..j * lda + j + 1]);
        }
        let av_tri = View {
            data: &store_tri,
            rows: tri,
            cols: 1,
            ld: tri,
        };
        Self::encode(av_tri, m, m, db_budget, true, &split)
    }

    fn encode<const N: usize>(
        av: View<'_, N>,
        rows: usize,
        cols: usize,
        db_budget: i64,
        symmetric: bool,
        split: &Split<'_>,
    ) -> Option<Self> {
        let (lo_a, hi_a) = av.exponent_range()?;
        if lo_a == i64::MAX {
            return None;
        }
        let da = hi_a - lo_a;
        if da > MAX_SPREAD {
            return None;
        }
        let k_max = rows.max(cols);
        let p_bits = F::<N>::PRECISION_BITS as f64;
        let needed = 2.0 * p_bits + (da + db_budget) as f64 + (k_max.max(1) as f64).log2() + 3.0;
        let plan = Plan::new(k_max, needed)?;
        if k_max > plan.k_chunk || plan.bits > CACHE_MAX_BITS {
            return None;
        }
        let count = plan.count();
        let (ld, prime_stride) = if symmetric {
            (rows, rows * cols)
        } else {
            (av.ld, av.len())
        };
        let storage =
            symmetric.then(|| CachedResidues::with_capacity(plan.bits, count * prime_stride));
        let mut residues = CachedResidues::from_view(
            av,
            &lo_a.into(),
            da,
            &plan,
            0..count,
            split,
            storage,
        );
        if symmetric {
            residues.expand_symmetric_upper(rows, count);
        }
        Some(Self {
            rows,
            cols,
            ld,
            prime_stride,
            lo_a,
            db_budget,
            plan,
            residues,
            v_res: Vec::new(),
            y_acc: Vec::new(),
            prod: Vec::new(),
        })
    }

    /// Encode `v` into `self.v_res` (`count × v.len()`).
    /// Returns `Ok(None)` if `v` is identically zero, `Ok(Some(lo_v))` on
    /// success, or `Err(())` if `v` is non-finite or its exponent spread
    /// exceeds `self.db_budget` (caller should fall back to exact dots).
    fn encode_vec<const N: usize>(&mut self, v: &[F<N>]) -> Result<Option<i64>, ()> {
        let k = v.len();
        let vv = View {
            data: v,
            rows: k,
            cols: 1,
            ld: k,
        };
        let Some((lo_v, hi_v)) = vv.exponent_range() else {
            return Err(());
        };
        if lo_v == i64::MAX {
            return Ok(None);
        }
        let dv = hi_v - lo_v;
        if dv > self.db_budget {
            return Err(());
        }
        let count = self.plan.count();
        let mut cm = ChunkMatrix::new::<N>(k, dv, &self.plan, &Split::Serial);
        for (r, val) in v.iter().enumerate() {
            let slot = chunk_slot(r, cm.chunks);
            fill_chunk(val, &mut cm.e[slot..], cm.chunks, lo_v, cm.width);
        }
        let w_table = weights(&self.plan, cm.width, cm.chunks);
        group_residues_with_weights(cm.view(), &self.plan, &w_table, 0, count, &mut self.v_res);
        Ok(Some(lo_v))
    }

    /// Exact `out[0..r1-r0] = A[r0..r1, c0..c1] * v[0..c1-c0]`, rounded once
    /// nearest-even. Returns `false` (leaving `out` untouched) when `v`
    /// exceeds the pre-encoded spread budget or is non-finite.
    pub(crate) fn matvec_sub<const N: usize>(
        &mut self,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        v: &[F<N>],
        out: &mut [F<N>],
    ) -> bool {
        let m_sub = r1 - r0;
        let k_sub = c1 - c0;
        debug_assert!(r1 <= self.rows && c1 <= self.cols);
        debug_assert_eq!(v.len(), k_sub);
        debug_assert_eq!(out.len(), m_sub);
        if m_sub == 0 {
            return true;
        }
        if k_sub == 0 {
            out.fill(F::zero());
            return true;
        }
        let lo_v = match self.encode_vec(v) {
            Ok(Some(lo)) => lo,
            Ok(None) => {
                out.fill(F::zero());
                return true;
            }
            Err(()) => return false,
        };
        let count = self.plan.count();
        let stride = self.prime_stride;
        let split = panel_split((count * m_sub * k_sub) as u128 * 2);
        self.prod.resize(count * m_sub, 0);
        if matches!(split, Split::Ways(w) if w > 1) && count >= 4 && m_sub * k_sub >= 1024 {
            use rayon::prelude::*;
            let res = &self.residues;
            let v_res = &self.v_res;
            let plan = &self.plan;
            let ld = self.ld;
            self.prod[..count * m_sub]
                .par_chunks_mut(m_sub)
                .enumerate()
                .for_each(|(q, pq)| {
                    crate::algebra::scratch::with_scratch(|y_acc: &mut Vec<f64>| {
                        y_acc.resize(m_sub, 0.0);
                        let prime_base = q * stride;
                        let v_q = &v_res[q * k_sub..(q + 1) * k_sub];
                        gemv_n_prime(
                            res,
                            prime_base,
                            ld,
                            r0,
                            m_sub,
                            c0,
                            k_sub,
                            v_q,
                            &mut y_acc[..m_sub],
                        );
                        reduce_to_i32(pq, &y_acc[..m_sub], plan.p[q], plan.pinv[q], true);
                    });
                });
        } else {
            self.y_acc.resize(m_sub, 0.0);
            for q in 0..count {
                let prime_base = q * stride;
                let v_q = &self.v_res[q * k_sub..(q + 1) * k_sub];
                gemv_n_prime(
                    &self.residues,
                    prime_base,
                    self.ld,
                    r0,
                    m_sub,
                    c0,
                    k_sub,
                    v_q,
                    &mut self.y_acc[..m_sub],
                );
                reduce_to_i32(
                    &mut self.prod[q * m_sub..(q + 1) * m_sub],
                    &self.y_acc[..m_sub],
                    self.plan.p[q],
                    self.plan.pinv[q],
                    true,
                );
            }
        }
        let optr = SendValues(out.as_mut_ptr());
        let write = |i: usize, val: F<N>| {
            // SAFETY: every output index `0..m_sub` is written exactly once.
            unsafe { *optr.get().add(i) = val };
        };
        crt_tiled_split(
            &self.plan,
            &self.prod[..count * m_sub],
            m_sub,
            &[],
            m_sub,
            self.lo_a + lo_v,
            &split,
            &write,
        )
    }

    /// Exact `out[0..c1-c0] = A[r0..r1, c0..c1]^T * v[0..r1-r0]`, rounded once
    /// nearest-even. Returns `false` (leaving `out` untouched) when `v`
    /// exceeds the pre-encoded spread budget or is non-finite.
    pub(crate) fn matvec_t_sub<const N: usize>(
        &mut self,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        v: &[F<N>],
        out: &mut [F<N>],
    ) -> bool {
        let k_sub = r1 - r0;
        let n_sub = c1 - c0;
        debug_assert!(r1 <= self.rows && c1 <= self.cols);
        debug_assert_eq!(v.len(), k_sub);
        debug_assert_eq!(out.len(), n_sub);
        if n_sub == 0 {
            return true;
        }
        if k_sub == 0 {
            out.fill(F::zero());
            return true;
        }
        let lo_v = match self.encode_vec(v) {
            Ok(Some(lo)) => lo,
            Ok(None) => {
                out.fill(F::zero());
                return true;
            }
            Err(()) => return false,
        };
        let count = self.plan.count();
        let stride = self.prime_stride;
        let split = panel_split((count * n_sub * k_sub) as u128 * 2);
        self.prod.resize(count * n_sub, 0);
        if matches!(split, Split::Ways(w) if w > 1) && count >= 4 && n_sub * k_sub >= 1024 {
            use rayon::prelude::*;
            let res = &self.residues;
            let v_res = &self.v_res;
            let plan = &self.plan;
            let ld = self.ld;
            self.prod[..count * n_sub]
                .par_chunks_mut(n_sub)
                .enumerate()
                .for_each(|(q, pq)| {
                    crate::algebra::scratch::with_scratch(|y_acc: &mut Vec<f64>| {
                        y_acc.resize(n_sub, 0.0);
                        let prime_base = q * stride;
                        let v_q = &v_res[q * k_sub..(q + 1) * k_sub];
                        gemv_t_prime(
                            res,
                            prime_base,
                            ld,
                            r0,
                            k_sub,
                            c0,
                            n_sub,
                            v_q,
                            &mut y_acc[..n_sub],
                        );
                        reduce_to_i32(pq, &y_acc[..n_sub], plan.p[q], plan.pinv[q], true);
                    });
                });
        } else {
            self.y_acc.resize(n_sub, 0.0);
            for q in 0..count {
                let prime_base = q * stride;
                let v_q = &self.v_res[q * k_sub..(q + 1) * k_sub];
                gemv_t_prime(
                    &self.residues,
                    prime_base,
                    self.ld,
                    r0,
                    k_sub,
                    c0,
                    n_sub,
                    v_q,
                    &mut self.y_acc[..n_sub],
                );
                reduce_to_i32(
                    &mut self.prod[q * n_sub..(q + 1) * n_sub],
                    &self.y_acc[..n_sub],
                    self.plan.p[q],
                    self.plan.pinv[q],
                    true,
                );
            }
        }
        let optr = SendValues(out.as_mut_ptr());
        let write = |i: usize, val: F<N>| {
            // SAFETY: every output index `0..n_sub` is written exactly once.
            unsafe { *optr.get().add(i) = val };
        };
        crt_tiled_split(
            &self.plan,
            &self.prod[..count * n_sub],
            n_sub,
            &[],
            n_sub,
            self.lo_a + lo_v,
            &split,
            &write,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gemv_n_prime(
    res: &CachedResidues,
    prime_base: usize,
    rows: usize,
    r0: usize,
    m_sub: usize,
    c0: usize,
    k_sub: usize,
    v_q: &[f64],
    y: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        if crate::algebra::has_avx512f() {
            // SAFETY: CPU supports AVX-512F and AVX2.
            return unsafe {
                gemv_n_prime_avx512(res, prime_base, rows, r0, m_sub, c0, k_sub, v_q, y)
            };
        }
        if crate::algebra::has_avx2_fma() {
            // SAFETY: CPU supports AVX2 and FMA.
            return unsafe {
                gemv_n_prime_avx2(res, prime_base, rows, r0, m_sub, c0, k_sub, v_q, y)
            };
        }
    }
    y.fill(0.0);
    match res {
        CachedResidues::Narrow(lo, hi) => {
            for j in 0..k_sub {
                let vj = v_q[j];
                let off = prime_base + (c0 + j) * rows + r0;
                let lo_c = &lo[off..off + m_sub];
                let hi_c = &hi[off..off + m_sub];
                for i in 0..m_sub {
                    let a = ((hi_c[i] as i32) << 16 | lo_c[i] as i32) as f64;
                    y[i] += a * vj;
                }
            }
        }
        CachedResidues::Wide(w) => {
            for j in 0..k_sub {
                let vj = v_q[j];
                let off = prime_base + (c0 + j) * rows + r0;
                let w_c = &w[off..off + m_sub];
                for i in 0..m_sub {
                    y[i] += (w_c[i] as f64) * vj;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_n_prime_avx512(
    res: &CachedResidues,
    prime_base: usize,
    rows: usize,
    r0: usize,
    m_sub: usize,
    c0: usize,
    k_sub: usize,
    v_q: &[f64],
    y: &mut [f64],
) {
    use std::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm_loadu_si128, _mm256_cvtepi8_epi32, _mm256_cvtepu16_epi32,
        _mm256_loadu_ps, _mm256_or_si256, _mm256_slli_epi32, _mm512_cvtepi32_pd, _mm512_cvtps_pd,
        _mm512_add_pd, _mm512_fmadd_pd, _mm512_set1_pd, _mm512_setzero_pd, _mm512_storeu_pd,
    };
    let yp = y.as_mut_ptr();
    let vp = v_q.as_ptr();
    let base_col = prime_base + c0 * rows + r0;
    match res {
        CachedResidues::Narrow(lo, hi) => {
            let lop = lo.as_ptr();
            let hip = hi.as_ptr();
            let mut r = 0usize;
            while r + 32 <= m_sub {
                let mut acc0 = _mm512_setzero_pd();
                let mut acc1 = _mm512_setzero_pd();
                let mut acc2 = _mm512_setzero_pd();
                let mut acc3 = _mm512_setzero_pd();
                let mut acc0b = _mm512_setzero_pd();
                let mut acc1b = _mm512_setzero_pd();
                let mut acc2b = _mm512_setzero_pd();
                let mut acc3b = _mm512_setzero_pd();
                let mut col_off = base_col + r;
                let mut j = 0usize;
                while j + 2 <= k_sub {
                    let vj0 = _mm512_set1_pd(unsafe { *vp.add(j) });
                    let vj1 = _mm512_set1_pd(unsafe { *vp.add(j + 1) });
                    let lp0 = unsafe { lop.add(col_off) };
                    let hp0 = unsafe { hip.add(col_off) };
                    let lp1 = unsafe { lp0.add(rows) };
                    let hp1 = unsafe { hp0.add(rows) };

                    let a0 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe { _mm_loadu_si128(lp0 as *const __m128i) }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp0 as *const __m128i)
                        })),
                    ));
                    acc0 = _mm512_fmadd_pd(a0, vj0, acc0);

                    let b0 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe { _mm_loadu_si128(lp1 as *const __m128i) }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp1 as *const __m128i)
                        })),
                    ));
                    acc0b = _mm512_fmadd_pd(b0, vj1, acc0b);

                    let a1 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp0.add(8) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp0.add(8) as *const __m128i)
                        })),
                    ));
                    acc1 = _mm512_fmadd_pd(a1, vj0, acc1);

                    let b1 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp1.add(8) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp1.add(8) as *const __m128i)
                        })),
                    ));
                    acc1b = _mm512_fmadd_pd(b1, vj1, acc1b);

                    let a2 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp0.add(16) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp0.add(16) as *const __m128i)
                        })),
                    ));
                    acc2 = _mm512_fmadd_pd(a2, vj0, acc2);

                    let b2 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp1.add(16) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp1.add(16) as *const __m128i)
                        })),
                    ));
                    acc2b = _mm512_fmadd_pd(b2, vj1, acc2b);

                    let a3 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp0.add(24) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp0.add(24) as *const __m128i)
                        })),
                    ));
                    acc3 = _mm512_fmadd_pd(a3, vj0, acc3);

                    let b3 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp1.add(24) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp1.add(24) as *const __m128i)
                        })),
                    ));
                    acc3b = _mm512_fmadd_pd(b3, vj1, acc3b);

                    col_off += 2 * rows;
                    j += 2;
                }
                if j < k_sub {
                    let vj = _mm512_set1_pd(unsafe { *vp.add(j) });
                    let lp = unsafe { lop.add(col_off) };
                    let hp = unsafe { hip.add(col_off) };

                    let a0 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe { _mm_loadu_si128(lp as *const __m128i) }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp as *const __m128i)
                        })),
                    ));
                    acc0 = _mm512_fmadd_pd(a0, vj, acc0);

                    let a1 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp.add(8) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp.add(8) as *const __m128i)
                        })),
                    ));
                    acc1 = _mm512_fmadd_pd(a1, vj, acc1);

                    let a2 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp.add(16) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp.add(16) as *const __m128i)
                        })),
                    ));
                    acc2 = _mm512_fmadd_pd(a2, vj, acc2);

                    let a3 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lp.add(24) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp.add(24) as *const __m128i)
                        })),
                    ));
                    acc3 = _mm512_fmadd_pd(a3, vj, acc3);
                }
                acc0 = _mm512_add_pd(acc0, acc0b);
                acc1 = _mm512_add_pd(acc1, acc1b);
                acc2 = _mm512_add_pd(acc2, acc2b);
                acc3 = _mm512_add_pd(acc3, acc3b);
                unsafe {
                    _mm512_storeu_pd(yp.add(r), acc0);
                    _mm512_storeu_pd(yp.add(r + 8), acc1);
                    _mm512_storeu_pd(yp.add(r + 16), acc2);
                    _mm512_storeu_pd(yp.add(r + 24), acc3);
                }
                r += 32;
            }
            while r + 8 <= m_sub {
                let mut acc0 = _mm512_setzero_pd();
                let mut col_off = base_col + r;
                for j in 0..k_sub {
                    let vj = _mm512_set1_pd(unsafe { *vp.add(j) });
                    let lp = unsafe { lop.add(col_off) };
                    let hp = unsafe { hip.add(col_off) };
                    let a0 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe { _mm_loadu_si128(lp as *const __m128i) }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hp as *const __m128i)
                        })),
                    ));
                    acc0 = _mm512_fmadd_pd(a0, vj, acc0);
                    col_off += rows;
                }
                unsafe { _mm512_storeu_pd(yp.add(r), acc0) };
                r += 8;
            }
            for i in r..m_sub {
                let mut sum = 0.0f64;
                let mut col_off = base_col + i;
                for j in 0..k_sub {
                    let a = unsafe { ((*hip.add(col_off) as i32) << 16 | *lop.add(col_off) as i32) as f64 };
                    sum = a.mul_add(unsafe { *vp.add(j) }, sum);
                    col_off += rows;
                }
                unsafe { *yp.add(i) = sum };
            }
        }
        CachedResidues::Wide(w) => {
            let wp = w.as_ptr();
            let mut r = 0usize;
            while r + 32 <= m_sub {
                let mut acc0 = _mm512_setzero_pd();
                let mut acc1 = _mm512_setzero_pd();
                let mut acc2 = _mm512_setzero_pd();
                let mut acc3 = _mm512_setzero_pd();
                let mut col_off = base_col + r;
                for j in 0..k_sub {
                    let vj = _mm512_set1_pd(unsafe { *vp.add(j) });
                    let p = unsafe { wp.add(col_off) };
                    acc0 = _mm512_fmadd_pd(_mm512_cvtps_pd(unsafe { _mm256_loadu_ps(p) }), vj, acc0);
                    acc1 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(p.add(8)) }),
                        vj,
                        acc1,
                    );
                    acc2 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(p.add(16)) }),
                        vj,
                        acc2,
                    );
                    acc3 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(p.add(24)) }),
                        vj,
                        acc3,
                    );
                    col_off += rows;
                }
                unsafe {
                    _mm512_storeu_pd(yp.add(r), acc0);
                    _mm512_storeu_pd(yp.add(r + 8), acc1);
                    _mm512_storeu_pd(yp.add(r + 16), acc2);
                    _mm512_storeu_pd(yp.add(r + 24), acc3);
                }
                r += 32;
            }
            while r + 8 <= m_sub {
                let mut acc0 = _mm512_setzero_pd();
                let mut col_off = base_col + r;
                for j in 0..k_sub {
                    let vj = _mm512_set1_pd(unsafe { *vp.add(j) });
                    let p = unsafe { wp.add(col_off) };
                    acc0 = _mm512_fmadd_pd(_mm512_cvtps_pd(unsafe { _mm256_loadu_ps(p) }), vj, acc0);
                    col_off += rows;
                }
                unsafe { _mm512_storeu_pd(yp.add(r), acc0) };
                r += 8;
            }
            for i in r..m_sub {
                let mut sum = 0.0f64;
                let mut col_off = base_col + i;
                for j in 0..k_sub {
                    let a = unsafe { *wp.add(col_off) as f64 };
                    sum = a.mul_add(unsafe { *vp.add(j) }, sum);
                    col_off += rows;
                }
                unsafe { *yp.add(i) = sum };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_n_prime_avx2(
    res: &CachedResidues,
    prime_base: usize,
    rows: usize,
    r0: usize,
    m_sub: usize,
    c0: usize,
    k_sub: usize,
    v_q: &[f64],
    y: &mut [f64],
) {
    use std::arch::x86_64::{
        __m128i, __m256d, _mm_cvtepi8_epi32, _mm_cvtepu16_epi32, _mm_cvtsi32_si128,
        _mm_loadl_epi64, _mm_loadu_ps, _mm_or_si128, _mm_slli_epi32, _mm256_add_pd,
        _mm256_cvtepi32_pd, _mm256_cvtps_pd, _mm256_fmadd_pd, _mm256_set1_pd, _mm256_setzero_pd,
        _mm256_storeu_pd,
    };
    #[inline(always)]
    unsafe fn load4_narrow(lo: *const u16, hi: *const i8) -> __m256d {
        let vlo = _mm_cvtepu16_epi32(_mm_loadl_epi64(lo as *const __m128i));
        let raw_hi = std::ptr::read_unaligned(hi as *const i32);
        let vhi = _mm_slli_epi32::<16>(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw_hi)));
        _mm256_cvtepi32_pd(_mm_or_si128(vlo, vhi))
    }
    let yp = y.as_mut_ptr();
    let vp = v_q.as_ptr();
    let base_col = prime_base + c0 * rows + r0;
    match res {
        CachedResidues::Narrow(lo, hi) => {
            let lop = lo.as_ptr();
            let hip = hi.as_ptr();
            let mut r = 0usize;
            while r + 16 <= m_sub {
                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                let mut a2 = _mm256_setzero_pd();
                let mut a3 = _mm256_setzero_pd();
                let mut b0 = _mm256_setzero_pd();
                let mut b1 = _mm256_setzero_pd();
                let mut b2 = _mm256_setzero_pd();
                let mut b3 = _mm256_setzero_pd();
                let mut col_off = base_col + r;
                let mut j = 0usize;
                while j + 2 <= k_sub {
                    let vj0 = _mm256_set1_pd(unsafe { *vp.add(j) });
                    let vj1 = _mm256_set1_pd(unsafe { *vp.add(j + 1) });
                    let lp0 = unsafe { lop.add(col_off) };
                    let hp0 = unsafe { hip.add(col_off) };
                    let lp1 = unsafe { lp0.add(rows) };
                    let hp1 = unsafe { hp0.add(rows) };
                    a0 = _mm256_fmadd_pd(unsafe { load4_narrow(lp0, hp0) }, vj0, a0);
                    b0 = _mm256_fmadd_pd(unsafe { load4_narrow(lp1, hp1) }, vj1, b0);
                    a1 = _mm256_fmadd_pd(unsafe { load4_narrow(lp0.add(4), hp0.add(4)) }, vj0, a1);
                    b1 = _mm256_fmadd_pd(unsafe { load4_narrow(lp1.add(4), hp1.add(4)) }, vj1, b1);
                    a2 = _mm256_fmadd_pd(unsafe { load4_narrow(lp0.add(8), hp0.add(8)) }, vj0, a2);
                    b2 = _mm256_fmadd_pd(unsafe { load4_narrow(lp1.add(8), hp1.add(8)) }, vj1, b2);
                    a3 = _mm256_fmadd_pd(unsafe { load4_narrow(lp0.add(12), hp0.add(12)) }, vj0, a3);
                    b3 = _mm256_fmadd_pd(unsafe { load4_narrow(lp1.add(12), hp1.add(12)) }, vj1, b3);
                    col_off += 2 * rows;
                    j += 2;
                }
                if j < k_sub {
                    let vj = _mm256_set1_pd(unsafe { *vp.add(j) });
                    let lp = unsafe { lop.add(col_off) };
                    let hp = unsafe { hip.add(col_off) };
                    a0 = _mm256_fmadd_pd(unsafe { load4_narrow(lp, hp) }, vj, a0);
                    a1 = _mm256_fmadd_pd(unsafe { load4_narrow(lp.add(4), hp.add(4)) }, vj, a1);
                    a2 = _mm256_fmadd_pd(unsafe { load4_narrow(lp.add(8), hp.add(8)) }, vj, a2);
                    a3 = _mm256_fmadd_pd(unsafe { load4_narrow(lp.add(12), hp.add(12)) }, vj, a3);
                }
                unsafe {
                    _mm256_storeu_pd(yp.add(r), _mm256_add_pd(a0, b0));
                    _mm256_storeu_pd(yp.add(r + 4), _mm256_add_pd(a1, b1));
                    _mm256_storeu_pd(yp.add(r + 8), _mm256_add_pd(a2, b2));
                    _mm256_storeu_pd(yp.add(r + 12), _mm256_add_pd(a3, b3));
                }
                r += 16;
            }
            while r + 4 <= m_sub {
                let mut a0 = _mm256_setzero_pd();
                let mut col_off = base_col + r;
                for j in 0..k_sub {
                    let vj = _mm256_set1_pd(unsafe { *vp.add(j) });
                    a0 = _mm256_fmadd_pd(
                        unsafe { load4_narrow(lop.add(col_off), hip.add(col_off)) },
                        vj,
                        a0,
                    );
                    col_off += rows;
                }
                unsafe { _mm256_storeu_pd(yp.add(r), a0) };
                r += 4;
            }
            for i in r..m_sub {
                let mut sum = 0.0f64;
                let mut col_off = base_col + i;
                for j in 0..k_sub {
                    let a = unsafe { ((*hip.add(col_off) as i32) << 16 | *lop.add(col_off) as i32) as f64 };
                    sum = a.mul_add(unsafe { *vp.add(j) }, sum);
                    col_off += rows;
                }
                unsafe { *yp.add(i) = sum };
            }
        }
        CachedResidues::Wide(w) => {
            let wp = w.as_ptr();
            let mut r = 0usize;
            while r + 16 <= m_sub {
                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                let mut a2 = _mm256_setzero_pd();
                let mut a3 = _mm256_setzero_pd();
                let mut col_off = base_col + r;
                for j in 0..k_sub {
                    let vj = _mm256_set1_pd(unsafe { *vp.add(j) });
                    let p = unsafe { wp.add(col_off) };
                    a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p) }), vj, a0);
                    a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p.add(4)) }), vj, a1);
                    a2 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p.add(8)) }), vj, a2);
                    a3 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p.add(12)) }), vj, a3);
                    col_off += rows;
                }
                unsafe {
                    _mm256_storeu_pd(yp.add(r), a0);
                    _mm256_storeu_pd(yp.add(r + 4), a1);
                    _mm256_storeu_pd(yp.add(r + 8), a2);
                    _mm256_storeu_pd(yp.add(r + 12), a3);
                }
                r += 16;
            }
            while r + 4 <= m_sub {
                let mut a0 = _mm256_setzero_pd();
                let mut col_off = base_col + r;
                for j in 0..k_sub {
                    let vj = _mm256_set1_pd(unsafe { *vp.add(j) });
                    a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(wp.add(col_off)) }), vj, a0);
                    col_off += rows;
                }
                unsafe { _mm256_storeu_pd(yp.add(r), a0) };
                r += 4;
            }
            for i in r..m_sub {
                let mut sum = 0.0f64;
                let mut col_off = base_col + i;
                for j in 0..k_sub {
                    sum = (unsafe { *wp.add(col_off) as f64 }).mul_add(unsafe { *vp.add(j) }, sum);
                    col_off += rows;
                }
                unsafe { *yp.add(i) = sum };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_t_prime_avx2(
    res: &CachedResidues,
    prime_base: usize,
    rows: usize,
    r0: usize,
    k_sub: usize,
    c0: usize,
    n_sub: usize,
    v_q: &[f64],
    y: &mut [f64],
) {
    use std::arch::x86_64::{
        __m128i, __m256d, _mm_add_pd, _mm_add_sd, _mm_cvtepi8_epi32, _mm_cvtepu16_epi32,
        _mm_cvtsd_f64, _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_loadu_ps, _mm_or_si128,
        _mm_slli_epi32, _mm_unpackhi_pd, _mm256_add_pd, _mm256_castpd256_pd128, _mm256_cvtepi32_pd,
        _mm256_cvtps_pd, _mm256_extractf128_pd, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_setzero_pd,
    };
    #[inline(always)]
    unsafe fn load4_narrow(lo: *const u16, hi: *const i8) -> __m256d {
        let vlo = _mm_cvtepu16_epi32(_mm_loadl_epi64(lo as *const __m128i));
        let raw_hi = std::ptr::read_unaligned(hi as *const i32);
        let vhi = _mm_slli_epi32::<16>(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw_hi)));
        _mm256_cvtepi32_pd(_mm_or_si128(vlo, vhi))
    }
    #[inline(always)]
    unsafe fn hsum256(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let s = _mm_add_pd(lo, hi);
        _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)))
    }
    let vp = v_q.as_ptr();
    let k4 = k_sub & !3;
    let k8 = k_sub & !7;
    let base_col = prime_base + c0 * rows + r0;
    match res {
        CachedResidues::Narrow(lo, hi) => {
            let lop = lo.as_ptr();
            let hip = hi.as_ptr();
            let mut j = 0usize;
            while j + 4 <= n_sub {
                let off0 = base_col + j * rows;
                let off1 = off0 + rows;
                let off2 = off1 + rows;
                let off3 = off2 + rows;
                let (lp0, hp0) = unsafe { (lop.add(off0), hip.add(off0)) };
                let (lp1, hp1) = unsafe { (lop.add(off1), hip.add(off1)) };
                let (lp2, hp2) = unsafe { (lop.add(off2), hip.add(off2)) };
                let (lp3, hp3) = unsafe { (lop.add(off3), hip.add(off3)) };
                let mut acc0 = _mm256_setzero_pd();
                let mut acc1 = _mm256_setzero_pd();
                let mut acc2 = _mm256_setzero_pd();
                let mut acc3 = _mm256_setzero_pd();
                let mut i = 0usize;
                while i < k4 {
                    let v0 = unsafe { _mm256_loadu_pd(vp.add(i)) };
                    acc0 = _mm256_fmadd_pd(unsafe { load4_narrow(lp0.add(i), hp0.add(i)) }, v0, acc0);
                    acc1 = _mm256_fmadd_pd(unsafe { load4_narrow(lp1.add(i), hp1.add(i)) }, v0, acc1);
                    acc2 = _mm256_fmadd_pd(unsafe { load4_narrow(lp2.add(i), hp2.add(i)) }, v0, acc2);
                    acc3 = _mm256_fmadd_pd(unsafe { load4_narrow(lp3.add(i), hp3.add(i)) }, v0, acc3);
                    i += 4;
                }
                let mut s0 = unsafe { hsum256(acc0) };
                let mut s1 = unsafe { hsum256(acc1) };
                let mut s2 = unsafe { hsum256(acc2) };
                let mut s3 = unsafe { hsum256(acc3) };
                while i < k_sub {
                    let vi = unsafe { *vp.add(i) };
                    s0 = unsafe { ((*hp0.add(i) as i32) << 16 | *lp0.add(i) as i32) as f64 }.mul_add(vi, s0);
                    s1 = unsafe { ((*hp1.add(i) as i32) << 16 | *lp1.add(i) as i32) as f64 }.mul_add(vi, s1);
                    s2 = unsafe { ((*hp2.add(i) as i32) << 16 | *lp2.add(i) as i32) as f64 }.mul_add(vi, s2);
                    s3 = unsafe { ((*hp3.add(i) as i32) << 16 | *lp3.add(i) as i32) as f64 }.mul_add(vi, s3);
                    i += 1;
                }
                y[j] = s0;
                y[j + 1] = s1;
                y[j + 2] = s2;
                y[j + 3] = s3;
                j += 4;
            }
            while j < n_sub {
                let off = base_col + j * rows;
                let lp = unsafe { lop.add(off) };
                let hp = unsafe { hip.add(off) };
                let mut acc0 = _mm256_setzero_pd();
                let mut acc1 = _mm256_setzero_pd();
                let mut i = 0usize;
                while i < k8 {
                    let v0 = unsafe { _mm256_loadu_pd(vp.add(i)) };
                    let v1 = unsafe { _mm256_loadu_pd(vp.add(i + 4)) };
                    acc0 = _mm256_fmadd_pd(unsafe { load4_narrow(lp.add(i), hp.add(i)) }, v0, acc0);
                    acc1 = _mm256_fmadd_pd(unsafe { load4_narrow(lp.add(i + 4), hp.add(i + 4)) }, v1, acc1);
                    i += 8;
                }
                let mut sum = unsafe { hsum256(_mm256_add_pd(acc0, acc1)) };
                while i < k_sub {
                    let a = unsafe { ((*hp.add(i) as i32) << 16 | *lp.add(i) as i32) as f64 };
                    sum = a.mul_add(unsafe { *vp.add(i) }, sum);
                    i += 1;
                }
                y[j] = sum;
                j += 1;
            }
        }
        CachedResidues::Wide(w) => {
            let wp = w.as_ptr();
            let mut j = 0usize;
            while j + 4 <= n_sub {
                let off0 = base_col + j * rows;
                let p0 = unsafe { wp.add(off0) };
                let p1 = unsafe { wp.add(off0 + rows) };
                let p2 = unsafe { wp.add(off0 + 2 * rows) };
                let p3 = unsafe { wp.add(off0 + 3 * rows) };
                let mut acc0 = _mm256_setzero_pd();
                let mut acc1 = _mm256_setzero_pd();
                let mut acc2 = _mm256_setzero_pd();
                let mut acc3 = _mm256_setzero_pd();
                let mut i = 0usize;
                while i < k4 {
                    let v0 = unsafe { _mm256_loadu_pd(vp.add(i)) };
                    acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p0.add(i)) }), v0, acc0);
                    acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p1.add(i)) }), v0, acc1);
                    acc2 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p2.add(i)) }), v0, acc2);
                    acc3 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p3.add(i)) }), v0, acc3);
                    i += 4;
                }
                let mut s0 = unsafe { hsum256(acc0) };
                let mut s1 = unsafe { hsum256(acc1) };
                let mut s2 = unsafe { hsum256(acc2) };
                let mut s3 = unsafe { hsum256(acc3) };
                while i < k_sub {
                    let vi = unsafe { *vp.add(i) };
                    s0 = (unsafe { *p0.add(i) as f64 }).mul_add(vi, s0);
                    s1 = (unsafe { *p1.add(i) as f64 }).mul_add(vi, s1);
                    s2 = (unsafe { *p2.add(i) as f64 }).mul_add(vi, s2);
                    s3 = (unsafe { *p3.add(i) as f64 }).mul_add(vi, s3);
                    i += 1;
                }
                y[j] = s0;
                y[j + 1] = s1;
                y[j + 2] = s2;
                y[j + 3] = s3;
                j += 4;
            }
            while j < n_sub {
                let p = unsafe { wp.add(base_col + j * rows) };
                let mut acc0 = _mm256_setzero_pd();
                let mut acc1 = _mm256_setzero_pd();
                let mut i = 0usize;
                while i < k8 {
                    let v0 = unsafe { _mm256_loadu_pd(vp.add(i)) };
                    let v1 = unsafe { _mm256_loadu_pd(vp.add(i + 4)) };
                    acc0 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p.add(i)) }), v0, acc0);
                    acc1 = _mm256_fmadd_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(p.add(i + 4)) }), v1, acc1);
                    i += 8;
                }
                let mut sum = unsafe { hsum256(_mm256_add_pd(acc0, acc1)) };
                while i < k_sub {
                    sum = (unsafe { *p.add(i) as f64 }).mul_add(unsafe { *vp.add(i) }, sum);
                    i += 1;
                }
                y[j] = sum;
                j += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemv_t_prime(
    res: &CachedResidues,
    prime_base: usize,
    rows: usize,
    r0: usize,
    k_sub: usize,
    c0: usize,
    n_sub: usize,
    v_q: &[f64],
    y: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        if crate::algebra::has_avx512f() {
            // SAFETY: CPU supports AVX-512F and AVX2.
            return unsafe {
                gemv_t_prime_avx512(res, prime_base, rows, r0, k_sub, c0, n_sub, v_q, y)
            };
        }
        if crate::algebra::has_avx2_fma() {
            // SAFETY: CPU supports AVX2 and FMA.
            return unsafe {
                gemv_t_prime_avx2(res, prime_base, rows, r0, k_sub, c0, n_sub, v_q, y)
            };
        }
    }
    match res {
        CachedResidues::Narrow(lo, hi) => {
            for j in 0..n_sub {
                let off = prime_base + (c0 + j) * rows + r0;
                let lo_c = &lo[off..off + k_sub];
                let hi_c = &hi[off..off + k_sub];
                let mut sum = 0.0f64;
                for i in 0..k_sub {
                    let a = ((hi_c[i] as i32) << 16 | lo_c[i] as i32) as f64;
                    sum += a * v_q[i];
                }
                y[j] = sum;
            }
        }
        CachedResidues::Wide(w) => {
            for j in 0..n_sub {
                let off = prime_base + (c0 + j) * rows + r0;
                let w_c = &w[off..off + k_sub];
                let mut sum = 0.0f64;
                for i in 0..k_sub {
                    sum += (w_c[i] as f64) * v_q[i];
                }
                y[j] = sum;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemv_t_prime_avx512(
    res: &CachedResidues,
    prime_base: usize,
    rows: usize,
    r0: usize,
    k_sub: usize,
    c0: usize,
    n_sub: usize,
    v_q: &[f64],
    y: &mut [f64],
) {
    use std::arch::x86_64::{
        __m128i, _mm_loadl_epi64, _mm_loadu_si128, _mm256_cvtepi8_epi32, _mm256_cvtepu16_epi32,
        _mm256_loadu_ps, _mm256_or_si256, _mm256_slli_epi32, _mm512_cvtepi32_pd, _mm512_cvtps_pd,
        _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_reduce_add_pd, _mm512_setzero_pd,
    };
    let vp = v_q.as_ptr();
    let k8 = k_sub & !7;
    let base_col = prime_base + c0 * rows + r0;
    match res {
        CachedResidues::Narrow(lo, hi) => {
            let lop = lo.as_ptr();
            let hip = hi.as_ptr();
            let mut j = 0usize;
            while j + 4 <= n_sub {
                let o0 = base_col + j * rows;
                let o1 = o0 + rows;
                let o2 = o1 + rows;
                let o3 = o2 + rows;
                let mut acc0 = _mm512_setzero_pd();
                let mut acc1 = _mm512_setzero_pd();
                let mut acc2 = _mm512_setzero_pd();
                let mut acc3 = _mm512_setzero_pd();
                let mut r = 0usize;
                while r < k8 {
                    let vv = unsafe { _mm512_loadu_pd(vp.add(r)) };
                    let a0 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lop.add(o0 + r) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hip.add(o0 + r) as *const __m128i)
                        })),
                    ));
                    acc0 = _mm512_fmadd_pd(a0, vv, acc0);

                    let a1 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lop.add(o1 + r) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hip.add(o1 + r) as *const __m128i)
                        })),
                    ));
                    acc1 = _mm512_fmadd_pd(a1, vv, acc1);

                    let a2 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lop.add(o2 + r) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hip.add(o2 + r) as *const __m128i)
                        })),
                    ));
                    acc2 = _mm512_fmadd_pd(a2, vv, acc2);

                    let a3 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lop.add(o3 + r) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hip.add(o3 + r) as *const __m128i)
                        })),
                    ));
                    acc3 = _mm512_fmadd_pd(a3, vv, acc3);

                    r += 8;
                }
                let mut s0 = _mm512_reduce_add_pd(acc0);
                let mut s1 = _mm512_reduce_add_pd(acc1);
                let mut s2 = _mm512_reduce_add_pd(acc2);
                let mut s3 = _mm512_reduce_add_pd(acc3);
                for i in k8..k_sub {
                    let vi = unsafe { *vp.add(i) };
                    s0 = unsafe {
                        (((*hip.add(o0 + i) as i32) << 16 | *lop.add(o0 + i) as i32) as f64)
                            .mul_add(vi, s0)
                    };
                    s1 = unsafe {
                        (((*hip.add(o1 + i) as i32) << 16 | *lop.add(o1 + i) as i32) as f64)
                            .mul_add(vi, s1)
                    };
                    s2 = unsafe {
                        (((*hip.add(o2 + i) as i32) << 16 | *lop.add(o2 + i) as i32) as f64)
                            .mul_add(vi, s2)
                    };
                    s3 = unsafe {
                        (((*hip.add(o3 + i) as i32) << 16 | *lop.add(o3 + i) as i32) as f64)
                            .mul_add(vi, s3)
                    };
                }
                y[j] = s0;
                y[j + 1] = s1;
                y[j + 2] = s2;
                y[j + 3] = s3;
                j += 4;
            }
            while j < n_sub {
                let o0 = base_col + j * rows;
                let mut acc0 = _mm512_setzero_pd();
                let mut r = 0usize;
                while r < k8 {
                    let vv = unsafe { _mm512_loadu_pd(vp.add(r)) };
                    let a0 = _mm512_cvtepi32_pd(_mm256_or_si256(
                        _mm256_cvtepu16_epi32(unsafe {
                            _mm_loadu_si128(lop.add(o0 + r) as *const __m128i)
                        }),
                        _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(hip.add(o0 + r) as *const __m128i)
                        })),
                    ));
                    acc0 = _mm512_fmadd_pd(a0, vv, acc0);
                    r += 8;
                }
                let mut s0 = _mm512_reduce_add_pd(acc0);
                for i in k8..k_sub {
                    let vi = unsafe { *vp.add(i) };
                    s0 = unsafe {
                        (((*hip.add(o0 + i) as i32) << 16 | *lop.add(o0 + i) as i32) as f64)
                            .mul_add(vi, s0)
                    };
                }
                y[j] = s0;
                j += 1;
            }
        }
        CachedResidues::Wide(w) => {
            let wp = w.as_ptr();
            let mut j = 0usize;
            while j + 4 <= n_sub {
                let o0 = base_col + j * rows;
                let o1 = o0 + rows;
                let o2 = o1 + rows;
                let o3 = o2 + rows;
                let mut acc0 = _mm512_setzero_pd();
                let mut acc1 = _mm512_setzero_pd();
                let mut acc2 = _mm512_setzero_pd();
                let mut acc3 = _mm512_setzero_pd();
                let mut r = 0usize;
                while r < k8 {
                    let vv = unsafe { _mm512_loadu_pd(vp.add(r)) };
                    acc0 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(wp.add(o0 + r)) }),
                        vv,
                        acc0,
                    );
                    acc1 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(wp.add(o1 + r)) }),
                        vv,
                        acc1,
                    );
                    acc2 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(wp.add(o2 + r)) }),
                        vv,
                        acc2,
                    );
                    acc3 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(wp.add(o3 + r)) }),
                        vv,
                        acc3,
                    );
                    r += 8;
                }
                let mut s0 = _mm512_reduce_add_pd(acc0);
                let mut s1 = _mm512_reduce_add_pd(acc1);
                let mut s2 = _mm512_reduce_add_pd(acc2);
                let mut s3 = _mm512_reduce_add_pd(acc3);
                for i in k8..k_sub {
                    let vi = unsafe { *vp.add(i) };
                    s0 = unsafe { (*wp.add(o0 + i) as f64).mul_add(vi, s0) };
                    s1 = unsafe { (*wp.add(o1 + i) as f64).mul_add(vi, s1) };
                    s2 = unsafe { (*wp.add(o2 + i) as f64).mul_add(vi, s2) };
                    s3 = unsafe { (*wp.add(o3 + i) as f64).mul_add(vi, s3) };
                }
                y[j] = s0;
                y[j + 1] = s1;
                y[j + 2] = s2;
                y[j + 3] = s3;
                j += 4;
            }
            while j < n_sub {
                let o0 = base_col + j * rows;
                let mut acc0 = _mm512_setzero_pd();
                let mut r = 0usize;
                while r < k8 {
                    let vv = unsafe { _mm512_loadu_pd(vp.add(r)) };
                    acc0 = _mm512_fmadd_pd(
                        _mm512_cvtps_pd(unsafe { _mm256_loadu_ps(wp.add(o0 + r)) }),
                        vv,
                        acc0,
                    );
                    r += 8;
                }
                let mut s0 = _mm512_reduce_add_pd(acc0);
                for i in k8..k_sub {
                    let vi = unsafe { *vp.add(i) };
                    s0 = unsafe { (*wp.add(o0 + i) as f64).mul_add(vi, s0) };
                }
                y[j] = s0;
                j += 1;
            }
        }
    }
}
