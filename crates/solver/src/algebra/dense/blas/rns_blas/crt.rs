//! Streamed and tiled CRT reconstruction and chunked exact slot accumulation.

use super::*;

/// Streamed CRT: `X = Σ_q r'_q·(M/p_q) − round(Σ_q r'_q/p_q)·M` is linear in
/// the primes, so each group's residues update `Y` (digit sums) and `frac`
/// and are then discarded. Every `Y` entry is an integer below 2^53 at every
/// step (the plan bounds the full sum), so the result equals [`decode`]'s.
pub(super) struct CrtAccumulator<'a> {
    pub(super) crt: Arc<Crt>,
    /// Empty for contiguous outputs; otherwise explicit source/destination indices.
    pub(super) selected: &'a [usize],
    pub(super) y: Vec<f64>,
    pub(super) frac: Vec<f64>,
}

impl<'a> CrtAccumulator<'a> {
    pub(super) fn new(plan: &Plan, n: usize, selected: &'a [usize]) -> Self {
        let crt = crt_constants(plan);
        let y = take_buffer(n * crt.chunks);
        Self {
            crt,
            selected,
            y,
            frac: take_buffer(n),
        }
    }

    /// Fold primes `q0..q1`, whose reduced residues are `prod[(q-q0)·outputs + o]`.
    pub(super) fn add(
        &mut self,
        plan: &Plan,
        q0: usize,
        q1: usize,
        prod: &mut [f64],
        outputs: usize,
        split: &Split<'_>,
    ) {
        let (n, g, rows) = (self.frac.len(), q1 - q0, plan.count() + 1);
        // Sorted selections put each packed destination at or before its source;
        // the caller discards these residues after the CRT update.
        #[inline(always)]
        fn scale_dense_body<const FMA: bool>(
            plan: &Plan,
            crt: &Crt,
            q0: usize,
            q1: usize,
            n: usize,
            prod: &mut [f64],
            frac: &mut [f64],
        ) {
            for q in q0..q1 {
                let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                let slice = &mut prod[(q - q0) * n..(q - q0 + 1) * n];
                for (pv, f) in slice.iter_mut().zip(frac.iter_mut()) {
                    let v = residue_product_with_fma::<FMA>(*pv, u, p, pinv);
                    *pv = v;
                    *f = if FMA { v.mul_add(pinv, *f) } else { *f + v * pinv };
                }
            }
        }
        if self.selected.is_empty() && n == outputs {
            #[cfg(target_arch = "x86_64")]
            if crate::algebra::has_avx512f() {
                #[target_feature(enable = "avx512f")]
                unsafe fn wide512(
                    plan: &Plan,
                    crt: &Crt,
                    q0: usize,
                    q1: usize,
                    n: usize,
                    prod: &mut [f64],
                    frac: &mut [f64],
                ) {
                    use std::arch::x86_64::{
                        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm512_fmadd_pd,
                        _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_roundscale_pd,
                        _mm512_set1_pd, _mm512_storeu_pd,
                    };
                    let m = n.min(frac.len());
                    let fp_base = frac.as_mut_ptr();
                    for q in q0..q1 {
                        let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                        let slice = &mut prod[(q - q0) * n..(q - q0 + 1) * n];
                        let vp = _mm512_set1_pd(p);
                        let vpinv = _mm512_set1_pd(pinv);
                        let vu = _mm512_set1_pd(u);
                        let mut pp = slice.as_mut_ptr();
                        let mut fp = fp_base;
                        let mut rem = m;
                        while rem >= 8 {
                            let x = unsafe { _mm512_loadu_pd(pp) };
                            let v = _mm512_mul_pd(x, vu);
                            let qv = _mm512_roundscale_pd::<
                                { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                            >(_mm512_mul_pd(v, vpinv));
                            let r = _mm512_fnmadd_pd(qv, vp, v);
                            unsafe { _mm512_storeu_pd(pp, r) };
                            let f = unsafe { _mm512_loadu_pd(fp) };
                            let f = _mm512_fmadd_pd(r, vpinv, f);
                            unsafe { _mm512_storeu_pd(fp, f) };
                            pp = unsafe { pp.add(8) };
                            fp = unsafe { fp.add(8) };
                            rem -= 8;
                        }
                        for i in 0..rem {
                            unsafe {
                                let v = residue_product_with_fma::<true>(*pp.add(i), u, p, pinv);
                                *pp.add(i) = v;
                                *fp.add(i) = v.mul_add(pinv, *fp.add(i));
                            }
                        }
                    }
                }
                // SAFETY: CPU supports AVX-512F.
                unsafe { wide512(plan, &self.crt, q0, q1, n, prod, &mut self.frac) };
            } else if avx2_fma() {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn wide(
                    plan: &Plan,
                    crt: &Crt,
                    q0: usize,
                    q1: usize,
                    n: usize,
                    prod: &mut [f64],
                    frac: &mut [f64],
                ) {
                    scale_dense_body::<true>(plan, crt, q0, q1, n, prod, frac);
                }
                // SAFETY: CPU supports AVX2 and FMA.
                unsafe { wide(plan, &self.crt, q0, q1, n, prod, &mut self.frac) };
            } else {
                scale_dense_body::<NATIVE_FMA>(plan, &self.crt, q0, q1, n, prod, &mut self.frac);
            }
            #[cfg(not(target_arch = "x86_64"))]
            scale_dense_body::<NATIVE_FMA>(plan, &self.crt, q0, q1, n, prod, &mut self.frac);
        } else {
            #[inline(always)]
            fn scale_other_body<const FMA: bool>(
                plan: &Plan,
                crt: &Crt,
                q0: usize,
                q1: usize,
                n: usize,
                outputs: usize,
                selected: &[usize],
                prod: &mut [f64],
                frac: &mut [f64],
            ) {
                for q in q0..q1 {
                    let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                    let src_base = (q - q0) * outputs;
                    let dst_base = (q - q0) * n;
                    if selected.is_empty() {
                        for (i, f) in frac.iter_mut().enumerate() {
                            let v = residue_product_with_fma::<FMA>(prod[src_base + i], u, p, pinv);
                            prod[dst_base + i] = v;
                            *f = if FMA { v.mul_add(pinv, *f) } else { *f + v * pinv };
                        }
                    } else {
                        for (i, (f, &o)) in frac.iter_mut().zip(selected.iter()).enumerate() {
                            let v = residue_product_with_fma::<FMA>(prod[src_base + o], u, p, pinv);
                            prod[dst_base + i] = v;
                            *f = if FMA { v.mul_add(pinv, *f) } else { *f + v * pinv };
                        }
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            if crate::algebra::has_avx512f() {
                #[target_feature(enable = "avx512f")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn wide512(
                    plan: &Plan,
                    crt: &Crt,
                    q0: usize,
                    q1: usize,
                    n: usize,
                    outputs: usize,
                    selected: &[usize],
                    prod: &mut [f64],
                    frac: &mut [f64],
                ) {
                    scale_other_body::<true>(plan, crt, q0, q1, n, outputs, selected, prod, frac);
                }
                // SAFETY: CPU supports AVX-512F.
                unsafe {
                    wide512(
                        plan,
                        &self.crt,
                        q0,
                        q1,
                        n,
                        outputs,
                        self.selected,
                        prod,
                        &mut self.frac,
                    )
                };
            } else if avx2_fma() {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn wide(
                    plan: &Plan,
                    crt: &Crt,
                    q0: usize,
                    q1: usize,
                    n: usize,
                    outputs: usize,
                    selected: &[usize],
                    prod: &mut [f64],
                    frac: &mut [f64],
                ) {
                    scale_other_body::<true>(plan, crt, q0, q1, n, outputs, selected, prod, frac);
                }
                // SAFETY: CPU supports AVX2 and FMA.
                unsafe {
                    wide(
                        plan,
                        &self.crt,
                        q0,
                        q1,
                        n,
                        outputs,
                        self.selected,
                        prod,
                        &mut self.frac,
                    )
                };
            } else {
                scale_other_body::<NATIVE_FMA>(
                    plan,
                    &self.crt,
                    q0,
                    q1,
                    n,
                    outputs,
                    self.selected,
                    prod,
                    &mut self.frac,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            scale_other_body::<NATIVE_FMA>(
                plan,
                &self.crt,
                q0,
                q1,
                n,
                outputs,
                self.selected,
                prod,
                &mut self.frac,
            );
        }
        let digits = self.crt.chunks.div_ceil(split_ways(split));
        let table = &self.crt.table;
        // Digit columns are contiguous, disjoint pieces of the one accumulator.
        // Each update is an integer below 2^53, independent of GEMM summation order.
        let update = |first: usize, cols: usize, y: &mut [f64]| {
            int_gemm_acc(
                b'N',
                b'N',
                n,
                cols,
                g,
                &prod[..n * g],
                n,
                &table[q0 + first * rows..],
                rows,
                y,
                n,
            );
        };
        match split {
            Split::Serial => update(0, self.crt.chunks, &mut self.y),
            _ => ways_chunks(split, &mut self.y, n * digits, |i, y| {
                update(i * digits, y.len() / n, y)
            }),
        }
    }

    /// Subtract `round(frac)·M`, then pack and emit each output's `(index, negative, mag)`.
    /// Non-generic core shared across all `MpFloat<N>` precisions.
    pub(super) fn finish_raw(
        mut self,
        plan: &Plan,
        split: &Split<'_>,
        emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
    ) -> bool {
        let (n, rows, kp) = (self.frac.len(), plan.count() + 1, plan.count());
        let ways = split_ways(split).min(n.div_ceil(64)).max(1);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let yptr = SendValues(self.y.as_mut_ptr());
        let (crt, frac, selected) = (&self.crt, &self.frac, &self.selected);
        let range = |w: usize| {
            let mut mag = Vec::new();
            let mut digits = vec![0.0f64; crt.chunks];
            for i in w * n / ways..(w + 1) * n / ways {
                let o = if selected.is_empty() { i } else { selected[i] };
                // SAFETY: output i owns y[i + l·n] for every l.
                let y = |l: usize| unsafe { *yptr.get().add(i + l * n) };
                let kk = fast_round_int(frac[i]);
                if kk != 0.0 {
                    for (l, d) in digits.iter_mut().enumerate() {
                        *d = y(l) - kk * crt.table[kp + l * rows];
                    }
                } else {
                    for (l, d) in digits.iter_mut().enumerate() {
                        *d = y(l);
                    }
                }
                match pack_slice(&digits, crt.width, &mut mag) {
                    Some(negative) => emit(o, negative, &mag),
                    None => {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                }
            }
        };
        run_ways(split, ways, range);
        !failed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Subtract `round(frac)·M`, then pack and round each output once;
    /// outputs are independent, so a split call shares them over its ways.
    pub(super) fn finish<const N: usize>(
        self,
        plan: &Plan,
        scale: i64,
        out: &mut [F<N>],
        split: &Split<'_>,
    ) -> bool {
        let optr = SendValues(out.as_mut_ptr());
        self.finish_raw(plan, split, &|o, negative, mag| {
            // SAFETY: each output index `o` is emitted once by one way.
            unsafe { *optr.get().add(o) = scaled_float(negative, mag, scale) };
        })
    }

    /// Add each packed upper output's exact integer, times `2^shift`, into
    /// shared chunked slot buffers (`chunk_size` packed outputs per mutex).
    /// `columns` is strictly ascending, so each touched chunk is locked at most once.
    pub(super) fn accumulate_chunks(
        self,
        plan: &Plan,
        shift: usize,
        columns: &[usize],
        chunks: &[Mutex<Vec<i128>>],
        chunk_size: usize,
        width: usize,
    ) {
        let (n, rows, kp) = (self.frac.len(), plan.count() + 1, plan.count());
        let (crt, y) = (&self.crt, &self.y);
        let mut cur_chunk = usize::MAX;
        crate::algebra::scratch::with_scratch(|delta: &mut Vec<i128>| {
            delta.clear();
            delta.resize(chunk_size * width, 0);
            let mut touched: Vec<(usize, usize)> = Vec::with_capacity(chunk_size);
            let mut kks: Vec<(usize, usize, f64)> = Vec::with_capacity(chunk_size);
            let flush = |chunk_idx: usize,
                         touched: &mut Vec<(usize, usize)>,
                         kks: &mut Vec<(usize, usize, f64)>,
                         delta: &mut [i128]| {
                if chunk_idx == usize::MAX || touched.is_empty() {
                    return;
                }
                kks.clear();
                for &(local, i) in touched.iter() {
                    kks.push((local, i, fast_round_int(self.frac[i])));
                }
                for l in 0..crt.chunks {
                    let m_l = crt.table[kp + l * rows];
                    let y_l = &y[l * n..(l + 1) * n];
                    let sh = shift + l * crt.width as usize;
                    for &(local, i, kk) in kks.iter() {
                        let d = y_l[i] - kk * m_l;
                        if d != 0.0 {
                            add_shifted(&mut delta[local * width..(local + 1) * width], d as i64, sh);
                        }
                    }
                }
                let mut guard = chunks[chunk_idx].lock().unwrap();
                for &(local, _) in touched.iter() {
                    let dst = &mut guard[local * width..(local + 1) * width];
                    let src = &mut delta[local * width..(local + 1) * width];
                    for (a, b) in dst.iter_mut().zip(src.iter_mut()) {
                        *a += *b;
                        *b = 0;
                    }
                }
                touched.clear();
            };
            let mut i = 0;
            for (j, &column) in columns.iter().enumerate() {
                let col_base = column * (column + 1) / 2;
                for &row in &columns[..=j] {
                    let o = col_base + row;
                    let c = o / chunk_size;
                    if c != cur_chunk {
                        flush(cur_chunk, &mut touched, &mut kks, delta);
                        cur_chunk = c;
                    }
                    touched.push((o - c * chunk_size, i));
                    i += 1;
                }
            }
            flush(cur_chunk, &mut touched, &mut kks, delta);
        });
    }

    /// [`Self::accumulate_chunks`] when all `0..n` global packed outputs are present.
    /// `start_chunk` staggers workers across chunks to avoid lock convoying.
    pub(super) fn accumulate_chunks_full(
        self,
        plan: &Plan,
        shift: usize,
        chunks: &[Mutex<Vec<i128>>],
        chunk_size: usize,
        width: usize,
        start_chunk: usize,
    ) {
        let (n, rows, kp) = (self.frac.len(), plan.count() + 1, plan.count());
        let (crt, y) = (&self.crt, &self.y);
        let n_chunks = chunks.len();
        if n_chunks == 0 {
            return;
        }
        crate::algebra::scratch::with_scratch(|delta: &mut Vec<i128>| {
            delta.resize(chunk_size * width, 0);
            let mut kks: Vec<f64> = Vec::with_capacity(chunk_size);
            for step in 0..n_chunks {
                let c = (start_chunk + step) % n_chunks;
                let o0 = c * chunk_size;
                let o1 = (o0 + chunk_size).min(n);
                if o0 >= o1 {
                    continue;
                }
                let count = o1 - o0;
                let buf = &mut delta[..count * width];
                buf.fill(0);
                kks.clear();
                kks.extend(self.frac[o0..o1].iter().map(|&v| fast_round_int(v)));
                for l in 0..crt.chunks {
                    let m_l = crt.table[kp + l * rows];
                    let y_l = &y[l * n + o0..l * n + o1];
                    let sh = shift + l * crt.width as usize;
                    for (local, (&yv, &kk)) in y_l.iter().zip(&kks).enumerate() {
                        let d = yv - kk * m_l;
                        if d != 0.0 {
                            add_shifted(&mut buf[local * width..(local + 1) * width], d as i64, sh);
                        }
                    }
                }
                let mut guard = chunks[c].lock().unwrap();
                for (dst, &d) in guard.iter_mut().zip(buf.iter()) {
                    *dst += d;
                }
            }
        });
    }
}

impl Drop for CrtAccumulator<'_> {
    fn drop(&mut self) {
        for v in [&mut self.y, &mut self.frac] {
            release_buffer(std::mem::take(v));
        }
    }
}

/// Scratch of the shared streamed kernels (pooled buffers).
pub(super) struct Scratch {
    pub(super) a: Vec<f64>,
    pub(super) b: Vec<f64>,
    pub(super) c: Vec<f64>,
    pub(super) prod: Vec<f64>,
    pub(super) t: Vec<f64>,
}

impl Default for Scratch {
    fn default() -> Self {
        Self {
            a: Vec::new(),
            b: Vec::new(),
            c: Vec::new(),
            prod: Vec::new(),
            t: Vec::new(),
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for v in [
            &mut self.a,
            &mut self.b,
            &mut self.c,
            &mut self.prod,
            &mut self.t,
        ] {
            release_buffer(std::mem::take(v));
        }
    }
}

/// Stream one CRT state; independent prime products and digit columns split
/// over the granted workers.
pub(super) fn stream_products<'a>(
    plan: &Plan,
    split: &Split<'_>,
    n: usize,
    selected: &'a [usize],
    group_cap: usize,
    group: impl Fn(&mut CrtAccumulator<'a>, usize, usize, &mut Scratch, &Split<'_>) + Sync + Send,
) -> CrtAccumulator<'a> {
    let mut acc = CrtAccumulator::new(plan, n, selected);
    let mut scratch = Scratch::default();
    for q0 in (0..plan.count()).step_by(group_cap) {
        group(
            &mut acc,
            q0,
            (q0 + group_cap).min(plan.count()),
            &mut scratch,
            split,
        );
    }
    acc
}

/// Prime products own disjoint output slices and short pooled scratch.
pub(super) fn prime_products<P: Send>(
    split: &Split<'_>,
    outputs: usize,
    prod: &mut [P],
    t: &mut Vec<f64>,
    product: impl Fn(usize, &mut [P], &mut Vec<f64>) + Sync + Send,
) {
    if split_ways(split) == 1 {
        for (qi, prod) in prod.chunks_mut(outputs).enumerate() {
            product(qi, prod, t);
        }
        return;
    }
    let primes = (prod.len() / outputs).div_ceil(split_ways(split));
    ways_chunks(split, prod, primes * outputs, |i, chunk| {
        let mut t = take_buffer(0);
        for (j, prod) in chunk.chunks_mut(outputs).enumerate() {
            product(i * primes + j, prod, &mut t);
        }
        release_buffer(t);
    });
}

/// CRT reconstruction constants: `u_q = (M/p_q)^{-1} mod p_q` and the
/// `(K+1) × L` chunk table of `M/p_q` (rows `q < K`) and `-M` scaled row.
pub(super) struct Crt {
    /// Symmetric `u_q`.
    pub(super) u: Vec<f64>,
    pub(super) table: Vec<f64>,
    /// Pre-transposed `chunks × (K+1)` column-major copy of `table` so tiled CRT
    /// GEMMs use `ta = 'N'` (contiguous `copy_nonoverlapping` packing).
    pub(super) table_t: Vec<f64>,
    /// Pre-packed `MR`-panel layout of `table_t` (non-empty when `chunks <= CRT_MC`
    /// and `rows <= CRT_KC`), letting tiled CRT bypass `pack_a_panel` & `pack_b_panel`.
    pub(super) table_packed: Vec<f64>,
    pub(super) width: u32,
    pub(super) chunks: usize,
}

impl CacheBytes for Crt {
    fn cache_bytes(&self) -> usize {
        (self.u.capacity()
            + self.table.capacity()
            + self.table_t.capacity()
            + self.table_packed.capacity())
            * 8
    }
}

/// The shared [`Crt`] constants of `plan`'s primes.
pub(super) fn crt_constants(plan: &Plan) -> Arc<Crt> {
    static CRT: OnceLock<RwLock<HashMap<(u32, usize), Arc<Crt>>>> = OnceLock::new();
    cached(&CRT, (plan.basis_key(), plan.count()), || crt(plan))
}

/// Outputs reconstructed together by [`crt_tiled`]: their digit sums
/// (`CRT_TILE × chunks`, about 90 KiB at 1024 bits) stay in a core's L2.
pub(super) const CRT_TILE: usize = 64;

/// Type-erased per-prime residue buffer so [`crt_tiled_raw`] compiles once
/// instead of once per `(N, R)` pair.
#[derive(Clone, Copy)]
pub(super) enum ProdSlice<'a> {
    F64(&'a [f64]),
    I32(&'a [i32]),
}

pub(super) trait IntoProdSlice {
    fn as_prod_slice(&self) -> ProdSlice<'_>;
}

impl IntoProdSlice for [f64] {
    #[inline(always)]
    fn as_prod_slice(&self) -> ProdSlice<'_> {
        ProdSlice::F64(self)
    }
}

impl IntoProdSlice for [i32] {
    #[inline(always)]
    fn as_prod_slice(&self) -> ProdSlice<'_> {
        ProdSlice::I32(self)
    }
}

#[inline(always)]
pub(super) fn scaled_float<const N: usize>(negative: bool, mag: &[u64], scale: i64) -> F<N> {
    if mag.is_empty() {
        F::zero()
    } else {
        F::from_scaled_integer(negative, mag, scale)
    }
}

trait ProdElem: Copy {
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    const IS_I32: bool;
    fn to_f64(self) -> f64;
}
impl ProdElem for f64 {
    const IS_I32: bool = false;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
}
impl ProdElem for i32 {
    const IS_I32: bool = true;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_crt_tile<E: ProdElem>(
    plan: &Plan,
    crt: &Crt,
    prod: &[E],
    stride: usize,
    read: &[usize],
    t0: usize,
    t: usize,
    local: &mut [f64],
    frac: &mut [f64],
) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn body<E: ProdElem, const FMA: bool>(
        plan: &Plan,
        crt: &Crt,
        prod: &[E],
        stride: usize,
        read: &[usize],
        t0: usize,
        t: usize,
        local: &mut [f64],
        frac: &mut [f64],
    ) {
        let kp = plan.count();
        for q in 0..kp {
            let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
            let row = &prod[q * stride..(q + 1) * stride];
            let dst = &mut local[q * t..(q + 1) * t];
            if read.is_empty() {
                for ((d, &x), f) in dst.iter_mut().zip(&row[t0..t0 + t]).zip(&mut frac[..t]) {
                    let v = residue_product_with_fma::<FMA>(x.to_f64(), u, p, pinv);
                    *d = v;
                    *f = if FMA { v.mul_add(pinv, *f) } else { *f + v * pinv };
                }
            } else {
                for (d, &r) in dst.iter_mut().zip(&read[t0..t0 + t]) {
                    *d = row[r].to_f64();
                }
                for (d, f) in dst.iter_mut().zip(&mut frac[..t]) {
                    let v = residue_product_with_fma::<FMA>(*d, u, p, pinv);
                    *d = v;
                    *f = if FMA { v.mul_add(pinv, *f) } else { *f + v * pinv };
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        #[target_feature(enable = "avx512f")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn wide512<E: ProdElem>(
            plan: &Plan,
            crt: &Crt,
            prod: &[E],
            stride: usize,
            read: &[usize],
            t0: usize,
            t: usize,
            local: &mut [f64],
            frac: &mut [f64],
        ) {
            body::<E, true>(plan, crt, prod, stride, read, t0, t, local, frac);
        }
        // SAFETY: CPU supports AVX-512F.
        return unsafe { wide512(plan, crt, prod, stride, read, t0, t, local, frac) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn wide<E: ProdElem>(
            plan: &Plan,
            crt: &Crt,
            prod: &[E],
            stride: usize,
            read: &[usize],
            t0: usize,
            t: usize,
            local: &mut [f64],
            frac: &mut [f64],
        ) {
            body::<E, true>(plan, crt, prod, stride, read, t0, t, local, frac);
        }
        // SAFETY: CPU supports AVX2 and FMA.
        return unsafe { wide(plan, crt, prod, stride, read, t0, t, local, frac) };
    }
    body::<E, NATIVE_FMA>(plan, crt, prod, stride, read, t0, t, local, frac);
}

/// Fill `local` directly in `microgemm` `NR`-panel layout (`(jr/NR) * rows * NR + q * NR + j`)
/// including the final `-round(frac)` row at `q = kp`, so `gemm_prepacked_crt`
/// runs directly with zero `pack_a_panel` or `pack_b_panel` overhead.
#[allow(clippy::too_many_arguments)]
fn fill_crt_tile_packed<E: ProdElem>(
    plan: &Plan,
    crt: &Crt,
    prod: &[E],
    stride: usize,
    read: &[usize],
    t0: usize,
    t: usize,
    local: &mut [f64],
    frac: &mut [f64],
) {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn body<E: ProdElem, const FMA: bool, const NR: usize>(
        plan: &Plan,
        crt: &Crt,
        prod: &[E],
        stride: usize,
        read: &[usize],
        t0: usize,
        t: usize,
        local: &mut [f64],
        frac: &mut [f64],
    ) {
        let kp = plan.count();
        let rows = kp + 1;
        let panel_stride = rows * NR;
        // Keep `q` outer so each huge `prod[q * stride + t0 .. t0 + t]` row is read
        // sequentially in a single cache-line stream; `local` (~13 KB) stays in L1D.
        if read.is_empty() {
            for q in 0..kp {
                let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                let row = &prod[q * stride + t0..q * stride + t0 + t];
                let mut jr = 0;
                let mut off = q * NR;
                while jr + NR <= t {
                    let dst = &mut local[off..off + NR];
                    let fslice = &mut frac[jr..jr + NR];
                    for j in 0..NR {
                        let v = residue_product_with_fma::<FMA>(row[jr + j].to_f64(), u, p, pinv);
                        dst[j] = v;
                        fslice[j] = if FMA {
                            v.mul_add(pinv, fslice[j])
                        } else {
                            fslice[j] + v * pinv
                        };
                    }
                    jr += NR;
                    off += panel_stride;
                }
                let rn = t - jr;
                if rn > 0 {
                    let dst = &mut local[off..off + NR];
                    let fslice = &mut frac[jr..jr + rn];
                    for j in 0..rn {
                        let v = residue_product_with_fma::<FMA>(row[jr + j].to_f64(), u, p, pinv);
                        dst[j] = v;
                        fslice[j] = if FMA {
                            v.mul_add(pinv, fslice[j])
                        } else {
                            fslice[j] + v * pinv
                        };
                    }
                    for d in &mut dst[rn..NR] {
                        *d = 0.0;
                    }
                }
            }
        } else {
            let rslice = &read[t0..t0 + t];
            for q in 0..kp {
                let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                let row = &prod[q * stride..(q + 1) * stride];
                let mut jr = 0;
                let mut off = q * NR;
                while jr + NR <= t {
                    let dst = &mut local[off..off + NR];
                    let fslice = &mut frac[jr..jr + NR];
                    for j in 0..NR {
                        let v = residue_product_with_fma::<FMA>(
                            row[rslice[jr + j]].to_f64(),
                            u,
                            p,
                            pinv,
                        );
                        dst[j] = v;
                        fslice[j] = if FMA {
                            v.mul_add(pinv, fslice[j])
                        } else {
                            fslice[j] + v * pinv
                        };
                    }
                    jr += NR;
                    off += panel_stride;
                }
                let rn = t - jr;
                if rn > 0 {
                    let dst = &mut local[off..off + NR];
                    let fslice = &mut frac[jr..jr + rn];
                    for j in 0..rn {
                        let v = residue_product_with_fma::<FMA>(
                            row[rslice[jr + j]].to_f64(),
                            u,
                            p,
                            pinv,
                        );
                        dst[j] = v;
                        fslice[j] = if FMA {
                            v.mul_add(pinv, fslice[j])
                        } else {
                            fslice[j] + v * pinv
                        };
                    }
                    for d in &mut dst[rn..NR] {
                        *d = 0.0;
                    }
                }
            }
        }
        let mut jr = 0;
        let mut off = kp * NR;
        while jr + NR <= t {
            let dst = &mut local[off..off + NR];
            let fslice = &frac[jr..jr + NR];
            for j in 0..NR {
                dst[j] = -fast_round_int(fslice[j]);
            }
            jr += NR;
            off += panel_stride;
        }
        let rn = t - jr;
        if rn > 0 {
            let dst = &mut local[off..off + NR];
            let fslice = &frac[jr..jr + rn];
            for j in 0..rn {
                dst[j] = -fast_round_int(fslice[j]);
            }
            for d in &mut dst[rn..NR] {
                *d = 0.0;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        #[target_feature(enable = "avx512f")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn wide512<E: ProdElem>(
            plan: &Plan,
            crt: &Crt,
            prod: &[E],
            stride: usize,
            read: &[usize],
            t0: usize,
            t: usize,
            local: &mut [f64],
            frac: &mut [f64],
        ) {
            use std::arch::x86_64::{
                _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, __m256i, _mm256_loadu_si256,
                _mm512_cvtepi32_pd, _mm512_fmadd_pd, _mm512_fnmadd_pd, _mm512_loadu_pd,
                _mm512_mul_pd, _mm512_roundscale_pd, _mm512_set1_pd, _mm512_set_pd,
                _mm512_storeu_pd, _mm512_xor_pd,
            };
            const NR: usize = 8;
            let kp = plan.count();
            let rows = kp + 1;
            let panel_stride = rows * NR;
            let n_panels = t.div_ceil(NR);
            assert!(frac.len() >= t);
            assert!(local.len() >= n_panels * panel_stride);
            let local_ptr = local.as_mut_ptr();
            let frac_ptr = frac.as_mut_ptr();

            if read.is_empty() {
                for q in 0..kp {
                    let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                    let vp = _mm512_set1_pd(p);
                    let vpinv = _mm512_set1_pd(pinv);
                    let vu = _mm512_set1_pd(u);
                    let row = &prod[q * stride + t0..q * stride + t0 + t];
                    let row_ptr = row.as_ptr();
                    let mut jr = 0usize;
                    let mut off = q * NR;
                    while jr + NR <= t {
                        let x = if E::IS_I32 {
                            _mm512_cvtepi32_pd(unsafe {
                                _mm256_loadu_si256(row_ptr.add(jr) as *const __m256i)
                            })
                        } else {
                            unsafe { _mm512_loadu_pd(row_ptr.add(jr) as *const f64) }
                        };
                        let v = _mm512_mul_pd(x, vu);
                        let qv = _mm512_roundscale_pd::<
                            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                        >(_mm512_mul_pd(v, vpinv));
                        let r = _mm512_fnmadd_pd(qv, vp, v);
                        unsafe { _mm512_storeu_pd(local_ptr.add(off), r) };
                        let f = unsafe { _mm512_loadu_pd(frac_ptr.add(jr)) };
                        let f = _mm512_fmadd_pd(r, vpinv, f);
                        unsafe { _mm512_storeu_pd(frac_ptr.add(jr), f) };
                        jr += NR;
                        off += panel_stride;
                    }
                    let rn = t - jr;
                    if rn > 0 {
                        let dst = &mut local[off..off + NR];
                        let fslice = &mut frac[jr..jr + rn];
                        for j in 0..rn {
                            let v =
                                residue_product_with_fma::<true>(row[jr + j].to_f64(), u, p, pinv);
                            dst[j] = v;
                            fslice[j] = v.mul_add(pinv, fslice[j]);
                        }
                        for d in &mut dst[rn..NR] {
                            *d = 0.0;
                        }
                    }
                }
            } else {
                let rslice = &read[t0..t0 + t];
                for q in 0..kp {
                    let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                    let vp = _mm512_set1_pd(p);
                    let vpinv = _mm512_set1_pd(pinv);
                    let vu = _mm512_set1_pd(u);
                    let row = &prod[q * stride..(q + 1) * stride];
                    let mut jr = 0usize;
                    let mut off = q * NR;
                    while jr + NR <= t {
                        let x = _mm512_set_pd(
                            row[rslice[jr + 7]].to_f64(),
                            row[rslice[jr + 6]].to_f64(),
                            row[rslice[jr + 5]].to_f64(),
                            row[rslice[jr + 4]].to_f64(),
                            row[rslice[jr + 3]].to_f64(),
                            row[rslice[jr + 2]].to_f64(),
                            row[rslice[jr + 1]].to_f64(),
                            row[rslice[jr]].to_f64(),
                        );
                        let v = _mm512_mul_pd(x, vu);
                        let qv = _mm512_roundscale_pd::<
                            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                        >(_mm512_mul_pd(v, vpinv));
                        let r = _mm512_fnmadd_pd(qv, vp, v);
                        unsafe { _mm512_storeu_pd(local_ptr.add(off), r) };
                        let f = unsafe { _mm512_loadu_pd(frac_ptr.add(jr)) };
                        let f = _mm512_fmadd_pd(r, vpinv, f);
                        unsafe { _mm512_storeu_pd(frac_ptr.add(jr), f) };
                        jr += NR;
                        off += panel_stride;
                    }
                    let rn = t - jr;
                    if rn > 0 {
                        let dst = &mut local[off..off + NR];
                        let fslice = &mut frac[jr..jr + rn];
                        for j in 0..rn {
                            let v = residue_product_with_fma::<true>(
                                row[rslice[jr + j]].to_f64(),
                                u,
                                p,
                                pinv,
                            );
                            dst[j] = v;
                            fslice[j] = v.mul_add(pinv, fslice[j]);
                        }
                        for d in &mut dst[rn..NR] {
                            *d = 0.0;
                        }
                    }
                }
            }

            let vneg = _mm512_set1_pd(-0.0);
            let mut jr = 0usize;
            let mut off = kp * NR;
            while jr + NR <= t {
                let f = unsafe { _mm512_loadu_pd(frac_ptr.add(jr)) };
                let rounded =
                    _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(f);
                let neg = _mm512_xor_pd(rounded, vneg);
                unsafe { _mm512_storeu_pd(local_ptr.add(off), neg) };
                jr += NR;
                off += panel_stride;
            }
            let rn = t - jr;
            if rn > 0 {
                let dst = &mut local[off..off + NR];
                let fslice = &frac[jr..jr + rn];
                for j in 0..rn {
                    dst[j] = -fslice[j].round_ties_even();
                }
                for d in &mut dst[rn..NR] {
                    *d = 0.0;
                }
            }
        }
        // SAFETY: CPU supports AVX-512F.
        return unsafe { wide512(plan, crt, prod, stride, read, t0, t, local, frac) };
    }
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn wide_avx2<E: ProdElem>(
            plan: &Plan,
            crt: &Crt,
            prod: &[E],
            stride: usize,
            read: &[usize],
            t0: usize,
            t: usize,
            local: &mut [f64],
            frac: &mut [f64],
        ) {
            use std::arch::x86_64::{
                _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, __m128i, _mm_loadu_si128,
                _mm256_cvtepi32_pd, _mm256_fmadd_pd, _mm256_fnmadd_pd, _mm256_loadu_pd,
                _mm256_mul_pd, _mm256_round_pd, _mm256_set1_pd, _mm256_set_pd, _mm256_storeu_pd,
                _mm256_xor_pd,
            };
            const NR: usize = 4;
            let kp = plan.count();
            let rows = kp + 1;
            let panel_stride = rows * NR;
            let n_panels = t.div_ceil(NR);
            assert!(frac.len() >= t);
            assert!(local.len() >= n_panels * panel_stride);
            let local_ptr = local.as_mut_ptr();
            let frac_ptr = frac.as_mut_ptr();

            if read.is_empty() {
                for q in 0..kp {
                    let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                    let vp = _mm256_set1_pd(p);
                    let vpinv = _mm256_set1_pd(pinv);
                    let vu = _mm256_set1_pd(u);
                    let row = &prod[q * stride + t0..q * stride + t0 + t];
                    let row_ptr = row.as_ptr();
                    let mut jr = 0usize;
                    let mut off = q * NR;
                    while jr + NR <= t {
                        let x = if E::IS_I32 {
                            _mm256_cvtepi32_pd(unsafe {
                                _mm_loadu_si128(row_ptr.add(jr) as *const __m128i)
                            })
                        } else {
                            unsafe { _mm256_loadu_pd(row_ptr.add(jr) as *const f64) }
                        };
                        let w = _mm256_mul_pd(x, vu);
                        let qv = _mm256_round_pd::<
                            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                        >(_mm256_mul_pd(w, vpinv));
                        let v = _mm256_fnmadd_pd(qv, vp, w);
                        unsafe { _mm256_storeu_pd(local_ptr.add(off), v) };
                        let f = unsafe { _mm256_loadu_pd(frac_ptr.add(jr)) };
                        let f = _mm256_fmadd_pd(v, vpinv, f);
                        unsafe { _mm256_storeu_pd(frac_ptr.add(jr), f) };
                        jr += NR;
                        off += panel_stride;
                    }
                    let rn = t - jr;
                    if rn > 0 {
                        let dst = &mut local[off..off + NR];
                        let fslice = &mut frac[jr..jr + rn];
                        for j in 0..rn {
                            let v =
                                residue_product_with_fma::<true>(row[jr + j].to_f64(), u, p, pinv);
                            dst[j] = v;
                            fslice[j] = v.mul_add(pinv, fslice[j]);
                        }
                        for d in &mut dst[rn..NR] {
                            *d = 0.0;
                        }
                    }
                }
            } else {
                let rslice = &read[t0..t0 + t];
                for q in 0..kp {
                    let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                    let vp = _mm256_set1_pd(p);
                    let vpinv = _mm256_set1_pd(pinv);
                    let vu = _mm256_set1_pd(u);
                    let row = &prod[q * stride..(q + 1) * stride];
                    let mut jr = 0usize;
                    let mut off = q * NR;
                    while jr + NR <= t {
                        let x = _mm256_set_pd(
                            row[rslice[jr + 3]].to_f64(),
                            row[rslice[jr + 2]].to_f64(),
                            row[rslice[jr + 1]].to_f64(),
                            row[rslice[jr]].to_f64(),
                        );
                        let w = _mm256_mul_pd(x, vu);
                        let qv = _mm256_round_pd::<
                            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                        >(_mm256_mul_pd(w, vpinv));
                        let v = _mm256_fnmadd_pd(qv, vp, w);
                        unsafe { _mm256_storeu_pd(local_ptr.add(off), v) };
                        let f = unsafe { _mm256_loadu_pd(frac_ptr.add(jr)) };
                        let f = _mm256_fmadd_pd(v, vpinv, f);
                        unsafe { _mm256_storeu_pd(frac_ptr.add(jr), f) };
                        jr += NR;
                        off += panel_stride;
                    }
                    let rn = t - jr;
                    if rn > 0 {
                        let dst = &mut local[off..off + NR];
                        let fslice = &mut frac[jr..jr + rn];
                        for j in 0..rn {
                            let v = residue_product_with_fma::<true>(
                                row[rslice[jr + j]].to_f64(),
                                u,
                                p,
                                pinv,
                            );
                            dst[j] = v;
                            fslice[j] = v.mul_add(pinv, fslice[j]);
                        }
                        for d in &mut dst[rn..NR] {
                            *d = 0.0;
                        }
                    }
                }
            }

            let vneg = _mm256_set1_pd(-0.0);
            let mut jr = 0usize;
            let mut off = kp * NR;
            while jr + NR <= t {
                let f = unsafe { _mm256_loadu_pd(frac_ptr.add(jr)) };
                let rounded =
                    _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(f);
                let neg = _mm256_xor_pd(rounded, vneg);
                unsafe { _mm256_storeu_pd(local_ptr.add(off), neg) };
                jr += NR;
                off += panel_stride;
            }
            let rn = t - jr;
            if rn > 0 {
                let dst = &mut local[off..off + NR];
                let fslice = &frac[jr..jr + rn];
                for j in 0..rn {
                    dst[j] = -fslice[j].round_ties_even();
                }
                for d in &mut dst[rn..NR] {
                    *d = 0.0;
                }
            }
        }
        // SAFETY: CPU supports AVX2 and FMA.
        return unsafe { wide_avx2(plan, crt, prod, stride, read, t0, t, local, frac) };
    }
    body::<E, NATIVE_FMA, 4>(plan, crt, prod, stride, read, t0, t, local, frac);
}

/// Evaluate `y = table_t * local^T` for one CRT output tile (`t <= CRT_TILE`),
/// using zero-pack prepacked microgemm whenever `crt.table_packed` is populated.
#[allow(clippy::too_many_arguments)]
fn eval_crt_tile(
    plan: &Plan,
    crt: &Crt,
    prod: ProdSlice<'_>,
    stride: usize,
    read: &[usize],
    t0: usize,
    t: usize,
    local: &mut [f64],
    frac: &mut [f64],
    y: &mut [f64],
) {
    let (kp, rows, chunks) = (plan.count(), plan.count() + 1, crt.chunks);
    frac[..t].fill(0.0);
    if !crt.table_packed.is_empty() {
        match prod {
            ProdSlice::F64(s) => fill_crt_tile_packed(plan, crt, s, stride, read, t0, t, local, frac),
            ProdSlice::I32(s) => fill_crt_tile_packed(plan, crt, s, stride, read, t0, t, local, frac),
        }
        microgemm::gemm_prepacked_crt(chunks, t, rows, &crt.table_packed, local, y, chunks);
    } else {
        match prod {
            ProdSlice::F64(s) => fill_crt_tile(plan, crt, s, stride, read, t0, t, local, frac),
            ProdSlice::I32(s) => fill_crt_tile(plan, crt, s, stride, read, t0, t, local, frac),
        }
        for (d, &f) in local[kp * t..rows * t].iter_mut().zip(&frac[..t]) {
            *d = -fast_round_int(f);
        }
        int_gemm(b'N', b'T', chunks, t, rows, &crt.table_t, chunks, local, t, y, chunks);
    }
}

/// Non-generic tiled CRT reconstruction shared by every `MpFloat<N>` width.
pub(super) fn crt_tiled_raw(
    plan: &Plan,
    prod: ProdSlice<'_>,
    stride: usize,
    read: &[usize],
    outputs: std::ops::Range<usize>,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    let crt = crt_constants(plan);
    crt_tiled_raw_with_crt(plan, &crt, prod, stride, read, outputs, emit)
}

#[allow(clippy::too_many_arguments)]
fn crt_tiled_raw_with_crt(
    plan: &Plan,
    crt: &Crt,
    prod: ProdSlice<'_>,
    stride: usize,
    read: &[usize],
    outputs: std::ops::Range<usize>,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    let (rows, chunks) = (plan.count() + 1, crt.chunks);
    let nr = microgemm::crt_nr();
    let mut local = take_scratch(CRT_TILE.div_ceil(nr) * nr * rows);
    let mut y = take_scratch(CRT_TILE * chunks);
    let mut frac = take_scratch(CRT_TILE);
    #[cfg(target_arch = "x86_64")]
    let use_batch8 =
        chunks >= 8 && (20..=25).contains(&crt.width) && crate::algebra::has_avx512dq_bmi2();
    // A tile emits complete groups before its tail. Both can borrow the
    // same thread-local buffer because emit consumes the limbs synchronously.
    let ok = crate::algebra::scratch::with_scratch(|mag: &mut Vec<u64>| {
        for t0 in outputs.clone().step_by(CRT_TILE) {
            let t = (outputs.end - t0).min(CRT_TILE);
            eval_crt_tile(plan, crt, prod, stride, read, t0, t, &mut local, &mut frac, &mut y);
            let mut i = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_batch8 {
                while i + 8 <= t {
                    // SAFETY: CPU features checked above. Each group has eight complete outputs.
                    if !unsafe {
                        pack_8_and_emit_avx512dq(
                            &y[i * chunks..(i + 8) * chunks], chunks, crt.width, mag, t0 + i, emit,
                        )
                    } {
                        return false;
                    }
                    i += 8;
                }
            }
            while i < t {
                let Some(negative) = pack_slice(&y[i * chunks..(i + 1) * chunks], crt.width, mag)
                else {
                    return false;
                };
                emit(t0 + i, negative, mag);
                i += 1;
            }
        }
        true
    });
    for v in [local, y, frac] {
        release_buffer(v);
    }
    ok
}

/// Non-generic split tiled CRT reconstruction shared by every `MpFloat<N>` width.
#[allow(clippy::too_many_arguments)]
pub(super) fn crt_tiled_split_raw(
    plan: &Plan,
    prod: ProdSlice<'_>,
    stride: usize,
    read: &[usize],
    total: usize,
    split: &Split<'_>,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    let tiles = total.div_ceil(CRT_TILE);
    let ways = split_ways(split).min(tiles).max(1);
    if ways == 1 {
        return crt_tiled_raw(plan, prod, stride, read, 0..total, emit);
    }
    // Resolve CRT constants once before fanning out across workers, avoiding
    // global `CRT: RwLock` contention from 64–128 parallel workers.
    let crt = crt_constants(plan);
    let failed = std::sync::atomic::AtomicBool::new(false);
    run_ways(split, ways, |w| {
        let (t0, t1) = (w * tiles / ways, (w + 1) * tiles / ways);
        let range = t0 * CRT_TILE..(t1 * CRT_TILE).min(total);
        if !crt_tiled_raw_with_crt(plan, &crt, prod, stride, read, range, emit) {
            failed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    !failed.load(std::sync::atomic::Ordering::Relaxed)
}

/// CRT of every prime's reduced product at once: `prod[q·stride + r]` holds
/// prime `q`'s residue of output `i`, read at `r = read[i]` (or `r = i` when
/// `read` is empty), for `i` in `outputs`; `write(i, value)` receives each
/// rounded output.
#[cfg(test)]
pub(super) fn crt_tiled<const N: usize, R>(
    plan: &Plan,
    prod: &[R],
    stride: usize,
    read: &[usize],
    outputs: std::ops::Range<usize>,
    scale: i64,
    write: &(impl Fn(usize, F<N>) + Sync),
) -> bool
where
    [R]: IntoProdSlice,
{
    crt_tiled_raw(plan, prod.as_prod_slice(), stride, read, outputs, &|i, negative, mag| {
        write(i, scaled_float(negative, mag, scale));
    })
}

/// [`crt_tiled`] over outputs `0..total`, whole tiles shared over the
/// split's ways.
#[allow(clippy::too_many_arguments)]
pub(super) fn crt_tiled_split<const N: usize, R>(
    plan: &Plan,
    prod: &[R],
    stride: usize,
    read: &[usize],
    total: usize,
    scale: i64,
    split: &Split<'_>,
    write: &(impl Fn(usize, F<N>) + Sync),
) -> bool
where
    [R]: IntoProdSlice,
{
    crt_tiled_split_raw(plan, prod.as_prod_slice(), stride, read, total, split, &|i, negative, mag| {
        write(i, scaled_float(negative, mag, scale));
    })
}

pub(super) fn crt(plan: &Plan) -> Crt {
    let kp = plan.count();
    let mut modulus = vec![1u64];
    for &p in &plan.primes {
        mul_word(&mut modulus, p);
    }
    // (K+1)·2^(bits-1)·2^width < 2^53.
    let width =
        (EXACT_BITS - 0.5 - (plan.bits - 1) as f64 - ((kp + 1) as f64).log2()).floor() as u32;
    let total_bits = modulus.len() * 64;
    let chunks = total_bits.div_ceil(width as usize) + 1;
    let rows = kp + 1;
    let mut table = vec![0.0f64; rows * chunks];
    let mut u = Vec::with_capacity(kp);
    for (q, &p) in plan.primes.iter().enumerate() {
        let cofactor = div_word(&modulus, p);
        u.push(symmetric(inverse(rem_word(&cofactor, p), p), p));
        for (l, column) in table.chunks_mut(rows).enumerate() {
            let start = (l * width as usize) as i64;
            column[q] = bits_at(&cofactor, start, width) as f64;
        }
    }
    for (l, column) in table.chunks_mut(rows).enumerate() {
        let start = (l * width as usize) as i64;
        column[kp] = bits_at(&modulus, start, width) as f64;
    }
    let (table_t, table_packed) = if chunks <= microgemm::CRT_MC && rows <= microgemm::CRT_KC {
        let mut tmp_t = vec![0.0f64; chunks * rows];
        for l in 0..chunks {
            let col = &table[l * rows..(l + 1) * rows];
            for r in 0..rows {
                tmp_t[l + r * chunks] = col[r];
            }
        }
        (
            Vec::new(),
            microgemm::pack_a_full(chunks, rows, &tmp_t, chunks),
        )
    } else {
        let mut table_t = vec![0.0f64; chunks * rows];
        for l in 0..chunks {
            let col = &table[l * rows..(l + 1) * rows];
            for r in 0..rows {
                table_t[l + r * chunks] = col[r];
            }
        }
        (table_t, Vec::new())
    };
    Crt {
        u,
        table,
        table_t,
        table_packed,
        width,
        chunks,
    }
}

pub(super) fn mul_word(x: &mut Vec<u64>, m: u64) {
    let mut carry = 0u128;
    for limb in x.iter_mut() {
        let cur = *limb as u128 * m as u128 + carry;
        *limb = cur as u64;
        carry = cur >> 64;
    }
    if carry != 0 {
        x.push(carry as u64);
    }
}

pub(super) fn div_word(x: &[u64], d: u64) -> Vec<u64> {
    let mut out = vec![0u64; x.len()];
    let mut rem = 0u128;
    for i in (0..x.len()).rev() {
        let cur = (rem << 64) | x[i] as u128;
        out[i] = (cur / d as u128) as u64;
        rem = cur % d as u128;
    }
    out
}

pub(super) fn rem_word(x: &[u64], d: u64) -> u64 {
    let mut rem = 0u128;
    for &limb in x.iter().rev() {
        rem = ((rem << 64) | limb as u128) % d as u128;
    }
    rem as u64
}

#[inline(always)]
unsafe fn pack_step(
    v: i64,
    width: u32,
    mask: i64,
    ptr: *mut u64,
    written: &mut usize,
    carry: &mut i64,
    acc: &mut u64,
    filled: &mut u32,
) {
    // |v| < 2^53 and |carry| < 2^(53-width+1): i64 never overflows.
    let t = v + *carry;
    *carry = t >> width;
    let d = (t & mask) as u64;
    let f = *filled;
    let cur = *acc | (d << f);
    let next = f + width;
    if next >= 64 {
        // SAFETY: at most `nbits / 64` full limbs are emitted, strictly below `out_len`.
        unsafe { *ptr.add(*written) = cur };
        *written += 1;
        // Since `width < 64` and `f + width >= 64`, `f >= 1`, so `64 - f` is in `1..=63`.
        *acc = d >> (64 - f);
        *filled = next - 64;
    } else {
        *acc = cur;
        *filled = next;
    }
}

/// Compile-time-width 8-chunk carry propagation + branchless constant-shift byte-packing.
/// Only the add and constant shift depend on the previous carry.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,bmi2")]
unsafe fn pack_loop_avx512dq_const<const W: u32>(
    digits: &[f64],
    ptr: *mut u64,
) -> (usize, u64, i64) {
    use std::arch::x86_64::{_mm512_cvttpd_epi64, _mm512_loadu_pd, _mm512_storeu_si512};
    let chunks = digits.len();
    let mask = (1i64 << W) - 1;
    let mut byte_ptr = ptr as *mut u8;
    let mut carry = 0i64;
    let mut k = 0usize;
    while k + 8 <= chunks {
        let mut vals = [0i64; 8];
        // SAFETY: `k + 8 <= chunks`; CRT digit sums are finite exact integers bounded by |y| < 2^53.
        unsafe {
            let vd = _mm512_loadu_pd(digits.as_ptr().add(k));
            let vi = _mm512_cvttpd_epi64(vd);
            _mm512_storeu_si512(vals.as_mut_ptr().cast(), vi);
        }
        let mut d = [0u64; 8];
        for i in 0..8 {
            let t = vals[i] + carry;
            carry = t >> W;
            d[i] = (t & mask) as u64;
        }
        // SAFETY: `byte_off + (if W <= 24 { 24 } else { 32 }) <= out_len * 8` for `k + 8 <= chunks`
        // and `W in 20..=25` since `out_len = nbits.div_ceil(64) + 1`.
        unsafe {
            match W {
                20 => {
                    let w0 = d[0] | (d[1] << 20) | (d[2] << 40) | (d[3] << 60);
                    let w1 = (d[3] >> 4) | (d[4] << 16) | (d[5] << 36) | (d[6] << 56);
                    let w2 = (d[6] >> 8) | (d[7] << 12);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                21 => {
                    let w0 = d[0] | (d[1] << 21) | (d[2] << 42) | (d[3] << 63);
                    let w1 = (d[3] >> 1) | (d[4] << 20) | (d[5] << 41) | (d[6] << 62);
                    let w2 = (d[6] >> 2) | (d[7] << 19);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                22 => {
                    let w0 = d[0] | (d[1] << 22) | (d[2] << 44);
                    let w1 = (d[2] >> 20) | (d[3] << 2) | (d[4] << 24) | (d[5] << 46);
                    let w2 = (d[5] >> 18) | (d[6] << 4) | (d[7] << 26);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                23 => {
                    let w0 = d[0] | (d[1] << 23) | (d[2] << 46);
                    let w1 = (d[2] >> 18) | (d[3] << 5) | (d[4] << 28) | (d[5] << 51);
                    let w2 = (d[5] >> 13) | (d[6] << 10) | (d[7] << 33);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                24 => {
                    let w0 = d[0] | (d[1] << 24) | (d[2] << 48);
                    let w1 = (d[2] >> 16) | (d[3] << 8) | (d[4] << 32) | (d[5] << 56);
                    let w2 = (d[5] >> 8) | (d[6] << 16) | (d[7] << 40);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                25 => {
                    let w0 = d[0] | (d[1] << 25) | (d[2] << 50);
                    let w1 = (d[2] >> 14) | (d[3] << 11) | (d[4] << 36) | (d[5] << 61);
                    let w2 = (d[5] >> 3) | (d[6] << 22) | (d[7] << 47);
                    let w3 = d[7] >> 17;
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                    (byte_ptr.add(24) as *mut u64).write_unaligned(w3);
                }
                _ => unreachable!(),
            }
            byte_ptr = byte_ptr.add(W as usize);
        }
        k += 8;
    }
    let byte_off = (k / 8) * (W as usize);
    let mut written = byte_off / 8;
    let rem_bytes = byte_off % 8;
    let mut filled = (rem_bytes * 8) as u32;
    let mut acc = 0u64;
    if rem_bytes > 0 {
        let mut tmp = [0u8; 8];
        // SAFETY: all bytes in `0..byte_off` were written above.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (ptr as *const u8).add(written * 8),
                tmp.as_mut_ptr(),
                rem_bytes,
            );
        }
        acc = u64::from_le_bytes(tmp);
    }
    while k < chunks {
        // SAFETY: `k < chunks`; CRT digit sums are finite exact integers bounded by |y| < 2^53.
        unsafe {
            let v = digits.get_unchecked(k).to_int_unchecked::<i64>();
            pack_step(v, W, mask, ptr, &mut written, &mut carry, &mut acc, &mut filled);
        }
        k += 1;
    }
    (written, acc, carry)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,bmi2")]
unsafe fn pack_loop_avx512dq_bmi2(digits: &[f64], width: u32, ptr: *mut u64) -> (usize, u64, i64) {
    match width {
        20 => return unsafe { pack_loop_avx512dq_const::<20>(digits, ptr) },
        21 => return unsafe { pack_loop_avx512dq_const::<21>(digits, ptr) },
        22 => return unsafe { pack_loop_avx512dq_const::<22>(digits, ptr) },
        23 => return unsafe { pack_loop_avx512dq_const::<23>(digits, ptr) },
        24 => return unsafe { pack_loop_avx512dq_const::<24>(digits, ptr) },
        25 => return unsafe { pack_loop_avx512dq_const::<25>(digits, ptr) },
        _ => {}
    }
    use std::arch::x86_64::{_mm512_cvttpd_epi64, _mm512_loadu_pd, _mm512_storeu_si512};
    let chunks = digits.len();
    let mask = (1i64 << width) - 1;
    let mut written = 0usize;
    let mut carry = 0i64;
    let mut acc = 0u64;
    let mut filled = 0u32;
    let mut k = 0usize;
    while k + 8 <= chunks {
        let mut vals = [0i64; 8];
        // SAFETY: `k + 8 <= chunks`; CRT digit sums are finite exact integers bounded by |y| < 2^53.
        unsafe {
            let vd = _mm512_loadu_pd(digits.as_ptr().add(k));
            let vi = _mm512_cvttpd_epi64(vd);
            _mm512_storeu_si512(vals.as_mut_ptr().cast(), vi);
            for &v in &vals {
                pack_step(v, width, mask, ptr, &mut written, &mut carry, &mut acc, &mut filled);
            }
        }
        k += 8;
    }
    while k < chunks {
        // SAFETY: `k < chunks`; CRT digit sums are finite exact integers bounded by |y| < 2^53.
        unsafe {
            let v = digits.get_unchecked(k).to_int_unchecked::<i64>();
            pack_step(v, width, mask, ptr, &mut written, &mut carry, &mut acc, &mut filled);
        }
        k += 1;
    }
    (written, acc, carry)
}

/// Compile-time-width 8-chunk branchless bit-packer for BMI2 / AVX2 CPUs
/// (e.g. AMD EPYC Zen 2/3 without AVX-512DQ).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn pack_loop_bmi2_const<const W: u32>(
    digits: &[f64],
    ptr: *mut u64,
) -> (usize, u64, i64) {
    let chunks = digits.len();
    let mask = (1i64 << W) - 1;
    let mut byte_ptr = ptr as *mut u8;
    let mut carry = 0i64;
    let mut k = 0usize;
    while k + 8 <= chunks {
        let mut d = [0u64; 8];
        for i in 0..8 {
            // SAFETY: `k + 8 <= chunks`; CRT digit sums are finite exact integers < 2^53.
            let v = unsafe { digits.get_unchecked(k + i).to_int_unchecked::<i64>() };
            let t = v + carry;
            carry = t >> W;
            d[i] = (t & mask) as u64;
        }
        // SAFETY: `byte_off + (if W <= 24 { 24 } else { 32 }) <= out_len * 8`.
        unsafe {
            match W {
                20 => {
                    let w0 = d[0] | (d[1] << 20) | (d[2] << 40) | (d[3] << 60);
                    let w1 = (d[3] >> 4) | (d[4] << 16) | (d[5] << 36) | (d[6] << 56);
                    let w2 = (d[6] >> 8) | (d[7] << 12);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                21 => {
                    let w0 = d[0] | (d[1] << 21) | (d[2] << 42) | (d[3] << 63);
                    let w1 = (d[3] >> 1) | (d[4] << 20) | (d[5] << 41) | (d[6] << 62);
                    let w2 = (d[6] >> 2) | (d[7] << 19);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                22 => {
                    let w0 = d[0] | (d[1] << 22) | (d[2] << 44);
                    let w1 = (d[2] >> 20) | (d[3] << 2) | (d[4] << 24) | (d[5] << 46);
                    let w2 = (d[5] >> 18) | (d[6] << 4) | (d[7] << 26);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                23 => {
                    let w0 = d[0] | (d[1] << 23) | (d[2] << 46);
                    let w1 = (d[2] >> 18) | (d[3] << 5) | (d[4] << 28) | (d[5] << 51);
                    let w2 = (d[5] >> 13) | (d[6] << 10) | (d[7] << 33);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                24 => {
                    let w0 = d[0] | (d[1] << 24) | (d[2] << 48);
                    let w1 = (d[2] >> 16) | (d[3] << 8) | (d[4] << 32) | (d[5] << 56);
                    let w2 = (d[5] >> 8) | (d[6] << 16) | (d[7] << 40);
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                }
                25 => {
                    let w0 = d[0] | (d[1] << 25) | (d[2] << 50);
                    let w1 = (d[2] >> 14) | (d[3] << 11) | (d[4] << 36) | (d[5] << 61);
                    let w2 = (d[5] >> 3) | (d[6] << 22) | (d[7] << 47);
                    let w3 = d[7] >> 17;
                    (byte_ptr as *mut u64).write_unaligned(w0);
                    (byte_ptr.add(8) as *mut u64).write_unaligned(w1);
                    (byte_ptr.add(16) as *mut u64).write_unaligned(w2);
                    (byte_ptr.add(24) as *mut u64).write_unaligned(w3);
                }
                _ => unreachable!(),
            }
            byte_ptr = byte_ptr.add(W as usize);
        }
        k += 8;
    }
    let byte_off = (k / 8) * (W as usize);
    let mut written = byte_off / 8;
    let rem_bytes = byte_off % 8;
    let mut filled = (rem_bytes * 8) as u32;
    let mut acc = 0u64;
    if rem_bytes > 0 {
        let mut tmp = [0u8; 8];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (ptr as *const u8).add(written * 8),
                tmp.as_mut_ptr(),
                rem_bytes,
            );
        }
        acc = u64::from_le_bytes(tmp);
    }
    while k < chunks {
        unsafe {
            let v = digits.get_unchecked(k).to_int_unchecked::<i64>();
            pack_step(v, W, mask, ptr, &mut written, &mut carry, &mut acc, &mut filled);
        }
        k += 1;
    }
    (written, acc, carry)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn pack_loop_bmi2(digits: &[f64], width: u32, ptr: *mut u64) -> (usize, u64, i64) {
    match width {
        20 => return unsafe { pack_loop_bmi2_const::<20>(digits, ptr) },
        21 => return unsafe { pack_loop_bmi2_const::<21>(digits, ptr) },
        22 => return unsafe { pack_loop_bmi2_const::<22>(digits, ptr) },
        23 => return unsafe { pack_loop_bmi2_const::<23>(digits, ptr) },
        24 => return unsafe { pack_loop_bmi2_const::<24>(digits, ptr) },
        25 => return unsafe { pack_loop_bmi2_const::<25>(digits, ptr) },
        _ => {}
    }
    let mask = (1i64 << width) - 1;
    let mut written = 0usize;
    let mut carry = 0i64;
    let mut acc = 0u64;
    let mut filled = 0u32;
    for &y in digits {
        debug_assert!(y.is_finite() && y.abs() < 9007199254740992.0);
        // SAFETY: CRT digit sums are finite exact integers bounded by |y| < 2^53.
        unsafe {
            let v = y.to_int_unchecked::<i64>();
            pack_step(v, width, mask, ptr, &mut written, &mut carry, &mut acc, &mut filled);
        }
    }
    (written, acc, carry)
}

#[inline(always)]
unsafe fn pack_loop_scalar(digits: &[f64], width: u32, ptr: *mut u64) -> (usize, u64, i64) {
    let mask = (1i64 << width) - 1;
    let mut written = 0usize;
    let mut carry = 0i64;
    let mut acc = 0u64;
    let mut filled = 0u32;
    for &y in digits {
        debug_assert!(y.is_finite() && y.abs() < 9007199254740992.0);
        // SAFETY: CRT digit sums are finite exact integers bounded by |y| < 2^53.
        unsafe {
            let v = y.to_int_unchecked::<i64>();
            pack_step(v, width, mask, ptr, &mut written, &mut carry, &mut acc, &mut filled);
        }
    }
    (written, acc, carry)
}

/// Cross-output 8-wide AVX-512DQ carry propagation and SIMD bit-packing for
/// 8 consecutive CRT outputs (`y_base[lane * chunks .. (lane + 1) * chunks]`).
///
/// Processes 8×8 blocks (8 outputs × 8 chunks): converts `f64 -> i64` via
/// `_mm512_cvttpd_epi64`, transposes 8×8 in registers so each ZMM lane holds
/// one output, propagates the carries in parallel, and packs the
/// resulting 8 `W`-bit digits directly in SIMD into 3 (`W <= 24`) or 4
/// (`W == 25`) `u64` words per output without a second 8×8 transpose.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,bmi2")]
unsafe fn pack_8_outputs_avx512dq_const<const W: u32>(
    y_base: *const f64,
    chunks: usize,
    out_len: usize,
    batch_buf: *mut u64,
) -> ([usize; 8], [u64; 8], [i64; 8]) {
    use std::arch::x86_64::{
        _mm512_add_epi64, _mm512_and_si512, _mm512_cvttpd_epi64, _mm512_loadu_pd,
        _mm512_or_si512, _mm512_set1_epi64, _mm512_setzero_si512, _mm512_shuffle_i64x2,
        _mm512_slli_epi64, _mm512_srai_epi64, _mm512_srli_epi64, _mm512_storeu_si512,
        _mm512_ternarylogic_epi64, _mm512_unpackhi_epi64, _mm512_unpacklo_epi64,
    };
    let mask_i64 = (1i64 << W) - 1;
    let mask_v = _mm512_set1_epi64(mask_i64);
    let mut carry = _mm512_setzero_si512();
    let mut byte_ptrs = [std::ptr::null_mut::<u8>(); 8];
    for lane in 0..8 {
        // SAFETY: `batch_buf` has capacity >= `8 * out_len`.
        byte_ptrs[lane] = unsafe { batch_buf.add(lane * out_len) as *mut u8 };
    }
    let mut k = 0usize;
    while k + 8 <= chunks {
        // SAFETY: `y_base` has `8 * chunks` valid `f64`s and `k + 8 <= chunks`.
        let (c0, c1, c2, c3, c4, c5, c6, c7) = unsafe {
            let r0 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(k)));
            let r1 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(chunks + k)));
            let r2 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(2 * chunks + k)));
            let r3 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(3 * chunks + k)));
            let r4 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(4 * chunks + k)));
            let r5 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(5 * chunks + k)));
            let r6 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(6 * chunks + k)));
            let r7 = _mm512_cvttpd_epi64(_mm512_loadu_pd(y_base.add(7 * chunks + k)));

            // Stage 1: interleave pairs of rows at 64-bit granularity.
            let t0 = _mm512_unpacklo_epi64(r0, r1);
            let t1 = _mm512_unpackhi_epi64(r0, r1);
            let t2 = _mm512_unpacklo_epi64(r2, r3);
            let t3 = _mm512_unpackhi_epi64(r2, r3);
            let t4 = _mm512_unpacklo_epi64(r4, r5);
            let t5 = _mm512_unpackhi_epi64(r4, r5);
            let t6 = _mm512_unpacklo_epi64(r6, r7);
            let t7 = _mm512_unpackhi_epi64(r6, r7);

            // Stage 2: 128-bit lane shuffles.
            let u0 = _mm512_shuffle_i64x2::<0x88>(t0, t2);
            let u2 = _mm512_shuffle_i64x2::<0xDD>(t0, t2);
            let u1 = _mm512_shuffle_i64x2::<0x88>(t1, t3);
            let u3 = _mm512_shuffle_i64x2::<0xDD>(t1, t3);
            let u4 = _mm512_shuffle_i64x2::<0x88>(t4, t6);
            let u6 = _mm512_shuffle_i64x2::<0xDD>(t4, t6);
            let u5 = _mm512_shuffle_i64x2::<0x88>(t5, t7);
            let u7 = _mm512_shuffle_i64x2::<0xDD>(t5, t7);

            // Stage 3: complete 8×8 transpose; `c_t[lane]` = chunk `k + t` of output `lane`.
            (
                _mm512_shuffle_i64x2::<0x88>(u0, u4),
                _mm512_shuffle_i64x2::<0x88>(u1, u5),
                _mm512_shuffle_i64x2::<0x88>(u2, u6),
                _mm512_shuffle_i64x2::<0x88>(u3, u7),
                _mm512_shuffle_i64x2::<0xDD>(u0, u4),
                _mm512_shuffle_i64x2::<0xDD>(u1, u5),
                _mm512_shuffle_i64x2::<0xDD>(u2, u6),
                _mm512_shuffle_i64x2::<0xDD>(u3, u7),
            )
        };

        // 8-output-parallel carry propagation.
        let s0 = _mm512_add_epi64(c0, carry);
        let d0 = _mm512_and_si512(s0, mask_v);
        carry = _mm512_srai_epi64(s0, W);

        let s1 = _mm512_add_epi64(c1, carry);
        let d1 = _mm512_and_si512(s1, mask_v);
        carry = _mm512_srai_epi64(s1, W);

        let s2 = _mm512_add_epi64(c2, carry);
        let d2 = _mm512_and_si512(s2, mask_v);
        carry = _mm512_srai_epi64(s2, W);

        let s3 = _mm512_add_epi64(c3, carry);
        let d3 = _mm512_and_si512(s3, mask_v);
        carry = _mm512_srai_epi64(s3, W);

        let s4 = _mm512_add_epi64(c4, carry);
        let d4 = _mm512_and_si512(s4, mask_v);
        carry = _mm512_srai_epi64(s4, W);

        let s5 = _mm512_add_epi64(c5, carry);
        let d5 = _mm512_and_si512(s5, mask_v);
        carry = _mm512_srai_epi64(s5, W);

        let s6 = _mm512_add_epi64(c6, carry);
        let d6 = _mm512_and_si512(s6, mask_v);
        carry = _mm512_srai_epi64(s6, W);

        let s7 = _mm512_add_epi64(c7, carry);
        let d7 = _mm512_and_si512(s7, mask_v);
        carry = _mm512_srai_epi64(s7, W);

        // SIMD 8-chunk bit-packing across all 8 outputs simultaneously.
        let (w0, w1, w2, w3) = match W {
            20 => (
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        d0,
                        _mm512_slli_epi64(d1, 20),
                        _mm512_slli_epi64(d2, 40),
                    ),
                    _mm512_slli_epi64(d3, 60),
                ),
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        _mm512_srli_epi64(d3, 4),
                        _mm512_slli_epi64(d4, 16),
                        _mm512_slli_epi64(d5, 36),
                    ),
                    _mm512_slli_epi64(d6, 56),
                ),
                _mm512_or_si512(_mm512_srli_epi64(d6, 8), _mm512_slli_epi64(d7, 12)),
                _mm512_setzero_si512(),
            ),
            21 => (
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        d0,
                        _mm512_slli_epi64(d1, 21),
                        _mm512_slli_epi64(d2, 42),
                    ),
                    _mm512_slli_epi64(d3, 63),
                ),
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        _mm512_srli_epi64(d3, 1),
                        _mm512_slli_epi64(d4, 20),
                        _mm512_slli_epi64(d5, 41),
                    ),
                    _mm512_slli_epi64(d6, 62),
                ),
                _mm512_or_si512(_mm512_srli_epi64(d6, 2), _mm512_slli_epi64(d7, 19)),
                _mm512_setzero_si512(),
            ),
            22 => (
                _mm512_ternarylogic_epi64::<0xFE>(
                    d0,
                    _mm512_slli_epi64(d1, 22),
                    _mm512_slli_epi64(d2, 44),
                ),
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        _mm512_srli_epi64(d2, 20),
                        _mm512_slli_epi64(d3, 2),
                        _mm512_slli_epi64(d4, 24),
                    ),
                    _mm512_slli_epi64(d5, 46),
                ),
                _mm512_ternarylogic_epi64::<0xFE>(
                    _mm512_srli_epi64(d5, 18),
                    _mm512_slli_epi64(d6, 4),
                    _mm512_slli_epi64(d7, 26),
                ),
                _mm512_setzero_si512(),
            ),
            23 => (
                _mm512_ternarylogic_epi64::<0xFE>(
                    d0,
                    _mm512_slli_epi64(d1, 23),
                    _mm512_slli_epi64(d2, 46),
                ),
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        _mm512_srli_epi64(d2, 18),
                        _mm512_slli_epi64(d3, 5),
                        _mm512_slli_epi64(d4, 28),
                    ),
                    _mm512_slli_epi64(d5, 51),
                ),
                _mm512_ternarylogic_epi64::<0xFE>(
                    _mm512_srli_epi64(d5, 13),
                    _mm512_slli_epi64(d6, 10),
                    _mm512_slli_epi64(d7, 33),
                ),
                _mm512_setzero_si512(),
            ),
            24 => (
                _mm512_ternarylogic_epi64::<0xFE>(
                    d0,
                    _mm512_slli_epi64(d1, 24),
                    _mm512_slli_epi64(d2, 48),
                ),
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        _mm512_srli_epi64(d2, 16),
                        _mm512_slli_epi64(d3, 8),
                        _mm512_slli_epi64(d4, 32),
                    ),
                    _mm512_slli_epi64(d5, 56),
                ),
                _mm512_ternarylogic_epi64::<0xFE>(
                    _mm512_srli_epi64(d5, 8),
                    _mm512_slli_epi64(d6, 16),
                    _mm512_slli_epi64(d7, 40),
                ),
                _mm512_setzero_si512(),
            ),
            25 => (
                _mm512_ternarylogic_epi64::<0xFE>(
                    d0,
                    _mm512_slli_epi64(d1, 25),
                    _mm512_slli_epi64(d2, 50),
                ),
                _mm512_or_si512(
                    _mm512_ternarylogic_epi64::<0xFE>(
                        _mm512_srli_epi64(d2, 14),
                        _mm512_slli_epi64(d3, 11),
                        _mm512_slli_epi64(d4, 36),
                    ),
                    _mm512_slli_epi64(d5, 61),
                ),
                _mm512_ternarylogic_epi64::<0xFE>(
                    _mm512_srli_epi64(d5, 3),
                    _mm512_slli_epi64(d6, 22),
                    _mm512_slli_epi64(d7, 47),
                ),
                _mm512_srli_epi64(d7, 17),
            ),
            _ => unreachable!(),
        };

        let mut w0a = [0u64; 8];
        let mut w1a = [0u64; 8];
        let mut w2a = [0u64; 8];
        let mut w3a = [0u64; 8];
        // SAFETY: stack arrays have 8 u64 elements; `byte_ptrs[lane]` has >= 24 (or 32 for W==25) bytes remaining.
        unsafe {
            _mm512_storeu_si512(w0a.as_mut_ptr().cast(), w0);
            _mm512_storeu_si512(w1a.as_mut_ptr().cast(), w1);
            _mm512_storeu_si512(w2a.as_mut_ptr().cast(), w2);
            if W == 25 {
                _mm512_storeu_si512(w3a.as_mut_ptr().cast(), w3);
            }
            for lane in 0..8 {
                let bp = byte_ptrs[lane];
                (bp as *mut u64).write_unaligned(w0a[lane]);
                (bp.add(8) as *mut u64).write_unaligned(w1a[lane]);
                (bp.add(16) as *mut u64).write_unaligned(w2a[lane]);
                if W == 25 {
                    (bp.add(24) as *mut u64).write_unaligned(w3a[lane]);
                }
                byte_ptrs[lane] = bp.add(W as usize);
            }
        }
        k += 8;
    }

    let mut carries = [0i64; 8];
    // SAFETY: `carries` has 8 i64 elements.
    unsafe { _mm512_storeu_si512(carries.as_mut_ptr().cast(), carry) };

    let byte_off = (k / 8) * (W as usize);
    let init_written = byte_off / 8;
    let rem_bytes = byte_off % 8;
    let init_filled = (rem_bytes * 8) as u32;
    let mut written_arr = [init_written; 8];
    let mut acc_arr = [0u64; 8];
    for lane in 0..8 {
        let out_ptr = unsafe { batch_buf.add(lane * out_len) };
        let mut written = init_written;
        let mut filled = init_filled;
        let mut acc = 0u64;
        if rem_bytes > 0 {
            let mut tmp = [0u8; 8];
            // SAFETY: all bytes in `0..byte_off` were written above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (out_ptr as *const u8).add(written * 8),
                    tmp.as_mut_ptr(),
                    rem_bytes,
                );
            }
            acc = u64::from_le_bytes(tmp);
        }
        let mut carry_l = carries[lane];
        let mut rk = k;
        while rk < chunks {
            // SAFETY: `rk < chunks`; CRT digit sums are finite exact integers bounded by |y| < 2^53.
            unsafe {
                let v = (*y_base.add(lane * chunks + rk)).to_int_unchecked::<i64>();
                pack_step(v, W, mask_i64, out_ptr, &mut written, &mut carry_l, &mut acc, &mut filled);
            }
            rk += 1;
        }
        written_arr[lane] = written;
        acc_arr[lane] = acc;
        carries[lane] = carry_l;
    }
    (written_arr, acc_arr, carries)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,bmi2")]
unsafe fn pack_8_and_emit_avx512dq(
    digits8: &[f64],
    chunks: usize,
    width: u32,
    batch_buf: &mut Vec<u64>,
    base_out: usize,
    emit: &(dyn Fn(usize, bool, &[u64]) + Sync),
) -> bool {
    debug_assert_eq!(digits8.len(), 8 * chunks);
    let nbits = width as usize * chunks;
    let out_len = nbits.div_ceil(64) + 1;
    let total_words = 8 * out_len;
    if batch_buf.len() < total_words {
        batch_buf.resize(total_words, 0);
    }
    let buf_ptr = batch_buf.as_mut_ptr();
    let y_base = digits8.as_ptr();
    let (written_arr, acc_arr, carry_arr) = match width {
        20 => unsafe { pack_8_outputs_avx512dq_const::<20>(y_base, chunks, out_len, buf_ptr) },
        21 => unsafe { pack_8_outputs_avx512dq_const::<21>(y_base, chunks, out_len, buf_ptr) },
        22 => unsafe { pack_8_outputs_avx512dq_const::<22>(y_base, chunks, out_len, buf_ptr) },
        23 => unsafe { pack_8_outputs_avx512dq_const::<23>(y_base, chunks, out_len, buf_ptr) },
        24 => unsafe { pack_8_outputs_avx512dq_const::<24>(y_base, chunks, out_len, buf_ptr) },
        25 => unsafe { pack_8_outputs_avx512dq_const::<25>(y_base, chunks, out_len, buf_ptr) },
        _ => unreachable!(),
    };
    for (lane, slice) in batch_buf[..total_words].chunks_exact_mut(out_len).enumerate() {
        debug_assert_eq!(written_arr[lane], nbits / 64);
        slice[written_arr[lane]] = acc_arr[lane];
        let Some(len) = finish_pack(slice, nbits, carry_arr[lane]) else {
            return false;
        };
        emit(base_out + lane, carry_arr[lane] == -1, &slice[..len]);
    }
    true
}

/// Convert the low `nbits` of a signed result to magnitude in place.
/// Reject values outside (-2^nbits, 2^nbits), including the lower endpoint
/// which would otherwise appear to be negative zero.
#[inline]
fn finish_pack(words: &mut [u64], nbits: usize, carry: i64) -> Option<usize> {
    let mut len = nbits.div_ceil(64);
    match carry {
        0 => {}
        -1 => {
            let mut c = 1u64;
            for limb in &mut words[..len] {
                let (v, overflow) = (!*limb).overflowing_add(c);
                *limb = v;
                c = u64::from(overflow);
            }
            if nbits % 64 != 0 {
                words[len - 1] &= (1u64 << (nbits % 64)) - 1;
            }
        }
        _ => return None,
    }
    while len > 0 && words[len - 1] == 0 {
        len -= 1;
    }
    (carry == 0 || len != 0).then_some(len)
}

/// Pack signed base-`2^width` digit sums into sign and magnitude limbs.
/// Returns `None` if the value does not fit the digit range.
pub(super) fn pack_slice(digits: &[f64], width: u32, mag: &mut Vec<u64>) -> Option<bool> {
    debug_assert!(width > 0 && width < 64);
    let chunks = digits.len();
    let nbits = width as usize * chunks;
    let out_len = nbits.div_ceil(64) + 1;
    mag.clear();
    mag.reserve(out_len);
    let ptr = mag.as_mut_ptr();
    #[cfg(target_arch = "x86_64")]
    let (written, acc, carry) = if crate::algebra::has_avx512dq_bmi2() {
        // SAFETY: CPU supports AVX-512F, AVX-512DQ, and BMI2; `mag` has capacity >= `out_len`.
        unsafe { pack_loop_avx512dq_bmi2(digits, width, ptr) }
    } else if crate::algebra::has_bmi2() {
        // SAFETY: CPU supports BMI2; `mag` has capacity >= `out_len`.
        unsafe { pack_loop_bmi2(digits, width, ptr) }
    } else {
        // SAFETY: `mag` has capacity >= `out_len`.
        unsafe { pack_loop_scalar(digits, width, ptr) }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (written, acc, carry) = unsafe { pack_loop_scalar(digits, width, ptr) };
    debug_assert_eq!(written, nbits / 64);
    // SAFETY: the kernel initialized `written` full words and reserved
    // at least one extra word, including for unaligned vector stores.
    unsafe {
        *ptr.add(written) = acc;
        mag.set_len(written + 1);
    }
    let len = finish_pack(mag, nbits, carry)?;
    mag.truncate(len);
    Some(carry == -1)
}

/// `(row, column)` of entry `o` of a column-major packed upper triangle.
pub(super) fn packed_entry(o: usize) -> (usize, usize) {
    let mut c = (((8 * o + 1) as f64).sqrt() as usize).saturating_sub(1) / 2;
    while c * (c + 1) / 2 > o {
        c -= 1;
    }
    while (c + 1) * (c + 2) / 2 <= o {
        c += 1;
    }
    (o - c * (c + 1) / 2, c)
}

/// Shared exact upper-triangle accumulator across exponent-window groups.
/// Each chunk of `CHUNK_SIZE` packed upper outputs is guarded by its own mutex,
/// and each output holds signed 64-bit-aligned partial sums relative to `base`.
pub(super) struct ChunkedSlots {
    m: usize,
    // The packed residue table only covers these complete output columns.
    pub(super) columns: std::ops::Range<usize>,
    pub(super) outputs: usize,
    base: i64,
    base128: i128,
    slots_per: usize,
    max_slots: usize,
    chunks: Vec<Mutex<Vec<i128>>>,
}

impl ChunkedSlots {
    const CHUNK_SIZE: usize = 256;

    /// Allocate chunked slots for an `m × m` packed upper triangle spanning
    /// `groups`, where each item is `(group_base_exp, plan_total_bits)`.
    /// Returns `None` if exponents overflow or exceed the same budget used
    /// by subsequent windows.
    pub(super) fn new<I>(m: usize, groups: I, split: &Split<'_>, max_slots: usize) -> Option<Self>
    where
        I: Iterator<Item = (i128, usize)> + Clone,
    {
        Self::for_columns(m, 0..m, groups, split, max_slots)
    }

    pub(super) fn for_columns<I>(
        m: usize,
        columns: std::ops::Range<usize>,
        groups: I,
        split: &Split<'_>,
        max_slots: usize,
    ) -> Option<Self>
    where
        I: Iterator<Item = (i128, usize)> + Clone,
    {
        assert!(columns.start <= columns.end && columns.end <= m);
        let base128 = groups.clone().map(|(e, _)| e).min().unwrap_or(0);
        let base = i64::try_from(base128).ok()?;
        let slots_per = Self::width(base128, groups)?;
        let outputs = columns.end * (columns.end + 1) / 2 - columns.start * (columns.start + 1) / 2;
        if slots_per.saturating_mul(outputs) > max_slots {
            return None;
        }
        let n_chunks = outputs.div_ceil(Self::CHUNK_SIZE);
        let alloc = |c: usize| {
            let count = Self::CHUNK_SIZE.min(outputs - c * Self::CHUNK_SIZE);
            Mutex::new(vec![0i128; count * slots_per])
        };
        let chunks = match split {
            Split::Pool(p) if n_chunks >= 64 => {
                p.install(|| (0..n_chunks).into_par_iter().map(alloc).collect())
            }
            _ => (0..n_chunks).map(alloc).collect(),
        };
        Some(Self {
            m,
            columns,
            outputs,
            base,
            base128,
            slots_per,
            max_slots,
            chunks,
        })
    }

    /// Maximum number of upper-triangle entries in this exponent window.
    pub(super) fn capacity(
        groups: impl Iterator<Item = (i128, usize)> + Clone,
        max_slots: usize,
    ) -> Option<usize> {
        let base = groups.clone().map(|(e, _)| e).min().unwrap_or(0);
        i64::try_from(base).ok()?;
        Some(max_slots / Self::width(base, groups)?)
    }

    fn width(base: i128, groups: impl Iterator<Item = (i128, usize)>) -> Option<usize> {
        let mut top = 0;
        for (exp, bits) in groups {
            let shift = usize::try_from(exp - base).ok()?;
            top = top.max(shift.checked_add(bits)?.checked_add(192)?);
        }
        Some(top.div_ceil(64) + 2)
    }

    /// Make room for another panel without rounding earlier contributions.
    /// Lower the origin by whole words so existing signed slots just move.
    /// No worker has access between panel calls.
    pub(super) fn widen<I>(&mut self, groups: I, split: &Split<'_>) -> Option<()>
    where
        I: Iterator<Item = (i128, usize)> + Clone,
    {
        let lo = groups.clone().map(|(e, _)| e).min()?.min(self.base128);
        let pad = usize::try_from(self.base128 - lo).ok()?.div_ceil(64);
        let origin = self.base128 - 64 * pad as i128;
        let old = self.slots_per;
        let width = Self::width(origin, groups)?.max(old.checked_add(pad)?);
        if width == old {
            return Some(());
        }
        if width.saturating_mul(self.outputs) > self.max_slots {
            return None;
        }
        self.base = i64::try_from(origin).ok()?;
        self.base128 = origin;
        self.slots_per = width;
        let expand = |chunk: &mut Mutex<Vec<i128>>| {
            let slots = chunk.get_mut().unwrap();
            let count = slots.len() / old;
            slots.reserve_exact(count * (width - old));
            slots.resize(count * width, 0);
            for i in (0..count).rev() {
                let at = i * width;
                slots.copy_within(i * old..(i + 1) * old, at + pad);
                slots[at..at + pad].fill(0);
                slots[at + pad + old..at + width].fill(0);
            }
        };
        match split {
            Split::Pool(p) if self.chunks.len() >= 64 => {
                p.install(|| self.chunks.par_iter_mut().for_each(expand))
            }
            _ => self.chunks.iter_mut().for_each(expand),
        }
        Some(())
    }

    /// Reconstruct one output chunk `c` from per-prime `i32` residues into
    /// `delta` and add it into `self.chunks[c]`.
    #[allow(clippy::too_many_arguments)]
    fn add_chunk_tiled(
        &self,
        plan: &Plan,
        crt: &Crt,
        prod: &[i32],
        shift: usize,
        c: usize,
        local: &mut [f64],
        y: &mut [f64],
        frac: &mut [f64],
        delta: &mut Vec<i128>,
    ) {
        // A single group only touches the words spanned by its CRT
        // digits. The accumulator can be far wider after other panels.
        let chunks = crt.chunks;
        let start = shift / 64;
        let bit = shift % 64;
        let width = (bit + chunks * crt.width as usize) / 64 + 2;
        debug_assert!(start + width <= self.slots_per);
        let outputs = self.outputs;
        let o0 = c * Self::CHUNK_SIZE;
        let o1 = (o0 + Self::CHUNK_SIZE).min(outputs);
        if o0 >= o1 {
            return;
        }
        let count = o1 - o0;
        delta.resize(Self::CHUNK_SIZE * width, 0);
        let buf = &mut delta[..count * width];

        let tile = frac.len();
        for t0 in (o0..o1).step_by(tile) {
            let t = (o1 - t0).min(tile);
            eval_crt_tile(plan, crt, ProdSlice::I32(prod), outputs, &[], t0, t, local, frac, y);
            for i in 0..t {
                let dest = &mut buf[(t0 - o0 + i) * width..(t0 - o0 + i + 1) * width];
                let digits = &y[i * chunks..(i + 1) * chunks];
                // These integer-valued digits are below 2^53. Summing up to
                // 64 per word, each shifted by at most 63, fits into i128.
                let (mut at, mut bits, mut total) = (0, bit, 0i128);
                for &d in digits {
                    total += (d as i64 as i128) << bits;
                    bits += crt.width as usize;
                    if bits >= 64 {
                        dest[at] = total as u64 as i128;
                        total >>= 64;
                        at += 1;
                        bits -= 64;
                    }
                }
                dest[at] = total as u64 as i128;
                dest[at + 1] = total >> 64;
            }
        }
        let mut guard = self.chunks[c].lock().unwrap();
        for (out, row) in guard
            .chunks_exact_mut(self.slots_per)
            .zip(buf.chunks_exact(width))
        {
            for (d, &v) in out[start..start + width].iter_mut().zip(row) {
                *d += v;
            }
        }
    }

    /// Add a full packed upper-triangle group directly from its per-prime
    /// `i32` residue table (`prod[q * outputs + o]`) using L1-resident
    /// `CRT_TILE` reconstruction into a lock-free local chunk delta before
    /// merging into each chunk mutex. Avoids allocating an `outputs × chunks`
    /// `CrtAccumulator` per group and keeps mutex hold times minimal.
    pub(super) fn add_full_tiled(
        &self,
        plan: &Plan,
        prod: &[i32],
        exp128: i128,
        worker_id: usize,
        delta: &mut Vec<i128>,
    ) {
        debug_assert!(exp128 >= self.base128);
        let n_chunks = self.chunks.len();
        if n_chunks == 0 {
            return;
        }
        let shift = (exp128 - self.base128) as usize;
        let crt = crt_constants(plan);
        let (rows, chunks) = (plan.count() + 1, crt.chunks);
        let mut local = take_scratch(CRT_TILE * rows);
        let mut y = take_scratch(CRT_TILE * chunks);
        let mut frac = take_scratch(CRT_TILE);
        for step in 0..n_chunks {
            let c = (worker_id + step) % n_chunks;
            self.add_chunk_tiled(
                plan, &crt, prod, shift, c, &mut local, &mut y, &mut frac, delta,
            );
        }
        for v in [local, y, frac] {
            release_buffer(v);
        }
    }

    /// Parallel version of [`Self::add_full_tiled`] for a single group's packed
    /// `i32` residue table: partitions output chunks disjointly across `split`
    /// within one team. Concurrent groups share only the final chunk
    /// additions, after the per-prime conversion has finished.
    pub(super) fn add_full_tiled_split(
        &self,
        plan: &Plan,
        prod: &[i32],
        exp128: i128,
        split: &Split<'_>,
    ) {
        debug_assert!(exp128 >= self.base128);
        let n_chunks = self.chunks.len();
        if n_chunks == 0 {
            return;
        }
        let shift = (exp128 - self.base128) as usize;
        // Reconstruct half a chunk at a time to reuse each prime's table row.
        const ROW_TILE: usize = 128;
        let crt = crt_constants(plan);
        let (rows, chunks) = (plan.count() + 1, crt.chunks);
        // Stagger starting chunk across concurrent teams so 64-core row groups
        // don't convoy on `chunks[0]`, `chunks[1]`, ... in lockstep.
        static TEAM_STAGGER: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        let stagger = TEAM_STAGGER.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % n_chunks;
        let ways = split_ways(split).min(n_chunks).max(1);
        run_ways(split, ways, |w| {
            let c0 = w * n_chunks / ways;
            let c1 = (w + 1) * n_chunks / ways;
            let mut local = take_scratch(ROW_TILE * rows);
            let mut y = take_scratch(ROW_TILE * chunks);
            let mut frac = take_scratch(ROW_TILE);
            let mut delta = Vec::new();
            for c in c0..c1 {
                let chunk_idx = (c + stagger) % n_chunks;
                self.add_chunk_tiled(
                    plan, &crt, prod, shift, chunk_idx, &mut local, &mut y, &mut frac, &mut delta,
                );
            }
            for v in [local, y, frac] {
                release_buffer(v);
            }
        });
    }

    /// Add a full packed upper-triangle group accumulator at `exp128`.
    pub(super) fn add_full(
        &self,
        acc: CrtAccumulator<'_>,
        plan: &Plan,
        exp128: i128,
        worker_id: usize,
    ) {
        debug_assert!(exp128 >= self.base128);
        let shift = (exp128 - self.base128) as usize;
        acc.accumulate_chunks_full(
            plan,
            shift,
            &self.chunks,
            Self::CHUNK_SIZE,
            self.slots_per,
            worker_id,
        );
    }

    /// Add a column-subset upper-triangle group accumulator at `exp128`.
    pub(super) fn add_columns(
        &self,
        acc: CrtAccumulator<'_>,
        plan: &Plan,
        exp128: i128,
        columns: &[usize],
    ) {
        debug_assert!(exp128 >= self.base128);
        let shift = (exp128 - self.base128) as usize;
        acc.accumulate_chunks(
            plan,
            shift,
            columns,
            &self.chunks,
            Self::CHUNK_SIZE,
            self.slots_per,
        );
    }

    /// Non-generic slot-rounding loop shared across all `MpFloat<N>` widths.
    fn finish_raw(
        self,
        split: &Split<'_>,
        emit: &(dyn Fn(usize, usize, bool, &[u64]) + Sync),
    ) {
        let (outputs, slots_per) = (self.outputs, self.slots_per);
        let first = self.columns.start * (self.columns.start + 1) / 2;
        let round_chunk = |(ci, mutex): (usize, Mutex<Vec<i128>>)| {
            let slots = mutex.into_inner().unwrap();
            let o0 = ci * Self::CHUNK_SIZE;
            let o1 = (o0 + Self::CHUNK_SIZE).min(outputs);
            let mut mag = Vec::with_capacity(slots_per);
            let (mut row, mut col) = packed_entry(first + o0);
            for o in o0..o1 {
                let local = o - o0;
                let negative = pack_slots(&slots[local * slots_per..(local + 1) * slots_per], &mut mag);
                emit(row, col, negative, &mag);
                row += 1;
                if row > col {
                    row = 0;
                    col += 1;
                }
            }
        };
        let n_chunks = self.chunks.len();
        let ways = split_ways(split).min(n_chunks).max(1);
        if ways <= 1 {
            self.chunks.into_iter().enumerate().for_each(round_chunk);
        } else {
            let chunks = self.chunks;
            run_ways(split, ways, |w| {
                let c0 = w * n_chunks / ways;
                let c1 = (w + 1) * n_chunks / ways;
                let mut mag = Vec::with_capacity(slots_per);
                for ci in c0..c1 {
                    let slots = chunks[ci].lock().unwrap();
                    let o0 = ci * Self::CHUNK_SIZE;
                    let o1 = (o0 + Self::CHUNK_SIZE).min(outputs);
                    let (mut row, mut col) = packed_entry(first + o0);
                    for o in o0..o1 {
                        let local = o - o0;
                        let negative =
                            pack_slots(&slots[local * slots_per..(local + 1) * slots_per], &mut mag);
                        emit(row, col, negative, &mag);
                        row += 1;
                        if row > col {
                            row = 0;
                            col += 1;
                        }
                    }
                }
            });
        }
    }

    /// Round packed upper-triangle slot chunks into `out[row + col * m]` across `split`.
    pub(super) fn finish<const N: usize>(self, out: &mut [F<N>], split: &Split<'_>) {
        let (m, base) = (self.m, self.base);
        debug_assert!(out.len() >= m * m);
        let optr = SendValues(out.as_mut_ptr());
        self.finish_raw(split, &|row, col, negative, mag| {
            let v = F::from_scaled_integer(negative, mag, base);
            // SAFETY: packed index maps bijectively to `(row, col)` with `row <= col < m`.
            unsafe { *optr.get().add(row + col * m) = v };
        });
    }

    /// Round packed upper-triangle slot chunks for `self.columns` directly into
    /// packed upper-triangle slice `out[col * (col + 1) / 2 + row - first]`.
    pub(super) fn finish_packed<const N: usize>(self, out: &mut [F<N>], split: &Split<'_>) {
        let base = self.base;
        let first = self.columns.start * (self.columns.start + 1) / 2;
        assert!(out.len() >= self.outputs);
        let optr = SendValues(out.as_mut_ptr());
        self.finish_raw(split, &|row, col, negative, mag| {
            let v = F::from_scaled_integer(negative, mag, base);
            let idx = col * (col + 1) / 2 + row - first;
            // SAFETY: `(row, col)` ranges bijectively over `first..first + self.outputs`.
            unsafe { *optr.get().add(idx) = v };
        });
    }
}

/// Adds `value · 2^bit` to 64-bit-aligned signed slots.
#[inline]
pub(super) fn add_shifted(slots: &mut [i128], value: i64, bit: usize) {
    let v = (value as i128) << (bit % 64);
    slots[bit / 64] += (v as u64) as i128;
    slots[bit / 64 + 1] += v >> 64;
}

/// Convert signed 64-bit-aligned partial sums `Σ slots[s]·2^(64s)` into
/// `(negative, mag)` little-endian magnitude limbs.
pub(super) fn pack_slots(slots: &[i128], mag: &mut Vec<u64>) -> bool {
    mag.clear();
    let mut carry = 0i128;
    for &s in slots {
        let t = s + carry;
        mag.push(t as u64);
        carry = t >> 64;
    }
    // The top slots only carry sign extension: `carry` is 0 or -1.
    let negative = carry < 0;
    if negative {
        let mut one = true;
        for limb in mag.iter_mut() {
            *limb = !*limb;
            if one {
                (*limb, one) = limb.overflowing_add(1);
            }
        }
    }
    negative
}

#[test]
fn packed_carries_match_independently_generated_integer_limbs() {
    // Start with magnitude bits, then add arbitrary telescoping carries.
    // This oracle neither uses the scalar packer nor decodes the result.
    let mut seed = 0x9b6c_202a_6f9a_e171u64;
    let mut mag = Vec::new();
    for w in 20..=25usize {
        let base = 1i64 << w;
        for chunks in (1..=49usize).chain([64, 81, 96, 9]) {
            let mut inputs = vec![0.; 8 * chunks];
            let mut expected = Vec::new();
            for (lane, digits) in inputs.chunks_exact_mut(chunks).enumerate() {
                let mut limbs = vec![0u64; (chunks * w).div_ceil(64)];
                let negative = lane % 2 == 1;
                let mut prev = 0;
                for (k, digit) in digits.iter_mut().enumerate() {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let d = match lane {
                        0 => 0,
                        1 | 2 => base - 1,
                        _ => (seed as i64 & (base - 1)) | 1,
                    };
                    for bit in 0..w {
                        let pos = k * w + bit;
                        limbs[pos / 64] |= (((d >> bit) & 1) as u64) << (pos % 64);
                    }
                    let q = if k + 1 == chunks {
                        0
                    } else {
                        (seed as i64) >> (w + 11)
                    };
                    let value = if negative { -d } else { d };
                    *digit = (value - prev + q * base) as f64;
                    prev = q;
                }
                while limbs.last() == Some(&0) {
                    limbs.pop();
                }
                assert_eq!(pack_slice(digits, w as u32, &mut mag), Some(negative));
                assert_eq!(mag, limbs);
                expected.push((negative, limbs));
            }
            #[cfg(target_arch = "x86_64")]
            if crate::algebra::has_avx512dq_bmi2() {
                use std::sync::atomic::{AtomicUsize, Ordering};
                let count = AtomicUsize::new(0);
                let emit = |i: usize, neg: bool, words: &[u64]| {
                    let lane = count.fetch_add(1, Ordering::Relaxed);
                    assert_eq!(i, 17 + lane);
                    assert_eq!(neg, expected[lane].0);
                    assert_eq!(
                        words, &expected[lane].1,
                        "w={w} chunks={chunks} lane={lane}"
                    );
                };
                // SAFETY: features checked, exactly eight complete inputs.
                assert!(unsafe {
                    pack_8_and_emit_avx512dq(&inputs, chunks, w as u32, &mut mag, 17, &emit)
                });
                assert_eq!(count.into_inner(), 8);
                inputs[..chunks].fill(0.);
                inputs[chunks - 1] = -(base as f64);
                assert!(!unsafe {
                    pack_8_and_emit_avx512dq(&inputs, chunks, w as u32, &mut mag, 17, &|_, _, _| {
                        panic!("unexpected output")
                    })
                });
            }
            for high in [base, -base, -2 * base] {
                inputs[..chunks].fill(0.);
                inputs[chunks - 1] = high as f64;
                assert_eq!(pack_slice(&inputs[..chunks], w as u32, &mut mag), None);
            }
        }
    }
}
