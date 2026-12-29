//! Lock-free, thread-local-packed `f64` GEMM microkernel for exact RNS residue products.
//!
//! Concurrent single-threaded OpenBLAS `dgemm` calls from 16–96 Rayon workers contend on
//! OpenBLAS's global buffer lock, collapsing small-matrix throughput by ~8×. Because RNS
//! residue products are exact integers below 2^53, this pure-Rust blocked AVX2+FMA / NEON
//! kernel produces bitwise-identical results with zero external dependencies and zero locks.

use std::cell::RefCell;

#[cfg(target_arch = "x86_64")]
const MR: usize = 12;
#[cfg(not(target_arch = "x86_64"))]
const MR: usize = 8;

const NR: usize = 4;

#[inline]
pub(super) fn crt_nr() -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        return NR512;
    }
    NR
}

#[cfg(target_arch = "x86_64")]
const MC: usize = 96; // 8 * 12: pack_a = 96 * 192 * 8 = 144 KiB fits comfortably inside Zen 2's 512 KiB L2
#[cfg(not(target_arch = "x86_64"))]
const MC: usize = 128; // 16 * 8

#[cfg(target_arch = "x86_64")]
const NC: usize = 512; // 4× less A repacking vs NC=128; pack_b = 768 KiB streams in 16 MiB CCX L3
#[cfg(not(target_arch = "x86_64"))]
const NC: usize = 128;

#[cfg(target_arch = "x86_64")]
const KC: usize = 192; // NR=4 panel of B = 6 KiB (fits 5× in 32 KiB L1D)
#[cfg(not(target_arch = "x86_64"))]
const KC: usize = 256;

pub(super) const CRT_MC: usize = 1024;
pub(super) const CRT_KC: usize = 1024;

struct PackBuf {
    a: Vec<f64>,
    b: Vec<f64>,
}

impl PackBuf {
    fn new() -> Self {
        Self {
            a: Vec::new(),
            b: Vec::new(),
        }
    }
    fn ensure(&mut self, a_len: usize, b_len: usize) {
        if self.a.len() < a_len {
            self.a.resize(a_len, 0.0);
        }
        if self.b.len() < b_len {
            self.b.resize(b_len, 0.0);
        }
    }
}

thread_local! {
    static PACK: RefCell<PackBuf> = RefCell::new(PackBuf::new());
}

/// Release this thread's idle microgemm packing buffers.
pub(super) fn trim_pack_buf() {
    PACK.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.a = Vec::new();
            buf.b = Vec::new();
        }
    });
}

#[inline]
fn with_pack_buf(a_need: usize, b_need: usize, mut run: impl FnMut(&mut [f64], &mut [f64])) {
    let ran = PACK.try_with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.ensure(a_need, b_need);
            let PackBuf { a: pa, b: pb } = &mut *buf;
            run(&mut pa[..a_need], &mut pb[..b_need]);
            true
        } else {
            false
        }
    });
    if !matches!(ran, Ok(true)) {
        let mut pa = vec![0.0; a_need];
        let mut pb = vec![0.0; b_need];
        run(&mut pa, &mut pb);
    }
}

/// Column-major `c = alpha * op(a) * op(b) + beta * c` using the lock-free
/// blocked AVX2+FMA / NEON microkernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_f64_ab(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == 0.0 {
        if beta == 0.0 {
            for j in 0..n {
                c[j * ldc..j * ldc + m].fill(0.0);
            }
        } else if beta != 1.0 {
            for j in 0..n {
                for v in &mut c[j * ldc..j * ldc + m] {
                    *v *= beta;
                }
            }
        }
        return;
    }
    let accumulate = if beta == 0.0 {
        false
    } else if beta == 1.0 {
        true
    } else {
        for j in 0..n {
            for v in &mut c[j * ldc..j * ldc + m] {
                *v *= beta;
            }
        }
        true
    };
    gemm_f64_scaled(ta, tb, m, n, k, alpha, a, lda, b, ldb, c, ldc, accumulate);
}

/// Lock-free `f64` GEMM for concurrent Rayon tiles on Linux/OpenBLAS (avoids
/// OpenBLAS's global `blas_memory_alloc` buffer lock contention), falling back
/// to native `blas::dgemm` on macOS (Accelerate AMX) or large serial calls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn concurrent_f64_gemm(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let max_ops: u128 = if rayon::current_num_threads() >= 16 {
        192u128 * 192 * 192
    } else {
        64u128 * 64 * 64
    };
    let use_micro = !cfg!(target_os = "macos")
        && rayon::current_thread_index().is_some()
        && (m as u128) * (n as u128) * (k as u128) <= max_ops;
    if use_micro {
        gemm_f64_ab(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        unsafe {
            blas::dgemm(
                ta,
                tb,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a,
                lda as i32,
                b,
                ldb as i32,
                beta,
                c,
                ldc as i32,
            );
        }
    }
}

/// Pre-pack a small column-major `m × k` matrix `A` (`m <= CRT_MC, k <= CRT_KC`)
/// into `MR`-row micro-panels once (used to avoid re-packing `Crt::table_t` on
/// every CRT output tile).
pub(super) fn pack_a_full(m: usize, k: usize, a: &[f64], lda: usize) -> Vec<f64> {
    debug_assert!(m <= CRT_MC && k <= CRT_KC);
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        let len = m.div_ceil(MR512) * MR512 * k;
        let mut out = vec![0.0; len];
        if m > 0 && k > 0 {
            // SAFETY: `a` has at least `m × k` with stride `lda`; `out` has `len`.
            unsafe { pack_panel::<MR512>(true, m, k, a.as_ptr(), lda, 0, 0, out.as_mut_ptr()) };
        }
        return out;
    }
    let len = m.div_ceil(MR) * MR * k;
    let mut out = vec![0.0; len];
    if m > 0 && k > 0 {
        // SAFETY: `a` has at least `m × k` with stride `lda`; `out` has `len`.
        unsafe { pack_panel::<MR>(true, m, k, a.as_ptr(), lda, 0, 0, out.as_mut_ptr()) };
    }
    out
}

/// Multiply pre-packed `A` (`m × k`, `MR`-panel layout from [`pack_a_full`]) by
/// pre-packed `B` (`k × n`, `NR`-panel layout) into `c` (`m × n`, stride `ldc`),
/// bypassing both `pack_a_panel` and `pack_b_panel`.
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_prepacked_crt(
    m: usize,
    n: usize,
    k: usize,
    packed_a: &[f64],
    packed_b: &[f64],
    c: &mut [f64],
    ldc: usize,
) {
    debug_assert!(m <= CRT_MC && k <= CRT_KC && n <= NC);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::algebra::has_avx512f() {
        let mut jr = 0;
        while jr < n {
            let rn = (n - jr).min(NR512);
            let pb = &packed_b[(jr / NR512) * (k * NR512)..];
            let mut ir = 0;
            while ir < m {
                let rm = (m - ir).min(MR512);
                let pa = &packed_a[(ir / MR512) * (k * MR512)..];
                let c_off = ir + jr * ldc;
                // SAFETY: AVX-512F checked above; `packed_a` uses `MR512` stride and `packed_b` uses `NR512` stride.
                unsafe {
                    dispatch_avx512f_kernel(k, pa.as_ptr(), pb.as_ptr(), c.as_mut_ptr().add(c_off), ldc, rm, rn, false);
                }
                ir += MR512;
            }
            jr += NR512;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = crate::algebra::has_avx2_fma();
    let mut jr = 0;
    while jr < n {
        let rn = (n - jr).min(NR);
        let pb = &packed_b[(jr / NR) * (k * NR)..];
        let mut ir = 0;
        while ir < m {
            let rm = (m - ir).min(MR);
            let pa = &packed_a[(ir / MR) * (k * MR)..];
            let c_off = ir + jr * ldc;
            #[cfg(target_arch = "x86_64")]
            {
                if use_avx2_fma {
                    unsafe {
                        dispatch_avx2_kernel(k, pa.as_ptr(), pb.as_ptr(), c.as_mut_ptr().add(c_off), ldc, rm, rn, false);
                    }
                } else {
                    kernel_scalar(k, pa, pb, &mut c[c_off..], ldc, rm, rn, false);
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                unsafe {
                    kernel_8x4_neon(k, pa.as_ptr(), pb.as_ptr(), c.as_mut_ptr().add(c_off), ldc, rm, rn, false);
                }
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            {
                kernel_scalar(k, pa, pb, &mut c[c_off..], ldc, rm, rn, false);
            }
            ir += MR;
        }
        jr += NR;
    }
}

/// Product of two tightly stored residue panels. Read B directly so the
/// same six contiguous streams serve all eight rows of a register block.
/// A is the only operand packed here. All products are exact integers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gram_tile_8x6(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    packed: &mut [f64],
    offset: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(m > 0 && n > 0 && k > 0);
    assert!(m * k <= a.len() && n * k <= b.len() && m * n <= c.len());
    debug_assert!(packed.len() >= m.next_multiple_of(8) * k);
    // SAFETY: A is padded to eight rows. For a partial B panel, duplicate
    // its last valid column and store only the requested rows and columns.
    unsafe {
        pack_transposed_avx2::<8>(m, k, a.as_ptr(), k, 0, 0, packed.as_mut_ptr());
        for start in (0..n).step_by(6) {
            let cols = (n - start).min(6);
            for row in (0..m.min(offset + start + cols)).step_by(8) {
                let mut pa = packed.as_ptr().add(row * k);
                let mut pb = b.as_ptr().add(start * k);
                let mut sums = [_mm256_setzero_pd(); 12];
                macro_rules! step {
                    () => {{
                        let u = _mm256_loadu_pd(pa);
                        let v = _mm256_loadu_pd(pa.add(4));
                        for j in 0..6 {
                            let y = _mm256_broadcast_sd(&*pb.add(j.min(cols - 1) * k));
                            sums[2 * j] = _mm256_fmadd_pd(u, y, sums[2 * j]);
                            sums[2 * j + 1] = _mm256_fmadd_pd(v, y, sums[2 * j + 1]);
                        }
                        pa = pa.add(8);
                        pb = pb.add(1);
                    }};
                }
                let mut left = k;
                while left >= 4 {
                    step!();
                    step!();
                    step!();
                    step!();
                    left -= 4;
                }
                while left > 0 {
                    step!();
                    left -= 1;
                }
                let rows = (m - row).min(8);
                for j in 0..cols {
                    let dst = c.as_mut_ptr().add((start + j) * m + row);
                    for r in (0..rows).step_by(4) {
                        let v = sums[2 * j + r / 4];
                        if r + 4 <= rows {
                            _mm256_storeu_pd(dst.add(r), v);
                        } else {
                            let mut tail = [0.0; 4];
                            _mm256_storeu_pd(tail.as_mut_ptr(), v);
                            std::ptr::copy_nonoverlapping(tail.as_ptr(), dst.add(r), rows - r);
                        }
                    }
                }
            }
        }
    }
}

/// Tightly decoded AᵀB on AVX2. Output column j retains the first
/// min(m, offset + j + 1) entries. Use offset = m for a rectangle.
#[cfg(target_arch = "x86_64")]
pub(super) fn try_gram_tile(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    offset: usize,
) -> bool {
    if !crate::algebra::has_avx2_fma() || crate::algebra::has_avx512f() {
        return false;
    }
    PACK.try_with(|cell| {
        let Ok(mut buf) = cell.try_borrow_mut() else {
            return false;
        };
        buf.ensure(m.next_multiple_of(8) * k, 0);
        // SAFETY: the kernel checks the contiguous panel extents, and AVX2/FMA
        // has been detected. Missing rows in the last vector are padded.
        unsafe { gram_tile_8x6(m, n, k, a, b, c, &mut buf.a, offset) };
        true
    })
    .unwrap_or(false)
}

/// Column-major `c = op(a) * op(b)` (or `c +=` when `accumulate`).
/// Caller has already bounds-checked `a`, `b`, `c` and verified `m > 0, n > 0, k > 0`.
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_f64(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if ta == b'T'
        && tb == b'N'
        && !accumulate
        && 0 < m
        && m <= MC
        && 0 < n
        && n <= NC
        && 0 < k
        && k <= KC
        && lda == k
        && ldb == k
        && ldc == m
        && try_gram_tile(m, n, k, a, b, c, m)
    {
        return;
    }
    gemm_f64_scaled(ta, tb, m, n, k, 1.0, a, lda, b, ldb, c, ldc, accumulate);
}

#[allow(clippy::too_many_arguments)]
fn gemm_f64_scaled(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if m >= 16 && n >= 8 && crate::algebra::has_avx512f() {
        gemm_f64_impl::<MC512, NC512, MR512, NR512, true>(
            ta, tb, m, n, k, alpha, a, lda, b, ldb, c, ldc, accumulate,
        );
        return;
    }
    gemm_f64_impl::<MC, NC, MR, NR, false>(
        ta, tb, m, n, k, alpha, a, lda, b, ldb, c, ldc, accumulate,
    );
}

#[allow(clippy::too_many_arguments)]
fn gemm_f64_impl<
    const P_MC: usize,
    const P_NC: usize,
    const P_MR: usize,
    const P_NR: usize,
    const AVX512: bool,
>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    accumulate: bool,
) {
    let mc_max = m.min(P_MC);
    let nc_max = n.min(P_NC);
    let kc_max = k.min(KC);
    let a_need = mc_max.div_ceil(P_MR) * P_MR * kc_max;
    let b_need = nc_max.div_ceil(P_NR) * P_NR * kc_max;

    with_pack_buf(a_need, b_need, |pack_a, pack_b| {
        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = crate::algebra::has_avx2_fma();

        let mut jc = 0;
        while jc < n {
            let nc = (n - jc).min(P_NC);
            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(KC);
                let add = accumulate || pc > 0;
                unsafe {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2_fma && tb == b'N' {
                        pack_transposed_avx2::<P_NR>(
                            nc,
                            kc,
                            b.as_ptr(),
                            ldb,
                            jc,
                            pc,
                            pack_b.as_mut_ptr(),
                        );
                    } else {
                        pack_panel::<P_NR>(
                            tb != b'N',
                            nc,
                            kc,
                            b.as_ptr(),
                            ldb,
                            jc,
                            pc,
                            pack_b.as_mut_ptr(),
                        );
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    pack_panel::<P_NR>(
                        tb != b'N',
                        nc,
                        kc,
                        b.as_ptr(),
                        ldb,
                        jc,
                        pc,
                        pack_b.as_mut_ptr(),
                    );
                }
                if alpha != 1.0 {
                    let b_used = nc.div_ceil(P_NR) * P_NR * kc;
                    for v in &mut pack_b[..b_used] {
                        *v *= alpha;
                    }
                }

                let mut ic = 0;
                while ic < m {
                    let mc = (m - ic).min(P_MC);
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2_fma && ta == b'T' {
                            pack_transposed_avx2::<P_MR>(
                                mc,
                                kc,
                                a.as_ptr(),
                                lda,
                                ic,
                                pc,
                                pack_a.as_mut_ptr(),
                            );
                        } else {
                            pack_panel::<P_MR>(
                                ta == b'N',
                                mc,
                                kc,
                                a.as_ptr(),
                                lda,
                                ic,
                                pc,
                                pack_a.as_mut_ptr(),
                            );
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        pack_panel::<P_MR>(
                            ta == b'N',
                            mc,
                            kc,
                            a.as_ptr(),
                            lda,
                            ic,
                            pc,
                            pack_a.as_mut_ptr(),
                        );
                    }

                    let mut jr = 0;
                    while jr < nc {
                        let rn = (nc - jr).min(P_NR);
                        let pb = &pack_b[(jr / P_NR) * (kc * P_NR)..];
                        let mut ir = 0;
                        while ir < mc {
                            let rm = (mc - ir).min(P_MR);
                            let pa = &pack_a[(ir / P_MR) * (kc * P_MR)..];
                            let c_off = (ic + ir) + (jc + jr) * ldc;
                            #[cfg(target_arch = "x86_64")]
                            {
                                if AVX512 {
                                    unsafe {
                                        dispatch_avx512f_kernel(
                                            kc,
                                            pa.as_ptr(),
                                            pb.as_ptr(),
                                            c.as_mut_ptr().add(c_off),
                                            ldc,
                                            rm,
                                            rn,
                                            add,
                                        );
                                    }
                                } else if use_avx2_fma {
                                    unsafe {
                                        dispatch_avx2_kernel(
                                            kc,
                                            pa.as_ptr(),
                                            pb.as_ptr(),
                                            c.as_mut_ptr().add(c_off),
                                            ldc,
                                            rm,
                                            rn,
                                            add,
                                        );
                                    }
                                } else {
                                    kernel_scalar(kc, pa, pb, &mut c[c_off..], ldc, rm, rn, add);
                                }
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                unsafe {
                                    kernel_8x4_neon(
                                        kc,
                                        pa.as_ptr(),
                                        pb.as_ptr(),
                                        c.as_mut_ptr().add(c_off),
                                        ldc,
                                        rm,
                                        rn,
                                        add,
                                    );
                                }
                            }
                            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                            {
                                kernel_scalar(kc, pa, pb, &mut c[c_off..], ldc, rm, rn, add);
                            }
                            ir += P_MR;
                        }
                        jr += P_NR;
                    }
                    ic += P_MC;
                }
                pc += KC;
            }
            jc += P_NC;
        }
    });
}

/// Pack `outer × kc` slice into `P`-wide micro-panels contiguous along `k`.
/// When `contiguous` is true (`A` with `'N'` or `B` with `'T'`), the `outer`
/// axis is contiguous in memory; otherwise it spans columns of stride `ld`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_panel<const P: usize>(
    contiguous: bool,
    outer: usize,
    kc: usize,
    src: *const f64,
    ld: usize,
    oc: usize,
    pc: usize,
    mut dst: *mut f64,
) {
    let mut or = 0;
    while or < outer {
        let ro = (outer - or).min(P);
        if contiguous {
            let row0 = oc + or;
            if ro == P {
                for p in 0..kc {
                    std::ptr::copy_nonoverlapping(src.add(row0 + (pc + p) * ld), dst, P);
                    dst = dst.add(P);
                }
            } else {
                for p in 0..kc {
                    std::ptr::copy_nonoverlapping(src.add(row0 + (pc + p) * ld), dst, ro);
                    for r in ro..P {
                        *dst.add(r) = 0.0;
                    }
                    dst = dst.add(P);
                }
            }
        } else {
            let col0 = oc + or;
            if ro == P {
                for p in 0..kc {
                    let row = pc + p;
                    for r in 0..P {
                        *dst.add(r) = *src.add(row + (col0 + r) * ld);
                    }
                    dst = dst.add(P);
                }
            } else {
                for p in 0..kc {
                    let row = pc + p;
                    for r in 0..ro {
                        *dst.add(r) = *src.add(row + (col0 + r) * ld);
                    }
                    for r in ro..P {
                        *dst.add(r) = 0.0;
                    }
                    dst = dst.add(P);
                }
            }
        }
        or += P;
    }
}

/// Transpose the final incomplete A^T or B panel. Keep full-panel strides.
/// SAFETY: AVX2, 0 < live < W, kc-by-live input and kc*W output.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_partial_avx2<const W: usize>(
    kc: usize,
    live: usize,
    a: *const f64,
    ld: usize,
    dst: *mut f64,
) {
    use std::arch::x86_64::*;
    debug_assert!(W % 4 == 0 && live > 0 && live < W);
    let end = kc / 4 * 4;
    for j in (0..W).step_by(4) {
        // The live-column checks are invariant across the k loop.
        for k in (0..end).step_by(4) {
            let load = |col| {
                if col < live {
                    _mm256_loadu_pd(a.add(col * ld + k))
                } else {
                    _mm256_setzero_pd()
                }
            };
            let (x0, x1, x2, x3) = (load(j), load(j + 1), load(j + 2), load(j + 3));
            let (lo, hi) = (_mm256_unpacklo_pd(x0, x1), _mm256_unpackhi_pd(x0, x1));
            let (lo2, hi2) = (_mm256_unpacklo_pd(x2, x3), _mm256_unpackhi_pd(x2, x3));
            let d = dst.add(k * W + j);
            _mm256_storeu_pd(d, _mm256_permute2f128_pd(lo, lo2, 0x20));
            _mm256_storeu_pd(d.add(W), _mm256_permute2f128_pd(hi, hi2, 0x20));
            _mm256_storeu_pd(d.add(2 * W), _mm256_permute2f128_pd(lo, lo2, 0x31));
            _mm256_storeu_pd(d.add(3 * W), _mm256_permute2f128_pd(hi, hi2, 0x31));
        }
    }
    for k in end..kc {
        for j in 0..W {
            *dst.add(k * W + j) = if j < live { *a.add(j * ld + k) } else { 0.0 };
        }
    }
}

/// AVX2 4×4 transposed packing of `A^T` (`ta == 'T'`) or `B` (`tb == 'N'`)
/// (`kc` rows × `outer` cols) into `P`-wide micro-panels (multiple of 4).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_transposed_avx2<const P: usize>(
    outer: usize,
    kc: usize,
    src: *const f64,
    ld: usize,
    oc: usize,
    pc: usize,
    mut dst: *mut f64,
) {
    use std::arch::x86_64::*;

    let mut or = 0;
    while or < outer {
        let ro = (outer - or).min(P);
        let col0 = oc + or;
        if ro == P {
            let mut p = 0;
            while p + 4 <= kc {
                let row = pc + p;
                for g in 0..(P / 4) {
                    let c0 = col0 + g * 4;
                    let r0 = _mm256_loadu_pd(src.add(row + c0 * ld));
                    let r1 = _mm256_loadu_pd(src.add(row + (c0 + 1) * ld));
                    let r2 = _mm256_loadu_pd(src.add(row + (c0 + 2) * ld));
                    let r3 = _mm256_loadu_pd(src.add(row + (c0 + 3) * ld));
                    let t0 = _mm256_unpacklo_pd(r0, r1);
                    let t1 = _mm256_unpackhi_pd(r0, r1);
                    let t2 = _mm256_unpacklo_pd(r2, r3);
                    let t3 = _mm256_unpackhi_pd(r2, r3);
                    _mm256_storeu_pd(dst.add(g * 4), _mm256_permute2f128_pd(t0, t2, 0x20));
                    _mm256_storeu_pd(dst.add(P + g * 4), _mm256_permute2f128_pd(t1, t3, 0x20));
                    _mm256_storeu_pd(dst.add(2 * P + g * 4), _mm256_permute2f128_pd(t0, t2, 0x31));
                    _mm256_storeu_pd(dst.add(3 * P + g * 4), _mm256_permute2f128_pd(t1, t3, 0x31));
                }
                dst = dst.add(4 * P);
                p += 4;
            }
            while p < kc {
                let row = pc + p;
                for r in 0..P {
                    *dst.add(r) = *src.add(row + (col0 + r) * ld);
                }
                dst = dst.add(P);
                p += 1;
            }
        } else {
            pack_partial_avx2::<P>(kc, ro, src.add(pc + col0 * ld), ld, dst);
            dst = dst.add(kc * P);
        }
        or += P;
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! def_avx2_kernel {
    ($name:ident, $rows:expr, $(($r:expr, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident)),+ $(,)?) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name(
            kc: usize,
            mut pa: *const f64,
            mut pb: *const f64,
            c: *mut f64,
            ldc: usize,
            rm: usize,
            rn: usize,
            add: bool,
        ) {
            use std::arch::x86_64::*;
            let z = _mm256_setzero_pd();
            $(let (mut $c0, mut $c1, mut $c2, mut $c3) = (z, z, z, z);)+

            macro_rules! kstep {
                () => {
                    $(let $a = _mm256_loadu_pd(pa.add($r * 4));)+
                    let b0 = _mm256_broadcast_sd(&*pb);
                    $($c0 = _mm256_fmadd_pd($a, b0, $c0);)+
                    let b1 = _mm256_broadcast_sd(&*pb.add(1));
                    $($c1 = _mm256_fmadd_pd($a, b1, $c1);)+
                    let b2 = _mm256_broadcast_sd(&*pb.add(2));
                    $($c2 = _mm256_fmadd_pd($a, b2, $c2);)+
                    let b3 = _mm256_broadcast_sd(&*pb.add(3));
                    $($c3 = _mm256_fmadd_pd($a, b3, $c3);)+
                    pa = pa.add(MR);
                    pb = pb.add(NR);
                };
            }

            let mut p = kc;
            while p >= 4 {
                kstep!();
                kstep!();
                kstep!();
                kstep!();
                p -= 4;
            }
            while p > 0 {
                kstep!();
                p -= 1;
            }

            if rm == $rows && rn == NR {
                for (j, col) in [
                    [$($c0),+],
                    [$($c1),+],
                    [$($c2),+],
                    [$($c3),+],
                ]
                .into_iter()
                .enumerate()
                {
                    let ptr = c.add(j * ldc);
                    if add {
                        for (g, v) in col.into_iter().enumerate() {
                            _mm256_storeu_pd(ptr.add(g * 4), _mm256_add_pd(_mm256_loadu_pd(ptr.add(g * 4)), v));
                        }
                    } else {
                        for (g, v) in col.into_iter().enumerate() {
                            _mm256_storeu_pd(ptr.add(g * 4), v);
                        }
                    }
                }
            } else {
                let mut tmp = [0.0f64; $rows * NR];
                for (j, col) in [
                    [$($c0),+],
                    [$($c1),+],
                    [$($c2),+],
                    [$($c3),+],
                ]
                .into_iter()
                .enumerate()
                {
                    let tp = tmp.as_mut_ptr().add(j * $rows);
                    for (g, v) in col.into_iter().enumerate() {
                        _mm256_storeu_pd(tp.add(g * 4), v);
                    }
                }
                for j in 0..rn {
                    let col = c.add(j * ldc);
                    let tcol = j * $rows;
                    if add {
                        for i in 0..rm {
                            *col.add(i) += tmp[tcol + i];
                        }
                    } else {
                        for i in 0..rm {
                            *col.add(i) = tmp[tcol + i];
                        }
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
def_avx2_kernel!(
    kernel_12x4_avx2_fma,
    12,
    (0, a0, c00, c01, c02, c03),
    (1, a1, c10, c11, c12, c13),
    (2, a2, c20, c21, c22, c23),
);
#[cfg(target_arch = "x86_64")]
def_avx2_kernel!(
    kernel_8x4_avx2_fma,
    8,
    (0, a0, c00, c01, c02, c03),
    (1, a1, c10, c11, c12, c13),
);
#[cfg(target_arch = "x86_64")]
def_avx2_kernel!(kernel_4x4_avx2_fma, 4, (0, a0, c00, c01, c02, c03));

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_avx2_kernel(
    kc: usize,
    pa: *const f64,
    pb: *const f64,
    c: *mut f64,
    ldc: usize,
    rm: usize,
    rn: usize,
    add: bool,
) {
    if rm <= 4 {
        kernel_4x4_avx2_fma(kc, pa, pb, c, ldc, rm, rn, add);
    } else if rm <= 8 {
        kernel_8x4_avx2_fma(kc, pa, pb, c, ldc, rm, rn, add);
    } else {
        kernel_12x4_avx2_fma(kc, pa, pb, c, ldc, rm, rn, add);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_8x4_neon(
    kc: usize,
    mut pa: *const f64,
    mut pb: *const f64,
    c: *mut f64,
    ldc: usize,
    rm: usize,
    rn: usize,
    add: bool,
) {
    use std::arch::aarch64::*;

    let z = vdupq_n_f64(0.0);
    let (mut c00, mut c10, mut c20, mut c30) = (z, z, z, z);
    let (mut c01, mut c11, mut c21, mut c31) = (z, z, z, z);
    let (mut c02, mut c12, mut c22, mut c32) = (z, z, z, z);
    let (mut c03, mut c13, mut c23, mut c33) = (z, z, z, z);

    macro_rules! kstep_neon {
        () => {
            let a0 = vld1q_f64(pa);
            let a1 = vld1q_f64(pa.add(2));
            let a2 = vld1q_f64(pa.add(4));
            let a3 = vld1q_f64(pa.add(6));
            let b01 = vld1q_f64(pb);
            let b23 = vld1q_f64(pb.add(2));
            c00 = vfmaq_laneq_f64::<0>(c00, a0, b01);
            c10 = vfmaq_laneq_f64::<0>(c10, a1, b01);
            c20 = vfmaq_laneq_f64::<0>(c20, a2, b01);
            c30 = vfmaq_laneq_f64::<0>(c30, a3, b01);
            c01 = vfmaq_laneq_f64::<1>(c01, a0, b01);
            c11 = vfmaq_laneq_f64::<1>(c11, a1, b01);
            c21 = vfmaq_laneq_f64::<1>(c21, a2, b01);
            c31 = vfmaq_laneq_f64::<1>(c31, a3, b01);
            c02 = vfmaq_laneq_f64::<0>(c02, a0, b23);
            c12 = vfmaq_laneq_f64::<0>(c12, a1, b23);
            c22 = vfmaq_laneq_f64::<0>(c22, a2, b23);
            c32 = vfmaq_laneq_f64::<0>(c32, a3, b23);
            c03 = vfmaq_laneq_f64::<1>(c03, a0, b23);
            c13 = vfmaq_laneq_f64::<1>(c13, a1, b23);
            c23 = vfmaq_laneq_f64::<1>(c23, a2, b23);
            c33 = vfmaq_laneq_f64::<1>(c33, a3, b23);
            pa = pa.add(MR);
            pb = pb.add(NR);
        };
    }
    let mut rem = kc;
    while rem >= 4 {
        kstep_neon!();
        kstep_neon!();
        kstep_neon!();
        kstep_neon!();
        rem -= 4;
    }
    while rem > 0 {
        kstep_neon!();
        rem -= 1;
    }

    if rm == MR && rn == NR {
        macro_rules! store_col {
            ($col:expr, $v0:expr, $v1:expr, $v2:expr, $v3:expr) => {
                let ptr = c.add($col * ldc);
                if add {
                    vst1q_f64(ptr, vaddq_f64(vld1q_f64(ptr), $v0));
                    vst1q_f64(ptr.add(2), vaddq_f64(vld1q_f64(ptr.add(2)), $v1));
                    vst1q_f64(ptr.add(4), vaddq_f64(vld1q_f64(ptr.add(4)), $v2));
                    vst1q_f64(ptr.add(6), vaddq_f64(vld1q_f64(ptr.add(6)), $v3));
                } else {
                    vst1q_f64(ptr, $v0);
                    vst1q_f64(ptr.add(2), $v1);
                    vst1q_f64(ptr.add(4), $v2);
                    vst1q_f64(ptr.add(6), $v3);
                }
            };
        }
        store_col!(0, c00, c10, c20, c30);
        store_col!(1, c01, c11, c21, c31);
        store_col!(2, c02, c12, c22, c32);
        store_col!(3, c03, c13, c23, c33);
    } else {
        let mut tmp = [0.0f64; MR * NR];
        let p = tmp.as_mut_ptr();
        vst1q_f64(p, c00);
        vst1q_f64(p.add(2), c10);
        vst1q_f64(p.add(4), c20);
        vst1q_f64(p.add(6), c30);
        vst1q_f64(p.add(8), c01);
        vst1q_f64(p.add(10), c11);
        vst1q_f64(p.add(12), c21);
        vst1q_f64(p.add(14), c31);
        vst1q_f64(p.add(16), c02);
        vst1q_f64(p.add(18), c12);
        vst1q_f64(p.add(20), c22);
        vst1q_f64(p.add(22), c32);
        vst1q_f64(p.add(24), c03);
        vst1q_f64(p.add(26), c13);
        vst1q_f64(p.add(28), c23);
        vst1q_f64(p.add(30), c33);
        for j in 0..rn {
            let col = c.add(j * ldc);
            let tcol = j * MR;
            if add {
                for i in 0..rm {
                    *col.add(i) += tmp[tcol + i];
                }
            } else {
                for i in 0..rm {
                    *col.add(i) = tmp[tcol + i];
                }
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn kernel_scalar(
    kc: usize,
    pa: &[f64],
    pb: &[f64],
    c: &mut [f64],
    ldc: usize,
    rm: usize,
    rn: usize,
    add: bool,
) {
    let mut acc = [[0.0f64; MR]; NR];
    for p in 0..kc {
        let a_off = p * MR;
        let b_off = p * NR;
        for j in 0..NR {
            let bj = pb[b_off + j];
            for i in 0..MR {
                acc[j][i] += pa[a_off + i] * bj;
            }
        }
    }
    for j in 0..rn {
        let base = j * ldc;
        if add {
            for i in 0..rm {
                c[base + i] += acc[j][i];
            }
        } else {
            for i in 0..rm {
                c[base + i] = acc[j][i];
            }
        }
    }
}


#[cfg(target_arch = "x86_64")]
const MR512: usize = 24;
#[cfg(target_arch = "x86_64")]
const NR512: usize = 8;
#[cfg(target_arch = "x86_64")]
const MC512: usize = 144; // 6 * 24
#[cfg(target_arch = "x86_64")]
const NC512: usize = 128; // 16 * 8

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum CachedSrc {
    Narrow(*const u16, *const i8),
    Wide(*const f32),
}

#[cfg(target_arch = "x86_64")]
impl CachedSrc {
    #[inline(always)]
    unsafe fn load_scalar(self, off: usize) -> f64 {
        match self {
            CachedSrc::Narrow(lo, hi) => (((*hi.add(off) as i32) << 16) | (*lo.add(off) as i32)) as f64,
            CachedSrc::Wide(w) => *w.add(off) as f64,
        }
    }
}

/// Fused decode + contiguous packing from [`super::encode::CachedResidues`] into
/// `P`-wide micro-panels (`P` multiple of 8: `MR512 = 24` for `ta == 'N'` or
/// `NR512 = 8` for `tb == 'T'`). Eliminates the intermediate `f64` decode buffer.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_cached_contig_avx512f<const P: usize>(
    outer: usize,
    kc: usize,
    src: CachedSrc,
    ld: usize,
    oc: usize,
    pc: usize,
    mut dst: *mut f64,
) {
    use std::arch::x86_64::*;

    match src {
        CachedSrc::Narrow(lo, hi) => {
            let mut or = 0;
            while or < outer {
                let ro = (outer - or).min(P);
                let row0 = oc + or;
                if ro == P {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        for g in 0..(P / 8) {
                            let off = base + g * 8;
                            let vlo = _mm256_cvtepu16_epi32(_mm_loadu_si128(lo.add(off) as *const __m128i));
                            let vhi = _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                hi.add(off) as *const __m128i,
                            )));
                            let fv = _mm512_cvtepi32_pd(_mm256_or_si256(vlo, vhi));
                            _mm512_storeu_pd(dst.add(g * 8), fv);
                        }
                        dst = dst.add(P);
                    }
                } else {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        let mut r = 0;
                        while r + 8 <= ro {
                            let off = base + r;
                            let vlo = _mm256_cvtepu16_epi32(_mm_loadu_si128(lo.add(off) as *const __m128i));
                            let vhi = _mm256_slli_epi32::<16>(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                hi.add(off) as *const __m128i,
                            )));
                            let fv = _mm512_cvtepi32_pd(_mm256_or_si256(vlo, vhi));
                            _mm512_storeu_pd(dst.add(r), fv);
                            r += 8;
                        }
                        while r < ro {
                            let off = base + r;
                            *dst.add(r) = (((*hi.add(off) as i32) << 16) | (*lo.add(off) as i32)) as f64;
                            r += 1;
                        }
                        for r in ro..P {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(P);
                    }
                }
                or += P;
            }
        }
        CachedSrc::Wide(w) => {
            let mut or = 0;
            while or < outer {
                let ro = (outer - or).min(P);
                let row0 = oc + or;
                if ro == P {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        for g in 0..(P / 8) {
                            let fv = _mm512_cvtps_pd(_mm256_loadu_ps(w.add(base + g * 8)));
                            _mm512_storeu_pd(dst.add(g * 8), fv);
                        }
                        dst = dst.add(P);
                    }
                } else {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        let mut r = 0;
                        while r + 8 <= ro {
                            let fv = _mm512_cvtps_pd(_mm256_loadu_ps(w.add(base + r)));
                            _mm512_storeu_pd(dst.add(r), fv);
                            r += 8;
                        }
                        while r < ro {
                            *dst.add(r) = *w.add(base + r) as f64;
                            r += 1;
                        }
                        for r in ro..P {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(P);
                    }
                }
                or += P;
            }
        }
    }
}

/// Fused decode + contiguous packing from [`super::encode::CachedResidues`] into
/// `P`-wide micro-panels (`P` multiple of 4: `MR = 12` for `ta == 'N'` or
/// `NR = 4` for `tb == 'T'`) using pure AVX2 (for Zen 2 / non-AVX-512 CPUs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_cached_contig_avx2<const P: usize>(
    outer: usize,
    kc: usize,
    src: CachedSrc,
    ld: usize,
    oc: usize,
    pc: usize,
    mut dst: *mut f64,
) {
    use std::arch::x86_64::*;

    match src {
        CachedSrc::Narrow(lo, hi) => {
            #[inline(always)]
            unsafe fn load4_narrow(lo: *const u16, hi: *const i8, off: usize) -> __m256d {
                let vlo = _mm_cvtepu16_epi32(_mm_loadl_epi64(lo.add(off) as *const __m128i));
                let raw_hi = std::ptr::read_unaligned(hi.add(off) as *const i32);
                let vhi = _mm_slli_epi32::<16>(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw_hi)));
                _mm256_cvtepi32_pd(_mm_or_si128(vlo, vhi))
            }
            let mut or = 0;
            while or < outer {
                let ro = (outer - or).min(P);
                let row0 = oc + or;
                if ro == P {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        for g in 0..(P / 4) {
                            let fv = load4_narrow(lo, hi, base + g * 4);
                            _mm256_storeu_pd(dst.add(g * 4), fv);
                        }
                        dst = dst.add(P);
                    }
                } else {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        let mut r = 0;
                        while r + 4 <= ro {
                            let fv = load4_narrow(lo, hi, base + r);
                            _mm256_storeu_pd(dst.add(r), fv);
                            r += 4;
                        }
                        while r < ro {
                            let off = base + r;
                            *dst.add(r) =
                                (((*hi.add(off) as i32) << 16) | (*lo.add(off) as i32)) as f64;
                            r += 1;
                        }
                        for r in ro..P {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(P);
                    }
                }
                or += P;
            }
        }
        CachedSrc::Wide(w) => {
            let mut or = 0;
            while or < outer {
                let ro = (outer - or).min(P);
                let row0 = oc + or;
                if ro == P {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        for g in 0..(P / 4) {
                            let fv = _mm256_cvtps_pd(_mm_loadu_ps(w.add(base + g * 4)));
                            _mm256_storeu_pd(dst.add(g * 4), fv);
                        }
                        dst = dst.add(P);
                    }
                } else {
                    for p in 0..kc {
                        let base = row0 + (pc + p) * ld;
                        let mut r = 0;
                        while r + 4 <= ro {
                            let fv = _mm256_cvtps_pd(_mm_loadu_ps(w.add(base + r)));
                            _mm256_storeu_pd(dst.add(r), fv);
                            r += 4;
                        }
                        while r < ro {
                            *dst.add(r) = *w.add(base + r) as f64;
                            r += 1;
                        }
                        for r in ro..P {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(P);
                    }
                }
                or += P;
            }
        }
    }
}

/// Fused decode + 4×4 transposed packing from [`super::encode::CachedResidues`] into
/// `P`-wide micro-panels (`P` multiple of 4: `MR = 12`/`MR512 = 24` or `NR = 4`/`NR512 = 8`).
/// Uses pure AVX2 instructions so it serves both AVX2 (Zen 2) and AVX-512 CPUs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_cached_transposed_avx2<const P: usize>(
    outer: usize,
    kc: usize,
    src: CachedSrc,
    ld: usize,
    oc: usize,
    pc: usize,
    mut dst: *mut f64,
) {
    use std::arch::x86_64::*;

    match src {
        CachedSrc::Narrow(lo, hi) => {
            #[inline(always)]
            unsafe fn load4_narrow(lo: *const u16, hi: *const i8, off: usize) -> __m256d {
                let vlo = _mm_cvtepu16_epi32(_mm_loadl_epi64(lo.add(off) as *const __m128i));
                let raw_hi = std::ptr::read_unaligned(hi.add(off) as *const i32);
                let vhi = _mm_slli_epi32::<16>(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw_hi)));
                _mm256_cvtepi32_pd(_mm_or_si128(vlo, vhi))
            }
            let mut or = 0;
            while or < outer {
                let ro = (outer - or).min(P);
                let col0 = oc + or;
                if ro == P {
                    let mut p = 0;
                    while p + 4 <= kc {
                        let row = pc + p;
                        for g in 0..(P / 4) {
                            let c0 = col0 + g * 4;
                            let r0 = load4_narrow(lo, hi, row + c0 * ld);
                            let r1 = load4_narrow(lo, hi, row + (c0 + 1) * ld);
                            let r2 = load4_narrow(lo, hi, row + (c0 + 2) * ld);
                            let r3 = load4_narrow(lo, hi, row + (c0 + 3) * ld);
                            let t0 = _mm256_unpacklo_pd(r0, r1);
                            let t1 = _mm256_unpackhi_pd(r0, r1);
                            let t2 = _mm256_unpacklo_pd(r2, r3);
                            let t3 = _mm256_unpackhi_pd(r2, r3);
                            _mm256_storeu_pd(dst.add(g * 4), _mm256_permute2f128_pd(t0, t2, 0x20));
                            _mm256_storeu_pd(dst.add(P + g * 4), _mm256_permute2f128_pd(t1, t3, 0x20));
                            _mm256_storeu_pd(dst.add(2 * P + g * 4), _mm256_permute2f128_pd(t0, t2, 0x31));
                            _mm256_storeu_pd(dst.add(3 * P + g * 4), _mm256_permute2f128_pd(t1, t3, 0x31));
                        }
                        dst = dst.add(4 * P);
                        p += 4;
                    }
                    while p < kc {
                        let row = pc + p;
                        for r in 0..P {
                            *dst.add(r) = src.load_scalar(row + (col0 + r) * ld);
                        }
                        dst = dst.add(P);
                        p += 1;
                    }
                } else {
                    for p in 0..kc {
                        let row = pc + p;
                        for r in 0..ro {
                            *dst.add(r) = src.load_scalar(row + (col0 + r) * ld);
                        }
                        for r in ro..P {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(P);
                    }
                }
                or += P;
            }
        }
        CachedSrc::Wide(w) => {
            let mut or = 0;
            while or < outer {
                let ro = (outer - or).min(P);
                let col0 = oc + or;
                if ro == P {
                    let mut p = 0;
                    while p + 4 <= kc {
                        let row = pc + p;
                        for g in 0..(P / 4) {
                            let c0 = col0 + g * 4;
                            let r0 = _mm256_cvtps_pd(_mm_loadu_ps(w.add(row + c0 * ld)));
                            let r1 = _mm256_cvtps_pd(_mm_loadu_ps(w.add(row + (c0 + 1) * ld)));
                            let r2 = _mm256_cvtps_pd(_mm_loadu_ps(w.add(row + (c0 + 2) * ld)));
                            let r3 = _mm256_cvtps_pd(_mm_loadu_ps(w.add(row + (c0 + 3) * ld)));
                            let t0 = _mm256_unpacklo_pd(r0, r1);
                            let t1 = _mm256_unpackhi_pd(r0, r1);
                            let t2 = _mm256_unpacklo_pd(r2, r3);
                            let t3 = _mm256_unpackhi_pd(r2, r3);
                            _mm256_storeu_pd(dst.add(g * 4), _mm256_permute2f128_pd(t0, t2, 0x20));
                            _mm256_storeu_pd(dst.add(P + g * 4), _mm256_permute2f128_pd(t1, t3, 0x20));
                            _mm256_storeu_pd(dst.add(2 * P + g * 4), _mm256_permute2f128_pd(t0, t2, 0x31));
                            _mm256_storeu_pd(dst.add(3 * P + g * 4), _mm256_permute2f128_pd(t1, t3, 0x31));
                        }
                        dst = dst.add(4 * P);
                        p += 4;
                    }
                    while p < kc {
                        let row = pc + p;
                        for r in 0..P {
                            *dst.add(r) = *w.add(row + (col0 + r) * ld) as f64;
                        }
                        dst = dst.add(P);
                        p += 1;
                    }
                } else {
                    for p in 0..kc {
                        let row = pc + p;
                        for r in 0..ro {
                            *dst.add(r) = *w.add(row + (col0 + r) * ld) as f64;
                        }
                        for r in ro..P {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(P);
                    }
                }
                or += P;
            }
        }
    }
}

/// Fused AVX2/AVX-512F GEMM reading directly from compact [`super::encode::CachedResidues`]
/// operands into `PACK` micro-panels without intermediate `f64` decode buffers.
///
/// Caller must ensure `has_avx2_fma()` (and `has_avx512f()` when `use_avx512`).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_cached(
    use_avx512: bool,
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    ra: &super::encode::CachedResidues,
    a_off: usize,
    lda: usize,
    rb: &super::encode::CachedResidues,
    b_off: usize,
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    accumulate: bool,
    upper_diag_offset: Option<isize>,
) {
    if use_avx512 {
        gemm_cached_impl::<MC512, NC512, MR512, NR512, true>(
            ta,
            tb,
            m,
            n,
            k,
            ra,
            a_off,
            lda,
            rb,
            b_off,
            ldb,
            c,
            ldc,
            accumulate,
            upper_diag_offset,
        );
    } else {
        gemm_cached_impl::<MC, NC, MR, NR, false>(
            ta,
            tb,
            m,
            n,
            k,
            ra,
            a_off,
            lda,
            rb,
            b_off,
            ldb,
            c,
            ldc,
            accumulate,
            upper_diag_offset,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn gemm_cached_impl<
    const P_MC: usize,
    const P_NC: usize,
    const P_MR: usize,
    const P_NR: usize,
    const AVX512: bool,
>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    ra: &super::encode::CachedResidues,
    a_off: usize,
    lda: usize,
    rb: &super::encode::CachedResidues,
    b_off: usize,
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    accumulate: bool,
    upper_diag_offset: Option<isize>,
) {
    let (ta, tb) = (ta.to_ascii_uppercase(), tb.to_ascii_uppercase());
    assert!(matches!(ta, b'N' | b'T') && matches!(tb, b'N' | b'T'));
    if m == 0 || n == 0 {
        return;
    }
    assert!(ldc >= m);
    assert!((m - 1) + (n - 1) * ldc < c.len());
    if k == 0 {
        if !accumulate {
            for col in c.chunks_mut(ldc.max(1)).take(n) {
                col[..m].fill(0.0);
            }
        }
        return;
    }
    assert!(lda >= if ta == b'N' { m } else { k });
    assert!(ldb >= if tb == b'N' { k } else { n });

    let a_max = a_off
        + if ta == b'N' {
            (m - 1) + (k - 1) * lda
        } else {
            (k - 1) + (m - 1) * lda
        };
    let b_max = b_off
        + if tb == b'N' {
            (k - 1) + (n - 1) * ldb
        } else {
            (n - 1) + (k - 1) * ldb
        };

    let to_src = |r: &super::encode::CachedResidues, off: usize, max: usize| match r {
        super::encode::CachedResidues::Narrow(lo, hi) => {
            assert!(max < lo.len() && max < hi.len());
            unsafe { CachedSrc::Narrow(lo.as_ptr().add(off), hi.as_ptr().add(off)) }
        }
        super::encode::CachedResidues::Wide(w) => {
            assert!(max < w.len());
            unsafe { CachedSrc::Wide(w.as_ptr().add(off)) }
        }
    };
    let src_a = to_src(ra, a_off, a_max);
    let src_b = to_src(rb, b_off, b_max);

    let mc_max = m.min(P_MC);
    let nc_max = n.min(P_NC);
    let kc_max = k.min(KC);
    let a_need = mc_max.div_ceil(P_MR) * P_MR * kc_max;
    let b_need = nc_max.div_ceil(P_NR) * P_NR * kc_max;

    with_pack_buf(a_need, b_need, |pack_a, pack_b| {
        let mut jc = 0;
        while jc < n {
            let nc = (n - jc).min(P_NC);
            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(KC);
                let add = accumulate || pc > 0;
                unsafe {
                    if tb == b'N' {
                        pack_cached_transposed_avx2::<P_NR>(
                            nc,
                            kc,
                            src_b,
                            ldb,
                            jc,
                            pc,
                            pack_b.as_mut_ptr(),
                        );
                    } else if AVX512 {
                        pack_cached_contig_avx512f::<P_NR>(
                            nc,
                            kc,
                            src_b,
                            ldb,
                            jc,
                            pc,
                            pack_b.as_mut_ptr(),
                        );
                    } else {
                        pack_cached_contig_avx2::<P_NR>(
                            nc,
                            kc,
                            src_b,
                            ldb,
                            jc,
                            pc,
                            pack_b.as_mut_ptr(),
                        );
                    }
                }
                // When only the upper triangle `row <= col + diag_off` is read,
                // cap rows to `min(m, jc + nc + diag_off)` so dead lower-triangle
                // strips of `A` are never packed or multiplied.
                let m_active = match upper_diag_offset {
                    Some(off) => {
                        let lim = (jc + nc) as isize + off;
                        if lim <= 0 {
                            0
                        } else {
                            m.min(lim as usize)
                        }
                    }
                    None => m,
                };
                let mut ic = 0;
                while ic < m_active {
                    let mc = (m_active - ic).min(P_MC);
                    unsafe {
                        if ta == b'N' {
                            if AVX512 {
                                pack_cached_contig_avx512f::<P_MR>(
                                    mc,
                                    kc,
                                    src_a,
                                    lda,
                                    ic,
                                    pc,
                                    pack_a.as_mut_ptr(),
                                );
                            } else {
                                pack_cached_contig_avx2::<P_MR>(
                                    mc,
                                    kc,
                                    src_a,
                                    lda,
                                    ic,
                                    pc,
                                    pack_a.as_mut_ptr(),
                                );
                            }
                        } else {
                            pack_cached_transposed_avx2::<P_MR>(
                                mc,
                                kc,
                                src_a,
                                lda,
                                ic,
                                pc,
                                pack_a.as_mut_ptr(),
                            );
                        }
                    }
                    let mut jr = 0;
                    while jr < nc {
                        let rn = (nc - jr).min(P_NR);
                        let pb = &pack_b[(jr / P_NR) * (kc * P_NR)..];
                        let ir_limit = match upper_diag_offset {
                            Some(off) => {
                                let lim = (jc + jr + rn) as isize + off - ic as isize;
                                if lim <= 0 {
                                    0
                                } else {
                                    mc.min(lim as usize)
                                }
                            }
                            None => mc,
                        };
                        let mut ir = 0;
                        while ir < ir_limit {
                            let rm = (mc - ir).min(P_MR);
                            let pa = &pack_a[(ir / P_MR) * (kc * P_MR)..];
                            let c_off = (ic + ir) + (jc + jr) * ldc;
                            unsafe {
                                if AVX512 {
                                    dispatch_avx512f_kernel(
                                        kc,
                                        pa.as_ptr(),
                                        pb.as_ptr(),
                                        c.as_mut_ptr().add(c_off),
                                        ldc,
                                        rm,
                                        rn,
                                        add,
                                    );
                                } else {
                                    dispatch_avx2_kernel(
                                        kc,
                                        pa.as_ptr(),
                                        pb.as_ptr(),
                                        c.as_mut_ptr().add(c_off),
                                        ldc,
                                        rm,
                                        rn,
                                        add,
                                    );
                                }
                            }
                            ir += P_MR;
                        }
                        jr += P_NR;
                    }
                    ic += P_MC;
                }
                pc += KC;
            }
            jc += P_NC;
        }
    });
}

#[cfg(target_arch = "x86_64")]
macro_rules! def_avx512_kernel {
    (
        $name:ident,
        $rows:expr,
        $(($r:expr, $a:ident, $c0:ident, $c1:ident, $c2:ident, $c3:ident, $c4:ident, $c5:ident, $c6:ident, $c7:ident)),+ $(,)?
    ) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name(
            k: usize,
            mut pa: *const f64,
            mut pb: *const f64,
            c: *mut f64,
            ldc: usize,
            rm: usize,
            rn: usize,
            accumulate: bool,
        ) {
            use std::arch::x86_64::*;
            let z = _mm512_setzero_pd();
            $(let (mut $c0, mut $c1, mut $c2, mut $c3, mut $c4, mut $c5, mut $c6, mut $c7) =
                (z, z, z, z, z, z, z, z);)+

            macro_rules! step {
                () => {
                    $(let $a = _mm512_loadu_pd(pa.add($r * 8));)+
                    let b0 = _mm512_set1_pd(*pb);
                    $($c0 = _mm512_fmadd_pd($a, b0, $c0);)+
                    let b1 = _mm512_set1_pd(*pb.add(1));
                    $($c1 = _mm512_fmadd_pd($a, b1, $c1);)+
                    let b2 = _mm512_set1_pd(*pb.add(2));
                    $($c2 = _mm512_fmadd_pd($a, b2, $c2);)+
                    let b3 = _mm512_set1_pd(*pb.add(3));
                    $($c3 = _mm512_fmadd_pd($a, b3, $c3);)+
                    let b4 = _mm512_set1_pd(*pb.add(4));
                    $($c4 = _mm512_fmadd_pd($a, b4, $c4);)+
                    let b5 = _mm512_set1_pd(*pb.add(5));
                    $($c5 = _mm512_fmadd_pd($a, b5, $c5);)+
                    let b6 = _mm512_set1_pd(*pb.add(6));
                    $($c6 = _mm512_fmadd_pd($a, b6, $c6);)+
                    let b7 = _mm512_set1_pd(*pb.add(7));
                    $($c7 = _mm512_fmadd_pd($a, b7, $c7);)+
                    pa = pa.add(MR512);
                    pb = pb.add(NR512);
                };
            }

            let mut p = k;
            while p >= 4 {
                step!();
                step!();
                step!();
                step!();
                p -= 4;
            }
            while p > 0 {
                step!();
                p -= 1;
            }

            let cols = [
                [$($c0),+],
                [$($c1),+],
                [$($c2),+],
                [$($c3),+],
                [$($c4),+],
                [$($c5),+],
                [$($c6),+],
                [$($c7),+],
            ];
            if rm == $rows && rn == NR512 {
                for (j, col) in cols.into_iter().enumerate() {
                    let dst = c.add(j * ldc);
                    if accumulate {
                        for (g, v) in col.into_iter().enumerate() {
                            _mm512_storeu_pd(dst.add(g * 8), _mm512_add_pd(_mm512_loadu_pd(dst.add(g * 8)), v));
                        }
                    } else {
                        for (g, v) in col.into_iter().enumerate() {
                            _mm512_storeu_pd(dst.add(g * 8), v);
                        }
                    }
                }
            } else {
                let mut tmp = [0.0f64; $rows * NR512];
                for (j, col) in cols.into_iter().enumerate() {
                    let tp = tmp.as_mut_ptr().add(j * $rows);
                    for (g, v) in col.into_iter().enumerate() {
                        _mm512_storeu_pd(tp.add(g * 8), v);
                    }
                }
                for j in 0..rn {
                    let dst = c.add(j * ldc);
                    let tcol = j * $rows;
                    if accumulate {
                        for i in 0..rm {
                            *dst.add(i) += tmp[tcol + i];
                        }
                    } else {
                        std::ptr::copy_nonoverlapping(tmp.as_ptr().add(tcol), dst, rm);
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
def_avx512_kernel!(
    kernel_24x8_avx512f,
    24,
    (0, a0, c00, c01, c02, c03, c04, c05, c06, c07),
    (1, a1, c10, c11, c12, c13, c14, c15, c16, c17),
    (2, a2, c20, c21, c22, c23, c24, c25, c26, c27),
);
#[cfg(target_arch = "x86_64")]
def_avx512_kernel!(
    kernel_16x8_avx512f,
    16,
    (0, a0, c00, c01, c02, c03, c04, c05, c06, c07),
    (1, a1, c10, c11, c12, c13, c14, c15, c16, c17),
);
#[cfg(target_arch = "x86_64")]
def_avx512_kernel!(
    kernel_8x8_avx512f,
    8,
    (0, a0, c00, c01, c02, c03, c04, c05, c06, c07),
);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_avx512f_kernel(
    k: usize,
    pa: *const f64,
    pb: *const f64,
    c: *mut f64,
    ldc: usize,
    rm: usize,
    rn: usize,
    accumulate: bool,
) {
    if rm <= 8 {
        kernel_8x8_avx512f(k, pa, pb, c, ldc, rm, rn, accumulate);
    } else if rm <= 16 {
        kernel_16x8_avx512f(k, pa, pb, c, ldc, rm, rn, accumulate);
    } else {
        kernel_24x8_avx512f(k, pa, pb, c, ldc, rm, rn, accumulate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microgemm_matches_exact_integer_oracle() {
        let shapes = [
            (1, 1, 1),
            (3, 5, 7),
            (4, 4, 15),
            (8, 4, 16),
            (12, 4, 16),
            (13, 5, 17),
            // Partial Aᵀ/B panels, non-unit leading padding and K tails.
            (11, 3, 259),
            (16, 16, 20),
            (16, 9, 257),
            (17, 10, 258),
            (23, 11, 259),
            (24, 12, 260),
            (31, 15, 3),
            (53, 53, 53),
            (101, 67, 263),
            (24, 8, 256),
            (145, 129, 260),
        ];
        for (m, n, k) in shapes {
            for (ta, tb) in [(b'N', b'N'), (b'N', b'T'), (b'T', b'N'), (b'T', b'T')] {
                let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
                let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
                let lda = ar + 3;
                let ldb = br + 2;
                let ldc = m + 5;
                let mut a = vec![0.0; lda * ac];
                let mut b = vec![0.0; ldb * bc];
                for col in 0..ac {
                    for row in 0..ar {
                        a[row + col * lda] = (((row * 7 + col * 13) % 23) as i64 - 11) as f64;
                    }
                }
                for col in 0..bc {
                    for row in 0..br {
                        b[row + col * ldb] = (((row * 11 + col * 5) % 19) as i64 - 9) as f64;
                    }
                }
                for accumulate in [false, true] {
                    let mut c = vec![0.0; ldc * n];
                    let mut expected = vec![0.0; ldc * n];
                    for col in 0..n {
                        for row in 0..m {
                            let init = ((row * 3 + col * 5) % 17) as f64;
                            c[row + col * ldc] = init;
                            expected[row + col * ldc] = if accumulate { init } else { 0.0 };
                            let mut s = 0.0;
                            for p in 0..k {
                                let av = if ta == b'N' {
                                    a[row + p * lda]
                                } else {
                                    a[p + row * lda]
                                };
                                let bv = if tb == b'N' {
                                    b[p + col * ldb]
                                } else {
                                    b[col + p * ldb]
                                };
                                s += av * bv;
                            }
                            expected[row + col * ldc] += s;
                        }
                    }
                    gemm_f64(ta, tb, m, n, k, &a, lda, &b, ldb, &mut c, ldc, accumulate);
                    assert_eq!(c, expected, "mismatch for ({m},{n},{k}) {ta}/{tb} acc={accumulate}");
                }
            }
        }
    }

    #[test]
    fn tight_transposed_left_panel_including_short_edges() {
        for (m, n, k) in [
            (1, 1, 1),
            (5, 7, 2),
            (9, 13, 3),
            (17, 11, 127),
            (31, 32, 252),
            (144, 128, 256),
        ] {
            let a: Vec<f64> = (0..m * k).map(|i| (i % 953) as f64 - 405.0).collect();
            let b: Vec<f64> = (0..n * k).map(|i| 537.0 - (i % 719) as f64).collect();
            let mut c = vec![1234.0; m * n + 1];
            gemm_f64(b'T', b'N', m, n, k, &a, k, &b, k, &mut c[..m * n], m, false);
            for j in 0..n {
                for i in 0..m {
                    let dot: f64 = (0..k).map(|p| a[i * k + p] * b[j * k + p]).sum();
                    assert_eq!(c[j * m + i], dot, "{m}×{n}×{k} at ({i},{j})");
                }
            }
            assert_eq!(c[m * n], 1234.0);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn upper_product_keeps_partial_diagonal_tiles_and_offset_panels() {
        for (m, n, k, offset) in [
            (9, 7, 1, 0),
            (97, 113, 19, 0),
            (419, 163, 33, 256),
            (512, 256, 7, 256),
        ] {
            let a: Vec<_> = (0..m * k).map(|i| (i % 317) as f64 - 151.0).collect();
            let b: Vec<_> = (0..n * k).map(|i| (i % 137) as f64 - 40.0).collect();
            let mut c = vec![f64::NAN; m * n + 1];
            if !try_gram_tile(m, n, k, &a, &b, &mut c[..m * n], offset) {
                return;
            }
            for j in 0..n {
                for i in 0..m.min(offset + j + 1) {
                    let dot: f64 = (0..k).map(|p| a[i * k + p] * b[j * k + p]).sum();
                    assert_eq!(c[j * m + i], dot);
                }
            }
            assert!(c[m * n].is_nan());
        }
    }

    #[test]
    fn gemm_prepacked_crt_matches_exact_integer_oracle() {
        let nr = crt_nr();
        for m in [1, 7, 8, 9, 16, 17, 24, 25, 36, 64, 147] {
            for n in [1, 3, 4, 7, 8, 9, 16, 32, 127, 128] {
                for k in [1, 7, 24, 65] {
                    let lda = m + 3;
                    let ldc = m + 2;
                    let mut a = vec![0.0; lda * k];
                    for col in 0..k {
                        for row in 0..m {
                            a[row + col * lda] = (((row * 5 + col * 11) % 23) as i64 - 11) as f64;
                        }
                    }
                    let mut b = vec![0.0; k * n];
                    for col in 0..n {
                        for row in 0..k {
                            b[row + col * k] = (((row * 7 + col * 3) % 19) as i64 - 9) as f64;
                        }
                    }
                    let pa = pack_a_full(m, k, &a, lda);
                    let mut pb = vec![0.0; n.div_ceil(nr) * nr * k];
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if crate::algebra::has_avx512f() {
                            pack_panel::<NR512>(false, n, k, b.as_ptr(), k, 0, 0, pb.as_mut_ptr());
                        } else {
                            pack_panel::<NR>(false, n, k, b.as_ptr(), k, 0, 0, pb.as_mut_ptr());
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        pack_panel::<NR>(false, n, k, b.as_ptr(), k, 0, 0, pb.as_mut_ptr());
                    };
                    let mut c = vec![0.0; ldc * n];
                    gemm_prepacked_crt(m, n, k, &pa, &pb, &mut c, ldc);
                    let mut expected = vec![0.0; ldc * n];
                    for col in 0..n {
                        for row in 0..m {
                            let mut s = 0.0;
                            for p in 0..k {
                                s += a[row + p * lda] * b[p + col * k];
                            }
                            expected[row + col * ldc] = s;
                        }
                    }
                    assert_eq!(c, expected, "prepacked CRT mismatch for ({m},{n},{k})");
                }
            }
        }
    }
}
