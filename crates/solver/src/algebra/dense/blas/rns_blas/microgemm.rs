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

pub(super) const CRT_NR: usize = NR;

#[cfg(target_arch = "x86_64")]
const MC: usize = 144; // 12 * 12: covers m <= 144 in a single ic pass
#[cfg(not(target_arch = "x86_64"))]
const MC: usize = 128; // 16 * 8

const NC: usize = 128;
const KC: usize = 256;

pub(super) const CRT_MC: usize = MC;
pub(super) const CRT_KC: usize = KC;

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
    let use_micro = !cfg!(target_os = "macos")
        && rayon::current_thread_index().is_some()
        && (m as u128) * (n as u128) * (k as u128) <= (64u128 * 64 * 64);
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
    debug_assert!(m <= MC && k <= KC);
    let len = m.div_ceil(MR) * MR * k;
    let mut out = vec![0.0; len];
    if m > 0 && k > 0 {
        // SAFETY: `a` has at least `m × k` with stride `lda`; `out` has `len`.
        unsafe { pack_a_panel(b'N', m, k, a.as_ptr(), lda, 0, 0, out.as_mut_ptr()) };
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
    debug_assert!(m <= MC && k <= KC && n <= NC);
    if m == 0 || n == 0 || k == 0 {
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
                        if rm <= 4 {
                            kernel_4x4_avx2_fma(k, pa.as_ptr(), pb.as_ptr(), c.as_mut_ptr().add(c_off), ldc, rm, rn, false);
                        } else if rm <= 8 {
                            kernel_8x4_avx2_fma(k, pa.as_ptr(), pb.as_ptr(), c.as_mut_ptr().add(c_off), ldc, rm, rn, false);
                        } else {
                            kernel_12x4_avx2_fma(k, pa.as_ptr(), pb.as_ptr(), c.as_mut_ptr().add(c_off), ldc, rm, rn, false);
                        }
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
    let mc_max = m.min(MC);
    let nc_max = n.min(NC);
    let kc_max = k.min(KC);
    let a_need = mc_max.div_ceil(MR) * MR * kc_max;
    let b_need = nc_max.div_ceil(NR) * NR * kc_max;

    let mut run = |pack_a: &mut [f64], pack_b: &mut [f64]| {
        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = crate::algebra::has_avx2_fma();

        let mut jc = 0;
        while jc < n {
            let nc = (n - jc).min(NC);
            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(KC);
                let add = accumulate || pc > 0;
                // SAFETY: caller bounds-checked `b` for `(tb, k, n, ldb)` and `pack_b` has `b_need`.
                unsafe {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2_fma && tb == b'N' {
                        pack_b_panel_n_avx2(kc, nc, b.as_ptr(), ldb, pc, jc, pack_b.as_mut_ptr());
                    } else {
                        pack_b_panel(tb, kc, nc, b.as_ptr(), ldb, pc, jc, pack_b.as_mut_ptr());
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    pack_b_panel(tb, kc, nc, b.as_ptr(), ldb, pc, jc, pack_b.as_mut_ptr());
                }
                if alpha != 1.0 {
                    let b_used = nc.div_ceil(NR) * NR * kc;
                    for v in &mut pack_b[..b_used] {
                        *v *= alpha;
                    }
                }

                let mut ic = 0;
                while ic < m {
                    let mc = (m - ic).min(MC);
                    // SAFETY: caller bounds-checked `a` for `(ta, m, k, lda)` and `pack_a` has `a_need`.
                    unsafe {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2_fma && ta == b'T' {
                            pack_a_panel_t_avx2(
                                mc,
                                kc,
                                a.as_ptr(),
                                lda,
                                ic,
                                pc,
                                pack_a.as_mut_ptr(),
                            );
                        } else {
                            pack_a_panel(ta, mc, kc, a.as_ptr(), lda, ic, pc, pack_a.as_mut_ptr());
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        pack_a_panel(ta, mc, kc, a.as_ptr(), lda, ic, pc, pack_a.as_mut_ptr());
                    }

                    let mut jr = 0;
                    while jr < nc {
                        let rn = (nc - jr).min(NR);
                        let pb = &pack_b[(jr / NR) * (kc * NR)..];
                        let mut ir = 0;
                        while ir < mc {
                            let rm = (mc - ir).min(MR);
                            let pa = &pack_a[(ir / MR) * (kc * MR)..];
                            let c_off = (ic + ir) + (jc + jr) * ldc;
                            #[cfg(target_arch = "x86_64")]
                            {
                                if use_avx2_fma {
                                    // SAFETY: AVX2+FMA checked above; slices are sized for
                                    // `kc * MR`, `kc * NR`, and `rm × rn` in `c`.
                                    unsafe {
                                        if rm <= 4 {
                                            kernel_4x4_avx2_fma(
                                                kc,
                                                pa.as_ptr(),
                                                pb.as_ptr(),
                                                c.as_mut_ptr().add(c_off),
                                                ldc,
                                                rm,
                                                rn,
                                                add,
                                            );
                                        } else if rm <= 8 {
                                            kernel_8x4_avx2_fma(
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
                                            kernel_12x4_avx2_fma(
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
                                } else {
                                    kernel_scalar(kc, pa, pb, &mut c[c_off..], ldc, rm, rn, add);
                                }
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                // SAFETY: NEON is mandatory on aarch64; slices are bounds-checked.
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
                            ir += MR;
                        }
                        jr += NR;
                    }
                    ic += MC;
                }
                pc += KC;
            }
            jc += NC;
        }
    };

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

/// Pack `mc × kc` slice of `op(A)` into `MR`-row micro-panels contiguous along `k`.
/// Never computes out-of-bounds `pointer::add` past the final column.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_a_panel(
    ta: u8,
    mc: usize,
    kc: usize,
    a: *const f64,
    lda: usize,
    ic: usize,
    pc: usize,
    mut dst: *mut f64,
) {
    let mut ir = 0;
    while ir < mc {
        let rm = (mc - ir).min(MR);
        if ta == b'N' {
            let row0 = ic + ir;
            if rm == MR {
                for p in 0..kc {
                    let src = a.add(row0 + (pc + p) * lda);
                    std::ptr::copy_nonoverlapping(src, dst, MR);
                    dst = dst.add(MR);
                }
            } else {
                for p in 0..kc {
                    let src = a.add(row0 + (pc + p) * lda);
                    std::ptr::copy_nonoverlapping(src, dst, rm);
                    for r in rm..MR {
                        *dst.add(r) = 0.0;
                    }
                    dst = dst.add(MR);
                }
            }
        } else if rm == MR {
            let col0 = ic + ir;
            for p in 0..kc {
                let row = pc + p;
                for r in 0..MR {
                    *dst.add(r) = *a.add(row + (col0 + r) * lda);
                }
                dst = dst.add(MR);
            }
        } else {
            let col0 = ic + ir;
            for p in 0..kc {
                let row = pc + p;
                for r in 0..rm {
                    *dst.add(r) = *a.add(row + (col0 + r) * lda);
                }
                for r in rm..MR {
                    *dst.add(r) = 0.0;
                }
                dst = dst.add(MR);
            }
        }
        ir += MR;
    }
}

/// AVX2 4×4 transposed packing of `A^T` (`mc × kc`, i.e., `kc` rows × `mc` cols of `A`)
/// into `MR = 12`-row micro-panels contiguous along `k`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_a_panel_t_avx2(
    mc: usize,
    kc: usize,
    a: *const f64,
    lda: usize,
    ic: usize,
    pc: usize,
    mut dst: *mut f64,
) {
    use std::arch::x86_64::*;

    let mut ir = 0;
    while ir < mc {
        let rm = (mc - ir).min(MR);
        let col0 = ic + ir;
        if rm == MR {
            let mut p = 0;
            while p + 4 <= kc {
                let row = pc + p;
                for g in 0..3 {
                    let c0 = col0 + g * 4;
                    let r0 = _mm256_loadu_pd(a.add(row + c0 * lda));
                    let r1 = _mm256_loadu_pd(a.add(row + (c0 + 1) * lda));
                    let r2 = _mm256_loadu_pd(a.add(row + (c0 + 2) * lda));
                    let r3 = _mm256_loadu_pd(a.add(row + (c0 + 3) * lda));
                    let t0 = _mm256_unpacklo_pd(r0, r1);
                    let t1 = _mm256_unpackhi_pd(r0, r1);
                    let t2 = _mm256_unpacklo_pd(r2, r3);
                    let t3 = _mm256_unpackhi_pd(r2, r3);
                    let out0 = _mm256_permute2f128_pd(t0, t2, 0x20);
                    let out1 = _mm256_permute2f128_pd(t1, t3, 0x20);
                    let out2 = _mm256_permute2f128_pd(t0, t2, 0x31);
                    let out3 = _mm256_permute2f128_pd(t1, t3, 0x31);
                    _mm256_storeu_pd(dst.add(g * 4), out0);
                    _mm256_storeu_pd(dst.add(MR + g * 4), out1);
                    _mm256_storeu_pd(dst.add(2 * MR + g * 4), out2);
                    _mm256_storeu_pd(dst.add(3 * MR + g * 4), out3);
                }
                dst = dst.add(4 * MR);
                p += 4;
            }
            while p < kc {
                let row = pc + p;
                for r in 0..MR {
                    *dst.add(r) = *a.add(row + (col0 + r) * lda);
                }
                dst = dst.add(MR);
                p += 1;
            }
        } else {
            for p in 0..kc {
                let row = pc + p;
                for r in 0..rm {
                    *dst.add(r) = *a.add(row + (col0 + r) * lda);
                }
                for r in rm..MR {
                    *dst.add(r) = 0.0;
                }
                dst = dst.add(MR);
            }
        }
        ir += MR;
    }
}

/// Pack `kc × nc` slice of `op(B)` into `NR`-col micro-panels contiguous along `k`.
/// Never computes out-of-bounds `pointer::add` past the final column.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_b_panel(
    tb: u8,
    kc: usize,
    nc: usize,
    b: *const f64,
    ldb: usize,
    pc: usize,
    jc: usize,
    mut dst: *mut f64,
) {
    let mut jr = 0;
    while jr < nc {
        let rn = (nc - jr).min(NR);
        if tb == b'N' {
            let col0 = jc + jr;
            if rn == NR {
                let b0 = b.add(pc + col0 * ldb);
                let b1 = b.add(pc + (col0 + 1) * ldb);
                let b2 = b.add(pc + (col0 + 2) * ldb);
                let b3 = b.add(pc + (col0 + 3) * ldb);
                for p in 0..kc {
                    *dst = *b0.add(p);
                    *dst.add(1) = *b1.add(p);
                    *dst.add(2) = *b2.add(p);
                    *dst.add(3) = *b3.add(p);
                    dst = dst.add(NR);
                }
            } else {
                for p in 0..kc {
                    let row = pc + p;
                    for j in 0..rn {
                        *dst.add(j) = *b.add(row + (col0 + j) * ldb);
                    }
                    for j in rn..NR {
                        *dst.add(j) = 0.0;
                    }
                    dst = dst.add(NR);
                }
            }
        } else {
            let row0 = jc + jr;
            if rn == NR {
                for p in 0..kc {
                    let src = b.add(row0 + (pc + p) * ldb);
                    std::ptr::copy_nonoverlapping(src, dst, NR);
                    dst = dst.add(NR);
                }
            } else {
                for p in 0..kc {
                    let src = b.add(row0 + (pc + p) * ldb);
                    std::ptr::copy_nonoverlapping(src, dst, rn);
                    for j in rn..NR {
                        *dst.add(j) = 0.0;
                    }
                    dst = dst.add(NR);
                }
            }
        }
        jr += NR;
    }
}

/// AVX2 4×4 transposed packing of `B` (`tb == b'N'`, `kc × nc` column-major)
/// into `NR = 4`-col micro-panels contiguous along `k`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_b_panel_n_avx2(
    kc: usize,
    nc: usize,
    b: *const f64,
    ldb: usize,
    pc: usize,
    jc: usize,
    mut dst: *mut f64,
) {
    use std::arch::x86_64::*;

    let mut jr = 0;
    while jr < nc {
        let rn = (nc - jr).min(NR);
        let col0 = jc + jr;
        if rn == NR {
            let b0 = b.add(pc + col0 * ldb);
            let b1 = b.add(pc + (col0 + 1) * ldb);
            let b2 = b.add(pc + (col0 + 2) * ldb);
            let b3 = b.add(pc + (col0 + 3) * ldb);
            let mut p = 0;
            while p + 4 <= kc {
                let r0 = _mm256_loadu_pd(b0.add(p));
                let r1 = _mm256_loadu_pd(b1.add(p));
                let r2 = _mm256_loadu_pd(b2.add(p));
                let r3 = _mm256_loadu_pd(b3.add(p));
                let t0 = _mm256_unpacklo_pd(r0, r1);
                let t1 = _mm256_unpackhi_pd(r0, r1);
                let t2 = _mm256_unpacklo_pd(r2, r3);
                let t3 = _mm256_unpackhi_pd(r2, r3);
                _mm256_storeu_pd(dst, _mm256_permute2f128_pd(t0, t2, 0x20));
                _mm256_storeu_pd(dst.add(4), _mm256_permute2f128_pd(t1, t3, 0x20));
                _mm256_storeu_pd(dst.add(8), _mm256_permute2f128_pd(t0, t2, 0x31));
                _mm256_storeu_pd(dst.add(12), _mm256_permute2f128_pd(t1, t3, 0x31));
                dst = dst.add(16);
                p += 4;
            }
            while p < kc {
                *dst = *b0.add(p);
                *dst.add(1) = *b1.add(p);
                *dst.add(2) = *b2.add(p);
                *dst.add(3) = *b3.add(p);
                dst = dst.add(NR);
                p += 1;
            }
        } else {
            for p in 0..kc {
                let row = pc + p;
                for j in 0..rn {
                    *dst.add(j) = *b.add(row + (col0 + j) * ldb);
                }
                for j in rn..NR {
                    *dst.add(j) = 0.0;
                }
                dst = dst.add(NR);
            }
        }
        jr += NR;
    }
}

/// 12×4 AVX2+FMA microkernel: 12 YMM accumulators + 3 YMM A-loads + 1 YMM B-broadcast
/// = 16/16 YMM registers (zero spills, 12 FMAs per 7 loads = 1.71 FMAs/load).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_12x4_avx2_fma(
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

    let mut c00 = _mm256_setzero_pd();
    let mut c10 = _mm256_setzero_pd();
    let mut c20 = _mm256_setzero_pd();
    let mut c01 = _mm256_setzero_pd();
    let mut c11 = _mm256_setzero_pd();
    let mut c21 = _mm256_setzero_pd();
    let mut c02 = _mm256_setzero_pd();
    let mut c12 = _mm256_setzero_pd();
    let mut c22 = _mm256_setzero_pd();
    let mut c03 = _mm256_setzero_pd();
    let mut c13 = _mm256_setzero_pd();
    let mut c23 = _mm256_setzero_pd();

    macro_rules! step {
        () => {
            let a0 = _mm256_loadu_pd(pa);
            let a1 = _mm256_loadu_pd(pa.add(4));
            let a2 = _mm256_loadu_pd(pa.add(8));
            let b0 = _mm256_broadcast_sd(&*pb);
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            let b1 = _mm256_broadcast_sd(&*pb.add(1));
            c01 = _mm256_fmadd_pd(a0, b1, c01);
            c11 = _mm256_fmadd_pd(a1, b1, c11);
            c21 = _mm256_fmadd_pd(a2, b1, c21);
            let b2 = _mm256_broadcast_sd(&*pb.add(2));
            c02 = _mm256_fmadd_pd(a0, b2, c02);
            c12 = _mm256_fmadd_pd(a1, b2, c12);
            c22 = _mm256_fmadd_pd(a2, b2, c22);
            let b3 = _mm256_broadcast_sd(&*pb.add(3));
            c03 = _mm256_fmadd_pd(a0, b3, c03);
            c13 = _mm256_fmadd_pd(a1, b3, c13);
            c23 = _mm256_fmadd_pd(a2, b3, c23);
            pa = pa.add(MR);
            pb = pb.add(NR);
        };
    }

    let mut p = kc;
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

    if rm == MR && rn == NR {
        macro_rules! store_col {
            ($col:expr, $v0:expr, $v1:expr, $v2:expr) => {
                let ptr = c.add($col * ldc);
                if add {
                    _mm256_storeu_pd(ptr, _mm256_add_pd(_mm256_loadu_pd(ptr), $v0));
                    _mm256_storeu_pd(ptr.add(4), _mm256_add_pd(_mm256_loadu_pd(ptr.add(4)), $v1));
                    _mm256_storeu_pd(ptr.add(8), _mm256_add_pd(_mm256_loadu_pd(ptr.add(8)), $v2));
                } else {
                    _mm256_storeu_pd(ptr, $v0);
                    _mm256_storeu_pd(ptr.add(4), $v1);
                    _mm256_storeu_pd(ptr.add(8), $v2);
                }
            };
        }
        store_col!(0, c00, c10, c20);
        store_col!(1, c01, c11, c21);
        store_col!(2, c02, c12, c22);
        store_col!(3, c03, c13, c23);
    } else {
        let mut tmp = [0.0f64; MR * NR];
        let tp = tmp.as_mut_ptr();
        _mm256_storeu_pd(tp, c00);
        _mm256_storeu_pd(tp.add(4), c10);
        _mm256_storeu_pd(tp.add(8), c20);
        _mm256_storeu_pd(tp.add(12), c01);
        _mm256_storeu_pd(tp.add(16), c11);
        _mm256_storeu_pd(tp.add(20), c21);
        _mm256_storeu_pd(tp.add(24), c02);
        _mm256_storeu_pd(tp.add(28), c12);
        _mm256_storeu_pd(tp.add(32), c22);
        _mm256_storeu_pd(tp.add(36), c03);
        _mm256_storeu_pd(tp.add(40), c13);
        _mm256_storeu_pd(tp.add(44), c23);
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

/// 8×4 AVX2+FMA tail kernel for `5 <= rm <= 8` (skips the 4 zero-padded rows of `MR = 12`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_8x4_avx2_fma(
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

    let mut c00 = _mm256_setzero_pd();
    let mut c10 = _mm256_setzero_pd();
    let mut c01 = _mm256_setzero_pd();
    let mut c11 = _mm256_setzero_pd();
    let mut c02 = _mm256_setzero_pd();
    let mut c12 = _mm256_setzero_pd();
    let mut c03 = _mm256_setzero_pd();
    let mut c13 = _mm256_setzero_pd();

    macro_rules! kstep8 {
        () => {
            let a0 = _mm256_loadu_pd(pa);
            let a1 = _mm256_loadu_pd(pa.add(4));
            let b0 = _mm256_broadcast_sd(&*pb);
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            let b1 = _mm256_broadcast_sd(&*pb.add(1));
            c01 = _mm256_fmadd_pd(a0, b1, c01);
            c11 = _mm256_fmadd_pd(a1, b1, c11);
            let b2 = _mm256_broadcast_sd(&*pb.add(2));
            c02 = _mm256_fmadd_pd(a0, b2, c02);
            c12 = _mm256_fmadd_pd(a1, b2, c12);
            let b3 = _mm256_broadcast_sd(&*pb.add(3));
            c03 = _mm256_fmadd_pd(a0, b3, c03);
            c13 = _mm256_fmadd_pd(a1, b3, c13);
            pa = pa.add(MR);
            pb = pb.add(NR);
        };
    }
    let mut rem = kc;
    while rem >= 4 {
        kstep8!();
        kstep8!();
        kstep8!();
        kstep8!();
        rem -= 4;
    }
    while rem > 0 {
        kstep8!();
        rem -= 1;
    }

    if rm == 8 && rn == NR {
        macro_rules! store_col {
            ($col:expr, $v0:expr, $v1:expr) => {
                let ptr = c.add($col * ldc);
                if add {
                    _mm256_storeu_pd(ptr, _mm256_add_pd(_mm256_loadu_pd(ptr), $v0));
                    _mm256_storeu_pd(ptr.add(4), _mm256_add_pd(_mm256_loadu_pd(ptr.add(4)), $v1));
                } else {
                    _mm256_storeu_pd(ptr, $v0);
                    _mm256_storeu_pd(ptr.add(4), $v1);
                }
            };
        }
        store_col!(0, c00, c10);
        store_col!(1, c01, c11);
        store_col!(2, c02, c12);
        store_col!(3, c03, c13);
    } else {
        let mut tmp = [0.0f64; 8 * NR];
        let tp = tmp.as_mut_ptr();
        _mm256_storeu_pd(tp, c00);
        _mm256_storeu_pd(tp.add(4), c10);
        _mm256_storeu_pd(tp.add(8), c01);
        _mm256_storeu_pd(tp.add(12), c11);
        _mm256_storeu_pd(tp.add(16), c02);
        _mm256_storeu_pd(tp.add(20), c12);
        _mm256_storeu_pd(tp.add(24), c03);
        _mm256_storeu_pd(tp.add(28), c13);
        for j in 0..rn {
            let col = c.add(j * ldc);
            let tcol = j * 8;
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

/// 4×4 AVX2+FMA tail kernel for `1 <= rm <= 4` (skips the 8 zero-padded rows of `MR = 12`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn kernel_4x4_avx2_fma(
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

    let mut c0 = _mm256_setzero_pd();
    let mut c1 = _mm256_setzero_pd();
    let mut c2 = _mm256_setzero_pd();
    let mut c3 = _mm256_setzero_pd();

    macro_rules! kstep4 {
        () => {
            let a0 = _mm256_loadu_pd(pa);
            c0 = _mm256_fmadd_pd(a0, _mm256_broadcast_sd(&*pb), c0);
            c1 = _mm256_fmadd_pd(a0, _mm256_broadcast_sd(&*pb.add(1)), c1);
            c2 = _mm256_fmadd_pd(a0, _mm256_broadcast_sd(&*pb.add(2)), c2);
            c3 = _mm256_fmadd_pd(a0, _mm256_broadcast_sd(&*pb.add(3)), c3);
            pa = pa.add(MR);
            pb = pb.add(NR);
        };
    }
    let mut rem = kc;
    while rem >= 4 {
        kstep4!();
        kstep4!();
        kstep4!();
        kstep4!();
        rem -= 4;
    }
    while rem > 0 {
        kstep4!();
        rem -= 1;
    }

    if rm == 4 && rn == NR {
        macro_rules! store_col {
            ($col:expr, $v0:expr) => {
                let ptr = c.add($col * ldc);
                if add {
                    _mm256_storeu_pd(ptr, _mm256_add_pd(_mm256_loadu_pd(ptr), $v0));
                } else {
                    _mm256_storeu_pd(ptr, $v0);
                }
            };
        }
        store_col!(0, c0);
        store_col!(1, c1);
        store_col!(2, c2);
        store_col!(3, c3);
    } else {
        let mut tmp = [0.0f64; 4 * NR];
        let tp = tmp.as_mut_ptr();
        _mm256_storeu_pd(tp, c0);
        _mm256_storeu_pd(tp.add(4), c1);
        _mm256_storeu_pd(tp.add(8), c2);
        _mm256_storeu_pd(tp.add(12), c3);
        for j in 0..rn {
            let col = c.add(j * ldc);
            let tcol = j * 4;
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
            (16, 16, 20),
            (53, 53, 53),
            (101, 67, 263),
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
}
