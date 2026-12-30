//! Exact paired residues for AVX2 row-panel products.
//!
//! Each 23-bit modulus is the product of two different odd primes below
//! 4096. No prime is shared. We encode once modulo their product, split
//! into two signed 12-bit residues, and reconstruct only the tile. The
//! ordinary CRT then operates directly on the combined residues.

use super::*;
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
struct PairMod {
    p: f64,
    q: f64,
    a: f64,
    b: f64,
}

struct Table {
    moduli: Vec<u64>,
    factors: Vec<PairMod>,
}

pub(super) const MAX_DEPTH: usize = 512;

pub(super) fn supported() -> bool {
    crate::algebra::has_avx2_fma() && !crate::algebra::has_avx512f()
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let mut moduli = Vec::new();
        let mut factors = Vec::new();
        // sqrt(2^23) lies between 2896 and 2897. Consume each
        // side in opposite order, keeping large products first.
        let mut lo = 2895u64;
        for hi in (2897..4096).step_by(2).filter(|&n| is_prime(n)) {
            while lo > 1 && (!is_prime(lo) || lo * hi >= 1 << 23) {
                lo -= 2;
            }
            let modulus = lo * hi;
            if modulus < 1 << 22 {
                break;
            }
            let a = symmetric(hi * inverse(hi, lo), modulus);
            let b = 1. - a;
            assert!(a.abs() < (1 << 22) as f64 && b.abs() < (1 << 22) as f64);
            // Each dot fits i32 since 512·2047² < 2³¹. Bound the CRT
            // combination with this pair's actual centered coefficients
            // and radii, including every padded row, before using f64.
            let bound = (a.abs() as u64) * (lo / 2).pow(2) + (b.abs() as u64) * (hi / 2).pow(2);
            assert!(bound * (MAX_DEPTH as u64) < 1 << 53);
            moduli.push(modulus);
            factors.push(PairMod {
                p: lo as f64,
                q: hi as f64,
                a,
                b,
            });
            lo -= 2;
        }
        Table { moduli, factors }
    })
}

pub(super) fn try_plan(k: usize, needed: f64) -> Option<Plan> {
    if !(129..=MAX_DEPTH).contains(&k) || !supported() {
        return None;
    }
    Plan::from_basis(23, &table().moduli, needed)
}

pub(super) fn applies(plan: &Plan) -> bool {
    plan.bits == 23 && plan.primes.first() == table().moduli.first()
}

/// # Safety
/// Caller owns both destination spans in an aligned allocation of
/// len i32s. Offset, values.len() and len are multiples of 8. The plan
/// was selected by try_plan on this CPU.
pub(super) unsafe fn encode(
    values: &[f64],
    dst: *mut f64,
    offset: usize,
    len: usize,
    index: usize,
) {
    debug_assert!(offset % 8 == 0 && offset + values.len() <= len);
    unsafe {
        narrow(
            values,
            dst.cast::<i32>().add(offset / 2),
            len,
            table().factors[index],
        );
    }
}

/// Reuse the f64 scratch allocation as two adjacent i16 planes.
#[allow(clippy::too_many_arguments)]
pub(super) fn multiply(
    encoded: &[f64],
    i0: usize,
    j0: usize,
    m: usize,
    n: usize,
    k: usize,
    index: usize,
    out: &mut [f64],
    tmp: &mut Vec<i32>,
) {
    assert!(crate::algebra::has_avx2_fma());
    assert!(k > 0 && k <= MAX_DEPTH && k % 8 == 0 && m > 0 && n > 0);
    let cols = encoded.len() / (k / 2);
    assert!(i0 <= cols && m <= cols - i0 && j0 <= cols && n <= cols - j0);
    assert!(out.len() / m >= n);
    // SAFETY: both planes cover the selected rows and columns. The f64
    // allocation is fully initialized, aligned for i32 and borrowed read-only.
    // The tile fits the destination. The CPU check guards the target features.
    unsafe {
        let buf = std::slice::from_raw_parts(encoded.as_ptr().cast::<i32>(), 2 * encoded.len());
        product_narrow(buf, i0, j0, m, n, k, table().factors[index], out, tmp)
    }
}

// Hold two signed centered residues per input. Consecutive entries in
// a column are paired so a single VPMADDWD accounts for two inner indices.
#[target_feature(enable = "avx2,fma")]
unsafe fn narrow(values: &[f64], dst: *mut i32, len: usize, pair: PairMod) {
    assert!(values.len() % 8 == 0 && len % 8 == 0);
    unsafe {
        let (p, q) = (_mm256_set1_pd(pair.p), _mm256_set1_pd(pair.q));
        let (pi, qi) = (
            _mm256_set1_pd(pair.p.recip()),
            _mm256_set1_pd(pair.q.recip()),
        );
        let mut a = values.as_ptr();
        for i in (0..values.len()).step_by(8) {
            let x = _mm256_loadu_pd(a);
            let y = _mm256_loadu_pd(a.add(4));
            macro_rules! rem {
                ($d:expr,$p:expr,$i:expr) => {{
                    let num = _mm256_round_pd::<8>(_mm256_mul_pd($d, $i));
                    _mm256_cvttpd_epi32(_mm256_fnmadd_pd(num, $p, $d))
                }};
            }
            let lo = _mm_packs_epi32(rem!(x, p, pi), rem!(y, p, pi));
            let hi = _mm_packs_epi32(rem!(x, q, qi), rem!(y, q, qi));
            _mm_storeu_si128(dst.add(i / 2).cast(), lo);
            _mm_storeu_si128(dst.add((i + len) / 2).cast(), hi);
            a = a.add(8);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn product_narrow(
    buf: &[i32],
    i0: usize,
    j0: usize,
    m: usize,
    n: usize,
    k: usize,
    pair: PairMod,
    out: &mut [f64],
    tmp: &mut Vec<i32>,
) {
    // NR = 4 keeps 8 accumulator YMMs + 2 A + 2 B = 12 YMMs <= 16 registers
    // (eliminating register spills on AVX2 / Zen 2). Blocking NC = 32 columns
    // of B outside the 8-row A strip packs each A strip ONCE per 32 columns
    // instead of once per 4 columns (8x fewer A-pack writes on full tiles!).
    const NR: usize = 4;
    const NC: usize = 32;
    const STRIPS: usize = NC / NR;
    let h = k / 2;
    let stride = buf.len() / 2;
    let (a, b) = (&buf[i0 * h..], &buf[j0 * h..]);
    let factor = _mm256_set1_pd(pair.a);
    let other = _mm256_set1_pd(pair.b);
    let a_pack_len = 8 * k;
    let b_strip_len = 2 * NR * h;
    let b_pack_len = STRIPS * b_strip_len;
    tmp.resize(a_pack_len + b_pack_len, 0);
    let tmp_ptr = tmp.as_mut_ptr();
    let b_pack_base = unsafe { tmp_ptr.add(a_pack_len) };
    unsafe {
        for col_blk in (0..n).step_by(NC) {
            let n_blk = (n - col_blk).min(NC);
            let n_strips = n_blk.div_ceil(NR);
            // Pre-pack up to NC=32 columns of B once into L2-resident 4-col micro-panels.
            for s in 0..n_strips {
                let col = col_blk + s * NR;
                let nc = (n - col).min(NR);
                let b_base = b.as_ptr().add(col * h);
                let b_hi_base = b_base.add(stride);
                let strip_ptr = b_pack_base.add(s * b_strip_len);
                for p in 0..h {
                    let dst = strip_ptr.add(p * (2 * NR));
                    for c in 0..NR {
                        let off = c.min(nc - 1) * h + p;
                        *dst.add(c) = *b_base.add(off);
                        *dst.add(NR + c) = *b_hi_base.add(off);
                    }
                }
            }
            for row in (0..m).step_by(8) {
                let used = 8.min(m - row);
                // Pack this 8-row A strip ONCE and reuse it across all `n_strips` (up to 8)
                // B micro-panels in the current 32-column block!
                for z in 0..2 {
                    let origin = a.as_ptr().add(z * stride);
                    for j in (0..h).step_by(4) {
                        for half in 0..2 {
                            let get = |v: usize| {
                                let i = row + (4 * half + v).min(used - 1);
                                _mm_loadu_si128(origin.add(i * h + j).cast())
                            };
                            let (x, y, w, t) = (get(0), get(1), get(2), get(3));
                            let c0 = _mm_unpacklo_epi32(x, y);
                            let c1 = _mm_unpackhi_epi32(x, y);
                            let c2 = _mm_unpacklo_epi32(w, t);
                            let c3 = _mm_unpackhi_epi32(w, t);
                            let store = |d: usize, v| {
                                _mm_storeu_si128(
                                    tmp_ptr.add((j + d) * 16 + 8 * z + 4 * half).cast(),
                                    v,
                                )
                            };
                            store(0, _mm_unpacklo_epi64(c0, c2));
                            store(1, _mm_unpackhi_epi64(c0, c2));
                            store(2, _mm_unpacklo_epi64(c1, c3));
                            store(3, _mm_unpackhi_epi64(c1, c3));
                        }
                    }
                }
                for s in 0..n_strips {
                    let col = col_blk + s * NR;
                    let nc = (n - col).min(NR);
                    let mut low = [_mm256_setzero_si256(); NR];
                    let mut high = [_mm256_setzero_si256(); NR];
                    let mut pa = tmp_ptr;
                    let mut pb = b_pack_base.add(s * b_strip_len);
                    for _ in 0..h {
                        let x = _mm256_loadu_si256(pa.cast());
                        let y = _mm256_loadu_si256(pa.add(8).cast());
                        for c in 0..NR {
                            let l = _mm256_set1_epi32(*pb.add(c));
                            let r = _mm256_set1_epi32(*pb.add(NR + c));
                            low[c] = _mm256_add_epi32(low[c], _mm256_madd_epi16(x, l));
                            high[c] = _mm256_add_epi32(high[c], _mm256_madd_epi16(y, r));
                        }
                        pa = pa.add(16);
                        pb = pb.add(2 * NR);
                    }
                    for c in 0..nc {
                        let write = out.as_mut_ptr().add((col + c) * m + row);
                        // Each product and the sum are exact by table()'s bound.
                        let combine = |x: __m128i, y: __m128i| {
                            _mm256_fmadd_pd(
                                _mm256_cvtepi32_pd(x),
                                factor,
                                _mm256_mul_pd(_mm256_cvtepi32_pd(y), other),
                            )
                        };
                        let v = combine(
                            _mm256_castsi256_si128(low[c]),
                            _mm256_castsi256_si128(high[c]),
                        );
                        let w = combine(
                            _mm256_extracti128_si256::<1>(low[c]),
                            _mm256_extracti128_si256::<1>(high[c]),
                        );
                        if used == 8 {
                            _mm256_storeu_pd(write, v);
                            _mm256_storeu_pd(write.add(4), w);
                        } else {
                            let mut rem = [0f64; 8];
                            _mm256_storeu_pd(rem.as_mut_ptr(), v);
                            _mm256_storeu_pd(rem.as_mut_ptr().add(4), w);
                            std::ptr::copy_nonoverlapping(rem.as_ptr(), write, used);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn independent_moduli_reconstruct_signed_products() {
    let t = table();
    assert!(try_plan(129, 9999.).is_none());
    assert!(t.factors.len() >= 96);
    let mut base = std::collections::BTreeSet::new();
    for (&modulus, z) in t.moduli.iter().zip(&t.factors) {
        assert!((1 << 22..1 << 23).contains(&modulus));
        for r in [z.p as u64, z.q as u64] {
            assert!(is_prime(r) && r < 4096 && base.insert(r));
        }
        assert_eq!(z.a + z.b, 1.);
        assert_eq!((z.a as i64) % (z.q as i64), 0);
        assert_eq!((z.b as i64) % (z.p as i64), 0);
    }
    let Some(plan) = try_plan(256, 1100.) else {
        assert!(!crate::algebra::has_avx2_fma() || crate::algebra::has_avx512f());
        return;
    };
    let standard = Plan::with_count(23, plan.count());
    assert!(!applies(&standard));
    assert_ne!(plan.basis_key(), standard.basis_key());
    assert!(!Arc::ptr_eq(
        &crt::crt_constants(&plan),
        &crt::crt_constants(&standard)
    ));
    assert_ne!(
        weights(&plan, 22, 6).as_slice(),
        weights(&standard, 22, 6).as_slice()
    );
    let m = 19;
    for k in [8, 136, 248, 256, 264, 504, MAX_DEPTH] {
        let mut state = 0xf73e_b81c_8415_7b44u64;
        for qi in [0, t.moduli.len() / 2, t.moduli.len() - 1] {
            let p = t.moduli[qi] as i64;
            let values: Vec<_> = (0..m * k)
                .map(|i| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let v = match i % 11 {
                        0 => p / 2,
                        1 => -p / 2,
                        2 => 0,
                        _ => (state >> 17) as i64 % p - p / 2,
                    };
                    v as f64
                })
                .collect();
            let mut packed = vec![0.; m * k / 2];
            for (i, v) in values.chunks(PANEL).enumerate() {
                unsafe {
                    encode(v, packed.as_mut_ptr(), i * PANEL, values.len(), qi);
                }
            }
            let mut out = vec![0.; 13 * 17];
            multiply(&packed, 3, 2, 13, 17, k, qi, &mut out, &mut Vec::new());
            for j in 0..17 {
                for i in 0..13 {
                    let s = (0..k)
                        .map(|r| values[(3 + i) * k + r] as i64 * values[(2 + j) * k + r] as i64)
                        .sum::<i64>();
                    let v = out[i + j * 13];
                    assert!(v.abs() < (1u64 << 53) as f64 && v.fract() == 0.);
                    assert_eq!((v as i64).rem_euclid(p), s.rem_euclid(p));
                }
            }
        }
    }
}
