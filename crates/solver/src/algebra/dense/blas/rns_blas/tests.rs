use super::*;
use num_traits::FromPrimitive;

#[test]
fn balanced_reduction_matches_integers_across_simd_tails() {
    for bits in [MIN_PRIME_BITS, prime_bits(512), MAX_PRIME_BITS] {
        let p = primes(bits)[0] as i64;
        let half = p / 2;
        let balanced = |v: i64| (v + half).rem_euclid(p) - half;
        let end = (1_i64 << 53) - 1;
        let near = end - end % p - p;
        let cases = [
            0,
            1,
            -1,
            half,
            half + 1,
            -half,
            -half - 1,
            p,
            -p,
            near + half,
            near + half + 1,
            -near - half,
            -near - half - 1,
            end,
            -end,
        ];
        let src: Vec<_> = cases.iter().cycle().take(41).map(|&x| x as f64).collect();
        for n in 0..=40 {
            for overwrite in [false, true] {
                let mut dst = [i32::MIN; 42];
                for (i, v) in dst[1..=n].iter_mut().enumerate() {
                    *v = if i % 2 == 0 {
                        half as i32
                    } else {
                        -half as i32
                    };
                }
                let mut expected = dst;
                for i in 1..=n {
                    let prev = if overwrite { 0 } else { dst[i] as i64 };
                    expected[i] = balanced(prev + src[i] as i64) as i32;
                }
                reduce_to_i32(
                    &mut dst[1..=n],
                    &src[1..=n],
                    p as f64,
                    1.0 / p as f64,
                    overwrite,
                );
                assert_eq!(
                    dst, expected,
                    "bits={bits} length={n} overwrite={overwrite}"
                );
            }
        }
    }
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / (1u64 << 53) as f64
    }
}

// Full-mantissa values with signs, zeros and an exponent spread of ~2^±90.
fn random<const N: usize>(rng: &mut Lcg, len: usize, spread: i64) -> Vec<F<N>> {
    (0..len)
        .map(|_| {
            if rng.next() < 0.05 {
                return F::zero();
            }
            let num = F::<N>::from_f64(rng.next() * 2.0 - 1.0).unwrap();
            let den = F::<N>::from_f64(rng.next() + 0.5).unwrap();
            let shift = (rng.next() * (2 * spread + 1) as f64) as i64 - spread;
            (num / den).scale_pow2(shift)
        })
        .collect()
}

fn reference<const N: usize>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[F<N>],
    lda: usize,
    b: &[F<N>],
    ldb: usize,
) -> Vec<F<N>> {
    let at = |i: usize, p: usize| {
        if ta == b'N' {
            &a[i + p * lda]
        } else {
            &a[p + i * lda]
        }
    };
    let bt = |p: usize, j: usize| {
        if tb == b'N' {
            &b[p + j * ldb]
        } else {
            &b[j + p * ldb]
        }
    };
    let mut c = vec![F::zero(); m * n];
    for j in 0..n {
        for i in 0..m {
            c[i + j * m] = F::dot_fma((0..k).map(|p| (at(i, p), bt(p, j))));
        }
    }
    c
}

fn check<const N: usize>(m: usize, n: usize, k: usize, spread: i64, seed: u64) {
    let mut rng = Lcg(seed);
    for (ta, tb) in [(b'N', b'N'), (b'T', b'N'), (b'N', b'T'), (b'T', b'T')] {
        let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
        let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
        let a = random::<N>(&mut rng, ar * ac, spread);
        let b = random::<N>(&mut rng, br * bc, spread);
        let expect = reference(ta, tb, m, n, k, &a, ar, &b, br);
        let mut got = vec![F::zero(); m * n];
        assert!(gemm(
            ta, tb, m, n, k, &a, ar, &b, br, false, None, &mut got, None
        ));
        // A cached constant operand gives the same bits, on a miss and on a hit.
        let mut cache = ResidueCache::default();
        for _ in 0..2 {
            let mut cached = vec![F::zero(); m * n];
            assert!(gemm(
                ta,
                tb,
                m,
                n,
                k,
                &a,
                ar,
                &b,
                br,
                false,
                None,
                &mut cached,
                Some(&mut cache)
            ));
            assert!(cached
                .iter()
                .zip(&got)
                .all(|(x, y)| x == y || (x.is_zero() && y.is_zero())));
        }
        for (x, y) in got.iter().zip(&expect) {
            assert!(
                x == y || (x.is_zero() && y.is_zero()),
                "{} {}: {x:?} != {y:?}",
                ta as char,
                tb as char
            );
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut upper = vec![F::zero(); m * n];
        assert!(gemm(
            ta,
            tb,
            m,
            n,
            k,
            &a,
            ar,
            &b,
            br,
            true,
            Some(&pool),
            &mut upper,
            None
        ));
        for j in 0..n {
            for i in 0..=j.min(m - 1) {
                assert!(upper[i + j * m] == expect[i + j * m] || expect[i + j * m].is_zero());
            }
        }
    }
}

#[test]
fn residue_blas_gemm_matches_exact_dots_bitwise() {
    check::<12>(7, 5, 45, 90, 1);
    check::<12>(20, 20, 20, 3, 2);
    check::<8>(3, 4, 1, 40, 3);
    check::<4>(9, 6, 300, 60, 4);
    check::<2>(5, 5, 33, 10, 5);
    check::<16>(35, 37, 45, 90, 7); // packed upper tiles across the 32-column boundary
}

/// Right operands with zero inner runs (triangular, banded, whole zero
/// tiles): the inner reach skips only exact zeros, and pooled column panels
/// of one-prime groups give the serial bits.
#[test]
fn residue_blas_gemm_skips_zero_inner_terms() {
    fn shaped<const N: usize>(rng: &mut Lcg, tb: u8, n: usize, k: usize, band: usize) -> Vec<F<N>> {
        let br = if tb == b'N' { k } else { n };
        let mut b = random::<N>(rng, k * n, 20);
        for j in 0..n {
            for p in 0..k {
                if p < j || p > j + band || (32..64).contains(&j) {
                    b[if tb == b'N' { p + j * br } else { j + p * br }] = F::zero();
                }
            }
        }
        b
    }
    fn run<const N: usize>(m: usize, n: usize, k: usize, seed: u64) {
        let mut rng = Lcg(seed);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for (ta, tb) in [(b'N', b'N'), (b'T', b'N'), (b'N', b'T'), (b'T', b'T')] {
            let ar = if ta == b'N' { m } else { k };
            let br = if tb == b'N' { k } else { n };
            let a = random::<N>(&mut rng, m * k, 20);
            let b = shaped::<N>(&mut rng, tb, n, k, k / 3);
            let expect = reference(ta, tb, m, n, k, &a, ar, &b, br);
            for upper in [false, true] {
                for pool in [None, Some(&pool)] {
                    let mut got = vec![F::zero(); m * n];
                    assert!(gemm(
                        ta, tb, m, n, k, &a, ar, &b, br, upper, pool, &mut got, None
                    ));
                    for j in 0..n {
                        for i in 0..if upper { (j + 1).min(m) } else { m } {
                            let (x, y) = (&got[i + j * m], &expect[i + j * m]);
                            assert!(x == y || (x.is_zero() && y.is_zero()), "{i} {j}");
                        }
                    }
                }
            }
        }
    }
    run::<4>(37, 100, 90, 11);
    run::<2>(20, 70, 130, 12);
    // Operands above the residue-scratch cap: one-prime groups, so the
    // pool splits each prime's columns.
    let (n, mut rng) = (520, Lcg(13));
    let a = random::<2>(&mut rng, n * n, 20);
    let b = shaped::<2>(&mut rng, b'N', n, n, n);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let product = |upper: bool, pool: Option<&rayon::ThreadPool>| {
        let mut c = vec![F::zero(); n * n];
        assert!(gemm(
            b'T', b'N', n, n, n, &a, n, &b, n, upper, pool, &mut c, None
        ));
        c
    };
    for upper in [false, true] {
        let (serial, split) = (product(upper, None), product(upper, Some(&pool)));
        assert!(serial
            .iter()
            .zip(&split)
            .all(|(x, y)| x == y || (x.is_zero() && y.is_zero())));
        for (i, j) in (0..64).map(|t| ((t * 97) % n, (t * 131 + 7) % n)) {
            let i = if upper { i.min(j) } else { i };
            let at = |p: usize| &a[p + i * n];
            let y = F::dot_fma((0..n).map(|p| (at(p), &b[p + j * n])));
            let x = &serial[i + j * n];
            assert!(*x == y || (x.is_zero() && y.is_zero()), "{i} {j}");
        }
    }
}

#[test]
fn residue_blas_gemm_chunks_long_inner_dimension() {
    // A long inner dimension selects narrower primes.
    check::<4>(2, 3, 70_000, 4, 6);
}

#[test]
#[ignore]
fn residue_blas_gemm_timing() {
    fn run<const N: usize>(n: usize) {
        let mut rng = Lcg(9);
        let a = random::<N>(&mut rng, n * n, 60);
        let b = random::<N>(&mut rng, n * n, 60);
        let reps = 20;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(reference(b'N', b'N', n, n, n, &a, n, &b, n));
        }
        let exact = t.elapsed().as_secs_f64() / reps as f64;
        let mut c = vec![F::zero(); n * n];
        let t = std::time::Instant::now();
        for _ in 0..reps {
            gemm(b'N', b'N', n, n, n, &a, n, &b, n, false, None, &mut c, None);
        }
        let blas = t.elapsed().as_secs_f64() / reps as f64;
        eprintln!(
            "bits={} n={n}: exactdot {:.2} ms, residue-blas {:.2} ms, x{:.1}",
            N * 64,
            exact * 1e3,
            blas * 1e3,
            exact / blas
        );
    }
    for n in [16, 32, 45, 90] {
        run::<4>(n);
        run::<8>(n);
        run::<12>(n);
    }
}

fn widen<const N: usize, const M: usize>(v: &F<N>) -> F<M> {
    let (kind, exponent, limbs) = v.exact_encode();
    let mut wide = [0u64; M];
    wide[M - N..].copy_from_slice(limbs);
    F::<M>::exact_decode(kind, exponent, wide)
}

fn narrow<const N: usize, const M: usize>(v: &F<M>) -> F<N> {
    if v.is_zero() {
        return F::zero();
    }
    let (kind, exponent, limbs) = v.exact_encode();
    F::<N>::from_scaled_integer(kind < 0, limbs, exponent - (64 * M) as i64)
}

// Reference: both products at 4x precision are exact for these spreads, so
// one final rounding gives the correctly rounded congruence.
fn check_congruence<const N: usize, const M: usize>(m: usize, k: usize, spread: i64, seed: u64) {
    let mut rng = Lcg(seed);
    for ta in [b'N', b'T'] {
        let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
        let a = random::<N>(&mut rng, ar * ac, spread);
        let mut x = random::<N>(&mut rng, k * k, spread);
        for j in 0..k {
            for i in j + 1..k {
                x[i + j * k] = x[j + i * k];
            }
        }
        let aw: Vec<F<M>> = a.iter().map(widen::<N, M>).collect();
        let xw: Vec<F<M>> = x.iter().map(widen::<N, M>).collect();
        let tb = if ta == b'N' { b'T' } else { b'N' };
        let t = reference(b'N', tb, k, m, k, &xw, k, &aw, ar);
        let c = reference(ta, b'N', m, m, k, &aw, ar, &t, k);
        let mut got = vec![F::zero(); m * m];
        assert!(congruence(
            ta, m, k, &a, ar, &x, k, false, None, &mut got, None
        ));
        let mut cache = ResidueCache::default();
        for _ in 0..2 {
            let mut cached = vec![F::zero(); m * m];
            assert!(congruence(
                ta,
                m,
                k,
                &a,
                ar,
                &x,
                k,
                false,
                None,
                &mut cached,
                Some(&mut cache)
            ));
            assert!(cached
                .iter()
                .zip(&got)
                .all(|(p, q)| p == q || (p.is_zero() && q.is_zero())));
        }
        // Split calls (a pool, or ways inside a pool worker) share the primes
        // across workers and must give the serial bits.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut pooled = vec![F::zero(); m * m];
        assert!(congruence(
            ta,
            m,
            k,
            &a,
            ar,
            &x,
            k,
            false,
            Some(&pool),
            &mut pooled,
            None
        ));
        assert!(pooled
            .iter()
            .zip(&got)
            .all(|(p, q)| p == q || (p.is_zero() && q.is_zero())));
        let mut ways = vec![F::zero(); m * m];
        pool.install(|| {
            with_split_hint(3, || {
                let mut cache = ResidueCache::default();
                assert!(congruence(
                    ta,
                    m,
                    k,
                    &a,
                    ar,
                    &x,
                    k,
                    false,
                    None,
                    &mut ways,
                    Some(&mut cache)
                ));
            })
        });
        assert!(ways
            .iter()
            .zip(&got)
            .all(|(p, q)| p == q || (p.is_zero() && q.is_zero())));
        // Upper-triangle outputs split by columns: identical upper entries,
        // and the strict lower triangle is left untouched.
        let mut upper = vec![F::zero(); m * m];
        assert!(congruence(
            ta, m, k, &a, ar, &x, k, true, None, &mut upper, None
        ));
        let mut upper_split = vec![<F<N> as num_traits::One>::one(); m * m];
        assert!(congruence(
            ta,
            m,
            k,
            &a,
            ar,
            &x,
            k,
            true,
            Some(&pool),
            &mut upper_split,
            None
        ));
        for j in 0..m {
            for i in 0..m {
                let (p, q) = (upper_split[i + j * m], upper[i + j * m]);
                if i <= j {
                    assert!(p == q || (p.is_zero() && q.is_zero()));
                } else {
                    assert!(p == <F<N> as num_traits::One>::one());
                }
            }
        }
        for (o, (g, e)) in got.iter().zip(&c).enumerate() {
            let e = narrow::<N, M>(e);
            assert!(
                *g == e || (g.is_zero() && e.is_zero()),
                "{} entry {o}: {g:?} != {e:?}",
                ta as char
            );
        }
    }
}

#[test]
fn residue_blas_congruence_is_exact_rounded_once() {
    check_congruence::<4, 16>(9, 45, 30, 11);
    check_congruence::<12, 48>(45, 45, 40, 12);
    check_congruence::<8, 32>(5, 60, 20, 13);
}

#[test]
fn residue_split_encode_matches_serial() {
    let mut rng = Lcg(31);
    // Large enough for several encoder blocks per way.
    let (rows, cols) = (200, 60);
    let data = random::<12>(&mut rng, rows * cols, 60);
    // Leading dimension above `rows`: padding entries must stay zero.
    let ld = rows + 3;
    let mut padded = vec![F::zero(); ld * cols];
    for j in 0..cols {
        padded[j * ld..j * ld + rows].clone_from_slice(&data[j * rows..(j + 1) * rows]);
    }
    let x = View {
        data: &padded,
        rows,
        cols,
        ld,
    };
    let (lo, hi) = x.exponent_range().unwrap();
    let plan = Plan::new(cols, 2.0 * 768.0 + (hi - lo) as f64 + 16.0).unwrap();
    let serial = chunk_matrix(x, lo, hi - lo, &plan, &Split::Serial);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for split in [Split::Pool(&pool), Split::Ways(3)] {
        let parallel = pool.install(|| chunk_matrix(x, lo, hi - lo, &plan, &split));
        assert_eq!(
            (parallel.chunks, parallel.width, parallel.len),
            (serial.chunks, serial.width, serial.len)
        );
        assert!(parallel
            .e
            .iter()
            .zip(&serial.e)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    // The blocked store holds the whole operand's chunk residues.
    let len = x.len();
    for bits in [24, 25] {
        let plan = Plan::with_count(bits, plan.count());
        let chunks = chunk_matrix(x, lo, hi - lo, &plan, &Split::Serial);
        let mut expected = Vec::new();
        group_residues(chunks.view(), &plan, 0, plan.count(), &mut expected);
        for split in [Split::Serial, Split::Pool(&pool), Split::Ways(3)] {
            let store = pool.install(|| {
                CachedResidues::from_view(x, &lo.into(), hi - lo, &plan, 0..plan.count(), &split, None)
            });
            assert_eq!(matches!(store, CachedResidues::Narrow(..)), bits <= 24);
            let mut decoded = Vec::new();
            store.extend(0..len * plan.count(), &mut decoded);
            assert!(decoded.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(decoded.len(), expected.len());
        }
    }
}

#[test]
fn residue_block_gemm_declines_rounded_product_overflow() {
    let y = vec![F::<2>::max_value(); 2];
    let d = vec![F::from_f64(2.0).unwrap()];
    assert!((y[0] * d[0]).is_infinite());
    let columns = [[0, 1], [1, 2]];
    let blocks = [
        (y.as_slice(), d.as_slice(), columns[0].as_slice()),
        (y.as_slice(), d.as_slice(), columns[1].as_slice()),
    ];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let sentinel = F::from_f64(7.0).unwrap();
    for pool in [None, Some(&pool)] {
        let mut out = vec![sentinel; 9];
        assert!(!gemm_blocks_upper(3, &blocks, &mut out, pool));
        assert!(out.iter().all(|&value| value == sentinel));
    }
}

#[test]
#[ignore]
fn residue_blas_concurrency() {
    let mut rng = Lcg(21);
    let n = 45;
    let a = random::<12>(&mut rng, n * n, 60);
    let b = random::<12>(&mut rng, n * n, 60);
    for threads in [1usize, 8, 16, 32] {
        let reps = 40;
        let t = std::time::Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut c = vec![F::zero(); n * n];
                    for _ in 0..reps {
                        gemm(b'N', b'N', n, n, n, &a, n, &b, n, true, None, &mut c, None);
                    }
                });
            }
        });
        let per = t.elapsed().as_secs_f64() / reps as f64;
        eprintln!(
            "threads={threads}: wall per round {:.2} ms (ideal = single-thread time)",
            per * 1e3
        );
    }
}

fn check_svec_quadratic<const N: usize, const M: usize>(
    h: usize,
    kmax: usize,
    spread: i64,
    seed: u64,
) {
    let mut rng = Lcg(seed);
    let trih = h * (h + 1) / 2;
    let q = random::<N>(&mut rng, h * kmax, spread);
    let x = random::<N>(&mut rng, trih, spread);
    let sqrt2 = <F<N> as num_traits::FloatConst>::SQRT_2();
    let mut got = vec![F::zero(); kmax];
    assert!(svec_quadratic(
        h, kmax, &q, false, &x, sqrt2, None, &mut got, None
    ));
    let mut cache = ResidueCache::default();
    for _ in 0..2 {
        let mut cached = vec![F::zero(); kmax];
        assert!(svec_quadratic(
            h,
            kmax,
            &q,
            false,
            &x,
            sqrt2,
            None,
            &mut cached,
            Some(&mut cache)
        ));
        assert!(cached
            .iter()
            .zip(&got)
            .all(|(p, r)| p == r || (p.is_zero() && r.is_zero())));
    }
    // |q| through q's cached residues equals the form on an explicit |q|.
    let qa: Vec<F<N>> = q.iter().map(|&v| sdpx_arithmetic::Scalar::abs(v)).collect();
    let xa: Vec<F<N>> = x.iter().map(|&v| sdpx_arithmetic::Scalar::abs(v)).collect();
    let mut plain = vec![F::zero(); kmax];
    let mut folded = vec![F::zero(); kmax];
    assert!(svec_quadratic(
        h, kmax, &qa, false, &xa, sqrt2, None, &mut plain, None
    ));
    assert!(svec_quadratic(
        h,
        kmax,
        &q,
        true,
        &xa,
        sqrt2,
        None,
        &mut folded,
        Some(&mut cache)
    ));
    assert_eq!(plain, folded);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let mut pooled = vec![F::zero(); kmax];
    assert!(svec_quadratic(
        h,
        kmax,
        &q,
        false,
        &x,
        sqrt2,
        Some(&pool),
        &mut pooled,
        None
    ));
    assert!(pooled
        .iter()
        .zip(&got)
        .all(|(p, r)| p == r || (p.is_zero() && r.is_zero())));
    let mut ways = vec![F::zero(); kmax];
    pool.install(|| {
        with_split_hint(3, || {
            assert!(svec_quadratic(
                h, kmax, &q, false, &x, sqrt2, None, &mut ways, None
            ));
        })
    });
    assert!(ways
        .iter()
        .zip(&got)
        .all(|(p, r)| p == r || (p.is_zero() && r.is_zero())));
    let (qw, xw): (Vec<F<M>>, Vec<F<M>>) = (
        q.iter().map(widen::<N, M>).collect(),
        x.iter().map(widen::<N, M>).collect(),
    );
    let sw = widen::<N, M>(&sqrt2);
    for k in 0..kmax {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for j in 0..h {
            for i in 0..=j {
                let c = if i == j {
                    <F<M> as num_traits::One>::one()
                } else {
                    sw
                };
                left.push(c * xw[j * (j + 1) / 2 + i]);
                right.push(qw[i + k * h] * qw[j + k * h]);
            }
        }
        let e = narrow::<N, M>(&F::<M>::dot_fma(left.iter().zip(&right)));
        assert!(
            got[k] == e || (got[k].is_zero() && e.is_zero()),
            "k={k}: {:?} != {e:?}",
            got[k]
        );
    }
}

#[test]
fn residue_svec_quadratic_is_exact_rounded_once() {
    check_svec_quadratic::<4, 24>(12, 20, 20, 31);
    check_svec_quadratic::<12, 72>(45, 90, 30, 32);
}

#[test]
#[ignore]
fn residue_kernels_concurrency() {
    let mut rng = Lcg(41);
    let (h, kmax) = (45, 90);
    let a = random::<12>(&mut rng, h * h, 60);
    let mut x = random::<12>(&mut rng, h * h, 60);
    for j in 0..h {
        for i in j + 1..h {
            x[i + j * h] = x[j + i * h];
        }
    }
    let q = random::<12>(&mut rng, h * kmax, 60);
    let xs = random::<12>(&mut rng, h * (h + 1) / 2, 60);
    let sqrt2 = <F<12> as num_traits::FloatConst>::SQRT_2();
    for (label, which) in [("congruence", 0), ("svec_quadratic", 1)] {
        for threads in [1usize, 8, 32] {
            let reps = 20;
            let t = std::time::Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let mut c = vec![F::zero(); h * h.max(kmax)];
                        for _ in 0..reps {
                            if which == 0 {
                                congruence(b'N', h, h, &a, h, &x, h, true, None, &mut c, None);
                            } else {
                                svec_quadratic(h, kmax, &q, false, &xs, sqrt2, None, &mut c, None);
                            }
                        }
                    });
                }
            });
            eprintln!(
                "{label} threads={threads}: {:.2} ms per call",
                t.elapsed().as_secs_f64() / reps as f64 * 1e3
            );
        }
    }
}

// Reference for Aᵀ·diag(d)·A: d_r·a_rj is exact at 4x precision, and the
// outer sum of exact products rounds once there; narrowing then rounds once.
fn check_diag_congruence<const N: usize, const M: usize>(
    m: usize,
    k: usize,
    spread: i64,
    seed: u64,
) {
    let mut rng = Lcg(seed);
    let a = random::<N>(&mut rng, k * m, spread);
    // A wide scaling spread, as near interior-point convergence.
    let d = random::<N>(&mut rng, k, 3 * spread);
    let aw: Vec<F<M>> = a.iter().map(widen::<N, M>).collect();
    let dw: Vec<F<M>> = d.iter().map(widen::<N, M>).collect();
    let mut t = vec![F::<M>::zero(); k * m];
    for j in 0..m {
        for r in 0..k {
            t[r + j * k] = aw[r + j * k] * dw[r];
        }
    }
    let c = reference(b'T', b'N', m, m, k, &aw, k, &t, k);
    let mut cache = ResidueCache::default();
    let mut got = vec![F::zero(); m * m];
    assert!(diag_congruence(
        m, k, &a, &d, false, None, &mut got, &mut cache
    ));
    for (o, (g, e)) in got.iter().zip(&c).enumerate() {
        let e = narrow::<N, M>(e);
        assert!(
            *g == e || (g.is_zero() && e.is_zero()),
            "entry {o}: {g:?} != {e:?}"
        );
    }
    let same = |x: &[F<N>], upper: bool| {
        (0..m).all(|j| {
            (0..if upper { j + 1 } else { m }).all(|i| {
                let (p, q) = (&x[i + j * m], &got[i + j * m]);
                p == q || (p.is_zero() && q.is_zero())
            })
        })
    };
    // Cached residues, a pool and upper-only output give the same bits.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for (upper, p) in [(false, None), (true, None), (true, Some(&pool))] {
        let mut again = vec![F::zero(); m * m];
        assert!(diag_congruence(
            m, k, &a, &d, upper, p, &mut again, &mut cache
        ));
        assert!(same(&again, upper));
    }
}

#[test]
fn residue_diag_congruence_is_exact_rounded_once() {
    check_diag_congruence::<2, 8>(5, 200, 30, 21);
    check_diag_congruence::<4, 16>(7, 300, 40, 22);
    // Several row blocks.
    check_diag_congruence::<2, 8>(3, 5000, 20, 23);
    // Primes sized by the block are wider than all 9000 rows allow.
    check_diag_congruence::<2, 8>(3, 9000, 20, 24);
}

#[test]
fn congruence_x_palette_matches_dense() {
    // The residue oracle compares every physical entry and prime by bits;
    // it does not round away wide-spread terms in a fixed-width dot oracle.
    let check = |data: &[F<8>], rows, cols, ld, distinct: Option<usize>| {
        let view = View {
            data,
            rows,
            cols,
            ld,
        };
        let (lo, hi) = view.exponent_range().unwrap();
        let spread = hi - lo;
        let plan = Plan::new(rows, 3.0 * 512.0 + spread as f64 + 32.0).unwrap();
        let dense = chunk_matrix(view, lo, spread, &plan, &Split::Serial);
        let compact = CongruenceX::new(view, lo, spread, &plan, &Split::Serial);
        match (&compact, distinct) {
            (CongruenceX::Palette { chunks, .. }, Some(n)) => {
                assert_eq!(chunks.len, n);
                assert_eq!((chunks.chunks, chunks.width), (dense.chunks, dense.width));
            }
            (CongruenceX::Dense(_), None) => {}
            _ => panic!("unexpected palette selection"),
        }
        let (mut expected, mut got) = (Vec::new(), Vec::new());
        for q0 in (0..plan.count()).step_by(7) {
            let q1 = (q0 + 7).min(plan.count());
            group_residues(dense.view(), &plan, q0, q1, &mut expected);
            compact.residues(&plan, q0, q1, &mut got);
            assert_eq!(got.len(), expected.len());
            for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "prime group {q0}, entry {i}");
            }
        }
    };
    let base = F::<8>::from_f64(1.0).unwrap() / F::<8>::from_f64(7.0).unwrap();
    let (kind, exponent, limbs) = base.exact_encode();
    // Distinct values differ only in low mantissa bits, with both signs.
    let values: Vec<_> = (0..65)
        .map(|i| {
            let mut bits = *limbs;
            bits[0] = i as u64;
            F::<8>::exact_decode(if i % 2 == 0 { kind } else { -kind }, exponent, bits)
        })
        .collect();
    let repeated =
        |unique: usize, len: usize| -> Vec<_> { (0..len).map(|i| values[i % unique]).collect() };
    check(&repeated(64, 256), 256, 1, 256, Some(64));
    check(&repeated(65, 260), 260, 1, 260, None);
    check(&repeated(16, 64), 64, 1, 64, Some(16));
    check(&repeated(16, 63), 63, 1, 63, None);
    check(&repeated(33, 137), 137, 1, 137, Some(33));
    let mut late = repeated(64, 1024);
    late[1023] = values[64];
    check(&late, 1024, 1, 1024, None);
    let (zero_kind, _, _) = F::<8>::zero().exact_encode();
    let zeros = [
        F::<8>::exact_decode(zero_kind, exponent, *limbs),
        F::<8>::exact_decode(-zero_kind, exponent + 77, *limbs),
    ];
    let (rows, cols, ld) = (17, 19, 23);
    let mut padded = vec![F::<8>::nan(); cols * ld];
    for j in 0..cols {
        for i in 0..rows {
            let e = i + j * ld;
            padded[e] = if e % 5 < 2 {
                zeros[e % 2]
            } else {
                values[e % 13]
            };
        }
    }
    check(&padded, rows, cols, ld, Some(14));
    let wide = [base, base.scale_pow2(MAX_SPREAD), -base, zeros[1]];
    let wide: Vec<_> = wide.into_iter().cycle().take(81).collect();
    check(&wide, 9, 9, 9, Some(4));
    // Public acceptance retains the existing exponent-spread boundary.
    let mut out = vec![F::<8>::zero(); 81];
    let mut a = vec![F::<8>::zero(); 81];
    for i in 0..9 {
        a[i + i * 9] = F::<8>::from_f64(1.0).unwrap();
    }
    assert!(congruence(
        b'N', 9, 9, &a, 9, &wide, 9, false, None, &mut out, None
    ));
    let mut rejected = wide.clone();
    rejected[1] = base.scale_pow2(MAX_SPREAD + 1);
    assert!(!congruence(
        b'N', 9, 9, &a, 9, &rejected, 9, false, None, &mut out, None
    ));
}

#[test]
fn prime_group_congruence_matches_unsplit() {
    fn run<const N: usize>(m: usize, seed: u64, palette: bool) {
        let mut rng = Lcg(seed);
        let a = random::<N>(&mut rng, m * m, 40);
        let mut x = random::<N>(&mut rng, m * m, 40);
        if palette {
            let values = x[..7].to_vec();
            for (i, x) in x.iter_mut().enumerate() {
                *x = values[i % values.len()];
            }
        }
        for j in 0..m {
            for i in j + 1..m {
                x[i + j * m] = x[j + i * m];
            }
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for upper_only in [false, true] {
            let mut serial = vec![F::<N>::zero(); m * m];
            assert!(congruence(b'N', m, m, &a, m, &x, m, upper_only, None, &mut serial, None));
            let av = View { data: &a[..], rows: m, cols: m, ld: m };
            let xv = View { data: &x[..], rows: m, cols: m, ld: m };
            let (lo_a, hi_a) = av.exponent_range().unwrap();
            let (lo_x, hi_x) = xv.exponent_range().unwrap();
            let (da, dx) = (hi_a - lo_a, hi_x - lo_x);
            let needed = 3.0 * F::<N>::PRECISION_BITS as f64
                + (2 * da + dx) as f64
                + 2.0 * (m as f64).log2()
                + 3.0;
            let plan = Plan::new(m, needed).unwrap();
            for ways in 1..=5 {
                for columns in [false, true] {
                    let mut got = vec![<F<N> as num_traits::One>::one(); m * m];
                    pool.install(|| {
                        let split = Split::Ways(ways);
                        let ca = Operand::Chunks(chunk_matrix(av, lo_a, da, &plan, &split));
                        let cx = CongruenceX::new(xv, lo_x, dx, &plan, &split);
                        let shape = CongruenceShape {
                            ta: b'N',
                            ta_n: true,
                            m,
                            k: m,
                            lda: m,
                            ldx: m,
                            len_a: m * m,
                            len_x: m * m,
                            upper_only,
                        };
                        let solve = if columns {
                            congruence_columns::<N>
                        } else {
                            congruence_prime_groups::<N>
                        };
                        assert!(solve(
                            shape, &plan, &ca, &cx, &split, ways, 2 * lo_a + lo_x, &mut got
                        ));
                    });
                    for j in 0..m {
                        for i in 0..m {
                            let o = i + j * m;
                            if upper_only && i > j {
                                assert_eq!(got[o], <F<N> as num_traits::One>::one());
                            } else {
                                assert!(got[o] == serial[o] || (got[o].is_zero() && serial[o].is_zero()));
                            }
                        }
                    }
                }
            }
        }
    }
    run::<4>(9, 71, false);
    run::<12>(53, 72, false);
    run::<8>(9, 73, true);
}

/// Cost of granting ways to one congruence when nobody steals them (a single
/// worker runs every way): the per-way overhead `planned_ways` must model.
/// `cargo test --release … congruence_way_overhead -- --ignored --nocapture`
#[test]
#[ignore]
fn congruence_way_overhead() {
    fn bench<const N: usize>(n: usize) {
        let full = |i: usize, j: usize| {
            F::<N>::from_usize(i + 1).unwrap() / F::<N>::from_usize(j + 7).unwrap()
                - F::<N>::from_f64(0.5).unwrap()
        };
        let a: Vec<F<N>> = (0..n * n).map(|t| full(t % n, t / n + 3)).collect();
        let x: Vec<F<N>> = (0..n * n)
            .map(|t| {
                let (i, j) = (t % n, t / n);
                full(i.min(j), i.max(j))
            })
            .collect();
        let mut out = vec![F::<N>::zero(); n * n];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let mut base = 0.0;
        for ways in [1usize, 2, 3, 4, 8] {
            let reps = 20;
            let secs = pool.install(|| {
                with_split_hint(ways, || {
                    assert!(congruence::<N>(b'N', n, n, &a, n, &x, n, true, None, &mut out, None));
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        congruence::<N>(b'N', n, n, &a, n, &x, n, true, None, &mut out, None);
                    }
                    t.elapsed().as_secs_f64() / reps as f64
                })
            });
            if ways == 1 {
                base = secs;
            }
            println!(
                "bits {} n {n} ways {ways}: {:.2} ms ({:+.1}% vs 1 way)",
                N * 64,
                secs * 1e3,
                100.0 * (secs / base - 1.0)
            );
        }
    }
    for n in [24, 48, 57, 96, 160] {
        bench::<16>(n);
    }
    bench::<8>(57);
    bench::<12>(57);
}

/// Wall time of one split congruence on a pool of `ways` threads (speedup,
/// not overhead): `SDPX_BENCH_THREADS` lists the thread counts.
#[test]
#[ignore]
fn congruence_way_speedup() {
    fn bench<const N: usize>(n: usize, threads: &[usize]) {
        let full = |i: usize, j: usize| {
            F::<N>::from_usize(i + 1).unwrap() / F::<N>::from_usize(j + 7).unwrap()
                - F::<N>::from_f64(0.5).unwrap()
        };
        let a: Vec<F<N>> = (0..n * n).map(|t| full(t % n, t / n + 3)).collect();
        let x: Vec<F<N>> = (0..n * n)
            .map(|t| {
                let (i, j) = (t % n, t / n);
                full(i.min(j), i.max(j))
            })
            .collect();
        let mut out = vec![F::<N>::zero(); n * n];
        let mut base = 0.0;
        for &ways in threads {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(ways).build().unwrap();
            let reps = 20;
            let secs = pool.install(|| {
                with_split_hint(ways, || {
                    assert!(congruence::<N>(b'N', n, n, &a, n, &x, n, true, None, &mut out, None));
                    let t = std::time::Instant::now();
                    for _ in 0..reps {
                        congruence::<N>(b'N', n, n, &a, n, &x, n, true, None, &mut out, None);
                    }
                    t.elapsed().as_secs_f64() / reps as f64
                })
            });
            if base == 0.0 {
                base = secs;
            }
            println!(
                "speedup bits {} n {n} threads {ways}: {:.2} ms (x{:.2})",
                N * 64,
                secs * 1e3,
                base / secs
            );
        }
    }
    let threads: Vec<usize> = std::env::var("SDPX_BENCH_THREADS")
        .ok()
        .map(|s| s.split(',').filter_map(|t| t.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 4]);
    for n in [48, 63, 96] {
        bench::<16>(n, &threads);
    }
}

/// The output-tiled CRT reconstructs every output exactly as the streamed
/// accumulator does: full and partial tiles, contiguous and upper selections.
#[test]
fn crt_tiled_matches_streamed() {
    let mut rng = Lcg(0x5eed);
    for (k, needed, m, upper) in [(57, 3300.0, 57, true), (8, 700.0, 13, false), (300, 5200.0, 9, true)] {
        let plan = Plan::new(k, needed).unwrap();
        let (count, outputs) = (plan.count(), m * m);
        let prod: Vec<f64> = (0..count * outputs)
            .map(|t| {
                let p = plan.primes[t / outputs];
                symmetric((rng.next() * p as f64) as u64 % p, p)
            })
            .collect();
        let selected = selection(m, m, upper);
        let n = if upper { selected.len() } else { outputs };
        let mut streamed = vec![F::<16>::zero(); outputs];
        let mut acc = CrtAccumulator::new(&plan, n, &selected);
        for q0 in (0..count).step_by(STREAM_GROUP) {
            let q1 = (q0 + STREAM_GROUP).min(count);
            let mut group = prod[q0 * outputs..q1 * outputs].to_vec();
            acc.add(&plan, q0, q1, &mut group, outputs, &Split::Serial);
        }
        assert!(acc.finish(&plan, -37, &mut streamed, &Split::Serial));
        let mut tiled = vec![F::<16>::zero(); outputs];
        let total = if upper { selected.len() } else { outputs };
        let cells: Vec<std::sync::Mutex<F<16>>> = (0..outputs).map(|_| Default::default()).collect();
        let write = |i: usize, v: F<16>| {
            *cells[if upper { selected[i] } else { i }].lock().unwrap() = v;
        };
        assert!(crt_tiled(&plan, &prod, outputs, &selected, 0..total, -37, &write));
        for (dst, cell) in tiled.iter_mut().zip(cells) {
            *dst = cell.into_inner().unwrap();
        }
        assert!(streamed.iter().zip(&tiled).all(|(a, b)| a.exact_encode() == b.exact_encode()));
        assert!(tiled.iter().any(|v| !v.is_zero()));
    }
}

/// Cost split of one tiled CRT: residue products, digit `dgemm` and
/// pack/round, for a congruence-sized output set.
/// `cargo test --release … crt_tiled_timing -- --ignored --nocapture`
#[test]
#[ignore]
fn crt_tiled_timing() {
    let mut rng = Lcg(7);
    for (k, needed, m) in [(57usize, 3100.0, 57usize), (96, 3120.0, 96)] {
        let plan = Plan::new(k, needed).unwrap();
        let (count, outputs) = (plan.count(), m * m);
        let prod: Vec<f64> = (0..count * outputs)
            .map(|t| {
                let p = plan.primes[t / outputs];
                symmetric((rng.next() * p as f64) as u64 % p, p)
            })
            .collect();
        let selected = selection(m, m, true);
        let crt = crt_constants(&plan);
        let reps = 20;
        let sink = std::sync::Mutex::new(0usize);
        let write = |_: usize, v: F<16>| {
            if v.is_zero() {
                *sink.lock().unwrap() += 1;
            }
        };
        let t = std::time::Instant::now();
        for _ in 0..reps {
            assert!(crt_tiled(&plan, &prod, outputs, &selected, 0..selected.len(), 0, &write));
        }
        let total = t.elapsed().as_secs_f64() / reps as f64;
        // The digit dgemm alone, at the same tile shape.
        let (kp, rows, chunks) = (count, count + 1, crt.chunks);
        let local = vec![1.0f64; CRT_TILE * rows];
        let mut y = vec![0.0f64; CRT_TILE * chunks];
        let (t_, table) = (CRT_TILE, &crt.table);
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for _ in (0..selected.len()).step_by(CRT_TILE) {
                int_gemm(b'T', b'T', chunks, t_, rows, table, rows, &local, t_, &mut y, chunks);
            }
        }
        let dgemm = t.elapsed().as_secs_f64() / reps as f64;
        // The residue gather and scaling alone, same tiles.
        let mut local = vec![0.0f64; CRT_TILE * kp];
        let mut frac = vec![0.0f64; CRT_TILE];
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for t0 in (0..selected.len()).step_by(CRT_TILE) {
                let tt = (selected.len() - t0).min(CRT_TILE);
                frac[..tt].fill(0.0);
                for q in 0..kp {
                    let (p, pinv, u) = (plan.p[q], plan.pinv[q], crt.u[q]);
                    let row = &prod[q * outputs..(q + 1) * outputs];
                    let dst = &mut local[q * tt..(q + 1) * tt];
                    for (d, &r) in dst.iter_mut().zip(&selected[t0..t0 + tt]) {
                        *d = row[r];
                    }
                    for (d, f) in dst.iter_mut().zip(&mut frac[..tt]) {
                        let v = residue_product(*d, u, p, pinv);
                        *d = v;
                        *f += v * pinv;
                    }
                }
            }
        }
        let residues = t.elapsed().as_secs_f64() / reps as f64;
        println!("  residues {:.2} ms ({} sink)", residues * 1e3, frac[0] + local[7]);
        // pack and rounding alone, on realistic digit sums.
        let mut digits: Vec<Vec<f64>> = Vec::new();
        for i in 0..selected.len().min(256) {
            let mut acc = vec![0.0f64; chunks];
            for (q, &r) in prod.iter().skip(selected[i]).step_by(outputs).enumerate() {
                let v = residue_product(r, crt.u[q], plan.p[q], plan.pinv[q]);
                for (l, a) in acc.iter_mut().enumerate() {
                    *a += v * crt.table[q + l * rows];
                }
            }
            digits.push(acc);
        }
        let mut mag = Vec::new();
        let (mut packs, mut rounds) = (0.0, 0.0);
        let mut nonzero = 0usize;
        for _ in 0..reps {
            for d in &digits {
                let t = std::time::Instant::now();
                let neg = pack_slice(d, crt.width, &mut mag).unwrap();
                packs += t.elapsed().as_secs_f64();
                let t = std::time::Instant::now();
                let v = F::<16>::from_scaled_integer(neg, &mag, 0);
                rounds += t.elapsed().as_secs_f64();
                nonzero += (!v.is_zero()) as usize;
            }
        }
        let per = (reps * digits.len()) as f64;
        println!(
            "  per output: pack {:.0} ns, round {:.0} ns ({} limbs, {nonzero} nonzero)",
            packs / per * 1e9,
            rounds / per * 1e9,
            mag.len()
        );
        println!(
            "m {m} primes {count} chunks {chunks} outputs {}: crt {:.2} ms, digit dgemm {:.2} ms",
            selected.len(),
            total * 1e3,
            dgemm * 1e3
        );
    }
}

#[test]
#[ignore]
fn leaf_contribution_timing() {
    // Arrow leaf contribution YᵀZ (upper), Λ35-rs shapes at 1024 bits.
    fn run<const N: usize>(q: usize, g: usize) {
        let mut rng = Lcg(5);
        let y = random::<N>(&mut rng, g * q, 30);
        let z = random::<N>(&mut rng, g * q, 30);
        let reps = 5;
        let t = std::time::Instant::now();
        let mut out = vec![F::<N>::zero(); q * (q + 1) / 2];
        for _ in 0..reps {
            for c in 0..q {
                for r in 0..=c {
                    out[r + c * (c + 1) / 2] = F::dot_fma(
                        y[r * g..(r + 1) * g].iter().zip(&z[c * g..(c + 1) * g]),
                    );
                }
            }
        }
        let exact = t.elapsed().as_secs_f64() / reps as f64;
        let mut c = vec![F::zero(); q * (q + 1) / 2];
        let t = std::time::Instant::now();
        for _ in 0..reps {
            assert!(gemm(b'T', b'N', q, q, g, &y, g, &z, g, true, None, &mut c, None));
        }
        let blas = t.elapsed().as_secs_f64() / reps as f64;
        assert_eq!(c, out);
        eprintln!(
            "bits={} q={q} g={g}: exactdot {:.1} ms, residue {:.1} ms, x{:.1}",
            N * 64,
            exact * 1e3,
            blas * 1e3,
            exact / blas
        );
    }
    run::<16>(170, 114);
    run::<16>(170, 96);
    run::<12>(170, 114);
}

#[test]
fn two_cover_residues_match_dense() {
    let mut checked = 0;
    let mut halves = 0;
    for m in [8, 17, 30, 40] {
        let plan = Plan::with_count(prime_bits(m), 3);
        for &prime in &plan.primes {
            let (p, pinv) = (prime as f64, 1.0 / prime as f64);
            let h = (prime / 2) as i64;
            for r in [0, 1, -1, 2, -2, 3, -3, h, -h, h - 1, 1 - h] {
                let image = r.rem_euclid(prime as i64) as u64;
                let expected = symmetric(mulmod(image, inverse(2, prime), prime), prime);
                assert_eq!(half_residue(r as f64, p), expected);
                halves += 1;
            }
            for ta in [b'N', b'T'] {
                let (lda, ldx, cover) = (m + 3, m + 2, [0, m - 1]);
                let mut a = vec![f64::NAN; lda * m];
                let mut x = vec![f64::NAN; ldx * m];
                for j in 0..m {
                    for i in 0..m {
                        let raw = ((i * 7919 + j * 104729 + 3) as u64 * 65537) % prime;
                        a[i + j * lda] = symmetric(raw, prime);
                        let raw = ((i.min(j) * 8191 + i.max(j) * 131071 + 1) as u64 * 32749) % prime;
                        x[i + j * ldx] = if cover.contains(&i) || cover.contains(&j) {
                            symmetric(raw, prime)
                        } else if (i + j) % 2 == 0 { -0.0 } else { 0.0 };
                    }
                }
                x[0] = 1.0;
                x[(m - 1) + (m - 1) * ldx] = -1.0;
                x[(m - 1) * ldx] = -h as f64;
                x[m - 1] = -h as f64;
                let mut dense_t = vec![0.0; m * m];
                let mut expected = vec![0.0; m * (m + 1) / 2];
                let mut panel = vec![0.0; m * m.min(UPPER_PANEL)];
                int_gemm(b'N', if ta == b'N' { b'T' } else { b'N' }, m, m, m,
                    &x, ldx, &a, lda, &mut dense_t, m);
                for v in &mut dense_t { *v = reduce(*v, p, pinv); }
                second_product(ta, m, 0, m, m, &a, lda, &dense_t, &mut expected,
                    &mut panel, true, p, pinv);
                let mut w = vec![f64::NAN; m * m];
                let mut got = vec![f64::NAN; expected.len()];
                let mut selected = Vec::with_capacity(2 * m);
                for j in 0..m {
                    for &i in &cover { selected.push(x[i + j * ldx]); }
                }
                two_cover_product(ta, m, &a, lda, &selected, cover, p, pinv,
                    &mut w, &mut panel, &mut got);
                for (i, (got, expected)) in got.iter().zip(&expected).enumerate() {
                    assert!(got.is_finite());
                    assert!((*got == 0.0 && *expected == 0.0) || got.to_bits() == expected.to_bits(),
                        "residue m={m} ta={ta} prime={prime} output={i}");
                    checked += 1;
                }
            }
        }
    }
    println!("two_cover residue outputs={checked} balanced half comparisons={halves}");
}

#[test]
fn two_cover_congruence_matches_full() {
    let mut rng = Lcg(0x2c0_512);
    let mut checked = 0;
    let sentinel = F::<8>::from_f64(7.125).unwrap();
    let base = F::<8>::from_f64(1.0).unwrap() / F::<8>::from_f64(7.0).unwrap();
    let (_, exponent, limbs) = base.exact_encode();
    let (zero_kind, _, _) = F::<8>::zero().exact_encode();
    let zeros = [F::<8>::exact_decode(zero_kind, exponent, *limbs),
        F::<8>::exact_decode(-zero_kind, exponent + 77, *limbs)];
    // Variants exercise exact covers and each structural/shape fallback.
    for (m, k, variant) in [(40, 40, 0), (40, 40, 5), (30, 30, 0), (17, 17, 0), (8, 8, 0), (7, 7, 0),
        (27, 30, 0), (30, 30, 1), (30, 30, 2), (30, 30, 3), (30, 30, 4)] {
        for ta in [b'N', b'T'] {
            let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
            let (lda, ldx, cover) = (ar + 3, k + 2, [0, k - 1]);
            let logical = random::<8>(&mut rng, ar * ac, 9);
            let mut a = vec![F::<8>::nan(); lda * ac];
            for j in 0..ac { a[j * lda..j * lda + ar].copy_from_slice(&logical[j * ar..(j + 1) * ar]); }
            let values = random::<8>(&mut rng, k * k, 11);
            let mut x = vec![F::<8>::nan(); ldx * k];
            for j in 0..k {
                for i in 0..k {
                    x[i + j * ldx] = if cover.contains(&i) || cover.contains(&j) {
                        values[i.min(j) + i.max(j) * k]
                    } else { zeros[(i + j) % 2] };
                }
            }
            x[0] = base;
            x[(k - 1) + (k - 1) * ldx] = -base;
            match variant {
                1 => { x[2 + 3 * ldx] = base; x[3 + 2 * ldx] = base; }
                2 => { x[3 * ldx] = base; x[3] = -base; }
                3 => {
                    for j in 0..k { for i in 0..k { x[i + j * ldx] = values[i.min(j) + i.max(j) * k]; } }
                    x[0] = base; x[1 + ldx] = base; x[2 + 2 * ldx] = base;
                }
                4 => { x[0] = zeros[0]; }
                5 => {
                    for j in 0..k { for i in 0..k {
                        x[i + j * ldx] = if cover.contains(&i) || cover.contains(&j) {
                            base
                        } else { zeros[(i + j) % 2] };
                    } }
                    x[(k - 1) + (k - 1) * ldx] = -base;
                }
                _ => {}
            }
            let detected = two_cover(View { data: &x, rows: k, cols: k, ld: ldx });
            assert_eq!(detected, (variant == 0 || variant == 5).then_some(cover));
            let mut full = vec![F::<8>::zero(); m * m];
            assert!(congruence(ta, m, k, &a, lda, &x, ldx, false, None, &mut full, None));
            let mut cache = ResidueCache::default();
            for _ in 0..2 {
                let mut upper = vec![sentinel; m * m];
                assert!(congruence(ta, m, k, &a, lda, &x, ldx, true, None,
                    &mut upper, Some(&mut cache)));
                for j in 0..m {
                    for i in 0..m {
                        let (got, expected) = (upper[i + j * m], full[i + j * m]);
                        if i > j { assert_eq!(got.exact_encode(), sentinel.exact_encode()); }
                        else {
                            assert!((got.is_zero() && expected.is_zero()) || got.exact_encode() == expected.exact_encode(),
                                "MPFR m={m} k={k} ta={ta} variant={variant} output=({i},{j})");
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    println!("two_cover full512 upper comparisons={checked}; ta=N/T, padded, cache miss/hit, lower sentinel, shape/structure fallbacks");
}

#[test]
fn syrk_panels_accumulate_before_rounding_and_expand_both_ends() {
    use super::super::XgemmScalar;
    let (m, k) = (29, 123);
    let mut rng = Lcg(0xaab1_8267_5498_dbed);
    let mut a = random::<4>(&mut rng, m * k, 9);
    // An empty first panel, then large and tiny values that require the
    // signed accumulator to grow in both directions. The final panel is short.
    for (i, row) in a.chunks_exact_mut(m).enumerate() {
        if i < 25 {
            row.fill(F::zero());
        } else {
            let shift = [0, 0, -257, 191, -311][i / 25];
            for v in row {
                *v = v.scale_pow2(shift);
            }
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let marker = F::<4>::from_f64(3.25).unwrap();
    for lanes in [None, Some(&pool)] {
        let mut dst = vec![marker; m * m];
        let mut panel = vec![F::<4>::zero(); m * 25];
        let mut next = 0;
        assert!(F::<4>::xsyrk_row_panels_exact(
            m,
            k,
            0..m,
            &mut panel,
            &mut dst,
            lanes,
            &mut |row, b| {
                assert_eq!(row, next);
                let rows = (b.len() / m).min(if row == 25 { 23 } else { 25 });
                next += rows;
                b[..rows * m].copy_from_slice(&a[row * m..next * m]);
                rows
            }
        ));
        assert_eq!(next, k);
        for j in 0..m {
            for i in 0..m {
                let want = if i > j {
                    marker
                } else {
                    F::<4>::dot_fma((0..k).map(|r| (&a[r * m + i], &a[r * m + j])))
                };
                assert_eq!(dst[i + j * m].exact_encode(), want.exact_encode());
            }
        }
    }
}

#[test]
fn syrk_column_owners_round_once_and_leave_other_columns_untouched() {
    let (m, k) = (137, 163);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut rng = Lcg(0x44a2_94be_292a_9f82);
    let mut a = random::<4>(&mut rng, m * k, 16);
    for (r, row) in a.chunks_exact_mut(m).enumerate() {
        if r < 29 {
            row.fill(F::zero());
        } else {
            for v in row {
                *v = v.scale_pow2([0, 0, -213, 175, 27, -254][r / 29]);
            }
        }
    }
    let marker = F::<4>::from_f64(3.25).unwrap();
    let mut expected = vec![marker; m * m];
    for j in 0..m {
        for i in 0..=j {
            expected[i + j * m] = F::<4>::dot_fma((0..k).map(|r| (&a[r * m + i], &a[r * m + j])));
        }
    }
    for lanes in [None, Some(&pool)] {
        for cols in [0..0, 0..1, 1..66, 66..111, 111..m] {
            let mut dst = vec![marker; m * m];
            assert!(syrk_panels(m, cols.clone(), &mut dst, lanes, 0, |push| {
                a.chunks(m * 29).all(push)
            }));
            for j in 0..m {
                let range = j * m..(j + 1) * m;
                if cols.contains(&j) {
                    assert_eq!(dst[range.clone()], expected[range]);
                } else {
                    assert!(dst[range].iter().all(|x| *x == marker));
                }
            }
        }
    }
}

#[test]
fn syrk_rows_upper_matches_exact_dots_serial_and_pooled() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let mut rng = Lcg(0x51a7_128);
    for (m, k, wide_spread) in [(17, 130, true), (65, 600, true), (33, 700, false)] {
        let mut b = random::<2>(&mut rng, k * m, 24);
        // Inject wide row-to-row scale disparity (like active vs inactive cones)
        // plus an all-zero row to exercise exponent sorting, group splitting,
        // multi-strip modular accumulation, and chunked slot accumulation.
        for r in 0..k {
            let shift = if !wide_spread {
                0
            } else {
                match r % 5 {
                    0 => 0,
                    1 => 40,
                    2 => -35,
                    3 => 180,
                    _ => -160,
                }
            };
            for c in 0..m {
                b[r * m + c] = if r == 7 {
                    F::<2>::zero()
                } else {
                    b[r * m + c].scale_pow2(shift)
                };
            }
        }
        let mut exact = vec![F::<2>::zero(); m * m];
        for j in 0..m {
            for i in 0..=j {
                exact[i + j * m] = F::<2>::dot_fma(
                    (0..k).map(|r| (&b[r * m + i], &b[r * m + j])),
                );
            }
        }
        let sentinel = F::<2>::from_f64(3.25).unwrap();
        for use_pool in [false, true] {
            let mut got = vec![sentinel; m * m];
            assert!(syrk_rows_upper(
                m,
                k,
                &b,
                &mut got,
                use_pool.then_some(&pool),
            ));
            for j in 0..m {
                for i in 0..m {
                    if i > j {
                        assert_eq!(got[i + j * m].exact_encode(), sentinel.exact_encode());
                    } else {
                        let (g, e) = (got[i + j * m], exact[i + j * m]);
                        assert!(
                            (g.is_zero() && e.is_zero()) || g.exact_encode() == e.exact_encode(),
                            "syrk_rows_upper m={m} k={k} pooled={use_pool} ({i},{j})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn syrk_rows_upper_shared_parallel_matches_serial() {
    // m = 700 (non-multiple of 64) at 512-bit gives outputs = 245_350 and
    // >= 45 primes (> TILED_PROD_LIMIT = 8<<20), exercising `shared_parallel`.
    let m = 700usize;
    let k = 5usize;
    let mut rng = Lcg(0x5eed_cafe_1234_5678);
    let b = random::<8>(&mut rng, k * m, 24);
    let mut serial = vec![F::<8>::zero(); m * m];
    assert!(syrk_rows_upper(m, k, &b, &mut serial, None));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let mut par = vec![F::<8>::zero(); m * m];
    assert!(syrk_rows_upper(m, k, &b, &mut par, Some(&pool)));
    for j in 0..m {
        for i in 0..=j {
            assert_eq!(
                par[i + j * m].exact_encode(),
                serial[i + j * m].exact_encode(),
                "mismatch at ({i}, {j})"
            );
        }
    }
}

#[test]
fn shifted_crt_groups_preserve_cancellation_across_windows() {
    // The two large off-diagonal contributions cancel exactly. Both the
    // low-word shift and the signed high carry matter for the remaining rows.
    let (m, k) = (25, 313);
    let mut rng = Lcg(0x40a6_5d9d);
    let mut b = random::<8>(&mut rng, k * m, 11);
    for (r, row) in b.chunks_mut(m).enumerate() {
        let e = match r {
            0 | 312 => 701,
            1..=83 => 0,
            84..=200 => -293,
            _ => -126,
        };
        for x in row {
            *x = x.scale_pow2(e);
        }
    }
    for j in 0..m {
        b[(k - 1) * m + j] = if j % 2 == 0 { b[j] } else { -b[j] };
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let sentinel = F::<8>::from_f64(7.25).unwrap();
    let mut out = vec![sentinel; m * m];
    // Partial columns force the tiled residue path even on a small input.
    assert!(syrk_panels(m, 2..m, &mut out, Some(&pool), 0, |push| {
        b.chunks(87 * m).all(push)
    }));
    for j in 0..m {
        for i in 0..m {
            let expected = if j < 2 || i > j {
                sentinel
            } else {
                F::dot_fma((0..k).map(|r| (&b[r * m + i], &b[r * m + j])))
            };
            assert_eq!(out[j * m + i], expected, "({i}, {j})");
        }
    }
}

#[test]
fn streamed_slot_limit_applies_to_the_first_and_later_windows() {
    let split = Split::Serial;
    let entries = [(0i128, 64usize)];
    // A 2x2 triangle needs 3 * (ceil((64+192)/64)+2) = 18 slots.
    let make = |limit| ChunkedSlots::new(2, entries.into_iter(), &split, limit);
    assert!(make(17).is_none());
    let mut exact = make(18).unwrap();
    assert!(exact.widen([(-64, 64)].into_iter(), &split).is_none());
    // The failed growth must leave the first window usable.
    assert!(exact.widen(entries.into_iter(), &split).is_some());
    let mut extra = make(21).unwrap();
    assert!(extra.widen([(-64, 64)].into_iter(), &split).is_some());
    assert!(extra.widen([(64, 64)].into_iter(), &split).is_none());
}

#[test]
fn row_group_tiles_partition_non_aligned_rank_ranges() {
    for cols in [0..0, 0..1, 7..39, 31..163, 143..371, 733..1089] {
        let tiles = row_group_tiles(cols.clone());
        let mut seen = vec![false; cols.end * (cols.end + 1) / 2];
        let mut max_area = usize::MAX;
        for (r, c) in tiles {
            assert!(!r.is_empty() && !c.is_empty());
            assert!(r.start <= c.start && c.start >= cols.start && c.end <= cols.end);
            let area = r.len() * c.len();
            assert!(area <= max_area);
            max_area = area;
            for j in c {
                for i in r.start..r.end.min(j + 1) {
                    assert!(!std::mem::replace(&mut seen[j * (j + 1) / 2 + i], true));
                }
            }
        }
        let first = cols.start * (cols.start + 1) / 2;
        assert!(seen[..first].iter().all(|&b| !b));
        assert!(seen[first..].iter().all(|&b| b));
    }
}

#[test]
fn shared_row_groups_match_serial_across_panels_and_tile_edges() {
    // At least five groups for four potential tables. The last round
    // is short and the rectangular tiles end with a one-column tail.
    let (m, k) = (289, 1037);
    let mut rng = Lcg(0x9c6e_d24f_7865_5a11);
    let mut b = random::<2>(&mut rng, k * m, 18);
    b[17 * m..18 * m].fill(F::zero());
    let mut expected = vec![F::zero(); m * m];
    assert!(syrk_rows_upper(m, k, &b, &mut expected, None));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .unwrap();
    // Shrink the active team count and grow it again on the next call.
    for height in [k, 401, k] {
        let mut actual = vec![F::zero(); m * m];
        assert!(syrk_panels(m, 0..m, &mut actual, Some(&pool), 0, |push| b
            .chunks(height * m)
            .all(push)));
        for j in 0..m {
            assert_eq!(
                &actual[j * m..j * m + j + 1],
                &expected[j * m..j * m + j + 1]
            );
        }
    }
}

#[test]
fn blocked_householder_qr_ill_conditioned_mpfr() {
    use num_traits::{One, ToPrimitive};
    fn check<const N: usize>(m: usize, n: usize, tol: f64) {
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15 ^ (N as u64));
        let mut orig = random::<N>(&mut rng, m * n, 8);
        // Scale columns over 50 orders of magnitude (testing extreme conditioning).
        for j in 0..n {
            let shift = -((j as i64 * 160) / (n.max(1) as i64));
            for i in 0..m {
                orig[i + j * m] = orig[i + j * m].scale_pow2(shift);
            }
        }
        let mut q = orig.clone();
        let mut r = vec![F::<N>::zero(); n * n];
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        assert!(blocked_householder_qr(m, n, &mut q, &mut r, Some(&pool)));

        // Positive diagonal and strict upper triangularity of R.
        for j in 0..n {
            assert!(r[j + j * n] > F::<N>::zero(), "R[{j},{j}] must be positive");
            for i in j + 1..n {
                assert!(r[i + j * n].is_zero(), "R[{i},{j}] must be zero");
            }
        }
        // Check orthogonality ||Q^T Q - I||_inf.
        let mut max_orth = 0.0f64;
        for j in 0..n {
            let qj = &q[j * m..(j + 1) * m];
            for i in 0..=j {
                let qi = &q[i * m..(i + 1) * m];
                let d = F::<N>::dot_slices(qi, qj)
                    - if i == j { F::<N>::one() } else { F::<N>::zero() };
                max_orth = max_orth.max(d.abs().to_f64().unwrap());
            }
        }
        assert!(max_orth < tol, "N={N} max_orth={max_orth:.3e} >= {tol:.3e}");

        // Check reconstruction ||Q R - M||_inf / ||M||_inf.
        let mut qr_prod = vec![F::<N>::zero(); m * n];
        assert!(gemm(b'N', b'N', m, n, n, &q, m, &r, n, false, Some(&pool), &mut qr_prod, None));
        let mut max_rec = 0.0f64;
        let mut max_m = 0.0f64;
        for idx in 0..m * n {
            max_rec = max_rec.max((qr_prod[idx] - orig[idx]).abs().to_f64().unwrap());
            max_m = max_m.max(orig[idx].abs().to_f64().unwrap());
        }
        assert!(
            max_rec / max_m.max(1.0) < tol,
            "N={N} rel_rec={:.3e} >= {tol:.3e}",
            max_rec / max_m.max(1.0)
        );
    }
    check::<4>(180, 95, 1e-65);
    check::<8>(150, 80, 1e-140);
    // Edge case: square m == n across multiple panels.
    check::<4>(128, 128, 1e-65);
    check::<4>(70, 70, 1e-65);
}

#[test]
#[ignore]
fn bench_blocked_householder_qr() {
    fn run<const N: usize>(label: &str, m: usize, n: usize, reps: usize) {
        let mut rng = Lcg(0x243f_6a88_85a3_08d3 ^ (N as u64));
        let orig = random::<N>(&mut rng, m * n, 12);
        let mut a = orig.clone();
        let mut r = vec![F::<N>::zero(); n * n];
        // Warmup
        assert!(blocked_householder_qr(m, n, &mut a, &mut r, None));
        let mut times = Vec::with_capacity(reps);
        for _ in 0..reps {
            a.copy_from_slice(&orig);
            let t0 = std::time::Instant::now();
            assert!(blocked_householder_qr(m, n, &mut a, &mut r, None));
            std::hint::black_box(&a);
            std::hint::black_box(&r);
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|x, y| x.partial_cmp(y).unwrap());
        eprintln!("qr {label} ({m}x{n}): median {:.2} ms (runs={times:.2?})", times[reps / 2]);
    }
    run::<4>("Bits256", 1200, 192, 3);
    run::<4>("Bits256-sq", 256, 256, 3);
    run::<8>("Bits512", 800, 160, 3);
}

#[test]
fn svec_quadratic_zeroes_dirty_scratch_for_small_h() {
    // Regression: reused TLS scratch must zero strictly lower entries of `m`
    // before `upper_tri_gemm` (which runs a full GEMM for h <= 32).
    let mut rng = Lcg(0x73c0_512);
    // First dirty the current thread's pooled scratch buffers with nonzero data.
    let (h0, k0) = (16, 20);
    let q0 = random::<4>(&mut rng, h0 * k0, 16);
    let x0 = random::<4>(&mut rng, h0 * (h0 + 1) / 2, 16);
    let mut out0 = vec![F::<4>::zero(); k0];
    let two = F::<4>::from_u32(2).unwrap();
    assert!(svec_quadratic(h0, k0, &q0, false, &x0, two, None, &mut out0, None));
    // Now run a smaller h <= 32 call on the exact same thread and verify bit-exactness.
    let (h, k) = (8, 12);
    let q = random::<4>(&mut rng, h * k, 16);
    let x = random::<4>(&mut rng, h * (h + 1) / 2, 16);
    let mut got = vec![F::<4>::zero(); k];
    assert!(svec_quadratic(h, k, &q, false, &x, two, None, &mut got, None));
    for col in 0..k {
        // Check against high-precision exact evaluation rounded to MpFloat<4>.
        let mut exact = F::<16>::zero();
        for j in 0..h {
            for i in 0..=j {
                let c = if i == j {
                    <F<16> as num_traits::One>::one()
                } else {
                    F::<16>::from_u32(2).unwrap()
                };
                let t = j * (j + 1) / 2 + i;
                exact += c
                    * widen::<4, 16>(&x[t])
                    * widen::<4, 16>(&q[i + col * h])
                    * widen::<4, 16>(&q[j + col * h]);
            }
        }
        let want = narrow::<4, 16>(&exact);
        assert!(
            got[col] == want || (got[col].is_zero() && want.is_zero()),
            "svec_quadratic col {col}: {:?} != {:?}",
            got[col],
            want
        );
    }
}

#[test]
fn syr2k_upper_matches_exact_dots_bitwise() {
    fn check_syr2k<const N: usize>(n: usize, k: usize, spread: i64, seed: u64) {
        let mut rng = Lcg(seed);
        for t in [b'N', b'T'] {
            let (rows, cols) = if t == b'N' { (n, k) } else { (k, n) };
            let lda = rows + 3;
            let ldb = rows + 5;
            let mut a = vec![F::<N>::zero(); lda * cols];
            let mut b = vec![F::<N>::zero(); ldb * cols];
            let ra = random::<N>(&mut rng, rows * cols, spread);
            let rb = random::<N>(&mut rng, rows * cols, spread);
            for c in 0..cols {
                for r in 0..rows {
                    a[r + c * lda] = ra[r + c * rows].clone();
                    b[r + c * ldb] = rb[r + c * rows].clone();
                }
            }
            let at = |i: usize, p: usize| -> &F<N> {
                if t == b'N' { &a[i + p * lda] } else { &a[p + i * lda] }
            };
            let bt = |i: usize, p: usize| -> &F<N> {
                if t == b'N' { &b[i + p * ldb] } else { &b[p + i * ldb] }
            };
            let tri_len = n * (n + 1) / 2;
            let mut got = vec![F::<N>::zero(); tri_len];
            assert!(syr2k_upper(t, n, k, &a, lda, &b, ldb, None, &mut got));
            for j in 0..n {
                for i in 0..=j {
                    let expect = F::dot_fma(
                        (0..k)
                            .map(|p| (at(i, p), bt(j, p)))
                            .chain((0..k).map(|p| (bt(i, p), at(j, p)))),
                    );
                    let idx = j * (j + 1) / 2 + i;
                    assert!(
                        got[idx] == expect || (got[idx].is_zero() && expect.is_zero()),
                        "syr2k_upper t={} n={n} k={k} ({i},{j}): {:?} != {:?}",
                        t as char,
                        got[idx],
                        expect
                    );
                }
            }
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let mut got_pool = vec![F::<N>::zero(); tri_len];
            assert!(syr2k_upper(t, n, k, &a, lda, &b, ldb, Some(&pool), &mut got_pool));
            assert!(got_pool
                .iter()
                .zip(&got)
                .all(|(x, y)| x == y || (x.is_zero() && y.is_zero())));
        }
    }
    check_syr2k::<4>(7, 5, 40, 101);
    check_syr2k::<4>(35, 32, 60, 102);
    check_syr2k::<8>(19, 17, 50, 103);
    check_syr2k::<12>(13, 21, 70, 104);
}

#[test]
#[ignore]
fn bench_rns_syr2k_and_mpfr_syevr() {
    use crate::algebra::dense::blas::traits::XsyevrScalar;
    use std::time::Instant;

    fn bench_syr2k<const N: usize>(label: &str, n: usize, k: usize, iters: usize) {
        let mut rng = Lcg(0x5a2b_c3d4);
        let a = random::<N>(&mut rng, n * k, 40);
        let b = random::<N>(&mut rng, n * k, 40);
        let mut tri = vec![F::<N>::zero(); n * (n + 1) / 2];
        let mut full = vec![F::<N>::zero(); n * n];
        // Warmup
        assert!(syr2k_upper(b'N', n, k, &a, n, &b, n, None, &mut tri));
        assert!(gemm(b'N', b'T', n, n, k, &a, n, &b, n, false, None, &mut full, None));

        let mut best_old = f64::INFINITY;
        let mut best_new = f64::INFINITY;
        for _ in 0..iters {
            let t0 = Instant::now();
            assert!(gemm(b'N', b'T', n, n, k, &a, n, &b, n, false, None, &mut full, None));
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            best_old = best_old.min(dt);

            let t1 = Instant::now();
            assert!(syr2k_upper(b'N', n, k, &a, n, &b, n, None, &mut tri));
            let dt2 = t1.elapsed().as_secs_f64() * 1e3;
            best_new = best_new.min(dt2);
        }
        eprintln!(
            "syr2k {label} (n={n}, k={k}): old_gemm={best_old:.2} ms, new_syr2k_upper={best_new:.2} ms, speedup={:.2}x",
            best_old / best_new
        );
    }

    fn bench_syevr<const N: usize>(label: &str, n: usize, iters: usize) {
        let mut rng = Lcg(0x1234_5678);
        let mut a0 = vec![F::<N>::zero(); n * n];
        for j in 0..n {
            for i in 0..=j {
                let v = F::<N>::from_f64(rng.next() * 2.0 - 1.0).unwrap();
                a0[i + j * n] = v;
                a0[j + i * n] = v;
            }
            a0[j + j * n] = a0[j + j * n] + F::<N>::from_f64(n as f64).unwrap();
        }
        let mut best = f64::INFINITY;
        let mut w = vec![F::<N>::zero(); n];
        let mut z = vec![F::<N>::zero(); n * n];
        let mut isuppz = vec![0i32; 2 * n];
        let lwork = (2 * n * n + 5 * n) as i32;
        let liwork = (10 * n) as i32;
        let mut work = vec![F::<N>::zero(); lwork as usize];
        let mut iwork = vec![0i32; liwork as usize];
        let mut info = 0i32;
        for _ in 0..iters {
            let mut a = a0.clone();
            let t0 = Instant::now();
            F::<N>::xsyevr(
                b'V', b'A', b'U', n as i32, &mut a, n as i32,
                F::zero(), F::zero(), 0, 0, F::zero(),
                &mut 0, &mut w, &mut z, n as i32, &mut isuppz,
                &mut work, lwork, &mut iwork, liwork, &mut info,
            );
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(info, 0);
            best = best.min(dt);
        }
        eprintln!("xsyevr('V') {label} (n={n}): {best:.2} ms");
    }

    bench_syr2k::<4>("Bits256", 128, 32, 5);
    bench_syr2k::<8>("Bits512", 128, 32, 3);
    bench_syevr::<4>("Bits256", 128, 3);
    bench_syevr::<4>("Bits256", 256, 2);
    bench_syevr::<8>("Bits512", 128, 2);
}

#[test]
fn symmetric_panel_ignores_padding_and_poisoned_lower_triangle() {
    let mut rng = Lcg(71);
    for m in [7, 8, 9, 31, 113] {
        let ld = m + 4;
        let mut a = vec![F::<4>::nan(); ld * m];
        for j in 0..m {
            a[j * ld..j * ld + j + 1].copy_from_slice(&random(&mut rng, j + 1, 7));
        }
        let v = random::<4>(&mut rng, m - 2, 7);
        let panel = PanelResidues::new_symmetric(&a, m, ld, 96);
        // Up to eight terms the plan uses 26-bit primes. The cache
        // admits at most 25 bits, so these sizes must fall back.
        if m <= 8 {
            assert!(panel.is_none());
            continue;
        }
        let mut panel = panel.expect("symmetric panel with cacheable primes");
        let mut out = vec![F::zero(); m - 1];
        assert!(panel.matvec_sub(1, m, 2, m, &v, &mut out));
        for i in 1..m {
            let row: Vec<_> = (2..m).map(|j| a[i.min(j) + ld * i.max(j)]).collect();
            assert_eq!(out[i - 1], F::dot_slices(&row, &v));
        }
    }
}

#[test]
fn panel_residues_matvec_exact_bit_for_bit() {
    fn check<const N: usize>(rows: usize, cols: usize, lda: usize, r0: usize, c0: usize) {
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15 ^ (rows as u64) ^ ((N as u64) << 32));
        let mut a = vec![F::<N>::zero(); lda * cols];
        for c in 0..cols {
            for r in 0..rows {
                let v = F::<N>::from_f64(rng.next() * 2.0 - 1.0).unwrap()
                    + F::<N>::from_f64(rng.next() * 1e-18).unwrap();
                a[r + c * lda] = v;
            }
        }
        let m_sub = rows - r0;
        let n_sub = cols - c0;
        let v_n: Vec<F<N>> = (0..n_sub)
            .map(|_| F::<N>::from_f64(rng.next() * 2.0 - 1.0).unwrap())
            .collect();
        let v_t: Vec<F<N>> = (0..m_sub)
            .map(|_| F::<N>::from_f64(rng.next() * 2.0 - 1.0).unwrap())
            .collect();

        let mut panel = PanelResidues::new(&a, rows, cols, lda, 96).expect("panel plan");

        // 1. A_sub * v_n
        let mut out_n = vec![F::<N>::zero(); m_sub];
        assert!(panel.matvec_sub(r0, rows, c0, cols, &v_n, &mut out_n));
        for i in 0..m_sub {
            let row_i: Vec<F<N>> = (0..n_sub).map(|j| a[(r0 + i) + (c0 + j) * lda]).collect();
            let exact = F::<N>::dot_slices(&row_i, &v_n);
            assert_eq!(out_n[i], exact, "matvec_sub mismatch at N={N} row={i}");
        }

        // 2. A_sub^T * v_t
        let mut out_t = vec![F::<N>::zero(); n_sub];
        assert!(panel.matvec_t_sub(r0, rows, c0, cols, &v_t, &mut out_t));
        for j in 0..n_sub {
            let col_j = &a[(r0 + (c0 + j) * lda)..(rows + (c0 + j) * lda)];
            let exact = F::<N>::dot_slices(col_j, &v_t);
            assert_eq!(out_t[j], exact, "matvec_t_sub mismatch at N={N} col={j}");
        }

        // 3. Wide-spread vector cleanly returns false (fallback to exactdot)
        let mut wide_v = v_n.clone();
        wide_v[0] = F::<N>::from_f64(1.0).unwrap();
        wide_v[1] = F::<N>::from_f64(1.0).unwrap().scale_pow2(-200);
        let mut out_wide = vec![F::<N>::zero(); m_sub];
        assert!(!panel.matvec_sub(r0, rows, c0, cols, &wide_v, &mut out_wide));
    }

    // Odd sizes exercise 32-row, 8-row, and scalar tails, plus lda > rows.
    check::<4>(73, 69, 85, 7, 5);
    check::<8>(67, 61, 79, 3, 9);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn gemm_cached_avx512f_matches_decoded_int_gemm_bit_for_bit() {
    if !(crate::algebra::has_avx512f() && avx2()) {
        return;
    }
    let mut rng = Lcg(0x517c_c1b7_2722_0a95);
    let cases = [
        (1, 1, 1),
        (7, 8, 3),
        (8, 9, 4),
        (16, 17, 7),
        (23, 8, 13),
        (24, 16, 19),
        (25, 19, 31),
        (49, 25, 65),
        (150, 130, 260),
    ];
    for narrow in [true, false] {
        for &(m, n, k) in &cases {
            for &ta in &[b'N', b'T'] {
                for &tb in &[b'N', b'T'] {
                    let (a_rows, a_cols) = if ta == b'N' { (m, k) } else { (k, m) };
                    let (b_rows, b_cols) = if tb == b'N' { (k, n) } else { (n, k) };
                    let lda = a_rows + 3;
                    let ldb = b_rows + 5;
                    let a_off = 11;
                    let b_off = 17;
                    let a_total = a_off + lda * a_cols + 7;
                    let b_total = b_off + ldb * b_cols + 7;

                    let make_store = |len: usize, rng: &mut Lcg| -> (CachedResidues, Vec<f64>) {
                        if narrow {
                            let mut lo = vec![0u16; len];
                            let mut hi = vec![0i8; len];
                            let mut f = vec![0.0f64; len];
                            for i in 0..len {
                                // Balanced signed 23-bit integer in (-2^22, 2^22).
                                let v = ((rng.next() * 2.0 - 1.0) * 4_000_000.0) as i32;
                                lo[i] = (v & 0xffff) as u16;
                                hi[i] = (v >> 16) as i8;
                                f[i] = v as f64;
                            }
                            (CachedResidues::Narrow(lo, hi), f)
                        } else {
                            let mut w = vec![0.0f32; len];
                            let mut f = vec![0.0f64; len];
                            for i in 0..len {
                                let v = ((rng.next() * 2.0 - 1.0) * 4_000_000.0) as i32;
                                w[i] = v as f32;
                                f[i] = (v as f32) as f64;
                            }
                            (CachedResidues::Wide(w), f)
                        }
                    };

                    let (ra, fa) = make_store(a_total, &mut rng);
                    let (rb, fb) = make_store(b_total, &mut rng);

                    let ldc = m + 2;
                    for &acc in &[false, true] {
                        let init: Vec<f64> = (0..ldc * n)
                            .map(|i| if acc { ((i as i32 % 17) - 8) as f64 } else { -999.0 })
                            .collect();
                        let mut got = init.clone();
                        let mut want = init;
                        microgemm::gemm_cached_avx512f(
                            ta, tb, m, n, k, &ra, a_off, lda, &rb, b_off, ldb, &mut got, ldc, acc,
                        );
                        microgemm::gemm_f64(
                            ta,
                            tb,
                            m,
                            n,
                            k,
                            &fa[a_off..],
                            lda,
                            &fb[b_off..],
                            ldb,
                            &mut want,
                            ldc,
                            acc,
                        );
                        for j in 0..n {
                            for i in 0..m {
                                assert_eq!(
                                    got[i + j * ldc].to_bits(),
                                    want[i + j * ldc].to_bits(),
                                    "mismatch narrow={narrow} ta={} tb={} m={m} n={n} k={k} acc={acc} ({i},{j}): {} vs {}",
                                    ta as char,
                                    tb as char,
                                    got[i + j * ldc],
                                    want[i + j * ldc],
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn row_panel_odd_depth_and_partial_columns_match_exact_dots() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let m = 19;
    let mut rng = Lcg(0x017e_5452);
    let marker = F::<8>::from_f64(3.25).unwrap();
    for depth in [129, 239, 256] {
        let b = random::<8>(&mut rng, m * depth, 12);
        let mut got = vec![marker; m * m];
        assert!(syrk_panels(m, 5..m, &mut got, Some(&pool), 0, |f| f(&b)));
        for j in 0..m {
            for i in 0..m {
                let want = if j < 5 || i > j {
                    marker
                } else {
                    F::<8>::dot_fma((0..depth).map(|r| (&b[r * m + i], &b[r * m + j])))
                };
                assert_eq!(want.exact_encode(), got[i + j * m].exact_encode());
            }
        }
    }
}
