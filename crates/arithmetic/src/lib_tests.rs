use super::*;
fn oracle<const N: usize>() {
    assert_eq!(MpFloat::<N>::precision_bits(), N * 64);
    type Op = unsafe extern "C" fn(
        *mut mpfr::mpfr_t,
        *const mpfr::mpfr_t,
        *const mpfr::mpfr_t,
        mpfr::rnd_t,
    ) -> i32;
    let a: MpFloat<N> = "1.2345678901234567890123456789012345678901234567890123456789"
        .parse()
        .unwrap();
    let b: MpFloat<N> = "-0.98765432109876543210987654321098765432109876543210987654321"
        .parse()
        .unwrap();
    // Heap-owned MPFR operands independently parsed from the same decimals.
    let mut x = Temp::new(N * 64);
    let mut y = Temp::new(N * 64);
    let mut z = Temp::new(N * 64);
    unsafe {
        mpfr::set_str(
            &mut x.0,
            c"1.2345678901234567890123456789012345678901234567890123456789".as_ptr(),
            10,
            ROUND,
        );
        mpfr::set_str(
            &mut y.0,
            c"-0.98765432109876543210987654321098765432109876543210987654321".as_ptr(),
            10,
            ROUND,
        );
        for (actual, op) in [
            (a + b, mpfr::add as Op),
            (a - b, mpfr::sub as Op),
            (a * b, mpfr::mul as Op),
            (a / b, mpfr::div as Op),
            (a % b, mpfr::fmod as Op),
            (a.atan2(b), mpfr::atan2 as Op),
            (a.hypot(b), mpfr::hypot as Op),
        ] {
            op(&mut z.0, &x.0, &y.0, ROUND);
            assert_eq!(mpfr::cmp(&actual.descriptor(), &z.0), 0);
            assert_eq!(actual.to_string().parse::<MpFloat<N>>().unwrap(), actual);
        }
        mpfr::sqrt(&mut z.0, &x.0, ROUND);
        assert_eq!(mpfr::cmp(&a.sqrt().descriptor(), &z.0), 0);
        mpfr::cbrt(&mut z.0, &y.0, ROUND);
        assert_eq!(mpfr::cmp(&b.cbrt().descriptor(), &z.0), 0);
        mpfr::fma(&mut z.0, &x.0, &y.0, &x.0, ROUND);
        assert_eq!(mpfr::cmp(&a.mul_add(b, a).descriptor(), &z.0), 0);
    }
    let one = MpFloat::<N>::one();
    unsafe {
        assert_eq!(mpfr::cmp_ui(&one.descriptor(), 1), 0);
    }
    let eps = MpFloat::<N>::epsilon();
    assert_eq!((one + eps) - one, eps);
    assert_eq!(one + eps / MpFloat::from_u64(2).unwrap(), one); // ties to even
                                                                // A fused operation retains the product tail cancelled by the addend.
    assert_eq!((one + eps).mul_add(one - eps, -one), -(eps * eps));
    assert_eq!((one + eps) * (one - eps) - one, MpFloat::zero());
    assert!(eps < MpFloat::from_f64(f64::EPSILON).unwrap());
    let original = a;
    let mut copy = a;
    copy += one;
    assert_eq!(a, original);
    assert_ne!(a, copy);
    let mut v = vec![a; 2];
    for _ in 0..1000 {
        v.push(b);
    }
    v[0] += one;
    assert_eq!(v[1], a);
    let moved = std::thread::spawn(move || a + one).join().unwrap();
    assert_eq!(moved, copy);
}
#[test]
fn all_precisions_oracle_and_ownership() {
    oracle::<2>();
    oracle::<4>();
    oracle::<8>();
    oracle::<12>();
    oracle::<16>();
    oracle::<32>();
}

#[test]
fn comparisons_match_mpfr_all_precisions() {
    fn check<const N: usize>() {
        type F<const N: usize> = MpFloat<N>;
        let mut values = vec![
            F::<N>::zero(),
            -F::zero(),
            F::nan(),
            F::infinity(),
            F::neg_infinity(),
            F::one(),
            -F::one(),
            F::min_positive_value(),
            F::max_value(),
        ];
        // Include adjacent significands and values produced by arithmetic;
        // special results retain arbitrary old limb contents in MPFR.
        values.extend([
            F::<N>::one() + F::epsilon(),
            F::one() - F::epsilon(),
            F::one() - F::one(),
            F::one() / F::zero(),
        ]);
        let mut state = 0xabcddcba12344321_u64;
        for e in [-4096, -1, 0, 1, 4096] {
            for _ in 0..8 {
                let limbs = std::array::from_fn(|i| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    if i == N - 1 {
                        state | (1 << 63)
                    } else {
                        state
                    }
                });
                let value = F::<N>::exact_decode(mpfr::REGULAR_KIND, e, limbs);
                values.extend([value, -value]);
            }
        }
        for a in &values {
            for b in &values {
                let expected = if a.is_nan() || b.is_nan() {
                    None
                } else {
                    Some(unsafe { mpfr::cmp(&a.descriptor(), &b.descriptor()) }.cmp(&0))
                };
                assert_eq!(a.partial_cmp(b), expected);
                assert_eq!(a == b, expected == Some(Ordering::Equal));
            }
        }
    }
    check::<2>();
    check::<4>();
    check::<8>();
    check::<12>();
    check::<16>();
    check::<32>();
}

#[test]
fn hypot_extreme_exponents_and_special_values() {
    fn check<const N: usize>() {
        type F<const N: usize> = MpFloat<N>;
        for exponent in [-4096, 0, 4096] {
            let scale = F::<N>::from_u64(2).unwrap().powi(exponent);
            let x = F::<N>::from_u64(3).unwrap() * scale;
            let y = F::<N>::from_u64(4).unwrap() * scale;
            assert_eq!(x.hypot(-y), F::<N>::from_u64(5).unwrap() * scale);
            assert_eq!(x.hypot(F::zero()), x);
        }
        assert_eq!(F::<N>::infinity().hypot(F::nan()), F::infinity());
        assert!(F::<N>::one().hypot(F::nan()).is_nan());
        assert!(!(-F::<N>::zero()).hypot(F::zero()).is_sign_negative());
    }
    check::<2>();
    check::<4>();
    check::<8>();
    check::<12>();
    check::<16>();
    check::<32>();
}
fn assignment_oracle<const N: usize>() {
    fn check<const N: usize>(actual: MpFloat<N>, expected: &mpfr::mpfr_t) {
        unsafe {
            assert_eq!(actual.is_nan(), mpfr::nan_p(expected) != 0);
            assert_eq!(actual.is_infinite(), mpfr::inf_p(expected) != 0);
            assert_eq!(actual.is_zero(), mpfr::zero_p(expected) != 0);
            if !actual.is_nan() {
                assert_eq!(actual.is_sign_negative(), mpfr::signbit(expected) != 0);
                assert_eq!(mpfr::cmp(&actual.descriptor(), expected), 0);
            }
        }
    }
    type Op = unsafe extern "C" fn(
        *mut mpfr::mpfr_t,
        *const mpfr::mpfr_t,
        *const mpfr::mpfr_t,
        mpfr::rnd_t,
    ) -> i32;
    let ops: [(fn(&mut MpFloat<N>, MpFloat<N>), Op); 5] = [
        (MpFloat::<N>::add_assign, mpfr::add),
        (MpFloat::<N>::sub_assign, mpfr::sub),
        (MpFloat::<N>::mul_assign, mpfr::mul),
        (MpFloat::<N>::div_assign, mpfr::div),
        (MpFloat::<N>::rem_assign, mpfr::fmod),
    ];
    let one = MpFloat::<N>::one();
    let values = [
        MpFloat::zero(),
        -MpFloat::zero(),
        one,
        -one,
        one + MpFloat::epsilon(),
        MpFloat::epsilon() / MpFloat::from_u64(2).unwrap(),
        "1.23456789012345678901234567890123456789".parse().unwrap(),
        "-0.987654321098765432109876543210987654321"
            .parse()
            .unwrap(),
        MpFloat::min_positive_value(),
        MpFloat::max_value(),
        MpFloat::infinity(),
        MpFloat::neg_infinity(),
        MpFloat::nan(),
    ];
    let mut x = Temp::new(N * 64);
    let mut y = Temp::new(N * 64);
    let mut z = Temp::new(N * 64);
    for a in values {
        for b in values {
            for (assign, op) in ops {
                let mut actual = a;
                unsafe {
                    // Independent heap storage: the oracle deliberately has
                    // distinct output/input limbs, unlike the assignment.
                    mpfr::set(&mut x.0, &a.descriptor(), ROUND);
                    mpfr::set(&mut y.0, &b.descriptor(), ROUND);
                    op(&mut z.0, &x.0, &y.0, ROUND);
                    assign(&mut actual, b);
                    check(actual, &z.0);
                    // The copied operands must retain their owned values,
                    // including signed zero and nonfinite classifications.
                    for (original, heap) in [(a, &x.0), (b, &y.0)] {
                        check(original, heap);
                    }
                }
            }
        }
    }
}
#[test]
fn all_precisions_in_place_assignment_oracle() {
    assignment_oracle::<2>();
    assignment_oracle::<4>();
    assignment_oracle::<8>();
    assignment_oracle::<12>();
    assignment_oracle::<16>();
    assignment_oracle::<32>();
}
#[test]
fn special_values() {
    type T = Bits256;
    let z: T = "-0".parse().unwrap();
    assert!(z.is_zero() && z.is_sign_negative());
    assert_eq!(z.to_string(), "-0");
    assert!(z.recip().is_infinite() && z.recip().is_sign_negative());
    assert!(T::nan() != T::nan());
    assert_eq!(T::nan().partial_cmp(&T::one()), None);
    assert!(T::infinity() > T::max_value());
    assert!(T::max_value().is_finite());
    assert!(T::min_positive_value() > T::zero());
    assert_eq!(T::one().min(T::nan()), T::one());
    assert!(T::zero().min(z).is_sign_negative());
    assert!(!T::zero().max(z).is_sign_negative());
    assert_eq!("bad".parse::<T>().unwrap_err().precision_bits, 256);
    assert_eq!(T::from_u64(u64::MAX).unwrap().to_u64(), Some(u64::MAX));
    assert_eq!(T::infinity().to_i64(), None);
    let pz = T::zero();
    for x in [pz, T::one()] {
        let above = pz.atan2(x);
        let below = z.atan2(x);
        assert!(above.is_zero() && !above.is_sign_negative());
        assert!(below.is_zero() && below.is_sign_negative());
    }
    for x in [z, -T::one()] {
        assert_eq!(pz.atan2(x), T::PI());
        assert_eq!(z.atan2(x), -T::PI());
    }
    assert_eq!(T::one().atan2(pz), T::FRAC_PI_2());
    assert_eq!((-T::one()).atan2(z), -T::FRAC_PI_2());
}
#[test]
fn constants_and_decimal_precision() {
    type T = Bits2048;
    let pi = T::PI();
    assert_eq!(pi.to_string().parse::<T>().unwrap(), pi);
    assert!(pi.to_string().len() > 610);
    assert_eq!(T::SQRT_2(), T::from_u64(2).unwrap().sqrt());
    assert_eq!(T::LN_2(), T::from_u64(2).unwrap().ln());
    assert!(T::FRAC_2_SQRT_PI() > T::one());
    let a: T = "1.000000000000000000000000000000000000000000000000000000001"
        .parse()
        .unwrap();
    assert_ne!(a, T::one());
    assert_eq!(a.to_f64(), Some(1.0));
}

#[test]
fn constant_cache_precision_ownership_and_threads() {
    fn check<const N: usize>() {
        for constant in [
            Constant::Pi,
            Constant::Sqrt2,
            Constant::Frac1Sqrt2,
            Constant::Ln2,
        ] {
            let reference = MpFloat::<N>::constant_uncached(constant);
            let mut value = MpFloat::<N>::constant(constant);
            assert_eq!(value, reference);
            value += MpFloat::one();
            assert_ne!(value, reference);
            assert_eq!(MpFloat::<N>::constant(constant), reference);
            // Returned limbs have independent ownership, including across threads.
            assert_eq!(
                std::thread::spawn(move || MpFloat::<N>::constant(constant))
                    .join()
                    .unwrap(),
                reference
            );
        }
    }
    check::<8>();
    check::<2>();
    check::<12>();
    check::<4>();
    check::<16>();
    check::<32>();
    check::<2>();
}
fn ordered_dot_fma<const N: usize>() {
    type F<const N: usize> = MpFloat<N>;
    let one = F::<N>::one();
    let zero = F::<N>::zero();
    let eps = F::<N>::epsilon();
    let big = (one + one).powi((N * 64) as i32);
    let a = [big, one, -big];
    let b = [one; 3];
    // The ordered FMA chain gives 0; the exact, once-rounded dot gives 1.
    assert_eq!(F::dot_fma_chain(a.iter().zip(&b)), zero);
    assert_eq!(F::dot_fma(a.iter().zip(&b)), one);
    assert_eq!(F::dot_fma(a[..0].iter().zip(&b[..0])).kind, mpfr::ZERO_KIND);
    let a = [-one, one + eps];
    let b = [one, one - eps];
    // Separately rounded multiplication would lose this cancellation term.
    assert_eq!(F::dot_fma_chain(a.iter().zip(&b)), -(eps * eps));
    assert_eq!(F::dot_fma(a.iter().zip(&b)), -(eps * eps));
    let mut a: Vec<_> = (0..37)
        .map(|i| F::<N>::from_i32(i - 18).unwrap() / F::from_i32(7).unwrap())
        .collect();
    let b: Vec<_> = (0..37)
        .map(|i| F::<N>::from_i32(i % 11 - 5).unwrap() / F::from_i32(13).unwrap())
        .collect();
    let before = (a.clone(), b.clone());
    let expected = a.iter().zip(&b).fold(zero, |v, (&x, &y)| x.mul_add(y, v));
    let actual = F::dot_fma_chain(a.iter().zip(&b));
    assert_eq!(actual, expected);
    assert_eq!((a.clone(), b.clone()), before);
    a.fill(zero);
    assert_eq!(actual, expected);
    for (a, b) in [
        (vec![-zero, zero], vec![one, one]),
        (vec![F::infinity(), one], vec![one, one]),
        (vec![F::infinity(), F::neg_infinity()], vec![one, one]),
        (vec![F::nan(), one], vec![one, one]),
    ] {
        let expected = a.iter().zip(&b).fold(zero, |v, (&x, &y)| x.mul_add(y, v));
        let actual = F::dot_fma(a.iter().zip(&b));
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(actual, expected);
            assert_eq!(actual.kind, expected.kind);
        }
    }
}
#[test]
fn ordered_dot_fma_all_precisions() {
    ordered_dot_fma::<2>();
    ordered_dot_fma::<4>();
    ordered_dot_fma::<8>();
    ordered_dot_fma::<12>();
    ordered_dot_fma::<16>();
    ordered_dot_fma::<32>();
}

// The inline product must equal mpfr_mul bit for bit (nearest-even has one
// answer): random full mantissas, exponent spread, signs, ties and carries.
fn inline_mul_matches_mpfr<const N: usize>() {
    let mut s = 0x2545f4914f6cdd1du64 ^ N as u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let random = |next: &mut dyn FnMut() -> u64, bits: Option<u32>| {
        let mut limbs = [0u64; N];
        for l in limbs.iter_mut() {
            *l = next();
        }
        if let Some(bits) = bits {
            // Few leading bits: products then land on exact ties often.
            limbs = [0; N];
            limbs[N - 1] = (next() | 1 << 63) & !u64::MAX.checked_shr(bits).unwrap_or(0);
        }
        limbs[N - 1] |= 1 << 63;
        let e = (next() % 400) as i64 - 200;
        let kind = if next() & 1 == 0 {
            mpfr::REGULAR_KIND
        } else {
            -mpfr::REGULAR_KIND
        };
        MpFloat::<N> {
            limbs,
            kind,
            exponent: e as i32,
        }
    };
    let top = MpFloat::<N> {
        limbs: [u64::MAX; N],
        kind: mpfr::REGULAR_KIND,
        exponent: 0,
    };
    let mut cases = vec![(top, top)];
    for i in 0..20_000 {
        let bits = match i % 6 {
            0 => None,
            1 => Some(2),
            2 => Some(5),
            3 => Some(17),
            4 => Some(53),
            _ => Some(64),
        };
        let a = random(&mut next, None);
        let b = random(&mut next, bits);
        cases.push((a, b));
        cases.push((b, a));
    }
    for (a, b) in cases {
        let fast = a.mul_regular(&b).expect("regular operands in range");
        let reference = a.binary(b, mpfr::mul);
        assert_eq!(
            (fast.kind, fast.exponent, fast.limbs),
            (reference.kind, reference.exponent, reference.limbs),
            "N={N} {a:?} * {b:?}"
        );
    }
    // Specials and wide exponents defer to MPFR.
    let one = MpFloat::<N>::one();
    assert!(one.mul_regular(&MpFloat::<N>::zero()).is_none());
    let huge = MpFloat::<N> {
        exponent: (1 << 29) as i32,
        ..one
    };
    assert!(huge.mul_regular(&huge).is_none());
    assert_eq!((huge * huge).kind, (huge.binary(huge, mpfr::mul)).kind);
}

#[test]
fn inline_multiply_matches_mpfr_mul() {
    inline_mul_matches_mpfr::<1>();
    inline_mul_matches_mpfr::<2>();
    inline_mul_matches_mpfr::<3>();
    inline_mul_matches_mpfr::<4>();
    inline_mul_matches_mpfr::<8>();
    inline_mul_matches_mpfr::<12>();
    inline_mul_matches_mpfr::<16>();
}

// Inline add/sub must equal mpfr_add/mpfr_sub bit for bit.
fn inline_add_matches_mpfr<const N: usize>() {
    let mut s = 0x9e3779b97f4a7c15u64 ^ (N as u64 * 977);
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let p = (N * 64) as i64;
    let make = |next: &mut dyn FnMut() -> u64, e: i64, style: u64| {
        let mut limbs = [0u64; N];
        match style % 5 {
            0 | 1 => limbs.iter_mut().for_each(|l| *l = next()),
            2 => limbs[N - 1] = next() & !(u64::MAX >> 3), // few bits: ties
            3 => {}                                        // power of two
            _ => limbs = [u64::MAX; N],                    // all ones: carry-out
        }
        limbs[N - 1] |= 1 << 63;
        let kind = if next() & 1 == 0 {
            mpfr::REGULAR_KIND
        } else {
            -mpfr::REGULAR_KIND
        };
        MpFloat::<N> {
            limbs,
            kind,
            exponent: e as i32,
        }
    };
    let gaps = [
        0,
        1,
        2,
        3,
        63,
        64,
        65,
        p - 2,
        p - 1,
        p,
        p + 1,
        p + 2,
        p + 3,
        2 * p,
        1000,
    ];
    let mut cases = Vec::new();
    for _ in 0..3000 {
        for &g in &gaps {
            let e = (next() % 200) as i64 - 100;
            let style = next();
            let a = make(&mut next, e, style);
            let style = next();
            let b = make(&mut next, e - g, style);
            cases.push((a, b));
            cases.push((b, a));
        }
        // Near-total cancellation: b = -a perturbed in the last limb.
        let a = make(&mut next, 7, 0);
        let mut b = MpFloat::<N> { kind: -a.kind, ..a };
        b.limbs[0] ^= next() & 0xff;
        b.limbs[N - 1] |= 1 << 63;
        cases.push((a, b));
        cases.push((a, MpFloat::<N> { kind: -a.kind, ..a }));
    }
    for (a, b) in cases {
        for negate in [false, true] {
            let fast = a.add_regular(&b, negate).expect("in range");
            let reference = a.binary(b, if negate { mpfr::sub } else { mpfr::add });
            let norm = |v: MpFloat<N>| {
                if v.kind.abs() == mpfr::ZERO_KIND {
                    (0, 0, [0; N])
                } else {
                    (v.kind, v.exponent as i64, v.limbs)
                }
            };
            assert_eq!(
                norm(fast),
                norm(reference),
                "N={N} {a:?} {} {b:?}",
                if negate { '-' } else { '+' }
            );
            if fast.kind.abs() == mpfr::ZERO_KIND {
                assert_eq!(fast.kind, reference.kind, "zero sign");
            }
        }
    }
}

#[test]
fn inline_add_sub_matches_mpfr() {
    inline_add_matches_mpfr::<1>();
    inline_add_matches_mpfr::<2>();
    inline_add_matches_mpfr::<3>();
    inline_add_matches_mpfr::<4>();
    inline_add_matches_mpfr::<8>();
    inline_add_matches_mpfr::<12>();
    inline_add_matches_mpfr::<16>();
}

// Timing only (cargo test --release -- --ignored --nocapture): inline vs
// MPFR per width, to keep each fast path only where it wins.
fn time_ops<const N: usize>() {
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let vals: Vec<MpFloat<N>> = (0..4096)
        .map(|_| {
            let mut limbs = [0u64; N];
            limbs.iter_mut().for_each(|l| *l = next());
            limbs[N - 1] |= 1 << 63;
            let kind = if next() & 1 == 0 {
                mpfr::REGULAR_KIND
            } else {
                -mpfr::REGULAR_KIND
            };
            MpFloat::<N> {
                limbs,
                kind,
                exponent: ((next() % 9) as i64 - 4) as i32,
            }
        })
        .collect();
    let reps = 200;
    let time = |f: &dyn Fn(&MpFloat<N>, &MpFloat<N>) -> MpFloat<N>| {
        let t = std::time::Instant::now();
        let mut acc = 0i64;
        for _ in 0..reps {
            for w in vals.windows(2) {
                let r = std::hint::black_box(f(
                    std::hint::black_box(&w[0]),
                    std::hint::black_box(&w[1]),
                ));
                acc = acc.wrapping_add(r.exponent as i64 ^ r.limbs[0] as i64);
            }
        }
        (
            t.elapsed().as_nanos() as f64 / (reps * (vals.len() - 1)) as f64,
            acc,
        )
    };
    let scalars: Vec<MpFloat<N>> = vals
        .iter()
        .map(|v| {
            let mut limbs = [0u64; N];
            limbs[N - 1] = v.limbs[N - 1] | 1; // non-power-of-2 single-limb (like f64/u64)
            MpFloat::<N> {
                limbs,
                kind: v.kind,
                exponent: v.exponent,
            }
        })
        .collect();
    let time_s1 = |f: &dyn Fn(&MpFloat<N>, &MpFloat<N>) -> MpFloat<N>| {
        let t = std::time::Instant::now();
        let mut acc = 0i64;
        for _ in 0..reps {
            for (a, b) in vals.iter().zip(scalars.iter()) {
                let r = std::hint::black_box(f(std::hint::black_box(a), std::hint::black_box(b)));
                acc = acc.wrapping_add(r.exponent as i64 ^ r.limbs[0] as i64);
            }
        }
        (
            t.elapsed().as_nanos() as f64 / (reps * vals.len()) as f64,
            acc,
        )
    };
    let (mi, _) = time(&|a, b| a.mul_regular(b).unwrap_or(*a));
    let (m1, _) = time_s1(&|a, b| a.mul_regular(b).unwrap_or(*a));
    let (mm, _) = time(&|a, b| a.binary(*b, mpfr::mul));
    let (ai, _) = time(&|a, b| a.add_regular(b, false).unwrap_or(*a));
    let (am, _) = time(&|a, b| a.binary(*b, mpfr::add));
    let (di, _) = time(&|a, b| a.div_regular(b).unwrap_or(*a));
    let (dm, _) = time(&|a, b| a.binary(*b, mpfr::div));
    let (si, _) = time(&|a, _| a.abs().sqrt_regular().unwrap_or(*a));
    let (sm, _) = time(&|a, _| a.abs().unary(mpfr::sqrt));
    println!("N={N:2}: mul {mi:5.1}/{mm:5.1} (nx1 {m1:4.1}) | add {ai:5.1}/{am:5.1} | div {di:5.1}/{dm:5.1} | sqrt {si:5.1}/{sm:5.1} ns");
}

#[test]
#[ignore]
fn time_inline_vs_mpfr() {
    time_ops::<2>();
    time_ops::<4>();
    time_ops::<8>();
    time_ops::<12>();
    time_ops::<16>();
    time_ops::<19>();
    time_ops::<32>();
}

fn time_fmma<const N: usize>() {
    let mut s = 0xabcdef12345u64 ^ N as u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let vals: Vec<MpFloat<N>> = (0..4096)
        .map(|_| {
            let mut limbs = [0u64; N];
            limbs.iter_mut().for_each(|l| *l = next());
            limbs[N - 1] |= 1 << 63;
            let kind = if next() & 1 == 0 {
                mpfr::REGULAR_KIND
            } else {
                -mpfr::REGULAR_KIND
            };
            MpFloat::<N> {
                limbs,
                kind,
                exponent: ((next() % 9) as i64 - 4) as i32,
            }
        })
        .collect();
    let reps = 100;
    let t = std::time::Instant::now();
    let mut acc = 0i64;
    for _ in 0..reps {
        for w in vals.windows(4) {
            let r = std::hint::black_box(MpFloat::<N>::dot_fma2(&w[0], &w[1], &w[2], &w[3]));
            acc ^= r.limbs[0] as i64;
        }
    }
    let a = t.elapsed().as_nanos() as f64 / (reps * 4093) as f64;
    let t = std::time::Instant::now();
    for _ in 0..reps {
        for w in vals.windows(4) {
            let r = std::hint::black_box(MpFloat::<N>::dot_fma([(&w[0], &w[1]), (&w[2], &w[3])]));
            acc ^= r.limbs[0] as i64;
        }
    }
    let b = t.elapsed().as_nanos() as f64 / (reps * 4093) as f64;
    for w in vals.windows(4).take(2000) {
        assert_eq!(
            MpFloat::<N>::dot_fma2(&w[0], &w[1], &w[2], &w[3]),
            MpFloat::<N>::dot_fma([(&w[0], &w[1]), (&w[2], &w[3])])
        );
    }
    println!("N={N:2}: fmma {a:6.1} ns, exact dot of 2 {b:6.1} ns ({acc})");
}

#[test]
#[ignore]
fn time_fmma_vs_exact_dot() {
    time_fmma::<4>();
    time_fmma::<8>();
    time_fmma::<12>();
}

// Narrow dot_fma2 (exact dot) must equal mpfr_fmma bit for bit.
fn narrow_fmma_matches_mpfr<const N: usize>() {
    let mut s = 0x51ed2701f3a4b5c7u64 ^ N as u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let value = |next: &mut dyn FnMut() -> u64| {
        let mut limbs = [0u64; N];
        limbs.iter_mut().for_each(|l| *l = next());
        limbs[N - 1] |= 1 << 63;
        let kind = if next() & 1 == 0 {
            mpfr::REGULAR_KIND
        } else {
            -mpfr::REGULAR_KIND
        };
        let e = (next() % 300) as i64 - 150;
        MpFloat::<N> {
            limbs,
            kind,
            exponent: e as i32,
        }
    };
    for i in 0..20_000 {
        let (a, b, c) = (value(&mut next), value(&mut next), value(&mut next));
        // Every fourth case cancels the first product exactly.
        let d = if i % 4 == 0 {
            -(a * b) / c
        } else {
            value(&mut next)
        };
        let reference = {
            let (a, b, c, d) = (
                a.descriptor(),
                b.descriptor(),
                c.descriptor(),
                d.descriptor(),
            );
            MpFloat::<N>::output(|r| unsafe {
                mpfr::fmma(r, &a, &b, &c, &d, ROUND);
            })
        };
        let fast = MpFloat::<N>::dot_fma2(&a, &b, &c, &d);
        let norm = |v: MpFloat<N>| {
            if v.kind.abs() == mpfr::ZERO_KIND {
                (0, 0, [0; N])
            } else {
                (v.kind, v.exponent as i64, v.limbs)
            }
        };
        assert_eq!(norm(fast), norm(reference), "N={N} case {i}");
    }
}

#[test]
fn narrow_fmma_matches_mpfr_fmma() {
    narrow_fmma_matches_mpfr::<1>();
    narrow_fmma_matches_mpfr::<2>();
    narrow_fmma_matches_mpfr::<3>();
    narrow_fmma_matches_mpfr::<4>();
}

#[test]
fn mersenne31_matches_exact_rationals() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..2000 {
        let bits = next();
        let v = f64::from_bits(bits);
        if v.is_finite() {
            assert_eq!(
                v.mersenne31(),
                v.exact().and_then(|e| e.modulo_mersenne31()),
                "{v:e}"
            );
            let w = MpFloat::<4>::from_f64(v).unwrap() / MpFloat::<4>::from_f64(3.0).unwrap();
            if w.exact().is_some() {
                assert_eq!(
                    w.mersenne31(),
                    w.exact().and_then(|e| e.modulo_mersenne31()),
                    "{w}"
                );
            }
        }
    }
    assert_eq!(0.0f64.mersenne31(), Some(0));
    assert_eq!(f64::NAN.mersenne31(), None);
}

fn chunked_dot_matches<const N: usize>() {
    // Signs, cancellation, zeros and a wide exponent spread.
    let v: Vec<MpFloat<N>> = (0..997)
        .map(|i| {
            let x = MpFloat::<N>::from_f64(((i * 7919) % 1013) as f64 - 506.25).unwrap();
            let s = MpFloat::<N>::from_f64(2f64.powi((i % 41) as i32 * 9 - 180)).unwrap();
            if i % 13 == 0 {
                MpFloat::<N>::zero()
            } else {
                x * s / MpFloat::<N>::from_f64(3.0).unwrap()
            }
        })
        .collect();
    let w: Vec<MpFloat<N>> = v.iter().rev().cloned().collect();
    let serial = <MpFloat<N> as Scalar>::dot_slices(&v, &w);
    for chunks in [1, 2, 7, 64, 997, 5000] {
        let par_for = |n: usize, f: &(dyn Fn(usize) + Sync)| (0..n).rev().for_each(f);
        let chunked = <MpFloat<N> as Scalar>::dot_slices_chunked(&v, &w, chunks, &par_for);
        assert_eq!(
            chunked.to_string(),
            serial.to_string(),
            "N={N} chunks={chunks}"
        );
    }
}

#[test]
fn chunked_exact_dot_is_the_serial_value() {
    chunked_dot_matches::<4>();
    chunked_dot_matches::<16>();
}

fn output_dots_match<const N: usize>() {
    let value = |i: usize| {
        let x = MpFloat::<N>::from_f64(((i * 7919) % 1013) as f64 - 506.25).unwrap();
        let s = MpFloat::<N>::from_f64(2f64.powi((i % 41) as i32 * 9 - 180)).unwrap();
        if i % 13 == 0 {
            MpFloat::<N>::zero()
        } else {
            x * s / MpFloat::<N>::from_f64(3.0).unwrap()
        }
    };
    // Output k takes terms i ≡ k (mod 5); output 3 has a NaN, output 4 only
    // zero products and output 5 a spread handled by the exact MPFR path.
    let outputs = 6;
    let mut terms: Vec<(usize, MpFloat<N>, MpFloat<N>)> = (0..997)
        .map(|i| (i % 5, value(i), value(i * 3 + 1)))
        .map(|(k, a, b)| {
            if k == 4 {
                (k, MpFloat::<N>::zero(), b)
            } else {
                (k, a, b)
            }
        })
        .collect();
    terms[3 + 5 * 7].1 = MpFloat::<N>::nan();
    let huge = MpFloat::<N>::from_f64(2f64.powi(1000)).unwrap().powi(20);
    terms.push((5, huge, huge));
    terms.push((
        5,
        MpFloat::<N>::one(),
        MpFloat::<N>::from_f64(1e-300).unwrap(),
    ));
    let expected: Vec<MpFloat<N>> = (0..outputs)
        .map(|k| MpFloat::<N>::dot_fma(terms.iter().filter(|t| t.0 == k).map(|t| (&t.1, &t.2))))
        .collect();
    for chunks in [1, 2, 7, 64, 2000] {
        let size = terms.len().div_ceil(chunks);
        let part = |c: usize| {
            terms[(c * size).min(terms.len())..((c + 1) * size).min(terms.len())]
                .iter()
                .map(|t| (t.0, &t.1, &t.2))
        };
        let par_for = |n: usize, f: &(dyn Fn(usize) + Sync)| (0..n).rev().for_each(f);
        // Exponent-sum ranges of each output's finite nonzero terms: exact,
        // widened, too narrow for output 1 (a stale bound), and empty.
        let mut exact = vec![(i64::MAX, i64::MIN); outputs];
        for (k, a, b) in &terms {
            if let (Some(x), Some(y)) = (a.product_exponent(), b.product_exponent()) {
                exact[*k] = (exact[*k].0.min(x + y), exact[*k].1.max(x + y));
            }
        }
        let wide: Vec<_> = exact
            .iter()
            .map(|&(lo, hi)| (lo - 300, hi.saturating_add(200)))
            .collect();
        let mut stale = exact.clone();
        stale[1].1 -= 1;
        let empty = vec![(1, 0); outputs];
        for bounds in [None, Some(&exact), Some(&wide), Some(&stale), Some(&empty)] {
            let sums = <MpFloat<N> as Scalar>::dot_outputs_chunked(
                outputs,
                chunks,
                bounds.map(|b| b.as_slice()),
                &part,
                &par_for,
            );
            for (k, sum) in sums.iter().enumerate() {
                match k {
                    3 => assert!(sum.is_none(), "N={N} chunks={chunks} k={k}"),
                    _ => {
                        let sum = sum.unwrap();
                        assert_eq!(
                            sum.to_string(),
                            expected[k].to_string(),
                            "N={N} chunks={chunks} k={k} bounds={bounds:?}"
                        );
                        assert_eq!(sum.is_sign_negative(), expected[k].is_sign_negative());
                    }
                }
            }
        }
    }
}

#[test]
fn output_exact_dots_are_the_serial_values() {
    output_dots_match::<2>();
    output_dots_match::<4>();
    output_dots_match::<16>();
}

#[test]
fn chunked_exact_dot_rejects_incomplete_scheduler() {
    let values = [MpFloat::<2>::one(), MpFloat::<2>::from_f64(1e-100).unwrap()];
    for skipped_pass in 0..2 {
        let calls = std::cell::Cell::new(0);
        let par_for = |n: usize, f: &(dyn Fn(usize) + Sync)| {
            let pass = calls.replace(calls.get() + 1);
            for k in 0..n {
                if pass != skipped_pass || k == 0 {
                    f(k);
                }
            }
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            <MpFloat<2> as Scalar>::dot_slices_chunked(&values, &values, 2, &par_for)
        }));
        assert!(result.is_err(), "skipped pass {skipped_pass}");
    }
}

fn check_exact_fma<const N: usize>(spread: u64) {
    let mut s = 0x9e3779b97f4a7c15u64 ^ (N as u64 * 7919) ^ spread;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let vals: Vec<MpFloat<N>> = (0..1024)
        .map(|_| {
            let mut limbs = [0u64; N];
            limbs.iter_mut().for_each(|l| *l = next());
            limbs[N - 1] |= 1 << 63;
            if next() % 5 == 0 {
                // Short mantissas, so some sums cancel exactly.
                limbs[..N / 2].iter_mut().for_each(|l| *l = 0);
            }
            let kind = if next() & 1 == 0 {
                mpfr::REGULAR_KIND
            } else {
                -mpfr::REGULAR_KIND
            };
            MpFloat::<N> {
                limbs,
                kind,
                exponent: ((next() % (2 * spread + 1)) as i64 - spread as i64) as i32,
            }
        })
        .collect();
    let mpfr_fma = |a: &MpFloat<N>, b: &MpFloat<N>, c: &MpFloat<N>| {
        let (x, y, z) = (a.descriptor(), b.descriptor(), c.descriptor());
        MpFloat::<N>::output(|r| unsafe {
            mpfr::fma(r, &x, &y, &z, ROUND);
        })
    };
    let check = |a: &MpFloat<N>, b: &MpFloat<N>, c: &MpFloat<N>| {
        let got = a.mul_add(*b, *c);
        let want = mpfr_fma(a, b, c);
        // The sign of a zero is significant; its exponent and limbs are not.
        assert_eq!(got.kind, want.kind, "N={N} spread={spread}");
        if got.kind.abs() == mpfr::REGULAR_KIND {
            assert_eq!(
                (got.exponent, got.limbs),
                (want.exponent, want.limbs),
                "N={N} spread={spread}"
            );
        }
    };
    for w in vals.windows(3) {
        check(&w[0], &w[1], &w[2]);
        // The addend cancels the rounded product's leading bits (or all of
        // it), exercising the borrow, negation and exact-zero paths.
        let cancel = -(w[0] * w[1]);
        check(&w[0], &w[1], &cancel);
        let ulp = MpFloat::<N>::epsilon() * cancel.abs();
        check(&w[0], &w[1], &(cancel + ulp));
        check(&w[0], &w[1], &(cancel - ulp));
    }
}

#[test]
fn exact_fma_matches_mpfr_bitwise() {
    for spread in [4, 64, 600] {
        check_exact_fma::<4>(spread);
        check_exact_fma::<8>(spread);
        check_exact_fma::<12>(spread);
        check_exact_fma::<16>(spread);
    }
}

fn check_exact_div<const N: usize>(spread: u64) {
    let mut s = 0x2545f4914f6cdd1du64 ^ (N as u64 * 104729) ^ spread;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut vals: Vec<MpFloat<N>> = (0..1024)
        .map(|i| {
            let mut limbs = [0u64; N];
            limbs.iter_mut().for_each(|l| *l = next());
            limbs[N - 1] |= 1 << 63;
            if i % 7 == 0 {
                limbs[..N / 2].iter_mut().for_each(|l| *l = 0);
            }
            MpFloat::<N> {
                limbs,
                kind: if next() & 1 == 0 {
                    mpfr::REGULAR_KIND
                } else {
                    -mpfr::REGULAR_KIND
                },
                exponent: ((next() % (2 * spread + 1)) as i64 - spread as i64) as i32,
            }
        })
        .collect();
    // Powers of two and all-ones mantissas.
    let mut pow2 = vals[0];
    pow2.limbs = [0; N];
    pow2.limbs[N - 1] = 1 << 63;
    let mut ones = vals[1];
    ones.limbs = [u64::MAX; N];
    vals.extend([pow2, ones, -pow2, -ones]);
    let mdiv = |a: &MpFloat<N>, b: &MpFloat<N>| {
        let (x, y) = (a.descriptor(), b.descriptor());
        MpFloat::<N>::output(|r| unsafe {
            mpfr::div(r, &x, &y, ROUND);
        })
    };
    let check = |a: &MpFloat<N>, b: &MpFloat<N>| {
        let got = *a / *b;
        let want = mdiv(a, b);
        assert_eq!(
            (got.kind, got.exponent, got.limbs),
            (want.kind, want.exponent, want.limbs),
            "N={N} spread={spread}"
        );
    };
    let one = MpFloat::<N>::one();
    for v in &vals {
        let sq = v.sqr();
        let want_sq = v.binary(*v, mpfr::mul);
        assert_eq!(
            (sq.kind, sq.exponent, sq.limbs),
            (want_sq.kind, want_sq.exponent, want_sq.limbs),
            "square N={N} spread={spread}"
        );
        let got = v.recip();
        let want = mdiv(&one, v);
        assert_eq!(
            (got.kind, got.exponent, got.limbs),
            (want.kind, want.exponent, want.limbs),
            "recip N={N} spread={spread}"
        );
    }
    // Equal leading limbs force the saturating quotient digit. Exercise
    // carries and borrows across the entire low part for both signs.
    if N >= 3 {
        for hi in [1u64 << 63, u64::MAX] {
            for lo in [1, u64::MAX] {
                let mut a = one;
                a.limbs[N - 1] = hi;
                a.limbs[N - 2] = lo;
                let mut b = a;
                b.limbs[..N - 2].fill(u64::MAX);
                check(&a, &b);
                check(&b, &a);
                check(&(-a), &b);
                check(&a, &(-b));
            }
        }
    }
    for v in [
        MpFloat::<N>::zero(),
        -MpFloat::<N>::zero(),
        MpFloat::<N>::infinity(),
        -MpFloat::<N>::infinity(),
    ] {
        let got = v.sqr();
        let want = v.binary(v, mpfr::mul);
        assert_eq!(
            (got.kind, got.exponent, got.limbs),
            (want.kind, want.exponent, want.limbs)
        );
    }
    assert!(MpFloat::<N>::nan().sqr().is_nan());
    for w in vals.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        check(a, b);
        check(a, a);
        // Exact quotients.
        check(&(*a * *b), b);
        // Mantissas one unit apart: the remainder's top limbs equal the
        // divisor's (GMP's q = β − 1 step) and qh = 1 with a tiny excess.
        for delta in [u64::MAX, 1] {
            let mut c = *b;
            let (v, o) = c.limbs[0].overflowing_add(delta);
            // Adding β − 1 subtracts one unit when it carries out.
            if o == (delta == u64::MAX) {
                c.limbs[0] = v;
                check(&c, b);
                check(b, &c);
            }
        }
    }
}

#[test]
fn exact_div_matches_mpfr_bitwise() {
    for spread in [4, 600] {
        check_exact_div::<1>(spread);
        check_exact_div::<2>(spread);
        check_exact_div::<3>(spread);
        check_exact_div::<4>(spread);
        // The shorter generic ADX loop and its longest odd width.
        check_exact_div::<5>(spread);
        check_exact_div::<8>(spread);
        check_exact_div::<12>(spread);
        check_exact_div::<15>(spread);
        check_exact_div::<16>(spread);
    }
}

#[test]
fn dot_fma2_underflow_and_bit_conversions() {
    fn check<const N: usize>() {
        let z = MpFloat::<N>::zero();
        let m = -MpFloat::<N>::min_positive_value();
        let r1 = MpFloat::<N>::dot_fma2(&z, &z, &m, &m);
        let r2 = MpFloat::<N>::dot_fma2(&m, &m, &z, &z);
        assert!(r1.is_zero() && !r1.is_sign_negative(), "N={N} r1={r1:?}");
        assert!(r2.is_zero() && !r2.is_sign_negative(), "N={N} r2={r2:?}");
        // Bit-level from_f64 / to_f64 / scale_pow2 / epsilon consistency
        for v in [
            0.0,
            -0.0,
            1.0,
            -1.0,
            std::f64::consts::PI,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(1),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let x = MpFloat::<N>::from_f64(v).unwrap();
            let back = x.to_f64().unwrap();
            assert_eq!(back.to_bits(), v.to_bits(), "N={N} v={v:e}");
        }
        assert!(MpFloat::<N>::from_f64(f64::NAN).unwrap().is_nan());
        let a = MpFloat::<N>::from_f64(1.375).unwrap();
        assert_eq!(a.scale_pow2(5), a * MpFloat::<N>::from_u64(32).unwrap());
        assert_eq!(a.scale_pow2(-3), a / MpFloat::<N>::from_u64(8).unwrap());
        assert_eq!(
            MpFloat::<N>::from_i64(i64::MIN).unwrap().to_i64(),
            Some(i64::MIN)
        );
    }
    check::<2>();
    check::<4>();
    check::<8>();
    check::<12>();
}

#[test]
fn external_exponents_do_not_wrap() {
    type F = MpFloat<2>;
    let exponent = i64::from(i32::MAX) + 1;
    let one = F::one();
    let (kind, ordinary, limbs) = one.exact_encode();
    let limbs = *limbs;
    assert_eq!(F::try_exact_decode(kind, ordinary, limbs), Some(F::one()));
    assert!(F::try_exact_decode(kind, exponent, limbs).is_none());
    assert!(F::try_exact_decode(kind, -exponent - 1, limbs).is_none());

    // Temporary exponent settings are thread local in the solver build.
    if unsafe { mpfr::buildopt_tls_p() == 0 || (mpfr::get_emax_max() as i64) < exponent } {
        return;
    }
    let mut value = Temp::new(F::PRECISION_BITS);
    let (imported, parsed) = unsafe {
        let old = mpfr::get_emax();
        assert_eq!(mpfr::set_emax(exponent as _), 0);
        mpfr::set_ui_2exp(&mut value.0, 1, (exponent - 1) as _, ROUND);
        let imported = F::try_from_mpfr_descriptor(&value.0);
        let parsed = F::parse_radix("1@2147483647", 2);
        mpfr::set_emax(old);
        (imported, parsed)
    };
    assert_eq!(unsafe { mpfr::custom_get_exp(&value.0) } as i64, exponent);
    assert!(imported.is_none());
    assert!(parsed.is_err());
}

#[test]
fn exact_sqrt_matches_mpfr_bitwise() {
    fn check_n<const N: usize>() {
        let mut s = 0x736f_6d65_7073_6575u64 ^ (N as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let check = |x: MpFloat<N>| {
            let got = if N <= 8 || N == 12 || N == 16 {
                x.sqrt_regular().expect("regular positive sqrt")
            } else {
                x.sqrt()
            };
            let want = x.unary(mpfr::sqrt);
            assert_eq!(got.exact_encode(), want.exact_encode(), "N={N} x={x:?}");
        };
        // Edge mantissas: min (1<<63), max (all u64::MAX), near powers of 2, even/odd exponents.
        for exp in [-601i32, -600, -3, -2, -1, 0, 1, 2, 3, 600, 601] {
            let mut lo = [0u64; N];
            lo[N - 1] = 1 << 63;
            check(MpFloat {
                limbs: lo,
                kind: mpfr::REGULAR_KIND,
                exponent: exp,
            });
            let mut lo1 = lo;
            lo1[0] |= 1;
            check(MpFloat {
                limbs: lo1,
                kind: mpfr::REGULAR_KIND,
                exponent: exp,
            });
            let hi = [u64::MAX; N];
            check(MpFloat {
                limbs: hi,
                kind: mpfr::REGULAR_KIND,
                exponent: exp,
            });
            let mut hi1 = hi;
            hi1[0] -= 1;
            check(MpFloat {
                limbs: hi1,
                kind: mpfr::REGULAR_KIND,
                exponent: exp,
            });
        }
        // Random values + exact squares (y * y) + adjacent ULPs.
        for _ in 0..400 {
            let mut limbs = [0u64; N];
            for l in &mut limbs {
                *l = next();
            }
            limbs[N - 1] |= 1 << 63;
            let exp = ((next() % 1201) as i32) - 600;
            let x = MpFloat {
                limbs,
                kind: mpfr::REGULAR_KIND,
                exponent: exp,
            };
            check(x);
            // Exact square and ±1 ULP neighbors (stresses exact boundary R = 0 and R = 2S).
            let sq = x * x;
            if sq.kind == mpfr::REGULAR_KIND {
                check(sq);
                let mut up = sq;
                let (v, c) = up.limbs[0].overflowing_add(1);
                if !c {
                    up.limbs[0] = v;
                    check(up);
                }
                let mut dn = sq;
                let (v, b) = dn.limbs[0].overflowing_sub(1);
                if !b {
                    dn.limbs[0] = v;
                    check(dn);
                }
            }
        }
        // Non-positive / special values delegate cleanly to MPFR.
        assert!(MpFloat::<N>::zero().sqrt().is_zero());
        assert!((-MpFloat::<N>::one()).sqrt().is_nan());
        assert!(MpFloat::<N>::infinity().sqrt().is_infinite());
    }
    check_n::<1>();
    check_n::<2>();
    check_n::<3>();
    check_n::<4>();
    check_n::<8>();
    check_n::<12>();
    check_n::<16>();
    check_n::<32>();
}

#[test]
fn exact_fma_edge_cases_match_mpfr_bitwise() {
    fn check_n<const N: usize>() {
        let p = (64 * N) as i32;
        let mpfr_fma = |a: &MpFloat<N>, b: &MpFloat<N>, c: &MpFloat<N>| {
            let (x, y, z) = (a.descriptor(), b.descriptor(), c.descriptor());
            MpFloat::<N>::output(|r| unsafe {
                mpfr::fma(r, &x, &y, &z, ROUND);
            })
        };
        let check = |a: &MpFloat<N>, b: &MpFloat<N>, c: &MpFloat<N>| {
            let got = a.mul_add(*b, *c);
            let want = mpfr_fma(a, b, c);
            assert_eq!(got.kind, want.kind, "N={N} kind mismatch");
            if got.kind.abs() == mpfr::REGULAR_KIND {
                assert_eq!(
                    (got.exponent, got.limbs),
                    (want.exponent, want.limbs),
                    "N={N} value mismatch"
                );
            }
        };
        let mut pow2 = MpFloat::<N> {
            limbs: [0; N],
            kind: mpfr::REGULAR_KIND,
            exponent: 0,
        };
        pow2.limbs[N - 1] = 1 << 63;
        let ones = MpFloat::<N> {
            limbs: [u64::MAX; N],
            kind: mpfr::REGULAR_KIND,
            exponent: 0,
        };
        let mut half_ulp = MpFloat::<N> {
            limbs: [0; N],
            kind: mpfr::REGULAR_KIND,
            exponent: 0,
        };
        half_ulp.limbs[N - 1] = (1 << 63) | (1 << 62);
        let pzero = MpFloat::<N>::zero();
        let nzero = -pzero;
        let special = [pzero, nzero, pow2, -pow2, ones, -ones, half_ulp, -half_ulp];
        // Exhaustive zero/sign combinations.
        for a in &special {
            for b in &special {
                for c in &[pzero, nzero, pow2, -pow2] {
                    check(a, b, c);
                }
            }
        }
        // Boundary exponent gaps d = ep - c.exp across all regimes.
        let mut d_list = vec![
            -(p + 3),
            -(p + 2),
            -(p + 1),
            -p,
            -(p - 1),
            -129,
            -128,
            -127,
            -65,
            -64,
            -63,
            -2,
            -1,
            0,
            1,
            63,
            64,
            p - 1,
            p,
            p + 1,
            p + 2,
            p + 64,
            p + 127,
            p + 128,
            2 * p - 1,
            2 * p,
            2 * p + 1,
            2 * p + 64,
        ];
        d_list.sort_unstable();
        d_list.dedup();
        let mantissas = [pow2, -pow2, ones, -ones, half_ulp, -half_ulp];
        for &d in &d_list {
            for a in &mantissas {
                for b in &mantissas {
                    for base_c in &mantissas {
                        let mut c = *base_c;
                        c.exponent = a.exponent + b.exponent - d;
                        check(a, b, &c);
                    }
                }
            }
        }
    }
    check_n::<1>();
    check_n::<2>();
    check_n::<3>();
    check_n::<4>();
    check_n::<8>();
    check_n::<12>();
    check_n::<16>();
}

#[test]
#[ignore]
fn bench_fma_regimes() {
    fn run<const N: usize>() {
        let p = (64 * N) as i32;
        let mut s = 0x123456789abcdef0u64 ^ (N as u64 * 1009);
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let make = |next: &mut dyn FnMut() -> u64, exp: i32| {
            let mut limbs = [0u64; N];
            for l in &mut limbs {
                *l = next();
            }
            limbs[N - 1] |= 1 << 63;
            MpFloat::<N> {
                limbs,
                kind: if next() & 1 == 0 {
                    mpfr::REGULAR_KIND
                } else {
                    -mpfr::REGULAR_KIND
                },
                exponent: exp,
            }
        };
        let n = 1024;
        let xs: Vec<MpFloat<N>> = (0..n).map(|_| make(&mut next, 0)).collect();
        let ys: Vec<MpFloat<N>> = (0..n).map(|_| make(&mut next, 0)).collect();
        let reps = 200;
        let bench = |zs: &[MpFloat<N>]| -> f64 {
            let t = std::time::Instant::now();
            let mut acc = 0u64;
            for _ in 0..reps {
                for i in 0..n {
                    let r = std::hint::black_box(xs[i].mul_add(ys[i], zs[i]));
                    acc ^= r.limbs[0];
                }
            }
            std::hint::black_box(acc);
            t.elapsed().as_nanos() as f64 / (reps * n) as f64
        };
        let z_zero = vec![MpFloat::<N>::zero(); n];
        let z_bdom: Vec<_> = (0..n).map(|_| make(&mut next, 200)).collect(); // d = -200
        let z_bdom96: Vec<_> = (0..n).map(|_| make(&mut next, 96)).collect(); // d = -96
        let z_mid: Vec<_> = (0..n).map(|_| make(&mut next, 0)).collect(); // d = 0
        let z_pdom1: Vec<_> = (0..n).map(|_| make(&mut next, -(p + 64))).collect(); // d = p + 64
        let z_pdom2: Vec<_> = (0..n).map(|_| make(&mut next, -(2 * p + 64))).collect(); // d = 2p + 64
        println!(
            "N={N:2}: b=0 {:5.1} | d=-200 {:5.1} | d=-96 {:5.1} | d=0 {:5.1} | d=p+64 {:5.1} | d=2p+64 {:5.1} ns",
            bench(&z_zero),
            bench(&z_bdom),
            bench(&z_bdom96),
            bench(&z_mid),
            bench(&z_pdom1),
            bench(&z_pdom2),
        );
    }
    run::<4>();
    run::<8>();
    run::<12>();
    run::<16>();
}

#[test]
fn exact_zero_ops_match_mpfr_bitwise() {
    fn check_n<const N: usize>() {
        let pzero = MpFloat::<N>::zero();
        let nzero = -pzero;
        let pos = MpFloat::<N>::from_f64(3.25).unwrap();
        let neg = -pos;
        let pinf = MpFloat::<N>::infinity();
        let ninf = -pinf;
        let nan = MpFloat::<N>::nan();
        let vals = [pzero, nzero, pos, neg, pinf, ninf, nan];
        let cmp = |got: MpFloat<N>, want: MpFloat<N>, op: &str| {
            assert_eq!(got.kind, want.kind, "N={N} op={op} kind mismatch");
            if got.kind.abs() == mpfr::REGULAR_KIND {
                assert_eq!(
                    (got.exponent, got.limbs),
                    (want.exponent, want.limbs),
                    "N={N} op={op} value mismatch"
                );
            }
        };
        for a in &vals {
            for b in &vals {
                let (x, y) = (a.descriptor(), b.descriptor());
                let w_add = MpFloat::<N>::output(|r| unsafe {
                    mpfr::add(r, &x, &y, ROUND);
                });
                let w_sub = MpFloat::<N>::output(|r| unsafe {
                    mpfr::sub(r, &x, &y, ROUND);
                });
                let w_mul = MpFloat::<N>::output(|r| unsafe {
                    mpfr::mul(r, &x, &y, ROUND);
                });
                let w_div = MpFloat::<N>::output(|r| unsafe {
                    mpfr::div(r, &x, &y, ROUND);
                });
                cmp(*a + *b, w_add, "add");
                cmp(*a - *b, w_sub, "sub");
                cmp(*a * *b, w_mul, "mul");
                cmp(*a / *b, w_div, "div");
            }
        }
    }
    check_n::<1>();
    check_n::<2>();
    check_n::<4>();
    check_n::<8>();
    check_n::<16>();
    check_n::<32>();
}

#[test]
#[ignore]
fn bench_zero_ops() {
    fn run<const N: usize>() {
        let n = 1024;
        let reps = 200;
        let z = vec![MpFloat::<N>::zero(); n];
        let x: Vec<MpFloat<N>> = (0..n)
            .map(|i| MpFloat::<N>::from_f64((i as f64 + 1.5) * 0.37).unwrap())
            .collect();
        let bench = |f: &dyn Fn(usize) -> MpFloat<N>| -> f64 {
            let t = std::time::Instant::now();
            let mut acc = 0u64;
            for _ in 0..reps {
                for i in 0..n {
                    let r = std::hint::black_box(f(i));
                    acc ^= r.limbs[0];
                }
            }
            std::hint::black_box(acc);
            t.elapsed().as_nanos() as f64 / (reps * n) as f64
        };
        let add0 = bench(&|i| std::hint::black_box(x[i]) + std::hint::black_box(z[i]));
        let sub0 = bench(&|i| std::hint::black_box(z[i]) - std::hint::black_box(x[i]));
        let mul0 = bench(&|i| std::hint::black_box(x[i]) * std::hint::black_box(z[i]));
        let div0 = bench(&|i| std::hint::black_box(z[i]) / std::hint::black_box(x[i]));
        println!("N={N:2}: x+0 {add0:5.1} | 0-x {sub0:5.1} | x*0 {mul0:5.1} | 0/x {div0:5.1} ns");
    }
    run::<4>();
    run::<8>();
    run::<16>();
    run::<32>();
}

#[test]
fn sqr_and_karatsuba_mul8_edge_cases_match_mpfr_bitwise() {
    fn check_n<const N: usize>() {
        let mut s = 0x9e3779b97f4a7c15u64 ^ N as u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut patterns: Vec<[u64; N]> = vec![
            [u64::MAX; N],
            {
                let mut a = [0u64; N];
                a[N - 1] = 1 << 63;
                a
            },
            {
                let mut a = [u64::MAX; N];
                a[0] = u64::MAX - 1;
                a
            },
            {
                let mut a = [0u64; N];
                for i in 0..N {
                    a[i] = if i % 2 == 0 { u64::MAX } else { 0 };
                }
                a[N - 1] |= 1 << 63;
                a
            },
            {
                let mut a = [0u64; N];
                for i in 0..N {
                    a[i] = if i < N / 2 { u64::MAX } else { 0 };
                }
                a[N - 1] |= 1 << 63;
                a
            },
            {
                let mut a = [0u64; N];
                for i in 0..N {
                    a[i] = if i >= N / 2 { u64::MAX } else { 0 };
                }
                a
            },
        ];
        for _ in 0..2000 {
            let mut a = [0u64; N];
            for l in &mut a {
                *l = next();
            }
            a[N - 1] |= 1 << 63;
            patterns.push(a);
        }

        // Verify exact limb-level squaring against schoolbook/mul_limbs.
        for a in &patterns {
            let mut sq = vec![0u64; 2 * N];
            let mut mul = vec![0u64; 2 * N];
            exactdot::sqr_limbs::<N>(a, &mut sq);
            exactdot::mul_limbs::<N>(a, a, &mut mul);
            assert_eq!(sq, mul, "sqr_limbs mismatch for N={N}");
        }

        // Verify &x * &x (ptr::eq fast path) and &x * &y against MPFR bitwise.
        let to_mp = |limbs: [u64; N], neg: bool, exp: i32| MpFloat::<N> {
            limbs,
            kind: if neg {
                -mpfr::REGULAR_KIND
            } else {
                mpfr::REGULAR_KIND
            },
            exponent: exp,
        };
        let mpfr_mul = |a: &MpFloat<N>, b: &MpFloat<N>| {
            let (da, db) = (a.descriptor(), b.descriptor());
            MpFloat::<N>::output(|r| unsafe {
                mpfr::mul(r, &da, &db, ROUND);
            })
        };
        for (i, &la) in patterns.iter().enumerate() {
            let x = to_mp(la, i % 2 == 1, ((i as i32 % 41) - 20) * 7);
            let got_sq = x.mul_regular(&x).unwrap();
            let ref_sq = mpfr_mul(&x, &x);
            assert_eq!(got_sq.limbs, ref_sq.limbs, "self-mul limbs mismatch N={N}");
            assert_eq!(got_sq.kind, ref_sq.kind, "self-mul kind mismatch N={N}");
            assert_eq!(
                got_sq.exponent, ref_sq.exponent,
                "self-mul exp mismatch N={N}"
            );

            let lb = patterns[(i * 7 + 3) % patterns.len()];
            let y = to_mp(lb, (i / 2) % 2 == 1, ((i as i32 % 37) - 18) * 5);
            let got_mul = x.mul_regular(&y).unwrap();
            let ref_mul = mpfr_mul(&x, &y);
            assert_eq!(got_mul.limbs, ref_mul.limbs, "mul limbs mismatch N={N}");
            assert_eq!(got_mul.kind, ref_mul.kind, "mul kind mismatch N={N}");
            assert_eq!(got_mul.exponent, ref_mul.exponent, "mul exp mismatch N={N}");
        }
    }
    check_n::<4>();
    check_n::<8>();
}
