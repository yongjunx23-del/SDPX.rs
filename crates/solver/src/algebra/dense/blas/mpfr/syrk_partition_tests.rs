use super::*;

fn leaves(n: usize, begin: usize, end: usize, lanes: usize, upper: bool) -> Vec<(usize, usize)> {
    if lanes == 1 {
        return vec![(begin, end)];
    }
    let cut = syrk_cut(n, begin, end, lanes, upper);
    let left = lanes / 2;
    assert!((begin + left..=end - (lanes - left)).contains(&cut));
    // Check the selected boundary against the actual touched-entry sum,
    // independently of the prefix formula and binary search.
    let weight = |a: usize, b: usize| {
        (a..b)
            .map(|j| if upper { j + 1 } else { n - j })
            .sum::<usize>()
    };
    let error = |at: usize| (weight(begin, at) * lanes).abs_diff(weight(begin, end) * left);
    assert_eq!(
        error(cut),
        (begin + left..=end - (lanes - left))
            .map(error)
            .min()
            .unwrap()
    );
    let mut out = leaves(n, begin, cut, left, upper);
    out.extend(leaves(n, cut, end, lanes - left, upper));
    out
}
#[test]
fn triangular_partitions_preserve_budget_and_balance() {
    for n in 1usize..=65 {
        for upper in [false, true] {
            for lanes in 1..=n.min(16) {
                let spans = leaves(n, 0, n, lanes, upper);
                assert_eq!(spans.len(), lanes);
                assert_eq!(spans[0].0, 0);
                assert_eq!(spans.last().unwrap().1, n);
                assert!(spans.iter().all(|&(a, b)| a < b));
                assert!(spans.windows(2).all(|w| w[0].1 == w[1].0));
            }
            // Representative eight-task triangle: equal columns have a
            // heaviest lane of 69 entries; weighted splits cap it at 45.
            if n == 24 {
                let spans = leaves(n, 0, n, 8, upper);
                let heaviest = spans
                    .iter()
                    .map(|&(a, b)| {
                        (a..b)
                            .map(|j| if upper { j + 1 } else { n - j })
                            .sum::<usize>()
                    })
                    .max()
                    .unwrap();
                assert!(heaviest <= 45);
            }
        }
    }
}

#[test]
fn scaled_upper_gram_matches_rounded_dots() {
    use num_traits::FromPrimitive;
    type T = F<8>;
    let (n, k) = (65, 68);
    let elem = |i: i32| T::from_i32(i).unwrap();
    let a: Vec<_> = (0..n * k)
        .map(|i| elem((i % 31) as i32 - 17) / elem((i % 11) as i32 + 3))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let sentinel = elem(43);
    assert!(residue_product_profitable::<8>(n, n, k));
    for (packed, alpha) in [(true, -T::one()), (false, elem(2) / elem(7))] {
        let len = if packed { n * (n + 1) / 2 } else { n * n };
        let mut c = vec![sentinel; len];
        syrk(
            b'U',
            b'T',
            n as i32,
            k as i32,
            alpha,
            &a,
            k as i32,
            T::zero(),
            &mut c,
            n as i32,
            Some((&pool, 13)),
        );
        for j in 0..n {
            let offset = if packed { j * (j + 1) / 2 } else { j * n };
            for i in 0..=j {
                let dot = T::dot_slices(&a[i * k..(i + 1) * k], &a[j * k..(j + 1) * k]);
                assert_eq!(c[offset + i], alpha * dot);
            }
            if !packed {
                assert!(c[offset + j + 1..offset + n].iter().all(|x| *x == sentinel));
            }
        }
    }
}
