use super::*;
use num_traits::{FromPrimitive, ToPrimitive, Zero};

#[test]
fn sparse_orthant_order_and_short_schur_products() {
    use crate::solver::cones::{CompositeCone, SupportedConeT};
    use num_traits::One;
    type F = sdpx_arithmetic::Bits256;
    let (n, m) = (64, 256);
    let cones = CompositeCone::new(&[SupportedConeT::NonnegativeConeT(m)]);
    let settings = CoreSettings::<F>::default();
    let signs: Vec<i8> = (0..n + m).map(|i| if i < n { 1 } else { -1 }).collect();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut expected = vec![F::zero(); n * n];
    for j in 0..n {
        expected[j * n + j] = F::one();
    }
    for r in 0..m {
        // Two copies of every edge of a width-two cyclic band.
        let pair = [r / 4, (r / 4 + 1 + (r / 2) % 2) % n];
        for i in pair {
            rows.push(r);
            cols.push(i);
            for j in pair {
                expected[i + j * n] += F::one();
            }
        }
    }
    let a = CscMatrix::new_from_triplets(m, n, rows.clone(), cols.clone(), vec![F::one(); 2 * m]);
    let mut ii: Vec<_> = (0..n + m).collect();
    let mut jj = ii.clone();
    ii.extend(cols);
    jj.extend(rows.iter().map(|&r| n + r));
    let mut values: Vec<_> = signs.iter().map(|&s| F::from_i8(s).unwrap()).collect();
    values.resize(ii.len(), F::one());
    let k = CscMatrix::new_from_triplets(n + m, n + m, ii, jj, values);
    let amd = std::cell::OnceCell::new();
    assert!(ArrowLDLSolver::try_local_cones(&k, &signs, &a, &cones, &settings, &amd).is_none());
    assert!(amd.get().unwrap().0[..m].iter().all(|&i| i >= n));

    // Exercise the local route independently. Its Schur is I + AᵀA.
    let mut solver = ArrowLDLSolver::from_groups(
        &k,
        signs,
        &settings,
        (n..n + m).map(|i| vec![i]).collect(),
        (0..n).collect(),
        true,
    );
    let mut regularized = 0;
    for leaf in &mut solver.leaves {
        // A singleton keeps its raw coupling row in Y and has no B rows.
        leaf.refactor(None, &mut regularized, false, false, None, None)
            .unwrap();
        assert!(leaf.b.is_empty());
        assert_eq!(leaf.y, [F::one(); 2]);
        assert_eq!(leaf.factor.dinv[0], -F::one());
    }
    assert_eq!(regularized, 0);
    solver.assemble_local_schur();
    assert_eq!(solver.tf.l, expected);
    solver.pool = Some(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    ));
    solver.assemble_local_schur();
    assert_eq!(solver.tf.l, expected);
}

#[test]
fn blocked_sweeps_match_serial_sweeps() {
    type T = sdpx_arithmetic::Bits256;
    let n = 200;
    let mut a = vec![T::zero(); n * n];
    for j in 0..n {
        for i in 0..n {
            let v = 1.0 / (1.0 + (i as f64 - j as f64).abs()) + if i == j { n as f64 } else { 0.0 };
            a[i + j * n] = T::from_f64(v).unwrap();
        }
    }
    for back in [LEAF_BLOCK, FORWARD_BLOCK] {
        let mut leaf = DenseLeaf::<T>::new(n, back);
        let mut count = 0;
        leaf.factor_signed(&a, &[1], None, &mut count, false)
            .unwrap();
        let rhs: Vec<T> = (0..n)
            .map(|i| T::from_f64((i % 7) as f64 - 3.0).unwrap())
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        // Forward: bitwise identical.
        let (mut s, mut b) = (rhs.clone(), rhs.clone());
        leaf.forward(&mut s);
        pool.install(|| leaf.forward_blocked(&mut b, 1, LEAF_BLOCK));
        assert_eq!(s, b);
        let pair: Vec<T> = rhs.iter().flat_map(|&v| [v, -v]).collect();
        let (mut s2, mut b2) = (pair.clone(), pair.clone());
        leaf.forward_many(&mut s2, 2);
        pool.install(|| leaf.forward_blocked(&mut b2, 2, LEAF_BLOCK));
        assert_eq!(s2, b2);
        // Backward: the shared block order, bitwise identical, and equal to
        // the batched sweep column by column.
        let (mut s, mut b) = (rhs.clone(), rhs.clone());
        leaf.backward(&mut s);
        pool.install(|| leaf.backward_blocked(&mut b, 1));
        assert_eq!(s, b);
        let mut many = pair.clone();
        leaf.backward_many(&mut many, 2);
        for (i, &v) in s.iter().enumerate() {
            assert_eq!(many[2 * i], v);
            assert_eq!(many[2 * i + 1], -v);
        }
        let mut blocked = pair.clone();
        pool.install(|| leaf.backward_blocked(&mut blocked, 2));
        assert_eq!(many, blocked);
    }
}
use sdpx_arithmetic::MpFloat;

// The pooled solve keeps the serial forward order and reorders only the
// backward sums by row block: equal to working precision.
fn pooled_solve_parity<T: FloatT>() {
    let n = 300;
    let mut leaf = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    for j in 0..n {
        for i in j + 1..n {
            leaf.l[i + j * n] =
                T::from_usize((i * 7 + j * 13) % 17 + 1).unwrap() / T::from_usize(97).unwrap();
        }
        leaf.dinv[j] = T::from_usize(j % 5 + 2).unwrap().recip();
    }
    let rhs: Vec<T> = (0..n)
        .map(|i| T::from_usize(i % 11 + 1).unwrap() / T::from_usize(3).unwrap())
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let (mut serial, mut pooled) = (rhs.clone(), rhs);
    leaf.solve(&mut serial);
    leaf.solve_pooled(&mut pooled, Some(&pool));
    let scale = serial
        .iter()
        .map(|v| v.to_f64().unwrap().abs())
        .fold(1.0, f64::max);
    let eps = T::epsilon().to_f64().unwrap();
    for (x, y) in serial.iter().zip(&pooled) {
        let d = (*x - *y).to_f64().unwrap().abs();
        assert!(d <= 1e4 * eps * scale, "{d} vs scale {scale}");
    }
}
fn chunked_trunk_parity<T: FloatT>() {
    let (n, cols) = (70, 5);
    let mut leaf = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    for j in 0..n {
        for i in j + 1..n {
            leaf.l[i + j * n] =
                T::from_usize((i * 7 + j * 13) % 17 + 1).unwrap() / T::from_usize(97).unwrap();
        }
        leaf.dinv[j] = T::from_usize(j % 5 + 2).unwrap().recip();
    }
    let rhs: Vec<T> = (0..n * cols)
        .map(|i| T::from_usize(i % 11 + 1).unwrap() / T::from_usize(3).unwrap())
        .collect();
    let mut serial = rhs.clone();
    leaf.solve_many(&mut serial, cols);
    for workers in [2, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let mut pooled = rhs.clone();
        let chunks = workers.min(cols);
        pool.install(|| leaf.chunked(&mut pooled, cols, chunks, DenseLeaf::solve_many));
        assert_eq!(serial, pooled);
    }
}
/// One wave: 3 equal leaves on 16 workers take 16 chunks (not 18),
/// larger leaves take more, and the column cap and fewer workers than
/// leaves keep the old counts.
#[test]
fn one_wave_chunks_plan() {
    assert_eq!(one_wave_chunks(&[1.0; 3], 16, 42), vec![6, 5, 5]);
    assert_eq!(one_wave_chunks(&[1.0; 2], 16, 42), vec![8, 8]);
    assert_eq!(one_wave_chunks(&[4.0, 1.0], 10, 42), vec![8, 2]);
    assert_eq!(one_wave_chunks(&[1.0; 4], 3, 42), vec![1; 4]);
    assert_eq!(one_wave_chunks(&[1.0], 64, 42), vec![42]);
    assert_eq!(one_wave_chunks(&[1.0; 2], 16, 3), vec![3, 3]);
}
#[test]
fn chunked_trunk_parity_f64() {
    chunked_trunk_parity::<f64>();
}
#[test]
fn chunked_trunk_parity_mpfr256() {
    chunked_trunk_parity::<sdpx_arithmetic::Bits256>();
}
#[test]
fn pooled_solve_parity_f64() {
    pooled_solve_parity::<f64>();
}
#[test]
fn pooled_solve_parity_mpfr256() {
    pooled_solve_parity::<sdpx_arithmetic::Bits256>();
}

fn batch_parity<T: FloatT>() {
    let (base, signs) = arrow_kkt();
    let k = CscMatrix::new(
        base.m,
        base.n,
        base.colptr,
        base.rowval,
        base.nzval
            .iter()
            .map(|&v| T::from_f64(v).unwrap())
            .collect(),
    );
    let settings = CoreSettings::<T>::default();
    let mut solver = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
    assert!(solver.refactor(&k));
    // 16 workers over 3 leaves split the refactor's border columns and
    // chunk the 8/16-column panels; every result must stay bitwise equal.
    let mut reference: Vec<Vec<T>> = Vec::new();
    for (round, workers) in [1, 4, 16, 1].into_iter().enumerate() {
        solver.set_pool((workers > 1).then(|| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .unwrap(),
            )
        }));
        assert!(solver.refactor(&k));
        for (case, cols) in [1, 3, 2, 8, 16].into_iter().enumerate() {
            let rhs: Vec<T> = (0..cols * k.n)
                .map(|i| T::from_f64((i as f64 - 5.) / 8.).unwrap())
                .collect();
            let mut out = vec![T::zero(); rhs.len()];
            solver.solve_many(&k, &mut out, &mut rhs.clone(), cols);
            for c in 0..cols {
                let mut single = vec![T::zero(); k.n];
                solver.solve(&k, &mut single, &mut rhs[c * k.n..(c + 1) * k.n].to_vec());
                assert_eq!(single, out[c * k.n..(c + 1) * k.n]);
            }
            if round == 0 {
                reference.push(out);
            } else {
                assert_eq!(reference[case], out);
            }
        }
    }
    // Force the existing fallback, and verify the multi-column call follows it.
    let mut k = k;
    let diag = k.colptr[0];
    solver.settings.dynamic_regularization_enable = false;
    k.nzval[diag] = T::zero();
    assert!(solver.refactor(&k));
    assert!(!solver.use_arrow);
    let rhs = vec![T::one(); k.n * 2];
    let mut out = vec![T::zero(); rhs.len()];
    solver.solve_many(&k, &mut out, &mut rhs.clone(), 2);
    let mut single = vec![T::zero(); k.n];
    solver.solve(&k, &mut single, &mut rhs[..k.n].to_vec());
    assert_eq!(single, out[..k.n]);
    assert_eq!(single, out[k.n..]);
}
/// The recursive wide leaf factor matches `factor_dots` to rounding, keeps
/// the row envelope (a cut and ragged rows past it), and gives the same
/// bits serially and on a pool.
fn recursive_leaf_factor<T: FloatT>() {
    let n = 300;
    let signs: Vec<i8> = (0..n).map(|k| if k % 5 == 4 { -1 } else { 1 }).collect();
    let first = |i: usize| match i {
        0..110 => 0,
        110..230 => 110,
        _ => 110 + i % 13,
    };
    let mut a = vec![T::zero(); n * n];
    for j in 0..n {
        for i in (j..n).filter(|&i| j >= first(i)) {
            let v = if i == j {
                f64::from(signs[i])
                    * if i % 37 == 3 {
                        1e-40
                    } else {
                        n as f64 + (i % 7) as f64
                    }
            } else {
                ((i * 29 + j * 13) % 17) as f64 / 17.0 - 0.5
            };
            a[i + j * n] = T::from_f64(v).unwrap();
        }
    }
    let reg = Some((T::from_f64(1e-20).unwrap(), T::one()));
    let (mut c0, mut c1, mut c2) = (0, 0, 0);
    let mut dots = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    dots.l.copy_from_slice(&a);
    dots.envelope(false);
    dots.factor_dots(&signs, reg, &mut c0, false).unwrap();
    let mut serial = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    serial.factor_leaf(&a, &signs, reg, &mut c1, false).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let mut split = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    pool.install(|| split.factor_leaf(&a, &signs, reg, &mut c2, true))
        .unwrap();
    assert!(c0 > 0);
    assert_eq!((c0, c0), (c1, c2));
    assert_eq!(serial.l, split.l);
    assert_eq!(serial.dinv, split.dinv);
    assert_ne!(serial.l, dots.l);
    let close =
        |x: T, y: T| (x - y).abs().to_f64().unwrap() <= 1e-25 * y.abs().to_f64().unwrap().max(1.0);
    for j in 0..n {
        assert!(close(serial.dinv[j], dots.dinv[j]));
        for i in j + 1..n {
            let v = serial.l[i + j * n];
            assert!(j >= first(i) || v.is_zero());
            assert!(close(v, dots.l[i + j * n]), "({i}, {j})");
        }
    }
    // The blocked panel forward solve of a staged suffix matches the
    // per-column dots to rounding, with the same bits on a pool.
    let (start, cols) = (7, 5);
    let width = n - start;
    serial.stage_rows(start);
    let panel: Vec<T> = (0..width * cols)
        .map(|e| T::from_f64(((e * 7) % 23) as f64 / 23.0 - 0.4).unwrap())
        .collect();
    let mut blocked = panel.clone();
    let mut product = vec![T::zero(); width.div_ceil(2) * cols];
    serial.forward_panel_rows(&mut blocked, start, 0..width, 1, &mut product);
    let mut pooled = panel.clone();
    pool.install(|| serial.forward_panel_rows(&mut pooled, start, 0..width, 8, &mut product));
    assert_eq!(blocked, pooled);
    let mut per_column = panel;
    for column in per_column.chunks_mut(width) {
        serial.forward_suffix_rows(column, start);
    }
    assert_ne!(blocked, per_column);
    for (e, (&b, &c)) in blocked.iter().zip(&per_column).enumerate() {
        assert!(close(b, c), "{e}");
    }
}
#[test]
fn recursive_leaf_factor_mpfr128() {
    recursive_leaf_factor::<sdpx_arithmetic::Bits128>();
}
#[test]
fn recursive_leaf_factor_mpfr1024() {
    recursive_leaf_factor::<sdpx_arithmetic::Bits1024>();
}
#[test]
fn border_retry_restores_in_place() {
    border_retry::<sdpx_arithmetic::Bits128>();
}
fn border_retry<T: FloatT>() {
    // The recursive factor subtracts the rounded Σx² and stops on an
    // exact zero pivot that exact dots keep: the border's in-place retry
    // must restore the matrix as a leaf's reload does.
    let n = REC_FACTOR_MIN + 1;
    let p = n / 2;
    let mut a = vec![T::zero(); n * n];
    for i in 0..n {
        a[i + i * n] = T::one();
    }
    let x = vec![T::one() / T::from_f64(3.0).unwrap(); 3];
    for (k, &v) in x.iter().enumerate() {
        a[p + k * n] = v;
        a[k + p * n] = v;
    }
    a[p + p * n] = T::dot_slices(&x, &x);
    let mut rec = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    rec.l.copy_from_slice(&a);
    rec.envelope(false);
    assert!(rec.factor_rec(&[1], None, &mut 0, false).is_err());
    let mut leaf = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    leaf.factor_leaf(&a, &[1], None, &mut 0, false).unwrap();
    let mut border = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    border.l.copy_from_slice(&a);
    border
        .factor_loaded(None, &[1], None, &mut 0, false)
        .unwrap();
    assert_eq!(leaf.l, border.l);
    assert_eq!(leaf.dinv, border.dinv);
}
fn split_factor_parity<T: FloatT>() {
    let n = 80;
    let mut a = vec![T::zero(); n * n];
    for j in 0..n {
        for i in j..n {
            let v = if i == j {
                n as f64 + (i % 7) as f64
            } else {
                ((i * 31 + j * 17) % 13) as f64 / 13.0 - 0.5
            };
            a[i + j * n] = T::from_f64(v).unwrap();
        }
    }
    let mut serial = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    let mut count = 0;
    serial.factor(&a, 1, None, &mut count, false).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let mut split = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    pool.install(|| split.factor(&a, 1, None, &mut count, true))
        .unwrap();
    assert_eq!(serial.l, split.l);
    assert_eq!(serial.dinv, split.dinv);
    // Panel edges off the panel width, mixed signs and clamped pivots.
    let n = 83;
    let signs: Vec<i8> = (0..n).map(|k| if k % 5 == 4 { -1 } else { 1 }).collect();
    let mut a = vec![T::zero(); n * n];
    for j in 0..n {
        for i in j..n {
            let v = if i == j {
                f64::from(signs[i])
                    * if i % 11 == 3 {
                        1e-40
                    } else {
                        n as f64 + (i % 7) as f64
                    }
            } else {
                ((i * 29 + j * 13) % 17) as f64 / 17.0 - 0.5
            };
            a[i + j * n] = T::from_f64(v).unwrap();
        }
    }
    let reg = Some((T::from_f64(1e-20).unwrap(), T::one()));
    let (mut c1, mut c2) = (0, 0);
    let mut serial = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    serial
        .factor_signed(&a, &signs, reg, &mut c1, false)
        .unwrap();
    let mut split = DenseLeaf::<T>::new(n, LEAF_BLOCK);
    pool.install(|| split.factor_signed(&a, &signs, reg, &mut c2, true))
        .unwrap();
    assert!(c1 > 0);
    assert_eq!(c1, c2);
    assert_eq!(serial.l, split.l);
    assert_eq!(serial.dinv, split.dinv);
    // The leaf form (exact dots above 64 bits), with a row envelope.
    for i in 40..n {
        for j in 0..i % 9 {
            a[i + j * n] = T::zero();
        }
    }
    let (mut c1, mut c2) = (0, 0);
    serial.factor_leaf(&a, &signs, reg, &mut c1, false).unwrap();
    pool.install(|| split.factor_leaf(&a, &signs, reg, &mut c2, true))
        .unwrap();
    assert!(c1 > 0);
    assert_eq!(c1, c2);
    assert_eq!(serial.l, split.l);
    assert_eq!(serial.dinv, split.dinv);
}
#[test]
fn arrow_single_dense_leaf() {
    // One dense 20-row leaf plus a two-row border: admitted and exact.
    let (g, t) = (20usize, 2usize);
    let n = g + t;
    let mut colptr = vec![0usize];
    let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..=j {
            let v = if j < g {
                if i == j {
                    2.0 * g as f64
                } else {
                    ((i * 7 + j * 3) % 5) as f64 / 5.0 - 0.4
                }
            } else if i < g {
                ((i + j) % 3) as f64 / 3.0
            } else if i == j {
                -3.0
            } else {
                0.1
            };
            rowval.push(i);
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    let k = CscMatrix::new(n, n, colptr, rowval, nzval);
    let signs: Vec<i8> = (0..n).map(|i| if i < g { 1 } else { -1 }).collect();
    let settings = CoreSettings::<f64>::default();
    let mut solver = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
    assert!(solver.refactor(&k) && solver.use_arrow);
    let b: Vec<f64> = (0..n).map(|i| (i as f64 - 7.0) / 5.0).collect();
    let mut x = vec![0.0; n];
    solver.solve(&k, &mut x, &mut b.clone());
    let expect = reference_solve(&k, &b);
    for i in 0..n {
        assert!((x[i] - expect[i]).abs() < 1e-10, "{x:?} != {expect:?}");
    }
}
#[test]
fn wide_f64_panel_tail_matches_serial_with_signed_pivots() {
    let n = 1157; // multiple panels and a partial row strip
    let signs: Vec<i8> = (0..n).map(|j| if j % 5 == 0 { -1 } else { 1 }).collect();
    let mut a = vec![0.0; n * n];
    for (j, col) in a.chunks_mut(n).enumerate() {
        col[j] = if j == 0 {
            0.0
        } else {
            4.0 * f64::from(signs[j])
        };
        for (i, value) in col.iter_mut().enumerate().skip(j + 1) {
            *value = (((13 * i + 37 * j) % 23) as f64 - 11.0) / 8192.0;
        }
    }
    let reg = Some((1e-16, 0.5));
    let mut serial = DenseLeaf::new(n, LEAF_BLOCK);
    let mut pooled = DenseLeaf::new(n, LEAF_BLOCK);
    let (mut a_count, mut b_count) = (0, 0);
    serial
        .factor_signed(&a, &signs, reg, &mut a_count, false)
        .unwrap();
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| pooled.factor_signed(&a, &signs, reg, &mut b_count, true))
        .unwrap();
    assert_eq!((a_count, b_count), (1, 1));
    assert!(serial
        .l
        .iter()
        .zip(&pooled.l)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    assert_eq!(serial.dinv, pooled.dinv);
}

#[test]
fn arrow_split_factor_f64() {
    split_factor_parity::<f64>();
}
#[test]
fn arrow_split_factor_512() {
    split_factor_parity::<MpFloat<8>>();
}
#[test]
fn arrow_batch_f64() {
    batch_parity::<f64>();
}
#[test]
fn arrow_batch_256() {
    batch_parity::<sdpx_arithmetic::Bits256>();
}
#[test]
fn arrow_batch_512() {
    batch_parity::<sdpx_arithmetic::Bits512>();
}

/// K = [H1 . . B1; . H2 . B2; . . H3 B3; B1' B2' B3' C] with three
/// positive leaves and a negative border, stored as upper-triangular CSC.
fn arrow_kkt() -> (CscMatrix<f64>, Vec<i8>) {
    arrow_kkt_merged(false)
}

fn arrow_kkt_merged(merge: bool) -> (CscMatrix<f64>, Vec<i8>) {
    // leaves: {0,1}, {2,3}, {4} ; border: {5,6}
    let n = 7;
    let mut dense = vec![vec![0f64; n]; n];
    let h = |i: usize, j: usize, v: f64, d: &mut Vec<Vec<f64>>| {
        d[i][j] = v;
        d[j][i] = v;
    };
    h(0, 0, 4.0, &mut dense);
    h(0, 1, 1.0, &mut dense);
    h(1, 1, 3.0, &mut dense);
    h(2, 2, 5.0, &mut dense);
    h(2, 3, -1.0, &mut dense);
    h(3, 3, 2.0, &mut dense);
    h(4, 4, 6.0, &mut dense);
    dense[5][5] = -2.0;
    dense[6][6] = -3.0;
    dense[0][5] = 0.5;
    dense[2][5] = -0.25;
    dense[4][6] = 0.75;
    dense[1][6] = 0.1;
    dense[5][6] = 0.2;
    if merge {
        dense[1][2] = 0.5; // positive-positive edges merge all leaves
        dense[3][4] = -0.4;
    }
    // Sparse CSC: only actual structural entries are stored.  Positive
    // components {0,1},{2,3},{4} connect only through border {5,6}.
    let mut colptr = vec![0usize];
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    for j in 0..n {
        for i in 0..=j {
            if dense[i][j] != 0.0 || i == j {
                rowval.push(i);
                nzval.push(dense[i][j]);
            }
        }
        colptr.push(rowval.len());
    }
    (
        CscMatrix::new(n, n, colptr, rowval, nzval),
        vec![1, 1, 1, 1, 1, -1, -1],
    )
}

fn reference_solve(k: &CscMatrix<f64>, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0f64; k.n];
    // dense Gaussian elimination for reference
    let mut a = vec![vec![0f64; k.n]; k.n];
    for j in 0..k.n {
        for q in k.colptr[j]..k.colptr[j + 1] {
            a[k.rowval[q]][j] = k.nzval[q];
            a[j][k.rowval[q]] = k.nzval[q];
        }
    }
    let mut rhs = b.to_vec();
    for c in 0..k.n {
        let p = (c..k.n)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
        a.swap(c, p);
        rhs.swap(c, p);
        for r in c + 1..k.n {
            let f = a[r][c] / a[c][c];
            for k2 in c..k.n {
                a[r][k2] -= f * a[c][k2];
            }
            rhs[r] -= f * rhs[c];
        }
    }
    for c in (0..k.n).rev() {
        let mut s = rhs[c];
        for k2 in c + 1..k.n {
            s -= a[c][k2] * x[k2];
        }
        x[c] = s / a[c][c];
    }
    x
}

#[test]
fn arrow_solves_quasidefinite_and_falls_back() {
    let (k, signs) = arrow_kkt();
    let settings = CoreSettings::<f64>::default();
    let mut solver = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
    assert_eq!(solver.leaves.len(), 3);
    assert_eq!(solver.trunk, vec![5, 6]);
    assert!(solver.refactor(&k));
    assert!(solver.use_arrow);
    let b = vec![1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25];
    let mut rhs = b.clone();
    let mut x = vec![0.0; k.n];
    solver.solve(&k, &mut x, &mut rhs);
    let expect = reference_solve(&k, &b);
    for i in 0..k.n {
        assert!((x[i] - expect[i]).abs() < 1e-10, "{x:?} != {expect:?}");
    }
    // single connected positive component: not eligible
    let (k1, s1) = arrow_kkt_merged(true);
    assert!(ArrowLDLSolver::try_new(&k1, &s1, &settings, 0).is_none());
    // QDLDL parity: a wrong-sign leaf pivot is regularized, not rejected.
    // A generic arrow reads its values from the KKT it refactors.
    let (mut k2, s2) = arrow_kkt();
    let diag0 = k2.colptr[1] - 1; // (0,0) is the last entry of column 0
    let mut solver = ArrowLDLSolver::try_new(&k2, &s2, &settings, 0).unwrap();
    k2.nzval[diag0] = -100.0;
    assert!(solver.refactor(&k2));
    assert!(solver.use_arrow);
    assert!(solver.regularize_count > 0);
    // Both backends must reject a zero singleton pivot when dynamic
    // regularization is disabled (the failed fallback is dropped and a
    // solve gives NaN), then recover after restoring it.
    let (k3, s3) = arrow_kkt();
    let mut settings3 = CoreSettings::<f64>::default();
    settings3.dynamic_regularization_enable = false;
    let diag4 = k3.colptr[5] - 1; // (4,4)
    let mut solver = ArrowLDLSolver::try_new(&k3, &s3, &settings3, 0).unwrap();
    let mut zero = k3.clone();
    zero.nzval[diag4] = 0.0;
    assert!(!solver.refactor(&zero));
    assert!(!solver.use_arrow);
    assert!(solver.fallback.is_none());
    let mut x = vec![0.0; k3.n];
    solver.solve(&zero, &mut x, &mut b.clone());
    assert!(x.iter().all(|v| v.is_nan()));
    assert!(solver.refactor(&k3));
    assert!(solver.use_arrow);
    let mut rhs = b.clone();
    let mut x = vec![0.0; k3.n];
    solver.solve(&k3, &mut x, &mut rhs);
    let expect = reference_solve(&k3, &b);
    for i in 0..k3.n {
        assert!((x[i] - expect[i]).abs() < 1e-10, "{x:?} != {expect:?}");
    }
}

/// Same fixture under arbitrary precision: the production MPFR path must
/// factor and solve identically.
#[test]
fn arrow_solves_quasidefinite_mpfr() {
    let (k64, signs) = arrow_kkt();
    let b64 = vec![1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25];
    let n = k64.n;
    let k = CscMatrix::<MpFloat<2>>::new(
        n,
        n,
        k64.colptr.clone(),
        k64.rowval.clone(),
        k64.nzval
            .iter()
            .map(|&v| MpFloat::<2>::from_f64(v).unwrap())
            .collect(),
    );
    let b: Vec<MpFloat<2>> = b64
        .iter()
        .map(|&v| MpFloat::<2>::from_f64(v).unwrap())
        .collect();
    let expect = reference_solve(&k64, &b64);
    let settings = CoreSettings::<MpFloat<2>>::default();
    let mut solver = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
    assert!(solver.refactor(&k));
    assert!(solver.use_arrow);
    let mut rhs = b.clone();
    let mut x = vec![MpFloat::<2>::zero(); n];
    solver.solve(&k, &mut x, &mut rhs);
    for i in 0..n {
        assert!(
            (x[i].to_f64().unwrap() - expect[i]).abs() < 1e-10,
            "{x:?} != {expect:?}"
        );
    }
}

/// A diagonal positive block (the LP shape) yields only singleton
/// leaves: the dense trunk/coupling work is not amortized by any real
/// leaf factorization, so the arrow representation must decline and
/// leave the system to sparse QDLDL.
#[test]
fn arrow_rejects_singleton_leaves() {
    let n = 40;
    let t = 8;
    // Column j stores rows i <= j; positive->border edges sit in the
    // border columns.
    let mut colptr = vec![0usize];
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    for j in 0..n + t {
        if j < n {
            rowval.push(j);
            nzval.push(2.0);
        } else {
            for i in (0..n).filter(|i| i % t == j - n) {
                rowval.push(i);
                nzval.push(0.25);
            }
            rowval.push(j);
            nzval.push(-1.0);
        }
        colptr.push(rowval.len());
    }
    let k = CscMatrix::new(n + t, n + t, colptr, rowval, nzval);
    let signs = vec![1i8; n]
        .into_iter()
        .chain(vec![-1i8; t])
        .collect::<Vec<_>>();
    assert!(ArrowLDLSolver::try_new(&k, &signs, &CoreSettings::<f64>::default(), 0).is_none());
}

/// An exact-dot leaf whose block is a star: L fills (2, 1), which
/// `stage_rows` mirrors outside the KKT pattern. Each refactor must load
/// the same block, so a repeated refactor solves bitwise the same.
#[test]
fn arrow_reload_clears_staged_rows() {
    type T = sdpx_arithmetic::Bits512;
    // Leaves {0, 1, 2} (no (1, 2) entry) and {3}; border {4, 5}.
    let columns: [&[(usize, f64)]; 6] = [
        &[(0, 4.)],
        &[(0, 1.), (1, 4.)],
        &[(0, 1.), (2, 4.)],
        &[(3, 4.)],
        &[(0, 1.), (3, 1.), (4, -4.)],
        &[(2, 1.), (3, 0.5), (4, 0.25), (5, -4.)],
    ];
    let mut colptr = vec![0];
    let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
    for column in columns {
        for &(i, v) in column {
            rowval.push(i);
            nzval.push(T::from_f64(v).unwrap());
        }
        colptr.push(rowval.len());
    }
    let k = CscMatrix::new(6, 6, colptr, rowval, nzval);
    let signs = [1, 1, 1, 1, -1, -1];
    let settings = CoreSettings::<T>::default();
    let mut solver = ArrowLDLSolver::try_new(&k, &signs, &settings, 0).unwrap();
    let b: Vec<T> = (0..6)
        .map(|i| T::from_f64(i as f64 - 2.).unwrap())
        .collect();
    let mut solves = Vec::new();
    for _ in 0..2 {
        assert!(solver.refactor(&k));
        assert!(solver.use_arrow);
        let mut x = vec![T::zero(); 6];
        solver.solve(&k, &mut x, &mut b.clone());
        solves.push(x);
    }
    assert_eq!(solves[0], solves[1]);
}
include!("storage_tests.rs");
include!("positive_tests.rs");
