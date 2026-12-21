use super::*;
use crate::solver::{cones::CompositeCone, *};

fn num<T: FloatT>(n: usize) -> T {
    T::from_usize(n).unwrap()
}
fn same<T: FloatT>(a: &[T], b: &[T]) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        if a.is_nan() {
            assert!(b.is_nan());
        } else {
            assert_eq!(a, b);
            if a == T::zero() {
                assert_eq!(a.is_sign_negative(), b.is_sign_negative());
            }
        }
    }
}

fn kernel_equivalence<T: FloatT>() {
    let big = num::<T>(2).powi(T::precision_bits() as i32 + 8);
    let mut a = CscMatrix::new(
        9,
        9,
        vec![0, 3, 5, 8, 8, 10, 12, 14, 16, 16],
        vec![0, 1, 3, 0, 2, 0, 2, 5, 1, 4, 2, 5, 1, 3, 0, 4],
        vec![
            big,
            T::one(),
            -T::one(),
            T::one(),
            T::one(),
            -big,
            T::zero(),
            T::one(),
            -T::one(),
            T::one(),
            T::one(),
            -T::one(),
            T::one(),
            T::one(),
            T::one(),
            -T::one(),
        ],
    );
    // Exercise the kernel on a deliberately small, cancellation-rich matrix;
    // production's launch threshold is tested separately below.
    let mut plan = SparseParallel::new(&a);
    let entry_pointer = plan.graph.entries.as_ptr();
    let row_pointer = plan.graph.rowptr.as_ptr();
    let mut cones = CompositeCone::<T>::new(&[NonnegativeConeT(32768)]);
    let scales = [
        T::zero(),
        T::one(),
        -T::one(),
        num::<T>(3) / num::<T>(4),
        -T::one() / num::<T>(8),
    ];
    for threads in [1, 2, 4, 8, 1, 4] {
        cones.configure_threads(threads).unwrap();
        plan.configure(&a, cones.thread_pool());
        assert_eq!(plan.workers, threads);
        let lanes = plan.row_lanes.as_ptr();
        plan.configure(&a, cones.thread_pool());
        assert_eq!(plan.row_lanes.as_ptr(), lanes);
        assert_eq!(plan.graph.entries.as_ptr(), entry_pointer);
        assert_eq!(plan.graph.rowptr.as_ptr(), row_pointer);
        let x: Vec<T> = (0..a.n).map(|j| -num::<T>(j + 1)).collect();
        let mut expected = vec![T::zero(); a.m];
        for (j, xj) in x.iter().enumerate() {
            for p in a.colptr[j]..a.colptr[j + 1] {
                expected[a.rowval[p]] += a.nzval[p].abs() * xj.abs();
            }
        }
        same(&plan.abs_forward_local(&a, &x, |_| true), &expected);
        for i in (1..a.m).step_by(2) {
            expected[i] = T::zero();
        }
        same(&plan.abs_forward_local(&a, &x, |i| i % 2 == 0), &expected);
        for transpose in [false, true] {
            for alpha in scales {
                for beta in scales {
                    for nan_seed in [false, true] {
                        let x = vec![T::one(); 9];
                        let mut serial: Vec<T> =
                            (0..9).map(|i| num::<T>(i) / num::<T>(8)).collect();
                        serial[6] = -T::zero(); // empty row/column signed-zero semantics
                        if nan_seed {
                            serial[7] = T::nan();
                        }
                        let mut parallel = serial.clone();
                        if transpose {
                            a.t().gemv(&mut serial, &x, alpha, beta);
                        } else {
                            a.gemv(&mut serial, &x, alpha, beta);
                        }
                        if let Some(pool) = &plan.pool {
                            pool.install(|| {
                                plan.apply_in_pool(&a, transpose, &mut parallel, &x, alpha, beta)
                            });
                        } else {
                            plan.apply_in_pool(&a, transpose, &mut parallel, &x, alpha, beta);
                        }
                        same(&serial, &parallel);
                    }
                }
            }
        }
        // Numerical updates must be read through the original CSC positions.
        a.nzval[1] += T::one() / num::<T>(16);
        a.nzval[6] = -a.nzval[6]; // preserve explicit zero in the pattern
    }
}

// Long columns and dense rows take the wide-precision exact path in CSC
// gemv; pooled lanes must reproduce it bitwise at every thread count.
fn wide_exact_parity<T: FloatT>() {
    let (m, n) = (6, 40);
    let mut colptr = vec![0];
    let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..m {
            if (i + j) % 7 != 0 {
                rowval.push(i);
                nzval.push(num::<T>(i * 13 + j * 7 + 1) / num::<T>(j % 9 + 3));
            }
        }
        colptr.push(rowval.len());
    }
    let a = CscMatrix::new(m, n, colptr, rowval, nzval);
    let mut plan = SparseParallel::new(&a);
    let mut cones = CompositeCone::<T>::new(&[NonnegativeConeT(32768)]);
    for threads in [2, 4] {
        cones.configure_threads(threads).unwrap();
        plan.configure(&a, cones.thread_pool());
        for transpose in [false, true] {
            let len = if transpose { n } else { m };
            let xlen = if transpose { m } else { n };
            let x: Vec<T> = (0..xlen).map(|i| num::<T>(i + 2) / num::<T>(11)).collect();
            for alpha in [T::one(), -T::one(), num::<T>(3) / num::<T>(7)] {
                let mut serial: Vec<T> = (0..len).map(|i| num::<T>(i + 1) / num::<T>(3)).collect();
                let mut pooled = serial.clone();
                if transpose {
                    a.t().gemv(&mut serial, &x, alpha, T::one());
                } else {
                    a.gemv(&mut serial, &x, alpha, T::one());
                }
                plan.pool.as_ref().unwrap().install(|| {
                    plan.apply_in_pool(&a, transpose, &mut pooled, &x, alpha, T::one())
                });
                same(&serial, &pooled);
            }
        }
    }
}
#[test]
fn wide_exact_parity_f64() {
    wide_exact_parity::<f64>();
}
#[test]
fn wide_exact_parity_mpfr256() {
    wide_exact_parity::<sdpx_arithmetic::Bits256>();
}

// Long rows of a wide exact forward product are read column by column into
// per-row accumulators; every output must match CSC gemv bitwise, including
// rows whose exact sum declines (NaN) or cancels to zero, and empty rows.
fn long_row_parity<T: FloatT>() {
    let n = LONG_ROW_ENTRIES + 7;
    let long = 5;
    // Five long rows (row 2 cancels exactly), one identity row per column
    // and two empty rows: nnz ≥ 4m, so every row takes the exact branch.
    let m = long + n + 2;
    let mut colptr = vec![0];
    let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
    for j in 0..n {
        let v = num::<T>(j % 97 + 1) / num::<T>(j % 13 + 3) * num::<T>(2).powi(j as i32 % 61 - 30);
        rowval.extend([0, 1, 2, 3, 4, long + j]);
        let sign = if j % 2 == 0 { T::one() } else { -T::one() };
        let w = T::one() / num::<T>(j + 1);
        nzval.extend([v, -v / num::<T>(7), sign, v * w, w, -T::one()]);
        colptr.push(rowval.len());
    }
    let a = CscMatrix::new(m, n, colptr, rowval, nzval);
    let mut plan = SparseParallel::new(&a);
    let mut cones = CompositeCone::<T>::new(&[NonnegativeConeT(32768)]);
    let wide = T::IS_MPFR;
    let scales = [T::one(), -T::one(), num::<T>(3) / num::<T>(7), T::zero()];
    let betas = [T::one(), T::zero(), -T::one(), num::<T>(3) / num::<T>(4)];
    for threads in [1, 2, 4] {
        cones.configure_threads(threads).unwrap();
        plan.configure(&a, cones.thread_pool());
        assert_eq!(plan.long_rows.len(), if wide { long } else { 0 });
        for alpha in scales {
            for beta in betas {
                for case in 0..5 {
                    // Row 2's terms alternate ±1 against a constant x, so its
                    // sum cancels; case 1 seeds a NaN into one column of x,
                    // case 2 a signed zero and a NaN into the incoming y,
                    // case 3 spreads x over 2^±100 with zeros, and case 4
                    // runs on values scaled after planning (stale bounds).
                    let mut x = vec![T::one(); n];
                    let mut serial: Vec<T> =
                        (0..m).map(|i| num::<T>(i % 11) / num::<T>(5)).collect();
                    if case == 1 {
                        x[17] = T::nan();
                    }
                    if case == 2 {
                        serial[2] = -T::zero();
                        serial[1] = T::nan();
                    }
                    if case == 3 {
                        for (j, xj) in x.iter_mut().enumerate() {
                            *xj = if j % 11 == 0 {
                                T::zero()
                            } else {
                                num::<T>(j % 7 + 1) / num::<T>(3)
                                    * num::<T>(2).powi(j as i32 % 201 - 100)
                            };
                        }
                    }
                    let mut b = a.clone();
                    if case == 4 {
                        for v in b.nzval.iter_mut().step_by(6 * 5) {
                            *v *= num::<T>(2).powi(90);
                        }
                    }
                    let mut parallel = serial.clone();
                    b.gemv(&mut serial, &x, alpha, beta);
                    plan.product_local(&b, false, &mut parallel, &x, alpha, beta);
                    same(&serial, &parallel);
                }
            }
        }
    }
}

#[test]
fn long_row_parity_f64() {
    long_row_parity::<f64>();
}
#[test]
fn long_row_parity_mpfr256() {
    long_row_parity::<sdpx_arithmetic::Bits256>();
}

#[test]
fn sparse_products_f64() {
    kernel_equivalence::<f64>();
}
#[test]
fn sparse_products_mpfr256() {
    kernel_equivalence::<sdpx_arithmetic::Bits256>();
}
#[test]
fn sparse_products_mpfr512() {
    kernel_equivalence::<sdpx_arithmetic::Bits512>();
}

#[test]
fn sparse_threshold_empty_and_zero_patterns() {
    let mut cones = CompositeCone::<f64>::new(&[NonnegativeConeT(32768)]);
    cones.configure_threads(8).unwrap();
    for (m, n) in [(0, 0), (0, 9), (9, 0), (9, 9)] {
        let a = CscMatrix::<f64>::zeros((m, n));
        assert!(!worthwhile(&a));
        let mut plan = SparseParallel::new(&a);
        plan.configure(&a, cones.thread_pool());
        for transpose in [false, true] {
            let (rows, cols) = if transpose { (n, m) } else { (m, n) };
            let x = vec![f64::NAN; cols];
            let mut y = vec![f64::NAN; rows];
            cones
                .thread_pool()
                .unwrap()
                .install(|| plan.apply_in_pool(&a, transpose, &mut y, &x, 0., 0.));
            same(&y, &vec![0.; rows]);
        }
    }
    let a = CscMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![0., 0.]);
    assert!(!worthwhile(&a));
    let mut plan = SparseParallel::new(&a);
    plan.configure(&a, cones.thread_pool());
    let mut y = vec![1.; 2];
    cones
        .thread_pool()
        .unwrap()
        .install(|| plan.apply_in_pool(&a, false, &mut y, &[f64::NAN; 2], 1., 0.));
    assert!(y.iter().all(|v| v.is_nan())); // stored zeros are productive 0*NaN terms
}

fn live_residual_updates<T: FloatT>(soc: bool) {
    let m = 32768;
    let n = 4;
    let mut ptr = vec![0];
    let mut rows = Vec::new();
    for col in 0..n {
        rows.extend((col..m).step_by(n));
        ptr.push(rows.len());
    }
    let a = CscMatrix::new(m, n, ptr, rows, vec![T::one(); m]);
    assert!(worthwhile(&a));
    let kinds = if soc {
        vec![SecondOrderConeT(4096); 8]
    } else {
        vec![NonnegativeConeT(m)]
    };
    let settings = DefaultSettings {
        verbose: false,
        max_threads: 1,
        presolve_enable: false,
        input_sparse_dropzeros: false,
        equilibrate_enable: false,
        direct_solve_method: "qdldl".into(),
        kkt_form: "augmented".into(),
        ..DefaultSettings::<T>::default()
    };
    let mut solver = DefaultSolver::new(
        &CscMatrix::identity(n),
        &vec![T::one(); n],
        &a,
        &vec![T::one(); m],
        &kinds,
        settings,
    )
    .unwrap();
    for (i, v) in solver.variables.x.iter_mut().enumerate() {
        *v = num::<T>(i + 1) / num::<T>(8);
    }
    for (i, v) in solver.variables.z.iter_mut().enumerate() {
        *v = num::<T>(i % 7 + 1) / num::<T>(16);
    }
    for (i, v) in solver.variables.s.iter_mut().enumerate() {
        *v = num::<T>(i % 5 + 1) / num::<T>(32);
    }
    solver.variables.τ = T::one();
    solver.variables.κ = T::one();
    let mut serial = DefaultResiduals::new(n, m);
    for threads in [1, 2, 4, 8, 1, 4] {
        solver.cones.configure_threads(threads).unwrap();
        for (i, value) in solver.data.A.nzval.iter_mut().enumerate() {
            *value += num::<T>(i % 3 + 1) / num::<T>(128);
        }
        solver.residuals.a_panel = None;
        serial.a_panel = None;
        serial.update(&solver.variables, &solver.data);
        solver.residuals.update_with_pool(
            &solver.variables,
            &solver.data,
            solver.cones.thread_pool(),
        );
        same(&serial.rx, &solver.residuals.rx);
        same(&serial.rz, &solver.residuals.rz);
        same(&serial.rx_inf, &solver.residuals.rx_inf);
        same(&serial.rz_inf, &solver.residuals.rz_inf);
        same(
            &[
                serial.rτ,
                serial.products.xpx,
                serial.products.qx,
                serial.products.bz,
                serial.products.sz,
            ],
            &[
                solver.residuals.rτ,
                solver.residuals.products.xpx,
                solver.residuals.products.qx,
                solver.residuals.products.bz,
                solver.residuals.products.sz,
            ],
        );
        if let Some(plan) = &solver.residuals.sparse_parallel {
            assert_eq!(plan.workers, threads);
            if threads == 1 {
                assert!(plan.pool.is_none());
            } else {
                assert!(Arc::ptr_eq(
                    plan.pool.as_ref().unwrap(),
                    &solver.cones.thread_pool().unwrap()
                ));
            }
        } else {
            // Binary64 dense columns use the panel at every thread count.
            assert!(threads == 1 || matches!(solver.residuals.a_panel, Some(Some(_))));
        }
    }
}

#[test]
fn sparse_live_lp_soc_f64() {
    live_residual_updates::<f64>(false);
    live_residual_updates::<f64>(true);
}
#[test]
fn sampled_factor_residuals_do_not_build_sparse_row_plan() {
    let block = SampledBlock {
        row_start: 0,
        column_start: 0,
        dim: 1,
        basis_rows: 32,
        basis_cols: 64,
        basis: vec![1.; 32 * 64],
        weights: vec![1.; 64],
    };
    let linear = CscMatrix::zeros((528, 64));
    let mut settings = DefaultSettings::default();
    settings.verbose = false;
    settings.max_threads = 8;
    settings.presolve_enable = false;
    settings.kkt_form = "condensed".into();
    settings.direct_solve_method = "qdldl".into();
    let solver = DefaultSolver::new_sampled(
        &CscMatrix::identity(64),
        &[0.; 64],
        &linear,
        &[1.; 528],
        &[PSDTriangleConeT(32)],
        vec![block],
        settings,
    )
    .unwrap();
    assert!(solver.data.sampled.is_some());
    assert!(worthwhile(&solver.data.materialize_A().unwrap()));
    assert_eq!(solver.data.A.nnz(), 0);
    assert!(solver.residuals.sparse_parallel.is_none());
}
#[cfg(test)]
fn row_gather_parity<T: FloatT>() {
    let cv = |x: f64| T::from_f64(x).unwrap();
    // Upper triangle with duplicate entries, gaps, cancellation and zero.
    let mut a = CscMatrix::new(
        4,
        4,
        vec![0, 1, 4, 6, 9],
        vec![0, 0, 0, 1, 0, 2, 1, 2, 3],
        [1., 1e15, -1e15, 0., -0.125, 3., 2., -2., 0.25]
            .map(cv)
            .to_vec(),
    );
    let x = [0.125, -2., 3., -0.].map(cv);
    let mut k: CscMatrix<T> = a.t().into();
    // Both upper and lower storage must follow their respective CSC order.
    for (matrix, uplo) in [
        (&mut a, MatrixTriangle::Triu),
        (&mut k, MatrixTriangle::Tril),
    ] {
        let mut plan = SparseParallel::new_symmetric(matrix, 0);
        for width in [1, 2, 4] {
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(width)
                    .build()
                    .unwrap(),
            );
            plan.configure(matrix, Some(pool));
            for (alpha, beta) in [(1., 0.), (-1., 1.), (0.25, -2.), (0., 1.)] {
                let mut expected = [-0., 1., -2., 3.].map(cv).to_vec();
                let mut actual = expected.clone();
                matrix
                    .sym(uplo)
                    .symv(&mut expected, &x, cv(alpha), cv(beta));
                plan.symv(matrix, uplo, &mut actual, &x, cv(alpha), cv(beta));
                assert_eq!(actual, expected);
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.is_sign_negative(), b.is_sign_negative());
                }
            }
            // The same symbolic map must read changed values, not a copy.
            matrix.nzval[0] += cv(0.125);
        }
    }
}
#[test]
fn row_gather_f64() {
    row_gather_parity::<f64>();
}

#[test]
fn packed_primal_residual_uses_only_sparse_tail_entries() {
    let mut k = CscMatrix::new(
        5,
        5,
        vec![0, 1, 3, 6, 9, 11],
        vec![0, 0, 1, 0, 1, 2, 0, 2, 3, 3, 4],
        vec![1., -1e16, 2., 1e16, 0., 1., -3., 2., -1., -4., -5.],
    );
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap(),
    );
    let mut packed = SparseParallel::new_symmetric(&k, 3);
    let mut full = SparseParallel::new_symmetric(&k, 0);
    assert_eq!(packed.graph.entries.len() + 9, full.graph.entries.len());
    for p in [&mut full, &mut packed] {
        p.configure(&k, Some(pool.clone()));
        p.row_lanes = vec![0, 2];
    }
    let (x, z) = ([0.5, 1., 1., 1.5, 0.], [-1., 2., 2., 0., 0.25]);
    for _ in 0..2 {
        let (mut a, mut b) = ([1.; 5], [-1.; 5]);
        let (mut c, mut d) = (a, b);
        full.symv(&k, MatrixTriangle::Triu, &mut a, &x, -1., 1.);
        full.symv(&k, MatrixTriangle::Triu, &mut b, &z, -1., 1.);
        packed.symv_pair(
            &k,
            MatrixTriangle::Triu,
            [&mut c, &mut d],
            [&x, &z],
            -1.,
            1.,
        );
        assert_eq!((a, b), (c, d));
        k.nzval[4] = -3.;
        k.nzval[7] = 0.75;
    }
}
#[test]
fn row_gather_mpfr256() {
    row_gather_parity::<sdpx_arithmetic::Bits256>();
}
#[test]
fn row_gather_mpfr512() {
    row_gather_parity::<sdpx_arithmetic::Bits512>();
}

// Few dense rows among many empty ones (the sampled operator's linear part):
// the active-row forward product must reproduce the full product bitwise,
// including empty rows holding signed zeros and non-finite values, in both
// the exact wide branch (nnz >= 4m) and the rounded chain.
fn active_row_forward_parity<T: FloatT>(m: usize) {
    let (active, n) = (40, 200);
    let rows: Vec<usize> = (0..active).map(|k| (k * 37 + 5) % m).collect();
    let mut sorted = rows.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), active);
    let mut colptr = vec![0];
    let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
    for j in 0..n {
        for &i in &sorted {
            rowval.push(i);
            let v = num::<T>(i * 13 + j * 7 + 1) / num::<T>(j % 9 + 3);
            nzval.push(if (i + j) % 5 == 0 { -v } else { v });
        }
        colptr.push(rowval.len());
    }
    let a = CscMatrix::new(m, n, colptr, rowval, nzval);
    let mut plan = SparseParallel::new(&a);
    assert_eq!(plan.graph.active, sorted);
    let mut cones = CompositeCone::<T>::new(&[NonnegativeConeT(32768)]);
    let x: Vec<T> = (0..n)
        .map(|j| num::<T>(j + 2) / num::<T>(11) * if j % 3 == 0 { -T::one() } else { T::one() })
        .collect();
    for threads in [2, 4, 8] {
        cones.configure_threads(threads).unwrap();
        plan.configure(&a, cones.thread_pool());
        assert!(plan.active_lanes.len() > 1);
        for alpha in [T::one(), -T::one(), num::<T>(3) / num::<T>(7), T::zero()] {
            let mut serial: Vec<T> = (0..m)
                .map(|i| match i % 6 {
                    0 => T::zero(),
                    1 => -T::zero(),
                    2 if i % 12 == 2 => T::nan(),
                    3 if i % 18 == 3 => T::infinity(),
                    _ => num::<T>(i + 1) / num::<T>(3),
                })
                .collect();
            let mut pooled = serial.clone();
            a.gemv(&mut serial, &x, alpha, T::one());
            plan.pool
                .as_ref()
                .unwrap()
                .install(|| plan.apply_in_pool(&a, false, &mut pooled, &x, alpha, T::one()));
            same(&serial, &pooled);
        }
    }
}
#[test]
fn active_row_forward_exact_mpfr256() {
    // nnz = 8000 >= 4m: the exact wide branch.
    active_row_forward_parity::<sdpx_arithmetic::Bits256>(1500);
}
#[test]
fn active_row_forward_rounded_mpfr256() {
    // nnz = 8000 < 4m: the rounded chain.
    active_row_forward_parity::<sdpx_arithmetic::Bits256>(3000);
}

// The fused prepare's adjoint of a vector that is zero on every row holding
// entries: the short path must match the full product bitwise, including
// outputs holding signed zeros and non-finite values, mixed-sign zero inputs,
// non-finite inputs on rows without entries, and short columns (< 4 entries,
// the rounded chain) next to long ones (the exact branch).
fn adjoint_of_zero_parity<T: FloatT>() {
    let (m, n) = (900, 300);
    let rows: Vec<usize> = (0..30).map(|k| k * 29 + 3).collect();
    let mut colptr = vec![0];
    let (mut rowval, mut nzval) = (Vec::new(), Vec::new());
    for j in 0..n {
        let take = if j % 10 == 0 { 2 } else { rows.len() };
        for &i in &rows[..take] {
            rowval.push(i);
            let v = num::<T>(i * 13 + j * 7 + 1) / num::<T>(j % 9 + 3);
            nzval.push(match (i + j) % 7 {
                0 => -v,
                1 => -T::zero(),
                _ => v,
            });
        }
        colptr.push(rowval.len());
    }
    let a = CscMatrix::new(m, n, colptr, rowval, nzval);
    let mut plan = SparseParallel::new(&a);
    let mut cones = CompositeCone::<T>::new(&[NonnegativeConeT(32768)]);
    let x: Vec<T> = (0..m)
        .map(|r| match r % 4 {
            _ if rows.contains(&r) => {
                if r % 2 == 0 {
                    T::zero()
                } else {
                    -T::zero()
                }
            }
            0 => T::nan(),
            1 => T::infinity(),
            _ => num::<T>(r + 1),
        })
        .collect();
    for threads in [2, 4] {
        cones.configure_threads(threads).unwrap();
        plan.configure(&a, cones.thread_pool());
        for alpha in [T::one(), -T::one(), num::<T>(3) / num::<T>(7), T::zero()] {
            let mut serial: Vec<T> = (0..n)
                .map(|j| match j % 5 {
                    0 => T::zero(),
                    1 => -T::zero(),
                    2 if j % 15 == 2 => T::nan(),
                    3 if j % 20 == 3 => -T::infinity(),
                    _ => num::<T>(j + 1) / num::<T>(3),
                })
                .collect();
            let mut pooled = serial.clone();
            a.t().gemv(&mut serial, &x, alpha, T::one());
            plan.pool
                .as_ref()
                .unwrap()
                .install(|| plan.apply_in_pool(&a, true, &mut pooled, &x, alpha, T::one()));
            same(&serial, &pooled);
        }
    }
}
#[test]
fn adjoint_of_zero_mpfr256() {
    adjoint_of_zero_parity::<sdpx_arithmetic::Bits256>();
}
#[test]
fn adjoint_of_zero_f64() {
    adjoint_of_zero_parity::<f64>();
}

fn symv_beta_zero_overwrites_nonfinite<T: FloatT>() {
    // Upper-triangular symmetric matrix sized above 2 * inner_parallel::grain()
    // so `row_lanes.len() > 1` exercises both serial and pooled paths.
    // Small integer entries keep column-major and row-major sums bitwise identical.
    let n = if !T::IS_MPFR { 260 } else { 64 };
    let (mut colptr, mut rowval, mut nzval) = (vec![0usize], Vec::new(), Vec::new());
    for col in 0..n {
        for row in 0..=col {
            rowval.push(row);
            let v = match (row + col) % 4 {
                0 => T::one(),
                1 => -T::one(),
                2 => num::<T>(2),
                _ => -num::<T>(2),
            };
            nzval.push(v);
        }
        colptr.push(rowval.len());
    }
    let p = CscMatrix::new(n, n, colptr, rowval, nzval);
    let x1: Vec<T> = (0..n)
        .map(|i| match i % 5 {
            0 => T::one(),
            1 => -T::one(),
            2 => num::<T>(2),
            3 => -num::<T>(2),
            _ => num::<T>(3),
        })
        .collect();
    let x2: Vec<T> = (0..n)
        .map(|i| match i % 4 {
            0 => -num::<T>(2),
            1 => T::one(),
            2 => num::<T>(3),
            _ => -T::one(),
        })
        .collect();
    let mut ref1 = vec![T::zero(); n];
    let mut ref1_scaled = vec![T::zero(); n];
    let mut ref2 = vec![T::zero(); n];
    p.sym(MatrixTriangle::Triu)
        .symv(&mut ref1, &x1, T::one(), T::zero());
    p.sym(MatrixTriangle::Triu)
        .symv(&mut ref1_scaled, &x1, -num::<T>(2), T::zero());
    p.sym(MatrixTriangle::Triu)
        .symv(&mut ref2, &x2, -num::<T>(2), T::zero());

    let mut plan = SparseParallel::new_symmetric(&p, 0);
    let mut cones = CompositeCone::<T>::new(&[NonnegativeConeT(32768)]);
    for threads in [1, 2, 4] {
        cones.configure_threads(threads).unwrap();
        plan.configure(&p, cones.thread_pool());
        if threads > 1 {
            assert!(plan.row_lanes.len() > 1);
        }

        let dirty: Vec<T> = (0..n)
            .map(|i| match i % 4 {
                0 => T::nan(),
                1 => T::infinity(),
                2 => -T::infinity(),
                _ => num::<T>(999),
            })
            .collect();
        let mut y = dirty.clone();
        plan.symv(&p, MatrixTriangle::Triu, &mut y, &x1, T::one(), T::zero());
        same(&ref1, &y);

        let mut y1 = dirty.clone();
        let mut y2 = dirty;
        plan.symv_pair(
            &p,
            MatrixTriangle::Triu,
            [&mut y1, &mut y2],
            [&x1, &x2],
            -num::<T>(2),
            T::zero(),
        );
        same(&ref1_scaled, &y1);
        same(&ref2, &y2);
    }
}

#[test]
fn symv_beta_zero_overwrites_nonfinite_f64() {
    symv_beta_zero_overwrites_nonfinite::<f64>();
}

#[test]
fn symv_beta_zero_overwrites_nonfinite_mpfr256() {
    symv_beta_zero_overwrites_nonfinite::<sdpx_arithmetic::Bits256>();
}
