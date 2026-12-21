use super::*;
use sdpx_arithmetic::Bits128;

#[cfg(target_pointer_width = "64")]
#[test]
fn schur_positions_beyond_u32() {
    let start = u32::MAX as usize + 17;
    let mut high = Column {
        index: 100_000,
        entries: Vec::new(),
        sparse: false,
        schur_start: start,
        schur_positions: vec![7],
    };
    let low = Column {
        index: 11,
        entries: Vec::new(),
        sparse: false,
        schur_start: 8,
        schur_positions: vec![7],
    };
    // Either local column can have the higher global index after density sorting.
    assert_eq!(high.schur_position(&low, 0), start + 7);
    assert_eq!(low.schur_position(&high, 0), start + 7);
    high.schur_positions.clear();
    assert_eq!(high.schur_position(&low, 0), 5_000_050_011);
}

#[test]
fn dense_panels_are_lazy_and_reused() {
    fn check<T: FloatT>(batched: bool) {
        let side = 8;
        let rows = triangular_number(side);
        let a = CscMatrix::from(&vec![vec![T::one()]; rows]);
        let mut block = PsdBlock::new(side, &a, &(0..rows));
        block.columns[0].schur_positions = vec![0u32];
        block.Ginv = Matrix::identity(side);
        assert!(matches!(block.kind, PsdKind::Explicit(_)));
        assert!(block.kind.explicit().transform_lanes.is_empty());
        let mut value = T::zero();
        block.compute_schur(&a.nzval, |_, _, _, v| value = v);
        assert!((value - (rows as f64).as_T()).abs() < (1e-12).as_T());
        // The batched dense path keeps its panels in a lazily allocated lane
        // set that is reused in place; the sampled recovery workspace stays
        // empty so unrelated blocks never reserve it.
        assert!(matches!(block.kind, PsdKind::Explicit(_)));
        assert_eq!(
            block
                .kind
                .explicit()
                .transform_lanes
                .first()
                .map_or(0, |panels| panels.mat2c.data().len()),
            if batched { side * side } else { 0 }
        );
        let storage = block
            .kind
            .explicit()
            .transform_lanes
            .first()
            .map(|panels| panels.mat2c.data().as_ptr());
        block.compute_schur(&a.nzval, |_, _, _, v| assert_eq!(v, value));
        assert_eq!(
            block
                .kind
                .explicit()
                .transform_lanes
                .first()
                .map(|panels| panels.mat2c.data().as_ptr()),
            storage
        );
    }
    check::<f64>(true);
    check::<sdpx_arithmetic::Bits512>(false);
}

fn parallel_transform_lanes() -> usize {
    use std::sync::atomic::Ordering;
    super::PARALLEL_TRANSFORM_LANES.load(Ordering::Relaxed)
}

fn parallel_dot_lanes() -> usize {
    use std::sync::atomic::Ordering;
    super::PARALLEL_DOT_LANES.load(Ordering::Relaxed)
}

// The tiled dense dot must reproduce the serial store loop bit for bit, and
// must really run more than one lane. The block needs more left columns than
// one tile (256) for the split to trigger.
#[test]
fn dense_dot_tiles_match_the_serial_store_loop() {
    let side = 8;
    let rows = triangular_number(side);
    let columns = 300;
    let mut data = vec![vec![0.0; columns]; rows];
    for c in 0..columns {
        // Same support pattern, distinct values: keys may repeat, values must
        // not, or the columns collapse into one representative.
        data[c % rows][c] = 1.0 + c as f64;
        data[(c + 7) % rows][c] = 0.5;
    }
    let a = CscMatrix::from(&data);
    let mut block = PsdBlock::<f64>::new(side, &a, &(0..rows));
    for j in 0..side {
        for i in 0..side {
            block.Ginv[(i, j)] = 1.0 / (1 + i + j) as f64;
        }
    }
    let count = block.columns.len();
    assert!(count > 256, "fixture must exceed one tile, got {count}");
    for column in block.columns.iter_mut() {
        column.schur_positions = (0..count as u32).collect();
    }
    block.compute_schur(&a.nzval, |_, _, _, _| {});
    assert!(
        block.kind.explicit().dense_indices.len() > 256,
        "dense axis must tile"
    );
    let mut serial = vec![f64::NAN; triangular_number(count)];
    block.compute_schur_selected(
        &a.nzval,
        false,
        |b, a, _, v| serial[triangular_number(b) + a] = v,
        None,
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let lanes_before = parallel_dot_lanes();
    let mut packed = vec![f64::NAN; triangular_number(count)];
    block.compute_schur_packed(&a.nzval, false, &mut packed, Some(&pool), 0);
    assert_eq!(serial, packed);
    assert!(parallel_dot_lanes() > lanes_before);

    // The bounded assembler adds into the original global triangle.
    assert!(block.columns.iter().any(|c| c.sparse));
    for column in &mut block.columns {
        column.schur_positions.clear();
    }
    let mut expected = vec![0.25; triangular_number(count)];
    let mut actual = expected.clone();
    block.kind.explicit_mut().dense_vectors = Vec::new();
    block.kind.explicit_mut().transform_lanes = Vec::new();
    let mut work = TransformWorkspace::default();
    block.add_schur(&a.nzval, &mut expected, None, &mut work);
    assert!(!work.0.is_empty() && !work.1.is_empty());
    work.0.fill(f64::NAN);
    work.0.resize(work.0.len() + 13, f64::NAN);
    block.add_schur(&a.nzval, &mut actual, Some(&pool), &mut work);
    assert_eq!(actual, expected);
    assert!(
        block.kind.explicit().dense_vectors.is_empty()
            && block.kind.explicit().transform_lanes.is_empty()
    );
}

// The chunk-parallel dense transform must reproduce the serial chunk loop bit
// for bit, and must really use more than one lane for a multi-chunk block: the
// equivalence assertion below is worthless if the pooled call kept one lane.
#[test]
fn dense_transform_lanes_match_the_serial_chunk_loop() {
    let side = 8;
    let rows = triangular_number(side);
    let mut data = Vec::new();
    for c in 0..2 {
        // Two structurally distinct dense columns: every coordinate, then the
        // even ones. Equal columns would collapse into one representative.
        data.push(
            (0..rows)
                .map(|row| if row % (c + 1) == 0 { 1.0 } else { 0.0 })
                .collect::<Vec<f64>>(),
        );
    }
    let a = CscMatrix::from(&data);
    let mut block = PsdBlock::<f64>::new(side, &a, &(0..rows));
    for j in 0..side {
        for i in 0..side {
            block.Ginv[(i, j)] = 1.0 / (1 + i + j) as f64;
        }
    }
    let columns = block.columns.len();
    assert!(columns >= 2, "fixture needs two dense columns");
    for column in block.columns.iter_mut() {
        column.schur_positions = (0..columns as u32).collect();
    }
    // Warm the derived plans and row offsets the way an assembly does.
    block.compute_schur(&a.nzval, |_, _, _, _| {});
    assert!(
        block.kind.explicit().dense_indices.len() >= 2,
        "fixture must split chunks"
    );
    let mut serial = vec![f64::NAN; columns];
    block.compute_schur_selected(&a.nzval, false, |b, _, _, v| serial[b] = v, None);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let lanes_before = parallel_transform_lanes();
    let mut pooled = vec![f64::NAN; columns];
    block.compute_schur_selected(&a.nzval, false, |b, _, _, v| pooled[b] = v, Some(&pool));
    assert_eq!(serial, pooled);
    assert!(parallel_transform_lanes() > lanes_before);
}

fn prefer_condensed<T: FloatT>(
    p: &CscMatrix<T>,
    a: &CscMatrix<T>,
    cones: &CompositeCone<T>,
    settings: &CoreSettings<T>,
) -> bool {
    CondensedKKTSolver::auto_plan(p, a, cones, settings).0
}

// Repeated small PSD blocks share local column groups, while equality
// rows touch every variable. Dimensions are deliberately generic and
// chosen so charging a dense primal factor would reject this structure.
fn selector_local_problem(
    independent_orthant: Option<bool>,
) -> (CscMatrix<f64>, CscMatrix<f64>, CompositeCone<f64>) {
    let (groups, columns_per_group, side, equalities) = (10, 18, 10, 8);
    let n = groups * columns_per_group;
    let psd_rows = triangular_number(side);
    let all_psd_rows = 2 * groups * psd_rows;
    let nn_rows = match independent_orthant {
        None => 0,
        Some(true) => n,
        Some(false) => 1,
    };
    let mut kinds = vec![SupportedConeT::PSDTriangleConeT(side); 2 * groups];
    kinds.push(SupportedConeT::ZeroConeT(equalities));
    if nn_rows != 0 {
        kinds.push(SupportedConeT::NonnegativeConeT(nn_rows));
    }
    let mut colptr = vec![0];
    let mut rowval = Vec::new();
    for col in 0..n {
        let group = col / columns_per_group;
        let coordinate = col % columns_per_group;
        rowval.push(2 * group * psd_rows + coordinate);
        rowval.push((2 * group + 1) * psd_rows + coordinate);
        rowval.extend(all_psd_rows..all_psd_rows + equalities);
        if let Some(independent) = independent_orthant {
            rowval.push(all_psd_rows + equalities + if independent { col } else { 0 });
        }
        colptr.push(rowval.len());
    }
    let nzval = vec![1.; rowval.len()];
    let A = CscMatrix::new(
        all_psd_rows + equalities + nn_rows,
        n,
        colptr,
        rowval,
        nzval,
    );
    (CscMatrix::identity(n), A, CompositeCone::new(&kinds))
}

fn reordered_original_coordinates<T: FloatT>() {
    let (side, cols) = (4, 5);
    let kinds = [SupportedConeT::PSDTriangleConeT(side)];
    let mut cones = CompositeCone::new(&kinds);
    let rows = triangular_number(side);
    let lengths = [10, 1, 6, 2, 3];
    let mut data = vec![vec![T::zero(); cols]; rows];
    for j in 0..cols {
        for i in 0..lengths[j] {
            data[i][j] = ((i + j + 1) as f64 / 16.).as_T();
        }
    }
    let mut a = CscMatrix::from(&data);
    let p = CscMatrix::identity(cols);
    let settings = CoreSettings::<T>::default();
    let mut solver = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
    let psd = match &solver.blocks[0].scaling {
        Scaling::Psd(p) => p,
        _ => unreachable!(),
    };
    assert_eq!(
        psd.columns.iter().map(|c| c.index).collect::<Vec<_>>(),
        [1, 3, 4, 2, 0]
    );
    assert!(solver.reduced.kkt_matrix().check_format().is_ok());
    let (mut z, mut slack) = (vec![T::zero(); rows], vec![T::zero(); rows]);
    cones.unit_initialization(&mut z, &mut slack);
    for update in 0..2 {
        if update == 1 {
            a.nzval[0] = T::zero();
            data[0][0] = T::zero();
            solver = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
        }
        assert!(cones.update_scaling(&slack, &z, T::one()));
        assert!(solver.update(&cones, &settings));
        for j in 0..cols {
            for i in 0..=j {
                let expected = data
                    .iter()
                    .fold(if i == j { T::one() } else { T::zero() }, |sum, row| {
                        row[i].mul_add(row[j], sum)
                    });
                let kkt = solver.reduced.kkt_matrix();
                let got = kkt.nzval[schur_position(kkt, i, j)];
                assert!(
                    (got - expected).abs()
                        <= T::from_f64(4096.).unwrap() * T::epsilon() * (T::one() + expected.abs())
                );
            }
        }
    }
}
#[test]
fn reordered_coordinates_f64() {
    reordered_original_coordinates::<f64>();
}
#[test]
fn reordered_coordinates_256() {
    reordered_original_coordinates::<sdpx_arithmetic::Bits256>();
}
#[test]
fn reordered_coordinates_512() {
    reordered_original_coordinates::<sdpx_arithmetic::Bits512>();
}

#[test]
fn compact_panel_late_coordinates_and_changing_width() {
    check_compact_panel(8);
    check_compact_panel(80);
}

fn check_compact_panel(n: usize) {
    // The larger block exercises a full 256-row dot tile and its tail.
    let cols = if n >= 64 { 300 } else { 150 };
    let rows = triangular_number(n);
    let mut data = vec![vec![0.; cols]; rows];
    for j in 0..cols {
        let positions = if j < 64 {
            vec![0]
        } else if j < 128 {
            vec![1, 2]
        } else {
            vec![0, 3 + (j - 128) % 30, 35]
        };
        for i in positions {
            data[i][j] = (j + i + 1) as f64 / 17.;
        }
    }
    let mut a = CscMatrix::from(&data);
    let mut p = PsdBlock::new(n, &a, &(0..rows));
    for j in 0..n {
        for i in 0..n {
            p.Ginv[(i, j)] = if i == j {
                2.
            } else {
                0.1 / (1 + i.abs_diff(j)) as f64
            };
        }
    }
    for (b, c) in p.columns.iter_mut().enumerate() {
        c.schur_positions = (0..=b).map(|a| (triangular_number(b) + a) as u32).collect();
        c.sparse = false;
    }
    let mut previous_width = usize::MAX;
    for update in 0..2 {
        if update == 1 {
            for (j, c) in p.columns.iter_mut().enumerate() {
                if c.entries.len() == 1 {
                    a.nzval[c.entries[0].position] = 1.;
                }
                c.sparse = j % 7 == 0;
            }
        }
        p.kind.explicit_mut().coefficient_plan_valid = false;
        p.kind.explicit_mut().dense_vectors.fill(f64::NAN);
        let mut got = vec![f64::NAN; triangular_number(cols)];
        p.compute_schur(&a.nzval, |_, _, pos, v| got[pos] = v);
        assert!(p.kind.explicit().dense_indices.len() < previous_width);
        previous_width = p.kind.explicit().dense_indices.len();
        assert!(p.kind.explicit().dense_vectors.len() < rows * previous_width / 2);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            for skip in [false, true] {
                let mut generic = vec![f64::NAN; triangular_number(cols)];
                let mut accelerated = generic.clone();
                let mut plain = |_: usize, _: usize, pos: usize, v: f64| generic[pos] = v;
                p.compute_schur_dense_sink(
                    &a.nzval,
                    skip,
                    &mut SchurSink::Mapped(&mut plain, std::marker::PhantomData),
                    None,
                );
                let mut fast = |_: usize, _: usize, pos: usize, v: f64| accelerated[pos] = v;
                // SAFETY: both CPU features were checked above.
                unsafe {
                    p.compute_schur_dense_fma(
                        &a.nzval,
                        skip,
                        &mut SchurSink::Mapped(&mut fast, std::marker::PhantomData),
                        None,
                    );
                }
                for (plain, fast) in generic.iter().zip(&accelerated) {
                    assert_eq!(plain.to_bits(), fast.to_bits());
                }
            }
        }
        for b in 0..cols {
            let mut coeff = vec![0.; rows];
            for e in &p.columns[b].entries {
                coeff[triangular_number(e.j) + e.i] = a.nzval[e.position];
            }
            let mut m = Matrix::zeros((n, n));
            let mut tmp = Matrix::zeros((n, n));
            let mut out = Matrix::zeros((n, n));
            svec_to_mat(&mut m, &coeff);
            tmp.mul(&p.Ginv, &m, 1., 0.);
            out.mul(&tmp, &p.Ginv, 1., 0.);
            mat_to_svec(&mut coeff, &out);
            for left in 0..=b {
                let expected = p.columns[left].entries.iter().fold(0., |sum, e| {
                    a.nzval[e.position].mul_add(coeff[triangular_number(e.j) + e.i], sum)
                });
                assert!(
                    (got[triangular_number(b) + left] - expected).abs()
                        <= 1e-12 * (1. + expected.abs())
                );
            }
        }
    }
}

#[test]
fn equal_columns_reuse_matches_explicit_congruence_and_updates() {
    let n = 8;
    let cols = 139;
    let rows = triangular_number(n);
    let mut data = vec![vec![0.; cols]; rows];
    for j in 0..cols {
        for i in 0..rows {
            if (i + 3 * (j % 11)) % 7 < 3 {
                data[i][j] = ((i * 13 + (j % 11) * 3) % 17) as f64 / 19. - 0.4;
            }
        }
    }
    let mut A = CscMatrix::from(&data);
    let mut p = PsdBlock::new(n, &A, &(0..rows));
    for j in 0..n {
        for i in 0..n {
            p.Ginv[(i, j)] = if i == j {
                2.
            } else {
                0.1 / (1 + i.abs_diff(j)) as f64
            };
        }
    }
    for (b, c) in p.columns.iter_mut().enumerate() {
        c.schur_positions = (0..=b).map(|a| (triangular_number(b) + a) as u32).collect();
        c.sparse = b % 5 == 0;
    }
    for update in 0..2 {
        if update == 1 {
            for (i, v) in A.nzval.iter_mut().enumerate() {
                *v *= if i % 3 == 0 { 0. } else { 1.125 };
            }
            for (b, c) in p.columns.iter_mut().enumerate() {
                c.sparse = b % 11 == 0;
            }
        }
        let mut serial = vec![0.; triangular_number(cols)];
        p.kind.explicit_mut().coefficient_plan_valid = false;
        let groups = std::mem::take(&mut p.kind.explicit_mut().column_groups);
        p.compute_schur_selected(&A.nzval, false, |_, _, pos, v| serial[pos] = v, None);
        p.kind.explicit_mut().column_groups = groups;
        p.kind.explicit_mut().coefficient_plan_valid = false;
        let mut reused = serial.clone();
        reused.fill(f64::NAN);
        // Unwritten panel cells must never be read, even across A updates.
        p.kind.explicit_mut().dense_vectors.fill(f64::NAN);
        p.compute_schur_selected(&A.nzval, false, |_, _, pos, v| reused[pos] = v, None);
        if update == 0 {
            assert!(p.kind.explicit().dense_indices.len() < cols / 2);
        }
        assert_eq!(serial, reused);
        // Independent full matrix products, including symmetric packing.
        for b in 0..cols {
            let mut coeff = vec![0.; rows];
            for e in &p.columns[b].entries {
                coeff[triangular_number(e.j) + e.i] = A.nzval[e.position];
            }
            let mut mat = Matrix::zeros((n, n));
            svec_to_mat(&mut mat, &coeff);
            let mut tmp = Matrix::zeros((n, n));
            let mut out = Matrix::zeros((n, n));
            tmp.mul(&p.Ginv, &mat, 1., 0.);
            out.mul(&tmp, &p.Ginv, 1., 0.);
            mat_to_svec(&mut coeff, &out);
            for a in 0..=b {
                let expected: f64 = p.columns[a]
                    .entries
                    .iter()
                    .map(|e| A.nzval[e.position] * coeff[triangular_number(e.j) + e.i])
                    .sum();
                let got = reused[triangular_number(b) + a];
                assert!((got - expected).abs() <= 1e-12 * (1. + expected.abs()));
            }
        }
    }
}

fn streamed_exact_reuse<T: FloatT>() {
    let n = 3;
    let cols = 12;
    let rows = triangular_number(n);
    let mut data = vec![vec![T::one(); cols]; rows];
    // These collide in the f64 bucket at high precision but are not equal.
    data[0][1] += T::epsilon();
    let mut a = CscMatrix::from(&data);
    let mut p = PsdBlock::new(n, &a, &(0..rows));
    for i in 0..n {
        p.Ginv[(i, i)] = T::one();
    }
    for (b, c) in p.columns.iter_mut().enumerate() {
        c.sparse = false;
        c.schur_positions = (0..=b).map(|a| (triangular_number(b) + a) as u32).collect();
    }
    for update in 0..2 {
        if update == 1 {
            a.nzval[0] += T::one();
        }
        p.kind.explicit_mut().coefficient_plan_valid = false;
        let groups = std::mem::take(&mut p.kind.explicit_mut().column_groups);
        let mut expected = vec![T::zero(); triangular_number(cols)];
        p.compute_schur_selected(&a.nzval, false, |_, _, pos, v| expected[pos] = v, None);
        p.kind.explicit_mut().column_groups = groups;
        p.kind.explicit_mut().coefficient_plan_valid = false;
        let mut got = vec![T::nan(); expected.len()];
        p.compute_schur_selected(&a.nzval, false, |_, _, pos, v| got[pos] = v, None);
        assert_eq!(got, expected);
        assert!(p.kind.explicit().dense_indices.len() < cols / 2);
    }
}
#[test]
fn streamed_reuse_256() {
    streamed_exact_reuse::<sdpx_arithmetic::Bits256>();
}
#[test]
fn streamed_reuse_512() {
    streamed_exact_reuse::<sdpx_arithmetic::Bits512>();
}

#[test]
fn selector_prefers_local_psd_groups_with_global_equality_border() {
    let (mut P, mut A, cones) = selector_local_problem(None);
    let settings = CoreSettings::default();
    assert!(prefer_condensed(&P, &A, &cones, &settings));
    // Selection is invariant to coefficients, including all stored zeros.
    P.nzval.fill(0.);
    A.nzval.fill(0.);
    assert!(prefer_condensed(&P, &A, &cones, &settings));
}

#[test]
fn selector_counts_stored_edges_and_independent_orthant_rows() {
    let (P, mut A, cones) = selector_local_problem(None);
    let settings = CoreSettings::default();
    // One PSD block touching every column forces a dense primal clique.
    // The stored zero coefficients must still contribute to this graph.
    A.nzval.fill(0.);
    for col in 0..A.n {
        A.rowval[A.colptr[col]] = 0;
    }
    assert!(!prefer_condensed(&P, &A, &cones, &settings));

    let (_, A, cones) = selector_local_problem(None);
    let mut colptr = vec![0];
    let mut rowval = Vec::new();
    for col in 0..A.n {
        rowval.extend(0..=col);
        colptr.push(rowval.len());
    }
    let nzval = vec![0.; rowval.len()];
    let dense_P = CscMatrix::new(A.n, A.n, colptr, rowval, nzval);
    assert!(!prefer_condensed(&dense_P, &A, &cones, &settings));

    let (P, A, cones) = selector_local_problem(Some(true));
    assert!(prefer_condensed(&P, &A, &cones, &settings));
    let (P, A, cones) = selector_local_problem(Some(false));
    assert!(!prefer_condensed(&P, &A, &cones, &settings));
}

#[test]
fn selector_preserves_coarse_guards_and_dense_storage_comparison() {
    let (_, A, cones) = selector_local_problem(None);
    let settings = CoreSettings::default();
    assert!(!prefer_condensed(
        &CscMatrix::zeros((0, 0)),
        &CscMatrix::zeros((A.m, 0)),
        &cones,
        &settings
    ));
    // 300 columns each touching every 10x10 block: the congruences and
    // their inner products (m p^3 + m^2 p^2 / 2 per block) cost more than
    // factoring the 55x55 scaling blocks, so the augmented form wins.
    let psd_cones = cones.rng_cones.len() - 1;
    let mut rowval = Vec::new();
    let mut colptr = vec![0];
    for _ in 0..300 {
        rowval.extend((0..psd_cones).map(|k| cones.rng_cones[k].start));
        colptr.push(rowval.len());
    }
    let nnz = rowval.len();
    let wide = CscMatrix::new(A.m, 300, colptr, rowval, vec![1.; nnz]);
    assert!(!prefer_condensed(
        &CscMatrix::identity(wide.n),
        &wide,
        &cones,
        &settings
    ));
    let small = CompositeCone::new(&[SupportedConeT::PSDTriangleConeT(10)]);
    assert!(!prefer_condensed(
        &CscMatrix::identity(1),
        &CscMatrix::zeros((55, 1)),
        &small,
        &settings
    ));
    // A dense Schur is still worthwhile when its PSD block is much larger.
    let large = CompositeCone::new(&[SupportedConeT::PSDTriangleConeT(40)]);
    let A = CscMatrix::new(820, 20, (0..=20).collect(), (0..20).collect(), vec![1.; 20]);
    assert!(prefer_condensed(
        &CscMatrix::identity(20),
        &A,
        &large,
        &settings
    ));
}

fn mixed_operator<T: FloatT>() {
    let kinds = [
        SupportedConeT::PSDTriangleConeT(2),
        SupportedConeT::NonnegativeConeT(2),
        SupportedConeT::ZeroConeT(1),
        SupportedConeT::SecondOrderConeT(3),
    ];
    let mut cones = CompositeCone::new(&kinds);

    let mut P = CscMatrix::from(&[
        [T::from_f64(3.).unwrap(), T::from_f64(0.25).unwrap()],
        [T::zero(), T::from_f64(2.).unwrap()],
    ]);
    let mut A = CscMatrix::from(&[
        [T::one(), T::zero()],
        [T::from_f64(0.3).unwrap(), T::one()],
        [T::zero(), T::one()],
        [T::one(), T::from_f64(-0.5).unwrap()],
        [T::from_f64(0.25).unwrap(), T::one()],
        [T::one(), T::one()],
        [T::one(), T::from_f64(-0.25).unwrap()],
        [T::from_f64(0.5).unwrap(), T::one()],
        [T::one(), T::from_f64(0.5).unwrap()],
    ]);
    let conv = |v: &[f64]| {
        v.iter()
            .map(|&x| T::from_f64(x).unwrap())
            .collect::<Vec<_>>()
    };
    let mut s = conv(&[3., 0.2, 2., 1.3, 2.1, 0., 2., 0.2, 0.1]);
    let z = conv(&[1.5, -0.1, 2.5, 0.7, 1.2, 1., 3., -0.2, 0.1]);
    let mut settings = CoreSettings::<T>::default();
    settings.iterative_refinement_abstol = T::epsilon() * (1024.).as_T();
    settings.iterative_refinement_reltol = settings.iterative_refinement_abstol;
    let mut solver = CondensedKKTSolver::new(&P, &A, &kinds, &cones, &settings);
    let exact_x = conv(&[0.25, -0.5]);
    let exact_z = conv(&[0.5, -0.2, 0.25, 0.125, -0.25, 0.5, -0.25, 0.2, 0.1]);
    for update in 0..2 {
        if update != 0 {
            P.nzval[0] += T::from_f64(0.125).unwrap();
            A.nzval[0] *= T::from_f64(1.25).unwrap();
            s[0] += T::from_f64(0.25).unwrap();
            solver = CondensedKKTSolver::new(&P, &A, &kinds, &cones, &settings);
        }
        assert!(cones.update_scaling(&s, &z, T::one()));
        assert!(solver.update(&cones, &settings));
        let mut bx = vec![T::zero(); 2];
        let mut bz = vec![T::zero(); 9];
        let mut hz = vec![T::zero(); 9];
        let mut scratch = vec![T::zero(); 9];
        P.sym_up().symv(&mut bx, &exact_x, T::one(), T::zero());
        A.t().gemv(&mut bx, &exact_z, T::one(), T::one());
        A.gemv(&mut bz, &exact_x, T::one(), T::zero());
        cones.mul_Hs(&mut hz, &exact_z, &mut scratch);
        for (b, h) in bz.iter_mut().zip(hz) {
            *b -= h;
        }
        let rhs: Vec<T> = bx.iter().chain(&bz).copied().collect();
        let mut point = vec![T::zero(); rhs.len()];
        assert!(solver.solve_raw(&mut point, &rhs, &settings));
        let mut reused = vec![T::zero(); rhs.len()];
        let mut fresh = vec![T::zero(); rhs.len()];
        assert!(solver.residual(&mut reused, &rhs, &point, true).is_finite());
        assert!(solver.residual(&mut fresh, &rhs, &point, false).is_finite());
        let rounding_bound = T::epsilon() * (256.).as_T() * rhs.norm_inf().max(T::one());
        for (&a, &b) in reused.iter().zip(&fresh) {
            assert!((a - b).abs() <= rounding_bound);
        }
        // A changed point must not read the previous raw forward product.
        point[0] += (0.125).as_T();
        solver.workz.fill(T::infinity());
        assert!(solver.residual(&mut fresh, &rhs, &point, false).is_finite());
        solver.setrhs(&bx, &bz);
        let (mut x, mut z) = (vec![T::zero(); 2], vec![T::zero(); 9]);
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        // Independent original cone operator, not the cached inverse or S.
        let mut ex = bx.clone();
        let mut ez = bz.clone();
        P.sym_up().symv(&mut ex, &x, -T::one(), T::one());
        A.t().gemv(&mut ex, &z, -T::one(), T::one());
        A.gemv(&mut ez, &x, -T::one(), T::one());
        cones.mul_Hs(&mut scratch, &z, &mut solver.workh);
        for (e, h) in ez.iter_mut().zip(&scratch) {
            *e += *h;
        }
        let tolerance = settings.iterative_refinement_abstol
            + settings.iterative_refinement_reltol * bx.norm_inf().max(bz.norm_inf());
        assert!(ex.norm_inf().max(ez.norm_inf()) <= tolerance);

        for block in &mut solver.blocks {
            if let Scaling::Psd(p) = &mut block.scaling {
                for c in &mut p.columns {
                    c.sparse = true;
                }
            }
        }
        assert!(solver.assemble());
        let sparse = solver.reduced.kkt_matrix().nzval[..solver.schur_nnz].to_vec();
        for block in &mut solver.blocks {
            if let Scaling::Psd(p) = &mut block.scaling {
                for c in &mut p.columns {
                    c.sparse = false;
                }
            }
        }
        assert!(solver.assemble());
        assert!(
            solver.reduced.kkt_matrix().nzval[..solver.schur_nnz].norm_inf_diff(&sparse)
                <= settings.iterative_refinement_abstol * sparse.norm_inf()
        );
    }
}

#[test]
fn condensed_mixed_original_operator_f64() {
    mixed_operator::<f64>();
}
#[test]
fn condensed_mixed_original_operator_mpfr128() {
    mixed_operator::<Bits128>();
}

#[test]
fn streamed_schur_keeps_variable_height_blocks_and_clears_unused_columns() {
    use num_traits::{FromPrimitive, One, Zero};
    use sdpx_arithmetic::Scalar;
    type T = Bits128;
    let (n, count) = (32, 64);
    let kinds = vec![SupportedConeT::SecondOrderConeT(3); count];
    let mut cones = CompositeCone::<T>::new(&kinds);
    cones.configure_threads(4).unwrap();
    let mut p = CscMatrix::zeros((3 * count, n));
    for i in 0..count {
        for j in 0..n {
            if i % n == j {
                continue;
            }
            let one = T::one();
            let a0 = match i % 8 {
                0 => T::zero(),
                // Near proportionality suffices for the Gram but not for
                // residuals. The first two columns almost cancel below.
                2 => one / (one + one) + if j == 1 { T::epsilon() } else { T::zero() },
                4 => one,
                6 => -one,
                _ => T::from_usize(j + 1).unwrap(),
            };
            if !a0.is_zero() {
                p.set_entry((3 * i, j), a0);
            }
            p.set_entry((3 * i + 1, j), one);
            p.set_entry((3 * i + 2, j), T::from_usize(i + j + 1).unwrap());
        }
    }
    let settings = CoreSettings::<T>::default();
    let mut kkt = CondensedKKTSolver::new(&CscMatrix::identity(n), &p, &kinds, &cones, &settings);
    let (mut s, mut z) = (vec![T::zero(); 3 * count], vec![T::zero(); 3 * count]);
    cones.unit_initialization(&mut z, &mut s);
    assert!(cones.update_scaling(&s, &z, T::one()));
    assert!(kkt.update(&cones, &settings));
    let reference = kkt.reduced.kkt_matrix().nzval[..kkt.schur_nnz].to_vec();
    let panel = kkt.eliminated.as_mut().unwrap().soc_panel.as_mut().unwrap();
    assert_eq!(panel.k, 5 * count / 2);
    assert!(panel.uniform_dim.is_none());
    // Odd capacity splits neither a two-row nor a three-row block.
    panel.b_rows = vec![T::one(); 13 * n];
    for _ in 0..2 {
        assert!(kkt.assemble());
        assert_eq!(kkt.reduced.kkt_matrix().nzval[..kkt.schur_nnz], reference);
        let panel = kkt.eliminated.as_ref().unwrap().soc_panel.as_ref().unwrap();
        assert_eq!(panel.b_rows.len(), 13 * n);
    }

    // Force a tiny window before the first update. Rank-two blocks read A
    // directly, while the interleaved full SOC blocks reuse worker scratch.
    let mut direct =
        CondensedKKTSolver::new(&CscMatrix::identity(n), &p, &kinds, &cones, &settings);
    assert_eq!(direct.schur_nnz, triangular_number(n));
    direct.eliminated = Some(EliminatedRows::new(
        &direct.blocks,
        &direct.owned_a().nzval,
        |i, j| triangular_number(j) + i,
        None,
    ));
    let panel = direct
        .eliminated
        .as_mut()
        .unwrap()
        .soc_panel
        .as_mut()
        .unwrap();
    panel.a_rows.clear();
    panel.b_rows = vec![T::infinity(); 13 * n];
    for _ in 0..2 {
        assert!(direct.update(&cones, &settings));
        assert_eq!(
            direct.reduced.kkt_matrix().nzval[..direct.schur_nnz],
            reference
        );
        let panel = direct
            .eliminated
            .as_ref()
            .unwrap()
            .soc_panel
            .as_ref()
            .unwrap();
        assert!(panel.a_rows.is_empty());
        assert_eq!(panel.b_rows.len(), 13 * n);
    }

    // A near-dependence is valid for the Gram but not for checking a
    // Newton direction. Poison the compressed rows after factorization.
    assert!(kkt.exact_forward(&p));
    let panel = kkt.eliminated.as_mut().unwrap().soc_panel.as_mut().unwrap();
    panel.a_rows.fill(T::infinity());
    let mut point = vec![T::zero(); n + p.m];
    point[0] = T::one();
    point[1] = -T::one();
    let mut rhs = vec![T::one(); point.len()];
    rhs[n + 6] = T::zero();
    let mut expected = rhs[n..].to_vec();
    p.gemv(&mut expected, &point[..n], T::one(), -T::one());
    assert!(!expected[6].is_zero());
    assert!(kkt.recover_rhs(&p, &mut point, &rhs));
    assert_eq!(kkt.workz, expected);
    let mut reused = vec![T::zero(); rhs.len()];
    let mut fresh = reused.clone();
    assert!(kkt.residual(&mut reused, &rhs, &point, true).is_finite());
    assert!(kkt.residual(&mut fresh, &rhs, &point, false).is_finite());
    assert_eq!(reused, fresh);
    point[1] = T::one();
    kkt.workz.fill(T::infinity());
    assert!(kkt.residual(&mut fresh, &rhs, &point, false).is_finite());
    assert_ne!(reused, fresh);
}

#[test]
fn condensed_panel_only_soc_rows() {
    // Two eliminated SOCs over the same two columns: both columns are dense,
    // so every virtual row lies in the panel and reaches the Gram only
    // through `cells`.
    let kinds = [
        SupportedConeT::PSDTriangleConeT(2),
        SupportedConeT::SecondOrderConeT(10),
        SupportedConeT::SecondOrderConeT(10),
    ];
    let mut cones = CompositeCone::<f64>::new(&kinds);
    let m = 23;
    let P = CscMatrix::from(&[[3., 0.25], [0., 2.]]);
    let mut nzval: Vec<f64> = (0..m).map(|i| 1. + 0.1 * i as f64).collect();
    nzval.extend((0..m).map(|i| 0.5 - 0.03 * i as f64));
    let A = CscMatrix::new(m, 2, vec![0, m, 2 * m], (0..m).chain(0..m).collect(), nzval);
    let mut s = vec![3., 0.2, 2.];
    let mut z = vec![1.5, -0.1, 2.5];
    for k in 0..2 {
        s.push(2. + k as f64);
        s.extend((0..9).map(|i| 0.1 * (i as f64 - 4.)));
        z.push(1.5 + k as f64);
        z.extend((0..9).map(|i| 0.05 * (4. - i as f64)));
    }
    let settings = CoreSettings::<f64>::default();
    let mut solver = CondensedKKTSolver::new(&P, &A, &kinds, &cones, &settings);
    assert!(cones.update_scaling(&s, &z, 1.));
    assert!(solver.update(&cones, &settings));
    let exact_x = [0.25, -0.5];
    let exact_z: Vec<f64> = (0..m).map(|i| 0.1 * (i % 5) as f64 - 0.2).collect();
    let (mut bx, mut bz) = (vec![0.; 2], vec![0.; m]);
    let (mut hz, mut scratch) = (vec![0.; m], vec![0.; m]);
    P.sym_up().symv(&mut bx, &exact_x, 1., 0.);
    A.t().gemv(&mut bx, &exact_z, 1., 1.);
    A.gemv(&mut bz, &exact_x, 1., 0.);
    cones.mul_Hs(&mut hz, &exact_z, &mut scratch);
    for (b, h) in bz.iter_mut().zip(hz) {
        *b -= h;
    }
    let rhs: Vec<f64> = bx.iter().chain(&bz).copied().collect();
    let mut point = vec![0.; rhs.len()];
    assert!(solver.solve_raw(&mut point, &rhs, &settings));
    for (got, want) in point.iter().zip(exact_x.iter().chain(&exact_z)) {
        assert!((got - want).abs() < 1e-8, "{got} vs {want}");
    }
}

fn ore_phase_coordinates<T: FloatT>() {
    let kinds = [SupportedConeT::OpRelEntropyConeT(1)];
    let mut cones = CompositeCone::new(&kinds);
    let (mut s, mut z) = (vec![T::zero(); 3], vec![T::zero(); 3]);
    cones.unit_initialization(&mut z, &mut s);
    assert!(cones.update_scaling(&s, &z, T::one()));
    let a = CscMatrix::from(&[[(0.5).as_T()], [(-0.25).as_T()], [(0.75).as_T()]]);
    let settings = CoreSettings {
        static_regularization_enable: false,
        ..CoreSettings::<T>::default()
    };
    let mut kkt = CondensedKKTSolver::new(&CscMatrix::identity(1), &a, &kinds, &cones, &settings);
    assert!(kkt.update(&cones, &settings));
    let known: Vec<T> = [0.125, 0.25, -0.125, 0.375].map(|v| v.as_T()).to_vec();
    let mut rhs = vec![T::zero(); known.len()];
    kkt.residual(&mut rhs, &vec![T::zero(); known.len()], &known, false);
    rhs.negate();
    kkt.setrhs(&rhs[..1], &rhs[1..]);
    let mut recovered = vec![T::zero(); known.len()];
    let (x, z) = recovered.split_at_mut(1);
    assert!(kkt.solve(Some(x), Some(z), &settings));
    let tolerance = T::epsilon() * (4096.).as_T();
    for (&got, &want) in recovered.iter().zip(&known) {
        assert!((got - want).abs() <= tolerance);
    }
    let mut error = vec![T::zero(); known.len()];
    assert!(kkt.residual(&mut error, &rhs, &recovered, false) <= tolerance);
}

#[test]
fn condensed_ore_phase_coordinates_f64() {
    ore_phase_coordinates::<f64>();
}

#[test]
fn condensed_ore_phase_coordinates_mpfr128() {
    ore_phase_coordinates::<Bits128>();
}

fn ore_elim_matches_exact_kkt<T: FloatT>(n_mat: usize, rank: usize, sparse_schur: bool) {
    let m = triangular_number(n_mat);
    let ore = if rank == 0 {
        SupportedConeT::OpRelEntropyConeT(n_mat)
    } else {
        SupportedConeT::OpRelEntropyLimitConeT(n_mat, rank)
    };
    let dim = ore.nvars();
    let kinds = [ore, SupportedConeT::NonnegativeConeT(2)];
    let mut cones = CompositeCone::<T>::new(&kinds);
    let (mut s, mut z) = (vec![T::zero(); dim + 2], vec![T::zero(); dim + 2]);
    cones.unit_initialization(&mut z, &mut s);
    // Perturb off-diagonal entries of X, Y, T while keeping s strictly interior.
    for j in 0..n_mat {
        for i in 0..j {
            let k = j * (j + 1) / 2 + i;
            let eps = (0.03 * ((i + 2 * j + 1) as f64) / (n_mat as f64)).as_T();
            s[k] += eps;
            let side = n_mat - rank;
            if j < side {
                let offset = m + rank * side + k;
                s[offset] += eps * (0.5).as_T();
                s[offset + triangular_number(side)] -= eps * (0.4).as_T();
            }
        }
    }
    for i in 0..rank * (n_mat - rank) {
        s[m + i] = (0.01 * ((i % 5) as f64 - 2.)).as_T();
    }
    let mu = (0.37).as_T();
    assert!(cones.update_scaling(&s, &z, mu));
    // Verify Hs * Hs⁻¹ = I on the ORE cone directly.
    {
        let mut probe_cone = cones.iter_mut();
        let c = probe_cone.next().unwrap();
        let probe: Vec<T> = (0..dim)
            .map(|i| ((((i * 17 + 3) % 13) as f64 - 6.0) * 0.1).as_T())
            .collect();
        let mut inv = vec![T::zero(); dim];
        let mut back = vec![T::zero(); dim];
        match &*c {
            SupportedCone::OpRelEntropyCone(o) => o.hs_inv_prod(&mut inv, &probe),
            SupportedCone::OpRelEntropyLimitCone(o) => {
                let mut snapshot = OpRelEntropyLimitCone::new(n_mat, rank);
                snapshot.copy_scaling_from(o);
                snapshot.hs_inv_prod(&mut inv, &probe);
            }
            _ => unreachable!(),
        }
        c.mul_Hs(&mut back, &inv, &mut []);
        let tol = T::epsilon() * (4096.).as_T();
        for (&got, &want) in back.iter().zip(&probe) {
            assert!((got - want).abs() <= tol * (T::one() + want.abs()));
        }
    }
    let n_vars = if sparse_schur { 8 } else { 6 };
    let ore_cols = if sparse_schur { 5 } else { n_vars };
    let mut colptr = vec![0usize];
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    for col in 0..n_vars {
        if col < ore_cols {
            let end = if rank > 0 && col == 0 { m } else { dim };
            for r in (col..end).step_by(3) {
                rowval.push(r);
                let val = (((col * 7 + r * 5 + 1) % 11) as f64 - 5.0) * 0.25;
                nzval.push(val.as_T());
            }
        }
        if col >= ore_cols.saturating_sub(1) {
            rowval.push(dim + (col % 2));
            nzval.push((1.0 + 0.1 * col as f64).as_T());
        }
        colptr.push(rowval.len());
    }
    let a = CscMatrix::new(dim + 2, n_vars, colptr, rowval, nzval);
    let p = CscMatrix::identity(n_vars);
    let settings = CoreSettings {
        static_regularization_enable: false,
        ..CoreSettings::<T>::default()
    };
    let mut kkt = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
    assert!(matches!(kkt.blocks[0].scaling, Scaling::OreElim(_)));
    assert!(kkt.retained_rows.is_empty());
    assert!(kkt.update(&cones, &settings));
    let known: Vec<T> = (0..n_vars + dim + 2)
        .map(|i| ((((i * 13 + 5) % 17) as f64 - 8.0) * 0.125).as_T())
        .collect();
    let mut rhs = vec![T::zero(); known.len()];
    kkt.residual(&mut rhs, &vec![T::zero(); known.len()], &known, false);
    rhs.negate();
    kkt.setrhs(&rhs[..n_vars], &rhs[n_vars..]);
    let mut recovered = vec![T::zero(); known.len()];
    let (x, z) = recovered.split_at_mut(n_vars);
    assert!(kkt.solve(Some(x), Some(z), &settings));
    let tolerance = T::epsilon() * (16384.).as_T();
    for (&got, &want) in recovered.iter().zip(&known) {
        assert!(
            (got - want).abs() <= tolerance * (T::one() + want.abs()),
            "n={n_mat} sparse={sparse_schur} got={got:?} want={want:?}"
        );
    }
    let mut error = vec![T::zero(); known.len()];
    assert!(kkt.residual(&mut error, &rhs, &recovered, false) <= tolerance);
}

#[test]
fn condensed_ore_elim_matches_exact_kkt_f64() {
    ore_elim_matches_exact_kkt::<f64>(4, 0, false);
    ore_elim_matches_exact_kkt::<f64>(6, 0, true);
    // 3m > 64, so the original BLAS path is exercised as well.
    ore_elim_matches_exact_kkt::<f64>(7, 0, true);
}

#[test]
fn condensed_ore_elim_matches_exact_kkt_mpfr128() {
    ore_elim_matches_exact_kkt::<Bits128>(4, 0, false);
    ore_elim_matches_exact_kkt::<Bits128>(6, 0, true);
}

#[test]
fn condensed_limit_elimination_matches_exact_kkt() {
    ore_elim_matches_exact_kkt::<Bits128>(5, 2, false);
    ore_elim_matches_exact_kkt::<Bits128>(8, 2, true);
    ore_elim_matches_exact_kkt::<Bits128>(6, 5, true);
}

#[test]
fn structural_psd_blocks_remain_sparse_with_global_equalities() {
    let types = [
        SupportedConeT::PSDTriangleConeT(3),
        SupportedConeT::PSDTriangleConeT(3),
        SupportedConeT::ZeroConeT(1),
    ];
    let cones = CompositeCone::new(&types);
    let P = CscMatrix::new(
        4,
        4,
        vec![0, 1, 2, 4, 5],
        vec![0, 1, 0, 2, 3],
        vec![1., 1., 0., 1., 1.],
    );
    let A = CscMatrix::from(&[
        [1., 0., 0., 0.],
        [1., 1., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 1., 1.],
        [0., 0., 0., 1.],
        [0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [0., 0., 0., 0.],
        [1., 1., 1., 1.],
    ]);
    let solver = CondensedKKTSolver::new(&P, &A, &types, &cones, &CoreSettings::default());
    // Two 2x2 primal cliques plus one explicitly stored P edge, even zero.
    assert_eq!(solver.schur_nnz, 7);
    assert_eq!(solver.retained_rows, vec![12]);
    let kkt = solver.reduced.kkt_matrix();
    assert_eq!(kkt.rowval[kkt.colptr[3]..kkt.colptr[4]], [2, 3]);
    let Scaling::Psd(block) = &solver.blocks[1].scaling else {
        unreachable!()
    };
    let cols = &block.columns;
    assert_eq!(cols[1].schur_position(&cols[0], 0), kkt.colptr[3]);
}

#[test]
fn condensed_dependent_equalities_keep_bordered_refinement() {
    use crate::solver::{DefaultSolver, IPSolver, SolverStatus};
    for scale in [0.01, 1., 100.] {
        let P = CscMatrix::identity(3);
        let A = CscMatrix::from(&[
            [0., scale, scale],
            [0., scale, -scale],
            [scale, 2. * scale, -scale],
            [2. * scale, -scale, 3. * scale],
            [0., 0., 0.],
            [0., 0., 0.],
            [0., 0., 0.],
            [0., 0., 0.],
        ]);
        let b = [scale, scale, scale, scale, 1., 0., 1., 1.];
        let kinds = [
            SupportedConeT::ZeroConeT(4),
            SupportedConeT::PSDTriangleConeT(2),
            SupportedConeT::NonnegativeConeT(1),
        ];
        let settings = CoreSettings {
            verbose: false,
            kkt_form: "condensed".to_string(),
            ..CoreSettings::default()
        };
        let mut solver = DefaultSolver::new(&P, &[0.; 3], &A, &b, &kinds, settings).unwrap();
        solver.solve();
        assert_eq!(
            solver.solution.status,
            SolverStatus::PrimalInfeasible,
            "scale {scale}"
        );
        let mut atz = vec![0.; 3];
        A.t().gemv(&mut atz, &solver.solution.z, 1., 0.);
        assert!(atz.norm_inf() <= 1e-8 * solver.solution.z.norm_inf());
        assert!(b.dot(&solver.solution.z) < 0.);
    }
}

#[test]
fn forced_condensed_constant_program_keeps_public_contract() {
    use crate::solver::{DefaultSolver, IPSolver, SolverStatus};
    let kinds = [
        SupportedConeT::ZeroConeT(1),
        SupportedConeT::NonnegativeConeT(1),
        SupportedConeT::PSDTriangleConeT(2),
    ];
    let settings = CoreSettings {
        verbose: false,
        kkt_form: "condensed".to_string(),
        ..CoreSettings::default()
    };
    let mut solver = DefaultSolver::new(
        &CscMatrix::<f64>::zeros((0, 0)),
        &[],
        &CscMatrix::zeros((5, 0)),
        &[0., 1., 1., 0., 1.],
        &kinds,
        settings,
    )
    .unwrap();
    solver.solve();
    assert_eq!(solver.solution.status, SolverStatus::Solved);
    assert!(solver.solution.x.is_empty());
}

#[test]
fn condensed_panel_only_psd2_rows_and_forward_gemv() {
    fn run<T: FloatT>() {
        let n_cones = 16usize;
        let n = 6usize;
        let m = 2 + n_cones * 3;
        let mut kinds = vec![SupportedConeT::NonnegativeConeT(2)];
        kinds.extend(std::iter::repeat_n(
            SupportedConeT::PSDTriangleConeT(2),
            n_cones,
        ));
        let mut cones = CompositeCone::<T>::new(&kinds);
        cones.configure_threads(2).unwrap();
        let (mut s, mut z) = (vec![T::zero(); m], vec![T::zero(); m]);
        cones.unit_initialization(&mut z, &mut s);
        for (i, v) in s.iter_mut().enumerate() {
            *v += T::from_f64(0.1 + 0.03 * ((i * 5) % 7) as f64).unwrap();
        }
        for (i, v) in z.iter_mut().enumerate() {
            *v += T::from_f64(0.2 + 0.02 * ((i * 3) % 5) as f64).unwrap();
        }
        assert!(cones.update_scaling(&s, &z, T::one()));
        let p = CscMatrix::<T>::identity(n);
        let mut rows = vec![vec![T::zero(); n]; m];
        for (r, row) in rows.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = T::from_f64((((r * 7 + c * 13) % 19) as f64 - 9.0) * 0.125).unwrap();
            }
        }
        let a = CscMatrix::from(&rows);
        let settings = CoreSettings::<T>::default();
        let mut kkt = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
        assert!(kkt.update(&cones, &settings));
        // Every PSD(2) block was routed into the batched elimination panel.
        let elim = kkt.eliminated.as_ref().expect("eliminated panel built");
        let soc = elim.soc_panel.as_ref().expect("PSD2 panel active");
        assert_eq!(soc.blocks.len(), n_cones);
        assert_eq!(soc.k, n_cones * 3);
        let exact_x: Vec<T> = (0..n)
            .map(|i| T::from_f64(0.25 * (i as f64 + 1.0)).unwrap())
            .collect();
        let probe_z: Vec<T> = (0..m)
            .map(|i| T::from_f64((((i * 11) % 17) as f64 - 8.0) * 0.0625).unwrap())
            .collect();
        let mut bx = vec![T::zero(); n];
        let mut bz = vec![T::zero(); m];
        let mut hs = vec![T::zero(); m];
        let mut scratch = vec![T::zero(); m];
        p.sym_up().symv(&mut bx, &exact_x, T::one(), T::zero());
        a.t().gemv(&mut bx, &probe_z, T::one(), T::one());
        a.gemv(&mut bz, &exact_x, T::one(), T::zero());
        cones.mul_Hs(&mut hs, &probe_z, &mut scratch);
        for (b, h) in bz.iter_mut().zip(&hs) {
            *b -= *h;
        }
        let (mut got_x, mut got_z) = (vec![T::zero(); n], vec![T::zero(); m]);
        kkt.setrhs(&bx, &bz);
        assert!(kkt.solve(Some(&mut got_x), Some(&mut got_z), &settings));
        let tol = T::epsilon() * T::from_f64(4096.0).unwrap();
        assert!(
            got_x.norm_inf_diff(&exact_x) <= tol,
            "x diff = {}",
            got_x.norm_inf_diff(&exact_x)
        );
        assert!(
            got_z.norm_inf_diff(&probe_z) <= tol,
            "z diff = {}",
            got_z.norm_inf_diff(&probe_z)
        );
    }
    run::<f64>();
    run::<sdpx_arithmetic::Bits128>();
}

#[test]
fn batched_mpfr_dense_psd_schur_matches_serial_and_pooled() {
    use num_traits::{FromPrimitive, One, Zero};
    use sdpx_arithmetic::Scalar;
    type T = sdpx_arithmetic::Bits256;
    // Order 16 (svec=136 >= 64) with 28 dense columns (>= 24) exercises
    // `use_batched_mpfr` + cached constant `A_blk` + `xgemm_upper_exact`.
    let p_dim = 16usize;
    let svec_n = triangular_number(p_dim);
    let n = 28usize;
    let kinds = [SupportedConeT::PSDTriangleConeT(p_dim)];
    let mut cones_s = CompositeCone::<T>::new(&kinds);
    let mut cones_p = CompositeCone::<T>::new(&kinds);
    cones_p.configure_threads(2).unwrap();
    let (mut s, mut z) = (vec![T::zero(); svec_n], vec![T::zero(); svec_n]);
    cones_s.unit_initialization(&mut z, &mut s);
    for i in 0..svec_n {
        let delta = T::from_f64(0.01 * ((i * 7) % 11) as f64).unwrap();
        s[i] += delta;
        z[i] += delta * T::from_f64(1.5).unwrap();
    }
    assert!(cones_s.update_scaling(&s, &z, T::one()));
    assert!(cones_p.update_scaling(&s, &z, T::one()));
    let p = CscMatrix::<T>::identity(n);
    let mut rows = vec![vec![T::zero(); n]; svec_n];
    for (r, row) in rows.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            if (r + c) % 3 != 0 {
                *v = T::from_f64((((r * 5 + c * 11) % 23) as f64 - 11.0) * 0.125).unwrap();
            }
        }
    }
    let a = CscMatrix::from(&rows);
    let settings = CoreSettings::<T>::default();
    let mut kkt_s = CondensedKKTSolver::new(&p, &a, &kinds, &cones_s, &settings);
    let mut kkt_p = CondensedKKTSolver::new(&p, &a, &kinds, &cones_p, &settings);
    assert!(kkt_s.update(&cones_s, &settings));
    assert!(kkt_p.update(&cones_p, &settings));
    assert_eq!(
        kkt_s.reduced.kkt_matrix().nzval[..kkt_s.schur_nnz],
        kkt_p.reduced.kkt_matrix().nzval[..kkt_p.schur_nnz]
    );
    // Small/medium MPFR blocks stay on `parallel_schur_tiles`; verify direct
    // `compute_schur_dense_mpfr` (serial + pooled) matches bitwise-identically.
    let mut ref_schur = vec![T::zero(); kkt_s.schur_nnz];
    for i in 0..kkt_s.schur_nnz {
        ref_schur[i] = kkt_s.reduced.kkt_matrix().nzval[i];
    }
    // Subtract P = I on diagonal so `ref_schur` holds pure PSD Schur `Aᵀ Hs⁻¹ A`.
    for col in 0..n {
        let diag_pos = kkt_s.reduced.kkt_matrix().colptr[col + 1] - 1;
        ref_schur[diag_pos] -= T::one();
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let Scaling::Psd(blk) = &mut kkt_p.blocks[0].scaling else {
        unreachable!()
    };
    assert!(
        !blk.kind.explicit().mpfr_a_ready,
        "small MPFR block should stay on tile path"
    );
    let mut serial_batched = vec![T::zero(); kkt_s.schur_nnz];
    blk.compute_schur_dense_mpfr(
        &a.nzval,
        false,
        |_b, _a, pos, v| serial_batched[pos] = v,
        None,
        0,
    );
    assert!(
        blk.kind.explicit().mpfr_a_ready,
        "expected cached MPFR A_blk after direct call"
    );
    let mut pooled_batched = vec![T::zero(); kkt_s.schur_nnz];
    blk.compute_schur_dense_mpfr(
        &a.nzval,
        false,
        |_b, _a, pos, v| pooled_batched[pos] = v,
        Some(&pool),
        0,
    );
    assert_eq!(serial_batched, pooled_batched);
    let schur_tol = T::epsilon() * T::from_f64(256.0).unwrap() * (T::one() + ref_schur.norm_inf());
    assert!(
        serial_batched.norm_inf_diff(&ref_schur) <= schur_tol,
        "batched MPFR Schur diff = {} > {}",
        serial_batched.norm_inf_diff(&ref_schur),
        schur_tol
    );
    let exact_x: Vec<T> = (0..n)
        .map(|i| T::from_f64(0.1 * (i as f64 + 1.0)).unwrap())
        .collect();
    let probe_z: Vec<T> = (0..svec_n)
        .map(|i| T::from_f64((((i * 3) % 13) as f64 - 6.0) * 0.0625).unwrap())
        .collect();
    let (mut bx, mut bz, mut hs, mut scratch) = (
        vec![T::zero(); n],
        vec![T::zero(); svec_n],
        vec![T::zero(); svec_n],
        vec![T::zero(); svec_n],
    );
    p.sym_up().symv(&mut bx, &exact_x, T::one(), T::zero());
    a.t().gemv(&mut bx, &probe_z, T::one(), T::one());
    a.gemv(&mut bz, &exact_x, T::one(), T::zero());
    cones_p.mul_Hs(&mut hs, &probe_z, &mut scratch);
    for (b, h) in bz.iter_mut().zip(&hs) {
        *b -= *h;
    }
    let (mut got_x, mut got_z) = (vec![T::zero(); n], vec![T::zero(); svec_n]);
    kkt_p.setrhs(&bx, &bz);
    assert!(kkt_p.solve(Some(&mut got_x), Some(&mut got_z), &settings));
    let tol = T::epsilon() * T::from_f64(65536.0).unwrap();
    assert!(got_x.norm_inf_diff(&exact_x) <= tol);
    assert!(got_z.norm_inf_diff(&probe_z) <= tol);
}

#[test]
fn dominant_soc_stays_in_the_border() {
    let n = 256;
    let side = 8;
    let rows = triangular_number(side);
    let mut kinds = vec![SupportedConeT::PSDTriangleConeT(side); n / 2];
    kinds.push(SupportedConeT::SecondOrderConeT(3));
    kinds.push(SupportedConeT::SecondOrderConeT(3));
    let cones = CompositeCone::new(&kinds);
    let p = CscMatrix::<f64>::identity(n);
    let mut ptr = vec![0];
    let mut ix = vec![];
    let start = n / 2 * rows;
    for j in 0..n {
        ix.push((j / 2) * rows + (j % 2));
        ix.push(start + 1 + (j % 2));
        if j < 2 {
            // Both rows of the second SOC touch both columns. Count columns once.
            ix.extend([start + 4, start + 5]);
        }
        ptr.push(ix.len());
    }
    let a = CscMatrix::new(start + 6, n, ptr, ix.clone(), vec![0.; ix.len()]);
    let (degrees, _, border) = selector::schur_degrees(&p, &a, &cones);
    assert_eq!(border, Some(n / 2));
    assert_eq!(&degrees[n / 2..], &[0, 2]);
    let settings = CoreSettings::default();
    let plan = CondensedKKTSolver::auto_plan(&p, &a, &cones, &settings);
    assert_eq!(plan, (true, Some(n / 2)));
    let kkt =
        CondensedKKTSolver::new_with_operator(&p, &a, &kinds, &cones, &settings, None, plan.1);
    assert_eq!(kkt.retained_indices, [n / 2]);
    assert_eq!(kkt.retained_rows, [start, start + 1, start + 2]);
    let pattern = sparse_schur_pattern(&p, &kkt.blocks, false).unwrap();
    assert_eq!(pattern.1.len(), 3 * n / 2);
    // An already dense P removes any benefit from retaining this SOC.
    let dense = CscMatrix::from(&vec![vec![1.; n]; n]);
    let (degrees, _, border) = selector::schur_degrees(&dense, &a, &cones);
    assert_eq!(border, None);
    assert_eq!(&degrees[n / 2..], &[n, 2]);
}

#[test]
fn tall_orthant_only_condenses_for_supported_shapes() {
    use num_traits::Zero;
    type F = sdpx_arithmetic::Bits256;
    let (m, n) = (512, 32);
    let p = CscMatrix::<F>::zeros((n, n));
    let cones = CompositeCone::new(&[SupportedConeT::NonnegativeConeT(m)]);
    let s = CoreSettings::default();
    let make = |width: usize| {
        CscMatrix::new(
            m,
            n,
            (0..=n).map(|i| i * width).collect(),
            (0..n).flat_map(|_| 0..width).collect(),
            vec![F::zero(); n * width],
        )
    };
    let a = make(m / 2);
    assert_eq!(selector::auto_plan(&p, &a, &cones, &s), (true, None));
    assert!(!prefer_condensed(&p, &make(m / 2 - 1), &cones, &s));
    assert!(!prefer_condensed(&CscMatrix::identity(n), &a, &cones, &s));
    let s = CoreSettings {
        direct_solve_method: "qdldl".into(),
        ..s
    };
    assert!(!prefer_condensed(&p, &a, &cones, &s));
}

#[test]
fn tall_orthant_uses_the_structural_union_not_row_density() {
    fn check<T: FloatT>(n: usize) {
        let m = 8 * n;
        let groups = n / 8;
        let p = CscMatrix::<T>::zeros((n, n));
        let cones = CompositeCone::new(&[SupportedConeT::NonnegativeConeT(m)]);
        let s = CoreSettings::default();
        // Same row degrees: clique vs a ring of mutually adjacent groups.
        let make = |clique: bool| {
            let mut ptr = vec![0];
            let mut row = Vec::new();
            for j in 0..n {
                for i in 0..m {
                    let (a, b) = (i % groups, i / groups % groups);
                    let second = if clique || a == b {
                        b
                    } else {
                        (a + 1) % groups
                    };
                    if j / 8 == a || j / 8 == second {
                        row.push(i);
                    }
                }
                ptr.push(row.len());
            }
            let values = vec![T::zero(); row.len()];
            CscMatrix::new(m, n, ptr, row, values)
        };
        let (clique, ring) = (make(true), make(false));
        assert_eq!(clique.nnz(), ring.nnz());
        assert_eq!(prefer_condensed(&p, &clique, &cones, &s), T::IS_MPFR);
        assert!(!prefer_condensed(&p, &ring, &cones, &s));
        assert!(!prefer_condensed(
            &CscMatrix::identity(n),
            &clique,
            &cones,
            &s
        ));
        let pinned = CoreSettings {
            direct_solve_method: "qdldl".into(),
            ..s
        };
        assert!(!prefer_condensed(&p, &clique, &cones, &pinned));
    }
    check::<f64>(64);
    check::<sdpx_arithmetic::Bits128>(64);
    check::<sdpx_arithmetic::Bits256>(80);
    check::<sdpx_arithmetic::Bits512>(128);
}

#[test]
fn packing_a_nearly_dense_schur_preserves_the_missing_pair() {
    let n = 128;
    let rows = triangular_number(4);
    let kinds = vec![SupportedConeT::PSDTriangleConeT(4); 2];
    let mut cones = CompositeCone::new(&kinds);
    let mut data = vec![vec![0.; n]; 2 * rows];
    data[0][..n - 1].fill(1.);
    data[rows][1..].fill(2.);
    let a = CscMatrix::from(&data);
    let p = CscMatrix::identity(n);
    let mut z = vec![0.; 2 * rows];
    let mut slack = z.clone();
    cones.unit_initialization(&mut z, &mut slack);
    assert!(cones.update_scaling(&slack, &z, 1.));
    for (backend, packed) in [("auto", true), ("qdldl", false)] {
        let s = CoreSettings {
            direct_solve_method: backend.into(),
            ..Default::default()
        };
        let mut solver = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &s);
        assert_eq!(
            solver.schur_nnz,
            triangular_number(n) - usize::from(!packed)
        );
        for _ in 0..2 {
            assert!(solver.update(&cones, &s));
            let k = solver.reduced.kkt_matrix();
            if packed {
                assert_eq!(k.nzval[schur_position(k, 0, n - 1)], 0.);
            }
            assert_eq!(k.nzval[schur_position(k, 1, n - 1)], 4.);
            assert_eq!(k.nzval[schur_position(k, 1, 1)], 6.);
        }
    }
}

#[test]
fn private_lorentz_pivots_preserve_original_augmented_system() {
    use num_traits::{FromPrimitive, One, Zero};
    use sdpx_arithmetic::{Bits512 as T, Scalar};
    let (t, k) = (7, 42);
    let (m, n) = (3 * k + t, k + t);
    let mut kinds = vec![SupportedConeT::SecondOrderConeT(3); k];
    kinds.push(SupportedConeT::NonnegativeConeT(t));
    let mut cones = CompositeCone::<T>::new(&kinds);
    let one = T::one();
    let two = one + one;
    let tol = two.powi(-425);
    let number = |i: usize| T::from_usize(i).unwrap();
    let mut a = CscMatrix::zeros((m, n));
    // Put the shared variables in the middle of the ordering.
    let global = |j: usize| j + k / 2;
    for j in 0..t {
        a.set_entry((3 * k + j, global(j)), one);
    }
    for i in 0..k {
        let row = 3 * i;
        let axis = 1 + (i % 2);
        let sign = if i % 4 < 2 { one } else { -one };
        let id = if i < k / 2 { i } else { i + t };
        a.set_entry((row, id), one);
        if i % 5 != 0 {
            a.set_entry((row + axis, id), if i % 7 == 0 { sign } else { -sign });
        }
        for j in 0..t {
            if (i + 2 * j) % 6 == 0 {
                continue;
            }
            let x = number(1 + (3 * i + 2 * j) % 7);
            a.set_entry((row, global(j)), x);
            a.set_entry((row + axis, global(j)), sign * x);
            if i % 3 == 0 {
                a.set_entry((row + 3 - axis, global(j)), number(j + 1));
            }
        }
    }
    let settings = CoreSettings::<T>::default();
    let p = CscMatrix::zeros((n, n));
    let mut solver = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
    assert!(solver.projected.is_some());
    assert_eq!(solver.schur_nnz, k + triangular_number(t));
    let mut s = vec![T::zero(); m];
    let mut z = s.clone();
    for threads in [1, 4] {
        cones.configure_threads(threads).unwrap();
        cones.unit_initialization(&mut z, &mut s);
        if threads > 1 {
            for i in 0..k {
                s[3 * i + 1] = one / number(3);
                z[3 * i + 2] = one / number(5);
            }
        }
        assert!(cones.update_scaling(&s, &z, one));
        assert!(solver.update(&cones, &settings));
        let rhs: Vec<T> = (0..3 * (n + m))
            .map(|i| number((i * 7 + 1) % 17) / two)
            .collect();
        let mut batch = vec![T::zero(); rhs.len()];
        assert_eq!(
            KKTSolver::solve_many(&mut solver, n, &rhs, &mut batch, 3, &settings),
            vec![true; 3]
        );
        for (b, x) in rhs.chunks(m + n).zip(batch.chunks(m + n)) {
            let mut err = vec![T::zero(); m + n];
            assert!(solver.residual(&mut err, b, x, false) < tol);
            let mut y = vec![T::zero(); n + m];
            assert!(solver.solve_raw(&mut y, b, &settings));
            assert!(y.norm_inf_diff(x) < tol);
        }
    }
    // A quadratic coupling must retain the full system, while a tiny
    // violation of the null-axis identity switches that block to the general
    // 3D projection without losing full-precision accuracy on the original KKT.
    assert!(
        CondensedKKTSolver::new(&CscMatrix::identity(n), &a, &kinds, &cones, &settings)
            .projected
            .is_none()
    );
    let j = global(1);
    let off = a.colptr[j];
    a.nzval[off] += tol;
    let mut perturbed = CondensedKKTSolver::new(&p, &a, &kinds, &cones, &settings);
    assert!(perturbed.projected.is_some());
    assert!(perturbed.update(&cones, &settings));
    let rhs: Vec<T> = (0..(n + m))
        .map(|i| number((i * 7 + 1) % 17) / two)
        .collect();
    let mut out = vec![T::zero(); n + m];
    assert!(perturbed.solve_raw(&mut out, &rhs, &settings));
    let mut err = vec![T::zero(); n + m];
    assert!(perturbed.residual(&mut err, &rhs, &out, false) < tol);
}
