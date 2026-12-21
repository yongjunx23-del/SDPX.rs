#![allow(non_snake_case)]

use super::datamaps::*;
use crate::algebra::*;
use crate::solver::cones::*;
use num_traits::Zero;

pub(crate) fn allocate_kkt_Hsblocks<T, Z>(cones: &CompositeCone<T>) -> Vec<Z>
where
    T: FloatT,
    Z: Zero + Clone,
{
    let mut nnz = 0;
    if let Some(rng_last) = cones.rng_blocks.last() {
        nnz = rng_last.end;
    }
    vec![Z::zero(); nnz]
}

/// A condensed primal block starts at zero. Sparse rows already in final
/// column order can be moved into the KKT; a dense triangle needs only n.
pub(crate) enum KktPrimal<'a, T> {
    Matrix(&'a CscMatrix<T>),
    DenseSchur,
    SparseSchur {
        colptr: Vec<usize>,
        rowval: Vec<usize>,
    },
}

pub(crate) fn assemble_kkt_matrix<T: FloatT>(
    mut primal: KktPrimal<'_, T>,
    A: &CscMatrix<T>,
    cones: &CompositeCone<T>,
    pool: Option<&rayon::ThreadPool>,
) -> (CscMatrix<T>, LDLDataMap) {
    let (m, n) = A.size();
    let (plen, diag, indices) = match &primal {
        KktPrimal::Matrix(p) => (
            p.nnz(),
            p.count_diagonal_entries(MatrixTriangle::Triu),
            PrimalMap::Indexed(vec![0; p.nnz()]),
        ),
        KktPrimal::DenseSchur => {
            let len = triangular_number(n);
            (len, n, PrimalMap::Prefix(len))
        }
        KktPrimal::SparseSchur { rowval, .. } => (rowval.len(), n, PrimalMap::Prefix(rowval.len())),
    };
    let mut map = LDLDataMap::new(indices, A, cones);
    let p = 2 * map.sparse_maps.len();

    // total entries in the Hs blocks
    let nnz_Hsblocks = map.Hsblocks.len();

    let nnzKKT = plen +      // Number of elements in P
    n -                         // Number of elements in diagonal top left block
    diag +                 // remove double count on the diagonal if P has entries
    A.nnz() +                   // Number of nonzeros in A
    nnz_Hsblocks +              // Number of elements in diagonal below A'
    map.sparse_maps.iter().map(|m| m.u.len() + m.v.len()).sum::<usize>() +  // Number of elements in sparse cone off diagonals
    p; //Number of elements in diagonal of sparse cones

    let dim = m + n + p;
    let mut colptr = vec![0; dim + 1];
    colptr[dim] = nnzKKT;
    let rowval = match &mut primal {
        KktPrimal::SparseSchur { rowval, .. } => {
            let mut rows = std::mem::take(rowval);
            rows.reserve_exact(nnzKKT - rows.len());
            rows.resize(nnzKKT, 0);
            rows
        }
        _ => vec![0; nnzKKT],
    };
    let nzval = pool
        .and_then(|p| crate::algebra::scratch::spread_vec(nnzKKT, |_| T::zero(), p))
        .unwrap_or_else(|| vec![T::zero(); nnzKKT]);
    let mut K = CscMatrix::new(dim, dim, colptr, rowval, nzval);

    _kkt_assemble_colcounts(&mut K, &primal, A, cones);
    _kkt_assemble_fill(&mut K, &primal, A, cones, &mut map);

    (K, map)
}
fn _kkt_assemble_colcounts<T: FloatT>(
    K: &mut CscMatrix<T>,
    primal: &KktPrimal<'_, T>,
    A: &CscMatrix<T>,
    cones: &CompositeCone<T>,
) {
    let (m, n) = A.size();

    // use K.p to hold nnz entries in each
    // column of the KKT matrix
    K.colptr.fill(0);

    match primal {
        KktPrimal::Matrix(p) => {
            K.colcount_block(p, 0, MatrixShape::N);
            K.colcount_missing_diag(p, 0);
        }
        KktPrimal::DenseSchur => {
            for (j, count) in K.colptr[..n].iter_mut().enumerate() {
                *count = j + 1;
            }
        }
        KktPrimal::SparseSchur { colptr, .. } => {
            for (count, span) in K.colptr[..n].iter_mut().zip(colptr.windows(2)) {
                *count = span[1] - span[0];
            }
        }
    }
    K.colcount_block(A, n, MatrixShape::T);

    // track the next sparse column to fill (upper triangle)
    let mut pcol = m + n; //next sparse column to fill

    for (i, cone) in cones.iter().enumerate() {
        let row = cones.rng_cones[i].start + n;

        // add the Hs blocks in the lower right
        let blockdim = cone.numel();
        if cone.Hs_is_diagonal() {
            K.colcount_diag(row, blockdim);
        } else if let Some([b0, b1]) = cone.hs_subblocks() {
            K.colcount_dense_triangle(row, b0, MatrixTriangle::Triu);
            K.colcount_dense_triangle(row + b0, b1, MatrixTriangle::Triu);
        } else {
            K.colcount_dense_triangle(row, blockdim, MatrixTriangle::Triu);
        }

        //add sparse expansions columns for sparse cones
        if let Some(sc) = cone.sparse_soc() {
            sc.csc_colcount_sparsecone(K, row, pcol);
            pcol += 2;
        }
    }
}

fn _kkt_assemble_fill<T: FloatT>(
    K: &mut CscMatrix<T>,
    primal: &KktPrimal<'_, T>,
    A: &CscMatrix<T>,
    cones: &CompositeCone<T>,
    map: &mut LDLDataMap,
) {
    let (m, n) = A.size();

    // cumsum total entries to convert to K.p
    K.colcount_to_colptr();

    match (primal, &mut map.P) {
        (KktPrimal::Matrix(p), PrimalMap::Indexed(indices)) => {
            K.fill_block(p, indices, 0, 0, MatrixShape::N);
            K.fill_missing_diag(p, 0);
        }
        (_, PrimalMap::Prefix(_)) => {
            if matches!(primal, KktPrimal::DenseSchur) {
                for span in K.colptr[..=n].windows(2) {
                    for (i, row) in K.rowval[span[0]..span[1]].iter_mut().enumerate() {
                        *row = i;
                    }
                }
            }
            // Sparse rows are already in place. Advance the fill cursors
            // just as fill_block would before appending the retained rows.
            K.colptr.copy_within(1..n + 1, 0);
        }
        _ => unreachable!(),
    }
    K.fill_block(A, &mut map.A, 0, n, MatrixShape::T);

    // track the next sparse column to fill (upper triangle)
    let mut pcol = m + n; //next sparse column to fill
    let mut sparse_map_iter = map.sparse_maps.iter_mut();

    for (i, cone) in cones.iter().enumerate() {
        let row = cones.rng_cones[i].start + n;

        // add the Hs blocks in the lower right
        let blockdim = cone.numel();
        let block = &mut map.Hsblocks[cones.rng_blocks[i].clone()];

        if cone.Hs_is_diagonal() {
            K.fill_diag(block, row, blockdim);
        } else if let Some([b0, b1]) = cone.hs_subblocks() {
            let t0 = triangular_number(b0);
            K.fill_dense_triangle(&mut block[..t0], row, b0, MatrixTriangle::Triu);
            K.fill_dense_triangle(&mut block[t0..], row + b0, b1, MatrixTriangle::Triu);
        } else {
            K.fill_dense_triangle(block, row, blockdim, MatrixTriangle::Triu);
        }

        //add sparse expansions columns for sparse cones
        if let Some(sc) = cone.sparse_soc() {
            let thismap = sparse_map_iter.next().unwrap();
            sc.csc_fill_sparsecone(thismap, K, row, pcol);
            pcol += 2;
        }
    }

    // backshift the colptrs to recover K.p again
    K.backshift_colptrs();

    // KKT is upper triangular, so the diagonal is last in each column.
    map.diag_full.copy_from_slice(&K.colptr[1..]);
    map.diag_full.iter_mut().for_each(|x| *x -= 1);
    map.diagP.copy_from_slice(&K.colptr[1..=n]);
    map.diagP.iter_mut().for_each(|x| *x -= 1);
}

#[test]
fn condensed_prefix_matches_explicit_primal() {
    let a = CscMatrix::from(&[[2., 0., -3.], [0., 1., 4.]]);
    let cones = CompositeCone::new(&[SupportedConeT::ZeroConeT(2)]);
    for (colptr, rows) in [
        (vec![0, 1, 3, 6], vec![0, 0, 1, 0, 1, 2]),
        (vec![0, 1, 2, 4], vec![0, 1, 0, 2]),
    ] {
        let len = rows.len();
        let p = CscMatrix::new(3, 3, colptr.clone(), rows.clone(), vec![0.; len]);
        let assemble = |pattern| assemble_kkt_matrix(pattern, &a, &cones, None);
        let (expected, old) = assemble(KktPrimal::Matrix(&p));
        let pattern = if len == triangular_number(a.n) {
            KktPrimal::DenseSchur
        } else {
            KktPrimal::SparseSchur {
                colptr,
                rowval: rows,
            }
        };
        let (actual, new) = assemble(pattern);
        assert_eq!(actual, expected);
        assert!(matches!(old.P, PrimalMap::Indexed(v) if v.iter().copied().eq(0..len)));
        assert!(matches!(new.P, PrimalMap::Prefix(n) if n == len));
        assert_eq!(new.A, old.A);
        assert_eq!(new.Hsblocks, old.Hsblocks);
        assert_eq!(new.diagP, old.diagP);
        assert_eq!(new.diag_full, old.diag_full);
    }
}

#[test]
fn test_kkt_assembly_upper() {
    let P = CscMatrix::from(&[
        [1., 2., 4.], //
        [0., 3., 5.], //
        [0., 0., 6.], //
    ]);
    let A = CscMatrix::from(&[
        [7., 0., 8.],  //
        [0., 9., 10.], //
        [1., 2., 3.],
        [7., 0., 8.],  //
        [0., 9., 10.], //
        [1., 2., 3.],
    ]);

    let Ku_true_nncone = CscMatrix::from(&[
        [1., 2., 4., 7., 0., 1., 7., 0., 1.],   //
        [0., 3., 5., 0., 9., 2., 0., 9., 2.],   //
        [0., 0., 6., 8., 10., 3., 8., 10., 3.], //
        [0., 0., 0., -1., 0., 0., 0., 0., 0.],  //
        [0., 0., 0., 0., -1., 0., 0., 0., 0.],  //
        [0., 0., 0., 0., 0., -1., 0., 0., 0.],  //
        [0., 0., 0., 0., 0., 0., -1., 0., 0.],  //
        [0., 0., 0., 0., 0., 0., 0., -1., 0.],  //
        [0., 0., 0., 0., 0., 0., 0., 0., -1.],  //
    ]);

    let Ku_true_socone = CscMatrix::from(&[
        [1., 2., 4., 7., 0., 1., 7., 0., 1., 0., 0.],   //
        [0., 3., 5., 0., 9., 2., 0., 9., 2., 0., 0.],   //
        [0., 0., 6., 8., 10., 3., 8., 10., 3., 0., 0.], //
        [0., 0., 0., -1., 0., 0., 0., 0., 0., 2., 3.],  //
        [0., 0., 0., 0., -1., 0., 0., 0., 0., 2., 3.],  //
        [0., 0., 0., 0., 0., -1., 0., 0., 0., 2., 3.],  //
        [0., 0., 0., 0., 0., 0., -1., 0., 0., 2., 3.],  //
        [0., 0., 0., 0., 0., 0., 0., -1., 0., 2., 3.],  //
        [0., 0., 0., 0., 0., 0., 0., 0., -1., 2., 3.],  //
        [0., 0., 0., 0., 0., 0., 0., 0., 0., 4., 0.],   //
        [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 4.],   //
    ]);

    let K = SupportedConeT::NonnegativeConeT(6);
    let cones = CompositeCone::new(&[K]);

    let (mut Ku, mapu) = assemble_kkt_matrix(KktPrimal::Matrix(&P), &A, &cones, None);
    for i in mapu.Hsblocks {
        Ku.nzval[i] = -1.;
    }
    assert_eq!(Ku, Ku_true_nncone);

    let K = SupportedConeT::SecondOrderConeT(6);
    let cones = CompositeCone::new(&[K]);

    fn fill_sparse_cone(K: &mut CscMatrix, map: &LDLDataMap) {
        for socmap in &map.sparse_maps {
            for (&value, ids) in
                [2., 3., 4.]
                    .iter()
                    .zip([&socmap.v[..], &socmap.u[..], &socmap.D[..]])
            {
                for &i in ids {
                    K.nzval[i] = value;
                }
            }
        }
    }

    let (mut Ku, mapu) = assemble_kkt_matrix(KktPrimal::Matrix(&P), &A, &cones, None);
    fill_sparse_cone(&mut Ku, &mapu);
    for i in mapu.Hsblocks {
        Ku.nzval[i] = -1.;
    }
    assert_eq!(Ku, Ku_true_socone);
}
