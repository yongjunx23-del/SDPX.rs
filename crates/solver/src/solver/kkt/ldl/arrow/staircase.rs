//! Staircase leading-zero row ordering and 5%-zero-padded grouped SYRK segments
//! adapted from SDPB `experimental-cpu` (`Staircase_Matrix.cxx`, `Gram_Matrix.hxx`).
use crate::algebra::*;
use std::collections::BTreeMap;

/// Maximum global column width per tile range (6 × 64 = 384).
pub(crate) const MAX_RANGE_WIDTH: usize = 384;
/// Maximum allowed top zero-padding fraction when merging contiguous columns into
/// one wide BLAS segment (`MAX_SHARE_OF_ZEROS = 0.05` in SDPB `Gram_Matrix.hxx`).
pub(crate) const MAX_SHARE_OF_ZEROS: f64 = 0.05;
/// Automatic activation density threshold: activate staircase skipping when
/// active entries are at most 85% of the dense rectangle (`>= 15%` leading zeros).
pub(crate) const STAIRCASE_DENSITY_GATE: f64 = 0.85;

/// Greedy leading-zero row ordering (SDPB `Staircase_Matrix.cxx:21-49`):
/// groups rows by identical sorted nonzero column sets and repeatedly picks the
/// group introducing the fewest newly active columns (ties broken by largest
/// row group), pushing sparse rows to the top so `L^{-1} B` preserves leading zeros.
#[allow(dead_code)]
pub(crate) fn order_rows_by_zeros(cols: usize, row_nz_cols: &[Vec<usize>]) -> Vec<usize> {
    let mut by_pattern: BTreeMap<&[usize], Vec<usize>> = BTreeMap::new();
    for (r, pat) in row_nz_cols.iter().enumerate() {
        by_pattern.entry(pat.as_slice()).or_default().push(r);
    }
    let mut groups: Vec<(&[usize], Vec<usize>)> = by_pattern.into_iter().collect();
    let mut present = vec![false; cols];
    let mut perm = Vec::with_capacity(row_nz_cols.len());

    while !groups.is_empty() {
        let mut best_idx = 0usize;
        let mut best_key = (usize::MAX, isize::MAX);
        for (idx, (pat, rows)) in groups.iter().enumerate() {
            let added = pat.iter().filter(|&&c| c < cols && !present[c]).count();
            let key = (added, -(rows.len() as isize));
            if key < best_key {
                best_key = key;
                best_idx = idx;
            }
        }
        let (pat, rows) = groups.swap_remove(best_idx);
        for &c in pat {
            if c < cols {
                present[c] = true;
            }
        }
        perm.extend(rows);
    }
    perm
}

/// A contiguous group of packed local columns sharing a common leading nonzero
/// row `first_row` (allowing at most 5% zero padding for wide BLAS panels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StairSegment {
    pub(crate) local_start: usize,
    pub(crate) width: usize,
    pub(crate) first_row: usize,
    pub(crate) nonzeros: usize,
}

/// Compute per-column first nonzero row indices `first_row[c]` for a column-major
/// `height × q` matrix `y`.
pub(crate) fn column_first_rows<T: FloatT>(y: &[T], height: usize, q: usize) -> Vec<usize> {
    let mut first = Vec::with_capacity(q);
    for c in 0..q {
        let col = &y[c * height..(c + 1) * height];
        let fr = col.iter().position(|v| !v.is_zero()).unwrap_or(height);
        first.push(fr);
    }
    first
}

/// Check whether staircase leading-zero skipping clears the automatic 15% savings gate.
pub(crate) fn should_use_staircase(height: usize, first_rows: &[usize]) -> bool {
    if height < 32 || first_rows.len() < 16 {
        return false;
    }
    let dense = height.saturating_mul(first_rows.len());
    if dense == 0 {
        return false;
    }
    let active: usize = first_rows.iter().map(|&fr| height.saturating_sub(fr)).sum();
    (active as f64) <= STAIRCASE_DENSITY_GATE * (dense as f64)
}

/// Merge contiguous local columns into wide BLAS segments allowing up to 5%
/// top zero-padding (`MAX_SHARE_OF_ZEROS = 0.05`) and capping segment width at
/// `MAX_RANGE_WIDTH = 384`.
pub(crate) fn build_segments(height: usize, first_rows: &[usize]) -> Vec<StairSegment> {
    let mut segments: Vec<StairSegment> = Vec::new();
    for (c, &fr) in first_rows.iter().enumerate() {
        if fr >= height {
            continue;
        }
        let col_nz = height - fr;
        if let Some(last) = segments.last_mut() {
            let contiguous = c == last.local_start + last.width;
            let under_cap = last.width < MAX_RANGE_WIDTH;
            if contiguous && under_cap {
                let new_fr = last.first_row.min(fr);
                let new_nz = last.nonzeros + col_nz;
                let new_area = (last.width + 1) * (height - new_fr);
                if (new_nz as f64) >= (1.0 - MAX_SHARE_OF_ZEROS) * (new_area as f64) {
                    last.width += 1;
                    last.first_row = new_fr;
                    last.nonzeros = new_nz;
                    continue;
                }
            }
        }
        segments.push(StairSegment {
            local_start: c,
            width: 1,
            first_row: fr,
            nonzeros: col_nz,
        });
    }
    segments
}

/// Compute upper-triangle Gram `lhs^T * rhs` (`q × q` packed upper triangle)
/// over staircase `StairSegment`s, skipping leading zero rows `0..max(fr_a, fr_b)`
/// and dispatching segment pairs in descending LPT flop-cost order.
/// Bitwise identical to full dense `lhs^T * rhs` (zero omitted terms are exact zeros).
pub(crate) fn staircase_gram_upper<T: FloatT>(
    lhs: &[T],
    rhs: &[T],
    height: usize,
    q: usize,
    segments: &[StairSegment],
    product: &mut [T],
    pool: Option<&rayon::ThreadPool>,
) {
    let mut jobs: Vec<(usize, usize, usize, u64)> = Vec::new();
    for (ai, sa) in segments.iter().enumerate() {
        for (bi, sb) in segments.iter().enumerate().skip(ai) {
            let start_row = sa.first_row.max(sb.first_row);
            if start_row >= height {
                continue;
            }
            let k_eff = height - start_row;
            let cost = (sa.width as u64) * (sb.width as u64) * (k_eff as u64);
            jobs.push((ai, bi, start_row, cost));
        }
    }
    // Longest-processing-time (LPT) schedule eliminates tail stragglers.
    jobs.sort_unstable_by(|a, b| b.3.cmp(&a.3));

    for (ai, bi, start_row, _) in jobs {
        let sa = segments[ai];
        let sb = segments[bi];
        let k_eff = height - start_row;
        let a_slice = &lhs[sa.local_start * height + start_row..];
        let b_slice = &rhs[sb.local_start * height + start_row..];
        if ai == bi {
            let mut blk = vec![T::zero(); triangular_number(sa.width)];
            let exact = T::xgemm_upper_exact(
                b'T',
                b'N',
                sa.width,
                sa.width,
                k_eff,
                a_slice,
                height,
                b_slice,
                height,
                &mut blk,
                pool,
                None,
            );
            if !exact {
                for c in 0..sa.width {
                    for r in 0..=c {
                        let ac = &lhs[(sa.local_start + r) * height + start_row
                            ..(sa.local_start + r + 1) * height];
                        let bc = &rhs[(sa.local_start + c) * height + start_row
                            ..(sa.local_start + c + 1) * height];
                        blk[r + triangular_number(c)] = T::dot_slices(ac, bc);
                    }
                }
            }
            for c in 0..sa.width {
                let gc = sa.local_start + c;
                let dst_off = triangular_number(gc) + sa.local_start;
                let src_off = triangular_number(c);
                product[dst_off..dst_off + c + 1].copy_from_slice(&blk[src_off..src_off + c + 1]);
            }
        } else {
            let mut blk = vec![T::zero(); sa.width * sb.width];
            let exact = T::xgemm_exact(
                b'T',
                b'N',
                sa.width,
                sb.width,
                k_eff,
                a_slice,
                height,
                b_slice,
                height,
                &mut blk,
                pool,
                None,
            );
            if !exact {
                for c in 0..sb.width {
                    for r in 0..sa.width {
                        let ac = &lhs[(sa.local_start + r) * height + start_row
                            ..(sa.local_start + r + 1) * height];
                        let bc = &rhs[(sb.local_start + c) * height + start_row
                            ..(sb.local_start + c + 1) * height];
                        blk[r + c * sa.width] = T::dot_slices(ac, bc);
                    }
                }
            }
            for c in 0..sb.width {
                let gc = sb.local_start + c;
                let dst_off = triangular_number(gc) + sa.local_start;
                let src_off = c * sa.width;
                product[dst_off..dst_off + sa.width]
                    .copy_from_slice(&blk[src_off..src_off + sa.width]);
            }
        }
    }
    let _ = q;
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::{FromPrimitive, Zero};
    use sdpx_arithmetic::{Bits256, Scalar};

    #[test]
    fn staircase_gram_matches_dense_bitwise() {
        let height = 80usize;
        let q = 32usize;
        let mut y = vec![Bits256::zero(); height * q];
        for c in 0..q {
            let fr = if c < 12 { 48 } else if c < 24 { 24 } else { 0 };
            for r in fr..height {
                y[c * height + r] = Bits256::from_f64(((r + 1) as f64) * 0.1 + (c as f64)).unwrap();
            }
        }
        let first_rows = column_first_rows(&y, height, q);
        assert!(should_use_staircase(height, &first_rows));
        let segs = build_segments(height, &first_rows);
        assert!(!segs.is_empty());

        let mut got = vec![Bits256::zero(); triangular_number(q)];
        staircase_gram_upper(&y, &y, height, q, &segs, &mut got, None);

        let mut expected = vec![Bits256::zero(); triangular_number(q)];
        for c in 0..q {
            for r in 0..=c {
                expected[r + triangular_number(c)] =
                    Bits256::dot_slices(&y[r * height..(r + 1) * height], &y[c * height..(c + 1) * height]);
            }
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn greedy_row_ordering_pushes_sparse_rows_first() {
        let pats = vec![
            vec![0, 1, 2, 3],
            vec![0],
            vec![0, 1],
            vec![0],
        ];
        let perm = order_rows_by_zeros(4, &pats);
        // The two rows touching only col 0 must come first, then [0,1], then [0,1,2,3].
        assert_eq!(&perm[..2], &[1, 3]);
        assert_eq!(perm[2], 2);
        assert_eq!(perm[3], 0);
    }
}
