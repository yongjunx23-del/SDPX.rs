//! The exact Gram entry point for MPFR types: the upper triangle of
//! `Aᵀ·diag(w)·A` with every entry the exact sum rounded once. Residue
//! products, the MPFR SYRK and contiguous exact dots all give these values, so
//! the shape alone picks the kernel and the bits never depend on it.

use super::ResidueCache;
use crate::algebra::FloatT;
use rayon::prelude::*;

/// Storage of the `k × d` operand of [`exact_gram_upper`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GramLayout {
    /// Column-major: column `j` is `a[j*k..(j+1)*k]`.
    Columns,
    /// Row-major: row `r` is `a[r*d..(r+1)*d]` (unweighted only).
    Rows,
}

/// `gram[i + j*d] = Σ_r a_ri·w_r·a_rj` for `i <= j` (`w = 1` when `None`), each
/// the exact sum rounded once. `cache` holds the residues of a constant
/// column-major operand (reset it when `a` changes).
///
/// Shapes that amortize residue encoding (`residue_gram_applies`) use the
/// residue kernels. Smaller ones run one contiguous exact dot per entry, one
/// pool task each: a weight splits exactly as `a_j·w = h + lo` (`lo` the
/// `mul_add` remainder), so entry `(i, j)` is the single dot of `[a_i; a_i]`
/// with `[h_j; lo_j]`. Column tiles of the SYRK stop at `d` tasks, which
/// leaves most of a wide pool idle for the narrow panels of condensed
/// eliminations (22 columns over 20044 rows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_gram_upper<T: FloatT>(
    d: usize,
    k: usize,
    a: &[T],
    layout: GramLayout,
    w: Option<&[T]>,
    gram: &mut [T],
    pool: Option<&rayon::ThreadPool>,
    cache: Option<&mut ResidueCache>,
) {
    debug_assert!(T::IS_MPFR && a.len() == d * k && gram.len() >= d * d);
    debug_assert!(w.is_none_or(|w| w.len() == k && layout == GramLayout::Columns));
    if d == 0 {
        return;
    }
    if k == 0 {
        gram[..d * d].fill(T::zero());
        return;
    }
    let pool = pool.filter(|p| p.current_num_threads() > 1);
    if T::residue_gram_applies(d, k, cache.is_some()) {
        let done = match (w, layout) {
            (Some(w), _) => match cache {
                Some(cache) => T::diag_congruence_upper_exact(d, k, a, w, gram, pool, cache),
                None => T::diag_congruence_upper_exact(
                    d,
                    k,
                    a,
                    w,
                    gram,
                    pool,
                    &mut ResidueCache::default(),
                ),
            },
            (None, GramLayout::Rows) => T::xsyrk_rows_upper_exact(d, k, a, gram, pool),
            (None, GramLayout::Columns) => {
                T::xgemm_upper_exact(
                    b'T',
                    b'N',
                    d,
                    d,
                    k,
                    a,
                    k,
                    a,
                    k,
                    &mut gram[..d * d],
                    pool,
                    cache,
                ) || {
                    let rows = transpose(a, k, d);
                    T::xsyrk_rows_upper_exact(d, k, &rows, gram, pool)
                }
            }
        };
        if done {
            return;
        }
    }
    let owned;
    let cols: &[T] = match layout {
        GramLayout::Columns => a,
        GramLayout::Rows => {
            owned = transpose(a, d, k);
            &owned
        }
    };
    let column = |j: usize| &cols[j * k..(j + 1) * k];
    let entries: Vec<(usize, usize)> = (0..d).flat_map(|j| (0..=j).map(move |i| (i, j))).collect();
    let sums: Vec<T> = match w {
        None => {
            let dot = |&(i, j): &(usize, usize)| T::dot_slices(column(i), column(j));
            match pool {
                Some(p) => p.install(|| entries.par_iter().map(dot).collect()),
                None => entries.iter().map(dot).collect(),
            }
        }
        Some(w) => {
            // Split each weighted column exactly, retaining the low part
            // of every product until the final dot rounds. Borrow the
            // corresponding input twice instead of materializing [x; x].
            let split = |j: usize| {
                let mut z = vec![T::zero(); 2 * k];
                let (h, lo) = z.split_at_mut(k);
                for (((h, lo), &v), &w) in h.iter_mut().zip(lo).zip(column(j)).zip(w) {
                    *h = v * w;
                    *lo = v.mul_add(w, -*h);
                }
                z
            };
            let parts: Vec<Vec<T>> = match pool {
                Some(p) => p.install(|| (0..d).into_par_iter().map(split).collect()),
                None => (0..d).map(split).collect(),
            };
            let dot = |&(i, j): &(usize, usize)| {
                let x = column(i);
                T::dot_fma(x.iter().chain(x.iter()).zip(&parts[j]))
            };
            match pool {
                Some(p) => p.install(|| entries.par_iter().map(dot).collect()),
                None => entries.iter().map(dot).collect(),
            }
        }
    };
    for (&(i, j), v) in entries.iter().zip(sums) {
        gram[i + j * d] = v;
    }
}

/// Column-major `rows × cols` to column-major `cols × rows`.
fn transpose<T: FloatT>(a: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut t = vec![T::zero(); a.len()];
    for c in 0..cols {
        for r in 0..rows {
            t[c + r * cols] = a[r + c * rows];
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::{One, Zero};
    use sdpx_arithmetic::{Bits256, Scalar};

    #[test]
    fn weighted_gram_preserves_cancellation_below_working_precision() {
        // Phase 1 numerical invariant test at p = 256 bits:
        // delta = 2^(2-p) = 2^-254
        // A = [[1, 1 - delta], [-1, 1]], D = diag(1 + delta, 1).
        // Exact G_01 = (1 + delta)(1 - delta) - 1 = -delta^2 = -2^(4-2p) = -2^-508.
        // Pre-rounding D*A loses delta^2 and wrongly yields 0.
        type T = Bits256;
        let one = T::one();
        let two = one + one;
        let delta = two.powi(2 - T::PRECISION_BITS as i32);
        let expected_g01 = -(delta * delta);
        assert_ne!(expected_g01, T::zero());

        // Column-major 2 × 2 matrix A = [[1, 1 - delta], [-1, 1]].
        let a_col = vec![one, -one, one - delta, one];
        let w = vec![one + delta, one];
        let mut gram = vec![T::zero(); 4];
        exact_gram_upper(
            2,
            2,
            &a_col,
            GramLayout::Columns,
            Some(&w),
            &mut gram,
            None,
            None,
        );
        assert_eq!(
            gram[2], expected_g01,
            "weighted exact_gram_upper must preserve -delta^2 without pre-rounding D*A"
        );

        // Also exercise the RNS-BLAS path with a wide enough matrix (d = 32, k = 32)
        // embedding the exact same cancellation in columns (0, 1) and rows (0, 1).
        let (d, k) = (32usize, 32usize);
        let mut a_big = vec![T::zero(); k * d];
        a_big[0] = one;
        a_big[1] = -one;
        a_big[k] = one - delta;
        a_big[k + 1] = one;
        let mut w_big = vec![T::zero(); k];
        w_big[0] = one + delta;
        w_big[1] = one;
        let mut gram_big = vec![T::zero(); d * d];
        let mut cache = ResidueCache::default();
        exact_gram_upper(
            d,
            k,
            &a_big,
            GramLayout::Columns,
            Some(&w_big),
            &mut gram_big,
            None,
            Some(&mut cache),
        );
        assert_eq!(
            gram_big[d], expected_g01,
            "RNS weighted congruence must match exact single-rounding -delta^2"
        );
    }
}
