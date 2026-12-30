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
