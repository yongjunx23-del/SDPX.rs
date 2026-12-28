//! Residual statistics and parallel exact scaled-norm scans.
use crate::algebra::*;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResidualProducts<T> {
    pub qx: T,
    pub bz: T,
    pub sz: T,
    pub xpx: T,
}

impl<T: FloatT> ResidualProducts<T> {
    pub fn zero() -> Self {
        Self {
            qx: T::zero(),
            bz: T::zero(),
            sz: T::zero(),
            xpx: T::zero(),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RowAuto<'a, T> {
    None,
    Forward(&'a super::DefaultEquilibrationData<T>),
    Inverse(&'a super::DefaultEquilibrationData<T>),
}

/// Borrowed coordinates and their matching equilibration scales.
#[derive(Clone, Copy)]
pub(crate) struct NormView<'a, T> {
    pub values: &'a [T],
    pub scales: &'a [T],
    pub auto: RowAuto<'a, T>,
}

impl<'a, T: FloatT> NormView<'a, T> {
    pub fn dense(values: &'a [T], scales: &'a [T]) -> Self {
        Self {
            values,
            scales,
            auto: RowAuto::None,
        }
    }

    pub fn row_boosted(
        values: &'a [T],
        scales: &'a [T],
        eq: &'a super::DefaultEquilibrationData<T>,
    ) -> Self {
        Self {
            values,
            scales,
            auto: if eq.has_row_automorphisms() {
                RowAuto::Forward(eq)
            } else {
                RowAuto::None
            },
        }
    }

    pub fn row_unboosted(
        values: &'a [T],
        scales: &'a [T],
        eq: &'a super::DefaultEquilibrationData<T>,
    ) -> Self {
        Self {
            values,
            scales,
            auto: if eq.has_row_automorphisms() {
                RowAuto::Inverse(eq)
            } else {
                RowAuto::None
            },
        }
    }

    fn scan(&self) -> ScaledNorm<T> {
        assert_eq!(self.values.len(), self.scales.len());
        if !matches!(self.auto, RowAuto::None) {
            return crate::algebra::scratch::with_scratch(|buf: &mut Vec<T>| {
                let len = self.values.len();
                if rayon::current_thread_index().is_some() && len >= POOLED_SCAN_MIN {
                    buf.resize(len, T::zero());
                    buf.par_chunks_mut(POOLED_SCAN_MIN / 4)
                        .zip(self.values.par_chunks(POOLED_SCAN_MIN / 4))
                        .zip(self.scales.par_chunks(POOLED_SCAN_MIN / 4))
                        .for_each(|((out, v), d)| {
                            for ((o, &v), &d) in out.iter_mut().zip(v).zip(d) {
                                *o = v * d;
                            }
                        });
                } else {
                    buf.clear();
                    buf.extend(self.values.iter().zip(self.scales).map(|(&v, &d)| v * d));
                }
                match self.auto {
                    RowAuto::None => {}
                    RowAuto::Forward(eq) => eq.apply_row_boost(buf),
                    RowAuto::Inverse(eq) => eq.apply_row_unboost(buf),
                }
                if T::IS_MPFR {
                    if rayon::current_thread_index().is_some() && buf.len() >= POOLED_SCAN_MIN {
                        let chunks = buf.len().div_ceil(POOLED_SCAN_MIN / 4);
                        let sumsq = T::dot_slices_chunked(buf, buf, chunks, &|n, f| {
                            (0..n).into_par_iter().for_each(f)
                        });
                        return ScaledNorm::from_exact_sumsq(sumsq);
                    }
                    return ScaledNorm::from_exact_sumsq(T::dot_slices(buf, buf));
                }
                ScaledNorm::from_iter(buf.iter().copied())
            });
        }
        if T::IS_MPFR
            && rayon::current_thread_index().is_some()
            && self.values.len() >= POOLED_SCAN_MIN
        {
            // Long scans split over the ambient pool using thread-local scratch
            // (eliminating ~200 MB/iter heap alloc/free churn on large problems).
            return crate::algebra::scratch::with_scratch(|scaled: &mut Vec<T>| {
                scaled.resize(self.values.len(), T::zero());
                scaled
                    .par_chunks_mut(POOLED_SCAN_MIN / 4)
                    .zip(self.values.par_chunks(POOLED_SCAN_MIN / 4))
                    .zip(self.scales.par_chunks(POOLED_SCAN_MIN / 4))
                    .for_each(|((out, v), d)| {
                        for ((o, &v), &d) in out.iter_mut().zip(v).zip(d) {
                            *o = v * d;
                        }
                    });
                let chunks = scaled.len().div_ceil(POOLED_SCAN_MIN / 4);
                let sumsq = T::dot_slices_chunked(scaled, scaled, chunks, &|n, f| {
                    (0..n).into_par_iter().for_each(f)
                });
                ScaledNorm::from_exact_sumsq(sumsq)
            });
        }
        if T::IS_MPFR {
            return crate::algebra::scratch::with_scratch(|buf: &mut Vec<T>| {
                buf.clear();
                buf.extend(self.values.iter().zip(self.scales).map(|(&v, &d)| v * d));
                ScaledNorm::from_exact_sumsq(T::dot_slices(buf, buf))
            });
        }
        ScaledNorm::from_iter(self.values.iter().zip(self.scales).map(|(&v, &d)| v * d))
    }
}

/// Entries from which a wide-type norm scan is split over the pool.
const POOLED_SCAN_MIN: usize = 1 << 15;

/// Norm order: x, z, s, rx_inf, Px, rz_inf, rz, rx.
pub(crate) struct ResidualOwner<'a, T> {
    pub products: ResidualProducts<T>,
    pub norms: [NormView<'a, T>; 8],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResidualSummary<T> {
    pub products: ResidualProducts<T>,
    norms: [ScaledNorm<T>; 8],
}

impl<T: FloatT> ResidualSummary<T> {
    pub fn compute(owner: ResidualOwner<'_, T>, pool: Option<&rayon::ThreadPool>) -> Self {
        let empty = ScaledNorm::from_iter(std::iter::empty::<T>());
        let mut norms = [empty; 8];
        let scan = |(out, view): (&mut ScaledNorm<T>, NormView<'_, T>)| {
            *out = view.scan();
        };
        if let Some(pool) = pool {
            pool.install(|| {
                norms
                    .par_iter_mut()
                    .zip(owner.norms.into_par_iter())
                    .for_each(scan)
            });
        } else {
            norms.iter_mut().zip(owner.norms).for_each(scan);
        }
        Self {
            products: owner.products,
            norms,
        }
    }

    pub fn norms(&self) -> [T; 8] {
        self.norms.map(|state| state.norm())
    }
}
