//! Exact read-only dyadic view of a fixed-precision value.
//!
//! Every finite `MpFloat<N>` is an exact dyadic rational
//! `value = sign · M · 2^(exponent - PRECISION_BITS)`, where `M` is the integer
//! formed by the value's limbs **least significant limb first** and normalized
//! so that `2^(PRECISION_BITS-1) <= M < 2^PRECISION_BITS`. This module exposes
//! that pair without text round-trips, heap allocation, or any change to the
//! value's ownership or rounding behaviour.
//!
//! Both facts are pinned by `mantissa_layout_is_lsb_first_and_normalized`, which
//! checks 1.0, 2.0, 0.5, 1.5 and 3.0 limb-by-limb against their exact mantissas.
//!
//! Consumers use it to build exact integer images of matrices (for example a
//! modular product), where a lossy `to_f64()` would silently drop every bit
//! above 53.
use crate::{MpFloat, Scalar};
use gmp_mpfr_sys::mpfr;

/// Sign of an exact view, or a non-finite classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DyadicKind {
    /// Exactly zero (the sign of zero is not preserved by the solver paths).
    Zero,
    /// A finite non-zero value in `sign · M · 2^shift`.
    Finite {
        negative: bool,
    },
    Infinity {
        negative: bool,
    },
    Nan,
}

/// Borrowed, allocation-free exact view of one value.
#[derive(Clone, Copy, Debug)]
pub struct DyadicView {
    /// Classification of the source value.
    pub kind: DyadicKind,
    /// Binary exponent `e` in `value = sign · M · 2^(e - PRECISION_BITS)`.
    /// Meaningless unless `kind` is `Finite`.
    pub exponent: mpfr::exp_t,
    /// Number of significant bits in the mantissa (`PRECISION_BITS` for a
    /// normalized finite value, `0` for zero).
    pub mantissa_bits: usize,
}

#[cfg(test)]
impl DyadicKind {
    /// True when the value is finite and representable as `M · 2^shift`.
    pub fn is_finite(self) -> bool {
        matches!(self, DyadicKind::Zero | DyadicKind::Finite { .. })
    }
    /// Sign for finite non-zero values, `false` otherwise.
    pub fn is_negative(self) -> bool {
        matches!(
            self,
            DyadicKind::Finite { negative: true } | DyadicKind::Infinity { negative: true }
        )
    }
}

impl<const N: usize> MpFloat<N> {
    /// Classify and locate this value in the dyadic representation.
    pub fn dyadic_view(&self) -> DyadicView {
        Self::check_precision();
        // MPFR encodes the sign in `kind`, so -0 is `-ZERO_KIND`; solver paths
        // do not preserve the sign of zero and its exponent field is undefined.
        if self.kind.abs() == mpfr::ZERO_KIND {
            return DyadicView {
                kind: DyadicKind::Zero,
                exponent: 0,
                mantissa_bits: 0,
            };
        }
        if self.is_nan() {
            return DyadicView {
                kind: DyadicKind::Nan,
                exponent: 0,
                mantissa_bits: 0,
            };
        }
        if self.is_infinite() {
            return DyadicView {
                kind: DyadicKind::Infinity {
                    negative: self.is_sign_negative(),
                },
                exponent: 0,
                mantissa_bits: 0,
            };
        }
        DyadicView {
            kind: DyadicKind::Finite {
                negative: self.is_sign_negative(),
            },
            exponent: self.exponent as mpfr::exp_t,
            mantissa_bits: Self::PRECISION_BITS,
        }
    }

    /// Copy the mantissa limbs, least significant first (bit `i` of the integer
    /// `M` is bit `i % 64` of ``out[i / 64]``).
    ///
    /// Returns the number of significant bits written, or `None` when the value
    /// is not finite. `out` must hold at least `N` limbs; callers that passed a
    /// shorter slice get `None` rather than a partial copy.
    #[cfg(test)]
    pub fn mantissa_limbs(&self, out: &mut [u64]) -> Option<usize> {
        let view = self.dyadic_view();
        if !view.kind.is_finite() {
            return None;
        }
        if out.len() < N {
            return None;
        }
        if matches!(view.kind, DyadicKind::Zero) {
            out[..N].fill(0);
            return Some(0);
        }
        out[..N].copy_from_slice(&self.limbs);
        Some(view.mantissa_bits)
    }

    /// Exact number of bits in `|value|`, i.e. `bit_length(M)` offset by the
    /// exponent. Signed: `0` for zero, `None` for non-finite.
    ///
    /// This is the quantity a modular plan needs for its bound on `|C_ij|`.
    #[cfg(test)]
    pub fn exact_bit_length(&self) -> Option<i64> {
        let view = self.dyadic_view();
        match view.kind {
            DyadicKind::Zero => Some(0),
            DyadicKind::Nan | DyadicKind::Infinity { .. } => None,
            DyadicKind::Finite { .. } => {
                let mut limbs = [0u64; N];
                self.mantissa_limbs(&mut limbs)?;
                // Limbs are least significant first, so the leading limb is the
                // last non-zero one. Subnormal values simply have fewer bits.
                let top = limbs.iter().rposition(|&l| l != 0)?;
                let hi = limbs[top];
                let hi_bits = 64 - hi.leading_zeros() as i64;
                let below = top as i64 * 64;
                Some(hi_bits + below + view.exponent as i64 - Self::PRECISION_BITS as i64)
            }
        }
    }

    /// Convert to another inline MPFR limb width `M` (exact zero-extension when
    /// `M >= N`, truncation toward zero to the top `M * 64` bits when `M < N`).
    #[inline]
    pub fn to_precision<const M: usize>(&self) -> MpFloat<M> {
        let mut limbs = [0u64; M];
        if self.kind.abs() == mpfr::REGULAR_KIND {
            if M >= N {
                limbs[M - N..M].copy_from_slice(&self.limbs);
            } else {
                limbs.copy_from_slice(&self.limbs[N - M..N]);
            }
            MpFloat {
                limbs,
                kind: self.kind,
                exponent: self.exponent,
            }
        } else {
            MpFloat {
                limbs,
                kind: self.kind,
                exponent: 0,
            }
        }
    }
}
