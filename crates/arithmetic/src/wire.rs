//! Canonical, pointer-free scalar payloads for optional MPI state exchange.
//!
//! The tag is carried out of band by the caller.  Payloads deliberately have
//! no host-layout or serde dependency: IEEE values are their raw bits in
//! little-endian order, while MPFR values carry the custom descriptor fields
//! in a fixed, explicit layout.

use gmp_mpfr_sys::mpfr;
use std::sync::OnceLock;

const MAGIC: u64 = 0x5344_5058; // "SDPX"
const VERSION: u64 = 1;
const TYPE_F64: u64 = 2;
const TYPE_MP: u64 = 3;
const PRECISION_MASK: usize = (1 << 20) - 1;

/// Build the stable format/type/precision tag shared by all scalar payloads.
///
/// Bits 63..32 are the ASCII `SDPX` marker, bits 31..24 are the wire version,
/// bits 23..20 are the scalar family, and bits 19..0 are the precision in
/// binary digits.  The common precisions used by SDPX are all representable.
const fn tag(kind: u64, precision: usize) -> u64 {
    (MAGIC << 32) | (VERSION << 24) | (kind << 20) | (precision as u64 & PRECISION_MASK as u64)
}

pub(crate) fn primitive_tag(width: usize) -> u64 {
    match width {
        8 => tag(TYPE_F64, f64::MANTISSA_DIGITS as usize),
        _ => 0,
    }
}

pub(crate) fn mp_tag(precision: usize) -> u64 {
    if precision == 0 || precision > PRECISION_MASK || precision > mpfr::PREC_MAX as usize {
        0
    } else {
        tag(TYPE_MP, precision)
    }
}

pub(crate) fn mp_size<const N: usize>() -> Option<usize> {
    if N == 0 || N > (mpfr::PREC_MAX as usize) / 64 || N > PRECISION_MASK / 64 {
        return None;
    }
    N.checked_mul(8)?.checked_add(12)
}

fn regular_exponent_floor() -> Option<i64> {
    // MPFR reserves the three lowest descriptor exponents for zero, NaN and
    // infinity.  A regular custom descriptor must be strictly above EXP_INF.
    let max = i64::try_from(mpfr::exp_t::MAX).ok()?;
    2i64.checked_sub(max)
}

fn exponent_limits() -> Option<(i64, i64)> {
    static LIMITS: OnceLock<Option<(i64, i64)>> = OnceLock::new();
    *LIMITS.get_or_init(|| unsafe {
        Some((
            i64::try_from(mpfr::get_emin_min()).ok()?,
            i64::try_from(mpfr::get_emax_max()).ok()?,
        ))
    })
}

fn classify_kind(kind: i32) -> Option<i32> {
    if kind == mpfr::NAN_KIND {
        return Some(mpfr::NAN_KIND);
    }
    let magnitude = kind.checked_abs()?;
    match magnitude {
        mpfr::INF_KIND | mpfr::ZERO_KIND | mpfr::REGULAR_KIND => Some(magnitude),
        _ => None,
    }
}

fn valid_regular<const N: usize>(kind: i32, exponent: i64, limbs: &[u64; N]) -> bool {
    if classify_kind(kind) != Some(mpfr::REGULAR_KIND) || N == 0 {
        return false;
    }
    let Some(floor) = regular_exponent_floor() else {
        return false;
    };
    let Some((emin_min, emax_max)) = exponent_limits() else {
        return false;
    };
    if exponent <= floor
        || exponent < emin_min
        || exponent > emax_max
        || i32::try_from(exponent).is_err()
    {
        return false;
    }
    // MPFR's custom significand is normalized: the most significant limb has
    // its top bit set.  Rejecting a non-normalized payload avoids silently
    // constructing a different numerical value on the receiver.
    limbs[N - 1] & (1u64 << 63) != 0
}

fn valid_special<const N: usize>(kind: i32, exponent: i64, limbs: &[u64; N]) -> bool {
    let Some(magnitude) = classify_kind(kind) else {
        return false;
    };
    if magnitude == mpfr::REGULAR_KIND {
        return false;
    }
    // Special values have no payload in this representation.  The wire form
    // is canonical even when a descriptor arrived with stale storage.
    exponent == 0 && limbs.iter().all(|&limb| limb == 0)
}

pub(crate) fn write_mp<const N: usize>(
    kind: i32,
    exponent: mpfr::exp_t,
    limbs: &[u64; N],
    out: &mut [u8],
) -> bool {
    let Some(size) = mp_size::<N>() else {
        return false;
    };
    if out.len() != size {
        return false;
    }
    let Some(exponent) = i64::try_from(exponent).ok() else {
        return false;
    };
    let Some(magnitude) = classify_kind(kind) else {
        return false;
    };
    if magnitude == mpfr::REGULAR_KIND {
        if !valid_regular(kind, exponent, limbs) {
            return false;
        }
    } else {
        // Accept stale special descriptor fields and canonicalize them to
        // zero.  Their numerical meaning is determined entirely by `kind`.
        if !matches!(magnitude, mpfr::NAN_KIND | mpfr::INF_KIND | mpfr::ZERO_KIND) {
            return false;
        }
    }
    out[..4].copy_from_slice(&kind.to_le_bytes());
    let canonical_exponent = if magnitude == mpfr::REGULAR_KIND {
        exponent
    } else {
        0
    };
    out[4..12].copy_from_slice(&canonical_exponent.to_le_bytes());
    let mut offset = 12;
    for &limb in limbs {
        let end = offset + 8;
        let word = if magnitude == mpfr::REGULAR_KIND {
            limb
        } else {
            0
        };
        out[offset..end].copy_from_slice(&word.to_le_bytes());
        offset = end;
    }
    true
}

pub(crate) fn read_mp<const N: usize>(bytes: &[u8]) -> Option<(i32, i64, [u64; N])> {
    let size = mp_size::<N>()?;
    if bytes.len() != size {
        return None;
    }
    let kind = i32::from_le_bytes(bytes[..4].try_into().ok()?);
    let exponent = i64::from_le_bytes(bytes[4..12].try_into().ok()?);
    let mut limbs = [0u64; N];
    let mut offset = 12;
    for limb in &mut limbs {
        let end = offset + 8;
        *limb = u64::from_le_bytes(bytes[offset..end].try_into().ok()?);
        offset = end;
    }
    let magnitude = classify_kind(kind)?;
    if magnitude == mpfr::REGULAR_KIND {
        valid_regular(kind, exponent, &limbs).then_some((kind, exponent, limbs))
    } else {
        valid_special(kind, exponent, &limbs).then_some((kind, exponent, limbs))
    }
}

#[cfg(test)]
mod tests {
    use crate::Scalar;

    #[test]
    fn all_supported_mpfr_precisions_roundtrip() {
        macro_rules! check {
            ($ty:ty) => {{
                let value: $ty = "-1.2345678901234567890123456789012345e-42".parse().unwrap();
                let mut bytes = vec![0u8; <$ty>::wire_size().unwrap()];
                assert!(value.write_wire(&mut bytes));
                assert_eq!(<$ty>::read_wire(&bytes).unwrap(), value);
            }};
        }
        check!(crate::Bits128);
        check!(crate::Bits256);
        check!(crate::Bits512);
        check!(crate::Bits1024);
    }
}
