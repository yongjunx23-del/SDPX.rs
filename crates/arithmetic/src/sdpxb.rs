//! Shared `.sdpxb` (v1.0) binary conic format constants and header probing.
//!
//! Kept serde-independent inside `sdpx-arithmetic` so `sdpx-solver` and
//! `sdpx-pmp` share a single source of truth for magic bytes, flags, cone kind
//! codes, metadata size limits, and wire-precision header probing.

/// 8-byte file header magic for `.sdpxb` binary conic problem files (version 1).
pub const SDPXB_MAGIC: &[u8; 8] = b"SDPXB\0\x01\0";

/// Fixed binary header length in bytes.
pub const HEADER_BYTES: usize = 80;

/// CSC column pointers and row indices are stored as little-endian `u32` (else `u64`).
pub const FLAG_INDEX_U32: u32 = 1 << 0;
/// Scalars are stored in SDPX canonical binary wire format (else raw IEEE-754 `f64`).
pub const FLAG_SCALAR_WIRE: u32 = 1 << 1;
/// Embedded settings UTF-8 JSON blob follows sampled blocks.
pub const FLAG_HAS_SETTINGS: u32 = 1 << 2;
/// Sampled PSD block records follow vector `b`.
pub const FLAG_HAS_SAMPLED: u32 = 1 << 3;
/// Embedded sampled recovery metadata (`meta_len: u64` + UTF-8 JSON) trails settings.
pub const FLAG_HAS_SAMPLED_META: u32 = 1 << 4;

/// Bitmask of all defined v1.0 header flags.
pub const ALL_FLAGS: u32 = FLAG_INDEX_U32
    | FLAG_SCALAR_WIRE
    | FLAG_HAS_SETTINGS
    | FLAG_HAS_SAMPLED
    | FLAG_HAS_SAMPLED_META;

/// Maximum permitted size (16 MiB) for embedded settings or sampled metadata JSON blobs.
pub const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Binary cone kind tags matching `SupportedConeT` wire encoding (`0, 1, 2, 3, 7, 8, 9`).
pub const CONE_KIND_ZERO: u32 = 0;
pub const CONE_KIND_NONNEGATIVE: u32 = 1;
pub const CONE_KIND_SOC: u32 = 2;
pub const CONE_KIND_PSD_TRIANGLE: u32 = 3;
pub const CONE_KIND_ORE: u32 = 7;
pub const CONE_KIND_ORE_LIMIT: u32 = 8;
pub const CONE_KIND_HERMITIAN_ORE: u32 = 9;

const WIRE_MAGIC: u64 = 0x5344_5058; // "SDPX"
const WIRE_VERSION: u64 = 1;
const WIRE_TYPE_F64: u64 = 2;
const WIRE_TYPE_MP: u64 = 3;
const WIRE_PRECISION_MASK: u64 = (1 << 20) - 1;

/// Inspect a leading prefix of an input stream/file.
///
/// - Returns `Ok(None)` when the prefix does not begin with `SDPXB_MAGIC`
///   (e.g. JSON text) or when it is a raw `f64` `.sdpxb` file (`FLAG_SCALAR_WIRE`
///   unset, which can be loaded into any target precision).
/// - Returns `Ok(Some(precision_bits))` for a wire-encoded `.sdpxb` file after
///   validating the header length, flag bits, full wire tag, and scalar byte width.
/// - Returns `Err(...)` for truncated or malformed `.sdpxb` headers.
pub fn probe_wire_precision(prefix: &[u8]) -> Result<Option<usize>, &'static str> {
    if prefix.len() < SDPXB_MAGIC.len() || &prefix[..SDPXB_MAGIC.len()] != SDPXB_MAGIC {
        return Ok(None);
    }
    if prefix.len() < HEADER_BYTES {
        return Err("truncated .sdpxb header");
    }
    let flags = u32::from_le_bytes(prefix[8..12].try_into().unwrap());
    let scalar_bytes = u32::from_le_bytes(prefix[12..16].try_into().unwrap()) as usize;
    let wire_tag = u64::from_le_bytes(prefix[16..24].try_into().unwrap());
    if flags & !ALL_FLAGS != 0 {
        return Err("unsupported .sdpxb header flags");
    }
    if flags & FLAG_SCALAR_WIRE == 0 {
        if scalar_bytes != 8 || wire_tag != 0 {
            return Err("invalid raw f64 scalar header in .sdpxb");
        }
        return Ok(None);
    }
    let magic = wire_tag >> 32;
    let version = (wire_tag >> 24) & 0xff;
    let family = (wire_tag >> 20) & 0xf;
    let prec = (wire_tag & WIRE_PRECISION_MASK) as usize;
    if magic != WIRE_MAGIC || version != WIRE_VERSION {
        return Err("invalid scalar wire tag in .sdpxb");
    }
    match family {
        WIRE_TYPE_F64 => {
            if prec != 53 || scalar_bytes != 8 {
                return Err("inconsistent f64 wire header in .sdpxb");
            }
            Ok(Some(53))
        }
        WIRE_TYPE_MP => {
            if prec == 0 || prec % 64 != 0 {
                return Err("invalid MPFR wire precision in .sdpxb");
            }
            let expected_bytes = (prec / 64)
                .checked_mul(8)
                .and_then(|v| v.checked_add(12))
                .ok_or("MPFR wire size overflow in .sdpxb")?;
            if scalar_bytes != expected_bytes {
                return Err("inconsistent MPFR wire size in .sdpxb");
            }
            Ok(Some(prec))
        }
        _ => Err("unknown scalar wire family in .sdpxb"),
    }
}
