//! Iterate checkpoint/restart for the replicated solver.
//!
//! A file holds an accepted iterate `(x, s, z, τ, κ)` in internal coordinates
//! together with the writer's equilibration `(d, e, c)`, in the pointer-free
//! scalar wire format. Version 3 (`SDPXCKP3`) appends a compact trailer of
//! internal cone descriptors so `--restart` (and in-memory warm starts) can
//! also initialize newly appended cones for cutting-plane / active-set loops,
//! while remaining backward-compatible with reading `SDPXCKP2` files.
use crate::algebra::FloatT;
use crate::solver::SupportedConeT;
use std::io::{self, Error, ErrorKind};
use std::path::{Path, PathBuf};

const MAGIC_V2: &[u8; 8] = b"SDPXCKP2";
const MAGIC_V3: &[u8; 8] = b"SDPXCKP3";
const HEADER: usize = 8 + 8 + 8 + 8 + 4 + 8 + 8;

/// Checkpoint and restart requests attached to a solver.
#[derive(Debug, Clone, Default)]
pub(crate) struct CheckpointConfig {
    /// Write the accepted iterate here every `every` iterations (and on finish).
    pub path: Option<PathBuf>,
    pub every: u32,
    /// Start from this file instead of the default starting point.
    pub restart: Option<PathBuf>,
}

/// Fingerprints of the internal problem a checkpoint belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Identity {
    pub structure: u64,
    pub values: u64,
}

/// FNV-1a over integers and scalar wire encodings.
pub(crate) struct Fnv(u64);
impl Fnv {
    pub fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    pub fn word(&mut self, w: u64) {
        for byte in w.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    pub fn words(&mut self, ws: &[usize]) {
        self.word(ws.len() as u64);
        for &w in ws {
            self.word(w as u64);
        }
    }
    pub fn scalars<T: FloatT>(&mut self, vs: &[T]) {
        self.word(vs.len() as u64);
        let mut buffer = vec![0u8; T::wire_size().unwrap_or(0)];
        for &v in vs {
            if v.write_wire(&mut buffer) {
                for &byte in &buffer {
                    self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                }
            }
        }
    }
    pub fn finish(&self) -> u64 {
        self.0
    }
}

/// An accepted iterate snapshot with its problem fingerprint, cone prefix,
/// and equilibration, usable for both file checkpoints and zero-disk in-memory
/// warm starts.
#[derive(Clone)]
pub struct Checkpoint<T> {
    pub(crate) structure: u64,
    pub(crate) values: u64,
    pub(crate) iter: u32,
    pub(crate) presolved: bool,
    /// Internal cone descriptors when written by `SDPXCKP3` or in-memory
    /// snapshot; `None` only for legacy `SDPXCKP2` files.
    pub(crate) cones: Option<Vec<SupportedConeT<T>>>,
    pub(crate) tau: T,
    pub(crate) kappa: T,
    pub(crate) c: T,
    pub(crate) x: Vec<T>,
    pub(crate) s: Vec<T>,
    pub(crate) z: Vec<T>,
    pub(crate) d: Vec<T>,
    pub(crate) e: Vec<T>,
    /// Exact internal row automorphisms (`Soc3Boost` and homogeneous `R_+` power-of-two
    /// shifts) active when this in-memory snapshot was captured. Empty for on-disk files,
    /// which store unboosted `(s, z)`. Storing boosted `(s, z)` alongside the boost metadata
    /// avoids catastrophic `1 +/- 2^{-2p}` cancellation when `2p > precision_bits`.
    pub(crate) soc3_boosts: Vec<crate::solver::default::Soc3Boost>,
    pub(crate) lin_shifts: Vec<(usize, i64)>,
}

impl<T> Checkpoint<T> {
    /// Iteration count at which this checkpoint was captured.
    pub fn iter(&self) -> u32 {
        self.iter
    }

    /// Number of primal variables `n` recorded in this checkpoint.
    pub fn n(&self) -> usize {
        self.x.len()
    }

    /// Number of constraint rows `m` recorded in this checkpoint.
    pub fn m(&self) -> usize {
        self.s.len()
    }
}

/// Classification of how a checkpoint relates to the target problem's cone layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConeMatch {
    /// Same cone list and same row count `m`.
    SameCones,
    /// `ck.cones` is a prefix of `cur_cones` (possibly with the last
    /// `NonnegativeConeT` extended by `SupportedConeT::new_collapsed`).
    /// `first_new_cone` is the index of the first entirely new cone; when
    /// `merged_nn_tail` is `Some(ci)`, cone `ci` is a `NonnegativeConeT` whose
    /// rows `m_old..rng_cones[ci].end` are newly appended.
    AppendPrefix {
        merged_nn_tail: Option<usize>,
        first_new_cone: usize,
    },
}

fn bad(message: &str) -> Error {
    Error::new(ErrorKind::InvalidData, message.to_string())
}

fn wire_size<T: FloatT>() -> io::Result<usize> {
    T::wire_size().ok_or_else(|| bad("scalar has no checkpoint encoding"))
}

fn push_scalar<T: FloatT>(out: &mut Vec<u8>, v: T, size: usize) -> io::Result<()> {
    let at = out.len();
    out.resize(at + size, 0);
    if !v.write_wire(&mut out[at..]) {
        return Err(bad("scalar has no checkpoint encoding"));
    }
    Ok(())
}

fn read_scalar<T: FloatT>(bytes: &[u8], cursor: &mut usize, size: usize) -> io::Result<T> {
    if bytes.len().saturating_sub(*cursor) < size {
        return Err(bad("truncated checkpoint scalar"));
    }
    let v = T::read_wire(&bytes[*cursor..*cursor + size])
        .filter(|v| v.is_finite())
        .ok_or_else(|| bad("corrupt or nonfinite checkpoint scalar"))?;
    *cursor += size;
    Ok(v)
}

fn encode_cones<T: FloatT>(
    out: &mut Vec<u8>,
    cones: &[SupportedConeT<T>],
    size: usize,
) -> io::Result<()> {
    out.extend_from_slice(&(cones.len() as u64).to_le_bytes());
    for cone in cones {
        let (kind, aux, dim, alpha): (u32, u32, u64, &[T]) = match cone {
            SupportedConeT::ZeroConeT(d) => (0, 0, *d as u64, &[]),
            SupportedConeT::NonnegativeConeT(d) => (1, 0, *d as u64, &[]),
            SupportedConeT::SecondOrderConeT(d) => (2, 0, *d as u64, &[]),
            SupportedConeT::PSDTriangleConeT(d) => (3, 0, *d as u64, &[]),
            SupportedConeT::ExponentialConeT() => (4, 0, 3, &[]),
            SupportedConeT::PowerConeT(a) => (5, 0, 3, std::slice::from_ref(a)),
            SupportedConeT::GenPowerConeT(a, d) => {
                let aux = u32::try_from(a.len()).map_err(|_| bad("genpower alpha too long"))?;
                (6, aux, *d as u64, a.as_slice())
            }
            SupportedConeT::OpRelEntropyConeT(d) => (7, 0, *d as u64, &[]),
            SupportedConeT::OpRelEntropyLimitConeT(d, rank) => {
                let aux = u32::try_from(*rank).map_err(|_| bad("ORL rank exceeds u32"))?;
                (8, aux, *d as u64, &[])
            }
        };
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&aux.to_le_bytes());
        out.extend_from_slice(&dim.to_le_bytes());
        for &a in alpha {
            push_scalar(out, a, size)?;
        }
    }
    Ok(())
}

fn decode_cones<T: FloatT>(
    bytes: &[u8],
    cursor: &mut usize,
    size: usize,
) -> io::Result<Vec<SupportedConeT<T>>> {
    if bytes.len().saturating_sub(*cursor) < 8 {
        return Err(bad("truncated checkpoint cone count"));
    }
    let count = usize::try_from(u64::from_le_bytes(
        bytes[*cursor..*cursor + 8].try_into().unwrap(),
    ))
    .map_err(|_| bad("checkpoint cone count overflow"))?;
    *cursor += 8;
    // Each cone record is at least 16 bytes; reject impossible counts before allocating.
    if count.saturating_mul(16) > bytes.len().saturating_sub(*cursor) {
        return Err(bad("truncated checkpoint cone trailer"));
    }
    let mut cones = Vec::with_capacity(count);
    for _ in 0..count {
        if bytes.len().saturating_sub(*cursor) < 16 {
            return Err(bad("truncated checkpoint cone record"));
        }
        let kind = u32::from_le_bytes(bytes[*cursor..*cursor + 4].try_into().unwrap());
        let aux = u32::from_le_bytes(bytes[*cursor + 4..*cursor + 8].try_into().unwrap());
        let dim = usize::try_from(u64::from_le_bytes(
            bytes[*cursor + 8..*cursor + 16].try_into().unwrap(),
        ))
        .map_err(|_| bad("checkpoint cone dimension overflow"))?;
        *cursor += 16;
        if aux != 0 && kind != 6 && kind != 8 {
            return Err(bad("nonzero checkpoint cone aux field"));
        }
        let cone = match kind {
            0 => SupportedConeT::ZeroConeT(dim),
            1 => SupportedConeT::NonnegativeConeT(dim),
            2 => SupportedConeT::SecondOrderConeT(dim),
            3 => SupportedConeT::PSDTriangleConeT(dim),
            4 if dim == 3 => SupportedConeT::ExponentialConeT(),
            5 if dim == 3 => SupportedConeT::PowerConeT(read_scalar(bytes, cursor, size)?),
            6 => {
                let mut alpha = Vec::with_capacity(aux as usize);
                for _ in 0..aux {
                    alpha.push(read_scalar(bytes, cursor, size)?);
                }
                SupportedConeT::GenPowerConeT(alpha, dim)
            }
            7 => SupportedConeT::OpRelEntropyConeT(dim),
            8 => SupportedConeT::OpRelEntropyLimitConeT(dim, aux as usize),
            _ => return Err(bad("invalid cone record in checkpoint trailer")),
        };
        cones.push(cone);
    }
    Ok(cones)
}

/// Validate that a checkpoint's dimensions and cone layout are compatible with
/// the target problem (either exact structure, nearby same-cone structure, or
/// append-cone prefix).
pub(crate) fn match_cones<T: FloatT>(
    ck: &Checkpoint<T>,
    target_structure: u64,
    target_n: usize,
    target_m: usize,
    target_cones: &[SupportedConeT<T>],
    target_presolved: bool,
) -> io::Result<ConeMatch> {
    if ck.x.len() != target_n || ck.d.len() != target_n {
        return Err(bad(
            "checkpoint variable dimension n differs from the solver's",
        ));
    }
    let m_old = ck.s.len();
    if ck.z.len() != m_old || ck.e.len() != m_old {
        return Err(bad("checkpoint constraint vector lengths are inconsistent"));
    }
    if m_old > target_m {
        return Err(bad(
            "checkpoint has more constraint rows m than the target problem",
        ));
    }
    // Exact structure match works for both legacy v2 and v3 checkpoints (even if presolved).
    if ck.structure == target_structure && m_old == target_m {
        return Ok(ConeMatch::SameCones);
    }
    let Some(old_cones) = ck.cones.as_deref() else {
        return Err(bad(
            "checkpoint was written for a problem of different structure",
        ));
    };
    let old_rows: usize = old_cones
        .iter()
        .try_fold(0usize, |acc, c| acc.checked_add(c.nvars()))
        .ok_or_else(|| bad("checkpoint cone row count overflow"))?;
    if old_rows != m_old {
        return Err(bad("checkpoint cone dimensions do not match m"));
    }
    if old_cones == target_cones && m_old == target_m {
        if ck.presolved || target_presolved {
            return Err(bad(
                "warm start with altered structure requires presolve not to eliminate rows/columns",
            ));
        }
        return Ok(ConeMatch::SameCones);
    }
    if ck.presolved || target_presolved {
        return Err(bad(
            "append-cone warm start requires presolve not to eliminate rows/columns \
             (disable presolve or remove infinite bounds)",
        ));
    }
    if old_cones.is_empty() {
        return Ok(ConeMatch::AppendPrefix {
            merged_nn_tail: None,
            first_new_cone: 0,
        });
    }
    if old_cones.len() > target_cones.len() {
        return Err(bad(
            "checkpoint cone structure is not a compatible prefix of this problem",
        ));
    }
    let last = old_cones.len() - 1;
    if old_cones[..last] != target_cones[..last] {
        return Err(bad(
            "checkpoint cone structure is not a compatible prefix of this problem",
        ));
    }
    if old_cones[last] == target_cones[last] {
        return Ok(ConeMatch::AppendPrefix {
            merged_nn_tail: None,
            first_new_cone: old_cones.len(),
        });
    }
    // `SupportedConeT::new_collapsed` merges newly appended nonnegative rows
    // into a trailing `NonnegativeConeT`.
    if let (SupportedConeT::NonnegativeConeT(d_old), SupportedConeT::NonnegativeConeT(d_new)) =
        (&old_cones[last], &target_cones[last])
    {
        if d_new >= d_old {
            return Ok(ConeMatch::AppendPrefix {
                merged_nn_tail: (*d_new > *d_old).then_some(last),
                first_new_cone: old_cones.len(),
            });
        }
    }
    Err(bad(
        "checkpoint cone structure is not a compatible prefix of this problem",
    ))
}

/// Write atomically (temporary file, then rename). `vectors` are
/// `[x, s, z, d, e]`; `scalars` are `[τ, κ, c]`.
pub(crate) fn write<T: FloatT>(
    path: &Path,
    id: Identity,
    iter: u32,
    presolved: bool,
    cones: &[SupportedConeT<T>],
    scalars: [T; 3],
    vectors: [&[T]; 5],
) -> io::Result<()> {
    let size = wire_size::<T>()?;
    let (n, m) = (vectors[0].len(), vectors[1].len());
    let count = 3 + vectors.iter().map(|v| v.len()).sum::<usize>();
    let mut out = Vec::with_capacity(HEADER + size * count + 1 + 8 + cones.len() * 16);
    out.extend_from_slice(MAGIC_V3);
    for w in [T::wire_tag(), id.structure, id.values] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&iter.to_le_bytes());
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&(m as u64).to_le_bytes());
    for &v in scalars.iter().chain(vectors.into_iter().flatten()) {
        push_scalar(&mut out, v, size)?;
    }
    out.push(u8::from(presolved));
    encode_cones(&mut out, cones, size)?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".part");
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, path)
}

/// Read a checkpoint file (`SDPXCKP3` or legacy `SDPXCKP2`) and validate
/// precision, scalar finiteness, positivity, and dimension bounds (`ck.n == n`,
/// `ck.m <= m`).
pub(crate) fn read<T: FloatT>(path: &Path, n: usize, m: usize) -> io::Result<Checkpoint<T>> {
    let size = wire_size::<T>()?;
    let bytes = std::fs::read(path)?;
    if bytes.len() < HEADER {
        return Err(bad("not an SDPX checkpoint"));
    }
    let is_v3 = match &bytes[..8] {
        b if b == MAGIC_V3 => true,
        b if b == MAGIC_V2 => false,
        _ => return Err(bad("not an SDPX checkpoint")),
    };
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    if u64_at(8) != T::wire_tag() {
        return Err(bad("checkpoint precision differs from the solver's"));
    }
    let structure = u64_at(16);
    let values_hash = u64_at(24);
    let iter = u32::from_le_bytes(bytes[32..36].try_into().unwrap());
    let ck_n =
        usize::try_from(u64_at(36)).map_err(|_| bad("checkpoint n dimension overflows usize"))?;
    let ck_m =
        usize::try_from(u64_at(44)).map_err(|_| bad("checkpoint m dimension overflows usize"))?;
    if ck_n != n || ck_m > m {
        return Err(bad(
            "checkpoint was written for a problem of different structure",
        ));
    }
    let count = 3usize
        .checked_add(ck_n.checked_mul(2).ok_or_else(|| bad("length overflow"))?)
        .and_then(|v| v.checked_add(ck_m.checked_mul(3)?))
        .ok_or_else(|| bad("length overflow"))?;
    let scalar_bytes = count
        .checked_mul(size)
        .ok_or_else(|| bad("length overflow"))?;
    let scalars_end = HEADER
        .checked_add(scalar_bytes)
        .ok_or_else(|| bad("length overflow"))?;
    if is_v3 {
        if bytes.len() < scalars_end + 9 {
            return Err(bad("checkpoint has the wrong length"));
        }
    } else if bytes.len() != scalars_end {
        return Err(bad("checkpoint has the wrong length"));
    }
    let mut values = bytes[HEADER..scalars_end].chunks_exact(size).map(|chunk| {
        T::read_wire(chunk)
            .filter(|v| v.is_finite())
            .ok_or_else(|| bad("corrupt or nonfinite checkpoint scalar"))
    });
    let mut take = |len: usize| {
        (0..len)
            .map(|_| values.next().unwrap())
            .collect::<io::Result<Vec<T>>>()
    };
    let head = take(3)?;
    let x = take(ck_n)?;
    let s = take(ck_m)?;
    let z = take(ck_m)?;
    let d = take(ck_n)?;
    let e = take(ck_m)?;
    if [head[0], head[1], head[2]]
        .iter()
        .chain(&d)
        .chain(&e)
        .any(|v| *v <= T::zero())
    {
        return Err(bad(
            "checkpoint homogenization and scaling must be positive",
        ));
    }
    let (presolved, cones) = if is_v3 {
        let mut cursor = scalars_end;
        let presolved_byte = bytes[cursor];
        if presolved_byte > 1 {
            return Err(bad("invalid presolved flag in checkpoint trailer"));
        }
        cursor += 1;
        let cones = decode_cones::<T>(&bytes, &mut cursor, size)?;
        if cursor != bytes.len() {
            return Err(bad("checkpoint has trailing bytes"));
        }
        (presolved_byte != 0, Some(cones))
    } else {
        (false, None)
    };
    Ok(Checkpoint {
        structure,
        values: values_hash,
        iter,
        presolved,
        cones,
        tau: head[0],
        kappa: head[1],
        c: head[2],
        x,
        s,
        z,
        d,
        e,
        soc3_boosts: Vec::new(),
        lin_shifts: Vec::new(),
    })
}
