//! Compact binary conic problem format (`.sdpxb` v1.0).
//!
//! Layout (all multi-byte integers and scalars are little-endian):
//! - Fixed 80-byte header:
//!   - `[0..8]`   magic `b"SDPXB\0\x01\0"`
//!   - `[8..12]`  flags:
//!       - bit 0 (`1`): CSC `colptr`/`rowval` encoded as `u32` (else `u64`)
//!       - bit 1 (`2`): scalars encoded in SDPX canonical wire format (else raw IEEE-754 `f64`)
//!       - bit 2 (`4`): trailing UTF-8 JSON settings object present
//!       - bit 3 (`8`): sampled PSD blocks section present
//!       - bit 4 (`16`): trailing length-prefixed UTF-8 sampled metadata JSON present
//!   - `[12..16]` `scalar_bytes: u32` (`8` for raw `f64`, `T::wire_size()` for wire scalars)
//!   - `[16..24]` `scalar_wire_tag: u64` (`0` for raw `f64`, `T::wire_tag()` for wire scalars)
//!   - `[24..32]` `n: u64` (number of primal variables)
//!   - `[32..40]` `m: u64` (number of constraint rows)
//!   - `[40..48]` `nnz_p: u64`
//!   - `[48..56]` `nnz_a: u64`
//!   - `[56..64]` `cone_count: u64`
//!   - `[64..72]` `sampled_count: u64`
//!   - `[72..80]` `settings_len: u64`
//! - Cones (`cone_count` records): `(kind: u32, aux: u32, dim: u64)`.
//! - CSC `P`: `colptr[n + 1]`, `rowval[nnz_p]`, `nzval[nnz_p]`
//! - Vector `q`: `q[n]`
//! - CSC `A`: `colptr[n + 1]`, `rowval[nnz_a]`, `nzval[nnz_a]`
//! - Vector `b`: `b[m]`
//! - Sampled blocks (`sampled_count` records):
//!   `(row_start, column_start, dim, basis_rows, basis_cols)` as `u64`,
//!   then `basis[basis_rows * basis_cols]` and `weights[dim*(dim+1)/2 * basis_cols]`.
//! - Optional settings JSON blob (`settings_len` UTF-8 bytes).
//! - Optional sampled metadata section (when bit 4 is set): `meta_len: u64` followed by `meta_len` UTF-8 JSON bytes.

use crate::algebra::{CscMatrix, FloatT};
use crate::solver::{DefaultSolver, SampledBlock, SolverError, SupportedConeT};
use rayon::prelude::*;
use std::io::{Error, ErrorKind, Read, Write};

use sdpx_arithmetic::sdpxb::{
    ALL_FLAGS, FLAG_HAS_SAMPLED, FLAG_HAS_SAMPLED_META, FLAG_HAS_SETTINGS, FLAG_INDEX_U32,
    FLAG_SCALAR_WIRE, HEADER_BYTES, MAX_JSON_BYTES as MAX_SETTINGS_BYTES,
};

/// 8-byte file header magic for `.sdpxb` binary conic problem files (version 1).
pub use sdpx_arithmetic::sdpxb::SDPXB_MAGIC;
/// Elements decoded per streaming chunk (bounds scratch memory & prevents corrupt-header OOM).
const CHUNK_ELEMS: usize = 1 << 18;
/// Parallel decode threshold within a chunk.
const PAR_THRESHOLD: usize = 1 << 14;

/// Encoding options for writing `.sdpxb` binary conic problem files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinaryOptions {
    /// Use `u32` CSC indices when all dimensions and `nnz` fit in `u32` (halves index size).
    pub index_u32: bool,
    /// Encode scalars in SDPX's canonical wire format (`T::write_wire`) for exact
    /// lossless MPFR representation; when `false`, encode raw IEEE-754 `f64` (8 bytes/scalar),
    /// which can be loaded into any precision via `T::from_f64`.
    pub wire_scalars: bool,
    /// Include the serialized settings JSON blob in the file.
    pub include_settings: bool,
}

impl BinaryOptions {
    /// Default options for scalar type `T`: `u32` indices when possible, raw `f64`
    /// for 53-bit `f64` and exact canonical wire format for MPFR precisions.
    pub fn default_for<T: FloatT>() -> Self {
        Self {
            index_u32: true,
            wire_scalars: T::IS_MPFR,
            include_settings: true,
        }
    }
}

impl Default for BinaryOptions {
    fn default() -> Self {
        Self {
            index_u32: true,
            wire_scalars: false,
            include_settings: true,
        }
    }
}

/// Serde-free binary conic problem representation (usable from both CLI and C-ABI).
#[allow(non_snake_case)]
pub struct BinaryProblem<T: FloatT> {
    /// Upper-triangle quadratic objective matrix (`n x n`).
    pub P: CscMatrix<T>,
    /// Linear objective vector (`n`).
    pub q: Vec<T>,
    /// Constraint matrix (`m x n`; ordinary entries only when sampled blocks are present).
    pub A: CscMatrix<T>,
    /// Constraint right-hand side vector (`m`).
    pub b: Vec<T>,
    /// Ordered cone descriptors.
    pub cones: Vec<SupportedConeT>,
    /// Factor-authoritative sampled PSD blocks.
    pub sampled: Vec<SampledBlock<T>>,
    /// Raw UTF-8 JSON bytes of optional embedded settings (empty if absent).
    pub settings_json: Vec<u8>,
    /// Raw UTF-8 JSON bytes of optional sampled recovery metadata (`objective_constant`,
    /// `num_equalities`, `grams`; empty if absent).
    pub sampled_meta_json: Vec<u8>,
}

fn bad(msg: impl Into<String>) -> SolverError {
    SolverError::IoError(Error::new(ErrorKind::InvalidData, msg.into()))
}

fn to_usize(v: u64, what: &str) -> Result<usize, SolverError> {
    usize::try_from(v).map_err(|_| bad(format!("{what} overflows host usize")))
}

fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

#[derive(Clone, Copy)]
enum ScalarFormat {
    F64,
    Wire { size: usize },
}

/// Grow `out` lazily after a successful chunk read without exceeding `total`
/// capacity (eliminating 2× geometric overcapacity on large payloads while
/// still allocating zero elements if the stream hits EOF before chunk 0).
fn reserve_bounded<T>(
    out: &mut Vec<T>,
    take: usize,
    total: usize,
    oom_msg: &'static str,
) -> Result<(), SolverError> {
    let needed = out.len().saturating_add(take);
    if needed <= out.capacity() {
        return Ok(());
    }
    let grown = out.capacity().saturating_add(out.capacity() / 4);
    let target = needed.max(grown).min(total);
    out.try_reserve_exact(target.saturating_sub(out.len()))
        .map_err(|_| bad(oom_msg))
}

fn read_indices(
    reader: &mut impl Read,
    count: usize,
    index_u32: bool,
) -> Result<Vec<usize>, SolverError> {
    let elem_bytes = if index_u32 { 4 } else { 8 };
    let in_pool = rayon::current_thread_index().is_some();
    let mut out = Vec::new();
    let mut scratch = vec![0u8; count.min(CHUNK_ELEMS) * elem_bytes];
    let mut offset = 0usize;
    while offset < count {
        let take = (count - offset).min(CHUNK_ELEMS);
        let buf = &mut scratch[..take * elem_bytes];
        reader.read_exact(buf)?;
        reserve_bounded(
            &mut out,
            take,
            count,
            "out of memory allocating .sdpxb index vector",
        )?;
        // Decode directly into uninitialized spare capacity (zero redundant memset).
        let dst = &mut out.spare_capacity_mut()[..take];
        if index_u32 {
            if in_pool && take >= PAR_THRESHOLD {
                dst.par_iter_mut()
                    .zip(buf.par_chunks_exact(4))
                    .for_each(|(o, chunk)| {
                        o.write(u32::from_le_bytes(chunk.try_into().unwrap()) as usize);
                    });
            } else {
                for (o, chunk) in dst.iter_mut().zip(buf.chunks_exact(4)) {
                    o.write(u32::from_le_bytes(chunk.try_into().unwrap()) as usize);
                }
            }
        } else if in_pool && take >= PAR_THRESHOLD {
            dst.par_iter_mut()
                .zip(buf.par_chunks_exact(8))
                .try_for_each(|(o, chunk)| -> Result<(), SolverError> {
                    let v = u64::from_le_bytes(chunk.try_into().unwrap());
                    o.write(to_usize(v, "CSC index")?);
                    Ok(())
                })?;
        } else {
            for (o, chunk) in dst.iter_mut().zip(buf.chunks_exact(8)) {
                let v = u64::from_le_bytes(chunk.try_into().unwrap());
                o.write(to_usize(v, "CSC index")?);
            }
        }
        // SAFETY: all `take` elements in `spare_capacity_mut()[..take]` were initialized above.
        unsafe { out.set_len(offset + take) };
        offset += take;
    }
    Ok(out)
}

fn read_scalars<T: FloatT>(
    reader: &mut impl Read,
    count: usize,
    fmt: ScalarFormat,
    allow_pos_inf: bool,
) -> Result<Vec<T>, SolverError> {
    let elem_bytes = match fmt {
        ScalarFormat::F64 => 8,
        ScalarFormat::Wire { size } => size,
    };
    let in_pool = rayon::current_thread_index().is_some();
    let mut out = Vec::new();
    let mut scratch = vec![0u8; count.min(CHUNK_ELEMS) * elem_bytes];
    let mut offset = 0usize;

    let check = |v: T| -> Result<T, &'static str> {
        if v.is_finite() || (allow_pos_inf && v == T::infinity()) {
            Ok(v)
        } else {
            Err("nonfinite scalar in .sdpxb input")
        }
    };

    while offset < count {
        let take = (count - offset).min(CHUNK_ELEMS);
        let buf = &mut scratch[..take * elem_bytes];
        reader.read_exact(buf)?;
        reserve_bounded(
            &mut out,
            take,
            count,
            "out of memory allocating .sdpxb scalar vector",
        )?;
        // Decode directly into `MaybeUninit<T>` spare capacity (eliminates 18-34 MiB/chunk zero-init!).
        // All `T: FloatT` are `Copy` (`f64` / `MpFloat<N>`), so partial initialization on `Err` drops trivially.
        let dst = &mut out.spare_capacity_mut()[..take];
        match fmt {
            ScalarFormat::F64 => {
                let decode = |chunk: &[u8]| -> Result<T, &'static str> {
                    let f = f64::from_le_bytes(chunk.try_into().unwrap());
                    if !(f.is_finite() || (allow_pos_inf && f == f64::INFINITY)) {
                        return Err("nonfinite f64 scalar in .sdpxb input");
                    }
                    let v = T::from_f64(f).ok_or("f64 conversion failed")?;
                    check(v)
                };
                if in_pool && take >= PAR_THRESHOLD && T::IS_MPFR {
                    dst.par_iter_mut()
                        .zip(buf.par_chunks_exact(8))
                        .try_for_each(|(o, chunk)| -> Result<(), &'static str> {
                            o.write(decode(chunk)?);
                            Ok(())
                        })
                        .map_err(bad)?;
                } else {
                    for (o, chunk) in dst.iter_mut().zip(buf.chunks_exact(8)) {
                        o.write(decode(chunk).map_err(bad)?);
                    }
                }
            }
            ScalarFormat::Wire { size } => {
                let decode = |chunk: &[u8]| -> Result<T, &'static str> {
                    let v = T::read_wire(chunk).ok_or("corrupt wire scalar in .sdpxb input")?;
                    check(v)
                };
                if in_pool && take >= PAR_THRESHOLD {
                    dst.par_iter_mut()
                        .zip(buf.par_chunks_exact(size))
                        .try_for_each(|(o, chunk)| -> Result<(), &'static str> {
                            o.write(decode(chunk)?);
                            Ok(())
                        })
                        .map_err(bad)?;
                } else {
                    for (o, chunk) in dst.iter_mut().zip(buf.chunks_exact(size)) {
                        o.write(decode(chunk).map_err(bad)?);
                    }
                }
            }
        }
        // SAFETY: all `take` elements in `spare_capacity_mut()[..take]` were initialized above without error.
        unsafe { out.set_len(offset + take) };
        offset += take;
    }
    Ok(out)
}

fn write_indices(
    writer: &mut impl Write,
    values: &[usize],
    index_u32: bool,
) -> Result<(), SolverError> {
    let elem_bytes = if index_u32 { 4 } else { 8 };
    let mut scratch = Vec::with_capacity(values.len().min(CHUNK_ELEMS) * elem_bytes);
    for chunk in values.chunks(CHUNK_ELEMS) {
        scratch.clear();
        if index_u32 {
            for &v in chunk {
                let u = u32::try_from(v).map_err(|_| bad("index exceeds u32 range"))?;
                scratch.extend_from_slice(&u.to_le_bytes());
            }
        } else {
            for &v in chunk {
                scratch.extend_from_slice(&(v as u64).to_le_bytes());
            }
        }
        writer.write_all(&scratch)?;
    }
    Ok(())
}

fn write_scalars<T: FloatT>(
    writer: &mut impl Write,
    values: &[T],
    fmt: ScalarFormat,
) -> Result<(), SolverError> {
    let elem_bytes = match fmt {
        ScalarFormat::F64 => 8,
        ScalarFormat::Wire { size } => size,
    };
    let mut scratch = vec![0u8; values.len().min(CHUNK_ELEMS) * elem_bytes];
    for chunk in values.chunks(CHUNK_ELEMS) {
        let buf = &mut scratch[..chunk.len() * elem_bytes];
        match fmt {
            ScalarFormat::F64 => {
                for (&v, dst) in chunk.iter().zip(buf.chunks_exact_mut(8)) {
                    let f = v
                        .to_f64()
                        .ok_or_else(|| bad("scalar cannot be represented as f64"))?;
                    dst.copy_from_slice(&f.to_le_bytes());
                }
            }
            ScalarFormat::Wire { size } => {
                for (&v, dst) in chunk.iter().zip(buf.chunks_exact_mut(size)) {
                    if !v.write_wire(dst) {
                        return Err(bad("scalar has no binary wire encoding"));
                    }
                }
            }
        }
        writer.write_all(buf)?;
    }
    Ok(())
}

fn read_cones(
    reader: &mut impl Read,
    cone_count: usize,
) -> Result<Vec<SupportedConeT>, SolverError> {
    let mut cones = Vec::with_capacity(cone_count.min(4096));
    let mut rec = [0u8; 16];
    for _ in 0..cone_count {
        reader.read_exact(&mut rec)?;
        let kind = read_u32_le(&rec, 0);
        let aux = read_u32_le(&rec, 4);
        let dim = to_usize(read_u64_le(&rec, 8), "cone dimension")?;
        let cone = SupportedConeT::from_wire_record(kind, aux, dim).map_err(bad)?;
        cones.push(cone);
    }
    Ok(cones)
}

fn write_cones(writer: &mut impl Write, cones: &[SupportedConeT]) -> Result<(), SolverError> {
    let mut rec = [0u8; 16];
    for cone in cones {
        let (kind, aux, dim) = cone.to_wire_record().map_err(bad)?;
        rec[0..4].copy_from_slice(&kind.to_le_bytes());
        rec[4..8].copy_from_slice(&aux.to_le_bytes());
        rec[8..16].copy_from_slice(&dim.to_le_bytes());
        writer.write_all(&rec)?;
    }
    Ok(())
}

fn read_sampled<T: FloatT>(
    reader: &mut impl Read,
    sampled_count: usize,
    fmt: ScalarFormat,
) -> Result<Vec<SampledBlock<T>>, SolverError> {
    let mut blocks = Vec::with_capacity(sampled_count.min(1024));
    let mut hdr = [0u8; 40];
    for _ in 0..sampled_count {
        reader.read_exact(&mut hdr)?;
        let row_start = to_usize(read_u64_le(&hdr, 0), "sampled row_start")?;
        let column_start = to_usize(read_u64_le(&hdr, 8), "sampled column_start")?;
        let dim = to_usize(read_u64_le(&hdr, 16), "sampled dim")?;
        let basis_rows = to_usize(read_u64_le(&hdr, 24), "sampled basis_rows")?;
        let basis_cols = to_usize(read_u64_le(&hdr, 32), "sampled basis_cols")?;
        let (basis_len, weights_len) =
            SampledBlock::<T>::expected_lengths(dim, basis_rows, basis_cols).map_err(bad)?;
        let basis = read_scalars(reader, basis_len, fmt, false)?;
        let weights = read_scalars(reader, weights_len, fmt, false)?;
        blocks.push(SampledBlock {
            row_start,
            column_start,
            dim,
            basis_rows,
            basis_cols,
            basis,
            weights,
        });
    }
    Ok(blocks)
}

fn write_sampled<T: FloatT>(
    writer: &mut impl Write,
    blocks: &[SampledBlock<T>],
    fmt: ScalarFormat,
) -> Result<(), SolverError> {
    let mut hdr = [0u8; 40];
    for block in blocks {
        let (basis_len, weights_len) =
            SampledBlock::<T>::expected_lengths(block.dim, block.basis_rows, block.basis_cols)
                .map_err(bad)?;
        if block.basis.len() != basis_len || block.weights.len() != weights_len {
            return Err(bad("sampled block basis or weights length mismatch"));
        }
        hdr[0..8].copy_from_slice(&(block.row_start as u64).to_le_bytes());
        hdr[8..16].copy_from_slice(&(block.column_start as u64).to_le_bytes());
        hdr[16..24].copy_from_slice(&(block.dim as u64).to_le_bytes());
        hdr[24..32].copy_from_slice(&(block.basis_rows as u64).to_le_bytes());
        hdr[32..40].copy_from_slice(&(block.basis_cols as u64).to_le_bytes());
        writer.write_all(&hdr)?;
        write_scalars(writer, &block.basis, fmt)?;
        write_scalars(writer, &block.weights, fmt)?;
    }
    Ok(())
}

impl<T: FloatT> BinaryProblem<T> {
    /// Read a `.sdpxb` binary conic problem stream using a dedicated Rayon
    /// thread pool sized to `max_threads` (0 = all available CPUs). Callers
    /// outside a Rayon pool (such as the C-ABI FFI) should prefer this helper
    /// so large `.sdpxb` scalar/index blocks decode in parallel.
    pub fn read_with_threads<R: Read + Send>(
        reader: R,
        max_threads: u32,
    ) -> Result<Self, SolverError> {
        let workers = crate::solver::core::worker_budget(max_threads as usize);
        if workers > 1 && rayon::current_thread_index().is_none() {
            if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(workers).build() {
                return pool.install(|| Self::read(reader));
            }
        }
        Self::read(reader)
    }

    /// Read a `.sdpxb` binary conic problem stream into precision `T`.
    pub fn read(mut reader: impl Read) -> Result<Self, SolverError> {
        let mut hdr = [0u8; HEADER_BYTES];
        reader.read_exact(&mut hdr)?;
        if &hdr[..8] != SDPXB_MAGIC {
            return Err(bad("not an SDPX binary (.sdpxb) file"));
        }
        let flags = read_u32_le(&hdr, 8);
        if flags & !ALL_FLAGS != 0 {
            return Err(bad(format!("unsupported .sdpxb flags 0x{flags:x}")));
        }
        let scalar_bytes = read_u32_le(&hdr, 12) as usize;
        let scalar_wire_tag = read_u64_le(&hdr, 16);
        let n = to_usize(read_u64_le(&hdr, 24), "n")?;
        let m = to_usize(read_u64_le(&hdr, 32), "m")?;
        let nnz_p = to_usize(read_u64_le(&hdr, 40), "nnz_p")?;
        let nnz_a = to_usize(read_u64_le(&hdr, 48), "nnz_a")?;
        let cone_count = to_usize(read_u64_le(&hdr, 56), "cone_count")?;
        let sampled_count = to_usize(read_u64_le(&hdr, 64), "sampled_count")?;
        let settings_len = to_usize(read_u64_le(&hdr, 72), "settings_len")?;

        if (flags & FLAG_HAS_SAMPLED) == 0 && sampled_count != 0 {
            return Err(bad(
                "sampled_count must be 0 when FLAG_HAS_SAMPLED is clear",
            ));
        }
        if (flags & FLAG_HAS_SETTINGS) == 0 && settings_len != 0 {
            return Err(bad(
                "settings_len must be 0 when FLAG_HAS_SETTINGS is clear",
            ));
        }
        if settings_len > MAX_SETTINGS_BYTES {
            return Err(bad("embedded settings JSON exceeds 16 MiB limit"));
        }

        let fmt = if (flags & FLAG_SCALAR_WIRE) != 0 {
            let expected_size =
                T::wire_size().ok_or_else(|| bad("target scalar has no binary wire encoding"))?;
            if scalar_wire_tag != T::wire_tag() || scalar_bytes != expected_size {
                return Err(bad(format!(
                    ".sdpxb wire scalar format (tag=0x{scalar_wire_tag:x}, bytes={scalar_bytes}) \
                     does not match solver precision {} bits (tag=0x{:x}, bytes={expected_size})",
                    T::precision_bits(),
                    T::wire_tag()
                )));
            }
            ScalarFormat::Wire {
                size: expected_size,
            }
        } else {
            if scalar_bytes != 8 || scalar_wire_tag != 0 {
                return Err(bad("invalid raw f64 scalar header in .sdpxb"));
            }
            ScalarFormat::F64
        };

        let index_u32 = (flags & FLAG_INDEX_U32) != 0;
        let colptr_len = n
            .checked_add(1)
            .ok_or_else(|| bad("colptr length overflow"))?;

        let cones = read_cones(&mut reader, cone_count)?;

        let checked_csc = |rows: usize,
                           cols: usize,
                           colptr: Vec<usize>,
                           rowval: Vec<usize>,
                           nzval: Vec<T>,
                           label: &str|
         -> Result<CscMatrix<T>, SolverError> {
            if colptr.len() != cols + 1
                || rowval.len() != nzval.len()
                || colptr.first().copied() != Some(0)
                || colptr.last().copied() != Some(rowval.len())
            {
                return Err(bad(format!(
                    "malformed CSC column pointers for {label} in .sdpxb"
                )));
            }
            let mat = CscMatrix::new(rows, cols, colptr, rowval, nzval);
            mat.check_format()
                .map_err(|_| bad(format!("malformed CSC format for {label} in .sdpxb")))?;
            Ok(mat)
        };

        let p_colptr = read_indices(&mut reader, colptr_len, index_u32)?;
        let p_rowval = read_indices(&mut reader, nnz_p, index_u32)?;
        let p_nzval = read_scalars(&mut reader, nnz_p, fmt, false)?;
        let P = checked_csc(n, n, p_colptr, p_rowval, p_nzval, "P")?;

        let q = read_scalars(&mut reader, n, fmt, false)?;

        let a_colptr = read_indices(&mut reader, colptr_len, index_u32)?;
        let a_rowval = read_indices(&mut reader, nnz_a, index_u32)?;
        let a_nzval = read_scalars(&mut reader, nnz_a, fmt, false)?;
        let A = checked_csc(m, n, a_colptr, a_rowval, a_nzval, "A")?;

        let b = read_scalars(&mut reader, m, fmt, true)?;
        let sampled = if sampled_count > 0 {
            read_sampled(&mut reader, sampled_count, fmt)?
        } else {
            Vec::new()
        };

        let mut settings_json = Vec::new();
        if settings_len > 0 {
            settings_json.resize(settings_len, 0);
            reader.read_exact(&mut settings_json)?;
        }

        let mut sampled_meta_json = Vec::new();
        if (flags & FLAG_HAS_SAMPLED_META) != 0 {
            let mut len_buf = [0u8; 8];
            reader.read_exact(&mut len_buf)?;
            let meta_len = to_usize(u64::from_le_bytes(len_buf), "sampled_meta_len")?;
            if meta_len > MAX_SETTINGS_BYTES {
                return Err(bad("embedded sampled metadata JSON exceeds 16 MiB limit"));
            }
            sampled_meta_json.resize(meta_len, 0);
            reader.read_exact(&mut sampled_meta_json)?;
        }

        // Reject unexpected trailing bytes so truncated/misaligned files never pass silently.
        let mut extra = [0u8; 1];
        if reader.read(&mut extra)? != 0 {
            return Err(bad("unexpected trailing bytes after .sdpxb payload"));
        }

        Ok(Self {
            P,
            q,
            A,
            b,
            cones,
            sampled,
            settings_json,
            sampled_meta_json,
        })
    }

    /// Write a conic problem to `.sdpxb` binary format.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn write_parts(
        writer: impl Write,
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT],
        sampled: &[SampledBlock<T>],
        settings_json: &[u8],
        opts: BinaryOptions,
    ) -> Result<(), SolverError> {
        Self::write_parts_with_meta(writer, P, q, A, b, cones, sampled, settings_json, &[], opts)
    }

    /// Write `.sdpxb` binary parts with optional trailing sampled metadata JSON.
    #[allow(clippy::too_many_arguments)]
    pub fn write_parts_with_meta(
        mut writer: impl Write,
        P: &CscMatrix<T>,
        q: &[T],
        A: &CscMatrix<T>,
        b: &[T],
        cones: &[SupportedConeT],
        sampled: &[SampledBlock<T>],
        settings_json: &[u8],
        sampled_meta_json: &[u8],
        opts: BinaryOptions,
    ) -> Result<(), SolverError> {
        let n = q.len();
        let m = b.len();
        if P.m != n || P.n != n || A.m != m || A.n != n {
            return Err(SolverError::BadInputData(
                "inconsistent matrix/vector dimensions for .sdpxb write",
            ));
        }
        let nnz_p = P.nzval.len();
        let nnz_a = A.nzval.len();
        if P.colptr.len() != n + 1
            || P.rowval.len() != nnz_p
            || A.colptr.len() != n + 1
            || A.rowval.len() != nnz_a
        {
            return Err(SolverError::BadInputData(
                "inconsistent CSC array lengths for .sdpxb write",
            ));
        }

        let fits_u32 = [n, m, nnz_p, nnz_a]
            .into_iter()
            .all(|v| u32::try_from(v).is_ok());
        let index_u32 = opts.index_u32 && fits_u32;

        let (fmt, scalar_bytes, scalar_wire_tag) = if opts.wire_scalars {
            let size = T::wire_size().ok_or_else(|| bad("scalar has no binary wire encoding"))?;
            (ScalarFormat::Wire { size }, size as u32, T::wire_tag())
        } else {
            (ScalarFormat::F64, 8u32, 0u64)
        };

        let settings_bytes = if opts.include_settings {
            settings_json
        } else {
            &[]
        };
        if settings_bytes.len() > MAX_SETTINGS_BYTES {
            return Err(bad("embedded settings JSON exceeds 16 MiB limit"));
        }
        if sampled_meta_json.len() > MAX_SETTINGS_BYTES {
            return Err(bad("embedded sampled metadata JSON exceeds 16 MiB limit"));
        }

        let mut flags = 0u32;
        if index_u32 {
            flags |= FLAG_INDEX_U32;
        }
        if opts.wire_scalars {
            flags |= FLAG_SCALAR_WIRE;
        }
        if !settings_bytes.is_empty() {
            flags |= FLAG_HAS_SETTINGS;
        }
        if !sampled.is_empty() {
            flags |= FLAG_HAS_SAMPLED;
        }
        if !sampled_meta_json.is_empty() {
            flags |= FLAG_HAS_SAMPLED_META;
        }

        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(SDPXB_MAGIC);
        hdr[8..12].copy_from_slice(&flags.to_le_bytes());
        hdr[12..16].copy_from_slice(&scalar_bytes.to_le_bytes());
        hdr[16..24].copy_from_slice(&scalar_wire_tag.to_le_bytes());
        hdr[24..32].copy_from_slice(&(n as u64).to_le_bytes());
        hdr[32..40].copy_from_slice(&(m as u64).to_le_bytes());
        hdr[40..48].copy_from_slice(&(nnz_p as u64).to_le_bytes());
        hdr[48..56].copy_from_slice(&(nnz_a as u64).to_le_bytes());
        hdr[56..64].copy_from_slice(&(cones.len() as u64).to_le_bytes());
        hdr[64..72].copy_from_slice(&(sampled.len() as u64).to_le_bytes());
        hdr[72..80].copy_from_slice(&(settings_bytes.len() as u64).to_le_bytes());
        writer.write_all(&hdr)?;

        write_cones(&mut writer, cones)?;
        write_indices(&mut writer, &P.colptr, index_u32)?;
        write_indices(&mut writer, &P.rowval, index_u32)?;
        write_scalars(&mut writer, &P.nzval, fmt)?;
        write_scalars(&mut writer, q, fmt)?;
        write_indices(&mut writer, &A.colptr, index_u32)?;
        write_indices(&mut writer, &A.rowval, index_u32)?;
        write_scalars(&mut writer, &A.nzval, fmt)?;
        write_scalars(&mut writer, b, fmt)?;
        if !sampled.is_empty() {
            write_sampled(&mut writer, sampled, fmt)?;
        }
        if !settings_bytes.is_empty() {
            writer.write_all(settings_bytes)?;
        }
        if !sampled_meta_json.is_empty() {
            writer.write_all(&(sampled_meta_json.len() as u64).to_le_bytes())?;
            writer.write_all(sampled_meta_json)?;
        }
        Ok(())
    }

    /// Build a solver directly from this binary problem using caller-supplied settings.
    pub fn into_solver_with_settings(
        self,
        settings: super::DefaultSettings<T>,
    ) -> Result<DefaultSolver<T>, SolverError> {
        let prepared = if !self.sampled.is_empty() {
            super::PreparedProblem::new_sampled_cow(
                std::borrow::Cow::Owned(self.P),
                std::borrow::Cow::Owned(self.q),
                std::borrow::Cow::Owned(self.A),
                std::borrow::Cow::Owned(self.b),
                &self.cones,
                self.sampled,
                settings,
            )?
        } else {
            super::PreparedProblem::new_cow(
                std::borrow::Cow::Owned(self.P),
                std::borrow::Cow::Owned(self.q),
                std::borrow::Cow::Owned(self.A),
                std::borrow::Cow::Owned(self.b),
                &self.cones,
                settings,
            )?
        };
        DefaultSolver::from_prepared(prepared)
    }
}

#[cfg(feature = "serde")]
impl<T: FloatT + serde::Serialize + serde::de::DeserializeOwned> super::JsonProblem<T> {
    /// Read a `.sdpxb` binary conic problem file into a `JsonProblem<T>` along with
    /// any embedded sampled recovery metadata JSON bytes.
    pub fn read_binary_with_meta(reader: impl Read) -> Result<(Self, Vec<u8>), SolverError> {
        let bin = BinaryProblem::<T>::read(reader)?;
        let settings = if bin.settings_json.is_empty() {
            super::DefaultSettings::<T>::default()
        } else {
            serde_json::from_slice(&bin.settings_json)?
        };
        Ok((
            Self {
                P: bin.P,
                q: bin.q,
                A: bin.A,
                b: bin.b,
                cones: bin.cones,
                settings,
                sampled: bin.sampled,
            },
            bin.sampled_meta_json,
        ))
    }

    /// Read a `.sdpxb` binary conic problem file into a `JsonProblem<T>`.
    pub fn read_binary(reader: impl Read) -> Result<Self, SolverError> {
        Self::read_binary_with_meta(reader).map(|(p, _)| p)
    }

    /// Read either a `.sdpxb` binary problem or a conic JSON problem, returning
    /// any embedded `.sdpxb` sampled recovery metadata JSON bytes.
    pub fn read_auto_with_meta(
        mut reader: impl std::io::BufRead,
    ) -> Result<(Self, Vec<u8>), SolverError> {
        let peek = reader.fill_buf()?;
        if peek.len() >= SDPXB_MAGIC.len() {
            return if &peek[..SDPXB_MAGIC.len()] == SDPXB_MAGIC {
                Self::read_binary_with_meta(reader)
            } else {
                Self::read(reader).map(|p| (p, Vec::new()))
            };
        }
        let mut prefix = [0u8; 8];
        let mut filled = 0usize;
        while filled < prefix.len() {
            let n = reader.read(&mut prefix[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        let chained = std::io::Cursor::new(prefix[..filled].to_vec()).chain(reader);
        if filled == SDPXB_MAGIC.len() && &prefix == SDPXB_MAGIC {
            Self::read_binary_with_meta(chained)
        } else {
            Self::read(std::io::BufReader::with_capacity(4 << 20, chained))
                .map(|p| (p, Vec::new()))
        }
    }

    /// Read either a `.sdpxb` binary problem or a conic JSON problem,
    /// auto-detecting the format from the leading 8 magic bytes.
    pub fn read_auto(reader: impl std::io::BufRead) -> Result<Self, SolverError> {
        Self::read_auto_with_meta(reader).map(|(p, _)| p)
    }

    /// Write this problem in `.sdpxb` binary format using precision-appropriate defaults.
    pub fn write_binary(&self, writer: impl Write) -> Result<(), SolverError> {
        self.write_binary_with(writer, BinaryOptions::default_for::<T>())
    }

    /// Write this problem in `.sdpxb` binary format with embedded sampled metadata JSON.
    pub fn write_binary_with_meta(
        &self,
        writer: impl Write,
        sampled_meta_json: &[u8],
    ) -> Result<(), SolverError> {
        let opts = BinaryOptions::default_for::<T>();
        let settings_json = if opts.include_settings {
            serde_json::to_vec(&self.settings)?
        } else {
            Vec::new()
        };
        BinaryProblem::write_parts_with_meta(
            writer,
            &self.P,
            &self.q,
            &self.A,
            &self.b,
            &self.cones,
            &self.sampled,
            &settings_json,
            sampled_meta_json,
            opts,
        )
    }

    /// Write this problem in `.sdpxb` binary format with explicit encoding options.
    pub fn write_binary_with(
        &self,
        writer: impl Write,
        opts: BinaryOptions,
    ) -> Result<(), SolverError> {
        let settings_json = if opts.include_settings {
            serde_json::to_vec(&self.settings)?
        } else {
            Vec::new()
        };
        BinaryProblem::write_parts(
            writer,
            &self.P,
            &self.q,
            &self.A,
            &self.b,
            &self.cones,
            &self.sampled,
            &settings_json,
            opts,
        )
    }
}
