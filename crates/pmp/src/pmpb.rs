//! Compact binary Polynomial Matrix Program format (`.pmpb`, v1.0).
//!
//! Eliminates decimal text serialization and parsing when passing high-precision
//! PMPs between Rust/C++ conformal-block generators and `sdpx-pmp2sdp` / `sdpx`.
//!
//! Layout (little-endian):
//! - Fixed 48-byte header:
//!   - `[0..8]`   magic `b"PMPB\0\0\x01\0"`
//!   - `[8..12]`  flags: bit 0 (`1`) = explicit `normalization` vector present
//!   - `[12..16]` `wire_size: u32` (`T::wire_size()`)
//!   - `[16..24]` `wire_tag: u64` (`T::wire_tag()`)
//!   - `[24..32]` `n_comp: u64` (number of objective/functional components)
//!   - `[32..40]` `n_matrices: u64`
//!   - `[40..48]` reserved (`0u64`)
//! - `objective[n_comp]` in canonical wire format
//! - Optional `normalization[n_comp]` in canonical wire format
//! - `n_matrices` matrix records:
//!   - `dim: u32`, `n_poles: u32`
//!   - `prefactor_constant: T`, `prefactor_base: T`, `poles[n_poles]: T`
//!   - Upper triangle (`col in 0..dim`, `row in 0..=col`, `comp in 0..n_comp`):
//!     - `len: u32` (`0` = zero polynomial, otherwise `len` ascending wire scalars)

use crate::{require, Normalization, Result, SampledColumns, SamplingGrid};
use sdpx_arithmetic::Scalar;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::str::FromStr;

pub const PMPB_MAGIC: &[u8; 8] = b"PMPB\0\0\x01\0";
const HEADER_BYTES: usize = 48;
const FLAG_HAS_NORMALIZATION: u32 = 1 << 0;

/// In-memory typed binary polynomial matrix block.
#[derive(Clone, Debug)]
pub struct BinaryPmpMatrix<T> {
    pub dim: usize,
    pub prefactor_constant: T,
    pub prefactor_base: T,
    pub poles: Vec<T>,
    /// Upper-triangular entries in column-major triangle order:
    /// index `col * (col + 1) / 2 + row` has length `n_comp`, each entry being
    /// ascending polynomial coefficients (empty = zero polynomial).
    pub upper: Vec<Vec<Vec<T>>>,
}

/// Typed binary Polynomial Matrix Program (`.pmpb` v1.0).
#[derive(Clone, Debug)]
pub struct BinaryPmp<T> {
    pub objective: Vec<T>,
    pub normalization: Option<Vec<T>>,
    pub matrices: Vec<BinaryPmpMatrix<T>>,
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn write_scalar<T: Scalar>(w: &mut impl Write, v: T, buf: &mut [u8]) -> Result<()> {
    require(v.is_finite(), "nonfinite scalar in .pmpb write")?;
    if !v.write_wire(buf) {
        return Err("scalar has no canonical wire encoding".into());
    }
    w.write_all(buf)?;
    Ok(())
}

fn read_scalar<T: Scalar>(r: &mut impl Read, buf: &mut [u8]) -> Result<T> {
    r.read_exact(buf)?;
    let v = T::read_wire(buf).ok_or("corrupt wire scalar in .pmpb")?;
    require(v.is_finite(), "nonfinite scalar in .pmpb")?;
    Ok(v)
}

impl<T: Scalar> BinaryPmp<T> {
    /// Write this typed PMP directly to a canonical `.pmpb` v1.0 file.
    pub fn write_file(&self, destination: impl AsRef<Path>) -> Result<()> {
        let destination = destination.as_ref();
        require(!destination.exists(), "output path already exists")?;
        require(!self.objective.is_empty(), "PMP objective cannot be empty")?;
        require(!self.matrices.is_empty(), "PMP must contain at least one matrix")?;
        let n_comp = self.objective.len();
        if let Some(norm) = &self.normalization {
            require(
                norm.len() == n_comp,
                "normalization and objective lengths differ",
            )?;
        }
        let wire_size = T::wire_size().ok_or("precision has no canonical wire encoding")?;
        let wire_tag = T::wire_tag();
        let flags = if self.normalization.is_some() {
            FLAG_HAS_NORMALIZATION
        } else {
            0
        };

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(destination)?;
        let res = (|| -> Result<()> {
            let mut w = BufWriter::with_capacity(4 << 20, file);
            let mut hdr = [0u8; HEADER_BYTES];
            hdr[0..8].copy_from_slice(PMPB_MAGIC);
            hdr[8..12].copy_from_slice(&flags.to_le_bytes());
            hdr[12..16].copy_from_slice(&(wire_size as u32).to_le_bytes());
            hdr[16..24].copy_from_slice(&wire_tag.to_le_bytes());
            hdr[24..32].copy_from_slice(&(n_comp as u64).to_le_bytes());
            hdr[32..40].copy_from_slice(&(self.matrices.len() as u64).to_le_bytes());
            w.write_all(&hdr)?;

            let mut sbuf = vec![0u8; wire_size];
            for &v in &self.objective {
                write_scalar(&mut w, v, &mut sbuf)?;
            }
            if let Some(norm) = &self.normalization {
                for &v in norm {
                    write_scalar(&mut w, v, &mut sbuf)?;
                }
            }
            for m in &self.matrices {
                let tri = m.dim * (m.dim + 1) / 2;
                require(
                    m.dim > 0 && m.upper.len() == tri,
                    "invalid matrix upper-triangle length in .pmpb",
                )?;
                w.write_all(&(m.dim as u32).to_le_bytes())?;
                w.write_all(&(m.poles.len() as u32).to_le_bytes())?;
                write_scalar(&mut w, m.prefactor_constant, &mut sbuf)?;
                write_scalar(&mut w, m.prefactor_base, &mut sbuf)?;
                for &p in &m.poles {
                    write_scalar(&mut w, p, &mut sbuf)?;
                }
                for entry in &m.upper {
                    require(
                        entry.len() == n_comp,
                        "polynomial vector length differs from objective",
                    )?;
                    for poly in entry {
                        let trimmed = poly
                            .iter()
                            .rposition(|x| !x.is_zero())
                            .map_or(0, |last| last + 1);
                        w.write_all(&(trimmed as u32).to_le_bytes())?;
                        for &c in &poly[..trimmed] {
                            write_scalar(&mut w, c, &mut sbuf)?;
                        }
                    }
                }
            }
            w.flush()?;
            Ok(())
        })();
        if res.is_err() {
            let _ = std::fs::remove_file(destination);
        }
        res
    }

    /// Read a canonical `.pmpb` v1.0 file at precision `T`.
    pub fn read_file(path: impl AsRef<Path>) -> Result<Self> {
        let mut r = BufReader::with_capacity(4 << 20, File::open(path)?);
        let mut hdr = [0u8; HEADER_BYTES];
        r.read_exact(&mut hdr)?;
        require(&hdr[0..8] == PMPB_MAGIC, "not an SDPX binary PMP (.pmpb) file")?;
        let flags = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        require(flags & !FLAG_HAS_NORMALIZATION == 0, "unsupported .pmpb flags")?;
        let wire_size = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let wire_tag = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let expected_size = T::wire_size().ok_or("precision has no canonical wire encoding")?;
        if wire_tag != T::wire_tag() || wire_size != expected_size {
            return Err(format!(
                ".pmpb wire format (tag=0x{wire_tag:x}, bytes={wire_size}) does not match {} bits",
                T::precision_bits()
            )
            .into());
        }
        let n_comp = usize::try_from(u64::from_le_bytes(hdr[24..32].try_into().unwrap()))
            .map_err(|_| "n_comp overflow")?;
        let n_matrices = usize::try_from(u64::from_le_bytes(hdr[32..40].try_into().unwrap()))
            .map_err(|_| "n_matrices overflow")?;
        require(n_comp > 0 && n_matrices > 0, "empty .pmpb program")?;

        let mut sbuf = vec![0u8; wire_size];
        let mut objective = Vec::with_capacity(n_comp);
        for _ in 0..n_comp {
            objective.push(read_scalar(&mut r, &mut sbuf)?);
        }
        let normalization = if (flags & FLAG_HAS_NORMALIZATION) != 0 {
            let mut norm = Vec::with_capacity(n_comp);
            for _ in 0..n_comp {
                norm.push(read_scalar(&mut r, &mut sbuf)?);
            }
            Some(norm)
        } else {
            None
        };

        let mut matrices = Vec::with_capacity(n_matrices);
        for _ in 0..n_matrices {
            let dim = read_u32(&mut r)? as usize;
            let n_poles = read_u32(&mut r)? as usize;
            require(dim > 0, "zero matrix dimension in .pmpb")?;
            let prefactor_constant = read_scalar(&mut r, &mut sbuf)?;
            let prefactor_base = read_scalar(&mut r, &mut sbuf)?;
            let mut poles = Vec::with_capacity(n_poles);
            for _ in 0..n_poles {
                poles.push(read_scalar(&mut r, &mut sbuf)?);
            }
            let tri = dim * (dim + 1) / 2;
            let mut upper = Vec::with_capacity(tri);
            for _ in 0..tri {
                let mut entry = Vec::with_capacity(n_comp);
                for _ in 0..n_comp {
                    let len = read_u32(&mut r)? as usize;
                    let mut poly = Vec::with_capacity(len);
                    for _ in 0..len {
                        poly.push(read_scalar(&mut r, &mut sbuf)?);
                    }
                    entry.push(poly);
                }
                upper.push(entry);
            }
            matrices.push(BinaryPmpMatrix {
                dim,
                prefactor_constant,
                prefactor_base,
                poles,
                upper,
            });
        }
        let mut extra = [0u8; 1];
        require(r.read(&mut extra)? == 0, "unexpected trailing bytes in .pmpb")?;

        Ok(Self {
            objective,
            normalization,
            matrices,
        })
    }
}

impl<T: Scalar + FromStr> BinaryPmp<T> {
    /// Sample all matrices in parallel (LPT-scheduled across up to `threads`
    /// workers; `threads == 0` uses all available cores), returning
    /// `(normalization, blocks, workers_used)`.
    pub fn sample_blocks(
        &self,
        threads: usize,
    ) -> Result<(Normalization<T>, Vec<SampledColumns<T>>, usize)> {
        let n_comp = self.objective.len();
        require(n_comp > 0, "objective must contain a constant coordinate")?;
        require(!self.matrices.is_empty(), "empty .pmpb program")?;
        let norm_vec = match &self.normalization {
            Some(v) => {
                require(v.len() == n_comp, "normalization length must match objective")?;
                v.clone()
            }
            None => {
                let mut v = vec![T::zero(); n_comp];
                v[0] = T::one();
                v
            }
        };
        for (i, m) in self.matrices.iter().enumerate() {
            require(m.dim > 0, "zero matrix dimension in BinaryPmp")?;
            let tri = m
                .dim
                .checked_add(1)
                .and_then(|v| m.dim.checked_mul(v))
                .map(|v| v / 2)
                .ok_or("BinaryPmp matrix dimension overflow")?;
            if m.upper.len() != tri {
                return Err(format!(
                    "block {i}: upper triangle has {} entries, expected {tri} for dim={}",
                    m.upper.len(),
                    m.dim
                )
                .into());
            }
            for (entry_idx, entry) in m.upper.iter().enumerate() {
                if entry.len() != n_comp {
                    return Err(format!(
                        "block {i}, entry {entry_idx}: has {} objective components, expected {n_comp}",
                        entry.len()
                    )
                    .into());
                }
            }
        }
        let norm = Normalization::new(&self.objective, norm_vec, None)?;
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let workers = if threads > 0 { threads } else { cores }
            .max(1)
            .min(self.matrices.len());
        let blocks = crate::parallel_lpt_map(
            &self.matrices,
            workers,
            |m| {
                let max_len = m
                    .upper
                    .iter()
                    .flatten()
                    .map(|p| p.len().max(1))
                    .max()
                    .unwrap_or(1);
                m.dim.saturating_mul(m.dim).saturating_mul(max_len)
            },
            |i, m| {
                let max_len = m
                    .upper
                    .iter()
                    .flatten()
                    .map(|p| p.len().max(1))
                    .max()
                    .unwrap_or(1);
                let grid = SamplingGrid::<T>::new(
                    max_len,
                    m.prefactor_constant,
                    m.prefactor_base,
                    m.poles.clone(),
                )
                .map_err(|e| format!("block {i}: {e}"))?;
                grid.sample(m.dim, &norm, |row, col, comp| {
                    &m.upper[col * (col + 1) / 2 + row][comp]
                })
                .map_err(|e| format!("block {i}: {e}").into())
            },
        )?;
        Ok((norm, blocks, workers))
    }

    /// Sample all matrices in parallel and write directly to `.sdpxb` v1.0.
    pub fn write_sdpxb(&self, destination: impl AsRef<Path>, threads: usize) -> Result<(usize, usize)> {
        let destination = destination.as_ref();
        require(!destination.exists(), "output path already exists")?;
        require(
            T::precision_bits() >= 128,
            "PMP conversion requires MPFR precision of at least 128 bits",
        )?;
        let (norm, blocks, workers) = self.sample_blocks(threads)?;
        let count = blocks.len();
        crate::write_sdpxb(&norm, &blocks, destination)?;
        Ok((count, workers))
    }
}
