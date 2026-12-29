//! Iterate checkpoint/restart for the replicated solver (v1.0, `SDPXCKP1`).
//!
//! A file holds an accepted iterate `(x, s, z, τ, κ)` in internal coordinates
//! together with equilibration `(d, e, c)`, internal cone descriptors (supporting
//! append-cone warm starts), and exact row automorphism maps, all in the
//! pointer-free canonical scalar wire format.
use crate::algebra::FloatT;
use crate::solver::SupportedConeT;
use std::io::{self, Error, ErrorKind};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"SDPXCKP1";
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

/// FNV-1a over integers and canonical scalar wire encodings.
/// Keeps exact bytewise FNV-1a compatibility with `SDPXCKP1` checkpoint files
/// while using a stack wire buffer to avoid per-scalar heap allocations.
#[derive(Clone, Copy)]
pub(crate) struct Fnv(u64);
impl Fnv {
    pub fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    #[inline]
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
    pub fn words_parallel(&mut self, ws: &[usize], _pool: Option<&rayon::ThreadPool>) {
        self.words(ws);
    }
    pub fn scalars_parallel<T: FloatT>(&mut self, vs: &[T], pool: Option<&rayon::ThreadPool>) {
        self.word(vs.len() as u64);
        let wire_len = T::wire_size().unwrap_or(0);
        if wire_len == 0 {
            return;
        }
        const PAR_MIN: usize = 16384;
        const CHUNK: usize = 65536;
        if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1 && vs.len() >= PAR_MIN) {
            use rayon::prelude::*;
            let mut bytes = vec![0u8; CHUNK * wire_len];
            let mut ok = vec![0u8; CHUNK];
            for chunk in vs.chunks(CHUNK) {
                let len = chunk.len();
                let b_slice = &mut bytes[..len * wire_len];
                let ok_slice = &mut ok[..len];
                pool.install(|| {
                    b_slice
                        .par_chunks_exact_mut(wire_len)
                        .zip(ok_slice.par_iter_mut())
                        .zip(chunk.par_iter())
                        .for_each(|((dst, flag), &v)| {
                            *flag = u8::from(v.write_wire(dst));
                        });
                });
                let mut h = self.0;
                for (dst, &flag) in b_slice.chunks_exact(wire_len).zip(ok_slice.iter()) {
                    if flag != 0 {
                        for &byte in dst {
                            h = (h ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                        }
                    }
                }
                self.0 = h;
            }
            return;
        }
        let mut stack_buf = [0u8; 288];
        let mut heap_buf = if wire_len > stack_buf.len() {
            vec![0u8; wire_len]
        } else {
            Vec::new()
        };
        let buf: &mut [u8] = if wire_len <= stack_buf.len() {
            &mut stack_buf[..wire_len]
        } else {
            &mut heap_buf[..wire_len]
        };
        for &v in vs {
            if v.write_wire(buf) {
                for &byte in buf.iter() {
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
    pub(crate) fixed_tau: bool,
    /// True when produced by cross-precision conversion (`cast_precision`);
    /// prevents cross-precision checkpoints from ever taking the `Exact` path.
    pub(crate) cross_precision: bool,
    /// Internal cone descriptors recorded in this checkpoint.
    pub(crate) cones: Vec<SupportedConeT>,
    pub(crate) tau: T,
    pub(crate) kappa: T,
    pub(crate) c: T,
    pub(crate) x: Vec<T>,
    pub(crate) s: Vec<T>,
    pub(crate) z: Vec<T>,
    pub(crate) d: Vec<T>,
    pub(crate) e: Vec<T>,
    /// Row automorphisms active for this iterate.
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

impl<T: FloatT> Checkpoint<T> {
    /// Convert this checkpoint to another scalar precision `U` (e.g., lifting a
    /// converged `Bits256` cruise iterate into a `Bits512` warm start).
    /// Widening conversions are bit-exact in binary; narrowing conversions use a
    /// single round-to-nearest-even and reject non-positive homogenization/scaling.
    pub fn cast_precision<U: FloatT>(&self) -> io::Result<Checkpoint<U>> {
        let conv = |v: &T| -> io::Result<U> {
            let (neg, limbs, exp2) = v
                .into_dyadic()
                .ok_or_else(|| bad("non-finite scalar during checkpoint precision cast"))?;
            let u = U::from_dyadic(neg, &limbs, exp2)
                .ok_or_else(|| bad("checkpoint precision cast overflowed"))?;
            if !u.is_finite() {
                return Err(bad("non-finite scalar during checkpoint precision cast"));
            }
            // Reject silent underflow of nonzero coordinates during widening.
            if U::PRECISION_BITS >= T::PRECISION_BITS && !limbs.is_empty() && u == U::zero() {
                return Err(bad(
                    "nonzero checkpoint scalar underflowed to zero during widening cast",
                ));
            }
            Ok(u)
        };
        let conv_pos = |v: &T| -> io::Result<U> {
            let u = conv(v)?;
            if u <= U::zero() {
                return Err(bad(
                    "checkpoint homogenization or scaling underflowed to nonpositive",
                ));
            }
            Ok(u)
        };
        let conv_vec = |vs: &[T]| -> io::Result<Vec<U>> { vs.iter().map(conv).collect() };
        let conv_pos_vec = |vs: &[T]| -> io::Result<Vec<U>> { vs.iter().map(conv_pos).collect() };
        let tau = conv_pos(&self.tau)?;
        let kappa = conv_pos(&self.kappa)?;
        let c = conv_pos(&self.c)?;
        if !(U::recip(tau).is_finite() && U::recip(c).is_finite()) {
            return Err(bad("checkpoint homogenization or scaling reciprocal overflowed"));
        }
        Ok(Checkpoint {
            // Explicit cross-precision provenance forces the warm remap path
            // rather than relying on mutating the values fingerprint.
            structure: self.structure,
            values: self.values,
            iter: self.iter,
            presolved: self.presolved,
            fixed_tau: self.fixed_tau,
            cross_precision: true,
            cones: self.cones.clone(),
            tau,
            kappa,
            c,
            x: conv_vec(&self.x)?,
            s: conv_vec(&self.s)?,
            z: conv_vec(&self.z)?,
            d: conv_pos_vec(&self.d)?,
            e: conv_pos_vec(&self.e)?,
            soc3_boosts: self.soc3_boosts.clone(),
            lin_shifts: self.lin_shifts.clone(),
        })
    }

    /// Embed the old columns into a strictly larger primal space. Entry
    /// `columns[j]` is the new index of old column j. New coordinates start
    /// at zero. Row prefixes and cone interiors are handled by the ordinary
    /// checkpoint restore, including changes to the equilibration and boosts.
    /// The column layout must be the original one (no presolve eliminations).
    pub fn extend_columns(mut self, n: usize, columns: &[usize]) -> io::Result<Self> {
        if self.presolved || n <= self.n() || columns.len() != self.n() {
            return Err(bad(
                "expected one destination per original column and a larger, unreduced problem",
            ));
        }
        let mut x = vec![T::zero(); n];
        let mut d = vec![T::zero(); n];
        for (i, &j) in columns.iter().enumerate() {
            if j >= n || d[j] != T::zero() {
                return Err(bad("column embedding must be injective and in range"));
            }
            x[j] = self.x[i];
            d[j] = self.d[i];
        }
        for v in &mut d {
            if *v == T::zero() {
                *v = T::one();
            }
        }
        self.x = x;
        self.d = d;
        // Preserve the source identity. The dimension change forces the
        // normal warm remap, never exact same-problem continuation.
        Ok(self)
    }

    /// Deterministic 256-bit digest of the entire canonical checkpoint payload
    /// (for MPI rank agreement before starting numerical collectives).
    #[cfg(feature = "serde")]
    pub fn canonical_digest(&self) -> io::Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        let bytes = encode_bytes(
            Identity {
                structure: self.structure,
                values: self.values,
            },
            self.iter,
            self.presolved,
            self.fixed_tau,
            &self.cones,
            [self.tau, self.kappa, self.c],
            [&self.x, &self.s, &self.z, &self.d, &self.e],
            &self.soc3_boosts,
            &self.lin_shifts,
        )?;
        let mut h = Sha256::new();
        h.update(&bytes);
        h.update([u8::from(self.cross_precision)]);
        Ok(h.finalize().into())
    }

    /// Complete canonical 256-bit MPI agreement signature covering checkpoint
    /// presence, full payload (including cones, scales, automorphisms, and
    /// cross-precision provenance), and restoration policy flags.
    pub(crate) fn mpi_signature(
        ck: Option<&Self>,
        centered_disc: bool,
        preserve_barrier: bool,
    ) -> io::Result<[u8; 32]> {
        let Some(ck) = ck else {
            return Ok([0u8; 32]);
        };
        let policy_byte =
            1u8 | (u8::from(centered_disc) << 1) | (u8::from(preserve_barrier) << 2);
        #[cfg(feature = "serde")]
        {
            use sha2::{Digest, Sha256};
            let base = ck.canonical_digest()?;
            let mut h = Sha256::new();
            h.update(base);
            h.update([policy_byte]);
            let mut sig: [u8; 32] = h.finalize().into();
            if sig == [0u8; 32] {
                sig[0] = 1;
            }
            Ok(sig)
        }
        #[cfg(not(feature = "serde"))]
        {
            let mut h0 = Fnv::new();
            h0.word(u64::from(policy_byte));
            h0.word(T::wire_tag());
            h0.word(ck.structure);
            h0.word(ck.values);
            h0.word(u64::from(ck.iter));
            h0.word(
                u64::from(ck.presolved)
                    | (u64::from(ck.fixed_tau) << 1)
                    | (u64::from(ck.cross_precision) << 2),
            );
            h0.word(ck.cones.len() as u64);
            for cone in &ck.cones {
                let (kind, aux, dim) = cone.to_wire_record().map_err(bad)?;
                h0.word(u64::from(kind));
                h0.word(u64::from(aux));
                h0.word(dim);
            }
            h0.word(ck.soc3_boosts.len() as u64);
            for b in &ck.soc3_boosts {
                h0.word(b.r0 as u64);
                h0.word(u64::from(b.shift));
                h0.word(u64::from(b.axis));
                h0.word(u64::from(b.sign_pos));
            }
            h0.word(ck.lin_shifts.len() as u64);
            for &(row, sh) in &ck.lin_shifts {
                h0.word(row as u64);
                h0.word(sh as u64);
            }
            h0.scalars_parallel(&[ck.tau, ck.kappa, ck.c], None);
            h0.scalars_parallel(&ck.x, None);
            let mut h1 = Fnv::new();
            h1.scalars_parallel(&ck.s, None);
            let mut h2 = Fnv::new();
            h2.scalars_parallel(&ck.z, None);
            let mut h3 = Fnv::new();
            h3.scalars_parallel(&ck.d, None);
            h3.scalars_parallel(&ck.e, None);
            let mut out = [0u8; 32];
            out[0..8].copy_from_slice(&h0.finish().to_le_bytes());
            out[8..16].copy_from_slice(&h1.finish().to_le_bytes());
            out[16..24].copy_from_slice(&h2.finish().to_le_bytes());
            out[24..32].copy_from_slice(&h3.finish().to_le_bytes());
            if out == [0u8; 32] {
                out[0] = 1;
            }
            Ok(out)
        }
    }

    /// Atomically serialize this snapshot to disk (`SDPXCKP1`).
    pub(crate) fn write_file(&self, path: &Path) -> io::Result<()> {
        write(
            path,
            Identity {
                structure: self.structure,
                values: self.values,
            },
            self.iter,
            self.presolved,
            self.fixed_tau,
            &self.cones,
            [self.tau, self.kappa, self.c],
            [&self.x, &self.s, &self.z, &self.d, &self.e],
            &self.soc3_boosts,
            &self.lin_shifts,
        )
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

fn encode_cones(out: &mut Vec<u8>, cones: &[SupportedConeT]) -> io::Result<()> {
    out.extend_from_slice(&(cones.len() as u64).to_le_bytes());
    for cone in cones {
        let (kind, aux, dim) = cone.to_wire_record().map_err(bad)?;
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&aux.to_le_bytes());
        out.extend_from_slice(&dim.to_le_bytes());
    }
    Ok(())
}

fn decode_cones(bytes: &[u8], cursor: &mut usize, m: usize) -> io::Result<Vec<SupportedConeT>> {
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
        if dim > m || aux as usize > m || (kind == 8 && (dim == 0 || aux as usize >= dim)) {
            return Err(bad("invalid checkpoint cone dimensions"));
        }
        let cone = SupportedConeT::from_wire_record(kind, aux, dim).map_err(bad)?;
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
    target_cones: &[SupportedConeT],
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
    if ck.structure == target_structure && m_old == target_m {
        if ck.cones != target_cones {
            return Err(bad("checkpoint descriptors disagree with its structure"));
        }
        return Ok(ConeMatch::SameCones);
    }
    let old_cones = ck.cones.as_slice();
    let old_rows = crate::solver::default::checked_cone_rows(old_cones)
        .map_err(|_| bad("checkpoint cone row count overflow or invalid cone"))?;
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

fn encode_automorphisms(
    out: &mut Vec<u8>,
    soc3_boosts: &[crate::solver::default::Soc3Boost],
    lin_shifts: &[(usize, i64)],
) {
    out.extend_from_slice(&(soc3_boosts.len() as u64).to_le_bytes());
    for b in soc3_boosts {
        out.extend_from_slice(&(b.r0 as u64).to_le_bytes());
        out.extend_from_slice(&b.shift.to_le_bytes());
        out.push(b.axis);
        out.push(u8::from(b.sign_pos));
    }
    out.extend_from_slice(&(lin_shifts.len() as u64).to_le_bytes());
    for &(row, sh) in lin_shifts {
        out.extend_from_slice(&(row as u64).to_le_bytes());
        out.extend_from_slice(&sh.to_le_bytes());
    }
}

fn decode_automorphisms(
    bytes: &[u8],
    cursor: &mut usize,
    ck_m: usize,
    cones: &[SupportedConeT],
) -> io::Result<(Vec<crate::solver::default::Soc3Boost>, Vec<(usize, i64)>)> {
    if bytes.len().saturating_sub(*cursor) < 8 {
        return Err(bad("truncated checkpoint boost count"));
    }
    let n_soc = usize::try_from(u64::from_le_bytes(
        bytes[*cursor..*cursor + 8].try_into().unwrap(),
    ))
    .map_err(|_| bad("checkpoint boost count overflow"))?;
    *cursor += 8;
    if n_soc.saturating_mul(14) > bytes.len().saturating_sub(*cursor) {
        return Err(bad("truncated checkpoint boost trailer"));
    }
    let mut soc = Vec::with_capacity(n_soc);
    let mut min_next_r0 = 0usize;
    for _ in 0..n_soc {
        let r0 = usize::try_from(u64::from_le_bytes(
            bytes[*cursor..*cursor + 8].try_into().unwrap(),
        ))
        .map_err(|_| bad("checkpoint boost row overflow"))?;
        let shift = u32::from_le_bytes(bytes[*cursor + 8..*cursor + 12].try_into().unwrap());
        let axis = bytes[*cursor + 12];
        let sign_b = bytes[*cursor + 13];
        *cursor += 14;
        if r0 < min_next_r0
            || r0.checked_add(3).is_none_or(|end| end > ck_m)
            || (axis != 1 && axis != 2)
            || sign_b > 1
            || !(1..=1024).contains(&shift)
        {
            return Err(bad("invalid Q_3 boost record in checkpoint trailer"));
        }
        min_next_r0 = r0 + 3;
        soc.push(crate::solver::default::Soc3Boost {
            r0,
            axis,
            sign_pos: sign_b != 0,
            shift,
        });
    }
    if bytes.len().saturating_sub(*cursor) < 8 {
        return Err(bad("truncated checkpoint lin_shift count"));
    }
    let n_lin = usize::try_from(u64::from_le_bytes(
        bytes[*cursor..*cursor + 8].try_into().unwrap(),
    ))
    .map_err(|_| bad("checkpoint lin_shift count overflow"))?;
    *cursor += 8;
    if n_lin.saturating_mul(16) > bytes.len().saturating_sub(*cursor) {
        return Err(bad("truncated checkpoint lin_shift trailer"));
    }
    let mut lin = Vec::with_capacity(n_lin);
    let mut prev_row: Option<usize> = None;
    for _ in 0..n_lin {
        let row = usize::try_from(u64::from_le_bytes(
            bytes[*cursor..*cursor + 8].try_into().unwrap(),
        ))
        .map_err(|_| bad("checkpoint lin_shift row overflow"))?;
        let sh = i64::from_le_bytes(bytes[*cursor + 8..*cursor + 16].try_into().unwrap());
        *cursor += 16;
        // The writer uses minus the stored MPFR exponent (an i32).
        if row >= ck_m
            || prev_row.is_some_and(|p| row <= p)
            || sh
                .checked_neg()
                .and_then(|e| i32::try_from(e).ok())
                .is_none()
        {
            return Err(bad("invalid lin_shift record in checkpoint trailer"));
        }
        prev_row = Some(row);
        lin.push((row, sh));
    }
    // Both lists are sorted. Validate the coordinates in one pass before
    // letting a restart transform even one row of the iterate.
    let (mut si, mut li, mut start) = (0, 0, 0usize);
    for cone in cones {
        let size = crate::solver::default::checked_cone_size(cone)
            .map_err(|_| bad("invalid checkpoint cone dimensions"))?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| bad("checkpoint row overflow"))?;
        if soc.get(si).is_some_and(|b| b.r0 < end) {
            if soc[si].r0 != start || !matches!(cone, SupportedConeT::SecondOrderConeT(3)) {
                return Err(bad("checkpoint boost does not start at a Q_3 block"));
            }
            si += 1;
        }
        while lin.get(li).is_some_and(|&(row, _)| row < end) {
            if !matches!(cone, SupportedConeT::NonnegativeConeT(_)) {
                return Err(bad("checkpoint row shift is outside a nonnegative cone"));
            }
            li += 1;
        }
        start = end;
    }
    if start != ck_m || si != soc.len() || li != lin.len() {
        return Err(bad("checkpoint row maps do not match cone dimensions"));
    }
    Ok((soc, lin))
}

/// Encode canonical `SDPXCKP1` (v1.0) bytes in memory.
#[allow(clippy::too_many_arguments)]
fn encode_bytes<T: FloatT>(
    id: Identity,
    iter: u32,
    presolved: bool,
    fixed_tau: bool,
    cones: &[SupportedConeT],
    scalars: [T; 3],
    vectors: [&[T]; 5],
    soc3_boosts: &[crate::solver::default::Soc3Boost],
    lin_shifts: &[(usize, i64)],
) -> io::Result<Vec<u8>> {
    let size = wire_size::<T>()?;
    let (n, m) = (vectors[0].len(), vectors[1].len());
    let count = 3 + vectors.iter().map(|v| v.len()).sum::<usize>();
    let auto_bytes = 16 + soc3_boosts.len() * 14 + lin_shifts.len() * 16;
    let mut out = Vec::with_capacity(HEADER + size * count + 1 + 8 + cones.len() * 16 + auto_bytes);
    out.extend_from_slice(MAGIC);
    for w in [T::wire_tag(), id.structure, id.values] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&iter.to_le_bytes());
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&(m as u64).to_le_bytes());
    for &v in scalars.iter().chain(vectors.into_iter().flatten()) {
        push_scalar(&mut out, v, size)?;
    }
    out.push(u8::from(presolved) | (u8::from(fixed_tau) << 1));
    encode_cones(&mut out, cones)?;
    encode_automorphisms(&mut out, soc3_boosts, lin_shifts);
    Ok(out)
}

/// Write atomically (temporary file, then rename) in canonical `SDPXCKP1` (v1.0)
/// format. `vectors` are `[x, s, z, d, e]`; `scalars` are `[τ, κ, c]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write<T: FloatT>(
    path: &Path,
    id: Identity,
    iter: u32,
    presolved: bool,
    fixed_tau: bool,
    cones: &[SupportedConeT],
    scalars: [T; 3],
    vectors: [&[T]; 5],
    soc3_boosts: &[crate::solver::default::Soc3Boost],
    lin_shifts: &[(usize, i64)],
) -> io::Result<()> {
    let out = encode_bytes(
        id,
        iter,
        presolved,
        fixed_tau,
        cones,
        scalars,
        vectors,
        soc3_boosts,
        lin_shifts,
    )?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".part");
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, path)
}

/// Decode canonical `SDPXCKP1` bytes at exact scalar type `T`.
fn read_bytes<T: FloatT>(bytes: &[u8], n: usize, m: usize) -> io::Result<Checkpoint<T>> {
    let size = wire_size::<T>()?;
    if bytes.len() < HEADER || &bytes[..8] != MAGIC {
        return Err(bad("not an SDPX v1.0 checkpoint"));
    }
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
    if bytes.len().saturating_sub(scalars_end) < 25 {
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
    let mut cursor = scalars_end;
    let flags_byte = bytes[cursor];
    if flags_byte > 3 {
        return Err(bad("invalid flags byte in checkpoint trailer"));
    }
    cursor += 1;
    let cones = decode_cones(bytes, &mut cursor, ck_m)?;
    let (soc3_boosts, lin_shifts) = decode_automorphisms(bytes, &mut cursor, ck_m, &cones)?;
    if cursor != bytes.len() {
        return Err(bad("checkpoint has trailing bytes"));
    }
    Ok(Checkpoint {
        structure,
        values: values_hash,
        iter,
        presolved: (flags_byte & 1) != 0,
        fixed_tau: (flags_byte & 2) != 0,
        cross_precision: false,
        cones,
        tau: head[0],
        kappa: head[1],
        c: head[2],
        x,
        s,
        z,
        d,
        e,
        soc3_boosts,
        lin_shifts,
    })
}

macro_rules! cross_precision_reader {
    ([] $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        fn read_cast_bytes<T: FloatT>(
            tag: u64,
            bytes: &[u8],
            n: usize,
            m: usize,
        ) -> io::Result<Checkpoint<T>> {
            $(
                if tag == <$scalar as sdpx_arithmetic::Scalar>::wire_tag() {
                    if <$scalar as sdpx_arithmetic::Scalar>::PRECISION_BITS > T::PRECISION_BITS {
                        return Err(bad(&format!(
                            "checkpoint precision ({}-bit) exceeds solver precision ({}-bit); \
                             only widening cross-precision restart is supported",
                            <$scalar as sdpx_arithmetic::Scalar>::PRECISION_BITS,
                            T::PRECISION_BITS
                        )));
                    }
                    return read_bytes::<$scalar>(bytes, n, m)?.cast_precision::<T>();
                }
            )*
            Err(bad(
                "checkpoint precision is unsupported or differs from compiled precisions",
            ))
        }
    };
}
sdpx_arithmetic::with_frontend_precisions!(cross_precision_reader);

/// Read a canonical `SDPXCKP1` (v1.0) checkpoint file and validate precision,
/// scalar finiteness, positivity, cone layout, and dimension bounds (`ck.n == n`, `ck.m <= m`).
/// If the file was written at another compiled precision (e.g. a 256-bit cruise
/// checkpoint restarting a 512-bit solve), it is automatically cast via
/// [`Checkpoint::cast_precision`].
pub(crate) fn read<T: FloatT>(path: &Path, n: usize, m: usize) -> io::Result<Checkpoint<T>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < HEADER || &bytes[..8] != MAGIC {
        return Err(bad("not an SDPX v1.0 checkpoint"));
    }
    let tag = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    if tag == T::wire_tag() {
        read_bytes::<T>(&bytes, n, m)
    } else {
        read_cast_bytes::<T>(tag, &bytes, n, m)
    }
}

#[test]
fn checkpoint_v1_wire_roundtrip_and_row_map_validation() {
    use crate::solver::default::Soc3Boost;
    use num_traits::One;
    type T = sdpx_arithmetic::Bits256;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("row.ckpt");
    let cones = [
        SupportedConeT::SecondOrderConeT(3),
        SupportedConeT::NonnegativeConeT(2),
    ];
    let one = T::one();
    let rows = [one; 5];
    let cols = [one];
    let id = Identity {
        structure: 31,
        values: 9,
    };
    let write_maps = |soc: &[Soc3Boost], lin: &[(usize, i64)]| {
        write(
            &path,
            id,
            17,
            false,
            false,
            &cones,
            [one; 3],
            [&cols, &rows, &rows, &cols, &rows],
            soc,
            lin,
        )
        .unwrap();
        std::fs::read(&path).unwrap()
    };
    let plain = write_maps(&[], &[]);
    assert_eq!(&plain[..8], MAGIC);
    assert_eq!(read::<T>(&path, 1, 5).unwrap().cones, cones);
    let b = Soc3Boost {
        r0: 0,
        axis: 2,
        sign_pos: false,
        shift: 200,
    };
    let shifts = [(3, 6000), (4, -5000)];
    let bytes = write_maps(&[b], &shifts);
    assert_eq!(&bytes[..8], MAGIC);
    let ck = read::<T>(&path, 1, 5).unwrap();
    assert_eq!(ck.soc3_boosts, [b]);
    assert_eq!(ck.lin_shifts, shifts);
    // A row in bounds can still be in the wrong cone.
    for (boost, lin) in [
        (Soc3Boost { r0: 1, ..b }, shifts),
        (Soc3Boost { axis: 0, ..b }, shifts),
        (b, [(2, 1), (3, 1)]),
        (b, [(3, 1), (3, 1)]),
        (b, [(3, i64::MIN), (4, 1)]),
    ] {
        write_maps(&[boost], &lin);
        assert!(read::<T>(&path, 1, 5).is_err());
    }
    std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(read::<T>(&path, 1, 5).is_err());
}

#[test]
fn checkpoint_cast_precision_exact_binary_and_rejects_underflow() {
    use num_traits::{FromPrimitive, One};
    use sdpx_arithmetic::{Bits128, Bits256, Scalar};

    // Binary widening f64(0.1) -> Bits128 must match exact IEEE-754 dyadic value,
    // not decimal "0.1".
    let ck64 = Checkpoint::<f64> {
        structure: 1,
        values: 2,
        iter: 5,
        presolved: false,
        fixed_tau: true,
        cross_precision: false,
        cones: vec![SupportedConeT::NonnegativeConeT(1)],
        tau: 1.0,
        kappa: 0.5,
        c: 1.0,
        x: vec![0.1f64],
        s: vec![1.0],
        z: vec![1.0],
        d: vec![1.0],
        e: vec![1.0],
        soc3_boosts: Vec::new(),
        lin_shifts: Vec::new(),
    };
    let ck128 = ck64.cast_precision::<Bits128>().unwrap();
    assert!(ck128.fixed_tau);
    assert_eq!(ck128.x[0], Bits128::from_f64(0.1f64).unwrap());

    // Extreme MPFR exponent near `emin` (`Bits128::min_positive_value()`) must
    // widen into `Bits256` with the exact exponent (no clamping error).
    let min128 = Bits128::min_positive_value();
    let ck_min = Checkpoint::<Bits128> {
        structure: 1,
        values: 2,
        iter: 5,
        presolved: false,
        fixed_tau: true,
        cross_precision: false,
        cones: vec![SupportedConeT::NonnegativeConeT(1)],
        tau: Bits128::one(),
        kappa: Bits128::one(),
        c: Bits128::one(),
        x: vec![min128],
        s: vec![Bits128::one()],
        z: vec![Bits128::one()],
        d: vec![Bits128::one()],
        e: vec![Bits128::one()],
        soc3_boosts: Vec::new(),
        lin_shifts: Vec::new(),
    };
    let ck_min256 = ck_min.cast_precision::<Bits256>().unwrap();
    assert_eq!(ck_min256.x[0], Bits256::min_positive_value());

    // Narrowing MPFR kappa = 1e-400 -> f64 underflows to 0 and must be rejected.
    let tiny = "1e-400".parse::<Bits256>().unwrap();
    let ck256 = Checkpoint::<Bits256> {
        structure: 1,
        values: 2,
        iter: 5,
        presolved: false,
        fixed_tau: false,
        cross_precision: false,
        cones: vec![SupportedConeT::NonnegativeConeT(1)],
        tau: Bits256::one(),
        kappa: tiny,
        c: Bits256::one(),
        x: vec![Bits256::one()],
        s: vec![Bits256::one()],
        z: vec![Bits256::one()],
        d: vec![Bits256::one()],
        e: vec![Bits256::one()],
        soc3_boosts: Vec::new(),
        lin_shifts: Vec::new(),
    };
    assert!(ck256.cast_precision::<f64>().is_err());

    // File-based widening restart: 256-bit and 512-bit checkpoints lift bit-exact into 768-bit.
    let tmp = tempfile::tempdir().unwrap();
    let p256 = tmp.path().join("ck256.ckp");
    ck256.write_file(&p256).unwrap();
    let expected768 = ck256.cast_precision::<sdpx_arithmetic::Bits768>().unwrap();
    let lifted768 = read::<sdpx_arithmetic::Bits768>(&p256, 1, 1).unwrap();
    assert!(lifted768.cross_precision);
    assert_eq!(lifted768.iter, 5);
    assert_eq!(lifted768.kappa, expected768.kappa);

    let ck512 = ck256.cast_precision::<sdpx_arithmetic::Bits512>().unwrap();
    let p512 = tmp.path().join("ck512.ckp");
    ck512.write_file(&p512).unwrap();
    let lifted768_from_512 = read::<sdpx_arithmetic::Bits768>(&p512, 1, 1).unwrap();
    assert!(lifted768_from_512.cross_precision);
    assert_eq!(lifted768_from_512.kappa, expected768.kappa);
}
