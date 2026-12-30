//! Direct compact binary (`.sdpxb` v1.0) writer for sampled PMP outputs.
//!
//! Emits the exact canonical wire format read by `sdpx_solver::solver::BinaryProblem::read`
//! with `FLAG_SCALAR_WIRE | FLAG_HAS_SAMPLED | FLAG_HAS_SAMPLED_META`, avoiding MPFR-to-decimal
//! string formatting on export and decimal-to-MPFR parsing on solver load while preserving
//! objective offset and Gram matrix layout metadata.

use crate::{require, Normalization, Result, SampledColumns};
use sdpx_arithmetic::sdpxb::{
    CONE_KIND_PSD_TRIANGLE, CONE_KIND_ZERO, FLAG_HAS_SAMPLED, FLAG_HAS_SAMPLED_META,
    FLAG_INDEX_U32, FLAG_SCALAR_WIRE, HEADER_BYTES, MAX_JSON_BYTES, SDPXB_MAGIC,
};
use sdpx_arithmetic::Scalar;
use serde::Serialize;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;

const CHUNK_ELEMS: usize = 1 << 17;

struct WireJob {
    generation: u64,
    shutdown: bool,
    n_threads: usize,
    src_ptr: usize,
    dst_ptr: usize,
    len: usize,
    wire_size: usize,
    ok_ptr: usize,
    done: usize,
}

/// Persistent worker pool for `.sdpxb` binary wire encoding so large matrices
/// encode all chunks without spawning fresh OS threads per chunk.
struct WireEncoder<T: Scalar> {
    shared: std::sync::Arc<(std::sync::Mutex<WireJob>, std::sync::Condvar, std::sync::Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
    total_threads: usize,
    scratch: Vec<u8>,
    _marker: std::marker::PhantomData<fn(&[T])>,
}

impl<T: Scalar + Sync> WireEncoder<T> {
    fn new(wire_size: usize) -> Self {
        let total_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16);
        let shared = std::sync::Arc::new((
            std::sync::Mutex::new(WireJob {
                generation: 0,
                shutdown: false,
                n_threads: 1,
                src_ptr: 0,
                dst_ptr: 0,
                len: 0,
                wire_size,
                ok_ptr: 0,
                done: 0,
            }),
            std::sync::Condvar::new(),
            std::sync::Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(total_threads.saturating_sub(1));
        for tid in 1..total_threads {
            let shared_ref = std::sync::Arc::clone(&shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("sdpxb-enc-{tid}"))
                .spawn(move || {
                    let (lock, work_cv, done_cv) = &*shared_ref;
                    let mut seen_gen = 0u64;
                    loop {
                        let (n_threads, src_ptr, dst_ptr, len, ws, ok_ptr) = {
                            let mut st = lock.lock().unwrap();
                            while st.generation == seen_gen && !st.shutdown {
                                st = work_cv.wait(st).unwrap();
                            }
                            if st.shutdown {
                                return;
                            }
                            seen_gen = st.generation;
                            (
                                st.n_threads,
                                st.src_ptr,
                                st.dst_ptr,
                                st.len,
                                st.wire_size,
                                st.ok_ptr,
                            )
                        };
                        let per = len.div_ceil(n_threads);
                        let lo = (tid * per).min(len);
                        let hi = ((tid + 1) * per).min(len);
                        if lo < hi {
                            // SAFETY: Caller keeps `src` and `dst` alive and
                            // disjoint across workers until `done == workers.len()`.
                            let src = unsafe {
                                std::slice::from_raw_parts((src_ptr as *const T).add(lo), hi - lo)
                            };
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (dst_ptr as *mut u8).add(lo * ws),
                                    (hi - lo) * ws,
                                )
                            };
                            let ok = unsafe { &*(ok_ptr as *const std::sync::atomic::AtomicBool) };
                            for (&v, out) in src.iter().zip(dst.chunks_exact_mut(ws)) {
                                if !v.write_wire(out) {
                                    ok.store(false, std::sync::atomic::Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                        let mut st = lock.lock().unwrap();
                        st.done += 1;
                        if st.done == n_threads - 1 {
                            done_cv.notify_one();
                        }
                    }
                })
            {
                workers.push(handle);
            } else {
                break;
            }
        }
        let actual_threads = workers.len() + 1;
        shared.0.lock().unwrap().n_threads = actual_threads;
        Self {
            shared,
            workers,
            total_threads: actual_threads,
            scratch: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }

    fn write_slice(&mut self, w: &mut impl Write, values: &[T], wire_size: usize) -> Result<()> {
        let cap = values.len().min(CHUNK_ELEMS) * wire_size;
        if self.scratch.len() < cap {
            self.scratch.resize(cap, 0);
        }
        for chunk in values.chunks(CHUNK_ELEMS) {
            let out = &mut self.scratch[..chunk.len() * wire_size];
            if self.total_threads > 1 && chunk.len() >= 4096 {
                let ok = std::sync::atomic::AtomicBool::new(true);
                let (lock, work_cv, done_cv) = &*self.shared;
                {
                    let mut st = lock.lock().unwrap();
                    st.src_ptr = chunk.as_ptr() as usize;
                    st.dst_ptr = out.as_mut_ptr() as usize;
                    st.len = chunk.len();
                    st.wire_size = wire_size;
                    st.ok_ptr = (&ok as *const std::sync::atomic::AtomicBool) as usize;
                    st.done = 0;
                    st.generation += 1;
                    work_cv.notify_all();
                }
                let per = chunk.len().div_ceil(self.total_threads);
                let hi = per.min(chunk.len());
                for (&v, dst) in chunk[..hi]
                    .iter()
                    .zip(out[..hi * wire_size].chunks_exact_mut(wire_size))
                {
                    if !v.write_wire(dst) {
                        ok.store(false, std::sync::atomic::Ordering::Relaxed);
                        break;
                    }
                }
                let mut st = lock.lock().unwrap();
                while st.done < self.workers.len() {
                    st = done_cv.wait(st).unwrap();
                }
                drop(st);
                if !ok.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err("scalar has no canonical binary wire encoding".into());
                }
            } else {
                for (&v, dst) in chunk.iter().zip(out.chunks_exact_mut(wire_size)) {
                    if !v.write_wire(dst) {
                        return Err("scalar has no canonical binary wire encoding".into());
                    }
                }
            }
            w.write_all(out)?;
        }
        Ok(())
    }
}

impl<T: Scalar> Drop for WireEncoder<T> {
    fn drop(&mut self) {
        let (lock, work_cv, _) = &*self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn triangle(n: usize) -> Result<usize> {
    n.checked_add(1)
        .and_then(|v| n.checked_mul(v))
        .map(|v| v / 2)
        .ok_or_else(|| "sampled dimensions overflow".into())
}

fn write_indices(w: &mut impl Write, indices: &[usize], index_u32: bool) -> Result<()> {
    let elem = if index_u32 { 4 } else { 8 };
    let mut buf = vec![0u8; indices.len().min(CHUNK_ELEMS) * elem];
    for chunk in indices.chunks(CHUNK_ELEMS) {
        let out = &mut buf[..chunk.len() * elem];
        if index_u32 {
            for (&idx, dst) in chunk.iter().zip(out.chunks_exact_mut(4)) {
                let v = u32::try_from(idx).map_err(|_| "index overflows u32 in .sdpxb")?;
                dst.copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for (&idx, dst) in chunk.iter().zip(out.chunks_exact_mut(8)) {
                dst.copy_from_slice(&(idx as u64).to_le_bytes());
            }
        }
        w.write_all(out)?;
    }
    Ok(())
}

fn write_zero_indices(w: &mut impl Write, count: usize, index_u32: bool) -> Result<()> {
    let elem = if index_u32 { 4 } else { 8 };
    let total_bytes = count
        .checked_mul(elem)
        .ok_or("index byte count overflow in .sdpxb")?;
    let zeros = vec![0u8; total_bytes.min(256 * 1024)];
    let mut rem = total_bytes;
    while rem > 0 {
        let n = rem.min(zeros.len());
        w.write_all(&zeros[..n])?;
        rem -= n;
    }
    Ok(())
}

fn write_repeated_wire<T: Scalar>(
    w: &mut impl Write,
    value: T,
    count: usize,
    wire_size: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let mut one = vec![0u8; wire_size];
    if !value.write_wire(&mut one) {
        return Err("scalar has no canonical binary wire encoding".into());
    }
    let reps = count.min((256 * 1024) / wire_size.max(1)).max(1);
    let mut buf = Vec::with_capacity(reps * wire_size);
    for _ in 0..reps {
        buf.extend_from_slice(&one);
    }
    let mut rem = count;
    while rem > 0 {
        let take = rem.min(reps);
        w.write_all(&buf[..take * wire_size])?;
        rem -= take;
    }
    Ok(())
}

struct SampledHeader {
    row_start: usize,
    column_start: usize,
    dim: usize,
    basis_rows: usize,
    basis_cols: usize,
    side: usize,
    block_index: usize,
    parity: usize,
    weights_len: usize,
}

#[derive(Serialize)]
struct GramMeta {
    block_index: usize,
    parity: usize,
    row_start: usize,
    side: usize,
}

#[derive(Serialize)]
struct SampledMeta {
    objective_constant: String,
    num_equalities: usize,
    grams: Vec<GramMeta>,
}

/// Write sampled polynomial matrix blocks directly to a canonical `.sdpxb` file.
pub fn write_sdpxb<T: Scalar>(
    norm: &Normalization<T>,
    blocks: &[SampledColumns<T>],
    destination: &Path,
) -> Result<()> {
    require(!blocks.is_empty(), "PMP must contain at least one matrix")?;
    require(!destination.exists(), "output path already exists")?;
    let wire_size = T::wire_size().ok_or("precision has no canonical binary wire encoding")?;
    let wire_tag = T::wire_tag();
    let equalities = norm.rhs.len();

    let mut n = 0usize;
    let mut nnz_a = 0usize;
    let mut rows = equalities;
    let mut sampled_meta: Vec<SampledHeader> = Vec::with_capacity(blocks.len() * 2);

    for (block_index, block) in blocks.iter().enumerate() {
        let count = triangle(block.dim)?
            .checked_mul(block.points)
            .ok_or("sampled column count overflow")?;
        require(
            block.dim > 0
                && block.points > 0
                && block.c.len() == count
                && block.b.len() == count
                && block.width == equalities,
            "inconsistent sampled block dimensions",
        )?;
        let column_start = n;
        n = n.checked_add(count).ok_or("column count overflow")?;
        for col in &block.b {
            nnz_a = nnz_a.checked_add(col.len()).ok_or("nnz_a overflow")?;
        }
        for (parity, values) in block.bases.iter().enumerate() {
            if values.is_empty() {
                continue;
            }
            require(
                values.len() % block.points == 0,
                "invalid sampled basis length",
            )?;
            let basis_rows = values.len() / block.points;
            let side = block
                .dim
                .checked_mul(basis_rows)
                .ok_or("sampled PSD order overflow")?;
            let end = rows
                .checked_add(triangle(side)?)
                .ok_or("sampled row count overflow")?;
            sampled_meta.push(SampledHeader {
                row_start: rows,
                column_start,
                dim: block.dim,
                basis_rows,
                basis_cols: block.points,
                side,
                block_index,
                parity,
                weights_len: count,
            });
            rows = end;
        }
    }

    let m = rows;
    let sampled_count = sampled_meta.len();
    let cone_count = usize::from(equalities > 0) + sampled_count;
    let index_u32 = n <= u32::MAX as usize
        && m <= u32::MAX as usize
        && nnz_a <= u32::MAX as usize;
    let mut flags = FLAG_SCALAR_WIRE;
    if index_u32 {
        flags |= FLAG_INDEX_U32;
    }
    if sampled_count > 0 {
        flags |= FLAG_HAS_SAMPLED;
    }
    let meta_json = serde_json::to_vec(&SampledMeta {
        objective_constant: norm.constant.decimal_string(),
        num_equalities: equalities,
        grams: sampled_meta
            .iter()
            .map(|sm| GramMeta {
                block_index: sm.block_index,
                parity: sm.parity,
                row_start: sm.row_start,
                side: sm.side,
            })
            .collect(),
    })?;
    require(
        meta_json.len() <= MAX_JSON_BYTES,
        "sampled metadata exceeds 16 MiB .sdpxb limit",
    )?;
    flags |= FLAG_HAS_SAMPLED_META;

    struct RemoveOnDrop<'a> {
        path: &'a Path,
        armed: bool,
    }
    impl Drop for RemoveOnDrop<'_> {
        fn drop(&mut self) {
            if self.armed {
                let _ = std::fs::remove_file(self.path);
            }
        }
    }

    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)?;
    let mut cleanup = RemoveOnDrop {
        path: destination,
        armed: true,
    };
    let write_res = (|| -> Result<()> {
        let mut w = BufWriter::with_capacity(8 << 20, file);
        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(SDPXB_MAGIC);
        hdr[8..12].copy_from_slice(&flags.to_le_bytes());
        hdr[12..16].copy_from_slice(&(wire_size as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&wire_tag.to_le_bytes());
        hdr[24..32].copy_from_slice(&(n as u64).to_le_bytes());
        hdr[32..40].copy_from_slice(&(m as u64).to_le_bytes());
        hdr[40..48].copy_from_slice(&0u64.to_le_bytes()); // nnz_p = 0
        hdr[48..56].copy_from_slice(&(nnz_a as u64).to_le_bytes());
        hdr[56..64].copy_from_slice(&(cone_count as u64).to_le_bytes());
        hdr[64..72].copy_from_slice(&(sampled_count as u64).to_le_bytes());
        hdr[72..80].copy_from_slice(&0u64.to_le_bytes()); // settings_len = 0
        w.write_all(&hdr)?;

        // Cones
        let mut rec = [0u8; 16];
        if equalities > 0 {
            rec[0..4].copy_from_slice(&CONE_KIND_ZERO.to_le_bytes());
            rec[4..8].copy_from_slice(&0u32.to_le_bytes());
            rec[8..16].copy_from_slice(&(equalities as u64).to_le_bytes());
            w.write_all(&rec)?;
        }
        for sm in &sampled_meta {
            rec[0..4].copy_from_slice(&CONE_KIND_PSD_TRIANGLE.to_le_bytes());
            rec[4..8].copy_from_slice(&0u32.to_le_bytes());
            rec[8..16].copy_from_slice(&(sm.side as u64).to_le_bytes());
            w.write_all(&rec)?;
        }

        // CSC P (empty, nnz_p = 0): colptr[n + 1] all zeros.
        write_zero_indices(&mut w, n + 1, index_u32)?;

        // Vector q
        let mut wire_encoder = WireEncoder::<T>::new(wire_size);
        for block in blocks {
            wire_encoder.write_slice(&mut w, &block.c, wire_size)?;
        }

        // CSC A: colptr[n + 1], rowval[nnz_a], nzval[nnz_a]
        let mut colptr = Vec::with_capacity(n + 1);
        colptr.push(0usize);
        let mut acc = 0usize;
        for block in blocks {
            for col in &block.b {
                acc += col.len();
                colptr.push(acc);
            }
        }
        write_indices(&mut w, &colptr, index_u32)?;
        drop(colptr);

        let mut idx_buf: Vec<usize> = Vec::with_capacity(CHUNK_ELEMS);
        for block in blocks {
            for col in &block.b {
                for &(row, _) in col {
                    idx_buf.push(row);
                    if idx_buf.len() == CHUNK_ELEMS {
                        write_indices(&mut w, &idx_buf, index_u32)?;
                        idx_buf.clear();
                    }
                }
            }
        }
        if !idx_buf.is_empty() {
            write_indices(&mut w, &idx_buf, index_u32)?;
            idx_buf.clear();
        }
        drop(idx_buf);

        let mut val_buf: Vec<T> = Vec::with_capacity(CHUNK_ELEMS);
        for block in blocks {
            for col in &block.b {
                for &(_, val) in col {
                    val_buf.push(val);
                    if val_buf.len() == CHUNK_ELEMS {
                        wire_encoder.write_slice(&mut w, &val_buf, wire_size)?;
                        val_buf.clear();
                    }
                }
            }
        }
        if !val_buf.is_empty() {
            wire_encoder.write_slice(&mut w, &val_buf, wire_size)?;
            val_buf.clear();
        }
        drop(val_buf);

        // Vector b: rhs[0..equalities], then (m - equalities) zeros.
        wire_encoder.write_slice(&mut w, &norm.rhs, wire_size)?;
        write_repeated_wire(&mut w, T::zero(), m - equalities, wire_size)?;

        // Sampled blocks
        let neg_one = -T::one();
        let mut shdr = [0u8; 40];
        for sm in &sampled_meta {
            shdr[0..8].copy_from_slice(&(sm.row_start as u64).to_le_bytes());
            shdr[8..16].copy_from_slice(&(sm.column_start as u64).to_le_bytes());
            shdr[16..24].copy_from_slice(&(sm.dim as u64).to_le_bytes());
            shdr[24..32].copy_from_slice(&(sm.basis_rows as u64).to_le_bytes());
            shdr[32..40].copy_from_slice(&(sm.basis_cols as u64).to_le_bytes());
            w.write_all(&shdr)?;
            let basis = &blocks[sm.block_index].bases[sm.parity];
            wire_encoder.write_slice(&mut w, basis, wire_size)?;
            write_repeated_wire(&mut w, neg_one, sm.weights_len, wire_size)?;
        }

        // Trailing sampled metadata JSON (FLAG_HAS_SAMPLED_META)
        w.write_all(&(meta_json.len() as u64).to_le_bytes())?;
        w.write_all(&meta_json)?;

        w.flush()?;
        Ok(())
    })();
    if write_res.is_ok() {
        cleanup.armed = false;
    }
    write_res
}
