use super::*;

// One block of the PSD congruence through the shared pool. `gemm.1` is the
// desired number of column tiles; MPFR splits the output into disjoint tiles so
// every entry keeps its scalar accumulation order and results are unchanged.
// A single block cannot fill a wide pool on its own, so the outer lane level and
// this inner level share one pool instead of leaving most workers idle.
// Test-only proof that the tiled branch below actually runs: the equivalence
// assertions are worthless if the wide-pool path is silently skipped.
#[cfg(test)]
pub(crate) static POOLED_CONGRUENCE_TILES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// Count successful residue congruences given a multi-worker pool.
// This does not assert that the residue product itself used multiple workers.
#[cfg(test)]
pub(super) static POOLED_EXACT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// Test-only proof that the chunk-parallel dense transform actually ran. The
// serial and pooled assemblies are compared bitwise; that comparison is
// worthless if the pooled call silently kept one lane.
#[cfg(test)]
pub(crate) static PARALLEL_TRANSFORM_LANES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// Test-only proof that the tiled dense dot ran, not just the serial loop.
#[cfg(test)]
pub(crate) static PARALLEL_DOT_LANES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn pooled_gemm<T: FloatT, MATA, MATB>(
    c: &mut Matrix<T>,
    a: &MATA,
    b: &MATB,
    gemm: Option<(&rayon::ThreadPool, usize)>,
) where
    MATA: DenseMatrix<T>,
    MATB: DenseMatrix<T>,
{
    let (m, n, k) = (a.nrows(), b.ncols(), a.ncols());
    if let Some((pool, tiles)) = gemm.filter(|(p, t)| *t > 1 && p.current_num_threads() > 1) {
        if n > 1 {
            #[cfg(test)]
            POOLED_CONGRUENCE_TILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let tile = n.div_ceil(tiles.min(n));
            let (ta, tb) = (a.shape().as_blas_char(), b.shape().as_blas_char());
            let lda = if a.shape() == MatrixShape::N { m } else { k };
            let ldb = if b.shape() == MatrixShape::N { k } else { n };
            T::xgemm_pool(
                ta,
                tb,
                i32::try_from(m).unwrap(),
                i32::try_from(n).unwrap(),
                i32::try_from(k).unwrap(),
                T::one(),
                a.data(),
                i32::try_from(lda).unwrap(),
                b.data(),
                i32::try_from(ldb).unwrap(),
                T::zero(),
                c.data_mut(),
                i32::try_from(m).unwrap(),
                pool,
                tile,
            );
            return;
        }
    }
    c.mul(a, b, T::one(), T::zero());
}

/// Symmetric congruence `c = a·x·aᵀ` (or `aᵀ·x·a` with `transpose_a`). The
/// exact residue kernel keeps the intermediate exact and rounds once; other
/// precisions and small blocks keep the two pooled products through `work`.
fn congruence_sym<T: FloatT>(
    c: &mut Matrix<T>,
    a: &Matrix<T>,
    transpose_a: bool,
    x: &Matrix<T>,
    work: &mut Matrix<T>,
    gemm: Option<(&rayon::ThreadPool, usize)>,
    cache_a: &mut ResidueCache,
) {
    if congruence_exact_sym(c, a, transpose_a, x, gemm.map(|(p, _)| p), Some(cache_a)) {
        #[cfg(test)]
        if gemm.is_some_and(|(pool, _)| pool.current_num_threads() > 1) {
            POOLED_EXACT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
    if transpose_a {
        pooled_gemm(work, &a.t(), x, gemm);
        pooled_gemm_sym(c, work, a, gemm);
    } else {
        pooled_gemm(work, x, &a.t(), gemm);
        pooled_gemm_sym(c, a, work, gemm);
    }
}

/// Variant of [`congruence_sym`] leaving only the upper triangle of `c`
/// defined (the same entries, without the mirror).
fn congruence_upper<T: FloatT>(
    c: &mut Matrix<T>,
    a: &Matrix<T>,
    transpose_a: bool,
    x: &Matrix<T>,
    work: &mut Matrix<T>,
    gemm: Option<(&rayon::ThreadPool, usize)>,
) {
    if transpose_a {
        pooled_gemm(work, &a.t(), x, gemm);
        pooled_gemm_upper(c, work, a, gemm, None);
    } else {
        pooled_gemm(work, x, &a.t(), gemm);
        pooled_gemm_upper(c, a, work, gemm, None);
    }
}

/// Lane-private panels for the chunk-parallel dense transform. A lane keeps
/// its matrices across every chunk it owns, so the number of live panel
/// allocations is bounded by the lane count rather than by the chunk count.
pub(super) struct TransformPanels<T> {
    pub(super) mat2c: Matrix<T>,
    pub(super) mat3c: Matrix<T>,
}

impl<T: FloatT> Default for TransformPanels<T> {
    fn default() -> Self {
        Self {
            mat2c: Matrix::zeros((0, 0)),
            mat3c: Matrix::zeros((0, 0)),
        }
    }
}

/// Write pointer to the packed dense vectors, shared by the transform lanes.
///
/// SAFETY: `transform_chunk` writes only the dense-position window of the
/// chunk it was handed, and chunk windows are disjoint, so concurrent lanes
/// never touch the same element. The buffer is not reallocated while lanes
/// run, and every lane stays inside its own row slice.
struct DenseVectorsPtr<T>(*mut T);
unsafe impl<T: Send> Send for DenseVectorsPtr<T> {}
unsafe impl<T: Send> Sync for DenseVectorsPtr<T> {}

/// Publish one tile of accumulators: every `(b, a)` pair with `a` in the tile,
/// `b >= a`, and `dense_column_map[b]` inside `slab_range` is written once with
/// the accumulator `acc[t * slab_width + (d - slab_start)]`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn publish_tile<T: FloatT, F: FnMut(usize, usize, usize, T)>(
    acc: &[T],
    columns: &[Column],
    dense_column_map: &[usize],
    slab_start: usize,
    slab_width: usize,
    a0: usize,
    a1: usize,
    mut write: F,
) {
    let tmax_max = a1 - a0;
    let slab_end = slab_start + slab_width;
    for b in a0..columns.len() {
        if columns[b].sparse {
            continue;
        }
        let d_global = dense_column_map[b];
        if d_global < slab_start || d_global >= slab_end {
            continue;
        }
        let d = d_global - slab_start;
        let tmax = (b + 1 - a0).min(tmax_max);
        for t in 0..tmax {
            write(b, a0 + t, d, acc[t * slab_width + d]);
        }
    }
}

/// Packed publish target for one block's Schur values: `triangular(b) + a` in
/// the block's own buffer, the layout the parallel assembly scatters from.
///
/// SAFETY: dense tiles write disjoint `(b, a)` sets (each pair has one `a`, so
/// one tile) and the sparse loop writes only pairs with sparse `b`; the buffer
/// outlives every lane.
pub(super) struct PackedSchur<T> {
    out: *mut T,
    len: usize,
}

impl<T: FloatT> PackedSchur<T> {
    fn new(out: &mut [T]) -> Self {
        Self {
            out: out.as_mut_ptr(),
            len: out.len(),
        }
    }

    #[inline(always)]
    fn write(&self, b: usize, a: usize, value: T) {
        let index = triangular_number(b) + a;
        debug_assert!(index < self.len);
        // SAFETY: see the type comment; callers only ever write their own
        // disjoint pairs.
        unsafe { *self.out.add(index) = value };
    }

    /// `out[position] += value` for a global Schur position: one block's
    /// pairs have distinct positions, so its columns add disjointly.
    #[inline(always)]
    fn add(&self, position: usize, value: T) {
        debug_assert!(position < self.len);
        // SAFETY: each pair of the block in flight owns its position.
        unsafe { *self.out.add(position) += value };
    }
}

unsafe impl<T: Send> Send for PackedSchur<T> {}
unsafe impl<T: Send> Sync for PackedSchur<T> {}

/// Where a dense-tile assembly publishes a Schur entry: a caller closure over
/// precomputed global positions, or this block's packed buffer. Both arms are
/// monomorphized, so the store loop keeps a direct call.
pub(super) enum SchurSink<'a, F, T> {
    Mapped(&'a mut F, std::marker::PhantomData<T>),
    Packed(PackedSchur<T>),
    Add(PackedSchur<T>),
}

impl<T: FloatT, F: FnMut(usize, usize, usize, T)> SchurSink<'_, F, T> {
    #[inline(always)]
    fn write(&mut self, b: usize, a: usize, position: usize, value: T) {
        match self {
            SchurSink::Mapped(store, _) => store(b, a, position, value),
            SchurSink::Packed(packed) => packed.write(b, a, value),
            SchurSink::Add(target) => target.add(position, value),
        }
    }
}

/// Bytes of source rows that one dense-axis panel of a tile keeps in cache
/// (256 KiB to 4 MiB were within 1% on Zen2 and the M4).
const DOT_PANEL_BYTES: usize = 1 << 20;

/// Accumulate the coefficient dots of left columns `[a0, a1)` into the rows of
/// a tile buffer, one dense-axis panel at a time: each panel of the source
/// rows stays in cache while every column of the tile reads it, instead of
/// every column streaming whole rows (23 MB for the 41-site Ising blocks).
/// Each accumulator folds its entries in the same order whatever the panel
/// width, so values are bitwise unchanged.
///
/// Returns true when a column reaches the end of the dense axis, which means
/// no later column can produce a store either. Shared by the serial and tiled
/// Lock-free `f64` GEMM for concurrent Rayon lanes (avoids OpenBLAS global
/// buffer-lock contention on Linux), falling back to `T::xgemm` for non-`f64`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn gemm_nn_concurrent<T: FloatT>(
    m: usize,
    n: usize,
    k: usize,
    a: &[T],
    lda: usize,
    b: &[T],
    ldb: usize,
    c: &mut [T],
    ldc: usize,
) {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        // SAFETY: `T` is `f64`.
        let (af, bf, cf) = unsafe {
            (
                std::slice::from_raw_parts(a.as_ptr().cast::<f64>(), a.len()),
                std::slice::from_raw_parts(b.as_ptr().cast::<f64>(), b.len()),
                std::slice::from_raw_parts_mut(c.as_mut_ptr().cast::<f64>(), c.len()),
            )
        };
        crate::algebra::concurrent_f64_gemm(
            b'N', b'N', m, n, k, 1.0, af, lda, bf, ldb, 0.0, cf, ldc,
        );
    } else {
        T::xgemm(
            b'N',
            b'N',
            i32::try_from(m).unwrap(),
            i32::try_from(n).unwrap(),
            i32::try_from(k).unwrap(),
            T::one(),
            a,
            i32::try_from(lda).unwrap(),
            b,
            i32::try_from(ldb).unwrap(),
            T::zero(),
            c,
            i32::try_from(ldc).unwrap(),
        );
    }
}

/// paths so both fold every accumulator in exactly the same order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn accumulate_tile<T: FloatT>(
    acc: &mut [T],
    columns: &[Column],
    dense_indices: &[usize],
    dense_representatives: &[usize],
    dense_row_offsets: &[usize],
    dense_vectors: &[T],
    values: &[T],
    width: usize,
    a0: usize,
    a1: usize,
) -> bool {
    // Each column's live suffix start, and the earlier tile row an exact
    // coefficient alias copies: earlier rows have a superset of its suffix.
    // `tile <= 256` (see `compute_schur_dense_sink`), so keep this on the stack.
    debug_assert!(a1 - a0 <= 256);
    let mut live_buf = [(0usize, None); 256];
    let mut nlive = 0usize;
    let mut exhausted = false;
    for a in a0..a1 {
        let dmin = dense_indices.partition_point(|&c| c < a);
        if dmin == width {
            exhausted = true;
            break;
        }
        let representative = dense_representatives[a];
        let alias = (a0..a).find(|&p| dense_representatives[p] == representative);
        live_buf[nlive] = (dmin, alias);
        nlive += 1;
    }
    let live = &live_buf[..nlive];
    let rows = dense_row_offsets.len() - 1;
    // Binary64 BLAS Level-3 fast path: when `dense_vectors` is a contiguous
    // `width × rows` matrix and the non-alias left columns in this tile are
    // moderately dense, compute `D[c_min..width, :] * A_panel` in one `dgemm`.
    if !T::IS_MPFR
        && nlive >= 8
        && rows >= 64
        && width > 0
        && dense_row_offsets[rows] == rows * width
    {
        let mut unique_cols = 0usize;
        let mut total_entries = 0usize;
        let mut c_min = width;
        for (t, &(dmin, alias)) in live.iter().enumerate() {
            if alias.is_none() {
                unique_cols += 1;
                total_entries += columns[a0 + t].entries.len();
                c_min = c_min.min(dmin);
            }
        }
        let m_out = width.saturating_sub(c_min);
        if unique_cols >= 8 && m_out >= 8 && total_entries.saturating_mul(20) >= unique_cols * rows
        {
            crate::algebra::scratch::with_scratch(|(a_panel, out_buf): &mut (Vec<T>, Vec<T>)| {
                let a_len = rows * unique_cols;
                a_panel.resize(a_len, T::zero());
                a_panel[..a_len].fill(T::zero());
                let mut u = 0usize;
                for (t, &(_, alias)) in live.iter().enumerate() {
                    if alias.is_none() {
                        let col_base = u * rows;
                        for e in &columns[a0 + t].entries {
                            a_panel[col_base + triangular_number(e.j) + e.i] = values[e.position];
                        }
                        u += 1;
                    }
                }
                let out_len = m_out * unique_cols;
                out_buf.resize(out_len, T::zero());
                gemm_nn_concurrent(
                    m_out,
                    unique_cols,
                    rows,
                    &dense_vectors[c_min..],
                    width,
                    &a_panel[..a_len],
                    rows,
                    &mut out_buf[..out_len],
                    m_out,
                );
                let mut u = 0usize;
                for (t, &(dmin, alias)) in live.iter().enumerate() {
                    if let Some(previous) = alias {
                        let src = (previous - a0) * width + dmin;
                        acc.copy_within(src..src + (width - dmin), t * width + dmin);
                    } else {
                        let skip = dmin - c_min;
                        let src = &out_buf[u * m_out + skip..(u + 1) * m_out];
                        acc[t * width + dmin..t * width + width].copy_from_slice(src);
                        u += 1;
                    }
                }
            });
            return exhausted;
        }
    }
    let panel = (DOT_PANEL_BYTES / (std::mem::size_of::<T>() * rows.max(1)) / 16 * 16).max(64);
    let mut c0 = live.iter().map(|&(dmin, _)| dmin).min().unwrap_or(width);
    while c0 < width {
        let c1 = (c0 + panel).min(width);
        for (t, &(dmin, alias)) in live.iter().enumerate() {
            let lo = dmin.max(c0);
            if lo >= c1 {
                continue;
            }
            let len = c1 - lo;
            if let Some(previous) = alias {
                let source = (previous - a0) * width + lo;
                acc.copy_within(source..source + len, t * width + lo);
                continue;
            }
            // A position's source row ends at the end of the dense axis.
            let source = |e: &Entry| {
                let end = dense_row_offsets[triangular_number(e.j) + e.i + 1] - (width - c1);
                &dense_vectors[end - len..end]
            };
            // All live slices share one provable length so the inner loops
            // carry no per-element bounds checks.
            let row = &mut acc[t * width + lo..][..len];
            row.iter_mut().for_each(|x| *x = T::zero());
            // Several independent source streams share one accumulator
            // load/store, retaining the entry-wise FMA order exactly.
            let entries = &columns[a0 + t].entries;
            let mut wide_groups = entries.chunks_exact(8);
            for group in &mut wide_groups {
                let rows: [&[T]; 8] = std::array::from_fn(|k| source(&group[k]));
                let v: [T; 8] = std::array::from_fn(|k| values[group[k].position]);
                fma_rows(row, &rows, &v);
            }
            let mut groups = wide_groups.remainder().chunks_exact(4);
            for group in &mut groups {
                let rows: [&[T]; 4] = std::array::from_fn(|k| source(&group[k]));
                let v: [T; 4] = std::array::from_fn(|k| values[group[k].position]);
                fma_rows(row, &rows, &v);
            }
            for e in groups.remainder() {
                let v = values[e.position];
                let source = source(e);
                for i in 0..len {
                    row[i] = v.mul_add(source[i], row[i]);
                }
            }
        }
        c0 = c1;
    }
    exhausted
}

/// `row[i] = fma(v[K-1], rows[K-1][i], ... fma(v[0], rows[0][i], row[i]))`:
/// each output keeps its ascending-k FMA order. Sixteen outputs per pass
/// give the FMA unit independent chains; four did not cover its latency
/// (SDP_planted80: 2.4 GFMA/s).
#[inline(always)]
fn fma_rows<T: FloatT, const K: usize>(row: &mut [T], rows: &[&[T]; K], v: &[T; K]) {
    let len = row.len();
    let rows: [&[T]; K] = std::array::from_fn(|k| &rows[k][..len]);
    let mut i = 0;
    while i + 16 <= len {
        let out = &mut row[i..i + 16];
        let mut x: [T; 16] = std::array::from_fn(|l| out[l]);
        for k in 0..K {
            let src = &rows[k][i..i + 16];
            for l in 0..16 {
                x[l] = v[k].mul_add(src[l], x[l]);
            }
        }
        out.copy_from_slice(&x);
        i += 16;
    }
    for i in i..len {
        let mut x = row[i];
        for k in 0..K {
            x = v[k].mul_add(rows[k][i], x);
        }
        row[i] = x;
    }
}

/// Accumulate and publish one tile of left columns `[a0, a1)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dot_tile<T: FloatT>(
    acc: &mut [T],
    columns: &[Column],
    dense_indices: &[usize],
    dense_representatives: &[usize],
    dense_column_map: &[usize],
    dense_row_offsets: &[usize],
    dense_vectors: &[T],
    values: &[T],
    slab_start: usize,
    width: usize,
    a0: usize,
    a1: usize,
    packed: &PackedSchur<T>,
    add_global: bool,
) {
    accumulate_tile(
        acc,
        columns,
        dense_indices,
        dense_representatives,
        dense_row_offsets,
        dense_vectors,
        values,
        width,
        a0,
        a1,
    );
    if add_global {
        publish_tile(
            acc,
            columns,
            dense_column_map,
            slab_start,
            width,
            a0,
            a1,
            |b, a, _d, v| {
                let pos = columns[b].schur_position(&columns[a], a);
                packed.add(pos, v);
            },
        );
    } else {
        // An alias b uses a representative r >= b. Every required (a, b) therefore
        // has a computed (a, r); publish only a <= b.
        // One bounds check per tile keeps the packed publish honest in release
        // builds without paying for it on every store.
        assert!(
            triangular_number(columns.len() - 1) + a1 - 1 < packed.len,
            "packed Schur buffer too small for this block"
        );
        publish_tile(
            acc,
            columns,
            dense_column_map,
            slab_start,
            width,
            a0,
            a1,
            |b, a, _d, v| packed.write(b, a, v),
        );
    }
}

/// Tile the dense columns over the pool: SDPB-style within-block splitting, so
/// a single dominant cone can still use every worker. Tiles are dealt out
/// round robin because their work falls off with the suffix length.
#[allow(clippy::too_many_arguments)]
fn dot_tiles_parallel<T: FloatT>(
    columns: &[Column],
    dense_indices: &[usize],
    dense_representatives: &[usize],
    dense_column_map: &[usize],
    dense_row_offsets: &[usize],
    dense_vectors: &[T],
    values: &[T],
    slab_start: usize,
    width: usize,
    tile: usize,
    packed: &PackedSchur<T>,
    add_global: bool,
    pool: &rayon::ThreadPool,
) {
    let column_count = dense_indices
        .last()
        .map_or(0, |&last| (last + 1).min(columns.len()));
    if column_count == 0 {
        return;
    }
    // The store work of a tile falls off with its suffix start, so one tile per
    // lane would leave the first lane with most of the work. Keep several tiles
    // per lane (dealt out round robin below) once the pool is wide.
    let tile = tile
        .min(column_count.div_ceil(pool.current_num_threads() * 3).max(8))
        .max(1);
    let tiles = column_count.div_ceil(tile.max(1)).max(1);
    let lanes = pool.current_num_threads().min(tiles).max(1);
    #[cfg(test)]
    PARALLEL_DOT_LANES.fetch_add(lanes, std::sync::atomic::Ordering::Relaxed);
    // Rayon lanes do not inherit the caller's CPU features; see
    // `transform_chunk_avx2`.
    #[cfg(target_arch = "x86_64")]
    let lanes_fma = crate::algebra::has_avx2_fma();
    pool.install(|| {
        (0..lanes).into_par_iter().for_each(|lane| {
            crate::algebra::scratch::with_scratch(|acc: &mut Vec<T>| {
                // No clearing: see the serial path in `compute_schur_dense_sink`.
                acc.resize(tile * width, T::zero());
                let mut index = lane;
                while index < tiles {
                    let a0 = index * tile;
                    let a1 = (a0 + tile).min(column_count);
                    #[cfg(target_arch = "x86_64")]
                    if lanes_fma {
                        // SAFETY: both features were detected above.
                        unsafe {
                            dot_tile_avx2(
                                acc,
                                columns,
                                dense_indices,
                                dense_representatives,
                                dense_column_map,
                                dense_row_offsets,
                                dense_vectors,
                                values,
                                slab_start,
                                width,
                                a0,
                                a1,
                                packed,
                                add_global,
                            )
                        };
                        index += lanes;
                        continue;
                    }
                    dot_tile(
                        acc,
                        columns,
                        dense_indices,
                        dense_representatives,
                        dense_column_map,
                        dense_row_offsets,
                        dense_vectors,
                        values,
                        slab_start,
                        width,
                        a0,
                        a1,
                        packed,
                        add_global,
                    );
                    index += lanes;
                }
            });
        });
    });
}

/// `dot_tile` under the x86_64 features LLVM needs for hardware FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_tile_avx2<T: FloatT>(
    acc: &mut [T],
    columns: &[Column],
    dense_indices: &[usize],
    dense_representatives: &[usize],
    dense_column_map: &[usize],
    dense_row_offsets: &[usize],
    dense_vectors: &[T],
    values: &[T],
    slab_start: usize,
    width: usize,
    a0: usize,
    a1: usize,
    packed: &PackedSchur<T>,
    add_global: bool,
) {
    dot_tile(
        acc,
        columns,
        dense_indices,
        dense_representatives,
        dense_column_map,
        dense_row_offsets,
        dense_vectors,
        values,
        slab_start,
        width,
        a0,
        a1,
        packed,
        add_global,
    );
}

/// Transform one chunk of dense columns into the packed dense vectors: pack
/// `svec(Ginv A Ginv)` for every column of `chunk`.
///
/// This is the body of the original serial chunk loop, extracted so that
/// disjoint chunks can run on concurrent lanes. `dense_vectors` is written
/// through a raw pointer because each lane owns a different dense-position
/// window of it: chunk `c0` writes `[c0 * chunk_width, +chunk.len())` of every
/// packed row. Every entry is computed with exactly the arithmetic of the
/// serial loop, so the packed values are bitwise identical no matter how
/// chunks are distributed across lanes.
/// Thin dispatcher: the body is `#[inline(always)]`, so it lands in whichever
/// CPU context calls this.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn transform_chunk<T: FloatT>(
    ginv: &Matrix<T>,
    columns: &[Column],
    axpy_plans: &[Vec<(u32, u32, u32)>],
    coefficient_support: &[Vec<usize>],
    dense_row_offsets: &[usize],
    values: &[T],
    dense_vectors: *mut T,
    dense_len: usize,
    width: usize,
    chunk_width: usize,
    c0: usize,
    chunk: &[usize],
    panels: &mut TransformPanels<T>,
) {
    transform_chunk_body(
        ginv,
        columns,
        axpy_plans,
        coefficient_support,
        dense_row_offsets,
        values,
        dense_vectors,
        dense_len,
        width,
        chunk_width,
        c0,
        chunk,
        panels,
    );
}

/// Same body under the x86_64 features LLVM needs to select hardware FMA for
/// the `mul_add` loops. Lane bodies run inside a rayon closure, which cannot
/// inherit the caller's target features, so the lanes call this wrapper
/// explicitly after runtime detection. On aarch64 FMA is baseline and the
/// generic path is used.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn transform_chunk_avx2<T: FloatT>(
    ginv: &Matrix<T>,
    columns: &[Column],
    axpy_plans: &[Vec<(u32, u32, u32)>],
    coefficient_support: &[Vec<usize>],
    dense_row_offsets: &[usize],
    values: &[T],
    dense_vectors: *mut T,
    dense_len: usize,
    width: usize,
    chunk_width: usize,
    c0: usize,
    chunk: &[usize],
    panels: &mut TransformPanels<T>,
) {
    transform_chunk_body(
        ginv,
        columns,
        axpy_plans,
        coefficient_support,
        dense_row_offsets,
        values,
        dense_vectors,
        dense_len,
        width,
        chunk_width,
        c0,
        chunk,
        panels,
    );
}

/// Body of `transform_chunk`, split so the x86_64 wrapper can inline it under
/// the x86_64 feature set without duplicating any arithmetic.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn transform_chunk_body<T: FloatT>(
    ginv: &Matrix<T>,
    columns: &[Column],
    axpy_plans: &[Vec<(u32, u32, u32)>],
    coefficient_support: &[Vec<usize>],
    dense_row_offsets: &[usize],
    values: &[T],
    dense_vectors: *mut T,
    dense_len: usize,
    width: usize,
    chunk_width: usize,
    c0: usize,
    chunk: &[usize],
    panels: &mut TransformPanels<T>,
) {
    let n = ginv.nrows();
    // For larger binary64 blocks (n >= 32), exploit symmetry and BLAS-3:
    // - dense coefficient columns (>= 20% fill) form `Ginv * A_j` via `dgemm`
    //   instead of scalar column AXPYs;
    // - the second product `(Ginv * A_j) * Ginv` evaluates ONLY the upper
    //   triangle via fixed 32-column BLAS-3 panels (half the flops, bitwise
    //   invariant across chunk widths and thread counts).
    let upper_only = !T::IS_MPFR && n >= 32;
    let narrow = |ci: usize| {
        let k = coefficient_support.get(ci).map_or(0, Vec::len);
        k > 0 && 3 * k <= n
    };
    let ld = chunk.len() * n;
    panels.mat2c.resize((ld, n));
    panels.mat3c.resize((ld, n));
    {
        let m2c = panels.mat2c.data_mut();
        let inv_sqrt2 = T::FRAC_1_SQRT_2();
        for (t, &ci) in chunk.iter().enumerate() {
            let plan = &axpy_plans[ci];
            if upper_only && plan.len().saturating_mul(5) >= n * n {
                crate::algebra::scratch::with_scratch(|a_mat: &mut Vec<T>| {
                    a_mat.resize(n * n, T::zero());
                    a_mat[..n * n].fill(T::zero());
                    let col = &columns[ci];
                    for &(q, p, eidx) in plan {
                        let e = &col.entries[eidx as usize];
                        let v = if e.i == e.j {
                            values[e.position]
                        } else {
                            values[e.position] * inv_sqrt2
                        };
                        a_mat[p as usize + (q as usize) * n] = v;
                    }
                    gemm_nn_concurrent(
                        n,
                        n,
                        n,
                        ginv.data(),
                        n,
                        &a_mat[..n * n],
                        n,
                        &mut m2c[t * n..],
                        ld,
                    );
                });
            } else {
                // A narrow congruence reads only the columns in its support.
                // Every such column is overwritten by the coefficient plan.
                coefficient_product(
                    m2c,
                    ld,
                    t * n,
                    ginv,
                    &columns[ci],
                    plan,
                    values,
                    !narrow(ci),
                );
            }
        }
    }
    if upper_only {
        const PANEL: usize = 32;
        let num_panels = n.div_ceil(PANEL);
        for (t, &ci) in chunk.iter().enumerate() {
            if !narrow(ci) {
                let m2 = &panels.mat2c.data()[t * n..];
                let m3 = &mut panels.mat3c.data_mut()[t * n..];
                for p in 0..num_panels {
                    let j0 = p * PANEL;
                    let j1 = (j0 + PANEL).min(n);
                    gemm_nn_concurrent(
                        j1,
                        j1 - j0,
                        n,
                        m2,
                        ld,
                        &ginv.data()[j0 * n..],
                        n,
                        &mut m3[j0 * ld..],
                        ld,
                    );
                }
            } else {
                let support = &coefficient_support[ci];
                let k = support.len();
                if k >= 8 {
                    crate::algebra::scratch::with_scratch(
                        |(a_sub, b_sub): &mut (Vec<T>, Vec<T>)| {
                            a_sub.resize(n * k, T::zero());
                            b_sub.resize(k * n, T::zero());
                            let m2 = panels.mat2c.data();
                            let g = ginv.data();
                            for (u, &q) in support.iter().enumerate() {
                                a_sub[u * n..(u + 1) * n]
                                    .copy_from_slice(&m2[q * ld + t * n..q * ld + t * n + n]);
                                for j in 0..n {
                                    b_sub[u + j * k] = g[q + j * n];
                                }
                            }
                            let m3 = &mut panels.mat3c.data_mut()[t * n..];
                            for p in 0..num_panels {
                                let j0 = p * PANEL;
                                let j1 = (j0 + PANEL).min(n);
                                gemm_nn_concurrent(
                                    j1,
                                    j1 - j0,
                                    k,
                                    &a_sub[..n * k],
                                    n,
                                    &b_sub[j0 * k..],
                                    k,
                                    &mut m3[j0 * ld..],
                                    ld,
                                );
                            }
                        },
                    );
                } else {
                    support_product_upper(
                        panels.mat3c.data_mut(),
                        panels.mat2c.data(),
                        ld,
                        t * n,
                        ginv,
                        support,
                    );
                }
            }
        }
    } else if chunk.iter().all(|&ci| !narrow(ci)) {
        panels.mat3c.mul(&panels.mat2c, ginv, T::one(), T::zero());
    } else {
        for (t, &ci) in chunk.iter().enumerate() {
            if !narrow(ci) {
                gemm_nn_concurrent(
                    n,
                    n,
                    n,
                    &panels.mat2c.data()[t * n..],
                    ld,
                    ginv.data(),
                    n,
                    &mut panels.mat3c.data_mut()[t * n..],
                    ld,
                );
                continue;
            }
            // Narrow support: a direct FMA loop over the k live columns of
            // mat2, ascending q per output, which is the order a full product
            // folds the same nonzero terms in (the others are exact zeros).
            // Tiny per-column BLAS calls would cost more than their flops.
            support_product(
                panels.mat3c.data_mut(),
                panels.mat2c.data(),
                ld,
                t * n,
                ginv,
                &coefficient_support[ci],
            );
        }
    }
    // Pack only used row suffixes; writes remain contiguous across the chunk's
    // live columns. Unused coordinates have empty rows.
    let b3 = panels.mat3c.data();
    let d0 = c0 * chunk_width;
    let cw = chunk.len();
    let sqrt2 = T::SQRT_2();
    let inv_sqrt2 = T::FRAC_1_SQRT_2();
    let mut pos = 0;
    for col in 0..n {
        for row in 0..=col {
            let base = dense_row_offsets[pos];
            let start = width - (dense_row_offsets[pos + 1] - base);
            if start >= d0 + cw {
                pos += 1;
                continue;
            }
            let begin = start.saturating_sub(d0);
            let offset = base + d0 + begin - start;
            debug_assert!(offset + (cw - begin) <= dense_len);
            // SAFETY: [d0, d0 + cw) is this chunk's dense-position window; the
            // slice is that window clipped to the row's live columns, so it
            // stays inside the packed row, and no other chunk (hence no other
            // lane) writes any part of it.
            let out =
                unsafe { std::slice::from_raw_parts_mut(dense_vectors.add(offset), cw - begin) };
            if row == col {
                for (o, t) in out.iter_mut().zip(begin..) {
                    *o = b3[col * ld + t * n + row];
                }
            } else if upper_only {
                for (o, t) in out.iter_mut().zip(begin..) {
                    *o = b3[col * ld + t * n + row] * sqrt2;
                }
            } else {
                for (o, t) in out.iter_mut().zip(begin..) {
                    *o = (b3[col * ld + t * n + row] + b3[row * ld + t * n + col]) * inv_sqrt2;
                }
            }
            pos += 1;
        }
    }
}

/// `out = mat2[:, support] * ginv[support, :]` for one stacked column block
/// (rows `r0..r0 + n` of the `ld`-strided panels). When `UPPER` is true, only
/// the upper triangle is populated (for symmetric outputs).
#[inline(always)]
fn support_product_impl<T: FloatT, const UPPER: bool>(
    out: &mut [T],
    mat2: &[T],
    ld: usize,
    r0: usize,
    ginv: &Matrix<T>,
    support: &[usize],
) {
    const I: usize = 8;
    const J: usize = 4;
    let n = ginv.nrows();
    let g = ginv.data();
    let (ni, nj) = (n - n % I, n - n % J);
    for j0 in (0..nj).step_by(J) {
        let i_end = if UPPER {
            ((j0 + J).div_ceil(I) * I).min(ni)
        } else {
            ni
        };
        for i0 in (0..i_end).step_by(I) {
            let mut acc = [[T::zero(); I]; J];
            for &q in support {
                let x: &[T; I] = mat2[q * ld + r0 + i0..][..I].try_into().unwrap();
                for jj in 0..J {
                    let gq = g[(j0 + jj) * n + q];
                    for ii in 0..I {
                        acc[jj][ii] = x[ii].mul_add(gq, acc[jj][ii]);
                    }
                }
            }
            for jj in 0..J {
                out[(j0 + jj) * ld + r0 + i0..][..I].copy_from_slice(&acc[jj]);
            }
        }
        if UPPER {
            for j in j0..j0 + J {
                for i in i_end..=j {
                    let mut acc = T::zero();
                    for &q in support {
                        acc = mat2[q * ld + r0 + i].mul_add(g[j * n + q], acc);
                    }
                    out[j * ld + r0 + i] = acc;
                }
            }
        }
    }
    let j_start = if UPPER { nj } else { 0 };
    for j in j_start..n {
        let rows = if UPPER {
            0..=j
        } else if j < nj {
            ni..=n.saturating_sub(1)
        } else {
            0..=n.saturating_sub(1)
        };
        if n > 0 {
            for i in rows {
                let mut acc = T::zero();
                for &q in support {
                    acc = mat2[q * ld + r0 + i].mul_add(g[j * n + q], acc);
                }
                out[j * ld + r0 + i] = acc;
            }
        }
    }
}

#[inline(always)]
fn support_product_upper<T: FloatT>(
    out: &mut [T],
    mat2: &[T],
    ld: usize,
    r0: usize,
    ginv: &Matrix<T>,
    support: &[usize],
) {
    support_product_impl::<T, true>(out, mat2, ld, r0, ginv, support);
}

#[inline(always)]
fn support_product<T: FloatT>(
    out: &mut [T],
    mat2: &[T],
    ld: usize,
    r0: usize,
    ginv: &Matrix<T>,
    support: &[usize],
) {
    support_product_impl::<T, false>(out, mat2, ld, r0, ginv, support);
}

// A sufficient two-index cover, using the same last-entry plan as materialization.
fn has_two_index_cover<T: FloatT>(column: &Column, plan: &[(u32, u32, u32)], values: &[T]) -> bool {
    let mut cover = [0; 2];
    let mut count = 0;
    for &(q, p, eidx) in plan {
        if q == p && values[column.entries[eidx as usize].position] != T::zero() {
            if count == 2 {
                return false;
            }
            cover[count] = q;
            count += 1;
        }
    }
    count == 2
        && plan.iter().all(|&(q, p, eidx)| {
            cover.contains(&q)
                || cover.contains(&p)
                || values[column.entries[eidx as usize].position] == T::zero()
        })
}

/// Packed entries of `column` not read by an earlier column.
fn newly_read(read: &mut [bool], column: &Column) -> u128 {
    column
        .entries
        .iter()
        .map(|e| !std::mem::replace(&mut read[triangular_number(e.j) + e.i], true) as u128)
        .sum()
}

/// Wide-precision work of a dense Schur column in exact-dot terms: the AXPYs
/// of `Ginv·A`, one exact dot over A's index support for each of the `reads`
/// packed entries the left columns read (setup and packing ≈ 5 terms), and
/// the left dots. A sparse pair term costs ≈ 8. Measured on two_L6 (n = 26):
/// a dot term ≈ 14 ns at 256 bits, 9 ns at 128; a sparse pair term 108, 74 ns.
fn wide_dense_work(n: usize, column: &Column, reads: u128, prefix_entries: u128) -> u128 {
    let mut support: Vec<_> = column.entries.iter().flat_map(|e| [e.i, e.j]).collect();
    support.sort_unstable();
    support.dedup();
    let expanded: u128 = column
        .entries
        .iter()
        .map(|e| if e.i == e.j { 1 } else { 2 })
        .sum();
    reads * (5 + support.len() as u128) + n as u128 * expanded + prefix_entries
}

// Per-call panels of one block. Every call writes them before reading, so a
// worker thread shares one set across the blocks it serves.
struct BlockWork<T> {
    n: usize,
    mat1: Matrix<T>,
    mat3: Matrix<T>,
    // Wide dense Schur columns: residue-product operands.
    panel: Matrix<T>,
    rows: Matrix<T>,
    // The dense right columns of a Schur tile. The first product is also
    // the work matrix of the block's other congruences.
    slots: Vec<ColumnWork<T>>,
    // (slot, target column) of each Schur column of a tile. A sparse right
    // column has no slot and is its own only target.
    targets: Vec<(usize, usize)>,
}

/// One dense right column of a Schur tile: `Ginv·A`, its packed
/// `svec(Ginv·A·Ginv)`, and for wide columns A's index support and which
/// packed entries a lazily evaluated column has computed.
struct ColumnWork<T> {
    product: Matrix<T>,
    vector: Vec<T>,
    support: Vec<usize>,
    support_pos: Vec<u32>,
    stamp: Vec<u64>,
    generation: u64,
    lazy: bool,
}

impl<T: FloatT> ColumnWork<T> {
    fn new(n: usize) -> Self {
        Self {
            product: Matrix::zeros((n, n)),
            vector: Vec::new(),
            support: Vec::new(),
            support_pos: Vec::new(),
            stamp: Vec::new(),
            generation: 0,
            lazy: false,
        }
    }
}

fn with_block_work<T: FloatT, R>(n: usize, f: impl FnOnce(&mut BlockWork<T>) -> R) -> R {
    crate::algebra::scratch::with_scratch(|slot: &mut Option<BlockWork<T>>| {
        let w = slot.get_or_insert_with(|| BlockWork {
            n,
            mat1: Matrix::zeros((n, n)),
            mat3: Matrix::zeros((n, n)),
            panel: Matrix::zeros((0, 0)),
            rows: Matrix::zeros((0, 0)),
            slots: vec![ColumnWork::new(n)],
            targets: Vec::new(),
        });
        if w.n != n {
            w.n = n;
            w.mat1.resize((n, n));
            w.mat3.resize((n, n));
            for s in &mut w.slots {
                s.product.resize((n, n));
            }
        }
        f(w)
    })
}

/// Packed right-column vectors one Schur tile keeps live. A dense right
/// column dots its vector with every earlier column of the block, so
/// column by column the left entries and values stream from memory once per
/// right column; a tile streams them once for all its columns.
const SCHUR_TILE_BYTES: usize = 2 << 20;

/// Right columns per Schur tile of an `n`-sided block.
fn tile_columns<T>(n: usize) -> usize {
    // n = 0: CompositeCone::new keeps empty PSD cones.
    (SCHUR_TILE_BYTES / (triangular_number(n) * std::mem::size_of::<T>()).max(1)).clamp(1, 16)
}

impl<T: FloatT> PsdBlock<T> {
    /// Length of this block's packed (svec) rows.
    fn svec_len(&self) -> usize {
        triangular_number(self.Rinv.nrows())
    }

    /// Single-block constructor used by tests. The solver routes one shared
    /// pass over A through `from_columns` instead.
    #[cfg(test)]
    pub(super) fn new(n: usize, A: &CscMatrix<T>, rows: &Range<usize>) -> Self {
        let mut coordinates = Vec::with_capacity(rows.len());
        for j in 0..n {
            for i in 0..=j {
                coordinates.push((i, j));
            }
        }
        let mut columns = Vec::new();
        for col in 0..A.n {
            let mut entries = Vec::new();
            for position in A.colptr[col]..A.colptr[col + 1] {
                let row = A.rowval[position];
                if rows.contains(&row) {
                    let (i, j) = coordinates[row - rows.start];
                    entries.push(Entry { position, i, j });
                }
            }
            if !entries.is_empty() {
                columns.push(Column {
                    index: col,
                    entries,
                    sparse: false,
                    schur_start: 0,
                    schur_positions: Vec::new(),
                });
            }
        }
        Self::from_columns(n, rows.len(), columns, None)
    }

    /// Build from pre-collected columns in increasing column order: exactly the
    /// non-empty columns of this block's rows, each entry in CSC position
    /// order. The shared A scan in `CondensedKKTSolver::new` produces this.
    pub(super) fn from_columns(
        n: usize,
        rows_len: usize,
        mut columns: Vec<Column>,
        sampled: Option<SampledPsd<T>>,
    ) -> Self {
        let kind = if let Some(sampled) = sampled {
            PsdKind::Sampled(sampled)
        } else {
            // Only the local assembly order changes; indices and CSC destinations
            // stay in the original coordinates. Sparse left coefficients occur in
            // more triangular dot products, reducing total dot work (MOSEK ISMP 2012).
            columns.sort_by_key(|c| c.entries.len());
            let mut prefix_entries = 0u128;
            let mut read = vec![false; if !T::IS_MPFR { 0 } else { rows_len }];
            let mut reads = 0u128;
            let mut wide_prefix_reads = Vec::new();
            for column in columns.iter_mut() {
                prefix_entries += column.entries.len() as u128;
                let rate: u128 = if !T::IS_MPFR { 64 } else { 1 };
                let dense = if !T::IS_MPFR {
                    // Preserve the qualified batched-BLAS crossover until its
                    // replacement also wins end-to-end measurements.
                    4 * (n as u128).pow(3) + prefix_entries
                } else {
                    reads += newly_read(&mut read, column);
                    wide_prefix_reads.push(reads as usize);
                    wide_dense_work(n, column, reads, prefix_entries)
                };
                column.sparse = 8 * column.entries.len() as u128 * prefix_entries * rate <= dense;
            }
            // Structural grouping is independent of coefficients and survives A
            // updates. Numerical equality is checked again before every assembly.
            let mut groups = HashMap::<Vec<(usize, usize)>, Vec<usize>>::new();
            for (ci, column) in columns.iter().enumerate() {
                let key = column.entries.iter().map(|e| (e.i, e.j)).collect();
                groups.entry(key).or_default().push(ci);
            }
            let column_groups = groups.into_values().filter(|g| g.len() > 1).collect();
            let dense_representatives = vec![usize::MAX; columns.len()];
            let dense_column_map = vec![usize::MAX; columns.len()];
            let dense_indices = columns
                .iter()
                .enumerate()
                .filter(|(_, column)| !column.sparse)
                .map(|(index, _)| index)
                .collect();
            // A packed coordinate is read only by left columns containing it.
            // Cache its first local use, including stored zeros and sparse columns.
            let mut dense_row_first = Vec::new();
            if !T::IS_MPFR {
                dense_row_first.resize(rows_len, columns.len());
                for (ci, column) in columns.iter().enumerate() {
                    for e in &column.entries {
                        let pos = triangular_number(e.j) + e.i;
                        dense_row_first[pos] = dense_row_first[pos].min(ci);
                    }
                }
            }
            let axpy_plans = columns
                .iter()
                .map(|column| {
                    let mut plan = Vec::with_capacity(2 * column.entries.len());
                    for (eidx, e) in column.entries.iter().enumerate() {
                        plan.push((e.j as u32, e.i as u32, eidx as u32));
                        if e.i != e.j {
                            plan.push((e.i as u32, e.j as u32, eidx as u32));
                        }
                    }
                    plan.sort_by_key(|t| (t.0, t.1));
                    // Duplicate (q, p) pairs keep the last entry's value, matching
                    // the `=` scatter semantics of the dense fill they replace.
                    plan.dedup_by(|next, prev| {
                        if (next.0, next.1) == (prev.0, prev.1) {
                            *prev = *next;
                            true
                        } else {
                            false
                        }
                    });
                    plan
                })
                .collect();
            let coefficient_support = if !T::IS_MPFR {
                columns
                    .iter()
                    .map(|column| {
                        let mut indices: Vec<_> =
                            column.entries.iter().flat_map(|e| [e.i, e.j]).collect();
                        indices.sort_unstable();
                        indices.dedup();
                        indices
                    })
                    .collect()
            } else {
                Vec::new()
            };
            PsdKind::Explicit(ExplicitPsd {
                sparse_column_lanes: Vec::new(),
                dense_indices,
                column_groups,
                dense_representatives,
                coefficient_aliases: Vec::new(),
                coefficient_plan_valid: false,
                dense_column_map,
                dense_vectors: Vec::new(),
                dense_row_first,
                wide_prefix_reads,
                dense_row_offsets: Vec::new(),
                dense_acc: Vec::new(),
                coefficient_support,
                transform_lanes: Vec::new(),
                axpy_plans,
                mpfr_a_blk: Vec::new(),
                mpfr_a_cache: ResidueCache::default(),
                mpfr_a_ready: false,
                mpfr_v_blk: Vec::new(),
                mpfr_gram: Vec::new(),
            })
        };
        // Wide arithmetic only needs a copy of R for an extremely graded block.
        let (r_size, g_size) = if !T::IS_MPFR {
            ((n, n), (0, 0))
        } else {
            ((0, 0), (n, n))
        };
        Self {
            sqrt2: if n > 1 { T::SQRT_2() } else { T::zero() },
            R: Matrix::zeros(r_size),
            Rinv: Matrix::zeros((n, n)),
            G: Matrix::zeros(g_size),
            Ginv: Matrix::zeros(if matches!(&kind, PsdKind::Explicit(_)) {
                (n, n)
            } else {
                (0, 0)
            }),
            rinv_cache: ResidueCache::default(),
            g_cache: ResidueCache::default(),
            ginv_cache: ResidueCache::default(),
            columns,
            schur_values: Vec::new(),
            schur_columns: Vec::new(),
            kind,
        }
    }

    pub(super) fn configure_sparse_columns(&mut self, workers: usize) -> (u128, u128) {
        let plan = self.kind.explicit_mut();
        let words = T::precision_bits().div_ceil(64) as u128;
        let mut prefix_entries = 0u128;
        let mut dense_work = 0u128;
        let costs: Vec<_> = self
            .columns
            .iter()
            .enumerate()
            .map(|(b, column)| {
                prefix_entries += column.entries.len() as u128;
                if column.sparse {
                    8 * prefix_entries * column.entries.len() as u128 * words * words
                } else {
                    let n = self.Rinv.size().0;
                    let expanded = column
                        .entries
                        .iter()
                        .map(|e| if e.i == e.j { 1u128 } else { 2 })
                        .sum::<u128>();
                    dense_work += if !T::IS_MPFR {
                        2 * (n as u128).pow(3) + 2 * n as u128 * expanded + prefix_entries
                    } else {
                        // A sampled block has no coefficient reads before its operator attaches.
                        let reads = plan.wide_prefix_reads.get(b).copied().unwrap_or(0);
                        wide_dense_work(n, column, reads as u128, prefix_entries)
                    } * words
                        * words;
                    0
                }
            })
            .collect();
        // This is a structural work estimate, not a measured timing.
        let lanes =
            workers.min((costs.iter().sum::<u128>() / 4096).min(usize::MAX as u128) as usize);
        plan.sparse_column_lanes = weighted_lanes(&costs, lanes.max(1));
        let sparse_work = costs.iter().sum::<u128>();
        (sparse_work, sparse_work + dense_work)
    }

    pub(super) fn compute_schur(
        &mut self,
        values: &[T],
        mut store: impl FnMut(usize, usize, usize, T),
    ) {
        self.compute_schur_selected(values, false, &mut store, None);
    }

    /// Add one cone directly to the shared matrix. Within a cone, different
    /// column pairs have different global positions. Cones still add in order.
    pub(super) fn add_schur(
        &mut self,
        values: &[T],
        schur: &mut [T],
        pool: Option<&rayon::ThreadPool>,
        work: &mut TransformWorkspace<T>,
    ) {
        self.prepare_coefficients(values);
        if self.use_batched_columns() {
            let split = pool.filter(|p| p.current_num_threads() > 1 && self.columns.len() >= 128);
            let mut sink: SchurSink<'_, fn(usize, usize, usize, T), T> =
                SchurSink::Add(PackedSchur::new(schur));
            // In-place assembly visits cones in order. Only one transformation
            // slab is live, even if its columns use the entire worker pool.
            let plan = self.kind.explicit_mut();
            std::mem::swap(&mut plan.dense_vectors, &mut work.0);
            std::mem::swap(&mut plan.transform_lanes, &mut work.1);
            self.compute_schur_dense_dispatch(values, split.is_some(), &mut sink, pool);
            let plan = self.kind.explicit_mut();
            std::mem::swap(&mut plan.dense_vectors, &mut work.0);
            std::mem::swap(&mut plan.transform_lanes, &mut work.1);
            if let Some(pool) = split {
                let timer = crate::receipt::start();
                let target = PackedSchur::new(schur);
                // Pairs of columns in one cone have distinct KKT positions.
                // Cones still add in order, without a second triangle.
                pool.install(|| {
                    self.columns.par_iter().enumerate().for_each(|(b, right)| {
                        if right.sparse {
                            self.sparse_column(values, b, right, |_, k, v| target.add(k, v));
                        }
                    })
                });
                crate::receipt::finish("schur.sparse", timer);
            }
        } else if self.use_batched_mpfr() {
            self.compute_schur_dense_mpfr(values, false, |_, _, k, v| schur[k] += v, pool, 0);
        } else if let Some(pool) = self.tile_pool(pool, false) {
            let target = PackedSchur::new(schur);
            self.parallel_schur_tiles(values, false, pool, 0, |_, _, k, v| target.add(k, v));
        } else {
            self.compute_schur(values, |_, _, k, v| schur[k] += v);
        }
    }

    fn use_batched_columns(&self) -> bool {
        self.kind.sampled().is_none()
            && !self.kind.explicit().dense_indices.is_empty()
            && !T::IS_MPFR
    }

    /// High-precision dense PSD Schur batching: when a non-sampled MPFR PSD
    /// block has enough dense columns and moderate density, cache constant
    /// `A_blk` (`svec_n × width`), transform `V_d = svec(Ginv·A_d·Ginv)` in
    /// parallel with shared `ginv_cache`, and evaluate all `width·(width+1)/2`
    /// dense pairs in one exact RNS-BLAS `Vᵀ·A_blk` product (caching `A_blk`'s
    /// residues across iterations).
    fn use_batched_mpfr(&self) -> bool {
        if !T::IS_MPFR || self.kind.sampled().is_some() {
            return false;
        }
        let width = self.kind.explicit().dense_indices.len();
        let svec_n = self.svec_len();
        if width < 64 || svec_n < 64 {
            return false;
        }
        if !T::residue_product_applies(width, width, svec_n) {
            return false;
        }
        let scalar_bytes = std::mem::size_of::<T>() as u128;
        let panel_bytes = (svec_n as u128)
            .saturating_mul(width as u128)
            .saturating_mul(scalar_bytes);
        // Bound the quadratic Gram output (`width × width`) as well as the two
        // dense input/transformed panels (`A_blk`, `V_blk`) so large-width
        // blocks cannot trigger a multi-GB workspace cliff.
        let gram_bytes = (width as u128)
            .saturating_mul(width as u128)
            .saturating_mul(scalar_bytes);
        if panel_bytes > (128 << 20)
            || gram_bytes > (128 << 20)
            || panel_bytes.saturating_mul(2).saturating_add(gram_bytes) > (256 << 20)
        {
            return false;
        }
        let dense_nnz: usize = self
            .kind
            .explicit()
            .dense_indices
            .iter()
            .map(|&ci| self.columns[ci].entries.len())
            .sum();
        dense_nnz.saturating_mul(16) >= svec_n.saturating_mul(width)
    }

    pub(super) fn compute_schur_dense_mpfr(
        &mut self,
        values: &[T],
        skip_sparse: bool,
        mut store: impl FnMut(usize, usize, usize, T),
        pool: Option<&rayon::ThreadPool>,
        outer_dense_cols: usize,
    ) {
        let svec_n = self.svec_len();
        let plan = self.kind.explicit_mut();
        let width = plan.dense_indices.len();
        let n = self.Ginv.nrows();
        // Materialize constant `A_blk` (`svec_n × width`) once per A update.
        if !plan.mpfr_a_ready || plan.mpfr_a_blk.len() != svec_n * width {
            plan.mpfr_a_blk.resize(svec_n * width, T::zero());
            plan.mpfr_a_blk.fill(T::zero());
            for (d, &ci) in plan.dense_indices.iter().enumerate() {
                let col = &mut plan.mpfr_a_blk[d * svec_n..(d + 1) * svec_n];
                for e in &self.columns[ci].entries {
                    col[triangular_number(e.j) + e.i] = values[e.position];
                }
            }
            plan.mpfr_a_cache = ResidueCache::default();
            plan.mpfr_a_ready = true;
        }
        // Transform each unique dense column into `mpfr_v_blk[:, d] = svec(Ginv·A_d·Ginv)`.
        let timer = crate::receipt::start();
        let mut v_blk = std::mem::take(&mut plan.mpfr_v_blk);
        v_blk.resize(svec_n * width, T::zero());
        let ways = pool
            .map_or(1, |p| p.current_num_threads())
            .checked_div(outer_dense_cols.max(width).max(1))
            .unwrap_or(1)
            .max(1);
        let transform_col = |(d, dst): (usize, &mut [T])| {
            let b = self.kind.explicit().dense_indices[d];
            with_block_work(n, |w: &mut BlockWork<T>| {
                if w.slots.is_empty() {
                    w.slots.push(ColumnWork::new(0));
                }
                self.column_vector(values, b, w, 0, ways);
                let c = &mut w.slots[0];
                if c.lazy {
                    // Force every entry of the upper triangle so `V_blk` is complete.
                    let inv_sqrt2 = T::FRAC_1_SQRT_2();
                    let mut p = 0usize;
                    for j in 0..n {
                        for i in 0..=j {
                            let m = T::dot_fma(c.support.iter().map(|&q| {
                                (&c.product.data()[i + q * n], &self.Ginv.data()[q + j * n])
                            }));
                            dst[p] = if i == j { m } else { (m + m) * inv_sqrt2 };
                            p += 1;
                        }
                    }
                } else {
                    dst.copy_from_slice(&c.vector[..svec_n]);
                }
            });
        };
        match pool.filter(|p| p.current_num_threads() > 1 && width > 1) {
            Some(pool) => pool.install(|| {
                v_blk
                    .par_chunks_exact_mut(svec_n)
                    .enumerate()
                    .for_each(transform_col);
            }),
            None => v_blk
                .chunks_exact_mut(svec_n)
                .enumerate()
                .for_each(transform_col),
        }
        crate::receipt::finish("schur.mpfr_transform", timer);

        // Compute `upper(Vᵀ · A_blk)` in one exact RNS-BLAS product (caching `A_blk`).
        let timer = crate::receipt::start();
        let plan = self.kind.explicit_mut();
        let mut gram = std::mem::take(&mut plan.mpfr_gram);
        gram.resize(width * width, T::zero());
        let ok = T::xgemm_upper_exact(
            b'T',
            b'N',
            width,
            width,
            svec_n,
            &v_blk,
            svec_n,
            &plan.mpfr_a_blk,
            svec_n,
            &mut gram,
            pool,
            Some(&mut plan.mpfr_a_cache),
        );
        if !ok {
            // Exact fallback (e.g. extreme exponent spread > MAX_SPREAD).
            let a_blk = &plan.mpfr_a_blk;
            let fill_col = |(j, col): (usize, &mut [T])| {
                let aj = &a_blk[j * svec_n..(j + 1) * svec_n];
                for i in 0..=j {
                    col[i] = T::dot_slices(&v_blk[i * svec_n..(i + 1) * svec_n], aj);
                }
            };
            match pool.filter(|p| p.current_num_threads() > 1) {
                Some(pool) => pool.install(|| {
                    gram.par_chunks_exact_mut(width)
                        .enumerate()
                        .for_each(fill_col);
                }),
                None => gram.chunks_exact_mut(width).enumerate().for_each(fill_col),
            }
        }
        crate::receipt::finish("schur.mpfr_gemm", timer);

        // Publish all pairs (dense-dense from `gram`, sparse-dense via exact dot,
        // sparse-sparse via `sparse_schur_value`).
        let columns = &self.columns;
        let dmap = &plan.dense_column_map;
        for (b, right) in columns.iter().enumerate() {
            if right.sparse {
                if !skip_sparse {
                    for (a, left) in columns[..=b].iter().enumerate() {
                        let v = sparse_schur_value(left, right, &self.Ginv, values, self.sqrt2);
                        store(b, a, right.schur_position(left, a), v);
                    }
                }
            } else {
                let db = dmap[b];
                let v_col = &v_blk[db * svec_n..(db + 1) * svec_n];
                for (a, left) in columns[..=b].iter().enumerate() {
                    let v =
                        if left.sparse {
                            T::dot_fma(left.entries.iter().map(|e| {
                                (&values[e.position], &v_col[triangular_number(e.j) + e.i])
                            }))
                        } else {
                            let da = dmap[a];
                            let (lo, hi) = if da <= db { (da, db) } else { (db, da) };
                            gram[lo + hi * width]
                        };
                    store(b, a, right.schur_position(left, a), v);
                }
            }
        }
        plan.mpfr_v_blk = v_blk;
        plan.mpfr_gram = gram;
    }

    fn tile_pool<'a>(
        &self,
        pool: Option<&'a rayon::ThreadPool>,
        skip_sparse: bool,
    ) -> Option<&'a rayon::ThreadPool> {
        pool.filter(|p| {
            self.kind.sampled().is_none()
                && p.current_num_threads() > 1
                && (!self.kind.explicit().dense_indices.is_empty()
                    || (!skip_sparse && self.columns.len() >= 128))
        })
    }

    fn parallel_schur_tiles(
        &self,
        values: &[T],
        skip_sparse: bool,
        pool: &rayon::ThreadPool,
        outer_dense_cols: usize,
        store: impl Fn(usize, usize, usize, T) + Sync,
    ) {
        let plan = self.kind.explicit();
        let n = self.Ginv.nrows();
        let ways = (pool.current_num_threads()
            / outer_dense_cols.max(plan.dense_indices.len()).max(1))
        .max(1);
        pool.install(|| {
            self.tiles(skip_sparse).for_each(|tile| {
                with_block_work(n, |w: &mut BlockWork<T>| {
                    self.schur_tile(values, skip_sparse, tile, w, ways, &mut |b, a, k, v| {
                        store(b, a, k, v)
                    })
                })
            })
        });
    }

    // A and column classifications are immutable between explicit updates.
    // q/b and cone scaling changes do not invalidate this exact equality proof.
    fn prepare_coefficients(&mut self, values: &[T]) {
        // Sampled blocks read their Gram, not `values`; no plan is needed.
        let PsdKind::Explicit(plan) = &mut self.kind else {
            return;
        };
        if plan.coefficient_plan_valid {
            return;
        }
        for (ci, rep) in plan.dense_representatives.iter_mut().enumerate() {
            *rep = ci;
        }
        {
            let mut buckets = HashMap::<u64, Vec<usize>>::new();
            for group in &plan.column_groups {
                buckets.clear();
                // Last matching dense column preserves triangular dot bounds.
                for &ci in group.iter().rev() {
                    if self.columns[ci].sparse {
                        continue;
                    }
                    // f64 is only a bucket key; full T equality below proves reuse,
                    // including values that collide after precision conversion.
                    let mut hash = std::collections::hash_map::DefaultHasher::new();
                    for e in &self.columns[ci].entries {
                        values[e.position]
                            .to_f64()
                            .unwrap()
                            .to_bits()
                            .hash(&mut hash);
                    }
                    let candidates = buckets.entry(hash.finish()).or_default();
                    if let Some(&cj) = candidates.iter().find(|&&cj| {
                        self.columns[ci]
                            .entries
                            .iter()
                            .zip(&self.columns[cj].entries)
                            .all(|(a, b)| values[a.position] == values[b.position])
                    }) {
                        plan.dense_representatives[ci] = cj;
                    } else {
                        candidates.push(ci);
                    }
                }
            }
        }

        plan.coefficient_aliases.clear();
        plan.coefficient_aliases.extend(
            plan.dense_representatives
                .iter()
                .enumerate()
                .filter_map(|(column, &rep)| (rep != column).then_some((rep, column))),
        );
        plan.coefficient_aliases.sort_unstable();
        plan.dense_indices.clear();
        plan.dense_indices.extend(
            self.columns
                .iter()
                .enumerate()
                .filter(|(ci, c)| !c.sparse && plan.dense_representatives[*ci] == *ci)
                .map(|(ci, _)| ci),
        );
        for (d, &ci) in plan.dense_indices.iter().enumerate() {
            plan.dense_column_map[ci] = d;
        }
        for ci in 0..self.columns.len() {
            if !self.columns[ci].sparse {
                plan.dense_column_map[ci] = plan.dense_column_map[plan.dense_representatives[ci]];
            }
        }
        let width = plan.dense_indices.len();
        let svec_n = plan.dense_row_first.len();
        // Rows retain only their used suffix in the dense-column axis, EXCEPT
        // for moderately dense binary64 blocks eligible for the BLAS-3 `dgemm`
        // fast path in `accumulate_tile` (which requires a contiguous `width × svec_n` slab).
        let dense_entries: usize = plan
            .dense_indices
            .iter()
            .map(|&ci| self.columns[ci].entries.len())
            .sum();
        let keep_full_f64_slab = !T::IS_MPFR
            && svec_n >= 64
            && width >= 8
            && svec_n.saturating_mul(width) <= 8 * 1024 * 1024
            && dense_entries.saturating_mul(20) >= width.saturating_mul(svec_n);
        plan.dense_row_offsets.clear();
        plan.dense_row_offsets.push(0);
        if keep_full_f64_slab {
            for pos in 0..svec_n {
                plan.dense_row_offsets.push((pos + 1) * width);
            }
        } else {
            for (pos, &first) in plan.dense_row_first.iter().enumerate() {
                let start = plan.dense_indices.partition_point(|&ci| ci < first);
                plan.dense_row_offsets
                    .push(plan.dense_row_offsets[pos] + width - start);
            }
        }
        if crate::receipt::profile_requested() {
            let entries: usize = self.columns.iter().map(|c| c.entries.len()).sum();
            eprintln!(
                "PSD_PLAN n={} columns={} entries={} dense={} sparse={}",
                self.Ginv.nrows(),
                self.columns.len(),
                entries,
                width,
                self.columns.iter().filter(|c| c.sparse).count()
            );
        }
        plan.mpfr_a_ready = false;
        plan.coefficient_plan_valid = true;
    }

    pub(super) fn compute_schur_selected(
        &mut self,
        values: &[T],
        skip_sparse: bool,
        mut store: impl FnMut(usize, usize, usize, T),
        // Assembly pool; `None` keeps the serial chunk loop.
        pool: Option<&rayon::ThreadPool>,
    ) {
        if let Some(sampled) = self.kind.sampled() {
            let block = &sampled.operator.blocks()[sampled.block];
            for (b, right) in self.columns.iter().enumerate() {
                for (a, left) in self.columns[..=b].iter().enumerate() {
                    let value = sampled.work.entry(
                        block,
                        right.index - block.column_start,
                        left.index - block.column_start,
                    );
                    store(b, a, right.schur_position(left, a), value);
                }
            }
            return;
        }
        // Dense columns pack svec(Ginv·A·Ginv) per column and then dot it
        // against every earlier coefficient vector. At Float64 the per-pair
        // dot is scalar and dominates, so batch it: keep one packed vector
        // per dense column in a workspace whose used row suffixes are
        // contiguous across columns so the accumulation
        // vectorizes over the dense-column axis. The entry order per
        // (b, a) pair is unchanged, so values are bitwise identical to the
        // per-column path. High precision keeps that path: its products are
        // scalar anyway and the svec_n × dense_count workspace is far more
        // expensive in wide arithmetic.
        self.prepare_coefficients(values);
        if self.use_batched_columns() {
            self.compute_schur_dense_batched(values, skip_sparse, &mut store, pool);
            return;
        }
        if self.use_batched_mpfr() {
            self.compute_schur_dense_mpfr(values, skip_sparse, store, pool, 0);
            return;
        }
        let (n, columns) = (self.Ginv.nrows(), self.columns.len());
        let tile = tile_columns::<T>(n);
        with_block_work(n, |w: &mut BlockWork<T>| {
            for start in (0..columns).step_by(tile) {
                let end = (start + tile).min(columns);
                self.schur_tile(values, skip_sparse, start..end, w, 1, &mut store);
            }
        });
    }

    /// The Schur tiles of this block's columns, on the current pool. A right
    /// column's left sums grow with its index, so the last tile is the
    /// longest task. Two tiles per worker, counting only the right columns
    /// [`Self::schur_tile`] works on, keep it near one worker's share when
    /// the block has the pool alone.
    fn tiles(&self, skip_sparse: bool) -> impl ParallelIterator<Item = Range<usize>> {
        let plan = self.kind.explicit();
        let columns = self.columns.len();
        let working = (0..columns)
            .filter(|&b| {
                plan.dense_representatives[b] == b && !(skip_sparse && self.columns[b].sparse)
            })
            .count();
        let tile = tile_columns::<T>(self.Ginv.nrows())
            .min(working.div_ceil(2 * rayon::current_num_threads()));
        (0..columns.div_ceil(tile))
            .into_par_iter()
            .map(move |t| t * tile..(t * tile + tile).min(columns))
    }

    /// The Schur entries of every column represented by a column of `tile`.
    /// Each left column is read once and dotted with every right column of
    /// the tile; every pair keeps its own sum, so values are unchanged.
    fn schur_tile(
        &self,
        values: &[T],
        skip_sparse: bool,
        tile: Range<usize>,
        w: &mut BlockWork<T>,
        ways: usize,
        store: &mut impl FnMut(usize, usize, usize, T),
    ) {
        let plan = self.kind.explicit();
        let n = w.n;
        w.targets.clear();
        let mut used = 0;
        for b in tile {
            let right = &self.columns[b];
            if plan.dense_representatives[b] != b || (skip_sparse && right.sparse) {
                continue;
            }
            // Sparse right columns combine entries pairwise, without a slot.
            let mut slot = usize::MAX;
            if !right.sparse {
                if used == w.slots.len() {
                    // Sized on first use: dense-coefficient columns pack
                    // their vector from one congruence without a product.
                    w.slots.push(ColumnWork::new(0));
                }
                self.column_vector(values, b, w, used, ways);
                slot = used;
                used += 1;
            }
            // Stream one transform per exact representative at every precision.
            let first = plan
                .coefficient_aliases
                .partition_point(|&(rep, _)| rep < b);
            w.targets.extend(
                plan.coefficient_aliases[first..]
                    .iter()
                    .take_while(|&&(rep, _)| rep == b)
                    .map(|&(_, alias)| (slot, alias)),
            );
            w.targets.push((slot, b));
        }
        let Some(last) = w.targets.iter().map(|&(_, target)| target).max() else {
            return;
        };
        let BlockWork { slots, targets, .. } = w;
        for (a, left) in self.columns[..=last].iter().enumerate() {
            for &(slot, target) in targets.iter().filter(|&&(_, t)| a <= t) {
                let v = match slots.get_mut(slot) {
                    None => sparse_schur_value(
                        left,
                        &self.columns[target],
                        &self.Ginv,
                        values,
                        self.sqrt2,
                    ),
                    Some(c) => self.left_dot(values, left, c, n),
                };
                store(target, a, self.columns[target].schur_position(left, a), v);
            }
        }
    }

    /// Packs `svec(Ginv·A·Ginv)` of dense column `b` into slot `s`, or
    /// prepares its entries for evaluation on first read.
    fn column_vector(&self, values: &[T], b: usize, w: &mut BlockWork<T>, s: usize, ways: usize) {
        let plan = self.kind.explicit();
        let n = w.n;
        let BlockWork {
            mat3,
            panel,
            rows,
            slots,
            ..
        } = w;
        let c = &mut slots[s];
        c.vector.resize(triangular_number(n), T::zero());
        c.lazy = false;
        if !T::IS_MPFR {
            c.product.resize((n, n));
            coefficient_product(
                c.product.data_mut(),
                n,
                0,
                &self.Ginv,
                &self.columns[b],
                &plan.axpy_plans[b],
                values,
                true,
            );
            pooled_gemm_sym(mat3, &c.product, &self.Ginv, None);
            mat_to_svec(&mut c.vector, &*mat3);
            return;
        }
        // Only the columns of `Ginv·A` in A's index support are nonzero;
        // exact sums over that support (n²r instead of n³ terms) are the same
        // values. Without the residue kernel each packed entry is one exact
        // dot, evaluated when first read.
        c.support.clear();
        for &(q, _, _) in &plan.axpy_plans[b] {
            if c.support.last() != Some(&(q as usize)) {
                c.support.push(q as usize);
            }
        }
        let r = c.support.len();
        // Dense coefficients or a full-support two-index cover: the
        // whole `Ginv[:, S]·A_SS·Ginv[S, :]` as one exact residue congruence,
        // rounded once, instead of n·nnz chained AXPYs and a second product.
        // `ways` splits it when few dense columns share the pool.
        if T::residue_blas_applies(n, n, r)
            && (8 * plan.axpy_plans[b].len() >= r * r
                || (r == n
                    && has_two_index_cover(&self.columns[b], &plan.axpy_plans[b], values)))
        {
            rows.resize((r, r));
            rows.data_mut().fill(T::zero());
            c.support_pos.resize(n, 0);
            if r == n {
                for (t, &q) in c.support.iter().enumerate() {
                    c.support_pos[q] = t as u32;
                }
            } else {
                panel.resize((n, r));
                for (t, &q) in c.support.iter().enumerate() {
                    c.support_pos[q] = t as u32;
                    panel.data_mut()[t * n..(t + 1) * n]
                        .copy_from_slice(&self.Ginv.data()[q * n..(q + 1) * n]);
                }
            }
            let column = &self.columns[b];
            let inv_sqrt2 = T::FRAC_1_SQRT_2();
            for &(q, p, eidx) in &plan.axpy_plans[b] {
                let e = &column.entries[eidx as usize];
                let v = if e.i == e.j {
                    values[e.position]
                } else {
                    values[e.position] * inv_sqrt2
                };
                let tq = c.support_pos[q as usize] as usize;
                let tp = c.support_pos[p as usize] as usize;
                rows.data_mut()[tp + tq * r] = v;
            }
            let mut cache = (r == n).then(|| self.ginv_cache.clone());
            let left: &Matrix<T> = if r == n { &self.Ginv } else { &*panel };
            if with_split_hint(ways, || {
                congruence_exact_sym(mat3, left, false, &*rows, None, cache.as_mut())
            }) {
                mat_to_svec(&mut c.vector, &*mat3);
                return;
            }
        }
        c.product.resize((n, n));
        coefficient_product(
            c.product.data_mut(),
            n,
            0,
            &self.Ginv,
            &self.columns[b],
            &plan.axpy_plans[b],
            values,
            true,
        );
        // A residue product sets up the whole square. Price the competing
        // exact dots by the packed outputs actually read by columns 0..=b,
        // expressed as rows of the same width for the backend crossover.
        let active_rows = plan.wide_prefix_reads[b].div_ceil(n);
        if T::residue_product_applies(active_rows, n, r) {
            panel.resize((n, r));
            rows.resize((r, n));
            for (t, &q) in c.support.iter().enumerate() {
                panel.data_mut()[t * n..(t + 1) * n]
                    .copy_from_slice(&c.product.data()[q * n..(q + 1) * n]);
                for j in 0..n {
                    rows.data_mut()[t + j * r] = self.Ginv[(q, j)];
                }
            }
            pooled_gemm_sym(mat3, &*panel, &*rows, None);
            mat_to_svec(&mut c.vector, &*mat3);
        } else {
            c.lazy = true;
            c.stamp.resize(triangular_number(n), 0);
            c.generation += 1;
        }
    }

    /// The Schur entry of `left` against the dense right column in `c`.
    fn left_dot(&self, values: &[T], left: &Column, c: &mut ColumnWork<T>, n: usize) -> T {
        if !T::IS_MPFR {
            let mut v = T::zero();
            for e in &left.entries {
                v = crate::algebra::fast_fma(
                    values[e.position],
                    c.vector[triangular_number(e.j) + e.i],
                    v,
                );
            }
            return v;
        }
        if c.lazy {
            let inv_sqrt2 = T::FRAC_1_SQRT_2();
            for e in &left.entries {
                let p = triangular_number(e.j) + e.i;
                if c.stamp[p] != c.generation {
                    // The upper entry and packing of `pooled_gemm_sym` and
                    // `mat_to_svec`.
                    c.stamp[p] = c.generation;
                    let m = T::dot_fma(c.support.iter().map(|&q| {
                        (
                            &c.product.data()[e.i + q * n],
                            &self.Ginv.data()[q + e.j * n],
                        )
                    }));
                    c.vector[p] = if e.i == e.j { m } else { (m + m) * inv_sqrt2 };
                }
            }
        }
        // One exact dot per entry, the left dots of `wide_dense_work`.
        T::dot_fma(
            left.entries
                .iter()
                .map(|e| (&values[e.position], &c.vector[triangular_number(e.j) + e.i])),
        )
    }

    pub(super) fn compute_schur_dense_batched(
        &mut self,
        values: &[T],
        skip_sparse: bool,
        mut store: impl FnMut(usize, usize, usize, T),
        pool: Option<&rayon::ThreadPool>,
    ) {
        let mut sink = SchurSink::Mapped(&mut store, std::marker::PhantomData);
        self.compute_schur_dense_dispatch(values, skip_sparse, &mut sink, pool);
    }

    /// Select hardware FMA on x86_64 for both publish targets. Without it
    /// `mul_add` lowers to a libm call; the values are identical either way.
    fn compute_schur_dense_dispatch<F: FnMut(usize, usize, usize, T)>(
        &mut self,
        values: &[T],
        skip_sparse: bool,
        sink: &mut SchurSink<'_, F, T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::algebra::has_avx2_fma() {
            // SAFETY: both required CPU features were checked above.
            return unsafe { self.compute_schur_dense_fma(values, skip_sparse, sink, pool) };
        }
        self.compute_schur_dense_sink(values, skip_sparse, sink, pool);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn compute_schur_dense_fma<F: FnMut(usize, usize, usize, T)>(
        &mut self,
        values: &[T],
        skip_sparse: bool,
        sink: &mut SchurSink<'_, F, T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        self.compute_schur_dense_sink(values, skip_sparse, sink, pool);
    }

    /// Packed publish used by the parallel assembly: entries land in this
    /// block's own buffer at `triangular(b) + a`, which is what
    /// `scatter_schur` reads back in cone order.
    pub(super) fn compute_schur_packed(
        &mut self,
        values: &[T],
        skip_sparse: bool,
        out: &mut [T],
        pool: Option<&rayon::ThreadPool>,
        outer_dense_cols: usize,
    ) {
        self.prepare_coefficients(values);
        if self.use_batched_columns() {
            let mut sink: SchurSink<'_, fn(usize, usize, usize, T), T> =
                SchurSink::Packed(PackedSchur::new(out));
            self.compute_schur_dense_dispatch(values, skip_sparse, &mut sink, pool);
            return;
        }
        if self.use_batched_mpfr() {
            let packed = PackedSchur::new(out);
            self.compute_schur_dense_mpfr(
                values,
                skip_sparse,
                |b, a, _, v| packed.write(b, a, v),
                pool,
                outer_dense_cols,
            );
            return;
        }
        // Sampled and wide-precision blocks keep the closure path.
        let packed = PackedSchur::new(out);
        if let Some(pool) = self.tile_pool(pool, skip_sparse) {
            self.parallel_schur_tiles(values, skip_sparse, pool, outer_dense_cols, |b, a, _, v| {
                packed.write(b, a, v)
            });
            return;
        }
        self.compute_schur_selected(
            values,
            skip_sparse,
            |b, a, _, v| packed.write(b, a, v),
            pool,
        );
    }

    /// The one dense-tile implementation, parameterized by its publish target.
    #[inline(always)]
    pub(super) fn compute_schur_dense_sink<F: FnMut(usize, usize, usize, T)>(
        &mut self,
        values: &[T],
        skip_sparse: bool,
        sink: &mut SchurSink<'_, F, T>,
        pool: Option<&rayon::ThreadPool>,
    ) {
        const MAX_SLAB_ELEMS: usize = 1 << 26;
        let svec_n = self.svec_len();
        let plan = self.kind.explicit_mut();
        let total_width = plan.dense_indices.len();
        let single_slab = plan.dense_row_offsets[svec_n] <= MAX_SLAB_ELEMS;
        let slab_cap = if single_slab {
            total_width
        } else {
            (MAX_SLAB_ELEMS / svec_n.max(1)).clamp(8, total_width)
        };
        let mut slab_offsets_buf: Vec<usize> = Vec::new();
        let mut s0 = 0usize;
        while s0 < total_width {
            let s1 = (s0 + slab_cap).min(total_width);
            let width = s1 - s0;
            let dense_row_offsets: &[usize] = if single_slab {
                &plan.dense_row_offsets
            } else {
                slab_offsets_buf.clear();
                // Columns are sorted by entry count. Keep the full rectangle
                // whenever any tile could reach accumulate_tile's BLAS cutoff.
                let last = plan.dense_indices[s1 - 1];
                if !T::IS_MPFR
                    && svec_n >= 64
                    && width >= 8
                    && self.columns[last].entries.len().saturating_mul(20) >= svec_n
                {
                    slab_offsets_buf.extend((0..=svec_n).map(|r| r * width));
                } else {
                    slab_suffix_offsets(
                        &plan.dense_row_offsets,
                        total_width - s1,
                        width,
                        &mut slab_offsets_buf,
                    );
                }
                &slab_offsets_buf
            };
            // Every active row suffix is overwritten; avoid zero-filling the
            // same large tail again when consecutive cones differ in size.
            let needed = dense_row_offsets[svec_n];
            if !single_slab && needed > plan.dense_vectors.capacity() {
                // A later slab can contain longer active suffixes. Avoid
                // doubling the allocation beyond the slab budget.
                plan.dense_vectors
                    .reserve_exact(needed - plan.dense_vectors.len());
            }
            if plan.dense_vectors.len() < needed || !matches!(sink, SchurSink::Add(_)) {
                plan.dense_vectors.resize(needed, T::zero());
            }
            const CHUNK: usize = 64;
            let n = self.Ginv.nrows();
            // Budget 2 MiB per panel. When accumulating in place, the
            // reusable slab can spend up to 16 MiB per panel to write
            // a full cache line of adjacent coefficients at a time.
            let pool_threads = pool.map_or(1, |pool| pool.current_num_threads());
            let target = if matches!(sink, SchurSink::Add(_)) {
                (2_097_152 / (n * n)).min(8)
            } else {
                1
            };
            let max_panel = CHUNK.min((262144 / (n * n)).max(target).max(1));
            let chunk_width = if pool_threads > 1 {
                max_panel.min(width.div_ceil(pool_threads)).max(1)
            } else {
                max_panel
            };
            let chunk_count = width.div_ceil(chunk_width).max(1);
            let lanes = pool_threads.min(chunk_count);
            let transform_timer = crate::receipt::start();
            let tile = 256.min((524288 / width).max(1));
            let per_lane = chunk_count.div_ceil(lanes);
            {
                let ginv = &self.Ginv;
                let columns = &self.columns;
                let axpy_plans = &plan.axpy_plans;
                let coefficient_support = &plan.coefficient_support;
                let dense_indices = &plan.dense_indices[s0..s1];
                let transform_lanes = &mut plan.transform_lanes;
                if transform_lanes.len() < lanes {
                    transform_lanes.resize_with(lanes, TransformPanels::default);
                }
                let dv = &DenseVectorsPtr(plan.dense_vectors.as_mut_ptr());
                let dense_len = needed;
                #[cfg(target_arch = "x86_64")]
                let lanes_avx2 =
                    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
                let run_lane = |lane: usize, panels: &mut TransformPanels<T>| {
                    let first = lane * per_lane;
                    let last = ((lane + 1) * per_lane).min(chunk_count);
                    for c0 in first..last {
                        let start = c0 * chunk_width;
                        let end = (start + chunk_width).min(width);
                        let chunk = &dense_indices[start..end];
                        #[cfg(target_arch = "x86_64")]
                        if lanes_avx2 {
                            // SAFETY: both features were detected just above.
                            unsafe {
                                transform_chunk_avx2(
                                    ginv,
                                    columns,
                                    axpy_plans,
                                    coefficient_support,
                                    dense_row_offsets,
                                    values,
                                    dv.0,
                                    dense_len,
                                    width,
                                    chunk_width,
                                    c0,
                                    chunk,
                                    panels,
                                )
                            };
                            continue;
                        }
                        transform_chunk(
                            ginv,
                            columns,
                            axpy_plans,
                            coefficient_support,
                            dense_row_offsets,
                            values,
                            dv.0,
                            dense_len,
                            width,
                            chunk_width,
                            c0,
                            chunk,
                            panels,
                        );
                    }
                };
                match pool {
                    Some(pool) if lanes > 1 => {
                        #[cfg(test)]
                        PARALLEL_TRANSFORM_LANES
                            .fetch_add(lanes, std::sync::atomic::Ordering::Relaxed);
                        let run_lane = &run_lane;
                        pool.install(|| {
                            transform_lanes[..lanes]
                                .par_iter_mut()
                                .enumerate()
                                .for_each(|(lane, panels)| run_lane(lane, panels));
                        });
                    }
                    _ => {
                        for (lane, panels) in transform_lanes.iter_mut().enumerate().take(lanes) {
                            run_lane(lane, panels);
                        }
                    }
                }
            }
            crate::receipt::finish("schur.transform", transform_timer);
            let dot_timer = crate::receipt::start();
            let slab_indices = &plan.dense_indices[s0..s1];
            let column_count = slab_indices
                .last()
                .map_or(0, |&last| (last + 1).min(self.columns.len()));
            let parallel_target = match &*sink {
                SchurSink::Packed(packed) => Some((packed, false)),
                SchurSink::Add(target) => Some((target, true)),
                SchurSink::Mapped(_, _) => None,
            };
            if let (Some(pool), Some((target, add_global))) = (pool, parallel_target) {
                if pool.current_num_threads() > 1
                    && column_count >= 16
                    && (column_count as u128) * (width as u128) >= 512
                {
                    dot_tiles_parallel(
                        &self.columns,
                        slab_indices,
                        &plan.dense_representatives,
                        &plan.dense_column_map,
                        dense_row_offsets,
                        &plan.dense_vectors,
                        values,
                        s0,
                        width,
                        tile,
                        target,
                        add_global,
                        pool,
                    );
                    crate::receipt::finish("schur.dot_scatter", dot_timer);
                    s0 = s1;
                    continue;
                }
            }
            // No clearing: `accumulate_tile` initializes every live suffix.
            // Parallel packed tiles use worker scratch instead of this buffer.
            plan.dense_acc.resize(tile * width, T::zero());
            let mut a0 = 0;
            while a0 < column_count {
                let a1 = (a0 + tile).min(column_count);
                let fma_timer = crate::receipt::start();
                let exhausted = accumulate_tile(
                    &mut plan.dense_acc,
                    &self.columns,
                    slab_indices,
                    &plan.dense_representatives,
                    dense_row_offsets,
                    &plan.dense_vectors,
                    values,
                    width,
                    a0,
                    a1,
                );
                crate::receipt::finish("schur.dot_fma", fma_timer);
                let store_timer = crate::receipt::start();
                {
                    let columns = &self.columns;
                    publish_tile(
                        &plan.dense_acc,
                        columns,
                        &plan.dense_column_map,
                        s0,
                        width,
                        a0,
                        a1,
                        |b, a, _d, v| {
                            let position = columns[b].schur_position(&columns[a], a);
                            sink.write(b, a, position, v);
                        },
                    );
                }
                crate::receipt::finish("schur.dot_store", store_timer);
                if exhausted {
                    break;
                }
                a0 = a1;
            }
            crate::receipt::finish("schur.dot_scatter", dot_timer);
            s0 = s1;
        }
        self.publish_sparse(values, skip_sparse, sink);
    }

    #[inline]
    fn sparse_column(
        &self,
        values: &[T],
        b: usize,
        right: &Column,
        mut store: impl FnMut(usize, usize, T),
    ) {
        for (a, left) in self.columns[..=b].iter().enumerate() {
            let v = sparse_schur_value(left, right, &self.Ginv, values, self.sqrt2);
            store(a, right.schur_position(left, a), v);
        }
    }

    /// Sparse right columns keep their scalar accumulation order.
    fn publish_sparse<F: FnMut(usize, usize, usize, T)>(
        &self,
        values: &[T],
        skip_sparse: bool,
        sink: &mut SchurSink<'_, F, T>,
    ) {
        if skip_sparse {
            return;
        }
        let sparse_timer = crate::receipt::start();
        for (b, right) in self.columns.iter().enumerate() {
            if right.sparse {
                self.sparse_column(values, b, right, |a, k, v| sink.write(b, a, k, v));
            }
        }
        crate::receipt::finish("schur.sparse", sparse_timer);
    }

    /// Like [`Self::compute_schur_packed`], but borrows the shared
    /// [`TransformWorkspace`] for batched explicit binary64 cones so serial
    /// packed publication never retains per-block transformation slabs.
    pub(super) fn compute_schur_packed_with_workspace(
        &mut self,
        values: &[T],
        output: &mut [T],
        pool: Option<&rayon::ThreadPool>,
        work: &mut TransformWorkspace<T>,
    ) {
        self.prepare_coefficients(values);
        let swap_work = self.use_batched_columns();
        if swap_work {
            let plan = self.kind.explicit_mut();
            std::mem::swap(&mut plan.dense_vectors, &mut work.0);
            std::mem::swap(&mut plan.transform_lanes, &mut work.1);
        }
        self.compute_schur_packed(values, false, output, pool, 0);
        if swap_work {
            let plan = self.kind.explicit_mut();
            std::mem::swap(&mut plan.dense_vectors, &mut work.0);
            std::mem::swap(&mut plan.transform_lanes, &mut work.1);
        }
    }

    pub(super) fn scatter_schur(&self, values: &mut [T]) {
        let (mut cur_b, mut cur_a) = (0usize, 0usize);
        self.scatter_schur_flat(&mut cur_b, &mut cur_a, &self.schur_values, values);
    }

    /// Scatter a flat slice `slab` starting at packed upper-triangle element
    /// `(cur_b, cur_a)` into `values`, advancing `(cur_b, cur_a)` in place.
    pub(super) fn scatter_schur_flat(
        &self,
        cur_b: &mut usize,
        cur_a: &mut usize,
        slab: &[T],
        values: &mut [T],
    ) {
        for &v in slab {
            let column = &self.columns[*cur_b];
            let left = &self.columns[*cur_a];
            values[column.schur_position(left, *cur_a)] += v;
            *cur_a += 1;
            if *cur_a > *cur_b {
                *cur_b += 1;
                *cur_a = 0;
            }
        }
    }

    /// Publish one disjoint range of destination CSC columns. Packed pairs
    /// retain their coefficient-order addresses even when that order differs
    /// from CSC order; each destination gets exactly one value from this block.
    pub(super) fn scatter_schur_columns(
        &self,
        values: &mut [T],
        offset: usize,
        columns: Range<usize>,
    ) {
        self.scatter_schur_columns_from(&self.schur_values, values, offset, columns);
    }

    /// Like [`Self::scatter_schur_columns`], reading the full packed upper
    /// triangle of this block from `src`.
    pub(super) fn scatter_schur_columns_from(
        &self,
        src: &[T],
        values: &mut [T],
        offset: usize,
        columns: Range<usize>,
    ) {
        let first = self
            .schur_columns
            .partition_point(|&c| self.columns[c as usize].index < columns.start);
        let end = self
            .schur_columns
            .partition_point(|&c| self.columns[c as usize].index < columns.end);
        for t in first..end {
            let c = self.schur_columns[t] as usize;
            for &m in &self.schur_columns[..=t] {
                let (b, a) = (c.max(m as usize), c.min(m as usize));
                let position = self.columns[b].schur_position(&self.columns[a], a);
                values[position - offset] += src[triangular_number(b) + a];
            }
        }
    }

    /// Publish entries from a contiguous sub-slice `slab` covering packed
    /// upper-triangle indices `slab_off..slab_off + slab.len()` into one
    /// disjoint range of destination CSC columns.
    pub(super) fn scatter_schur_columns_range(
        &self,
        slab: &[T],
        slab_off: usize,
        values: &mut [T],
        offset: usize,
        columns: Range<usize>,
    ) {
        if slab.is_empty() {
            return;
        }
        let slab_end = slab_off + slab.len();
        // Exact packed-triangle row bounds `[b_lo, b_hi]` whose rows intersect
        // `[slab_off, slab_end)`: any pair with `max(c, m) < b_lo` or `> b_hi`
        // lies strictly outside this slab.
        let tri_row = |idx: usize| -> usize {
            let mut b = ((((idx as f64) * 2.0).sqrt()).floor() as usize).saturating_sub(1);
            while triangular_number(b + 1) <= idx {
                b += 1;
            }
            b
        };
        let b_lo = tri_row(slab_off);
        let b_hi = tri_row(slab_end - 1);
        let first = self
            .schur_columns
            .partition_point(|&c| self.columns[c as usize].index < columns.start);
        let end = self
            .schur_columns
            .partition_point(|&c| self.columns[c as usize].index < columns.end);
        for t in first..end {
            let c = self.schur_columns[t] as usize;
            if c > b_hi {
                continue;
            }
            for &m in &self.schur_columns[..=t] {
                let mu = m as usize;
                let (b, a) = if c >= mu { (c, mu) } else { (mu, c) };
                if b < b_lo || b > b_hi {
                    continue;
                }
                let idx = triangular_number(b) + a;
                if idx >= slab_off && idx < slab_end {
                    let position = self.columns[b].schur_position(&self.columns[a], a);
                    values[position - offset] += slab[idx - slab_off];
                }
            }
        }
    }

    // Half of H^-1 stays factored, so neither fused application squares Rinv.
    pub(super) fn condense_rhs(&mut self, rhs: &[T], gemm: Option<(&rayon::ThreadPool, usize)>) {
        let PsdKind::Sampled(sampled) = &mut self.kind else {
            unreachable!()
        };
        let block = &sampled.operator.blocks()[sampled.block];
        sampled.adjoint.resize(block.column_count(), T::zero());
        if rhs.iter().all(|v| v.is_zero())
            && self.Rinv.data().iter().all(|v| v.is_finite())
            && sampled.work.v_is_finite()
        {
            sampled.mat3c.data_mut().fill(T::zero());
            sampled.adjoint.fill(T::zero());
            return;
        }
        with_block_work(self.Rinv.nrows(), |w: &mut BlockWork<T>| {
            svec_to_mat(&mut w.mat1, rhs);
            congruence_sym(
                &mut sampled.mat3c,
                &self.Rinv,
                false,
                &w.mat1,
                &mut w.slots[0].product,
                gemm,
                &mut self.rinv_cache,
            );
        });
        sampled
            .work
            .inverse_adjoint(block, &sampled.mat3c, &mut sampled.adjoint);
    }

    pub(super) fn recover_rhs(
        &mut self,
        y: &mut [T],
        x: &[T],
        gemm: Option<(&rayon::ThreadPool, usize)>,
    ) {
        with_block_work(self.Rinv.nrows(), |w: &mut BlockWork<T>| {
            let PsdKind::Sampled(sampled) = &mut self.kind else {
                unreachable!()
            };
            sampled
                .work
                .inverse_forward(&sampled.operator.blocks()[sampled.block], x, &mut w.mat1);
            for (v, &b) in w.mat1.data_mut().iter_mut().zip(sampled.mat3c.data()) {
                *v -= b;
            }
            congruence_sym(
                &mut w.mat3,
                &self.Rinv,
                true,
                &w.mat1,
                &mut w.slots[0].product,
                gemm,
                &mut self.rinv_cache,
            );
            mat_to_svec(y, &w.mat3);
            if T::IS_MPFR {
                sampled.preimage.resize(y.len(), T::zero());
                mat_to_svec(&mut sampled.preimage, &w.mat1);
            }
        })
    }

    pub(super) fn set_factors(&mut self, r: &Matrix<T>, rinv: &Matrix<T>) {
        // Release dynamic per-iteration residue caches only when the scaling
        // factor actually changed (preserving cache hits on same-iteration
        // regularization retries). Constant caches (`mpfr_a_cache`) stay intact.
        if self.Rinv.data() != rinv.data() {
            self.rinv_cache.clear();
            self.g_cache.clear();
            self.ginv_cache.clear();
            self.Rinv.copy_from_slice(rinv.data());
        }
        // A lower bound on cond₂(R). If squaring already loses all
        // significant digits, a rounded G = RRᵀ can be singular even
        // though R is invertible. Reuse the two-congruence action then.
        if T::IS_MPFR {
            let grade = r.data().norm_inf() * rinv.data().norm_inf();
            if T::epsilon() * grade * grade < T::one() {
                if !self.R.data().is_empty() {
                    self.R = Matrix::zeros((0, 0));
                }
                return;
            }
        }
        if self.R.data().is_empty() {
            self.R = r.clone();
        } else {
            self.R.copy_from_slice(r.data());
        }
    }

    pub(super) fn apply(
        &mut self,
        y: &mut [T],
        x: &[T],
        inverse: bool,
        gemm: Option<(&rayon::ThreadPool, usize)>,
    ) {
        with_block_work(self.Rinv.nrows(), |w: &mut BlockWork<T>| {
            svec_to_mat(&mut w.mat1, x);
            if !self.R.data().is_empty() {
                // Apply H = R·Rᵀ (H⁻¹ = Rinvᵀ·Rinv) through its factor in
                // binary64 or when the wide Gram would lose the small modes.
                let (r, first, second) = if inverse {
                    (&self.Rinv, false, true)
                } else {
                    (&self.R, true, false)
                };
                // Both consumers read only the upper triangles of `mat3`.
                congruence_upper(
                    &mut w.mat3,
                    r,
                    first,
                    &w.mat1,
                    &mut w.slots[0].product,
                    gemm,
                );
                symmetrize_svec(&mut w.mat1, &w.mat3);
                congruence_upper(
                    &mut w.mat3,
                    r,
                    second,
                    &w.mat1,
                    &mut w.slots[0].product,
                    gemm,
                );
                upper_to_svec(y, &w.mat3);
                return;
            }
            // `g` is stored exactly symmetric, so `x·gᵀ` equals the former `x·g`.
            let (g, cache) = if inverse {
                (&self.Ginv, &mut self.ginv_cache)
            } else {
                (&self.G, &mut self.g_cache)
            };
            congruence_sym(
                &mut w.mat3,
                g,
                false,
                &w.mat1,
                &mut w.slots[0].product,
                gemm,
                cache,
            );
            mat_to_svec(y, &w.mat3);
        })
    }
}

/// Intersect every active row suffix with a dense slab. `after` columns
/// of the full axis lie to its right.
fn slab_suffix_offsets(full: &[usize], after: usize, width: usize, out: &mut Vec<usize>) {
    out.push(0);
    let mut end = 0;
    for row in full.windows(2) {
        end += (row[1] - row[0]).saturating_sub(after).min(width);
        out.push(end);
    }
}

#[test]
fn slabs_preserve_all_active_suffixes() {
    // Empty, full, overlapping and repeated suffixes, including the
    // final short slab.
    let starts = [13, 0, 7, 2, 7, 12, 1, 8, 5];
    let mut full = vec![0usize];
    for start in starts {
        full.push(full.last().unwrap() + 13 - start);
    }
    let mut seen = [0usize; 9];
    let mut out = Vec::new();
    for lo in (0..13).step_by(5) {
        let hi = (lo + 5).min(13);
        out.clear();
        slab_suffix_offsets(&full, 13 - hi, hi - lo, &mut out);
        assert_eq!(out.len(), full.len());
        for (i, &start) in starts.iter().enumerate() {
            let n = out[i + 1] - out[i];
            assert_eq!(n, (lo..hi).filter(|&c| c >= start).count());
            seen[i] += n;
        }
    }
    assert_eq!(seen, starts.map(|s| 13 - s));
}
