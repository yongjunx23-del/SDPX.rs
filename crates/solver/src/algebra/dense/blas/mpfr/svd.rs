use super::*;

use sdpx_arithmetic::inner_parallel::{tasks, tasks_if, weight};

// Limb-product weight of one multiply-add at this precision.
fn w<const N: usize>() -> u128 {
    weight(<F<N> as Scalar>::precision_bits())
}

pub(super) fn num<const N: usize>(v: usize) -> F<N> {
    <F<N> as num_traits::FromPrimitive>::from_usize(v).unwrap()
}
pub(super) fn hypot<const N: usize>(x: F<N>, y: F<N>) -> F<N> {
    x.hypot(y)
}
pub(super) fn norm<const N: usize>(a: &[F<N>]) -> F<N> {
    let s = F::dot_slices(a, a);
    if s.is_finite() && (!s.is_zero() || a.iter().all(|x| x.is_zero())) {
        s.sqrt()
    } else {
        crate::algebra::VectorMath::norm(a)
    }
}
// Work is owned and retained by the decomposition engine, as in COSMO's
// PsdBlasWorkspace lifecycle: query once, resize, then reuse across factors.
pub(super) fn take_work<'a, const N: usize>(
    work: &mut &'a mut [F<N>],
    len: usize,
) -> &'a mut [F<N>] {
    let (head, tail) = std::mem::take(work).split_at_mut(len);
    *work = tail;
    head
}
pub(super) fn identity<const N: usize>(v: &mut [F<N>], n: usize) {
    v.fill(F::zero());
    for i in 0..n {
        v[i + i * n] = F::one();
    }
}
// Bidiagonal reduction, Demmel--Kahan iteration, shifted QR, and reflector
// reconstruction adapted from GenericLinearAlgebra.jl v0.4.0 src/svd.jl and
// SDPX.jl/src/core/utils/bigfloat_svd.jl (the latter maps v0.4.1 upstream).
//
// The MIT License (MIT)
// Copyright (c) 2014-2018 Andreas Noack
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Real Givens: [c s; -s c] [x;y] = [r;0]. Stable hypot avoids squares of
// unscaled entries; all signs, norms, and divisions use the declared precision.
pub(super) fn givens<const N: usize>(x: F<N>, y: F<N>) -> (F<N>, F<N>, F<N>) {
    let r = hypot(x, y);
    if r == F::zero() {
        (F::one(), F::zero(), r)
    } else {
        (x / r, y / r, r)
    }
}
/// A Givens rotation of columns `p, p+1`; the owning log identifies U or V.
/// `replay_rotations` rewrites `c, s` into its fast-update multipliers.
#[derive(Clone, Copy)]
pub(super) struct Rotation<const N: usize> {
    p: usize,
    c: F<N>,
    s: F<N>,
    swap: bool,
}

// Keep only the requested factors. NT scaling requests V alone; QR still
// computes both rotation sequences but need not store the unused U sequence.
#[derive(Default)]
pub(super) struct RotationLog<const N: usize> {
    u: Vec<Rotation<N>>,
    v: Vec<Rotation<N>>,
    keep_u: bool,
    keep_v: bool,
}
impl<const N: usize> RotationLog<N> {
    fn push(&mut self, v: bool, p: usize, c: F<N>, s: F<N>) {
        let r = Rotation {
            p,
            c,
            s,
            swap: false,
        };
        if v && self.keep_v {
            self.v.push(r);
        } else if !v && self.keep_u {
            self.u.push(r);
        }
    }
}

/// Apply the logged rotations of one factor (`cols` columns of `rows`
/// entries, column-major) in log order as fast (square-root-free) Givens
/// updates. The factor is kept as `Â·diag(scale)`: a rotation of columns
/// `p, p+1` rescales them and leaves `Â` two correctly rounded multiply-adds
/// per row (type 1, `|c| >= |s|`: `x + αy, y + βx`; type 2: `αx + y,
/// x + βy`), instead of two `c·x + s·y` pairs of products. Relative to the
/// true columns each update's rounding error is the plain rotation's;
/// `scale` stays within `[2^-k/2, 1]` after `k` rotations (MPFR exponents),
/// and is folded back once at the end. Rows are independent and see the
/// rotations in order, so row splits are bitwise neutral. The factor is
/// processed as row-major rows, split across the ambient pool when inner
/// parallelism is active.
fn replay_rotations<const N: usize>(
    log: &mut [Rotation<N>],
    a: &mut [F<N>],
    rows: usize,
    cols: usize,
    t: &mut [F<N>],
    scale: &mut [F<N>],
) {
    if a.is_empty() || log.is_empty() {
        return;
    }
    debug_assert_eq!(t.len(), rows * cols);
    let scale = &mut scale[..cols];
    scale.fill(F::one());
    for r in log.iter_mut() {
        let (p, q) = (r.p, r.p + 1);
        let (dp, dq) = (scale[p], scale[q]);
        r.swap = r.c.abs() < r.s.abs();
        let (alpha, beta) = if r.swap {
            let ratio = r.c / r.s;
            scale[p] = r.s * dq;
            scale[q] = -(r.s * dp);
            (ratio * (dp / dq), -(ratio * (dq / dp)))
        } else {
            let ratio = r.s / r.c;
            scale[p] = r.c * dp;
            scale[q] = r.c * dq;
            (ratio * (dq / dp), -(ratio * (dp / dq)))
        };
        r.c = alpha;
        r.s = beta;
    }
    for j in 0..cols {
        for i in 0..rows {
            t[j + i * cols] = a[i + j * rows];
        }
    }
    // Small row tiles reuse coefficients without changing any row's update
    // order.
    let tile = 4 * cols;
    let log = &*log;
    let apply = |rows: &mut [F<N>]| {
        for rows in rows.chunks_mut(tile) {
            for r in log {
                for row in rows.chunks_exact_mut(cols) {
                    let (x, y) = (row[r.p], row[r.p + 1]);
                    if r.swap {
                        row[r.p] = r.c.mul_add(x, y);
                        row[r.p + 1] = r.s.mul_add(y, x);
                    } else {
                        row[r.p] = r.c.mul_add(y, x);
                        row[r.p + 1] = r.s.mul_add(x, y);
                    }
                }
            }
        }
    };
    // Rows are independent (each sees the whole rotation sequence in order),
    // so splitting them is bitwise neutral. On a pool worker, offer the rows
    // even without granted ways: rayon splits only when idle threads steal,
    // letting them finish the last, largest cones of a scaling phase.
    // Tasks carry at least one grain of work (an update is two multiply-adds
    // per row), so small blocks stay serial.
    // Scaling-phase workers without a cone help through the board, one row
    // tile per item, preferring the cone with the most rows left.
    let offer =
        sdpx_arithmetic::inner_parallel::active() || rayon::current_thread_index().is_some();
    let work = (rows * log.len() * 2) as u128 * w::<N>();
    let parts = tasks_if(offer, work, rows);
    if parts > 1 && sdpx_arithmetic::inner_parallel::board::offered() {
        struct Rows<T>(*mut T);
        // SAFETY: items write disjoint row tiles of `t`.
        unsafe impl<T> Sync for Rows<T> {}
        let base = Rows(t.as_mut_ptr());
        let len = t.len();
        let tiles = len.div_ceil(tile);
        sdpx_arithmetic::inner_parallel::board::run(tiles, &|i| {
            let start = i * tile;
            let end = (start + tile).min(len);
            let base = &base;
            // SAFETY: tile `i` is `[start, end)`, owned by item `i` alone.
            apply(unsafe { std::slice::from_raw_parts_mut(base.0.add(start), end - start) });
        });
    } else if parts > 1 {
        t.par_chunks_mut(rows.div_ceil(parts) * cols).for_each(apply);
    } else {
        apply(t);
    }
    for j in 0..cols {
        for i in 0..rows {
            a[i + j * rows] = t[j + i * cols] * scale[j];
        }
    }
}

// Construct H=I-tau*v*v', with v[0]=1 and H*x=beta*e_1.
pub(super) fn reflector<const N: usize>(x: &mut [F<N>]) -> (F<N>, F<N>) {
    let magnitude = norm(x);
    if magnitude == F::zero() {
        return (F::zero(), F::zero());
    }
    let beta = if x[0] >= F::zero() {
        -magnitude
    } else {
        magnitude
    };
    let denominator = x[0] - beta;
    let tau = (beta - x[0]) / beta;
    for value in &mut x[1..] {
        *value /= denominator;
    }
    x[0] = F::one();
    (beta, tau)
}
/// Exact column-major matrix-vector product `dst[r] = dot(A[row0 + r, col0..col0 + cols], u)`
/// using an 8-row contiguous gather tile so `F::dot_slices` hits the 8-wide AVX-512 IFMA path
/// while reading `A` sequentially along each column (bitwise identical to row `F::dot_fma`).
fn matvec_colmajor_exact<const N: usize>(
    a: &[F<N>],
    ld: usize,
    row0: usize,
    rows: usize,
    col0: usize,
    u: &[F<N>],
    dst: &mut [F<N>],
    tile: &mut Vec<F<N>>,
) {
    const R_TILE: usize = 8;
    let cols = u.len();
    if rows == 0 {
        return;
    }
    if cols == 0 {
        dst[..rows].fill(F::zero());
        return;
    }
    let need = R_TILE * cols;
    if tile.len() < need {
        tile.resize(need, F::zero());
    }
    let mut r = 0usize;
    while r + R_TILE <= rows {
        let base_r = row0 + r;
        for c in 0..cols {
            let col = &a[base_r + (col0 + c) * ld..base_r + R_TILE + (col0 + c) * ld];
            for t in 0..R_TILE {
                tile[t * cols + c] = col[t];
            }
        }
        for t in 0..R_TILE {
            dst[r + t] = F::dot_slices(&tile[t * cols..(t + 1) * cols], u);
        }
        r += R_TILE;
    }
    let rem = rows - r;
    if rem > 0 {
        let base_r = row0 + r;
        for c in 0..cols {
            let col = &a[base_r + (col0 + c) * ld..base_r + rem + (col0 + c) * ld];
            for t in 0..rem {
                tile[t * cols + c] = col[t];
            }
        }
        for t in 0..rem {
            dst[r + t] = F::dot_slices(&tile[t * cols..(t + 1) * cols], u);
        }
    }
}

fn reduce_bidiagonal_panel<const N: usize>(
    a: &mut [F<N>],
    m: usize,
    n: usize,
    i: usize,
    nb: usize,
    d: &mut [F<N>],
    e: &mut [F<N>],
    left: &mut [F<N>],
    right: &mut [F<N>],
    x_mat: &mut [F<N>],
    y_mat: &mut [F<N>],
    vx_row: &mut [F<N>],
    yu_row: &mut [F<N>],
    c_pair: &mut [F<N>],
    tmp: &mut [F<N>],
    t1: &mut [F<N>],
    t2: &mut [F<N>],
    row_tile: &mut Vec<F<N>>,
) {
    let bm = m - i;
    let bn = n - i;
    let row_stride = 2 * nb;
    let db_budget = ((F::<N>::PRECISION_BITS as i64) / 4).clamp(64, 192);
    let rns_min = if N <= 4 { 80 } else { 64 };
    let mut panel_rns = if bm >= rns_min && bn >= rns_min {
        super::super::rns_blas::PanelResidues::new(
            &a[i + i * m..],
            bm,
            bn,
            m,
            db_budget,
        )
    } else {
        None
    };
    for j in 0..nb {
        let k = i + j;
        // 1. Update column k: A[k..m, k] -= A[k..m, i..k] * Y[j, 0..j]^T + X[j..bm, 0..j] * A[i..k, k]
        // vx_row[r * row_stride + 2*p]     = A[i + r, i + p] (left reflector v_p)
        // vx_row[r * row_stride + 2*p + 1] = X[r, p]
        if j > 0 {
            let len = 2 * j;
            for p in 0..j {
                c_pair[2 * p] = -y_mat[j + p * bn];
                c_pair[2 * p + 1] = -a[(i + p) + k * m];
            }
            let c_slice = &c_pair[..len];
            let col_k_base = k * m;
            for r in j..bm {
                let row_off = r * row_stride;
                a[(i + r) + col_k_base] += F::dot_slices(&vx_row[row_off..row_off + len], c_slice);
            }
        }
        // 2. Left Householder reflector on A[k..m, k]
        let v_len = bm - j;
        let v_buf = &mut tmp[..v_len];
        v_buf.copy_from_slice(&a[k + k * m..m + k * m]);
        let (beta, tau_q) = reflector(v_buf);
        d[k] = beta;
        left[k] = tau_q;
        // Keep v[0] = 1 in A[k, k] until the trailing GEMM finishes.
        a[k + k * m] = F::one();
        a[k + 1 + k * m..m + k * m].copy_from_slice(&v_buf[1..]);
        vx_row[j * row_stride + 2 * j] = F::one();
        for t in 1..v_len {
            vx_row[(j + t) * row_stride + 2 * j] = v_buf[t];
        }

        // 3. Y[j+1..bn, j] = tau_q * (A[k..m, k+1..n]^T * v - Y[j+1..bn, 0..j] * (A[k..m, i..k]^T * v)
        //                            - A[i..k, k+1..n]^T * (X[j..bm, 0..j]^T * v))
        // yu_row[c * row_stride + 2*p]     = Y[c, p]
        // yu_row[c * row_stride + 2*p + 1] = A[i + p, i + c] (right reflector u_p)
        let y_col_off = j * bn;
        for r in 0..=j {
            y_mat[r + y_col_off] = F::zero();
        }
        for p in 0..j {
            t1[p] = F::dot_slices(v_buf, &a[k + (i + p) * m..m + (i + p) * m]);
            t2[p] = F::dot_slices(v_buf, &x_mat[j + p * bm..bm + p * bm]);
            c_pair[2 * p] = -t1[p];
            c_pair[2 * p + 1] = -t2[p];
        }
        let cols_rem = bn - j - 1;
        let parts = tasks((2 * cols_rem * v_len) as u128 * w::<N>(), cols_rem);
        if parts > 1 {
            let a_ro: &[F<N>] = a;
            let v_ro: &[F<N>] = v_buf;
            let yu_ro: &[F<N>] = yu_row;
            let c_ro: &[F<N>] = &c_pair[..2 * j];
            let (_, y_cur_all) = y_mat.split_at_mut(y_col_off);
            let y_cur = &mut y_cur_all[j + 1..bn];
            y_cur
                .par_iter_mut()
                .with_min_len(cols_rem.div_ceil(parts))
                .enumerate()
                .for_each(|(idx, dst)| {
                    let c = j + 1 + idx;
                    let col_base = (i + c) * m;
                    let mut val = F::dot_slices(v_ro, &a_ro[k + col_base..m + col_base]);
                    if !c_ro.is_empty() {
                        let row_off = c * row_stride;
                        val += F::dot_slices(&yu_ro[row_off..row_off + c_ro.len()], c_ro);
                    }
                    *dst = val * tau_q;
                });
            for c in j + 1..bn {
                yu_row[c * row_stride + 2 * j] = y_mat[c + y_col_off];
            }
        } else {
            let c_slice = &c_pair[..2 * j];
            let used_rns = cols_rem >= 24
                && v_len >= 24
                && panel_rns.as_mut().is_some_and(|pr| {
                    pr.matvec_t_sub(
                        j,
                        bm,
                        j + 1,
                        bn,
                        v_buf,
                        &mut y_mat[j + 1 + y_col_off..bn + y_col_off],
                    )
                });
            if used_rns {
                for c in j + 1..bn {
                    let mut val = y_mat[c + y_col_off];
                    if !c_slice.is_empty() {
                        let row_off = c * row_stride;
                        val += F::dot_slices(&yu_row[row_off..row_off + c_slice.len()], c_slice);
                    }
                    let y_val = val * tau_q;
                    y_mat[c + y_col_off] = y_val;
                    yu_row[c * row_stride + 2 * j] = y_val;
                }
            } else {
                for c in j + 1..bn {
                    let col_base = (i + c) * m;
                    let mut val = F::dot_slices(v_buf, &a[k + col_base..m + col_base]);
                    if !c_slice.is_empty() {
                        let row_off = c * row_stride;
                        val += F::dot_slices(&yu_row[row_off..row_off + c_slice.len()], c_slice);
                    }
                    let y_val = val * tau_q;
                    y_mat[c + y_col_off] = y_val;
                    yu_row[c * row_stride + 2 * j] = y_val;
                }
            }
        }

        // 4. Update row k: A[k, k+1..n] -= A[k, i..=k] * Y[j+1..bn, 0..=j]^T + X[j, 0..j] * A[i..k, k+1..n]
        if j == 0 {
            let neg_akk = -a[k + k * m];
            for c in 1..bn {
                let col_base = (i + c) * m;
                a[k + col_base] = neg_akk.mul_add(y_mat[c + y_col_off], a[k + col_base]);
            }
        } else {
            let len = 2 * j + 1;
            for p in 0..j {
                c_pair[2 * p] = -a[k + (i + p) * m];
                c_pair[2 * p + 1] = -x_mat[j + p * bm];
            }
            c_pair[2 * j] = -a[k + k * m];
            let c_slice = &c_pair[..len];
            for c in j + 1..bn {
                let row_off = c * row_stride;
                a[k + (i + c) * m] += F::dot_slices(&yu_row[row_off..row_off + len], c_slice);
            }
        }

        // 5. Right Householder reflector on A[k, k+1..n]
        let u_len = bn - j - 1;
        let u_buf = &mut tmp[..u_len];
        for c in 0..u_len {
            u_buf[c] = a[k + (k + 1 + c) * m];
        }
        let (beta_e, tau_p) = reflector(u_buf);
        e[k] = beta_e;
        right[k] = tau_p;
        // Keep u[0] = 1 in A[k, k+1] until the trailing GEMM finishes.
        a[k + (k + 1) * m] = F::one();
        yu_row[(j + 1) * row_stride + 2 * j + 1] = F::one();
        for c in 1..u_len {
            a[k + (k + 1 + c) * m] = u_buf[c];
            yu_row[(j + 1 + c) * row_stride + 2 * j + 1] = u_buf[c];
        }

        // 6. X[j+1..bm, j] = tau_p * (A[k+1..m, k+1..n] * u - A[k+1..m, i..=k] * (Y[j+1..bn, 0..=j]^T * u)
        //                            - X[j+1..bm, 0..j] * (A[i..k, k+1..n] * u))
        let x_col_off = j * bm;
        for r in 0..=j {
            x_mat[r + x_col_off] = F::zero();
        }
        for p in 0..=j {
            t1[p] = F::dot_slices(u_buf, &y_mat[(j + 1) + p * bn..bn + p * bn]);
        }
        if j > 0 {
            matvec_colmajor_exact(a, m, i, j, k + 1, u_buf, &mut t2[..j], row_tile);
        }
        for p in 0..j {
            c_pair[2 * p] = -t1[p];
            c_pair[2 * p + 1] = -t2[p];
        }
        c_pair[2 * j] = -t1[j];
        let x_corr_len = 2 * j + 1;
        let rows_rem = bm - j - 1;
        let parts = tasks((2 * rows_rem * u_len) as u128 * w::<N>(), rows_rem);
        if parts > 1 {
            let a_ro: &[F<N>] = a;
            let u_ro: &[F<N>] = u_buf;
            let vx_ro: &[F<N>] = vx_row;
            let c_ro: &[F<N>] = &c_pair[..x_corr_len];
            let (_, x_cur_all) = x_mat.split_at_mut(x_col_off);
            let x_cur = &mut x_cur_all[j + 1..bm];
            let chunk = rows_rem.div_ceil(parts).max(8);
            x_cur
                .par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(ci, dst_chunk)| {
                    let r_off = ci * chunk;
                    let mut local_tile = Vec::new();
                    matvec_colmajor_exact(
                        a_ro,
                        m,
                        i + j + 1 + r_off,
                        dst_chunk.len(),
                        k + 1,
                        u_ro,
                        dst_chunk,
                        &mut local_tile,
                    );
                    for (idx, dst) in dst_chunk.iter_mut().enumerate() {
                        let r = j + 1 + r_off + idx;
                        let row_off = r * row_stride;
                        let val = *dst + F::dot_slices(&vx_ro[row_off..row_off + x_corr_len], c_ro);
                        *dst = val * tau_p;
                    }
                });
            for r in j + 1..bm {
                vx_row[r * row_stride + 2 * j + 1] = x_mat[r + x_col_off];
            }
        } else {
            let used_rns = rows_rem >= 24
                && u_len >= 24
                && panel_rns.as_mut().is_some_and(|pr| {
                    pr.matvec_sub(
                        j + 1,
                        bm,
                        j + 1,
                        bn,
                        u_buf,
                        &mut x_mat[j + 1 + x_col_off..bm + x_col_off],
                    )
                });
            if !used_rns {
                matvec_colmajor_exact(
                    a,
                    m,
                    k + 1,
                    rows_rem,
                    k + 1,
                    u_buf,
                    &mut x_mat[j + 1 + x_col_off..bm + x_col_off],
                    row_tile,
                );
            }
            let c_slice = &c_pair[..x_corr_len];
            for r in j + 1..bm {
                let row_off = r * row_stride;
                let val = x_mat[r + x_col_off]
                    + F::dot_slices(&vx_row[row_off..row_off + x_corr_len], c_slice);
                let x_val = val * tau_p;
                x_mat[r + x_col_off] = x_val;
                vx_row[r * row_stride + 2 * j + 1] = x_val;
            }
        }
    }
}

pub(super) fn reduce_bidiagonal<const N: usize>(
    a: &mut [F<N>],
    m: usize,
    n: usize,
    d: &mut [F<N>],
    e: &mut [F<N>],
    left: &mut [F<N>],
    right: &mut [F<N>],
    scratch: &mut [F<N>],
) {
    let mut start_k = 0usize;
    // At intermediate precision small panels spend more time building
    // the two correction products than the direct reflector updates.
    let min_blocked_n = if N <= 4 {
        112
    } else if N <= 8 {
        128
    } else {
        48
    };
    if n >= min_blocked_n {
        let nb_max = if n >= 80 { 24 } else { 16 };
        let mut x_mat = vec![F::zero(); m * nb_max];
        let mut y_mat = vec![F::zero(); n * nb_max];
        let mut vx_row = vec![F::zero(); m * (2 * nb_max)];
        let mut yu_row = vec![F::zero(); n * (2 * nb_max)];
        let mut c_pair = vec![F::zero(); 2 * nb_max];
        let mut u_panel = vec![F::zero(); nb_max * n];
        let mut t1 = vec![F::zero(); nb_max];
        let mut t2 = vec![F::zero(); nb_max];
        let mut row_tile = Vec::with_capacity(8 * n);
        let mut i = 0usize;
        while n - i > nb_max {
            let nb = nb_max;
            let bm = m - i;
            let bn = n - i;
            reduce_bidiagonal_panel(
                a,
                m,
                n,
                i,
                nb,
                d,
                e,
                left,
                right,
                &mut x_mat[..bm * nb],
                &mut y_mat[..bn * nb],
                &mut vx_row[..bm * (2 * nb)],
                &mut yu_row[..bn * (2 * nb)],
                &mut c_pair[..2 * nb],
                scratch,
                &mut t1,
                &mut t2,
                &mut row_tile,
            );
            let tm = bm - nb;
            let tn = bn - nb;
            // Pack A[i..i+nb, i+nb..n] into contiguous nb × tn buffer for GEMM 2.
            for c in 0..tn {
                let src_off = i + (i + nb + c) * m;
                u_panel[c * nb..(c + 1) * nb].copy_from_slice(&a[src_off..src_off + nb]);
            }
            // Trailing update via two Level-3 RNS-BLAS GEMMs:
            //   A22 -= A[i+nb..m, i..i+nb] * Y[nb..bn, 0..nb]^T
            //   A22 -= X[nb..bm, 0..nb] * A[i..i+nb, i+nb..n]
            let (a_left, a_right) = a.split_at_mut((i + nb) * m);
            F::xgemm(
                b'N',
                b'T',
                tm as i32,
                tn as i32,
                nb as i32,
                -F::one(),
                &a_left[(i + nb) + i * m..],
                m as i32,
                &y_mat[nb..bn * nb],
                bn as i32,
                F::one(),
                &mut a_right[i + nb..],
                m as i32,
            );
            F::xgemm(
                b'N',
                b'N',
                tm as i32,
                tn as i32,
                nb as i32,
                -F::one(),
                &x_mat[nb..bm * nb],
                bm as i32,
                &u_panel[..nb * tn],
                nb as i32,
                F::one(),
                &mut a_right[i + nb..],
                m as i32,
            );
            // Restore diagonal and superdiagonal values overwritten by unit 1s during panel.
            for j in 0..nb {
                a[(i + j) + (i + j) * m] = d[i + j];
                a[(i + j) + (i + j + 1) * m] = e[i + j];
            }
            i += nb;
        }
        start_k = i;
    }
    for k in start_k..n {
        let x = &mut scratch[..m - k];
        x.copy_from_slice(&a[k + k * m..(k + 1) * m]);
        let (beta, tau) = reflector(x);
        d[k] = beta;
        left[k] = tau;
        // Column updates are independent; under a solver pool they fill the
        // block-level tail. Order within each column is unchanged.
        let cols = n - k - 1;
        let parts = tasks((2 * cols * (m - k)) as u128 * w::<N>(), cols);
        if parts > 1 {
            let x: &[F<N>] = x;
            let min = cols.div_ceil(parts);
            a[(k + 1) * m..n * m].par_chunks_mut(m).with_min_len(min).for_each(|col| {
                let mut dot = F::dot_slices(x, &col[k..m]);
                dot *= tau;
                let ndot = -dot;
                for i in k..m {
                    col[i] = x[i - k].mul_add(ndot, col[i]);
                }
            });
        } else {
            for j in k + 1..n {
                let mut dot = F::dot_slices(x, &a[k + j * m..m + j * m]);
                dot *= tau;
                let ndot = -dot;
                for i in k..m {
                    a[i + j * m] = x[i - k].mul_add(ndot, a[i + j * m]);
                }
            }
        }
        a[k + k * m] = beta;
        for i in k + 1..m {
            a[i + k * m] = x[i - k];
        }
        if k + 1 < n {
            // Row dots need a second buffer; scratch is sized 2*m so x
            // occupies the first half and the row-dot results the second.
            let (xs, ndots) = scratch.split_at_mut(m);
            let x = &mut xs[..n - k - 1];
            for j in k + 1..n {
                x[j - k - 1] = a[k + j * m];
            }
            let (beta, tau) = reflector(x);
            e[k] = beta;
            right[k] = tau;
            let rows = m - k - 1;
            let parts = tasks((2 * rows * (n - k - 1)) as u128 * w::<N>(), rows.min(n - k - 1));
            if parts > 1 {
                let x: &[F<N>] = x;
                // Phase 1: per-row dots (shared reads) into ndots.
                let a_ro: &[F<N>] = a;
                ndots[..rows]
                    .par_iter_mut()
                    .with_min_len(rows.div_ceil(parts))
                    .enumerate()
                    .for_each(|(t, nd)| {
                        let i = k + 1 + t;
                        let mut dot =
                            F::dot_fma((k + 1..n).map(|j| (&a_ro[i + j * m], &x[j - k - 1])));
                        dot *= tau;
                        *nd = -dot;
                    });
                // Phase 2: independent column updates.
                a[(k + 1) * m..n * m]
                    .par_chunks_mut(m)
                    .with_min_len((n - k - 1).div_ceil(parts))
                    .enumerate()
                    .for_each(|(t, col)| {
                        let xj = x[t];
                        for i in k + 1..m {
                            col[i] = xj.mul_add(ndots[i - k - 1], col[i]);
                        }
                    });
            } else {
                let ndots = &mut ndots[..rows];
                if rows >= 8 && x.len() >= 16 {
                    crate::algebra::scratch::with_scratch(|tile: &mut Vec<F<N>>| {
                        matvec_colmajor_exact(a, m, k + 1, rows, k + 1, x, ndots, tile);
                    });
                    let ntau = -tau;
                    for ndot in ndots.iter_mut() {
                        *ndot *= ntau;
                    }
                } else {
                    for (t, ndot) in ndots.iter_mut().enumerate() {
                        let i = k + 1 + t;
                        *ndot = -tau * F::dot_fma((k + 1..n).map(|j| (&a[i + j * m], &x[j - k - 1])));
                    }
                }
                for j in k + 1..n {
                    let xj = x[j - k - 1];
                    let col = &mut a[j * m..(j + 1) * m];
                    for (t, &ndot) in ndots.iter().enumerate() {
                        let i = k + 1 + t;
                        col[i] = xj.mul_add(ndot, col[i]);
                    }
                }
            }
            a[k + (k + 1) * m] = beta;
            for j in k + 2..n {
                a[k + j * m] = x[j - k - 1];
            }
        }
    }
}
fn demmel_kahan<const N: usize>(
    d: &mut [F<N>],
    e: &mut [F<N>],
    lo: usize,
    hi: usize,
    log: &mut RotationLog<N>,
) {
    let (mut c, mut oldc, mut olds) = (F::one(), F::one(), F::zero());
    for i in lo..hi {
        let (nc, s, r) = givens(d[i] * c, e[i]);
        c = nc;
        log.push(true, i, c, s);
        if i > lo {
            e[i - 1] = olds * r;
        }
        let (nc, ns, r) = givens(oldc * r, d[i + 1] * s);
        oldc = nc;
        olds = ns;
        d[i] = r;
        log.push(false, i, oldc, olds);
    }
    let h = d[hi] * c;
    e[hi - 1] = h * olds;
    d[hi] = h * oldc;
}
fn shifted_qr<const N: usize>(
    d: &mut [F<N>],
    e: &mut [F<N>],
    lo: usize,
    hi: usize,
    shift: F<N>,
    shift_ratio: F<N>,
    log: &mut RotationLog<N>,
) {
    let (c, s, _) = givens(d[lo] - shift * shift_ratio, e[lo]);
    log.push(true, lo, c, s);
    let mut di = d[lo] * c + e[lo] * s;
    let mut ei1 = -d[lo] * s + e[lo] * c;
    let mut di1 = d[lo + 1] * c;
    let mut bulge = d[lo + 1] * s;
    for i in lo..hi - 1 {
        let (c, s, _) = givens(di, bulge);
        log.push(false, i, c, s);
        d[i] = c * di + s * bulge;
        let ei = c * ei1 + s * di1;
        di1 = -s * ei1 + c * di1;
        ei1 = e[i + 1] * c;
        bulge = s * e[i + 1];
        let (c, s, _) = givens(ei, bulge);
        log.push(true, i + 1, c, s);
        e[i] = ei * c + bulge * s;
        di = di1 * c + ei1 * s;
        ei1 = -di1 * s + ei1 * c;
        bulge = d[i + 2] * s;
        di1 = d[i + 2] * c;
    }
    let (c, s, _) = givens(di, bulge);
    log.push(false, hi - 1, c, s);
    d[hi - 1] = c * di + s * bulge;
    e[hi - 1] = c * ei1 + s * di1;
    d[hi] = -s * ei1 + c * di1;
}
// LAWN 3 Lemma 1 recurrences. Deflate off-diagonals relative to the estimated
// smallest singular value, never by an absolute cutoff on diagonal values.
pub(super) fn estimate_smallest<const N: usize>(
    d: &[F<N>],
    e: &mut [F<N>],
    lo: usize,
    hi: usize,
    tol: F<N>,
) -> F<N> {
    let mut mu = d[lo].abs();
    let mut b1 = mu;
    for j in lo..hi {
        let denominator = mu + e[j].abs();
        mu = if denominator == F::zero() {
            F::zero()
        } else {
            d[j + 1].abs() * (mu / denominator)
        };
        if e[j].abs() < tol * mu {
            e[j] = F::zero();
        }
        if mu < b1 {
            b1 = mu;
        }
    }
    let mut lambda = d[hi].abs();
    let mut binf = lambda;
    for j in (lo..hi).rev() {
        let denominator = lambda + e[j].abs();
        lambda = if denominator == F::zero() {
            F::zero()
        } else {
            d[j].abs() * (lambda / denominator)
        };
        if e[j].abs() < tol * lambda {
            e[j] = F::zero();
        }
        if lambda < binf {
            binf = lambda;
        }
    }
    if binf < b1 {
        binf
    } else {
        b1
    }
}
// Smaller singular value of a 2x2 upper bidiagonal. Scaling and the product
// formula avoid squaring a tiny singular value when constructing the shift.
pub(super) fn small_shift<const N: usize>(d1: F<N>, d2: F<N>, e: F<N>) -> F<N> {
    let mut h = d1.abs();
    if d2.abs() > h {
        h = d2.abs();
    }
    if e.abs() > h {
        h = e.abs();
    }
    if h == F::zero() {
        return h;
    }
    let a = d1 / h;
    let b = d2 / h;
    let c = e / h;
    let aa = a * a;
    let bb = b * b;
    let cc = c * c;
    let discriminant = hypot(
        (a + b) * (a - b),
        c * hypot(<F<N> as num_traits::FloatConst>::SQRT_2() * hypot(a, b), c),
    );
    let largest = ((aa + bb + cc + discriminant) / num::<N>(2)).sqrt();
    if d1.abs() < d2.abs() {
        (d1.abs() / largest) * (d2.abs() / h)
    } else {
        (d2.abs() / largest) * (d1.abs() / h)
    }
}
fn bidiagonal_svd<const N: usize>(
    d: &mut [F<N>],
    e: &mut [F<N>],
    n: usize,
    log: &mut RotationLog<N>,
) -> Result<(), i32> {
    if n < 2 {
        return Ok(());
    }
    // Upstream GenericLinearAlgebra `__svd!` default tol = 100*eps(T); LAPACK
    // dbdsqr TOLMUL is also 100 at every MPFR precision >= 128 bits.
    let epsilon = F::epsilon();
    let sqrt_epsilon = epsilon.sqrt();
    let tol = epsilon * num::<N>(100);
    let mut hi = n - 1;
    // Unlike upstream's unbounded controller, exhaustion is an explicit error.
    for _ in 0..(64 + 128 * N) * n {
        while hi > 0 && e[hi - 1] == F::zero() {
            hi -= 1;
        }
        if hi == 0 {
            return Ok(());
        }
        let mut lo = hi - 1;
        while lo > 0 && e[lo - 1] != F::zero() {
            lo -= 1;
        }
        if d[lo..=hi].iter().any(|&x| x == F::zero()) {
            demmel_kahan(d, e, lo, hi, log);
            continue;
        }
        let smallest = estimate_smallest(d, e, lo, hi, tol);
        let threshold = tol * smallest;
        let mut split = false;
        for x in &mut e[lo..hi] {
            if x.abs() <= threshold {
                *x = F::zero();
                split = true;
            }
        }
        if split {
            continue;
        }
        let mut largest = F::zero();
        for x in d[lo..=hi].iter().chain(e[lo..hi].iter()) {
            if x.abs() > largest {
                largest = x.abs();
            }
        }
        // Upstream `__svd!` shift guard at its default tolerance:
        // fudge * tol * sigma^- <= eps * sigma^+.
        if num::<N>(hi - lo + 1) * tol * smallest <= epsilon * largest {
            demmel_kahan(d, e, lo, hi, log);
        } else {
            let shift = small_shift(d[hi - 1], d[hi], e[hi - 1]);
            let shift_ratio = shift / d[lo];
            if shift_ratio.abs() < sqrt_epsilon {
                demmel_kahan(d, e, lo, hi, log);
            } else {
                shifted_qr(d, e, lo, hi, shift, shift_ratio, log);
            }
        }
        if d.iter().chain(e.iter()).any(|x| !x.is_finite()) {
            return Err(1);
        }
    }
    Err(1)
}
/// Reused buffers of [`inverse_vectors`] and the dqds/inverse-iteration SVD.
#[derive(Default)]
pub(super) struct InvitWork<const N: usize> {
    off: Vec<F<N>>,
    order: Vec<usize>,
    xs: Vec<F<N>>,
    used: Vec<F<N>>,
    groups: Vec<usize>,
    seeds: Vec<u64>,
    block: Vec<F<N>>,
    gram: Vec<F<N>>,
    prod: Vec<F<N>>,
    /// Chains left to `dstein`'s order, and one chain's local windows.
    redo: Vec<(usize, usize)>,
    local: Vec<usize>,
}

/// One vector's pivoted LU of the shifted tridiagonal, per thread.
#[derive(Default)]
struct InvitRows<const N: usize> {
    dd: Vec<F<N>>,
    du: Vec<F<N>>,
    du2: Vec<F<N>>,
    dl: Vec<F<N>>,
    swap: Vec<bool>,
}

/// Right singular vectors by [`normal_vectors`] when the values lie within
/// a factor two, else by [`inverse_vectors`].
fn singular_vectors<const N: usize>(
    d: &[F<N>],
    e: &[F<N>],
    s: &[F<N>],
    n: usize,
    v: &mut [F<N>],
    ws: &mut InvitWork<N>,
) -> bool {
    normal_vectors(d, e, s, n, v, ws) || inverse_vectors(d, e, s, n, v, ws)
}

#[derive(Default)]
struct SvdScratch<const N: usize> {
    d0: Vec<F<N>>,
    e0: Vec<F<N>>,
    qd: Vec<F<N>>,
    invit: InvitWork<N>,
}

/// Right singular vectors of the upper bidiagonal `(d, e)` (taken before the
/// QR iteration) for the singular values `|s[p]|`, written to column `p` of
/// `v` (`n`×`n`, column-major). They are the odd-position halves of the
/// eigenvectors of the Golub–Kahan tridiagonal `T` of order `2n` (zero
/// diagonal, off-diagonal `d1, e1, d2, …, dn`): `T x = σx` for
/// `x = (v1, u1, v2, u2, …)/√2`. Inverse iteration follows LAPACK `dstein`:
/// one pivoted LU of `T − σI` per value (tiny pivots raised to `eps·‖T‖`), a
/// fixed pseudo-random start, and one more solve after the growth test
/// passes. Vectors whose shifts lie within `1e-3·‖T‖` of each other (a
/// window) need explicit orthogonalization. `dstein` orthogonalizes against
/// the whole chain of values linked by such gaps; vectors further apart than
/// `1e-3·‖T‖` are already orthogonal to `O(eps·‖T‖/gap)`, the bound it
/// accepts between chains, so the window keeps that bound with less work.
/// Each vector is first computed by itself (split over idle workers, the
/// same bits on every route) and the windows are then orthogonalized
/// together ([`orthogonalize_windows`]: two matrix products
/// per chain instead of a Gram–Schmidt pass after every solve, which costs
/// O(n³) when a clustered spectrum puts most values in one window). If a
/// window is too far from orthonormal for that (values within roundoff of
/// each other), the vectors are recomputed in `dstein`'s order, with
/// Gram–Schmidt against the window's earlier vectors after each solve. Each
/// vector costs O(n) work instead of replaying O(n²) rotations over n rows.
/// Returns false, with `v` unspecified, when a value is zero or a vector does
/// not converge, for the replay fallback.
pub(super) fn inverse_vectors<const N: usize>(
    d: &[F<N>],
    e: &[F<N>],
    s: &[F<N>],
    n: usize,
    v: &mut [F<N>],
    ws: &mut InvitWork<N>,
) -> bool {
    let m = 2 * n;
    if n < 2 || s.iter().any(|x| *x == F::zero() || !x.is_finite()) {
        return false;
    }
    let InvitWork { off, order, xs, used, groups, seeds, block, gram, prod, redo, local } = ws;
    // The zero diagonal of T, then its off-diagonal.
    off.clear();
    off.resize(m, F::zero());
    for i in 0..n {
        off.push(d[i]);
        if i + 1 < n {
            off.push(e[i]);
        }
    }
    let sub = &off[m..];
    let mut tnorm = F::zero();
    for k in 0..m {
        let below = if k > 0 { sub[k - 1].abs() } else { F::zero() };
        let above = if k + 1 < m { sub[k].abs() } else { F::zero() };
        if below + above > tnorm {
            tnorm = below + above;
        }
    }
    if tnorm == F::zero() || !tnorm.is_finite() {
        return false;
    }
    let eps = F::epsilon();
    // A vector's error is about eps·‖T‖/gap, the QR replay's eps·σ/gap: keep
    // the replay where that loses more than a quarter of the digits.
    let floor = eps.sqrt().sqrt() * tnorm;
    if s.iter().any(|x| x.abs() < floor) {
        return false;
    }
    let ortol = tnorm / num::<N>(1000);
    order.clear();
    order.extend(0..n);
    order.sort_unstable_by(|&a, &b| {
        s[a].abs()
            .partial_cmp(&s[b].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    used.clear();
    groups.clear();
    let (mut group, mut prev) = (0usize, F::zero());
    for (j, &p) in order.iter().enumerate() {
        let mut shift = s[p].abs();
        if j > 0 {
            let pertol = eps * num::<N>(10) * shift;
            if shift - prev < pertol {
                shift = prev + pertol;
            }
        }
        prev = shift;
        used.push(shift);
        while shift - used[group] > ortol {
            group += 1;
        }
        groups.push(group);
    }
    start_seeds(seeds, n, m);
    let sweep = Sweep {
        len: m,
        tri: off,
        tiny: eps * tnorm,
        least: eps,
        gain: num::<N>(m) * tnorm,
        crit: (<F<N> as num_traits::FromPrimitive>::from_f64(0.1).unwrap() / num::<N>(m)).sqrt(),
    };
    // V's column is the odd-position half of the unit vector, renormalized.
    let finish = |x: &[F<N>], column: &mut [F<N>]| {
        for (i, c) in column.iter_mut().enumerate() {
            *c = x[2 * i];
        }
        let half = norm(column);
        if half == F::zero() || !half.is_finite() {
            return false;
        }
        let inv = half.recip();
        for c in column.iter_mut() {
            *c *= inv;
        }
        true
    };
    sweep.vectors(used, groups, seeds, order, xs, v, n, &finish, [block, gram, prod], redo, local)
}

/// One inverse-iteration sweep (the `dstein` steps of [`inverse_vectors`])
/// over the symmetric tridiagonal of order `len` with diagonal `tri[..len]`
/// and off-diagonal `tri[len..]`.
struct Sweep<'a, const N: usize> {
    len: usize,
    tri: &'a [F<N>],
    /// Pivots below `tiny` are raised to it.
    tiny: F<N>,
    /// Each solve starts from `x·gain·max(|u_last|, least)/‖x‖₁`.
    least: F<N>,
    gain: F<N>,
    /// Growth test on the solution's largest entry.
    crit: F<N>,
}

impl<const N: usize> Sweep<'_, N> {
    /// Unit vector `x` for `shift`, its largest entry positive, from the
    /// pseudo-random start drawn after `seed`, with Gram–Schmidt against the
    /// rows of `window` after each solve; false when it leaves the finite
    /// range or does not converge.
    fn vector(
        &self,
        shift: F<N>,
        mut seed: u64,
        window: &[F<N>],
        x: &mut [F<N>],
        r: &mut InvitRows<N>,
    ) -> bool {
        const MAXITS: usize = 5;
        const EXTRA: usize = 1;
        let len = self.len;
        let (diag, sub) = self.tri.split_at(len);
        let InvitRows { dd, du, du2, dl, swap } = r;
        if dd.len() != len {
            for buffer in [&mut *dd, &mut *du, &mut *du2, &mut *dl] {
                buffer.clear();
                buffer.resize(len, F::zero());
            }
            swap.clear();
            swap.resize(len, false);
        }
        // T − shift·I = P·L·U, U with two superdiagonals (LAPACK dgttrf).
        for (x, &a) in dd.iter_mut().zip(diag) {
            *x = a - shift;
        }
        du2.fill(F::zero());
        du[..len - 1].copy_from_slice(sub);
        dl[..len - 1].copy_from_slice(sub);
        for i in 0..len - 1 {
            if dd[i].abs() >= dl[i].abs() {
                swap[i] = false;
                if dd[i] != F::zero() {
                    let fact = dl[i] / dd[i];
                    dl[i] = fact;
                    dd[i + 1] -= fact * du[i];
                }
            } else {
                swap[i] = true;
                let fact = dd[i] / dl[i];
                dd[i] = dl[i];
                dl[i] = fact;
                let temp = du[i];
                du[i] = dd[i + 1];
                dd[i + 1] = temp - fact * dd[i + 1];
                if i + 2 < len {
                    du2[i] = du[i + 1];
                    du[i + 1] = -fact * du[i + 1];
                }
            }
        }
        let tiny = self.tiny;
        for x in dd.iter_mut() {
            if x.abs() < tiny {
                *x = if *x < F::zero() { -tiny } else { tiny };
            }
        }
        let last = dd[len - 1].abs();
        for xi in x.iter_mut() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = (seed >> 11) as f64 / (1u64 << 53) as f64;
            *xi = <F<N> as num_traits::FromPrimitive>::from_f64(2.0 * unit - 1.0).unwrap();
        }
        let mut passed = 0;
        for _ in 0..MAXITS {
            let mut l1 = F::zero();
            for xi in x.iter() {
                l1 += xi.abs();
            }
            if l1 == F::zero() || !l1.is_finite() {
                return false;
            }
            let grow = if last > self.least { last } else { self.least };
            let scale = self.gain * grow / l1;
            for xi in x.iter_mut() {
                *xi *= scale;
            }
            for i in 0..len - 1 {
                if swap[i] {
                    let temp = x[i];
                    x[i] = x[i + 1];
                    x[i + 1] = temp - dl[i] * x[i];
                } else {
                    x[i + 1] -= dl[i] * x[i];
                }
            }
            x[len - 1] /= dd[len - 1];
            x[len - 2] = (x[len - 2] - du[len - 2] * x[len - 1]) / dd[len - 2];
            for i in (0..len - 2).rev() {
                x[i] = (x[i] - du[i] * x[i + 1] - du2[i] * x[i + 2]) / dd[i];
            }
            for y in window.chunks_exact(len) {
                let ndot = -F::dot_slices(x, y);
                for (xi, &yi) in x.iter_mut().zip(y) {
                    *xi = yi.mul_add(ndot, *xi);
                }
            }
            let mut big = F::zero();
            for xi in x.iter() {
                if !xi.is_finite() {
                    return false;
                }
                if xi.abs() > big {
                    big = xi.abs();
                }
            }
            if big < self.crit {
                continue;
            }
            passed += 1;
            if passed > EXTRA {
                return signed_unit(x);
            }
        }
        false
    }

    /// Every vector by itself, then each chain's windows orthogonalized
    /// together ([`orthogonalize_windows`]). A chain too far from orthonormal
    /// for that is recomputed in `dstein`'s order, Gram–Schmidt inside the
    /// iteration. No window spans two chains, so those vectors are the ones a
    /// whole `dstein`-order pass computes.
    #[allow(clippy::too_many_arguments)]
    fn vectors(
        &self,
        shifts: &[F<N>],
        groups: &[usize],
        seeds: &[u64],
        order: &[usize],
        xs: &mut Vec<F<N>>,
        v: &mut [F<N>],
        n: usize,
        finish: &(dyn Fn(&[F<N>], &mut [F<N>]) -> bool + Sync),
        [block, gram, prod]: [&mut Vec<F<N>>; 3],
        redo: &mut Vec<(usize, usize)>,
        local: &mut Vec<usize>,
    ) -> bool {
        if !self.run(shifts, groups, seeds, order, false, xs, v, n, finish) {
            return false;
        }
        orthogonalize_windows(v, n, order, groups, block, gram, prod, redo);
        redo.iter().all(|&(a, b)| {
            local.clear();
            local.extend(groups[a..b].iter().map(|g| g - a));
            self.run(&shifts[a..b], local, &seeds[a..b], &order[a..b], true, xs, v, n, finish)
        })
    }

    /// Vector `j` of `order` (shift `shifts[j]`, start `seeds[j]`), written
    /// by `finish(x, column)` to column `order[j]` of the `n`-row `v`. With
    /// `inline`, the vectors run in order into the rows of `xs`, each solve
    /// followed by Gram–Schmidt against rows `groups[j]..j`. Otherwise every
    /// vector runs by itself: as board items in a cone lane, as pool tasks,
    /// or serially, the same bits on every route.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        shifts: &[F<N>],
        groups: &[usize],
        seeds: &[u64],
        order: &[usize],
        inline: bool,
        xs: &mut Vec<F<N>>,
        v: &mut [F<N>],
        n: usize,
        finish: &(dyn Fn(&[F<N>], &mut [F<N>]) -> bool + Sync),
    ) -> bool {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (len, count) = (self.len, order.len());
        if inline {
            xs.clear();
            xs.resize(count * len, F::zero());
            return crate::algebra::scratch::with_scratch(|r: &mut InvitRows<N>| {
                (0..count).all(|j| {
                    let (done, rest) = xs.split_at_mut(j * len);
                    let x = &mut rest[..len];
                    let p = order[j];
                    self.vector(shifts[j], seeds[j], &done[groups[j] * len..], x, r)
                        && finish(x, &mut v[p * n..(p + 1) * n])
                })
            });
        }
        // About 40 multiply-adds per entry: the LU and two or three solves.
        let offer =
            sdpx_arithmetic::inner_parallel::active() || rayon::current_thread_index().is_some();
        let parts = tasks_if(offer, (40 * len * count) as u128 * w::<N>(), count);
        let size = count.div_ceil(parts);
        struct Columns<T>(*mut T);
        // SAFETY: vector `j` writes only column `order[j]` of `v`.
        unsafe impl<T: Send> Sync for Columns<T> {}
        let columns = Columns(v.as_mut_ptr());
        let failed = AtomicBool::new(false);
        let item = |i: usize| {
            let columns = &columns;
            crate::algebra::scratch::with_scratch(|(r, x): &mut (InvitRows<N>, Vec<F<N>>)| {
                x.resize(len, F::zero());
                for j in i * size..((i + 1) * size).min(count) {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    // SAFETY: column `order[j]` belongs to vector `j` alone.
                    let column =
                        unsafe { std::slice::from_raw_parts_mut(columns.0.add(order[j] * n), n) };
                    if !self.vector(shifts[j], seeds[j], &[], &mut x[..len], r) || !finish(&x[..len], column) {
                        failed.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            })
        };
        let items = count.div_ceil(size);
        if parts > 1 && sdpx_arithmetic::inner_parallel::board::offered() {
            sdpx_arithmetic::inner_parallel::board::run(items, &item);
        } else if parts > 1 {
            (0..items).into_par_iter().for_each(item);
        } else {
            item(0);
        }
        !failed.into_inner()
    }
}

/// The generator state before each of `count` vectors of `len` draws, as
/// one stream.
fn start_seeds(seeds: &mut Vec<u64>, count: usize, len: usize) {
    seeds.clear();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..count {
        seeds.push(seed);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
        }
    }
}

/// Scales `x` to unit length with its largest entry positive; false when
/// its norm is zero or not finite.
fn signed_unit<const N: usize>(x: &mut [F<N>]) -> bool {
    let total = norm(x);
    if total == F::zero() || !total.is_finite() {
        return false;
    }
    let mut jmax = 0;
    for (i, xi) in x.iter().enumerate() {
        if xi.abs() > x[jmax].abs() {
            jmax = i;
        }
    }
    let inv = if x[jmax] < F::zero() { -total.recip() } else { total.recip() };
    for xi in x.iter_mut() {
        *xi *= inv;
    }
    true
}

/// Orthonormalizes the unit columns `v[order[j]]` within each window: the
/// pairs of sorted values `q < j` with `q ≥ groups[j]`, the pairs the
/// iteration's Gram–Schmidt would join. For each chain of linked values,
/// `E = VᵀV − I` on its window pairs and diagonal (zero elsewhere) gives
/// `V ← V (I − E/2)`, which leaves those entries `O(‖E‖²)` and every other
/// pair as it was; the two products are exact residue GEMMs at larger
/// sizes. Independent inverse-iteration vectors in a window differ from
/// the eigenvectors by `O(eps·‖T‖/gap)`, so one step usually suffices; it is
/// repeated while `(k·max|E|)² > eps` for a chain of `k`. Each step squares
/// `k·max|E|`, so twelve steps converge from below 1/2 at every width up to
/// 4096 bits. A chain with `k·max|E| ≥ 1/2` (values too close for
/// independent vectors), or one that does not converge, keeps its columns
/// and is pushed to `redo`.
#[allow(clippy::too_many_arguments)]
fn orthogonalize_windows<const N: usize>(
    v: &mut [F<N>],
    n: usize,
    order: &[usize],
    groups: &[usize],
    block: &mut Vec<F<N>>,
    gram: &mut Vec<F<N>>,
    prod: &mut Vec<F<N>>,
    redo: &mut Vec<(usize, usize)>,
) {
    redo.clear();
    let eps = F::<N>::epsilon();
    let half = F::<N>::one() / num::<N>(2);
    let mut a = 0;
    while a < order.len() {
        let mut b = a + 1;
        while b < order.len() && groups[b] < b {
            b += 1;
        }
        let k = b - a;
        if k > 1 {
            block.clear();
            for &p in &order[a..b] {
                block.extend_from_slice(&v[p * n..(p + 1) * n]);
            }
            gram.clear();
            gram.resize(k * k, F::zero());
            prod.clear();
            prod.resize(n * k, F::zero());
            let (ki, ni) = (k as i32, n as i32);
            let mut converged = false;
            for _ in 0..12 {
                <F<N> as XgemmScalar>::xgemm(b'T', b'N', ki, ki, ni, F::one(), block, ni, block, ni, F::zero(), gram, ki);
                let mut big = F::<N>::zero();
                for u in 0..k {
                    for t in 0..k {
                        let x = &mut gram[t + u * k];
                        let (q, j) = if t < u { (a + t, a + u) } else { (a + u, a + t) };
                        if t == u {
                            *x -= F::one();
                        } else if q < groups[j] {
                            *x = F::zero();
                        }
                        if x.abs() > big {
                            big = x.abs();
                        }
                    }
                }
                let spread = big * num::<N>(k);
                if !(spread < half) {
                    break;
                }
                if big == F::zero() {
                    converged = true;
                    break;
                }
                <F<N> as XgemmScalar>::xgemm(b'N', b'N', ni, ki, ki, F::one(), block, ni, gram, ki, F::zero(), prod, ni);
                for (x, &y) in block.iter_mut().zip(prod.iter()) {
                    *x = y.mul_add(-half, *x);
                }
                if spread * spread <= eps {
                    converged = true;
                    break;
                }
            }
            if !converged {
                redo.push((a, b));
            } else {
                for (t, &p) in order[a..b].iter().enumerate() {
                    v[p * n..(p + 1) * n].copy_from_slice(&block[t * n..(t + 1) * n]);
                }
            }
        }
        a = b;
    }
}

/// Right singular vectors of the upper bidiagonal `(d, e)` whose values lie
/// within a factor two (`σmin ≥ σmax/2`), as eigenvectors of the shifted
/// normal tridiagonal `F = BᵀB − c²I` (`c` the mid value) of order `n`.
/// Same inverse iteration as [`inverse_vectors`] (pivoted LU, growth test,
/// one extra solve, windows of `1e-3·σmax²` orthogonalized together or else
/// by Gram–Schmidt), with the growth test taken on `F/‖F‖`. Clustering and
/// pivot floors retain the unshifted scale: the input singular values do not
/// gain absolute accuracy when shifted.
/// Within the factor two, forming `BᵀB` keeps the vectors'
/// error at the bidiagonalization's backward error over the gap, as for the
/// Golub–Kahan form.
fn normal_vectors<const N: usize>(
    d: &[F<N>],
    e: &[F<N>],
    s: &[F<N>],
    n: usize,
    v: &mut [F<N>],
    ws: &mut InvitWork<N>,
) -> bool {
    if n < 2 || s.iter().any(|x| *x == F::zero() || !x.is_finite()) {
        return false;
    }
    let (mut lo, mut hi) = (s[0].abs(), s[0].abs());
    for x in s {
        if x.abs() < lo {
            lo = x.abs();
        }
        if x.abs() > hi {
            hi = x.abs();
        }
    }
    if lo * num::<N>(2) < hi {
        return false;
    }
    let c = (lo + hi) / num::<N>(2);
    let InvitWork { off, order, xs, used, groups, seeds, block, gram, prod, redo, local } = ws;
    // off[0..n] the diagonal of F, off[n..2n-1] its off-diagonal.
    off.clear();
    for i in 0..n {
        let below = if i > 0 { e[i - 1] * e[i - 1] } else { F::zero() };
        off.push((d[i].abs() - c) * (d[i].abs() + c) + below);
    }
    for i in 0..n - 1 {
        off.push(d[i] * e[i]);
    }
    let (diag, sub) = off.split_at(n);
    let mut fnorm = F::zero();
    for k in 0..n {
        let below = if k > 0 { sub[k - 1].abs() } else { F::zero() };
        let above = if k + 1 < n { sub[k].abs() } else { F::zero() };
        if diag[k].abs() + below + above > fnorm {
            fnorm = diag[k].abs() + below + above;
        }
    }
    if !fnorm.is_finite() {
        return false;
    }
    if fnorm == F::zero() {
        // BᵀB = c²I exactly: every orthonormal basis is a set of vectors.
        identity(v, n);
        return true;
    }
    let eps = F::epsilon();
    // The singular values supplied by dqds have absolute uncertainty on
    // the scale of B^T B, not of the shifted F. Near a central PSD point,
    // F can be at roundoff scale. Using its norm here separates numerically
    // indistinguishable eigenvalues and returns nonorthogonal vectors.
    let original_norm = hi * hi;
    let ortol = original_norm / num::<N>(1000);
    let tiny = eps * original_norm;
    let pertol = eps * num::<N>(10) * original_norm;
    let crit = (<F<N> as num_traits::FromPrimitive>::from_f64(0.1).unwrap() / num::<N>(n)).sqrt();
    order.clear();
    order.extend(0..n);
    order.sort_unstable_by(|&a, &b| {
        s[a].abs()
            .partial_cmp(&s[b].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    used.clear();
    groups.clear();
    let (mut group, mut prev) = (0usize, F::zero());
    for (j, &p) in order.iter().enumerate() {
        let mut shift = (s[p].abs() - c) * (s[p].abs() + c);
        if j > 0 && shift - prev < pertol {
            shift = prev + pertol;
        }
        prev = shift;
        used.push(shift);
        while shift - used[group] > ortol {
            group += 1;
        }
        groups.push(group);
    }
    start_seeds(seeds, n, n);
    // dstein's growth test on F/‖F‖: ‖F‖ is far below one when the values
    // nearly coincide.
    let sweep = Sweep { len: n, tri: off, tiny, least: tiny, gain: num::<N>(n), crit };
    let finish = |x: &[F<N>], column: &mut [F<N>]| {
        column.copy_from_slice(x);
        true
    };
    // As in `inverse_vectors`.
    sweep.vectors(used, groups, seeds, order, xs, v, n, &finish, [block, gram, prod], redo, local)
}

/// Build upper-triangular `T` (`nb × nb`, column-major) for the forward WY
/// representation `H_0 ... H_{nb-1} = I - V * T * V^T` from lower unit-trapezoidal
/// `V` (`len × nb`, column-major) and reflector scalars `taus[..nb]`.
fn build_wy_t<const N: usize>(v: &[F<N>], len: usize, nb: usize, taus: &[F<N>], t_mat: &mut [F<N>]) {
    // Upper-triangular T (nb × nb) for H_0 ... H_{nb-1} = I - V * T * V^T built
    // backward so column slices T[j+1..=r, r] are unit-stride for IFMA dot_slices,
    // and V^T * V upper triangle is computed via Level-3 RNS-BLAS Gram when profitable.
    t_mat[..nb * nb].fill(F::zero());
    let tri = nb * (nb + 1) / 2;
    crate::algebra::scratch::with_scratch(|(g_upper, z): &mut (Vec<F<N>>, Vec<F<N>>)| {
        if g_upper.len() < tri {
            g_upper.resize(tri, F::zero());
        }
        if z.len() < nb {
            z.resize(nb, F::zero());
        }
        let used_rns = F::xgemm_upper_exact(
            b'T',
            b'N',
            nb,
            nb,
            len,
            &v[..len * nb],
            len,
            &v[..len * nb],
            len,
            &mut g_upper[..tri],
            None,
            None,
        );
        for j in (0..nb).rev() {
            let tau = taus[j];
            t_mat[j + j * nb] = tau;
            if tau != F::zero() && j + 1 < nb {
                if used_rns {
                    for s in (j + 1)..nb {
                        z[s] = -tau * g_upper[s * (s + 1) / 2 + j];
                    }
                } else {
                    for s in (j + 1)..nb {
                        let dot = v[j * len + s]
                            + F::dot_slices(
                                &v[j * len + s + 1..(j + 1) * len],
                                &v[s * len + s + 1..(s + 1) * len],
                            );
                        z[s] = -tau * dot;
                    }
                }
                for r in (j + 1)..nb {
                    t_mat[j + r * nb] =
                        F::dot_slices(&z[j + 1..=r], &t_mat[r * nb + j + 1..r * nb + r + 1]);
                }
            }
        }
    });
}

// The output columns are independent. Traverse the entire short chain in
// one task per column group, keeping the original dot and FMA order. The
// first nonzero entry of a reflector is the implicit one before its tail.
fn reflector_chain<'a, const N: usize>(
    dst: &mut [F<N>],
    rows: usize,
    cols: usize,
    taus: &[F<N>],
    tail: impl Fn(usize) -> &'a [F<N>] + Sync,
) {
    if cols == 0 || taus.is_empty() {
        return;
    }
    let update = |column: &mut [F<N>]| {
        for (i, &tau) in taus.iter().enumerate().rev() {
            let v = tail(i);
            let (first, rest) = column[rows - 1 - v.len()..].split_first_mut().unwrap();
            let change = -((F::dot_slices(v, rest) + *first) * tau);
            *first += change;
            for (ci, &vi) in rest.iter_mut().zip(v) {
                *ci = vi.mul_add(change, *ci);
            }
        }
    };
    let work = cols as u128 * taus.len() as u128 * (tail(0).len() + 1) as u128 * w::<N>();
    let parts = tasks(work, cols);
    let dst = &mut dst[..rows * cols];
    if parts > 1 {
        dst.par_chunks_mut(rows)
            .with_min_len(cols.div_ceil(parts))
            .for_each(update);
    } else {
        dst.chunks_mut(rows).for_each(update);
    }
}

// Packed Householder reconstruction, applied backwards as in SDPX's upstream
// reflector routines. Initial identity columns also supply all null vectors.
pub(super) fn apply_reflectors<const N: usize>(
    a: &[F<N>],
    m: usize,
    n: usize,
    left: &[F<N>],
    right: &[F<N>],
    u: &mut [F<N>],
    uc: usize,
    v: &mut [F<N>],
) {
    const WY_NB: usize = 64;
    let wy_min_n = if N <= 4 { 80 } else { 48 };
    let wy_left = uc >= 24 && m >= wy_min_n && n > 16;
    let tail_start = if wy_left { n.saturating_sub(12) } else { 0 };
    if uc > 0 {
        reflector_chain(u, m, uc, &left[tail_start..n], |j| {
            let k = tail_start + j;
            &a[k + 1 + k * m..m + k * m]
        });
    }
    if wy_left {
        let mut v_blk = vec![F::zero(); m * WY_NB];
        let mut t_mat = vec![F::zero(); WY_NB * WY_NB];
        let mut w1 = vec![F::zero(); WY_NB * uc];
        let mut w2 = vec![F::zero(); WY_NB * uc.max(m)];
        let max_nb_u = WY_NB.min((m / 2).max(24));
        let mut k_end = tail_start;
        while k_end > 0 {
            let blocks = k_end.div_ceil(max_nb_u);
            let nb = k_end.div_ceil(blocks);
            let k0 = k_end - nb;
            let len = m - k0;
            for j in 0..nb {
                let k = k0 + j;
                let dst = &mut v_blk[j * len..(j + 1) * len];
                dst[..j].fill(F::zero());
                dst[j] = F::one();
                dst[j + 1..len].copy_from_slice(&a[k + 1 + k * m..m + k * m]);
            }
            build_wy_t(&v_blk[..len * nb], len, nb, &left[k0..k0 + nb], &mut t_mat);
            F::xgemm(
                b'T',
                b'N',
                nb as i32,
                uc as i32,
                len as i32,
                F::one(),
                &v_blk[..len * nb],
                len as i32,
                &u[k0..],
                m as i32,
                F::zero(),
                &mut w1[..nb * uc],
                nb as i32,
            );
            if len < uc {
                F::xgemm(
                    b'N',
                    b'N',
                    len as i32,
                    nb as i32,
                    nb as i32,
                    F::one(),
                    &v_blk[..len * nb],
                    len as i32,
                    &t_mat[..nb * nb],
                    nb as i32,
                    F::zero(),
                    &mut w2[..len * nb],
                    len as i32,
                );
                F::xgemm(
                    b'N',
                    b'N',
                    len as i32,
                    uc as i32,
                    nb as i32,
                    -F::one(),
                    &w2[..len * nb],
                    len as i32,
                    &w1[..nb * uc],
                    nb as i32,
                    F::one(),
                    &mut u[k0..],
                    m as i32,
                );
            } else {
                F::xgemm(
                    b'N',
                    b'N',
                    nb as i32,
                    uc as i32,
                    nb as i32,
                    F::one(),
                    &t_mat[..nb * nb],
                    nb as i32,
                    &w1[..nb * uc],
                    nb as i32,
                    F::zero(),
                    &mut w2[..nb * uc],
                    nb as i32,
                );
                F::xgemm(
                    b'N',
                    b'N',
                    len as i32,
                    uc as i32,
                    nb as i32,
                    -F::one(),
                    &v_blk[..len * nb],
                    len as i32,
                    &w2[..nb * uc],
                    nb as i32,
                    F::one(),
                    &mut u[k0..],
                    m as i32,
                );
            }
            k_end = k0;
        }
    }
    if !v.is_empty() {
        let total_r = n.saturating_sub(1);
        let wy_right = n >= wy_min_n && total_r > 16;
        let tail_start = if wy_right {
            total_r.saturating_sub(12)
        } else {
            0
        };
        // Pack the strided right reflectors once, shortest first. Tail
        // lengths are 0, 1, ... so their end offsets are triangular numbers.
        crate::algebra::scratch::with_scratch(|rows: &mut Vec<F<N>>| {
            rows.clear();
            for k in (tail_start..total_r).rev() {
                rows.extend((k + 2..n).map(|j| a[k + j * m]));
            }
            reflector_chain(v, n, n, &right[tail_start..total_r], |j| {
                let len = total_r - tail_start - j - 1;
                let end = len * (len + 1) / 2;
                &rows[end - len..end]
            });
        });
        if wy_right {
            let mut v_blk = vec![F::zero(); n * WY_NB];
            let mut t_mat = vec![F::zero(); WY_NB * WY_NB];
            let mut w1 = vec![F::zero(); WY_NB * n];
            let mut w2 = vec![F::zero(); WY_NB * n];
            let max_nb_v = WY_NB.min((n / 2).max(24));
            let mut k_end = tail_start;
            while k_end > 0 {
                let blocks = k_end.div_ceil(max_nb_v);
                let nb = k_end.div_ceil(blocks);
                let k0 = k_end - nb;
                let r0 = k0 + 1;
                let len = n - r0;
                for j in 0..nb {
                    let k = k0 + j;
                    let dst = &mut v_blk[j * len..(j + 1) * len];
                    dst[..j].fill(F::zero());
                    dst[j] = F::one();
                    for r in j + 1..len {
                        dst[r] = a[k + (r0 + r) * m];
                    }
                }
                build_wy_t(&v_blk[..len * nb], len, nb, &right[k0..k0 + nb], &mut t_mat);
                F::xgemm(
                    b'N',
                    b'N',
                    len as i32,
                    nb as i32,
                    nb as i32,
                    F::one(),
                    &v_blk[..len * nb],
                    len as i32,
                    &t_mat[..nb * nb],
                    nb as i32,
                    F::zero(),
                    &mut w2[..len * nb],
                    len as i32,
                );
                F::xgemm(
                    b'T',
                    b'N',
                    nb as i32,
                    n as i32,
                    len as i32,
                    F::one(),
                    &v_blk[..len * nb],
                    len as i32,
                    &v[r0..],
                    n as i32,
                    F::zero(),
                    &mut w1[..nb * n],
                    nb as i32,
                );
                F::xgemm(
                    b'N',
                    b'N',
                    len as i32,
                    n as i32,
                    nb as i32,
                    -F::one(),
                    &w2[..len * nb],
                    len as i32,
                    &w1[..nb * n],
                    nb as i32,
                    F::one(),
                    &mut v[r0..],
                    n as i32,
                );
                k_end = k0;
            }
        }
    }
}

// Scale only if every nonzero input remains representable. Returning a
// bounded failure is preferable to silently replacing a small singular value
// by zero at MPFR's exponent boundary.
pub(super) fn scale_checked<const N: usize>(a: &mut [F<N>], scale: F<N>) -> Result<(), i32> {
    if scale == F::zero() {
        return Ok(());
    }
    let inv = scale.recip();
    if !inv.is_finite() || inv == F::zero() {
        for x in a {
            let old = *x;
            *x /= scale;
            if !x.is_finite() || (old != F::zero() && *x == F::zero()) {
                return Err(1);
            }
        }
        return Ok(());
    }
    for x in a {
        let old = *x;
        *x *= inv;
        if !x.is_finite() || (old != F::zero() && *x == F::zero()) {
            return Err(1);
        }
    }
    Ok(())
}
// Work layout for the tall factorization; wide matrices transpose both the
// input and requested vector counts. GESVD has no integer work argument, so
// exact integer indices occupy scalar work cells during output ordering.
pub(super) fn svd_work_len(
    m: usize,
    n: usize,
    lda: usize,
    uc: usize,
    vr: usize,
    direct_vt: bool,
) -> Option<usize> {
    let copy = m < n || lda != m;
    let (m, n, uc, vr) = if m < n {
        (n, m, vr, uc)
    } else {
        (m, n, uc, vr)
    };
    let mut size = 0usize;
    for cells in [
        if copy { m.checked_mul(n)? } else { 0 },
        n,
        n.saturating_sub(1),
        n,
        n.saturating_sub(1),
        m.checked_mul(2)?,
        m.checked_mul(uc)?,
        if vr > 0 { n.checked_mul(n)? } else { 0 },
        n,
        m.checked_mul(uc)?,
        if direct_vt { 0 } else { vr.checked_mul(n)? },
        n,
    ] {
        size = size.checked_add(cells)?;
    }
    Some(size.max(1))
}
// The returned vectors are in the tall orientation. The caller transposes
// their indexing for a wide input, without allocating intermediate factors.
pub(super) fn svd<'a, const N: usize>(
    a: &mut [F<N>],
    lda: usize,
    m: usize,
    n: usize,
    uc: usize,
    vr: usize,
    output_vt: Option<&'a mut [F<N>]>,
    work: &'a mut [F<N>],
) -> Result<(&'a [F<N>], &'a [F<N>], &'a [F<N>]), i32> {
    let wide = m < n;
    let copy = wide || lda != m;
    let (m, n, uc, vr) = if wide { (n, m, vr, uc) } else { (m, n, uc, vr) };
    work.fill(F::zero());
    let mut work = work;
    // GESVD destroys A: use compact tall inputs directly, retaining the
    // packed transpose/copy only for wide matrices or padded columns.
    let b = if copy {
        let b = take_work(&mut work, m * n);
        for j in 0..n {
            for i in 0..m {
                b[i + j * m] = if wide { a[j + i * lda] } else { a[i + j * lda] };
            }
        }
        b
    } else {
        &mut a[..m * n]
    };
    let d = take_work(&mut work, n);
    let e = take_work(&mut work, n.saturating_sub(1));
    let left = take_work(&mut work, n);
    let right = take_work(&mut work, n.saturating_sub(1));
    let scratch = take_work(&mut work, 2 * m);
    let u = take_work(&mut work, m * uc);
    let v = take_work(&mut work, if vr > 0 { n * n } else { 0 });
    let order = take_work(&mut work, n);
    let sorted_u = take_work(&mut work, m * uc);
    // A compact caller Vt is dead until ordering, so it can also hold replay scratch.
    let vt = match output_vt {
        Some(vt) => vt,
        None => take_work(&mut work, vr * n),
    };
    let ss = take_work(&mut work, n);
    let mut scale = F::zero();
    for &x in b.iter() {
        if !x.is_finite() {
            return Err(1);
        }
        if x.abs() > scale {
            scale = x.abs();
        }
    }
    scale_checked(b, scale)?;
    let timer = crate::receipt::start();
    reduce_bidiagonal(b, m, n, d, e, left, right, scratch);
    crate::receipt::finish("svd.bidiagonalize", timer);
    if b.iter()
        .chain(d.iter())
        .chain(e.iter())
        .any(|x| !x.is_finite())
    {
        return Err(1);
    }
    for j in 0..uc {
        u[j + j * m] = F::one();
    }
    if vr > 0 {
        identity(v, n);
    }
    // The bidiagonal QR never reads U or V: log its rotations, then replay
    // them on U and V (see `replay_rotations`).
    // Independent V signs and repeated-value bases cannot be paired with
    // QR's U; full factorizations must replay both coherent factors.
    let invit = uc == 0 && vr > 0 && n >= 2;
    crate::algebra::scratch::with_scratch(|sc: &mut SvdScratch<N>| {
    if invit {
        sc.d0.clear();
        sc.d0.extend_from_slice(d);
        sc.e0.clear();
        sc.e0.extend_from_slice(e);
    }
    // Without U, dqds values and inverse-iteration vectors need no
    // rotations; any failure restores the bidiagonal for the QR below.
    let mut solved = false;
    if invit {
        let timer = crate::receipt::start();
        let values = dqds_values(d, &sc.e0, n, &mut sc.qd).is_ok();
        crate::receipt::finish("svd.dqds", timer);
        if values {
            let timer = crate::receipt::start();
            solved = singular_vectors(&sc.d0, &sc.e0, d, n, v, &mut sc.invit);
            crate::receipt::finish("svd.invit", timer);
        }
        if solved {
            e.fill(F::zero());
        } else {
            d.copy_from_slice(&sc.d0);
            identity(v, n);
        }
    }
    if solved {
        return Ok(());
    }
    crate::algebra::scratch::with_scratch(|log: &mut RotationLog<N>| {
        log.u.clear();
        log.v.clear();
        log.keep_u = uc > 0;
        log.keep_v = vr > 0;
        let timer = crate::receipt::start();
        bidiagonal_svd(d, e, n, log)?;
        crate::receipt::finish("svd.qr", timer);
        let mut replay_v = vr > 0;
        if invit {
            let timer = crate::receipt::start();
            replay_v = !singular_vectors(&sc.d0, &sc.e0, d, n, v, &mut sc.invit);
            if replay_v {
                identity(v, n);
            }
            crate::receipt::finish("svd.invit", timer);
        }
        let timer = crate::receipt::start();
        // Output ordering runs after reflector reconstruction, so its buffers
        // can hold the row-major replay without another dense allocation.
        replay_rotations(&mut log.u, u, m, uc, sorted_u, scratch);
        if replay_v {
            replay_rotations(&mut log.v, v, n, n, vt, scratch);
        }
        crate::receipt::finish("svd.replay", timer);
        Ok::<(), i32>(())
    })
    })?;
    let timer = crate::receipt::start();
    apply_reflectors(b, m, n, left, right, u, uc, v);
    crate::receipt::finish("svd.reflectors", timer);
    // Sort singular values descending without allocating on the heap.
    const STACK_SORT_MAX: usize = 256;
    let mut stack_idx = [0usize; STACK_SORT_MAX];
    if n <= STACK_SORT_MAX {
        let idx = &mut stack_idx[..n];
        for (i, slot) in idx.iter_mut().enumerate() {
            *slot = i;
        }
        idx.sort_unstable_by(|&i, &j| {
            d[j].abs()
                .partial_cmp(&d[i].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(i.cmp(&j))
        });
    } else {
        for (i, cell) in order.iter_mut().enumerate() {
            *cell = num::<N>(i);
        }
        order.sort_unstable_by(|i, j| {
            let (i, j) = (i.to_usize().unwrap(), j.to_usize().unwrap());
            d[j].abs()
                .partial_cmp(&d[i].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(i.cmp(&j))
        });
    }
    for j in 0..n {
        let p = if n <= STACK_SORT_MAX {
            stack_idx[j]
        } else {
            order[j].to_usize().unwrap()
        };
        ss[j] = d[p].abs() * scale;
        if !ss[j].is_finite() || (d[p] != F::zero() && ss[j] == F::zero()) {
            return Err(1);
        }
        if j < uc {
            let sign = if d[p] < F::zero() {
                -F::one()
            } else {
                F::one()
            };
            for i in 0..m {
                sorted_u[i + j * m] = sign * u[i + p * m];
            }
        }
        if j < vr {
            for i in 0..n {
                vt[j + i * vr] = v[i + p * n];
            }
        }
    }
    for j in n..uc {
        for i in 0..m {
            sorted_u[i + j * m] = u[i + j * m];
        }
    }
    Ok((ss, sorted_u, vt))
}

impl<const N: usize> XgesvdScalar for F<N> {
    fn xgesvd(
        ju: u8,
        jv: u8,
        m: i32,
        n: i32,
        a: &mut [Self],
        lda: i32,
        s: &mut [Self],
        u: &mut [Self],
        ldu: i32,
        vt: &mut [Self],
        ldvt: i32,
        work: &mut [Self],
        lwork: i32,
        info: &mut i32,
    ) {
        let ju = upper(ju);
        let jv = upper(jv);
        let r = m.min(n).max(0);
        let uc = if ju == b'A' {
            m
        } else if ju == b'S' {
            r
        } else {
            0
        };
        let vr = if jv == b'A' {
            n
        } else if jv == b'S' {
            r
        } else {
            0
        };
        *info = if !matches!(ju, b'A' | b'S' | b'O' | b'N') {
            -1
        } else if !matches!(jv, b'A' | b'S' | b'O' | b'N') || (ju == b'O' && jv == b'O') {
            -2
        } else if m < 0 {
            -3
        } else if n < 0 {
            -4
        } else if lda < m.max(1) {
            -6
        } else if ldu < 1 || (uc > 0 && ldu < m) {
            -9
        } else if ldvt < vr.max(1) {
            -11
        } else if work.is_empty() || lwork < -1 || (lwork != -1 && lwork < 1) {
            -13
        } else {
            0
        };
        if *info != 0 {
            return;
        }
        let out_uc = if ju == b'O' { r } else { uc } as usize;
        let out_vr = if jv == b'O' { r } else { vr } as usize;
        let direct_vt = m >= n
            && vr > 0
            && ldvt == vr
            && ju != b'O'
            && jv != b'O';
        let Some(required) = svd_work_len(
            m as usize,
            n as usize,
            lda as usize,
            out_uc,
            out_vr,
            direct_vt,
        )
        .filter(|&size| size <= i32::MAX as usize) else {
            *info = -13;
            return;
        };
        work[0] = num::<N>(required);
        if lwork == -1 {
            return;
        }
        if lwork < required as i32 || work.len() < lwork as usize {
            *info = -13;
            return;
        }
        if !valid(a.len(), m, n, lda) {
            *info = -5;
            return;
        }
        if s.len() < r as usize {
            *info = -7;
            return;
        }
        if uc > 0 && !valid(u.len(), m, uc, ldu) {
            *info = -8;
            return;
        }
        if vr > 0 && !valid(vt.len(), vr, n, ldvt) {
            *info = -10;
            return;
        }
        let mm = m as usize;
        let nn = n as usize;
        let mut no_vt = [];
        let (output_vt, copy_vt) = if direct_vt {
            (Some(&mut vt[..nn * out_vr]), &mut no_vt[..])
        } else {
            (None, vt)
        };
        match svd(
            a,
            lda as usize,
            mm,
            nn,
            out_uc,
            out_vr,
            output_vt,
            &mut work[..required],
        ) {
            Err(e) => *info = e,
            Ok((ss, uu, vv)) => {
                s[..r as usize].copy_from_slice(ss);
                let get_u = |i, j| {
                    if mm < nn {
                        vv[j + i * out_uc]
                    } else {
                        uu[i + j * mm]
                    }
                };
                let get_vt = |i, j| {
                    if mm < nn {
                        uu[j + i * nn]
                    } else {
                        vv[i + j * out_vr]
                    }
                };
                for j in 0..uc as usize {
                    for i in 0..mm {
                        u[i + j * ldu as usize] = get_u(i, j);
                    }
                }
                if !direct_vt {
                    for j in 0..nn {
                        for i in 0..vr as usize {
                            copy_vt[i + j * ldvt as usize] = get_vt(i, j);
                        }
                    }
                }
                if ju == b'O' {
                    for j in 0..r as usize {
                        for i in 0..mm {
                            a[i + j * lda as usize] = get_u(i, j);
                        }
                    }
                }
                if jv == b'O' {
                    for j in 0..nn {
                        for i in 0..r as usize {
                            a[i + j * lda as usize] = get_vt(i, j);
                        }
                    }
                }
            }
        }
        work[0] = num::<N>(required);
    }
}

#[cfg(test)]
mod invit_tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }
    fn f<const N: usize>(x: f64) -> F<N> {
        <F<N> as num_traits::FromPrimitive>::from_f64(x).unwrap()
    }

    /// (orthogonality, BᵀB residual / σmax², 1 − |⟨v, v_replay⟩| max) of
    /// inverse-iteration vectors, or None when they fall back.
    fn check<const N: usize>(d: Vec<F<N>>, e: Vec<F<N>>) -> Option<(F<N>, F<N>, F<N>)> {
        check_with(d, e, false)
    }

    /// [`check`] of [`normal_vectors`] when `normal`.
    fn check_with<const N: usize>(
        d: Vec<F<N>>,
        e: Vec<F<N>>,
        normal: bool,
    ) -> Option<(F<N>, F<N>, F<N>)> {
        let n = d.len();
        let (d0, e0) = (d.clone(), e.clone());
        let (mut dq, mut eq) = (d, e);
        let mut log = RotationLog::<N>::default();
        log.keep_v = true;
        bidiagonal_svd(&mut dq, &mut eq, n, &mut log).unwrap();
        let mut vref = vec![F::zero(); n * n];
        identity(&mut vref, n);
        let (mut t, mut sc) = (vec![F::zero(); n * n], vec![F::zero(); 2 * n]);
        replay_rotations(&mut log.v, &mut vref, n, n, &mut t, &mut sc);
        let mut v = vec![F::zero(); n * n];
        let ok = if normal {
            normal_vectors(&d0, &e0, &dq, n, &mut v, &mut Default::default())
        } else {
            inverse_vectors(&d0, &e0, &dq, n, &mut v, &mut Default::default())
        };
        if !ok {
            return None;
        }
        let mut orth = F::zero();
        for a in 0..n {
            for b in 0..n {
                let dot = F::dot_fma(v[a * n..(a + 1) * n].iter().zip(&v[b * n..(b + 1) * n]));
                let err = if a == b { (dot - F::one()).abs() } else { dot.abs() };
                if err > orth {
                    orth = err;
                }
            }
        }
        let smax = dq.iter().fold(F::zero(), |m, x| if x.abs() > m { x.abs() } else { m });
        let (mut res, mut agree) = (F::zero(), F::zero());
        for p in 0..n {
            let c = &v[p * n..(p + 1) * n];
            let w: Vec<F<N>> = (0..n)
                .map(|i| d0[i] * c[i] + if i + 1 < n { e0[i] * c[i + 1] } else { F::zero() })
                .collect();
            for i in 0..n {
                let z = d0[i] * w[i] + if i > 0 { e0[i - 1] * w[i - 1] } else { F::zero() };
                let r = (z - dq[p] * dq[p] * c[i]).abs() / (smax * smax);
                if r > res {
                    res = r;
                }
            }
            let dot = F::dot_fma(c.iter().zip(&vref[p * n..(p + 1) * n])).abs();
            if (F::one() - dot).abs() > agree {
                agree = (F::one() - dot).abs();
            }
        }
        Some((orth, res, agree))
    }

    fn normal_cases<const N: usize>() {
        let eps = F::<N>::epsilon();
        let tol = eps * f::<N>(1e4);
        let mut seed = 5u64;
        // Values within a factor two, well separated against ‖BᵀB − c²I‖.
        let n = 40;
        let d: Vec<F<N>> = (0..n).map(|_| f(1.0 + 0.2 * lcg(&mut seed))).collect();
        let e: Vec<F<N>> = (0..n - 1).map(|_| f(0.15 * lcg(&mut seed))).collect();
        let (orth, res, agree) = check_with(d, e, true).unwrap();
        assert!(orth <= tol && res <= tol, "spread: {orth} {res}");
        assert!(agree <= eps * f::<N>(1e8), "spread agreement: {agree}");
        // Nearly centred: every value equal to 15 digits.
        let d: Vec<F<N>> = (0..n).map(|_| f::<N>(1.0) + f::<N>(1e-15) * f::<N>(lcg(&mut seed))).collect();
        let e: Vec<F<N>> = (0..n - 1).map(|_| f::<N>(1e-15) * f::<N>(lcg(&mut seed))).collect();
        let (orth, res, _) = check_with(d, e, true).unwrap();
        assert!(orth <= tol && res <= tol, "centred: {orth} {res}");
        // Equal values: any orthonormal basis.
        let (orth, res, _) = check_with(vec![F::<N>::one(); 8], vec![F::<N>::zero(); 7], true).unwrap();
        assert!(orth <= tol && res <= tol, "equal: {orth} {res}");
        // Values beyond a factor two are left to the Golub–Kahan form.
        let d: Vec<F<N>> = (0..n).map(|k| f(1.0 + k as f64)).collect();
        let e: Vec<F<N>> = (0..n - 1).map(|_| f(0.1)).collect();
        assert!(check_with(d, e, true).is_none(), "wide spectrum must fall back");
    }

    fn cases<const N: usize>() {
        let eps = F::<N>::epsilon();
        let tol = eps * f::<N>(1e4);
        let mut seed = 7u64;
        // Random: well separated values, vectors match the replay.
        let n = 40;
        let d: Vec<F<N>> = (0..n).map(|_| f(0.1 + 0.9 * lcg(&mut seed))).collect();
        let e: Vec<F<N>> = (0..n - 1).map(|_| f(0.1 + 0.9 * lcg(&mut seed))).collect();
        let (orth, res, agree) = check(d, e).unwrap();
        assert!(orth <= tol && res <= tol, "random: {orth} {res}");
        assert!(agree <= eps * f::<N>(1e8), "random agreement: {agree}");
        // Clustered: values within 1e-30 of each other share one cluster.
        let d: Vec<F<N>> = (0..30).map(|k| F::one() + f::<N>(1e-30) * f::<N>(k as f64)).collect();
        let e: Vec<F<N>> = (0..29).map(|_| f(1e-20)).collect();
        let (orth, res, _) = check(d, e).unwrap();
        assert!(orth <= tol && res <= tol, "clustered: {orth} {res}");
        // Exactly repeated values: two identical blocks split by e = 0.
        let half: Vec<f64> = (0..10).map(|_| 0.2 + 0.8 * lcg(&mut seed)).collect();
        let off: Vec<f64> = (0..9).map(|_| 0.2 + 0.8 * lcg(&mut seed)).collect();
        let d: Vec<F<N>> = half.iter().chain(&half).map(|&x| f(x)).collect();
        let mut e: Vec<F<N>> = off.iter().map(|&x| f(x)).collect();
        e.push(F::zero());
        e.extend(off.iter().map(|&x| f::<N>(x)));
        let (orth, res, _) = check(d, e).unwrap();
        assert!(orth <= tol && res <= tol, "repeated: {orth} {res}");
        // Mild grading stays on inverse iteration; extreme grading falls back.
        let d: Vec<F<N>> = (0..20).map(|k| f(0.5f64.powi(k))).collect();
        let e: Vec<F<N>> = (0..19).map(|k| f(0.5f64.powi(k + 1))).collect();
        let (orth, res, _) = check(d, e).unwrap();
        assert!(orth <= tol * f::<N>(1e6) && res <= tol, "graded: {orth} {res}");
        let d: Vec<F<N>> = (0..20).map(|k| f(1e-30f64.powi(k))).collect();
        let e: Vec<F<N>> = (0..19).map(|k| f(1e-30f64.powi(k + 1))).collect();
        assert!(check(d, e).is_none(), "extreme grading must fall back");
    }

    /// Timing probe: `cargo test --release ... invit_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn invit_timing() {
        let mut seed = 11u64;
        for n in [16usize, 32, 60] {
            let d: Vec<F<16>> = (0..n).map(|_| f(0.1 + 0.9 * lcg(&mut seed))).collect();
            let e: Vec<F<16>> = (0..n - 1).map(|_| f(0.1 + 0.9 * lcg(&mut seed))).collect();
            let (mut dq, mut eq) = (d.clone(), e.clone());
            let mut log = RotationLog::<16>::default();
            log.keep_v = true;
            let t0 = std::time::Instant::now();
            bidiagonal_svd(&mut dq, &mut eq, n, &mut log).unwrap();
            let qr = t0.elapsed();
            let rotations = log.v.len();
            let mut vref = vec![F::zero(); n * n];
            identity(&mut vref, n);
            let (mut t, mut sc) = (vec![F::zero(); n * n], vec![F::zero(); 2 * n]);
            let t0 = std::time::Instant::now();
            replay_rotations(&mut log.v, &mut vref, n, n, &mut t, &mut sc);
            let replay = t0.elapsed();
            let mut v = vec![F::zero(); n * n];
            let t0 = std::time::Instant::now();
            assert!(inverse_vectors(&d, &e, &dq, n, &mut v, &mut Default::default()));
            let invit = t0.elapsed();
            eprintln!("n {n} rotations {rotations} qr {qr:?} replay {replay:?} invit {invit:?}");
        }
    }

    fn read_dump<const N: usize>(path: &std::path::Path) -> (Vec<F<N>>, Vec<F<N>>) {
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let mut head = lines.next().unwrap().split_whitespace();
        let n: usize = head.next().unwrap().parse().unwrap();
        assert_eq!(head.next().unwrap().parse::<usize>().unwrap(), N);
        let values: Vec<F<N>> = lines
            .map(|line| {
                let mut f = line.split_whitespace();
                let kind = f.next().unwrap().parse().unwrap();
                let exponent = f.next().unwrap().parse().unwrap();
                let mut limbs = [0u64; N];
                for l in &mut limbs {
                    *l = u64::from_str_radix(f.next().unwrap(), 16).unwrap();
                }
                F::<N>::exact_decode(kind, exponent, limbs)
            })
            .collect();
        (values[..n].to_vec(), values[n..2 * n - 1].to_vec())
    }

    /// Dumped IPM bidiagonals (`SDPX_INVIT_DUMPS=<dir>` of 1024-bit
    /// `bidiag-*.txt`): QR, replay and inverse-iteration times, fallbacks,
    /// and the worst orthogonality, residual and replay agreement.
    #[test]
    #[ignore]
    fn invit_dumps() {
        let Some(dir) = std::env::var_os("SDPX_INVIT_DUMPS") else { return };
        let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        let (mut tq, mut tr, mut ti) = (0.0, 0.0, 0.0);
        let (mut fallbacks, mut worst) = (0, (F::<16>::zero(), F::<16>::zero(), F::<16>::zero()));
        for path in &paths {
            let (d, e) = read_dump::<16>(path);
            let n = d.len();
            let (mut dq, mut eq) = (d.clone(), e.clone());
            let mut log = RotationLog::<16>::default();
            log.keep_v = true;
            let t0 = std::time::Instant::now();
            bidiagonal_svd(&mut dq, &mut eq, n, &mut log).unwrap();
            tq += t0.elapsed().as_secs_f64();
            let mut vref = vec![F::zero(); n * n];
            identity(&mut vref, n);
            let (mut t, mut sc) = (vec![F::zero(); n * n], vec![F::zero(); 2 * n]);
            let t0 = std::time::Instant::now();
            replay_rotations(&mut log.v, &mut vref, n, n, &mut t, &mut sc);
            tr += t0.elapsed().as_secs_f64();
            let mut v = vec![F::zero(); n * n];
            let t0 = std::time::Instant::now();
            let ok = inverse_vectors(&d, &e, &dq, n, &mut v, &mut Default::default());
            ti += t0.elapsed().as_secs_f64();
            if !ok {
                fallbacks += 1;
                continue;
            }
            let (o, r, a) = check(d, e).unwrap();
            if o > worst.0 { worst.0 = o; }
            if r > worst.1 { worst.1 = r; }
            if a > worst.2 { worst.2 = a; }
        }
        eprintln!(
            "{} dumps qr {tq:.3}s replay {tr:.3}s invit {ti:.3}s fallbacks {fallbacks} orth {:.2e} res {:.2e} agree {:.2e}",
            paths.len(),
            worst.0.to_f64().unwrap(),
            worst.1.to_f64().unwrap(),
            worst.2.to_f64().unwrap()
        );
    }

    /// `SDPX_INVIT_DUMPS=<dir>`: shifted normal tridiagonal against the
    /// Golub–Kahan inverse iteration on dumped bidiagonals within a factor two.
    #[test]
    #[ignore]
    fn normal_vectors_dumps() {
        let Some(dir) = std::env::var_os("SDPX_INVIT_DUMPS") else { return };
        let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        let (mut tg, mut tn, mut used) = (0.0, 0.0, 0);
        for path in &paths {
            let (d, e) = read_dump::<16>(path);
            let n = d.len();
            let (mut dq, mut eq) = (d.clone(), e.clone());
            let mut log = RotationLog::<16>::default();
            log.keep_v = true;
            bidiagonal_svd(&mut dq, &mut eq, n, &mut log).unwrap();
            let mut vref = vec![F::zero(); n * n];
            identity(&mut vref, n);
            let (mut t, mut sc) = (vec![F::zero(); n * n], vec![F::zero(); 2 * n]);
            replay_rotations(&mut log.v, &mut vref, n, n, &mut t, &mut sc);
            let mut s = d.clone();
            dqds_values(&mut s, &e, n, &mut Vec::new()).unwrap();
            let mut vn = vec![F::zero(); n * n];
            let t0 = std::time::Instant::now();
            let ok = normal_vectors(&d, &e, &s, n, &mut vn, &mut Default::default());
            let t_n = t0.elapsed().as_secs_f64() * 1e3;
            if !ok {
                continue;
            }
            used += 1;
            let mut vg = vec![F::zero(); n * n];
            let t0 = std::time::Instant::now();
            assert!(inverse_vectors(&d, &e, &s, n, &mut vg, &mut Default::default()));
            let t_g = t0.elapsed().as_secs_f64() * 1e3;
            tg += t_g;
            tn += t_n;
            let metrics = |v: &[F<16>]| {
                let mut orth = F::<16>::zero();
                for a in 0..n {
                    for b in 0..n {
                        let dot = F::dot_fma(v[a * n..(a + 1) * n].iter().zip(&v[b * n..(b + 1) * n]));
                        let err = if a == b { (dot - F::one()).abs() } else { dot.abs() };
                        if err > orth {
                            orth = err;
                        }
                    }
                }
                let smax = s.iter().fold(F::zero(), |m, x| if x.abs() > m { x.abs() } else { m });
                let (mut res, mut agree) = (F::<16>::zero(), F::<16>::zero());
                for p in 0..n {
                    let c = &v[p * n..(p + 1) * n];
                    let w: Vec<F<16>> = (0..n)
                        .map(|i| d[i] * c[i] + if i + 1 < n { e[i] * c[i + 1] } else { F::zero() })
                        .collect();
                    for i in 0..n {
                        let z = d[i] * w[i] + if i > 0 { e[i - 1] * w[i - 1] } else { F::zero() };
                        let r = (z - s[p] * s[p] * c[i]).abs() / (smax * smax);
                        if r > res {
                            res = r;
                        }
                    }
                    // The replay orders values as QR left them: match by value.
                    let q = (0..n)
                        .min_by(|&a, &b| {
                            (dq[a].abs() - s[p].abs()).abs().partial_cmp(&(dq[b].abs() - s[p].abs()).abs()).unwrap()
                        })
                        .unwrap();
                    let dot = F::dot_fma(c.iter().zip(&vref[q * n..(q + 1) * n])).abs();
                    if (F::one() - dot).abs() > agree {
                        agree = (F::one() - dot).abs();
                    }
                }
                (orth.to_f64().unwrap(), res.to_f64().unwrap(), agree.to_f64().unwrap())
            };
            let (go, gr, ga) = metrics(&vg);
            let (no, nr, na) = metrics(&vn);
            eprintln!(
                "n {n:3} gk {t_g:6.1} ms orth {go:.1e} res {gr:.1e} agree {ga:.1e} | normal {t_n:6.1} ms orth {no:.1e} res {nr:.1e} agree {na:.1e}"
            );
        }
        eprintln!("{used} of {} within a factor two: gk {tg:.1} ms normal {tn:.1} ms", paths.len());
    }

    #[test]
    #[ignore]
    fn op_costs() {
        let mut seed = 3u64;
        let xs: Vec<F<16>> = (0..4096).map(|_| f(0.5 + lcg(&mut seed))).collect();
        let reps = 50;
        macro_rules! time {
            ($name:expr, $body:expr) => {{
                let t0 = std::time::Instant::now();
                let mut acc = F::<16>::zero();
                for _ in 0..reps {
                    for i in 0..xs.len() - 1 {
                        let (a, b) = (xs[i], xs[i + 1]);
                        acc += $body(a, b);
                    }
                }
                let ns = t0.elapsed().as_nanos() as f64 / (reps * (xs.len() - 1)) as f64;
                eprintln!("{:8} {ns:7.1} ns {}", $name, acc.to_f64().unwrap() > 0.0);
            }};
        }
        time!("add", |a: F<16>, b: F<16>| a + b);
        time!("mul", |a: F<16>, b: F<16>| a * b);
        time!("div", |a: F<16>, b: F<16>| a / b);
        time!("sqrt", |a: F<16>, _b: F<16>| a.sqrt());
        time!("hypot", |a: F<16>, b: F<16>| a.hypot(b));
        time!("fma", |a: F<16>, b: F<16>| a.mul_add(b, a));
        time!("recip", |a: F<16>, _b: F<16>| a.recip());
    }

    /// Largest relative difference between dqds and QR singular values.
    fn dqds_vs_qr<const N: usize>(d: &[F<N>], e: &[F<N>]) -> F<N> {
        let n = d.len();
        let (mut dq, mut eq) = (d.to_vec(), e.to_vec());
        bidiagonal_svd(&mut dq, &mut eq, n, &mut RotationLog::<N>::default()).unwrap();
        let mut qr: Vec<F<N>> = dq.iter().map(|x| x.abs()).collect();
        qr.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let mut dd = d.to_vec();
        dqds_values(&mut dd, e, n, &mut Vec::new()).unwrap();
        let mut worst = F::zero();
        for (a, b) in dd.iter().zip(&qr) {
            let r = (*a - *b).abs() / b.abs();
            if r > worst {
                worst = r;
            }
        }
        worst
    }

    fn dqds_cases<const N: usize>() {
        let eps = F::<N>::epsilon();
        let mut seed = 5u64;
        for n in [3usize, 4, 5, 9, 40] {
            let d: Vec<F<N>> = (0..n).map(|_| f(0.1 + 0.9 * lcg(&mut seed))).collect();
            let e: Vec<F<N>> = (0..n - 1).map(|_| f(0.1 + 0.9 * lcg(&mut seed))).collect();
            let r = dqds_vs_qr(&d, &e);
            assert!(r <= eps * f::<N>(1e3), "random n {n}: {r}");
        }
        // Graded: relative accuracy for tiny singular values.
        let d: Vec<F<N>> = (0..20).map(|k| f(1e-15f64.powi(k))).collect();
        let e: Vec<F<N>> = (0..19).map(|k| f(1e-15f64.powi(k + 1))).collect();
        let r = dqds_vs_qr(&d, &e);
        assert!(r <= eps * f::<N>(1e4), "graded: {r}");
        // Splits, a zero diagonal and a 2×2.
        let mut d: Vec<F<N>> = (0..12).map(|_| f(0.2 + lcg(&mut seed))).collect();
        let mut e: Vec<F<N>> = (0..11).map(|_| f(0.2 + lcg(&mut seed))).collect();
        e[4] = F::zero();
        let r = dqds_vs_qr(&d, &e);
        assert!(r <= eps * f::<N>(1e3), "split: {r}");
        d[7] = F::zero();
        let mut dd = d.clone();
        dqds_values(&mut dd, &e, 12, &mut Vec::new()).unwrap();
        assert!(dd[11] == F::zero() || dd[11] <= eps, "zero diagonal: {}", dd[11]);
        let r = dqds_vs_qr(&[f::<N>(3.0), f(0.5)], &[f::<N>(2.0)]);
        assert!(r <= eps * f::<N>(10.0), "2x2: {r}");
    }

    #[test]
    fn dqds_values_512() {
        dqds_cases::<8>();
    }

    #[test]
    fn dqds_values_1024() {
        dqds_cases::<16>();
    }

    /// `SDPX_INVIT_DUMPS=<dir>`: dqds against QR on dumped bidiagonals.
    #[test]
    #[ignore]
    fn dqds_dumps() {
        let Some(dir) = std::env::var_os("SDPX_INVIT_DUMPS") else { return };
        let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        let (mut tq, mut tdq, mut worst) = (0.0, 0.0, F::<16>::zero());
        for path in &paths {
            let (d, e) = read_dump::<16>(path);
            let n = d.len();
            let (mut dq, mut eq) = (d.clone(), e.clone());
            let t0 = std::time::Instant::now();
            bidiagonal_svd(&mut dq, &mut eq, n, &mut RotationLog::<16>::default()).unwrap();
            tq += t0.elapsed().as_secs_f64();
            let mut dd = d.clone();
            let t0 = std::time::Instant::now();
            dqds_values(&mut dd, &e, n, &mut Vec::new()).unwrap();
            tdq += t0.elapsed().as_secs_f64();
            let r = dqds_vs_qr(&d, &e);
            if r > worst {
                worst = r;
            }
        }
        eprintln!(
            "{} dumps qr {tq:.3}s dqds {tdq:.3}s worst relative {:.2e}",
            paths.len(),
            worst.to_f64().unwrap()
        );
    }

    #[test]
    fn inverse_vectors_512() {
        cases::<8>();
        normal_cases::<8>();
    }

    #[test]
    fn inverse_vectors_1024() {
        cases::<16>();
        normal_cases::<16>();
    }

    #[test]
    fn reflector_groups_preserve_each_column_and_padding() {
        use sdpx_arithmetic::inner_parallel::Guard;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let mut seed = 8421;
        for (m, n, uc) in [(21, 17, 5), (55, 49, 0), (71, 67, 51)] {
            let mut a: Vec<F<8>> = (0..m * n).map(|_| f(lcg(&mut seed) - 0.5)).collect();
            let mut left = vec![F::zero(); n];
            let mut right = vec![F::zero(); n - 1];
            reduce_bidiagonal(
                &mut a,
                m,
                n,
                &mut vec![F::zero(); n],
                &mut vec![F::zero(); n - 1],
                &mut left,
                &mut right,
                &mut vec![F::zero(); 2 * m],
            );
            let u: Vec<F<8>> = (0..m * uc + 1).map(|_| f(lcg(&mut seed) - 0.5)).collect();
            let v: Vec<F<8>> = (0..n * n + 1).map(|_| f(lcg(&mut seed) - 0.5)).collect();
            let run = |parallel| {
                let _guard = Guard::enter_levels(parallel, false);
                let (mut x, mut y) = (u.clone(), v.clone());
                apply_reflectors(&a, m, n, &left, &right, &mut x, uc, &mut y);
                assert_eq!(x[m * uc], u[m * uc]);
                assert_eq!(y[n * n], v[n * n]);
                (x, y)
            };
            let serial = run(false);
            assert_eq!(serial, pool.install(|| run(true)));
        }
    }

    #[test]
    fn mpfr_blocked_level3_xgesvd_accuracy() {
        fn check_svd<const N: usize>(m: usize, n: usize, tol_exp: f64) {
            let mut seed = 1234567u64 ^ (m as u64 * 31) ^ (n as u64 * 17);
            let a_orig: Vec<F<N>> = (0..m * n).map(|_| f(lcg(&mut seed) - 0.5)).collect();
            let a_norm = a_orig
                .iter()
                .map(|x| x.abs())
                .fold(F::zero(), |a, b| if b > a { b } else { a });
            let mut a = a_orig.clone();
            let mut s = vec![F::zero(); n];
            let mut u = vec![F::zero(); m * n];
            let mut vt = vec![F::zero(); n * n];
            let mut lwork_q = [F::zero(); 1];
            let mut info = 0i32;
            <F<N> as XgesvdScalar>::xgesvd(
                b'S', b'S', m as i32, n as i32, &mut a, m as i32, &mut s, &mut u, m as i32,
                &mut vt, n as i32, &mut lwork_q, -1, &mut info,
            );
            assert_eq!(info, 0);
            let lwork = lwork_q[0].to_usize().unwrap();
            let mut work = vec![F::zero(); lwork];
            <F<N> as XgesvdScalar>::xgesvd(
                b'S', b'S', m as i32, n as i32, &mut a, m as i32, &mut s, &mut u, m as i32,
                &mut vt, n as i32, &mut work, lwork as i32, &mut info,
            );
            assert_eq!(info, 0);
            // Check U^T U = I, V^T V = I, and A = U diag(S) V^T.
            let mut u_err = F::zero();
            let mut v_err = F::zero();
            for j in 0..n {
                for i in 0..n {
                    let du = F::dot_slices(&u[i * m..(i + 1) * m], &u[j * m..(j + 1) * m]);
                    let target = if i == j { F::one() } else { F::zero() };
                    let eu = (du - target).abs();
                    if eu > u_err {
                        u_err = eu;
                    }
                    let dv = F::dot_fma((0..n).map(|k| (&vt[i + k * n], &vt[j + k * n])));
                    let ev = (dv - target).abs();
                    if ev > v_err {
                        v_err = ev;
                    }
                }
            }
            let mut rec_err = F::zero();
            for j in 0..n {
                for i in 0..m {
                    let mut acc = F::zero();
                    for k in 0..n {
                        acc = (u[i + k * m] * s[k]).mul_add(vt[k + j * n], acc);
                    }
                    let e = (acc - a_orig[i + j * m]).abs();
                    if e > rec_err {
                        rec_err = e;
                    }
                }
            }
            let tol = f::<N>(tol_exp);
            assert!(
                u_err < tol && v_err < tol && rec_err / a_norm < tol,
                "m={m} n={n}: u_err={u_err:.2e} v_err={v_err:.2e} rec_err={:.2e}",
                (rec_err / a_norm).to_f64().unwrap()
            );
            // Also verify NT-scaling mode ('N', 'S') matches singular values and V^T orthogonality.
            let mut a2 = a_orig.clone();
            let mut s2 = vec![F::zero(); n];
            let mut u2 = [F::zero(); 1];
            let mut vt2 = vec![F::zero(); n * n];
            <F<N> as XgesvdScalar>::xgesvd(
                b'N', b'S', m as i32, n as i32, &mut a2, m as i32, &mut s2, &mut u2, 1,
                &mut vt2, n as i32, &mut lwork_q, -1, &mut info,
            );
            let lwork2 = lwork_q[0].to_usize().unwrap();
            let mut work2 = vec![F::zero(); lwork2];
            <F<N> as XgesvdScalar>::xgesvd(
                b'N', b'S', m as i32, n as i32, &mut a2, m as i32, &mut s2, &mut u2, 1,
                &mut vt2, n as i32, &mut work2, lwork2 as i32, &mut info,
            );
            assert_eq!(info, 0);
            let mut s_diff = F::zero();
            for k in 0..n {
                let d = (s[k] - s2[k]).abs();
                if d > s_diff {
                    s_diff = d;
                }
            }
            assert!(s_diff / a_norm < tol, "m={m} n={n} ('N','S') s_diff={:.2e}", (s_diff / a_norm).to_f64().unwrap());
        }
        check_svd::<4>(96, 96, 1e-70);
        check_svd::<8>(64, 56, 1e-145);
    }

    #[test]
    #[ignore]
    fn bench_blocked_svd_vs_unblocked() {
        fn unblocked_reduce<const N: usize>(
            a: &mut [F<N>],
            m: usize,
            n: usize,
            d: &mut [F<N>],
            e: &mut [F<N>],
            left: &mut [F<N>],
            right: &mut [F<N>],
            scratch: &mut [F<N>],
        ) {
            for k in 0..n {
                let x = &mut scratch[..m - k];
                x.copy_from_slice(&a[k + k * m..(k + 1) * m]);
                let (beta, tau) = reflector(x);
                d[k] = beta;
                left[k] = tau;
                for j in k + 1..n {
                    let ndot = -(F::dot_slices(x, &a[k + j * m..m + j * m]) * tau);
                    for i in k..m {
                        a[i + j * m] = x[i - k].mul_add(ndot, a[i + j * m]);
                    }
                }
                a[k + k * m] = beta;
                for i in k + 1..m {
                    a[i + k * m] = x[i - k];
                }
                if k + 1 < n {
                    let (xs, ndots) = scratch.split_at_mut(m);
                    let x = &mut xs[..n - k - 1];
                    for j in k + 1..n {
                        x[j - k - 1] = a[k + j * m];
                    }
                    let (beta, tau) = reflector(x);
                    e[k] = beta;
                    right[k] = tau;
                    let rows = m - k - 1;
                    let ndots = &mut ndots[..rows];
                    for (t, ndot) in ndots.iter_mut().enumerate() {
                        let i = k + 1 + t;
                        *ndot = -tau * F::dot_fma((k + 1..n).map(|j| (&a[i + j * m], &x[j - k - 1])));
                    }
                    for j in k + 1..n {
                        let xj = x[j - k - 1];
                        let col = &mut a[j * m..(j + 1) * m];
                        for (t, &ndot) in ndots.iter().enumerate() {
                            col[k + 1 + t] = xj.mul_add(ndot, col[k + 1 + t]);
                        }
                    }
                    a[k + (k + 1) * m] = beta;
                    for j in k + 2..n {
                        a[k + j * m] = x[j - k - 1];
                    }
                }
            }
        }
        fn unblocked_apply<const N: usize>(
            a: &[F<N>],
            m: usize,
            n: usize,
            left: &[F<N>],
            right: &[F<N>],
            u: &mut [F<N>],
            uc: usize,
            v: &mut [F<N>],
        ) {
            for k in (0..n).rev() {
                let a_col = &a[k + 1 + k * m..m + k * m];
                for j in 0..uc {
                    let col = &mut u[j * m..(j + 1) * m];
                    let ndot = -((F::dot_slices(a_col, &col[k + 1..m]) + col[k]) * left[k]);
                    col[k] += ndot;
                    for (ci, &ai) in col[k + 1..m].iter_mut().zip(a_col) {
                        *ci = ai.mul_add(ndot, *ci);
                    }
                }
            }
            if !v.is_empty() {
                let mut v_row = Vec::with_capacity(n);
                for k in (0..n.saturating_sub(1)).rev() {
                    v_row.clear();
                    v_row.extend((k + 2..n).map(|i| a[k + i * m]));
                    for j in 0..n {
                        let col = &mut v[j * n..(j + 1) * n];
                        let ndot = -((F::dot_slices(&v_row, &col[k + 2..n]) + col[k + 1]) * right[k]);
                        col[k + 1] += ndot;
                        for (ci, &ai) in col[k + 2..n].iter_mut().zip(&v_row) {
                            *ci = ai.mul_add(ndot, *ci);
                        }
                    }
                }
            }
        }
        fn run<const N: usize>(label: &str, n: usize) {
            let mut seed = 42u64 + n as u64;
            let a0: Vec<F<N>> = (0..n * n).map(|_| f(lcg(&mut seed) - 0.5)).collect();
            let mut d = vec![F::zero(); n];
            let mut e = vec![F::zero(); n - 1];
            let mut left = vec![F::zero(); n];
            let mut right = vec![F::zero(); n - 1];
            let mut scratch = vec![F::zero(); 2 * n];

            let mut a_old = a0.clone();
            let t0 = std::time::Instant::now();
            unblocked_reduce(&mut a_old, n, n, &mut d, &mut e, &mut left, &mut right, &mut scratch);
            let t_red_old = t0.elapsed().as_secs_f64() * 1e3;

            let mut a_new = a0.clone();
            let t0 = std::time::Instant::now();
            reduce_bidiagonal(&mut a_new, n, n, &mut d, &mut e, &mut left, &mut right, &mut scratch);
            let t_red_new = t0.elapsed().as_secs_f64() * 1e3;

            let mut u_old = vec![F::zero(); n * n];
            let mut v_old = vec![F::zero(); n * n];
            identity(&mut u_old, n);
            identity(&mut v_old, n);
            let t0 = std::time::Instant::now();
            unblocked_apply(&a_new, n, n, &left, &right, &mut u_old, n, &mut v_old);
            let t_app_old = t0.elapsed().as_secs_f64() * 1e3;

            let mut u_new = vec![F::zero(); n * n];
            let mut v_new = vec![F::zero(); n * n];
            identity(&mut u_new, n);
            identity(&mut v_new, n);
            let t0 = std::time::Instant::now();
            apply_reflectors(&a_new, n, n, &left, &right, &mut u_new, n, &mut v_new);
            let t_app_new = t0.elapsed().as_secs_f64() * 1e3;

            eprintln!(
                "{label} n={n}: reduce {t_red_old:.2} -> {t_red_new:.2} ms ({:.2}x) | apply_UV {t_app_old:.2} -> {t_app_new:.2} ms ({:.2}x)",
                t_red_old / t_red_new,
                t_app_old / t_app_new,
            );
        }
        run::<4>("Bits256", 64);
        run::<4>("Bits256", 96);
        run::<4>("Bits256", 128);
        run::<8>("Bits512", 64);
        run::<8>("Bits512", 96);
        run::<8>("Bits512", 128);
    }
}
