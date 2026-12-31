#pragma once
/*
 * GPU-Resident Blocked Signed Square-Root Factorization (`K + Delta = F J F^T`)
 * + Multi-Tier Adaptive Mixed-Precision Iterative Refinement & GMRES-IR on GPU.
 *
 * Unifies:
 *  - SPD Cholesky (`pos = n`, `J = +I`)
 *  - Equality-bordered saddle-point KKT (`pos = n_shared`, `J = diag(+I, -I)` with exact zero eq diag!)
 *  - General symmetric indefinite regularized LDL^T (`pos = -1`)
 * Across ALL precisions:
 *  - `double` (53-bit)
 *  - `MpFloat<L>` for `L in {2, 3, 4, 6, 8, 12, 16, 24, 32}` (128..2048 bits)
 *
 * Trailing panel update `A_{22} -= (F_{21} J_1) F_{21}^T` dispatches DIRECTLY
 * to our unified INT8 Tensor Core RNS-GEMM/SYRK engine (`rns_gemm_nt`)!
 */

#include "mp_float.cuh"
#include "rns_engine.cuh"
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <algorithm>

namespace sdpxg {

static constexpr int FACTOR_B = 64;

// ============================================================================
// GPU Kernels for Blocked Signed Square-Root Factorization `K = F J F^T`
// Storage: row-major N x N matrix `F` (lower triangle stores F, upper untouched).
// ============================================================================

template <typename F>
__global__ void kernel_factor_panel(
    int n, int pos, int k0, int end,
    F tau_reg,
    F* __restrict__ A, int ldA,
    int* __restrict__ signs,
    int* __restrict__ bad_flag
) {
    int tid = threadIdx.x;
    if (__syncthreads_or(*bad_flag != 0)) return;

    F zero = Num<F>::zero();
    for (int j = k0; j < end; ++j) {
        int stop = 0;
        if (tid == 0) {
            F d = A[(size_t)j * ldA + j];
            int s = (pos < 0) ? ((d < zero) ? -1 : 1) : ((j < pos) ? 1 : -1);
            F sd = (s < 0) ? -d : d;
            if (!Num<F>::is_finite(d) || (sd <= zero && Num<F>::is_zero(tau_reg)) || sd < -tau_reg) {
                stop = 1;
                *bad_flag = 1;
            } else {
                F piv = (sd > tau_reg) ? sd : tau_reg;
                signs[j] = s;
                A[(size_t)j * ldA + j] = Num<F>::sqrt_v(piv);
            }
        }
        if (__syncthreads_or(stop)) return;

        int s = signs[j];
        F diag = A[(size_t)j * ldA + j];
        int width = end - j - 1;
        for (int off = tid; off < width; off += blockDim.x) {
            int i = j + 1 + off;
            F v = A[(size_t)i * ldA + j];
            if (s < 0) v = -v;
            A[(size_t)i * ldA + j] = v / diag;
        }
        __syncthreads();

        // Parallel rank-1 lower-triangle update inside the panel
        for (int t = tid; t < width * width; t += blockDim.x) {
            int i = j + 1 + t / width;
            int h = j + 1 + t % width;
            if (i >= h) {
                F fij = A[(size_t)i * ldA + j];
                F fhj = A[(size_t)h * ldA + j];
                if (s < 0) fij = -fij;
                A[(size_t)i * ldA + h] = Num<F>::submul(A[(size_t)i * ldA + h], fij, fhj);
            }
        }
        __syncthreads();
    }
}

// Right-side TRSM: solve `F_{21} * (F_{11}^T J_1) = A_{21}` for trailing rows `i >= end`
template <typename F>
__global__ void kernel_factor_trsm(
    int n, int k0, int b_w,
    F* __restrict__ A, int ldA,
    const int* __restrict__ signs,
    const int* __restrict__ bad_flag
) {
    if (*bad_flag != 0) return;
    int i = k0 + b_w + blockIdx.x;
    int h = threadIdx.x; // 0 .. b_w-1
    if (i >= n || h >= b_w) return;

    F z = A[(size_t)i * ldA + (k0 + h)];
    __shared__ F u_shared;
    for (int col = 0; col < b_w; ++col) {
        int j = k0 + col;
        if (h == col) {
            F u = z / A[(size_t)j * ldA + j];
            u_shared = u;
            A[(size_t)i * ldA + j] = (signs[j] < 0) ? -u : u;
        }
        __syncthreads();
        if (h > col) {
            F a_hj = A[(size_t)(k0 + h) * ldA + j];
            if (!Num<F>::is_zero(u_shared) || !Num<F>::is_finite(a_hj)) {
                z = Num<F>::submul(z, u_shared, a_hj);
            }
        }
        __syncthreads();
    }
}

// Build signed right panel `P_right[i, col] = signs[k0+col] * F[end+i, k0+col]` for INT8-TC RNS trailing update
template <typename F>
__global__ void kernel_copy_signed_panel(
    int m_rem, int b_w, int end, int k0,
    const F* __restrict__ A, int ldA,
    const int* __restrict__ signs,
    F* __restrict__ P_left,
    F* __restrict__ P_right
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m_rem || col >= b_w) return;
    F v = A[(size_t)(end + r) * ldA + (k0 + col)];
    P_left[(size_t)r * b_w + col] = v;
    P_right[(size_t)r * b_w + col] = (signs[k0 + col] < 0) ? -v : v;
}

// Small-matrix fallback direct trailing update when `m_rem < 64` (avoids IMMA launch overhead)
template <typename F>
__global__ void kernel_trailing_direct(
    int m_rem, int b_w, int end, int k0,
    F* __restrict__ A, int ldA,
    const int* __restrict__ signs,
    const int* __restrict__ bad_flag
) {
    if (*bad_flag != 0) return;
    int j_loc = blockIdx.x * blockDim.x + threadIdx.x;
    int i_loc = blockIdx.y * blockDim.y + threadIdx.y;
    if (i_loc >= m_rem || j_loc > i_loc) return;
    int gi = end + i_loc, gj = end + j_loc;
    F acc = A[(size_t)gi * ldA + gj];
    for (int col = 0; col < b_w; ++col) {
        F fi = A[(size_t)gi * ldA + (k0 + col)];
        F fj = A[(size_t)gj * ldA + (k0 + col)];
        if (signs[k0 + col] < 0) fi = -fi;
        acc = Num<F>::submul(acc, fi, fj);
    }
    A[(size_t)gi * ldA + gj] = acc;
}

// GPU Triangular Forward/Backward Solve `F J F^T x = rhs` (blocked `B=64`, zero host sync!)
template <typename F>
__global__ void kernel_trsv_diag_fwd(int n, int k0, int end, const F* __restrict__ L, int ldL, F* __restrict__ y) {
    int tid = threadIdx.x;
    int len = end - k0;
    for (int col = 0; col < len; ++col) {
        int j = k0 + col;
        if (tid == col) {
            y[j] = y[j] / L[(size_t)j * ldL + j];
        }
        __syncthreads();
        if (tid > col && tid < len) {
            int i = k0 + tid;
            y[i] = Num<F>::submul(y[i], L[(size_t)i * ldL + j], y[j]);
        }
        __syncthreads();
    }
}

template <typename F>
__global__ void kernel_trsv_update_fwd(int n, int k0, int b_w, const F* __restrict__ L, int ldL, F* __restrict__ y) {
    int i = k0 + b_w + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    F v = y[i];
    for (int col = 0; col < b_w; ++col) {
        v = Num<F>::submul(v, L[(size_t)i * ldL + (k0 + col)], y[k0 + col]);
    }
    y[i] = v;
}

template <typename F>
__global__ void kernel_apply_signs(int n, const int* __restrict__ signs, F* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && signs[i] < 0) y[i] = -y[i];
}

template <typename F>
__global__ void kernel_trsv_diag_bwd(int n, int k0, int end, const F* __restrict__ L, int ldL, F* __restrict__ y) {
    int tid = threadIdx.x;
    int len = end - k0;
    for (int col = len - 1; col >= 0; --col) {
        int j = k0 + col;
        if (tid == col) {
            y[j] = y[j] / L[(size_t)j * ldL + j];
        }
        __syncthreads();
        if (tid < col) {
            int i = k0 + tid;
            y[i] = Num<F>::submul(y[i], L[(size_t)j * ldL + i], y[j]);
        }
        __syncthreads();
    }
}

template <typename F>
__global__ void kernel_trsv_update_bwd(int k0, int b_w, const F* __restrict__ L, int ldL, F* __restrict__ y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k0) return;
    F v = y[i];
    for (int col = 0; col < b_w; ++col) {
        int j = k0 + col;
        v = Num<F>::submul(v, L[(size_t)j * ldL + i], y[j]);
    }
    y[i] = v;
}

// ============================================================================
// Equilibration, Residual, Narrowing/Widening, and Multi-Tier Adaptive GPU IR
// ============================================================================

// Compute symmetric equilibration scales `d_eq[i]` (power-of-two exact exponents!) for K (n x n lower):
// Handles exact zero equality diagonals (i >= pos) via off-diagonal max coupling norm!
template <typename W>
__global__ void kernel_compute_equil_shifts(
    int n, int pos,
    const W* __restrict__ K, int ldK,
    int32_t* __restrict__ eq_shift // scaling factor E_ii = 2^{eq_shift[i]}
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    W diag = Num<W>::abs(K[(size_t)i * ldK + i]);
    int64_t e_diag = Num<W>::bin_exp(diag);
    int64_t e_off = -1000000;
    for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        W v = (i >= j) ? K[(size_t)i * ldK + j] : K[(size_t)j * ldK + i];
        int64_t ev = Num<W>::bin_exp(Num<W>::abs(v));
        if (ev > e_off) e_off = ev;
    }
    int64_t sh = 0;
    if (!Num<W>::is_zero(diag) && e_diag > -900000) {
        sh = -(e_diag / 2);
        // If off-diagonal coupling dominates a near-zero equality diagonal, clamp via off-diagonal norm
        if (pos >= 0 && i >= pos && e_off > -900000 && (e_off + sh) > 20) {
            sh = -e_off / 2;
        }
    } else if (e_off > -900000) {
        sh = -(e_off / 2);
    }
    eq_shift[i] = (int32_t)sh;
}

template <typename W, typename F>
__global__ void kernel_copy_equil_cast(
    int n,
    const W* __restrict__ K_src, int ldSrc,
    const int32_t* __restrict__ eq_shift,
    F* __restrict__ A_dst, int ldDst
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j > i) return;
    W v = K_src[(size_t)i * ldSrc + j];
    int64_t sh = (int64_t)eq_shift[i] + (int64_t)eq_shift[j];
    W scaled = Num<W>::scale_pow2(v, sh);
    A_dst[(size_t)i * ldDst + j] = Num<W>::template cast_to<F>(scaled);
}

// Symmetric full-precision matrix-vector residual: r = b - K * x (using lower triangle of K)
template <typename W>
__global__ void kernel_sym_residual(
    int n,
    const W* __restrict__ K, int ldK,
    const W* __restrict__ x,
    const W* __restrict__ b,
    W* __restrict__ r_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    W acc = b ? b[i] : Num<W>::zero();
    for (int j = 0; j < n; ++j) {
        W xj = x[j];
        W kij = (i >= j) ? K[(size_t)i * ldK + j] : K[(size_t)j * ldK + i];
        if (!Num<W>::is_finite(xj) || !Num<W>::is_finite(kij)) {
            acc = Num<W>::submul(acc, kij, xj);
        } else if (!Num<W>::is_zero(xj) && !Num<W>::is_zero(kij)) {
            acc = Num<W>::submul(acc, kij, xj);
        }
    }
    r_out[i] = acc;
}

// Symmetric matrix-vector product y = K * x (used by GPU GMRES-IR)
template <typename W>
__global__ void kernel_sym_matvec(
    int n,
    const W* __restrict__ K, int ldK,
    const W* __restrict__ x,
    W* __restrict__ y_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    W acc = Num<W>::zero();
    for (int j = 0; j < n; ++j) {
        W xj = x[j];
        W kij = (i >= j) ? K[(size_t)i * ldK + j] : K[(size_t)j * ldK + i];
        if (!Num<W>::is_finite(xj) || !Num<W>::is_finite(kij)) {
            acc = Num<W>::fma_v(kij, xj, acc);
        } else if (!Num<W>::is_zero(xj) && !Num<W>::is_zero(kij)) {
            acc = Num<W>::fma_v(kij, xj, acc);
        }
    }
    y_out[i] = acc;
}

template <typename W, typename F>
__global__ void kernel_scale_cast_vec(
    int n, int64_t extra_shift,
    const W* __restrict__ src,
    const int32_t* __restrict__ eq_shift,
    F* __restrict__ dst
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    W v = Num<W>::scale_pow2(src[i], (int64_t)eq_shift[i] + extra_shift);
    dst[i] = Num<W>::template cast_to<F>(v);
}

template <typename W>
__global__ void kernel_fill_zero_t(size_t n, W* __restrict__ dst) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = Num<W>::zero();
}

template <typename W>
__global__ void kernel_vec_axpy_t(int n, W alpha, const W* __restrict__ dx, W* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = Num<W>::fma_v(alpha, dx[i], x[i]);
}

template <typename W>
__global__ void kernel_vec_add_eq_scaled(
    int n, int64_t extra_shift,
    const W* __restrict__ delta_scaled,
    const int32_t* __restrict__ eq_shift,
    W* __restrict__ x
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        W d = Num<W>::scale_pow2(delta_scaled[i], (int64_t)eq_shift[i] + extra_shift);
        x[i] = x[i] + d;
    }
}

// ============================================================================
// Reusable GPU Blocked Dense Factorizer `GpuDenseFactor<F>`
// ============================================================================

template <typename F>
struct GpuDenseFactor {
    int n = 0;
    int pos = 0;
    F* d_L = nullptr;        // n x n row-major lower triangular factor
    F* d_P_left = nullptr;   // n x FACTOR_B scratch
    F* d_P_right = nullptr;  // n x FACTOR_B scratch
    int* d_signs = nullptr;  // n pivot signs (+1 / -1)
    int* d_bad = nullptr;    // 1 int flag
    size_t cap_n = 0;

    int ensure(int n_req) {
        if (n_req <= (int)cap_n && d_L) return SDPXG_OK;
        destroy();
        if (cudaMalloc(&d_L,       (size_t)n_req * n_req * sizeof(F)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_P_left,  (size_t)n_req * FACTOR_B * sizeof(F)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_P_right, (size_t)n_req * FACTOR_B * sizeof(F)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_signs,   (size_t)n_req * sizeof(int)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_bad,     sizeof(int)) != cudaSuccess) return SDPXG_OOM;
        cap_n = (size_t)n_req;
        return SDPXG_OK;
    }

    void destroy() {
        if (d_L)       { cudaFree(d_L);       d_L = nullptr; }
        if (d_P_left)  { cudaFree(d_P_left);  d_P_left = nullptr; }
        if (d_P_right) { cudaFree(d_P_right); d_P_right = nullptr; }
        if (d_signs)   { cudaFree(d_signs);   d_signs = nullptr; }
        if (d_bad)     { cudaFree(d_bad);     d_bad = nullptr; }
        cap_n = 0;
    }
    ~GpuDenseFactor() { destroy(); }

    // Factorize matrix already copied into `d_L` (n x n row-major, lower triangle read).
    // Returns true iff factorization succeeded with zero failed pivots.
    bool factor_in_place(RnsContext& rns, int n_in, int pos_in, F tau_reg, bool use_col32, cudaStream_t stream) {
        n = n_in;
        pos = pos_in;
        int zero_bad = 0;
        if (cudaMemcpyAsync(d_bad, &zero_bad, sizeof(int), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }

        for (int k0 = 0; k0 < n; k0 += FACTOR_B) {
            int end = std::min(k0 + FACTOR_B, n);
            int b_w = end - k0;
            kernel_factor_panel<F><<<1, 128, 0, stream>>>(n, pos, k0, end, tau_reg, d_L, n, d_signs, d_bad);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (end == n) break;

            int m_rem = n - end;
            kernel_factor_trsm<F><<<m_rem, b_w, 0, stream>>>(n, k0, b_w, d_L, n, d_signs, d_bad);
            if (cudaGetLastError() != cudaSuccess) return false;

            // Dispatch trailing update A22 -= (F21 J1) F21^T to INT8-TC RNS-GEMM for large trailing blocks!
            if (m_rem >= 64 && b_w == FACTOR_B) {
                dim3 blkC(16, 16);
                dim3 grC((b_w + 15) / 16, (m_rem + 15) / 16);
                kernel_copy_signed_panel<F><<<grC, blkC, 0, stream>>>(
                    m_rem, b_w, end, k0, d_L, n, d_signs, d_P_left, d_P_right);
                if (cudaGetLastError() != cudaSuccess) return false;
                // When the entire panel lies in the positive SPD prefix (`end <= pos`),
                // `J_1 = +I` so `P_left == P_right`: passing `(d_P_left, d_P_left)` activates
                // symmetric lower-triangle SYRK tiling and skips redundant B-panel encoding!
                const F* rhs_panel = (pos >= 0 && end <= pos) ? d_P_left : d_P_right;
                int rc = rns_gemm_nt<F>(
                    rns, m_rem, m_rem, b_w,
                    d_P_left, b_w, rhs_panel, b_w,
                    d_L + (size_t)end * n + end, n,
                    true,  // accumulate_sub: A22 -= P_left * rhs_panel^T
                    true,  // lower_only
                    use_col32,
                    stream
                );
                if (rc != SDPXG_OK) return false;
            } else {
                dim3 blkT(16, 16);
                dim3 grT((m_rem + 15) / 16, (m_rem + 15) / 16);
                kernel_trailing_direct<F><<<grT, blkT, 0, stream>>>(m_rem, b_w, end, k0, d_L, n, d_signs, d_bad);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
        }
        int h_bad = 1;
        if (cudaMemcpyAsync(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess
            || cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        return h_bad == 0;
    }

    // Solve `F J F^T y = y` in place on GPU
    void solve_in_place(F* d_y, cudaStream_t stream) const {
        for (int k0 = 0; k0 < n; k0 += FACTOR_B) {
            int end = std::min(k0 + FACTOR_B, n);
            int b_w = end - k0;
            kernel_trsv_diag_fwd<F><<<1, b_w, 0, stream>>>(n, k0, end, d_L, n, d_y);
            if (end < n) {
                int rem = n - end;
                kernel_trsv_update_fwd<F><<<(rem + 255) / 256, 256, 0, stream>>>(n, k0, b_w, d_L, n, d_y);
            }
        }
        kernel_apply_signs<F><<<(n + 255) / 256, 256, 0, stream>>>(n, d_signs, d_y);
        for (int k0 = ((n - 1) / FACTOR_B) * FACTOR_B; k0 >= 0; k0 -= FACTOR_B) {
            int end = std::min(k0 + FACTOR_B, n);
            int b_w = end - k0;
            kernel_trsv_diag_bwd<F><<<1, b_w, 0, stream>>>(n, k0, end, d_L, n, d_y);
            if (k0 > 0) {
                kernel_trsv_update_bwd<F><<<(k0 + 255) / 256, 256, 0, stream>>>(k0, b_w, d_L, n, d_y);
            }
        }
    }
};

// ============================================================================
// Adaptive Multi-Tier Mixed-Precision GPU Linear Solver (`GpuMixedKktSolver<W>`)
// SOTA Carson-Higham Ladder (aligned with Codex #02 & #07):
//   - double         : FP64 direct + IR
//   - Bits128        : FP64 -> full
//   - Bits192..256   : FP64 -> Bits128 (1-limb RNS!) -> full
//   - Bits384..512   : FP64 -> Bits128 -> Bits256 -> full
//   - Bits768..2048  : FP64 -> Bits128 -> Bits256 -> Bits512 -> full
// Includes stationary IR + right-preconditioned GMRES-IR (m=8, 2-pass MGS)
// + 2-streak tier backoff + adaptive IR tolerance!
// ============================================================================

template <typename W>
struct GpuMixedKktSolver {
    int n = 0;
    int pos = 0;
    const W* d_K = nullptr;

    // Equilibration shifts (exact powers of 2) + cached host copy for Tier 1 precond
    int32_t* d_eq_shift = nullptr;
    std::vector<int32_t> h_eq_shift;
    // Working-precision residual & scratch vectors on GPU
    W* d_r = nullptr;
    W* d_dx = nullptr;
    W* d_tmp = nullptr;
    W* d_w_gmres = nullptr;
    W* d_x_best = nullptr;
    double*  d_y64  = nullptr;
    Bits128* d_y128 = nullptr;
    Bits256* d_y256 = nullptr;
    Bits512* d_y512 = nullptr;
    size_t cap_n = 0;

    GpuDenseFactor<double>  fac_f64;
    GpuDenseFactor<Bits128> fac_b128;
    GpuDenseFactor<Bits256> fac_b256;
    GpuDenseFactor<Bits512> fac_b512;
    GpuDenseFactor<W>       fac_full;

    // Active tier: 1 = f64, 2 = Bits128, 3 = Bits256, 4 = Bits512, 5 = full W
    int active_tier = 0;
    int streak_f64 = 0, skip_f64 = 0;
    int streak_b128 = 0, skip_b128 = 0;
    int streak_b256 = 0, skip_b256 = 0;
    int streak_b512 = 0, skip_b512 = 0;

    int ensure(int n_req) {
        if (n_req <= (int)cap_n && d_eq_shift) return SDPXG_OK;
        destroy();
        if (cudaMalloc(&d_eq_shift, (size_t)n_req * sizeof(int32_t)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_r,        (size_t)n_req * sizeof(W)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_dx,       (size_t)n_req * sizeof(W)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_tmp,      (size_t)n_req * sizeof(W)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_w_gmres,  (size_t)n_req * sizeof(W)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_x_best,   (size_t)n_req * sizeof(W)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_y64,      (size_t)n_req * sizeof(double)) != cudaSuccess) return SDPXG_OOM;
        if constexpr (Num<W>::PREC_BITS >= 192) {
            if (cudaMalloc(&d_y128, (size_t)n_req * sizeof(Bits128)) != cudaSuccess) return SDPXG_OOM;
        }
        if constexpr (Num<W>::PREC_BITS >= 384) {
            if (cudaMalloc(&d_y256, (size_t)n_req * sizeof(Bits256)) != cudaSuccess) return SDPXG_OOM;
        }
        if constexpr (Num<W>::PREC_BITS >= 768) {
            if (cudaMalloc(&d_y512, (size_t)n_req * sizeof(Bits512)) != cudaSuccess) return SDPXG_OOM;
        }
        cap_n = (size_t)n_req;
        return SDPXG_OK;
    }

    void destroy() {
        if (d_eq_shift) { cudaFree(d_eq_shift); d_eq_shift = nullptr; }
        if (d_r)        { cudaFree(d_r);        d_r = nullptr; }
        if (d_dx)       { cudaFree(d_dx);       d_dx = nullptr; }
        if (d_tmp)      { cudaFree(d_tmp);      d_tmp = nullptr; }
        if (d_w_gmres)  { cudaFree(d_w_gmres);  d_w_gmres = nullptr; }
        if (d_x_best)   { cudaFree(d_x_best);   d_x_best = nullptr; }
        if (d_y64)      { cudaFree(d_y64);      d_y64 = nullptr; }
        if (d_y128)     { cudaFree(d_y128);     d_y128 = nullptr; }
        if (d_y256)     { cudaFree(d_y256);     d_y256 = nullptr; }
        if (d_y512)     { cudaFree(d_y512);     d_y512 = nullptr; }
        fac_f64.destroy();
        fac_b128.destroy();
        fac_b256.destroy();
        fac_b512.destroy();
        fac_full.destroy();
        cap_n = 0;
    }
    ~GpuMixedKktSolver() { destroy(); }

    void reset_backoff() {
        streak_f64 = skip_f64 = 0;
        streak_b128 = skip_b128 = 0;
        streak_b256 = skip_b256 = 0;
        streak_b512 = skip_b512 = 0;
    }

    template <typename F>
    bool try_factor_tier(RnsContext& rns, GpuDenseFactor<F>& fac, F tau, bool use_col32, cudaStream_t stream) {
        if (fac.ensure(n) != SDPXG_OK) return false;
        dim3 blk(16, 16), grd((n + 15) / 16, (n + 15) / 16);
        kernel_copy_equil_cast<W, F><<<grd, blk, 0, stream>>>(n, d_K, n, d_eq_shift, fac.d_L, n);
        return fac.factor_in_place(rns, n, pos, tau, use_col32, stream);
    }

    // Factor K (n x n row-major lower triangle on GPU) starting at the fastest admissible precision tier!
    bool factor(RnsContext& rns, int n_in, int pos_in, const W* d_K_in, bool use_col32, cudaStream_t stream) {
        n = n_in;
        pos = pos_in;
        d_K = d_K_in;
        if (ensure(n) != SDPXG_OK) return false;

        kernel_compute_equil_shifts<W><<<(n + 255) / 256, 256, 0, stream>>>(n, pos, d_K, n, d_eq_shift);
        h_eq_shift.assign(n, 0);
        if (cudaMemcpyAsync(h_eq_shift.data(), d_eq_shift, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }

        active_tier = 0;
        if constexpr (Num<W>::IS_MP) {
            // Tier 1: FP64 equilibrated GPU factor
            bool allow_f64 = true;
            if (skip_f64 > 0) { --skip_f64; allow_f64 = false; }
            if (allow_f64 && try_factor_tier<double>(rns, fac_f64, 0.0, use_col32, stream)) {
                active_tier = 1;
                return true;
            }
            // Tier 2 (for >= 192-bit): Bits128 equilibrated GPU factor (pure 1-limb RNS!)
            if constexpr (Num<W>::PREC_BITS >= 192) {
                bool allow_b128 = true;
                if (skip_b128 > 0) { --skip_b128; allow_b128 = false; }
                if (allow_b128 && try_factor_tier<Bits128>(rns, fac_b128, Bits128::zero(), use_col32, stream)) {
                    active_tier = 2;
                    return true;
                }
            }
            // Tier 3 (for >= 384-bit): Bits256 equilibrated GPU factor
            if constexpr (Num<W>::PREC_BITS >= 384) {
                bool allow_b256 = true;
                if (skip_b256 > 0) { --skip_b256; allow_b256 = false; }
                if (allow_b256 && try_factor_tier<Bits256>(rns, fac_b256, Bits256::zero(), use_col32, stream)) {
                    active_tier = 3;
                    return true;
                }
            }
            // Tier 4 (for >= 768-bit): Bits512 equilibrated GPU factor
            if constexpr (Num<W>::PREC_BITS >= 768) {
                bool allow_b512 = true;
                if (skip_b512 > 0) { --skip_b512; allow_b512 = false; }
                if (allow_b512 && try_factor_tier<Bits512>(rns, fac_b512, Bits512::zero(), use_col32, stream)) {
                    active_tier = 4;
                    return true;
                }
            }
        }
        // Tier 5: Full working precision (strict first, then gentle regularization fallback)
        W reg = Num<W>::zero();
        for (int attempt = 0; attempt < 5; ++attempt) {
            if (try_factor_tier<W>(rns, fac_full, reg, use_col32, stream)) {
                active_tier = 5;
                return true;
            }
            reg = (attempt == 0) ? Num<W>::scale_pow2(Num<W>::eps(), 16) : Num<W>::scale_pow2(reg, 8);
        }
        return false;
    }

    // Apply current active preconditioner: `d_out = E * M^{-1} * E * d_in`
    bool apply_precond(const W* d_in, W* d_out, cudaStream_t stream) {
        if (active_tier == 1) {
            std::vector<W> h_in(n);
            if (cudaMemcpyAsync(h_in.data(), d_in, (size_t)n * sizeof(W), cudaMemcpyDeviceToHost, stream) != cudaSuccess
                || cudaStreamSynchronize(stream) != cudaSuccess) {
                return false;
            }
            int64_t max_e = -10000000;
            for (int i = 0; i < n; ++i) {
                if (!Num<W>::is_zero(h_in[i])) {
                    int64_t e = Num<W>::bin_exp(h_in[i]) + (int64_t)h_eq_shift[i];
                    if (e > max_e) max_e = e;
                }
            }
            if (max_e <= -9000000) {
                kernel_fill_zero_t<W><<<(n + 255) / 256, 256, 0, stream>>>((size_t)n, d_out);
                return cudaGetLastError() == cudaSuccess;
            }
            kernel_scale_cast_vec<W, double><<<(n + 255) / 256, 256, 0, stream>>>(n, -max_e, d_in, d_eq_shift, d_y64);
            fac_f64.solve_in_place(d_y64, stream);
            kernel_scale_cast_vec<double, W><<<(n + 255) / 256, 256, 0, stream>>>(n, max_e, d_y64, d_eq_shift, d_out);
        } else if (active_tier == 2) {
            if constexpr (Num<W>::PREC_BITS >= 192) {
                kernel_scale_cast_vec<W, Bits128><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_in, d_eq_shift, d_y128);
                fac_b128.solve_in_place(d_y128, stream);
                kernel_scale_cast_vec<Bits128, W><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_y128, d_eq_shift, d_out);
            }
        } else if (active_tier == 3) {
            if constexpr (Num<W>::PREC_BITS >= 384) {
                kernel_scale_cast_vec<W, Bits256><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_in, d_eq_shift, d_y256);
                fac_b256.solve_in_place(d_y256, stream);
                kernel_scale_cast_vec<Bits256, W><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_y256, d_eq_shift, d_out);
            }
        } else if (active_tier == 4) {
            if constexpr (Num<W>::PREC_BITS >= 768) {
                kernel_scale_cast_vec<W, Bits512><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_in, d_eq_shift, d_y512);
                fac_b512.solve_in_place(d_y512, stream);
                kernel_scale_cast_vec<Bits512, W><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_y512, d_eq_shift, d_out);
            }
        } else {
            kernel_scale_cast_vec<W, W><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_in, d_eq_shift, d_tmp);
            fac_full.solve_in_place(d_tmp, stream);
            kernel_scale_cast_vec<W, W><<<(n + 255) / 256, 256, 0, stream>>>(n, 0, d_tmp, d_eq_shift, d_out);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Right-preconditioned GMRES(m) refinement on residual `r0 = b - K x` in full working precision W
    // (Carson-Higham GMRES-IR: succeeds even when `cond(K) * eps_precond > 1` where stationary IR diverges!)
    // Returns: +1 if converged within `tol`, 0 if not converged, -1 on CUDA/preconditioner error.
    int gmres_refine_cycle(
        const W* d_b,
        W* d_x,
        W tol,
        int max_m,
        W& final_rn,
        cudaStream_t stream
    ) {
        kernel_sym_residual<W><<<(n + 255) / 256, 256, 0, stream>>>(n, d_K, n, d_x, d_b, d_r);
        if (cudaGetLastError() != cudaSuccess) return -1;
        std::vector<W> h_r0(n);
        if (cudaMemcpyAsync(h_r0.data(), d_r, (size_t)n * sizeof(W), cudaMemcpyDeviceToHost, stream) != cudaSuccess
            || cudaStreamSynchronize(stream) != cudaSuccess) {
            return -1;
        }

        W beta = Num<W>::zero();
        for (int i = 0; i < n; ++i) beta = Num<W>::fma_v(h_r0[i], h_r0[i], beta);
        beta = Num<W>::sqrt_v(beta);
        if (Num<W>::is_zero(beta) || !Num<W>::is_finite(beta)) {
            final_rn = beta;
            return Num<W>::is_zero(beta) ? 1 : 0;
        }

        int m = std::min(max_m, n);
        std::vector<std::vector<W>> V(m + 1, std::vector<W>(n, Num<W>::zero()));
        std::vector<std::vector<W>> Z(m, std::vector<W>(n, Num<W>::zero()));
        std::vector<std::vector<W>> H(m + 1, std::vector<W>(m, Num<W>::zero()));
        std::vector<W> cs(m, Num<W>::zero()), sn(m, Num<W>::zero());
        std::vector<W> g(m + 1, Num<W>::zero());
        g[0] = beta;
        for (int i = 0; i < n; ++i) V[0][i] = h_r0[i] / beta;

        int k_done = 0;
        for (int j = 0; j < m; ++j) {
            // z_j = M^{-1} v_j (GPU preconditioner)
            if (cudaMemcpyAsync(d_r, V[j].data(), (size_t)n * sizeof(W), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return -1;
            }
            if (!apply_precond(d_r, d_dx, stream)) return -1;
            // w = K * z_j (GPU matvec in full W)
            kernel_sym_matvec<W><<<(n + 255) / 256, 256, 0, stream>>>(n, d_K, n, d_dx, d_w_gmres);
            if (cudaGetLastError() != cudaSuccess) return -1;
            std::vector<W> w(n);
            if (cudaMemcpyAsync(Z[j].data(), d_dx, (size_t)n * sizeof(W), cudaMemcpyDeviceToHost, stream) != cudaSuccess
                || cudaMemcpyAsync(w.data(), d_w_gmres, (size_t)n * sizeof(W), cudaMemcpyDeviceToHost, stream) != cudaSuccess
                || cudaStreamSynchronize(stream) != cudaSuccess) {
                return -1;
            }

            // 2-pass Modified Gram-Schmidt in full precision W
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i <= j; ++i) {
                    W hij = Num<W>::zero();
                    for (int t = 0; t < n; ++t) hij = Num<W>::fma_v(V[i][t], w[t], hij);
                    H[i][j] = H[i][j] + hij;
                    for (int t = 0; t < n; ++t) w[t] = Num<W>::submul(w[t], hij, V[i][t]);
                }
            }
            W wn = Num<W>::zero();
            for (int t = 0; t < n; ++t) wn = Num<W>::fma_v(w[t], w[t], wn);
            wn = Num<W>::sqrt_v(wn);
            H[j + 1][j] = wn;
            if (!Num<W>::is_zero(wn) && Num<W>::is_finite(wn)) {
                for (int t = 0; t < n; ++t) V[j + 1][t] = w[t] / wn;
            }

            // Apply previous Givens rotations to column j of H
            for (int i = 0; i < j; ++i) {
                W tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
                H[i + 1][j] = cs[i] * H[i + 1][j] - sn[i] * H[i][j];
                H[i][j] = tmp;
            }
            W a = H[j][j], b = H[j + 1][j];
            W r = Num<W>::sqrt_v(a * a + b * b);
            if (Num<W>::is_zero(r) || !Num<W>::is_finite(r)) break;
            cs[j] = a / r;
            sn[j] = b / r;
            H[j][j] = r;
            H[j + 1][j] = Num<W>::zero();
            W gnext = -sn[j] * g[j];
            g[j] = cs[j] * g[j];
            g[j + 1] = gnext;
            k_done = j + 1;
            if (Num<W>::abs(g[j + 1]) <= tol) break;
        }
        if (k_done == 0) return 0;

        // Back-substitute upper triangular H[0..k_done, 0..k_done] * y = g[0..k_done]
        std::vector<W> y(k_done, Num<W>::zero());
        for (int i = k_done - 1; i >= 0; --i) {
            W sum = g[i];
            for (int j = i + 1; j < k_done; ++j) sum = Num<W>::submul(sum, H[i][j], y[j]);
            if (Num<W>::is_zero(H[i][i])) return 0;
            y[i] = sum / H[i][i];
        }
        std::vector<W> dx(n, Num<W>::zero());
        for (int j = 0; j < k_done; ++j) {
            for (int t = 0; t < n; ++t) dx[t] = Num<W>::fma_v(y[j], Z[j][t], dx[t]);
        }
        if (cudaMemcpyAsync(d_dx, dx.data(), (size_t)n * sizeof(W), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return -1;
        }
        kernel_vec_axpy_t<W><<<(n + 255) / 256, 256, 0, stream>>>(n, Num<W>::one(), d_dx, d_x);
        if (cudaGetLastError() != cudaSuccess) return -1;

        // Certify exact residual on GPU
        kernel_sym_residual<W><<<(n + 255) / 256, 256, 0, stream>>>(n, d_K, n, d_x, d_b, d_r);
        if (cudaGetLastError() != cudaSuccess) return -1;
        if (cudaMemcpyAsync(h_r0.data(), d_r, (size_t)n * sizeof(W), cudaMemcpyDeviceToHost, stream) != cudaSuccess
            || cudaStreamSynchronize(stream) != cudaSuccess) {
            return -1;
        }
        W rn = Num<W>::zero();
        for (int i = 0; i < n; ++i) {
            if (!Num<W>::is_finite(h_r0[i])) return 0;
            rn = Num<W>::max_v(rn, Num<W>::abs(h_r0[i]));
        }
        final_rn = rn;
        return (rn <= tol) ? 1 : 0;
    }

    // Solve `K x = b` on GPU with adaptive IR (stationary IR -> GMRES-IR -> automatic tier escalation!)
    bool solve_ir(
        RnsContext& rns,
        const W* d_b,
        W* d_x,
        int max_ir_iters,
        W target_rel_tol,
        bool use_col32,
        cudaStream_t stream
    ) {
        std::vector<W> h_b(n), h_r(n);
        if (cudaMemcpyAsync(h_b.data(), d_b, (size_t)n * sizeof(W), cudaMemcpyDeviceToHost, stream) != cudaSuccess
            || cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        W norm_b = Num<W>::zero();
        for (int i = 0; i < n; ++i) norm_b = Num<W>::max_v(norm_b, Num<W>::abs(h_b[i]));
        if (Num<W>::is_zero(norm_b)) {
            std::vector<W> zeros(n, Num<W>::zero());
            return cudaMemcpyAsync(d_x, zeros.data(), (size_t)n * sizeof(W), cudaMemcpyHostToDevice, stream) == cudaSuccess;
        }
        W tol = target_rel_tol * norm_b;
        W floor_tol = Num<W>::scale_pow2(Num<W>::eps(), 8) * norm_b;
        if (tol < floor_tol) tol = floor_tol;

        while (true) {
            if (!apply_precond(d_b, d_x, stream)) return false;
            W prev_rn = Num<W>::scale_pow2(norm_b, 20);
            W best_rn = prev_rn;
            bool has_best = false;
            bool converged = false;

            for (int it = 0; it <= max_ir_iters; ++it) {
                kernel_sym_residual<W><<<(n + 255) / 256, 256, 0, stream>>>(n, d_K, n, d_x, d_b, d_r);
                if (cudaGetLastError() != cudaSuccess) return false;
                if (cudaMemcpyAsync(h_r.data(), d_r, (size_t)n * sizeof(W), cudaMemcpyDeviceToHost, stream) != cudaSuccess
                    || cudaStreamSynchronize(stream) != cudaSuccess) {
                    return false;
                }
                W rn = Num<W>::zero();
                bool ok_fin = true;
                for (int i = 0; i < n; ++i) {
                    if (!Num<W>::is_finite(h_r[i])) { ok_fin = false; break; }
                    rn = Num<W>::max_v(rn, Num<W>::abs(h_r[i]));
                }
                if (!ok_fin) break;
                if (!has_best || rn < best_rn) {
                    best_rn = rn;
                    has_best = true;
                    if (cudaMemcpyAsync(d_x_best, d_x, (size_t)n * sizeof(W), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                        return false;
                    }
                }
                if (rn <= tol) { converged = true; break; }
                if (it > 0 && !(rn < Num<W>::scale_pow2(prev_rn, -1))) break;
                if (it == max_ir_iters) break;
                prev_rn = rn;

                if (!apply_precond(d_r, d_dx, stream)) return false;
                kernel_vec_axpy_t<W><<<(n + 255) / 256, 256, 0, stream>>>(n, Num<W>::one(), d_dx, d_x);
                if (cudaGetLastError() != cudaSuccess) return false;
            }

            // If stationary IR stalled, restore best finite iterate and attempt up to 2 cycles of GMRES-IR(8)
            if (!converged && has_best) {
                if (cudaMemcpyAsync(d_x, d_x_best, (size_t)n * sizeof(W), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                    return false;
                }
                prev_rn = best_rn;
            }
            if (!converged && n <= 2048) {
                W gmres_rn = prev_rn;
                for (int cyc = 0; cyc < 2 && !converged; ++cyc) {
                    int gres = gmres_refine_cycle(d_b, d_x, tol, 8, gmres_rn, stream);
                    if (gres < 0) return false;
                    if (gres > 0) {
                        converged = true;
                        best_rn = gmres_rn;
                        has_best = true;
                    } else if (Num<W>::is_finite(gmres_rn) && (!has_best || gmres_rn < best_rn)) {
                        best_rn = gmres_rn;
                        has_best = true;
                        if (cudaMemcpyAsync(d_x_best, d_x, (size_t)n * sizeof(W), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                            return false;
                        }
                        if (!(gmres_rn < Num<W>::scale_pow2(prev_rn, -1))) break;
                        prev_rn = gmres_rn;
                    } else {
                        break;
                    }
                }
            }

            if (converged) {
                if (active_tier == 1) streak_f64 = 0;
                else if (active_tier == 2) streak_b128 = 0;
                else if (active_tier == 3) streak_b256 = 0;
                else if (active_tier == 4) streak_b512 = 0;
                return true;
            }

            // Escalate tier cleanly along the Carson-Higham hierarchy
            if (active_tier == 1) {
                if (++streak_f64 >= 2) skip_f64 = 3;
                if constexpr (Num<W>::PREC_BITS >= 192) {
                    if (skip_b128 == 0 && try_factor_tier<Bits128>(rns, fac_b128, Bits128::zero(), use_col32, stream)) {
                        active_tier = 2;
                        continue;
                    }
                    if (++streak_b128 >= 2) skip_b128 = 3;
                }
                if constexpr (Num<W>::PREC_BITS >= 384) {
                    if (skip_b256 == 0 && try_factor_tier<Bits256>(rns, fac_b256, Bits256::zero(), use_col32, stream)) {
                        active_tier = 3;
                        continue;
                    }
                    if (++streak_b256 >= 2) skip_b256 = 3;
                }
                if constexpr (Num<W>::PREC_BITS >= 768) {
                    if (skip_b512 == 0 && try_factor_tier<Bits512>(rns, fac_b512, Bits512::zero(), use_col32, stream)) {
                        active_tier = 4;
                        continue;
                    }
                    if (++streak_b512 >= 2) skip_b512 = 3;
                }
            } else if (active_tier == 2) {
                if (++streak_b128 >= 2) skip_b128 = 3;
                if constexpr (Num<W>::PREC_BITS >= 384) {
                    if (skip_b256 == 0 && try_factor_tier<Bits256>(rns, fac_b256, Bits256::zero(), use_col32, stream)) {
                        active_tier = 3;
                        continue;
                    }
                    if (++streak_b256 >= 2) skip_b256 = 3;
                }
                if constexpr (Num<W>::PREC_BITS >= 768) {
                    if (skip_b512 == 0 && try_factor_tier<Bits512>(rns, fac_b512, Bits512::zero(), use_col32, stream)) {
                        active_tier = 4;
                        continue;
                    }
                    if (++streak_b512 >= 2) skip_b512 = 3;
                }
            } else if (active_tier == 3) {
                if (++streak_b256 >= 2) skip_b256 = 3;
                if constexpr (Num<W>::PREC_BITS >= 768) {
                    if (skip_b512 == 0 && try_factor_tier<Bits512>(rns, fac_b512, Bits512::zero(), use_col32, stream)) {
                        active_tier = 4;
                        continue;
                    }
                    if (++streak_b512 >= 2) skip_b512 = 3;
                }
            } else if (active_tier == 4) {
                if (++streak_b512 >= 2) skip_b512 = 3;
            } else {
                // Already at full working precision and certification tolerance `tol` was NOT met.
                // Restore best finite iterate for diagnostics, but NEVER certify a stale or relaxed residual.
                if (has_best) {
                    cudaMemcpyAsync(d_x, d_x_best, (size_t)n * sizeof(W), cudaMemcpyDeviceToDevice, stream);
                    cudaStreamSynchronize(stream);
                }
                return false;
            }

            // Promote to Tier 5 (full working precision)
            W reg = Num<W>::zero();
            bool ok_full = false;
            for (int attempt = 0; attempt < 5; ++attempt) {
                if (try_factor_tier<W>(rns, fac_full, reg, use_col32, stream)) { ok_full = true; break; }
                reg = (attempt == 0) ? Num<W>::scale_pow2(Num<W>::eps(), 16) : Num<W>::scale_pow2(reg, 8);
            }
            if (!ok_full) return false;
            active_tier = 5;
        }
    }
};

} // namespace sdpxg
